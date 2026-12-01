"""Measure the pinned service path on independent real-Qwen3 synthetic jobs."""

import argparse
import gzip
import json
import subprocess
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoTokenizer

from soup_lora.data import PrepareExamples
from soup_lora.routing import SharedAdapter, SharedModel
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS
from soup_lora.shared_training import SharedTrainer
from soup_lora.training import SingleAdapterTrainer

from .phase3_experiment import write
from .phase4_baseline import interval_duration
from .phase4_experiment import prepare_jobs, time_group

CONTROL = {"supervised_head": True, "actual_lengths": True, "causal_sdpa": True,
           "token_budget": 2048, "fused_adamw": True}


def workloads(prepare):
    definitions = {
        "short": [(f"short-{i}", 4 + 4*i, ATTENTION_TARGETS, 16, 2+i, 128, 28+i) for i in range(3)],
        "homogeneous": [(f"medium-{i}", 16, ALL_TARGETS, 14, 4, 256, 42+i) for i in range(3)],
        "mixed": [("long", 64, ALL_TARGETS, 7, 4, 1024, 78),
                  ("medium", 16, ALL_TARGETS, 11, 4, 256, 97),
                  ("short", 8, ATTENTION_TARGETS, 12, 4, 128, 62)],
    }
    return {name: prepare_jobs(prepare, specs) for name, specs in definitions.items()}


def instrument(stack, owner, name, purpose):
    original = getattr(owner, name)

    @wraps(original)
    def measured(*args, **kwargs):
        with record_function("soup:" + purpose):
            return original(*args, **kwargs)

    stack.enter_context(patch.object(owner, name, measured))


def instrument_training(stack, base):
    for name, module in base.named_modules():
        if isinstance(module, torch.nn.Linear):
            instrument(stack, module, "forward", "lm_head" if name == "lm_head" else "base_linear")
    for name, purpose in (("linear", "lora_linear"), ("scaled_dot_product_attention", "attention"),
                          ("cross_entropy", "cross_entropy")):
        instrument(stack, F, name, purpose)
    # F.linear inside the frozen Linear is tagged by its enclosing base scope.
    original = SharedModel._hook

    def hook(model, name):
        route = original(model, name)

        def measured(*args):
            with record_function("soup:routing"):
                return route(*args)

        return measured

    stack.enter_context(patch.object(SharedModel, "_hook", hook))
    instrument(stack, SharedTrainer, "_finish_step", "step")
    instrument(stack, torch.nn.utils, "get_total_norm", "gradient_norm")
    instrument(stack, torch.nn.utils, "clip_grads_with_norm_", "clipping")
    instrument(stack, torch, "isfinite", "finite_check")
    instrument(stack, torch.Tensor, "div_", "divide_in_place")
    instrument(stack, torch.optim.AdamW, "step", "adamw")
    instrument(stack, SharedAdapter, "export", "export")


def measured_kernels(profiler, trace_path):
    events = list(profiler.events())

    def scope(event):
        labels = []
        while event is not None:
            if event.name.startswith("soup:"):
                labels.append(event.name.removeprefix("soup:"))
            event = event.cpu_parent
        if labels and labels[0] == "lora_linear" and "routing" not in labels:
            labels.pop(0)
        return labels[0] if labels else "other"

    forward = {event.sequence_nr: group for event in events
               if event.sequence_nr >= 0 and not event.name.startswith("autograd::engine")
               and (group := scope(event)) != "other"}
    totals = defaultdict(lambda: {"linked_kernel_count": 0, "linked_kernel_us": 0.0})
    hosts = defaultdict(float)
    cpu_ops = Counter()
    for event in events:
        group = scope(event)
        ancestor = event
        while group == "other" and ancestor is not None:
            if ancestor.name.startswith("autograd::engine") and ancestor.sequence_nr in forward:
                group = forward[ancestor.sequence_nr] + "_backward"
            ancestor = ancestor.cpu_parent
        if event.name.startswith("soup:"):
            hosts[event.name.removeprefix("soup:")] += event.cpu_time_total
        if event.name in ("aten::slice", "aten::_to_copy", "aten::cat", "aten::_local_scalar_dense"):
            cpu_ops[f"{group}/{event.name}"] += 1
        for kernel in event.kernels:
            totals[group]["linked_kernel_count"] += 1
            totals[group]["linked_kernel_us"] += kernel.duration

    profiler.export_chrome_trace(str(trace_path))
    raw = json.loads(trace_path.read_text())["traceEvents"]
    kernel_intervals = [(e["ts"], e["ts"] + e["dur"]) for e in raw if e.get("cat") == "kernel"]
    duration = max(end for _, end in kernel_intervals) - min(start for start, _ in kernel_intervals)
    launches = Counter(e["name"] for e in raw if e.get("cat") in ("cuda_runtime", "cuda_driver"))
    sync = sum(e["dur"] for e in raw if e.get("cat") in ("cuda_runtime", "cuda_driver")
               and "Synchronize" in e["name"] and "dur" in e)
    return {"kernel_count": len(kernel_intervals), "kernel_busy_us": interval_duration(kernel_intervals),
            "first_to_last_kernel_us": duration, "kernel_groups": dict(totals), "runtime_calls": dict(launches),
            "host_synchronize_us": sync, "host_scope_us_inclusive": dict(hosts), "cpu_ops": dict(cpu_ops)}


def timed(base, jobs, scratch, pad, device):
    samples = []
    stop = Event()

    def sample():
        command = ["nvidia-smi", "-i", str(device.index), "--query-gpu=utilization.gpu,memory.used",
                   "--format=csv,noheader,nounits"]
        while not stop.is_set():
            try:
                result = subprocess.check_output(command, timeout=2, text=True).strip()
                util, memory = [int(x) for x in result.split(",")]
                samples.append((util, memory))
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            stop.wait(.25)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        result = time_group(base, jobs, scratch, pad, device, CONTROL)
    finally:
        stop.set()
        sampler.join()
    result["nvml_samples"] = len(samples)
    result["nvml_utilization_percent_mean"] = mean(util for util, _ in samples) if samples else None
    result["nvml_memory_mib_peak"] = max((memory for _, memory in samples), default=None)
    return result


def profile_ticks(base, jobs, scratch, pad, device, evidence):
    passes = []
    progress = defaultdict(list)
    with ExitStack() as scope:
        instrument_training(scope, base)
        trainer = SharedTrainer(scratch, device, pad, base=base, record_batch=passes.append, **CONTROL)
        scope.callback(trainer.model.close)
        for name, (request, rows) in jobs.items():
            trainer.admit(name, request, rows, scratch / f"{name}.tar",
                          lambda loss, owner=name: progress[owner].append((len(passes), loss)))
        trainer.tick()  # Exclude lazy allocator and CUDA setup from the trace.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        first = len(passes)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(4):
                if not trainer.active:
                    break
                trainer.tick()
        trace = scratch / "trace.json"
        measured = measured_kernels(prof, trace)
        with gzip.open(evidence, "wb", compresslevel=3) as compressed:
            compressed.write(trace.read_bytes())
        trace.unlink()
    return {**measured, "batches": passes[first:], "progress_after_admission": dict(progress),
            "memory": {k: v for k, v in torch.cuda.memory_stats(device).items()
                       if k in ("num_alloc_retries", "num_ooms", "inactive_split_bytes.all.peak",
                                "allocated_bytes.all.peak", "reserved_bytes.all.peak")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = SingleAdapterTrainer(args.snapshot, device, pad).base
    jobs = workloads(PrepareExamples(tokenizer))
    output = args.output / f"profile-{device.index}.json"
    report = {"device": args.device, "torch": torch.__version__, "cuda": torch.version.cuda,
              "configuration": CONTROL, "status": "failed", "workloads": {}}
    started = perf_counter()
    try:
        time_group(base, jobs["short"], args.scratch, pad, device, CONTROL)
        for name, group in jobs.items():
            summary = report["workloads"][name] = {"unprofiled": timed(base, group, args.scratch, pad, device)}
            write(output, report)
            summary["profile"] = profile_ticks(base, group, args.scratch, pad, device,
                                               args.output / f"trace-{device.index}-{name}.json.gz")
            write(output, report)
            print(name, summary["unprofiled"]["useful_tokens_per_second"], summary["profile"]["kernel_count"], flush=True)
        report["status"] = "passed"
    finally:
        report["seconds"] = perf_counter() - started
        write(output, report)


if __name__ == "__main__":
    main()
