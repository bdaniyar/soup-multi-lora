"""Controlled real-model profiling without benchmark data or a network dependency."""

import argparse
import math
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from soup_lora.data import PrepareExamples
from soup_lora.routing import SharedModel
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, JobRequest
from soup_lora.shared_training import SharedCompletion, SharedTrainer
from soup_lora.training import SingleAdapterTrainer

from .phase3_experiment import compare, eval_loss, payload, reload, train_shared, write
from .phase31_numerics import garbage


def prepare_jobs(prepare, definitions):
    jobs = {}
    for name, rank, targets, count, batch, length, seed in definitions:
        body = payload(name, seed, rank, sorted(targets), count=count, batch=batch, long=length >= 512)
        body["train"]["max_len"] = length
        request = JobRequest.model_validate(body)
        jobs[name] = (request, prepare(request))
    return jobs


def parity(base, snapshot, prepare, scratch, pad, device, report, *, causal=False):
    fixtures = [("a", 4, {"q_proj", "v_proj"}, 5, 2, 128, 22),
                ("b", 8, ATTENTION_TARGETS, 7, 3, 128, 245)]
    jobs = prepare_jobs(prepare, fixtures)
    route = SharedModel(base)
    try:
        initial = {
            name: {k: p.detach().cpu().clone() for k, p in route.new_adapter(job.lora, job.train.seed).named_parameters()}
            for name, (job, _) in jobs.items()
        }
    finally:
        route.close()
    result = {}
    report["cases"] = result
    observation = {}
    cases = (
        ("full", {}, jobs),
        ("selected", {"supervised_head": True}, jobs),
        ("neighbor_changed", {"supervised_head": True},
         {"a": jobs["a"], "b": (jobs["b"][0], garbage(jobs["b"][1]))}),
        ("selected_fused", {"supervised_head": True, "fused_adamw": True}, jobs),
    )
    if causal:
        selected = {"supervised_head": True}
        fast = {**selected, "causal_sdpa": True}
        cases = (
            ("selected", selected, jobs),
            ("causal", fast, jobs),
            ("neighbor_changed", fast, {"a": jobs["a"], "b": (jobs["b"][0], garbage(jobs["b"][1]))}),
        )
    for name, flags, data in cases:
        series, losses, paths, batches, details = train_shared(
            base, snapshot, data, initial, scratch, name, pad, device, **flags)
        held = {}
        for owner, (req, _) in jobs.items():
            hold_req = JobRequest.model_validate(payload("independent-holdout-" + owner, 192,
                                                         req.lora.r, req.lora.targets, count=3))
            model, _ = reload(base, paths[owner], scratch / f"{name}-{owner}-reload", req)
            held[owner] = eval_loss(model, prepare(hold_req), pad, device)
            assert math.isfinite(held[owner])
            base = model.unload()
            del model
        if causal:
            reference_name = "causal" if name == "neighbor_changed" else "selected"
        else:
            reference_name = "selected" if name in ("neighbor_changed", "selected_fused") else "full"
        observation[name] = (series, losses, held, batches)
        ref, ref_losses, ref_held, ref_batches = observation[reference_name]
        assert [(entry["assignments"], entry["sequences"], entry["padded_tokens"]) for entry in batches] == [
            (entry["assignments"], entry["sequences"], entry["padded_tokens"]) for entry in ref_batches]
        owners = ("a",) if name == "neighbor_changed" else data
        result[name] = {
            "comparison": {key: compare(series[key], ref[key], losses[key], ref_losses[key], held[key], ref_held[key])
                           for key in owners},
            "PEFT_reloaded": len(data),
            "batches": batches, "training": details,
        }
    assert not any(result["neighbor_changed"]["comparison"]["a"]["maxima"].values()), result["neighbor_changed"]
    # Head-only changes evaluation shape. Track all comparisons, including gradient limits.
    limits = {"loss": .02, "raw_gradient": .05, "clipped_gradient": .05,
              "weight": .0012, "moment": .1, "heldout": .03}
    report["limits"] = limits
    report["threshold_failures"] = [
        (case, adapter, key, value, limits[key])
        for case in (("causal",) if causal else ("selected", "selected_fused"))
        for adapter, metrics in result[case]["comparison"].items()
        for key, value in metrics["maxima"].items() if value > limits[key]
    ]


def time_group(base, jobs, scratch, pad, device, settings, *, profile=False, observe_planner=False):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    traces = []
    losses = {name: [] for name in jobs}
    commits = {name: [] for name in jobs}
    planner_seconds = []
    trainer = SharedTrainer(scratch, device, pad, base=base, profile=profile,
                            record_batch=traces.append, **settings)
    clock_events = {"head": [], "ce": []}
    starts = []

    def record_commit(owner, loss):
        losses[owner].append(loss)
        if observe_planner:
            commits[owner].append({"seconds": perf_counter() - before, "physical_pass": len(traces) + 1})

    plan = trainer._plan

    def measured_plan():
        started = perf_counter()
        rows = plan()
        planner_seconds.append(perf_counter() - started)
        return rows

    def start_head(*_):
        marker = torch.cuda.Event(enable_timing=True)
        marker.record()
        starts.append(marker)
    def end_head(*_):
        marker = torch.cuda.Event(enable_timing=True)
        marker.record()
        clock_events["head"].append((starts.pop(), marker))
    kernel = F.cross_entropy
    def measured_ce(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = kernel(*args, **kwargs)
        end.record()
        clock_events["ce"].append((start, end))
        return result

    handles = []
    try:
        for name, (req, rows) in jobs.items():
            progress = (lambda loss, owner=name: record_commit(owner, loss)) if observe_planner else losses[name].append
            trainer.admit(name, req, rows, scratch / f"{name}.tar", progress, tier=getattr(req, "tier", "batch"))
        if observe_planner:
            trainer._plan = measured_plan
        if profile:
            handles = [base.lm_head.register_forward_pre_hook(start_head),
                       base.lm_head.register_forward_hook(end_head)]
            instrument = patch.object(F, "cross_entropy", measured_ce)
        else:
            from contextlib import nullcontext
            instrument = nullcontext()
        before = perf_counter()
        completed = {}
        with instrument:
            while trainer.active:
                for done in trainer.tick():
                    assert isinstance(done, SharedCompletion), done
                    completed[done.assignment] = done
        torch.cuda.synchronize(device)
        seconds = perf_counter() - before
        expected = {name: math.ceil(len(rows) / req.train.batch_size) * req.train.epochs
                    for name, (req, rows) in jobs.items()}
        assert {key: done.steps for key, done in completed.items()} == expected
        result = {
            "seconds": seconds, "steps": expected,
            "useful_tokens": sum(entry["useful_tokens"] for entry in traces),
            "padded_tokens": sum(entry["padded_tokens"] for entry in traces),
            "supervised_tokens": sum(entry["supervised_tokens"] for entry in traces),
            "physical_passes": len(traces),
            "participants_per_batch": dict(Counter(len(entry["assignments"]) for entry in traces)),
            "retries": sum(done.report["retries"] for done in completed.values()),
            "oom_retries": sum(done.report["oom_retries"] for done in completed.values()),
            "export_seconds": sum(done.report["export_seconds"] for done in completed.values()),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        result["useful_tokens_per_second"] = result["useful_tokens"] / seconds
        result["supervised_tokens_per_second"] = result["supervised_tokens"] / seconds
        if observe_planner:
            assert {key: len(series) for key, series in commits.items()} == expected
            result.update(
                planner_calls=len(planner_seconds), planner_cpu_seconds=sum(planner_seconds), commits=commits,
                forward_calls=sum(entry["forward_calls"] for entry in traces),
                backward_calls=sum(entry["backward_calls"] for entry in traces),
                participation={key: {field: done.report[field] for field in ("physical_batches", "shared_batches")}
                               for key, done in completed.items()},
            )
        if profile:
            result["wall_timing_profile_seconds"] = {
                name: sum(row[name] for row in traces) for name in
                ("forward_seconds", "backward_seconds", "optimizer_and_export_seconds")
            }
            result["cuda_events_seconds"] = {
                name: sum(start.elapsed_time(end) for start, end in markers) / 1000
                for name, markers in clock_events.items()
            }
        result["final_train_loss"] = {name: items[-1] for name, items in losses.items()}
        return result
    finally:
        for handle in handles:
            handle.remove()
        trainer.model.close()
        for name in jobs:
            (scratch / f"{name}.tar").unlink(missing_ok=True)


def sweep(base, prepare, scratch, pad, device, report, *, reverse=False):
    short = prepare_jobs(prepare, [
        (str(i), (8, 16, 4, 16)[i], ALL_TARGETS if i % 2 else ATTENTION_TARGETS, 19, (8, 4, 3, 6)[i], 128, 153+i)
        for i in range(4)
    ])
    medium = prepare_jobs(prepare, [
        (str(i), 8+i*4, ALL_TARGETS if i % 2 else ATTENTION_TARGETS, 17, (8, 4, 3, 6)[i], 384, 301+i)
        for i in range(4)
    ])
    heavy = prepare_jobs(prepare, [
        ("long", 64, ALL_TARGETS, 6, 4, 1024, 283),
        ("short", 8, ATTENTION_TARGETS, 13, 4, 128, 64),
    ])
    # Make the medium fixture exercise length filtering even though requested lengths are much longer.
    from soup_lora.data import EncodedExample
    medium = {
        key: (req, tuple(EncodedExample(
            row.input_ids[:10] + (200,) * (32 + i % 5 * 36) + row.input_ids[10:],
            row.labels[:10] + (-100,) * (32 + i % 5 * 36) + row.labels[10:],
        ) for i, row in enumerate(rows)))
        for key, (req, rows) in medium.items()
    }
    selected = {"supervised_head": True}
    actual = {**selected, "actual_lengths": True}
    configs = {
        "full_1024": {}, "selected_1024": selected, "actual_1024": actual,
        "actual_1536": {**actual, "token_budget": 1536},
        "actual_2048": {**actual, "token_budget": 2048},
        "actual_3072": {**actual, "token_budget": 3072},
        "actual_4096": {**actual, "token_budget": 4096},
        "length_2048": {**actual, "token_budget": 2048, "length_aware": True},
        "fused_2048": {**actual, "token_budget": 2048, "fused_adamw": True},
    }
    report["configurations"] = configs
    runs = report["runs"] = {}
    warmup = dict(list(short.items())[:2])
    time_group(base, warmup, scratch, pad, device, selected)
    for workload, jobs, variants in (
        ("short_2", dict(list(short.items())[:2]), ("full_1024", "selected_1024", "actual_2048", "fused_2048")),
        ("medium_2", dict(list(medium.items())[:2]), tuple(configs)),
        ("heavy_2", heavy, ("selected_1024", "actual_1536", "actual_2048", "actual_3072", "actual_4096")),
        ("medium_3", dict(list(medium.items())[:3]), ("actual_2048", "length_2048", "fused_2048")),
        ("medium_4", medium, ("actual_2048", "length_2048", "fused_2048")),
    ):
        runs[workload] = {}
        for name in reversed(variants) if reverse else variants:
            runs[workload][name] = time_group(base, jobs, scratch, pad, device, configs[name])
            print(workload, name, round(runs[workload][name]["seconds"], 3), flush=True)
            write(scratch.parent / f"sweep-partial-{device.index}.json", report)
    report["focused_profile"] = {
        name: time_group(base, dict(list(medium.items())[:2]), scratch, pad, device, configs[name], profile=True)
        for name in ("full_1024", "selected_1024", "actual_2048", "fused_2048")
    }


def tuning(base, snapshot, prepare, scratch, pad, device, report, *, reverse):
    from soup_lora.data import EncodedExample, collate

    parity(base, snapshot, prepare, scratch, pad, device, report, causal=True)
    control = {"supervised_head": True, "actual_lengths": True, "token_budget": 2048, "fused_adamw": True}
    variants = {
        "control": control,
        "causal": {**control, "causal_sdpa": True},
        "padding": {**control, "limit_padding": True, "length_aware": True},
        "both": {**control, "causal_sdpa": True, "limit_padding": True, "length_aware": True},
    }
    heavy = prepare_jobs(prepare, [
        ("heavy", 64, ALL_TARGETS, 12, 6, 1024, 283),
        ("medium", 16, ALL_TARGETS, 19, 6, 384, 693),
        ("short", 8, ATTENTION_TARGETS, 26, 8, 128, 64),
    ])
    for key, (request, rows) in heavy.items():
        extra = {"heavy": 370, "medium": 97, "short": 0}[key]
        heavy[key] = request, tuple(EncodedExample(
            row.input_ids[:10] + (200,) * (extra + i % 3 * (extra // 3)) + row.input_ids[10:],
            row.labels[:10] + (-100,) * (extra + i % 3 * (extra // 3)) + row.labels[10:],
        ) for i, row in enumerate(rows))
    short = prepare_jobs(prepare, [
        (str(i), 4+i*4, ATTENTION_TARGETS, 30, 2+i, 128, 302+i) for i in range(3)
    ])
    report["sdpa_dispatch"] = {}
    example_rows = tuple(heavy[name][1][0] for name in heavy)
    ids, mask, _ = collate(example_rows, pad, device)
    for causal in (False, True):
        router = SharedModel(base, causal_sdpa=causal)
        try:
            with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                router.forward((None,) * len(example_rows), input_ids=ids, attention_mask=None if causal else mask,
                               use_cache=False, decoder_only=True)
            report["sdpa_dispatch"][str(causal)] = {
                entry.key: entry.count for entry in profile.key_averages() if "scaled_dot_product" in entry.key
            }
        finally:
            router.close()

    report["configurations"] = variants
    report["runs"] = {}
    profile_keys = ("control", "causal")
    ordering = tuple(variants)
    for workload, jobs in (("mixed_lengths", heavy), ("short", short)):
        outcomes = report["runs"][workload] = {}
        time_group(base, jobs, scratch, pad, device, control)
        for key in reversed(ordering) if reverse else ordering:
            outcomes[key] = [time_group(base, jobs, scratch, pad, device, variants[key]) for _ in range(2)]
            write(scratch.parent / f"tuning-partial-{device.index}.json", report)
        report["runs"][workload + "_profile"] = {
            key: time_group(base, jobs, scratch, pad, device, variants[key], profile=True) for key in profile_keys
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("parity", "sweep", "tuning"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    prepare = PrepareExamples(tokenizer)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    base = SingleAdapterTrainer(args.snapshot, device, pad).base
    report = {"stage": args.stage, "device": args.device, "status": "failed"}
    before = perf_counter()
    try:
        if args.stage == "parity":
            parity(base, args.snapshot, prepare, args.scratch, pad, device, report)
        elif args.stage == "tuning":
            tuning(base, args.snapshot, prepare, args.scratch, pad, device, report, reverse=args.reverse)
        else:
            sweep(base, prepare, args.scratch, pad, device, report, reverse=args.reverse)
        report["status"] = "passed"
    finally:
        report["seconds"] = perf_counter() - before
        write(args.output / f"{args.stage}-{device.index}.json", report)


if __name__ == "__main__":
    main()
