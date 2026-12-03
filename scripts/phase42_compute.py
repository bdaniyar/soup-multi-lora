"""Compare Phase 4.2 routing and compute precision on the same synthetic jobs."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer

from soup_lora.data import PrepareExamples
from soup_lora.routing import SharedModel
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, JobRequest
from soup_lora.training import SingleAdapterTrainer

from .phase3_experiment import MIXED, payload, write
from .phase4_experiment import time_group
from .phase41_ab import kernel_count, parities, queue_experiment
from .phase41_profile import CONTROL, workloads

BASELINE = {**CONTROL, "split_routing": True, "grouped_lora": True, "limit_padding": True, "length_aware": True}
OPTIONS = {
    "control": BASELINE,
    "selective": {**BASELINE, "selective_contiguous": True},
    "a-fp16": {**BASELINE, "lora_compute": "a-fp16"},
    "ab-fp16": {**BASELINE, "lora_compute": "ab-fp16"},
}
RESIDUAL_OPTIONS = {
    "control": BASELINE,
    "fused-residual": {**BASELINE, "fused_residual": True},
    "selective-fused": {**OPTIONS["selective"], "fused_residual": True},
}
JOINED_OPTIONS = {
    "control": OPTIONS["selective"],
    "joined": {**OPTIONS["selective"], "join_residuals": True},
}
PLANNER_OPTIONS = {
    "control": OPTIONS["selective"],
    "lookahead": {**OPTIONS["selective"], "shape_lookahead": True},
}


def uneven_jobs(prepare, count):
    jobs = {}
    for name, rank, targets, repeat in (
        ("a", 16, ALL_TARGETS, (2, 3, 19, 26)),
        ("b", 16, ALL_TARGETS, (10, 30, 22, 9)),
        ("c", 8, ATTENTION_TARGETS, (3, 5, 33, 4)),
    ):
        data = payload(name, 233 + rank, rank, sorted(targets), count=count, batch=4)
        data["train"]["max_len"] = 512
        for index, row in enumerate(data["examples"]):
            row["input"] += " The reading remained within the expected seasonal range." * repeat[index % len(repeat)]
        request = JobRequest.model_validate(data)
        jobs[name] = (request, prepare(request))
    return jobs


def lora_kernel_probe(base, device, mode):
    model = SharedModel(base, lora_compute=mode)
    try:
        source = torch.randn((3, 512, 1024), device=device, dtype=torch.float16) * 0.01
        weights = [torch.randn(shape, device=device, dtype=torch.float32).mul_(0.01).requires_grad_()
                   for shape in ((3, 16, 1024), (3, 3072, 16))]
        for _ in range(2):
            model._residual(model._batched_linear, source, *weights).sum().backward()
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as measured:
            model._residual(model._batched_linear, source, *weights).sum().backward()
        kernels = Counter(event.name for event in measured.events()
                          if event.device_type == torch.autograd.DeviceType.CUDA)
        assert kernels and all(w.grad.dtype == torch.float32 and torch.isfinite(w.grad).all() for w in weights)
        return dict(kernels)
    finally:
        model.close()


def run(snapshot, output, scratch, device, *, trial="precision"):
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    prepare = PrepareExamples(tokenizer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = SingleAdapterTrainer(snapshot, device, pad).base
    fixtures = workloads(prepare)
    if trial == "planner":
        fixtures["uneven"] = uneven_jobs(prepare, 16)
    options = {"precision": OPTIONS, "residual": RESIDUAL_OPTIONS, "joined": JOINED_OPTIONS,
               "planner": PLANNER_OPTIONS}[trial]
    report = {
        "device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda, "settings": options,
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "bounds": MIXED, "timing": {}, "kernels": {}, "parity": {}, "capacity": {},
    }
    order = tuple(options) if device.index == 0 else tuple(reversed(options))
    time_group(base, fixtures["short"], scratch, pad, device, BASELINE)
    for fixture, jobs in fixtures.items():
        report["timing"][fixture] = {}
        for name in order:
            report["timing"][fixture][name] = time_group(base, jobs, scratch, pad, device, options[name])
            write(output, report)
    for name in order:
        fixture = {"joined": "mixed", "planner": "uneven"}.get(trial, "homogeneous")
        report["kernels"][name] = kernel_count(base, fixtures[fixture], scratch, pad, device, options[name])
        if trial == "precision":
            report["kernels"][name]["isolated_lora"] = lora_kernel_probe(
                base, device, options[name].get("lora_compute", "fp32")
            )
        write(output, report)
    if trial == "precision":
        short_jobs = {f"{prefix}-{name}": job for prefix in ("wave-a", "wave-b")
                      for name, job in fixtures["short"].items()}
        for capacity in ((2, 3, 4) if device.index == 0 else (4, 3, 2)):
            report["capacity"][str(capacity)] = queue_experiment(
                base, short_jobs, scratch, pad, device, False, settings=BASELINE, capacity=capacity
            )
    write(output, report)
    for name in order:
        if name == "control":
            continue
        details = {"parity": {}}
        case_output = output.with_name(f"{output.stem}-{name}.json")
        try:
            parities(base, snapshot, prepare, scratch / name, pad, device, details,
                     variants={"control": options["control"], name: options[name]}, repeat_variant=name,
                     output=case_output, third_rank=16 if name in ("selective", "selective-fused") else 8,
                     examples_per_adapter=12, batch_size=4,
                     jobs=uneven_jobs(prepare, 12) if trial == "planner" else None)
            details["passed"] = all(
                not row["threshold_failures"] and (row["same_layout"] or name == "lookahead")
                for row in details["parity"].values()
            )
        except (AssertionError, RuntimeError) as error:
            details.update(passed=False, failure=str(error))
        report["parity"][name] = details
        write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", required=True)
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument("--residual-trial", action="store_true")
    trial.add_argument("--joined-trial", action="store_true")
    trial.add_argument("--planner-trial", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True)
    trial = next((name for name in ("residual", "joined", "planner") if getattr(args, f"{name}_trial")), "precision")
    run(args.snapshot, args.output / f"compute-{args.device[-1]}.json", args.scratch, torch.device(args.device), trial=trial)
