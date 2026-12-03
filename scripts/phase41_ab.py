"""Controlled timing, optimizer parity and scheduling checks on both T4s."""

import argparse
import math
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer

from soup_lora.data import PrepareExamples
from soup_lora.routing import SharedModel
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, JobRequest
from soup_lora.shared_training import SharedCompletion, SharedTrainer
from soup_lora.training import SingleAdapterTrainer

from .phase3_experiment import MIXED, compare, eval_loss, payload, reload, train_shared, write
from .phase31_numerics import garbage
from .phase4_experiment import prepare_jobs, time_group
from .phase41_profile import CONTROL, workloads


VARIANTS = {
    "control": CONTROL,
    "split": {**CONTROL, "split_routing": True},
    "grouped": {**CONTROL, "split_routing": True, "grouped_lora": True},
    "foreach": {**CONTROL, "split_routing": True, "foreach_unscale": True},
    "padding": {**CONTROL, "split_routing": True, "length_aware": True, "limit_padding": True},
    "unrestricted_cuda": {**CONTROL, "split_routing": True},
}


@contextmanager
def cuda_mode(variant):
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(variant != "unrestricted_cuda")
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(old)


def check_exact_intervention(same_layout, differences):
    assert same_layout, "physical layout changed during fixed-layout intervention"
    for owner, metrics in differences.items():
        for name, difference in metrics.items():
            assert difference == 0, (owner, name, difference)


def parities(base, snapshot, prepare, scratch, pad, device, report, *, variants=None,
             repeat_variant="split", output=None, third_rank=8, examples_per_adapter=6, batch_size=2,
             jobs=None):
    variants = VARIANTS if variants is None else variants
    jobs = jobs if jobs is not None else prepare_jobs(prepare, [
        ("a", 16, ALL_TARGETS, examples_per_adapter, batch_size, 128, 55),
        ("b", 16, ALL_TARGETS, examples_per_adapter, batch_size, 128, 63),
        ("c", third_rank, ATTENTION_TARGETS, examples_per_adapter, batch_size, 128, 125),
    ])
    router = SharedModel(base)
    try:
        for name, (req, _) in jobs.items():
            first = router.new_adapter(req.lora, req.train.seed)
            second = router.new_adapter(req.lora, req.train.seed)
            paired = zip(first.named_parameters(), second.named_parameters(), strict=True)
            for (key, a), (other, b) in paired:
                assert key == other and a.data_ptr() != b.data_ptr() and torch.equal(a, b)
    finally:
        router.close()
    same_shape = {**jobs, "b": (jobs["b"][0], garbage(jobs["b"][1]))}
    reference = None
    repeated = None
    repeat = repeat_variant + "_repeat"
    neighbor = repeat_variant + "_neighbor"
    for case in (*variants, repeat, neighbor):
        variant = repeat_variant if case in (repeat, neighbor) else case
        fixture = same_shape if case == neighbor else jobs
        with cuda_mode(variant):
            series, losses, paths, batches, details = train_shared(
                base, snapshot, fixture, None, scratch, case, pad, device, **variants[variant],
            )
        held = {}
        for name, (req, _) in jobs.items():
            heldout = JobRequest.model_validate(payload("holdout-" + name, 124, req.lora.r, req.lora.targets, count=3))
            reloaded, _ = reload(base, paths[name], scratch / f"{case}-{name}-reload", req)
            held[name] = eval_loss(reloaded, prepare(heldout), pad, device)
            assert math.isfinite(held[name])
            base = reloaded.unload()
            del reloaded
        signature = [(item["assignments"], item["sequences"], item["padded_tokens"]) for item in batches]
        current = (series, losses, held, signature)
        if case == "control":
            reference = current
        if case == repeat_variant:
            repeated = current
        comp = repeated if case in (repeat, neighbor) else reference
        owners = ("a", "c") if case == neighbor else tuple(jobs)
        differences = {name: compare(series[name], comp[0][name], losses[name], comp[1][name], held[name], comp[2][name])
                       ["maxima"] for name in owners}
        same_layout = comp[3] == signature
        failures = [(name, metric, value) for name, measured in differences.items() for metric, value in measured.items()
                    if value > MIXED[metric]]
        report["parity"][case] = {"same_layout": same_layout, "compared_to": repeat_variant if case in (repeat, neighbor) else "control",
                                   "threshold_failures": failures, "metrics": differences, "peft_reloads": len(held),
                                   "heldout_loss": held, "fresh_from_job_seed": True,
                                   "committed_steps": {name: len(steps) for name, steps in series.items()},
                                   "overflows": sum(summary["retries"] - summary["oom_retries"] for summary in details.values())}
        write(output or scratch.parent / f"ab-parity-{device.index}.json", report)
        if case in (repeat, neighbor):
            check_exact_intervention(same_layout, differences)


def kernel_count(base, jobs, scratch, pad, device, settings):
    traces = []
    trainer = SharedTrainer(scratch, device, pad, base=base, record_batch=traces.append, **settings)
    try:
        for name, (req, rows) in jobs.items():
            trainer.admit(name, req, rows, scratch / f"profile-{name}.tar", lambda _loss: None)
        trainer.tick()
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            trainer.tick()
        cuda_events = [event for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
        assert cuda_events
        return {"gpu_events": len(cuda_events), "gpu_event_names": dict(Counter(e.name for e in cuda_events).most_common(12)),
                "physical_batch": traces[-1]}
    finally:
        trainer.model.close()


def queue_experiment(base, jobs, scratch, pad, device, prioritized, *, settings=None, capacity=3):
    traces, committed = [], []
    pending = list(jobs.items())
    admitted = {}
    finished = {}
    reports = []
    start = perf_counter()
    trainer = SharedTrainer(scratch, device, pad, base=base, record_batch=traces.append,
                            **(VARIANTS["split"] if settings is None else settings), prioritize_steps=prioritized)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        while trainer.active or pending:
            while len(trainer.active) < capacity and pending:
                name, (req, rows) = pending.pop(0)
                tier = "fast" if name.startswith("fast") else "batch"
                admitted[name] = perf_counter() - start
                trainer.admit(name, req, rows, scratch / f"queue-{name}.tar",
                              lambda loss, owner=name: committed.append((owner, perf_counter() - start, loss)), tier=tier)
            for done in trainer.tick():
                assert isinstance(done, SharedCompletion), done
                finished[done.assignment] = perf_counter() - start
                reports.append(done.report)
        assert len(finished) == len(jobs)
        torch.cuda.synchronize(device)
        return {"seconds": perf_counter() - start, "admitted": admitted, "finished": finished, "commits": committed,
                "physical_passes": len(traces), "padded_tokens": sum(item["padded_tokens"] for item in traces),
                "useful_tokens": sum(item["useful_tokens"] for item in traces),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "retries": sum(record["retries"] for record in reports)}
    finally:
        trainer.model.close()


def synthetic_queue(prepare):
    return prepare_jobs(prepare, [("batch-long", 32, ALL_TARGETS, 14, 5, 1024, 717),
                                  ("batch-mid", 16, ALL_TARGETS, 15, 4, 256, 141),
                                  ("fast-small", 8, ATTENTION_TARGETS, 12, 3, 128, 33),
                                  ("batch-small", 4, ATTENTION_TARGETS, 16, 2, 128, 841)])


def confirm_combination(base, snapshot, prepare, scratch, output, pad, device):
    layout = {**CONTROL, "limit_padding": True, "length_aware": True}
    candidate = {**layout, "split_routing": True, "grouped_lora": True}
    variants = {"control": layout, "candidate": candidate}
    report = {"device": str(device), "configuration": variants, "status": "failed", "runs": {}, "parity": {}}
    started = perf_counter()
    try:
        recovery = report["split_recovery"] = {"parity": {}}
        parities(base, snapshot, prepare, scratch / "split-recovery", pad, device, recovery,
                 variants={"control": VARIANTS["split"]}, repeat_variant="control",
                 output=output.with_name(f"split-recovery-{device.index}.json"))
        write(output, report)
        fixtures = workloads(prepare)
        time_group(base, fixtures["short"], scratch, pad, device, CONTROL)
        for fixture, jobs in fixtures.items():
            timed = report["runs"][fixture] = {}
            order = ("baseline", "candidate") if device.index == 0 else ("candidate", "baseline")
            for name in order:
                timed[name] = time_group(base, jobs, scratch, pad, device, CONTROL if name == "baseline" else candidate)
                write(output, report)
        queue = synthetic_queue(prepare)
        report["scheduling"] = {str(priority): queue_experiment(base, queue, scratch, pad, device,
                                                                priority, settings=candidate)
                                for priority in ((False, True) if device.index == 0 else (True, False))}
        write(output, report)
        parities(base, snapshot, prepare, scratch, pad, device, report, variants=variants,
                 repeat_variant="candidate", output=output)
        assert all(x["same_layout"] and not x["threshold_failures"] for x in report["parity"].values()), report["parity"]
        report["status"] = "passed"
    finally:
        report["seconds"] = perf_counter() - started
        write(output, report)


def capacity_workloads(prepare):
    fixtures = {}
    for name, owners, batch, count, limit, repeats in (
        ("short", 4, 16, 21, 128, 2), ("medium", 3, 8, 17, 256, 13), ("long", 2, 4, 9, 1024, 60),
    ):
        jobs = fixtures[name] = {}
        for owner in range(owners):
            key = f"{name}-{owner}"
            body = payload(key, 73 + owner, 16, sorted(ALL_TARGETS), count=count, batch=batch)
            body["train"]["max_len"] = limit
            for i, example in enumerate(body["examples"]):
                example["input"] = "A stone marker stands beside the channel. " * (repeats + i % 2)
            request = JobRequest.model_validate(body)
            jobs[key] = (request, prepare(request))
    return fixtures


def capacity_trial(base, snapshot, prepare, scratch, output, pad, device):
    combined = {**CONTROL, "split_routing": True, "grouped_lora": True,
                "limit_padding": True, "length_aware": True}
    contiguous = {**combined, "contiguous_lora": True}
    report = {"device": str(device), "status": "failed", "options": combined, "routing": {}, "capacity": {}, "parity": {}}
    started = perf_counter()
    try:
        fixtures = workloads(prepare)
        time_group(base, fixtures["short"], scratch, pad, device, combined)
        order = ("grouped", "contiguous") if device.index == 0 else ("contiguous", "grouped")
        for fixture, jobs in fixtures.items():
            timed = report["routing"][fixture] = {}
            for name in order:
                settings = contiguous if name == "contiguous" else combined
                timed[name] = time_group(base, jobs, scratch, pad, device, settings)
            write(output, report)
        report["kernel_profiles"] = {name: kernel_count(base, fixtures["homogeneous"], scratch, pad, device, settings)
                                     for name, settings in (("grouped", combined), ("contiguous", contiguous))}
        write(output, report)
        for name, jobs in capacity_workloads(prepare).items():
            rows = [row for _, job_rows in jobs.values() for row in job_rows]
            maximum = max(len(row.input_ids) for row in rows)
            trial = report["capacity"][name] = {"resident_adapters": len(jobs), "rank": 16, "targets": sorted(ALL_TARGETS),
                "min_length": min(len(row.input_ids) for row in rows), "max_length": maximum,
                "supervised_tokens": sum(row.supervised_tokens for row in rows), "runs": {}}
            for budget in ((1536, 2048) if device.index == 0 else (2048, 1536)):
                trial["runs"][str(budget)] = time_group(base, jobs, scratch, pad, device, {**combined, "token_budget": budget})
            standard = trial["runs"]["2048"]
            # This is a controlled pilot on identical resident adapters and rows.
            # Scale the entire measured peak, including the base and AdamW, conservatively.
            free, total = torch.cuda.mem_get_info(device)
            stats = torch.cuda.memory_stats(device)
            reserved = stats["reserved_bytes.all.current"]
            inactive = stats["inactive_split_bytes.all.current"]
            available = free + max(0, reserved - inactive)
            projected = (3 * standard["peak_allocated_bytes"] + 1) // 2
            trial["memory_gate"] = {"total": total, "free": free, "reserved": reserved,
                "allocated": stats["allocated_bytes.all.current"], "inactive_split": inactive,
                "projected_peak": projected, "available_less_fragmentation": available, "margin": 2 * 2**30}
            if maximum <= 256 and projected + 2 * 2**30 <= available:
                trial["runs"]["3072"] = time_group(base, jobs, scratch, pad, device, {**combined, "token_budget": 3072})
            write(output, report)
        parities(base, snapshot, prepare, scratch, pad, device, report,
                 variants={"control": combined, "contiguous": contiguous},
                 repeat_variant="contiguous", output=output, third_rank=16)
        assert all(x["same_layout"] and not x["threshold_failures"] for x in report["parity"].values())
        report["status"] = "passed"
    finally:
        report["seconds"] = perf_counter() - started
        write(output, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--confirm-combination", action="store_true")
    parser.add_argument("--capacity-trial", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = SingleAdapterTrainer(args.snapshot, device, pad).base
    prepare = PrepareExamples(tokenizer)
    if args.capacity_trial:
        capacity_trial(base, args.snapshot, prepare, args.scratch, args.output / f"capacity-{device.index}.json", pad, device)
        return
    if args.confirm_combination:
        confirm_combination(base, args.snapshot, prepare, args.scratch,
                            args.output / f"combination-{device.index}.json", pad, device)
        return
    output = args.output / f"ab-{device.index}.json"
    report = {"device": args.device, "configuration": VARIANTS, "status": "failed", "runs": {}, "parity": {}}
    started = perf_counter()
    try:
        work = workloads(prepare)
        extra = prepare_jobs(prepare, [("medium-3", 16, ALL_TARGETS, 14, 4, 256, 69)])
        cases = {**work, "homogeneous_2": dict(list(work["homogeneous"].items())[:2]),
                 "homogeneous_4": {**work["homogeneous"], **extra}}
        time_group(base, work["short"], args.scratch, pad, device, CONTROL)
        for name, jobs in cases.items():
            variants = tuple(VARIANTS) if name in work else ("control", "split", "grouped")
            result = report["runs"][name] = {}
            for variant in variants if device.index == 0 else reversed(variants):
                with cuda_mode(variant):
                    result[variant] = time_group(base, jobs, args.scratch, pad, device, VARIANTS[variant])
                print(name, variant, result[variant]["useful_tokens_per_second"], flush=True)
                write(output, report)
        report["kernel_profiles"] = {name: {variant: kernel_count(base, work[name], args.scratch, pad, device, VARIANTS[variant])
                                             for variant in ("control", "split", "grouped")}
                                     for name in ("homogeneous", "mixed")}
        write(output, report)
        queued = synthetic_queue(prepare)
        report["scheduling"] = {str(prioritized): queue_experiment(base, queued, args.scratch, pad, device, prioritized)
                                for prioritized in ((False, True) if device.index == 0 else (True, False))}
        write(output, report)
        parities(base, args.snapshot, prepare, args.scratch, pad, device, report)
        report["status"] = "passed"
    finally:
        report["seconds"] = perf_counter() - started
        write(output, report)


if __name__ == "__main__":
    main()
