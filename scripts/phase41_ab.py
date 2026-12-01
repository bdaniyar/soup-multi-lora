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
             repeat_variant="split", output=None):
    variants = VARIANTS if variants is None else variants
    jobs = prepare_jobs(prepare, [
        ("a", 16, ALL_TARGETS, 6, 2, 128, 55),
        ("b", 16, ALL_TARGETS, 6, 2, 128, 63),
        ("c", 8, ATTENTION_TARGETS, 6, 2, 128, 125),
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
                                   "committed_steps": {name: len(steps) for name, steps in series.items()}}
        write(output or scratch.parent / f"ab-parity-{device.index}.json", report)
        if case in (repeat, neighbor):
            check_exact_intervention(same_layout, differences)


def kernel_count(base, jobs, scratch, pad, device, variant):
    traces = []
    trainer = SharedTrainer(scratch, device, pad, base=base, record_batch=traces.append, **VARIANTS[variant])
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


def queue_experiment(base, jobs, scratch, pad, device, prioritized, *, settings=None):
    traces, committed = [], []
    pending = list(jobs.items())
    admitted = {}
    finished = {}
    start = perf_counter()
    trainer = SharedTrainer(scratch, device, pad, base=base, record_batch=traces.append,
                            **(VARIANTS["split"] if settings is None else settings), prioritize_steps=prioritized)
    try:
        while trainer.active or pending:
            while len(trainer.active) < 3 and pending:
                name, (req, rows) = pending.pop(0)
                tier = "fast" if name.startswith("fast") else "batch"
                admitted[name] = perf_counter() - start
                trainer.admit(name, req, rows, scratch / f"queue-{name}.tar",
                              lambda loss, owner=name: committed.append((owner, perf_counter() - start, loss)), tier=tier)
            for done in trainer.tick():
                assert isinstance(done, SharedCompletion), done
                finished[done.assignment] = perf_counter() - start
        assert len(finished) == len(jobs)
        torch.cuda.synchronize(device)
        return {"seconds": perf_counter() - start, "admitted": admitted, "finished": finished, "commits": committed,
                "physical_passes": len(traces), "padded_tokens": sum(item["padded_tokens"] for item in traces)}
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--confirm-combination", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = SingleAdapterTrainer(args.snapshot, device, pad).base
    prepare = PrepareExamples(tokenizer)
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
        report["kernel_profiles"] = {name: {variant: kernel_count(base, work[name], args.scratch, pad, device, variant)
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
