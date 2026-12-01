"""Bounded numerical and higher-concurrency probes using independent synthetic inputs."""

import argparse
import math
import traceback
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from soup_lora.data import EncodedExample, IGNORE_INDEX, PrepareExamples, collate
from soup_lora.routing import SharedModel
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, JobRequest
from soup_lora.shared_training import SharedCompletion, SharedTrainer
from soup_lora.training import SingleAdapterTrainer, logical_batches, make_optimizer
from scripts.phase3_experiment import MIXED, distance, eval_loss, oracle, payload, reload, write


def stats(actual, reference):
    x, y = actual.double().flatten(), reference.double().flatten()
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    error = (x - y).norm().item()
    norm = y.norm().item()
    rms = norm / math.sqrt(y.numel())
    opposite = (x * y) < 0
    return {
        "count": y.numel(), "reference_l2": norm, "absolute_l2": error,
        "maximum_absolute": (x - y).abs().max().item(), "relative_l2": error / norm if norm else (None if error else 0.0),
        "reference_rms": rms, "difference_rms": error / math.sqrt(y.numel()),
        "opposite_signs": int(opposite.sum()),
        "opposite_above_one_percent_rms": int((opposite & (torch.maximum(x.abs(), y.abs()) > rms * .01)).sum()),
    }


def compare(actual, reference, detail=False):
    assert actual.keys() == reference.keys()
    report = stats(torch.cat([actual[name].flatten() for name in reference]),
                   torch.cat([reference[name].flatten() for name in reference]))
    if detail:
        report["tensors"] = {name: stats(actual[name], base) for name, base in reference.items()}
        layers = {}
        for name in reference:
            layer = name.split(".layers.", 1)[1].split(".", 1)[0]
            layers.setdefault(layer, []).append(name)
        report["layers"] = {
            layer: stats(torch.cat([actual[name].flatten() for name in names]),
                         torch.cat([reference[name].flatten() for name in names]))
            for layer, names in layers.items()
        }
    return report


def fixed_fixtures(prepare):
    a = JobRequest.model_validate(payload("canary", 3181, 8, ["q_proj", "v_proj"], batch=2, count=5, canary=True))
    b = JobRequest.model_validate(payload("neighbor", 969, 16, sorted(ATTENTION_TARGETS), batch=3, count=7))
    return [(job, prepare(job)) for job in (a, b)]


class Trace:
    def __init__(self, row, length):
        self.forward = {}
        self.backward = {}
        self.row = row
        self.length = length
        self.sdpa_count = 0

    def save(self, name, tensor, axis=1):
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        if not isinstance(tensor, torch.Tensor):
            return
        selection = [slice(None)] * tensor.ndim
        selection[0] = self.row
        selection[axis] = slice(0, self.length)
        key = tuple(selection)
        self.forward[name] = tensor.detach()[key].cpu().clone()
        if tensor.requires_grad:
            def save_grad(grad):
                self.backward[name] = grad.detach()[key].cpu().clone()
            tensor.register_hook(save_grad)

    def install(self, stack, base):
        for name, module in base.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            capture = leaf in ("embed_tokens", "lm_head", "norm") or "layers.0." in name or name.endswith("layers.0")
            if not capture:
                continue
            if leaf == "post_attention_layernorm":
                handle = module.register_forward_pre_hook(lambda _, args, key=name: self.save(key + ".input", args[0]))
                stack.callback(handle.remove)
            if isinstance(module, torch.nn.Linear) and leaf != "lm_head":
                handle = module.register_forward_hook(
                    lambda _, args, output, key=name: self.save(key + ".base", output), prepend=True,
                )
                stack.callback(handle.remove)
            handle = module.register_forward_hook(lambda _, args, output, key=name: self.save(key, output))
            stack.callback(handle.remove)
        sdpa = F.scaled_dot_product_attention

        def measured_sdpa(*args, **kwargs):
            out = sdpa(*args, **kwargs)
            if self.sdpa_count == 0:
                self.save("first_sdpa", out, axis=2)
            self.sdpa_count += 1
            return out
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", measured_sdpa))


def measure(route, owner, target, a_rows, b_rows, pad, device, *, extra_pad=0, trace=False):
    examples = (*a_rows, *b_rows)
    before = len(a_rows)
    assert len(b_rows) == 1
    owners = (owner,) * before + (target,)
    ids, mask, labels = collate(examples, pad, device)
    if extra_pad:
        ids = F.pad(ids, (0, extra_pad), value=pad)
        mask = F.pad(mask, (0, extra_pad), value=0)
        labels = F.pad(labels, (0, extra_pad), value=IGNORE_INDEX)
    scale = 128.0 if device.type == "cuda" else 1.0
    denominator = sum(row.supervised_tokens for row in b_rows)
    tensors = dict(target.named_parameters())
    other = tuple(owner.parameters()) if owner else ()
    instrument = Trace(before, len(b_rows[0].input_ids))
    with ExitStack() as scope:
        if trace:
            instrument.install(scope, route.base)
        logits = route.forward(owners, input_ids=ids, attention_mask=mask, use_cache=False).logits
        raw = F.cross_entropy(logits[before:, :-1].float().flatten(0, 1),
                              labels[before:, 1:].flatten(), reduction="sum", ignore_index=IGNORE_INDEX)
        grads = torch.autograd.grad(raw * (scale / denominator), (*tensors.values(), *other), allow_unused=True)
    return {
        "shape": list(ids.shape), "loss": raw.item()/denominator, "denominator": denominator,
        "gradient": {name: (grad.detach().float().cpu() / scale) for name, grad in zip(tensors, grads)},
        "cross_nonzero": sum(int(torch.count_nonzero(grad)) for grad in grads[len(tensors):] if grad is not None),
        "forward": instrument.forward, "backward": instrument.backward,
        "sdpa_calls": instrument.sdpa_count,
    }


def garbage(rows):
    return tuple(EncodedExample(tuple(
        128 + ((token * 11 + idx) % 255) if label == IGNORE_INDEX and idx >= 3 else token
        for idx, (token, label) in enumerate(zip(row.input_ids, row.labels, strict=True))
    ), row.labels) for row in rows)


def update(weights, moments, gradients, lr):
    parameters = {key: torch.nn.Parameter(value.clone()) for key, value in weights.items()}
    optimizer = make_optimizer(parameters.values(), lr)
    for name, parameter in parameters.items():
        parameter.grad = gradients[name].clone()
        optimizer.state[parameter] = {key: value.clone() for key, value in moments[name].items()}
    torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {
        "clipped": {name: p.grad for name, p in parameters.items()},
        "updates": {name: p.detach() - weights[name] for name, p in parameters.items()},
        "exp_avg": {name: optimizer.state[p]["exp_avg"] for name, p in parameters.items()},
        "exp_avg_sq": {name: optimizer.state[p]["exp_avg_sq"] for name, p in parameters.items()},
    }


def mem(device):
    if device.type != "cuda":
        return {}
    return {"allocated": torch.cuda.max_memory_allocated(device), "reserved": torch.cuda.max_memory_reserved(device)}


def fixed_layout(base, prepare, pad, device, report):
    (a, a_data), (b, b_data) = fixed_fixtures(prepare)
    a_rows, b_rows = (tuple(logical_batches(data, job.train.batch_size, job.train.epochs, job.train.seed))[-1]
                      for job, data in ((a, a_data), (b, b_data)))
    model, _, a_history, _ = oracle(base, a, a_data, pad, device)
    base = model.unload()
    del model
    model, _, b_history, losses = oracle(base, b, b_data, pad, device)
    base = model.unload()
    del model
    before = b_history[-2]
    route = SharedModel(base.train())
    aa = route.new_adapter(a.lora, a.train.seed)
    bb = route.new_adapter(b.lora, b.train.seed)
    aa.load_weights(a_history[-2]["weights"])
    bb.load_weights(before["weights"])

    def collect():
        return {
            "solo": measure(route, None, bb, (), b_rows, pad, device, trace=True),
            "disabled_neighbor": measure(route, None, bb, a_rows, b_rows, pad, device, trace=True),
            "enabled_neighbor": measure(route, aa, bb, a_rows, b_rows, pad, device),
            "replaced_neighbor": measure(route, aa, bb, garbage(a_rows), b_rows, pad, device),
            "more_solo_padding": measure(route, None, bb, (), b_rows, pad, device, extra_pad=32, trace=True),
            "repeated_solo": measure(route, None, bb, (), b_rows, pad, device),
        }

    def reduce(cases):
        solo = cases["solo"]
        solo_update = update(before["weights"], before["optimizer"], solo["gradient"], b.train.lr)
        results = {}
        for name, probe in cases.items():
            reference = cases["disabled_neighbor"] if name == "enabled_neighbor" else (
                cases["enabled_neighbor"] if name == "replaced_neighbor" else solo)
            new_update = update(before["weights"], before["optimizer"], probe["gradient"], b.train.lr)
            ref_update = solo_update if reference is solo else update(
                before["weights"], before["optimizer"], reference["gradient"], b.train.lr)
            results[name] = {
                "reference": next(key for key, value in cases.items() if value is reference),
                **{k: probe[k] for k in ("shape", "loss", "denominator", "cross_nonzero", "sdpa_calls")},
                "loss_delta": probe["loss"]-reference["loss"],
                "raw": compare(probe["gradient"], reference["gradient"], detail=name in
                               ("disabled_neighbor", "more_solo_padding")),
                **{key: compare(value, ref_update[key]) for key, value in new_update.items()},
                **{direction: [{"operation": key, **stats(probe[direction][key], value)}
                               for key, value in reference[direction].items() if key in probe[direction]]
                   for direction in ("forward", "backward")},
            }
        return results

    try:
        cases = collect()
        result = reduce(cases)
        report["fixed_checkpoint"] = result
        report["solo_vs_peft"] = compare(cases["solo"]["gradient"], b_history[-1]["unscaled"])
        report["peft_loss"] = losses[-1]
        report["previous_step"] = int(next(iter(before["optimizer"].values()))["step"].item())
        report["reference_gradient_by_step"] = [
            compare(step["unscaled"], step["unscaled"]) for step in b_history
        ]
        report["raw_bound"] = MIXED["raw_gradient"]
        report["observed_threshold_exceeded"] = result["disabled_neighbor"]["raw"]["relative_l2"] > MIXED["raw_gradient"]
        report["default_peak_bytes"] = mem(device)
        assert report["solo_vs_peft"]["maximum_absolute"] == 0
        for name in ("enabled_neighbor", "replaced_neighbor", "repeated_solo"):
            assert result[name]["raw"]["maximum_absolute"] == 0 and result[name]["cross_nonzero"] == 0, name
            assert result[name]["loss_delta"] == result[name]["updates"]["maximum_absolute"] == 0, name
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            if free < 8 * 2**30:
                report["fp32_control"] = {"status": "skipped", "free_bytes": free}
            else:
                del cases
                torch.cuda.reset_peak_memory_stats(device)
                base.float()
                solo = measure(route, None, bb, (), b_rows, pad, device, trace=True)
                shared = measure(route, None, bb, a_rows, b_rows, pad, device, trace=True)
                widened = reduce({"solo": solo, "disabled_neighbor": shared})
                report["fp32_control"] = {"status": "measured", "same_fp16_checkpoint_promoted": True,
                                          "peak_bytes": mem(device), "comparison": widened["disabled_neighbor"]}
    finally:
        route.close()


def fixtures(prepare):
    specs = ((4, ["q_proj", "v_proj"], 2, 5, 2), (8, sorted(ATTENTION_TARGETS), 3, 7, 1),
             (16, sorted(ALL_TARGETS), 4, 5, 1), (32, sorted(ALL_TARGETS), 2, 3, 1))
    result = {}
    for i, (rank, targets, batch, count, epochs) in enumerate(specs):
        data = payload(f"multi-{i}", 1263+i, rank, targets, batch=batch, count=count)
        data["train"]["epochs"] = epochs
        job = JobRequest.model_validate(data)
        result[str(i)] = (job, prepare(job))
    return result


def run_group(base, jobs, scratch, pad, device, suffix):
    paths = {}
    observations = {}
    progress = {name: [] for name in jobs}
    ledgers = {name: {} for name in jobs}
    trace = []

    def observe(ctx, phase):
        if phase == "updated":
            states = list(ctx.optimizer.state.values())
            assert all(state["exp_avg"].dtype == torch.float32 and state["exp_avg_sq"].dtype == torch.float32
                       and int(state["step"].item()) == ctx.step.number for state in states)
            observations[ctx.assignment] = {
                "step": ctx.step.number,
                "moment_pointers": {state[key].data_ptr() for state in states for key in ("exp_avg", "exp_avg_sq")},
            }
            pointers = [value["moment_pointers"] for value in observations.values()]
            assert len(set.union(*pointers)) == sum(map(len, pointers))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trainer = SharedTrainer(scratch, device, pad, base=base, profile=True,
                            record_batch=trace.append, observe_step=observe)
    original = trainer.backward

    def observed_backward(rows):
        for row in rows:
            ledgers[row.assignment].setdefault(row.step, []).append(row.index)
        return original(rows)

    trainer.backward = observed_backward
    try:
        contexts = {}
        for name, (job, rows) in jobs.items():
            paths[name] = scratch / f"{suffix}-{name}.tar"
            contexts[name] = trainer.admit(name, job, rows, paths[name], progress[name].append)
        if suffix == "original":
            rows = trainer._plan()
            trainer.turn = 0
            assert len({row.assignment for row in rows}) == len(jobs)
            owners = tuple(contexts[row.assignment].adapter for row in rows)
            ids, mask, labels = collate(tuple(row.example for row in rows), pad, device)
            logits = trainer.model.forward(owners, input_ids=ids, attention_mask=mask, use_cache=False).logits
            owners_order = tuple(contexts.values())
            cross = {}
            for ctx in owners_order:
                foreign = tuple(p for item in owners_order if item is not ctx for p in item.adapter.parameters())
                selected = [i for i, row in enumerate(rows) if row.assignment == ctx.assignment]
                own = F.cross_entropy(logits[selected, :-1].float().flatten(0, 1),
                                      labels[selected, 1:].flatten(), ignore_index=IGNORE_INDEX)
                gradients = torch.autograd.grad(own, foreign, allow_unused=True, retain_graph=ctx is not owners_order[-1])
                cross[ctx.assignment] = sum(int(torch.count_nonzero(g)) for g in gradients if g is not None)
            assert not any(cross.values()), cross
            del logits, own, gradients
        else:
            cross = None
        completed = {}
        while trainer.active:
            for event in trainer.tick():
                assert isinstance(event, SharedCompletion), event
                completed[event.assignment] = event.steps
        for name, (job, rows) in jobs.items():
            expected = list(logical_batches(tuple(range(len(rows))), job.train.batch_size, job.train.epochs, job.train.seed))
            assert completed[name] == len(expected) == observations[name]["step"] == len(progress[name])
            assert list(ledgers[name].values()) == [list(step) for step in expected]
        assert len(set(completed.values())) > 1
        assert any(len(item["assignments"]) == len(jobs) for item in trace)
        assert any(len(item["assignments"]) < len(jobs) for item in trace)
        return paths, progress, {
            "step_counts": completed, "cross_gradient_nonzero": cross,
            "steps_with_independent_fp32_adamw_moments": observations.keys() == jobs.keys(),
            "physical_batches": len(trace),
            "full_group_forward_backward_pairs": sum(len(item["assignments"]) == len(jobs) for item in trace),
            "first_full_group_trace": next(item for item in trace if len(item["assignments"]) == len(jobs)),
            "peak_bytes": mem(device),
        }
    finally:
        trainer.model.close()


def concurrency(base, prepare, pad, device, scratch, report):
    all_jobs = fixtures(prepare)
    controls = {}
    report["groups"] = controls
    for size in (3, 4):
        if size == 4 and device.type == "cuda" and (
            controls["3"]["training"]["peak_bytes"]["reserved"] > 10 * 2**30
            or torch.cuda.mem_get_info(device)[0] < 5 * 2**30
        ):
            controls["4"] = {"status": "skipped", "reason": "below predeclared headroom"}
            break
        target = {}
        controls[str(size)] = target
        jobs = dict(list(all_jobs.items())[:size])
        paths, losses, target["training"] = run_group(base, jobs, scratch, pad, device, "original")
        perturbed = {name: (job, rows if name == "0" else garbage(rows)) for name, (job, rows) in jobs.items()}
        updated_paths, new_losses, target["replacement"] = run_group(base, perturbed, scratch, pad, device, "perturbed")
        target["heldout"] = {}
        for name, (job, _) in jobs.items():
            held = prepare(JobRequest.model_validate(payload("independent-heldout", 462, job.lora.r,
                                                             job.lora.targets, count=2)))
            model, weights = reload(base, paths[name], scratch / f"reload-{size}-{name}", job)
            target["heldout"][name] = eval_loss(model, held, pad, device)
            assert math.isfinite(target["heldout"][name])
            base = model.unload()
            del model
            if name == "0":
                model, other = reload(base, updated_paths[name], scratch / f"reload-{size}-perturbed", job)
                delta = distance(weights, other)
                target["neighbor_replacement"] = {"unchanged_weight": delta, "identical_losses": losses[name] == new_losses[name]}
                assert delta["maximum_absolute"] == 0 and losses[name] == new_losses[name]
                base = model.unload()
                del model
        target["status"] = "passed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fixed", "concurrency"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    report = {"stage": args.stage, "device": args.device, "status": "failed"}
    try:
        device = torch.device(args.device)
        tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        base = SingleAdapterTrainer(args.snapshot, device, pad).base
        prepare = PrepareExamples(tokenizer)
        if args.stage == "fixed":
            fixed_layout(base, prepare, pad, device, report)
        else:
            concurrency(base, prepare, pad, device, args.scratch, report)
        report["status"] = "passed"
        print(f"{args.stage} passed", flush=True)
    except Exception:
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["seconds"] = perf_counter()-start
        write(args.output / f"{args.stage}.json", report)


if __name__ == "__main__":
    main()
