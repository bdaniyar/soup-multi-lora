import copy
import math
import tarfile
from pathlib import Path

import pytest
import torch
from peft import PeftModel, get_peft_model_state_dict
from torch.nn import functional as F

from soup_lora.archive import ADAPTER_FILES, validate_archive
from soup_lora.data import EncodedExample, collate
from soup_lora.routing import GroupedResidual, SharedModel
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, LoraSpec, TrainingRequest
from soup_lora.shared_training import SharedCompletion, SharedTrainer
from soup_lora.training import attach_adapter
from test_training import CPU, ROWS, tiny_base


def spec(rank, targets):
    return LoraSpec(r=rank, alpha=2 * rank, targets=sorted(targets))


def job(rank, targets, *, seed=13, batch=2, epochs=1, lr=1e-4):
    return TrainingRequest.model_validate({
        "lora": spec(rank, targets).model_dump(),
        "train": {"seed": seed, "max_len": 128, "epochs": epochs, "batch_size": batch, "lr": lr},
    })


def params(adapter):
    return {name: p.detach().clone() for name, p in adapter.named_parameters()}


def close(a, b, *, atol=1e-6, rtol=1e-4):
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], atol=atol, rtol=rtol, msg=name)


def logits(model, owners, rows):
    ids, mask, _ = collate(rows, 0, CPU)
    return model.forward(owners, input_ids=ids, attention_mask=mask, use_cache=False).logits


def finish(trainer):
    events = []
    for _ in range(60):
        if not trainer.active:
            return events
        events.extend(trainer.tick())
    raise AssertionError("test training did not terminate")


def test_interleaved_routing_matches_peft_and_has_no_cross_gradient(tmp_path):
    base = tiny_base()
    oracle_base = copy.deepcopy(base)
    shared = SharedModel(base)
    a = shared.new_adapter(spec(4, {"q_proj", "v_proj"}), 13)
    b = shared.new_adapter(spec(16, ALL_TARGETS), 31)
    inactive = shared.new_adapter(spec(8, ATTENTION_TARGETS), 28)
    peft = attach_adapter(oracle_base, a.spec, 13)
    close(params(a), get_peft_model_state_dict(peft, save_embedding_layers=False), atol=0, rtol=0)
    with torch.no_grad():
        for _, tail in (*a.weights.values(), *b.weights.values()):
            tail.fill_(0.05)
    peft_weights = {name.replace(".default", ""): p for name, p in peft.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for name, value in a.named_parameters():
            peft_weights[name].copy_(value)
    physical = (*ROWS, ROWS[0])
    ids, mask, labels = collate(physical, 0, CPU)
    mixed = logits(shared, (a, b, a, None), physical)
    reference = peft(input_ids=ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(mixed[::2], reference[::2], atol=1e-6, rtol=1e-5)
    base_only = base(input_ids=ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(mixed[3], base_only[3], atol=1e-6, rtol=1e-5)
    loss_b = F.cross_entropy(mixed[1, :-1], labels[1, 1:], ignore_index=-100)
    cross = torch.autograd.grad(loss_b, (*a.parameters(), *inactive.parameters()), allow_unused=True, retain_graph=True)
    assert all(grad is None or not torch.count_nonzero(grad) for grad in cross)
    loss_b.backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in b.parameters())
    assert all(p.grad is None for p in inactive.parameters())
    assert all(p.grad is None and not p.requires_grad for p in base.parameters())

    archive = tmp_path / "b.tar"
    b.export(archive)
    with tarfile.open(archive) as tar:
        assert [member.name for member in tar.getmembers()] == list(ADAPTER_FILES)
        assert all(member.isfile() for member in tar.getmembers())
        tar.extractall(tmp_path / "extracted", filter="data")
    loaded = PeftModel.from_pretrained(tiny_base(), tmp_path / "extracted")
    close(params(b), get_peft_model_state_dict(loaded, save_embedding_layers=False), atol=0, rtol=0)
    out = loaded(input_ids=ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(mixed[1], out[1], atol=1e-6, rtol=1e-5)
    assert loaded.peft_config["default"].base_model_name_or_path == "Qwen/Qwen3-0.6B"


def test_routing_preserves_fp64_base_and_analytical_adapter_derivative():
    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)

        def forward(self, input_ids):
            return self.q_proj(input_ids)

    model = SharedModel(Projection())
    adapter = model.new_adapter(spec(4, {"q_proj", "v_proj"}), 38)
    x = torch.tensor([[0.5, 0.25], [2.0, -1.0]], dtype=torch.float64)
    result = model.forward((adapter, None), input_ids=x)
    assert result.dtype == torch.float64
    torch.testing.assert_close(result, model.base(input_ids=x), rtol=1e-12, atol=1e-12)
    a, b = adapter.weights["q_proj"]
    result.sum().backward()
    assert torch.count_nonzero(a.grad) == 0
    torch.testing.assert_close(b.grad, (x[:1].float() @ a.detach().T) * adapter.scale, rtol=0, atol=0)


def test_shared_adamw_logical_steps_isolation_and_refill(tmp_path):
    metadata = []
    snapshots = {}

    def observe(context, stage):
        if stage == "updated":
            snapshots.setdefault(context.assignment, []).append((
                params(context.adapter),
                {name: {k: v.detach().clone() for k, v in context.optimizer.state[p].items()}
                 for name, p in context.adapter.named_parameters()},
            ))

    trainer = SharedTrainer(Path("."), CPU, 0, base=tiny_base(), record_batch=metadata.append, observe_step=observe)
    losses = {name: [] for name in "ABCDE"}
    a = trainer.admit("A", job(4, {"q_proj", "v_proj"}, epochs=2), ROWS, tmp_path / "a.tar", losses["A"].append)
    b = trainer.admit("B", job(64, ALL_TARGETS, seed=42, batch=1, lr=2e-4),
                      ROWS[:1], tmp_path / "b.tar", losses["B"].append)
    c = trainer.admit("C", job(16, ATTENTION_TARGETS, seed=51, batch=3),
                      ROWS, tmp_path / "c.tar", losses["C"].append)
    assert a.step.denominator != c.step.denominator and a.optimizer is not b.optimizer
    assert not set(a.adapter.parameters()) & set(b.adapter.parameters())
    results = trainer.tick()
    assert {event.assignment for event in results} == {"B", "C"}
    assert "A" in trainer.active and a.committed == 1
    trainer.admit("D", b.request, ROWS[:1], tmp_path / "d.tar", losses["D"].append)
    results.extend(finish(trainer))
    assert len(results) == 4 and all(isinstance(event, SharedCompletion) for event in results)
    assert [len(losses[name]) for name in "ABCD"] == [4, 1, 1, 1]
    assert any(len(row["assignments"]) == 3 and row["backward_calls"] == row["forward_calls"] == 1 for row in metadata)
    assert any(set(row["assignments"]) == {"A", "D"} for row in metadata)
    assert all(math.isfinite(loss) for steps in losses.values() for loss in steps)
    for archive in ("a", "b", "c", "d"):
        validate_archive(tmp_path / (archive + ".tar"))

    trainer.admit("E", a.request, ROWS, tmp_path / "e.tar", losses["E"].append)
    finish(trainer)
    for (mixed, mixed_state), (solo, solo_state) in zip(snapshots["A"], snapshots["E"], strict=True):
        close(mixed, solo)
        for name in mixed:
            close(mixed_state[name], solo_state[name])
            assert mixed_state[name]["exp_avg"].dtype == torch.float32
    close(snapshots["B"][0][0], snapshots["D"][0][0])
    assert snapshots["A"][-1][1][next(iter(snapshots["A"][-1][1]))]["step"].item() == 4


@pytest.mark.parametrize("fault", ["overflow", "oom"])
def test_replays_uncommitted_partial_gradients_without_replaying_updates(tmp_path, fault):
    trainer = SharedTrainer(Path("."), CPU, 0, base=tiny_base(), token_budget=9)
    a = job(4, {"q_proj", "v_proj"}, batch=3)
    other = job(8, ATTENTION_TARGETS, batch=2)
    progress = {"a": [], "other": []}
    ctx = trainer.admit("a", a, ROWS, tmp_path / "a.tar", progress["a"].append)
    neighbor = trainer.admit("other", other, ROWS, tmp_path / "other.tar", progress["other"].append)
    clean_backward = trainer.backward
    trainer.tick()
    assert ctx.step.cursor > 0 and ctx.committed == 0
    injected = False

    def uncertain(rows):
        nonlocal injected
        result = clean_backward(rows)
        if not injected and any(row.assignment == "a" for row in rows):
            if fault == "oom":
                if len(rows) > 1:
                    injected = True
                    raise torch.OutOfMemoryError("test after a partial backward")
            else:
                next(ctx.adapter.parameters()).grad.fill_(float("inf"))
                injected = True
        return result

    trainer.backward = uncertain
    events = finish(trainer)
    assert injected and len(progress["a"]) == 1 and len(progress["other"]) == 2
    assert ctx.committed == 1 and neighbor.committed == 2
    assert all(isinstance(event, SharedCompletion) for event in events)
    assert (ctx.oom_retries if fault == "oom" else ctx.overflows) == 1
    clean = SharedTrainer(Path("."), CPU, 0, base=tiny_base(), token_budget=9)
    baseline = clean.admit("a", a, ROWS, tmp_path / "clean.tar", lambda _loss: None)
    finish(clean)
    close(params(ctx.adapter), params(baseline.adapter))


def test_one_adapter_clips_without_rescaling_its_neighbor(tmp_path):
    norms = {}

    def measure(ctx, stage):
        if stage in ("unscaled", "clipped"):
            norms[ctx.assignment, stage] = float(torch.nn.utils.get_total_norm(tuple(
                param.grad for param in ctx.adapter.parameters()
            )))

    trainer = SharedTrainer(Path("."), CPU, 0, base=tiny_base(), observe_step=measure)
    a = trainer.admit("a", job(4, {"q_proj", "v_proj"}), ROWS[:1], tmp_path / "a.tar", lambda _: None)
    b = trainer.admit("b", job(8, ATTENTION_TARGETS, seed=33), ROWS[:1], tmp_path / "b.tar", lambda _: None)
    original = trainer.backward

    def large_a(rows):
        result = original(rows)
        for param in a.adapter.parameters():
            param.grad.mul_(1000)
        return result

    trainer.backward = large_a
    finish(trainer)
    assert norms["a", "unscaled"] > 1 and norms["a", "clipped"] == pytest.approx(1)
    assert norms["b", "clipped"] == pytest.approx(min(1, norms["b", "unscaled"]))
    reference = SharedTrainer(Path("."), CPU, 0, base=tiny_base())
    peer = reference.admit("b", b.request, ROWS[:1], tmp_path / "peer.tar", lambda _: None)
    finish(reference)
    close(params(b.adapter), params(peer.adapter))


@pytest.mark.parametrize("supervised", [True, False])
def test_lm_head_shift_and_zero_label_microbatch(tmp_path, supervised):
    from soup_lora.shared_training import PhysicalRow

    base = tiny_base()
    trainer = SharedTrainer(tmp_path, CPU, 0, base=base, supervised_head=supervised)
    a = trainer.admit("a", job(4, {"q_proj", "v_proj"}), (ROWS[0],), tmp_path / "a.tar", lambda _: None)
    b = trainer.admit("b", job(8, ALL_TARGETS), (ROWS[1],), tmp_path / "b.tar", lambda _: None)
    empty = EncodedExample((1, 2, 3), (1, -100, -100))
    rows = (PhysicalRow("a", 1, 0, empty), PhysicalRow("b", 1, 0, ROWS[1]))
    ids, mask, labels = collate((empty, ROWS[1]), 0, CPU)
    logits = trainer.model.forward((a.adapter, b.adapter), input_ids=ids, attention_mask=mask, use_cache=False).logits
    expected = F.cross_entropy(logits[1, :-1], labels[1, 1:], ignore_index=-100, reduction="sum")
    sums, _, _ = trainer.backward(rows)
    assert float(sums["a"]) == 0
    assert all(p.grad is not None and not torch.count_nonzero(p.grad) for p in a.adapter.parameters())
    torch.testing.assert_close(sums["b"], expected)
    only_empty, _, _ = trainer.backward(rows[:1])
    assert float(only_empty["a"]) == 0
    assert all(p.grad is not None and not torch.count_nonzero(p.grad) for p in a.adapter.parameters())


def test_supervised_head_matches_steps_and_moments(tmp_path):
    base = tiny_base()
    train = job(4, ALL_TARGETS, batch=2, epochs=2)
    results = []
    examples = (*ROWS, ROWS[1], ROWS[0])
    for supervised in (False, True):
        records = []
        losses = []
        def observe(ctx, stage):
            records.append({name: (
                param.detach().clone(), param.grad.detach().clone(),
                *(ctx.optimizer.state[param][key].detach().clone() for key in ("exp_avg", "exp_avg_sq"))
            ) for name, param in ctx.adapter.named_parameters()} if stage == "updated" else {
                name: (param.grad.detach().clone(),) for name, param in ctx.adapter.named_parameters()
            })

        trainer = SharedTrainer(tmp_path, CPU, 0, base=copy.deepcopy(base),
                                supervised_head=supervised, observe_step=observe)
        trainer.admit("a", train, examples, tmp_path / f"{supervised}-a.tar", losses.append)
        trainer.admit("b", job(8, ATTENTION_TARGETS, seed=91), ROWS, tmp_path / f"{supervised}-b.tar", lambda _: None)
        done = finish(trainer)
        assert sorted(item.steps for item in done) == [2, 6]
        results.append((losses, records))
    torch.testing.assert_close(torch.tensor(results[0][0]), torch.tensor(results[1][0]))
    for oracle, selected in zip(results[0][1], results[1][1], strict=True):
        assert oracle.keys() == selected.keys()
        for name in oracle:
            for a, b in zip(oracle[name], selected[name], strict=True):
                torch.testing.assert_close(a, b, atol=1e-7, rtol=5e-4)


def test_actual_capacity_and_length_order_keep_logical_membership(tmp_path):
    examples = tuple(EncodedExample(tuple([1] * size), tuple([-100] * (size - 1) + [1]))
                     for size in (31, 12, 23, 21, 13))
    req = job(4, {"q_proj", "v_proj"}, batch=5)
    req = req.model_copy(update={"train": req.train.model_copy(update={"max_len": 1024})})
    baseline = SharedTrainer(tmp_path, CPU, 0, base=tiny_base())
    tuned = SharedTrainer(tmp_path, CPU, 0, base=tiny_base(), token_budget=1536,
                          actual_lengths=True, length_aware=True)
    for trainer in (baseline, tuned):
        trainer.admit("a", req, examples, tmp_path / "a.tar", lambda _: None)
    assert len(baseline._plan()) == 1
    selected = tuned._plan()
    assert len(selected) == len(examples)
    assert sorted(row.index for row in selected) == list(range(len(examples)))
    assert [len(row.example.input_ids) for row in selected] == [12, 13, 21, 23, 31]
    assert {row.step for row in selected} == {1}
    assert tuned.active["a"].step.denominator == baseline.active["a"].step.denominator == 5


def test_right_pad_causal_matches_masked_losses_and_gradients(tmp_path):
    base = tiny_base()
    results = []
    for causal in (False, True):
        model = copy.deepcopy(base)
        attention = model.config._attn_implementation
        trainer = SharedTrainer(tmp_path, CPU, 0, base=model, supervised_head=True, causal_sdpa=causal)
        a = trainer.admit("a", job(4, ALL_TARGETS), ROWS, tmp_path / "a.tar", lambda _: None)
        b = trainer.admit("b", job(8, ATTENTION_TARGETS), ROWS[::-1], tmp_path / "b.tar", lambda _: None)
        with torch.no_grad():
            for _, weight in (*a.adapter.weights.values(), *b.adapter.weights.values()):
                weight.fill_(0.01)
        losses, *_ = trainer.backward(trainer._plan())
        results.append((losses, {name: p.grad for name, p in a.adapter.named_parameters()}))
        assert model.config._attn_implementation == attention
    close(results[0][0], results[1][0])
    close(results[0][1], results[1][1])


def test_padding_limit_rotates_incompatible_rows_and_delivers(tmp_path):
    def example(size):
        return EncodedExample((1,) * size, (-100,) * (size - 1) + (1,))

    trainer = SharedTrainer(tmp_path, CPU, 0, base=tiny_base(), actual_lengths=True, limit_padding=True)
    req = job(4, {"q_proj", "v_proj"}, batch=2)
    trainer.admit("long", req, (example(50), example(50)), tmp_path / "long.tar", lambda _: None)
    trainer.admit("short", req, (example(3), example(3)), tmp_path / "short.tar", lambda _: None)
    assert [row.assignment for row in trainer._plan()] == ["long", "long"]
    assert [row.assignment for row in trainer._plan()] == ["short", "short"]
    assert {item.assignment: item.steps for item in finish(trainer)} == {"long": 1, "short": 1}


def test_shape_lookahead_joins_compatible_prefixes_without_skipping_first_owner(tmp_path):
    def example(size):
        return EncodedExample((1,) * size, (-100,) * (size - 1) + (1,))

    for lookahead, expected in ((False, ["short"]), (True, ["short", "long", "long", "long"])):
        trainer = SharedTrainer(tmp_path, CPU, 0, base=tiny_base(), actual_lengths=True,
                                length_aware=True, limit_padding=True, shape_lookahead=lookahead)
        req = job(4, {"q_proj", "v_proj"}, batch=3)
        trainer.admit("short", req, (example(12),), tmp_path / "short.tar", lambda _: None)
        long = trainer.admit("long", req, (example(48),) * 3, tmp_path / "long.tar", lambda _: None)
        selected = trainer._plan()
        assert [row.assignment for row in selected] == expected
        assert [row.index for row in selected if row.assignment == "long"] == [
            index for index, _ in long.step.rows[:len(expected) - 1]
        ]
        assert long.step.denominator == 3
        assert {item.assignment: item.steps for item in finish(trainer)} == {"long": 1, "short": 1}


def test_fast_step_priority_commits_complete_steps_and_rotates_batch_owners(tmp_path):
    req = job(4, {"q_proj", "v_proj"}, batch=2)
    row = EncodedExample((1, 2, 3, 4, 5), (-100, -100, 3, 4, 5))
    base = tiny_base()
    outcomes = []
    for prioritized in (False, True):
        trace = []
        trainer = SharedTrainer(tmp_path, CPU, 0, base=copy.deepcopy(base), token_budget=8,
                                actual_lengths=True, prioritize_steps=prioritized)
        contexts = {}
        for name, tier, count in (("batch-a", "batch", 4), ("fast", "fast", 12), ("batch-b", "batch", 4)):
            contexts[name] = trainer.admit(name, req, (row,) * count, tmp_path / f"{name}-{prioritized}.tar",
                                           lambda _loss, owner=name: trace.append(owner), tier=tier)
        results = finish(trainer)
        assert {item.assignment: item.steps for item in results} == {"fast": 6, "batch-a": 2, "batch-b": 2}
        outcomes.append({name: params(context.adapter) for name, context in contexts.items()})
        if prioritized:
            assert trace[:2] == ["fast", "fast"]
            assert {trace[2], trace[5]} == {"batch-a", "batch-b"}
            assert trace[3:5] == ["fast", "fast"]
    for name, expected in outcomes[0].items():
        close(outcomes[1][name], expected, atol=0, rtol=0)


def test_fast_width_guard_keeps_rotation_and_logical_step_denominators(tmp_path):
    def example(size):
        return EncodedExample((1,) * size, (-100,) * (size - 1) + (1,))

    for enabled in (False, True):
        trainer = SharedTrainer(tmp_path, CPU, 0, base=tiny_base(), actual_lengths=True,
                                token_budget=80, fast_width_guard=enabled)
        request = job(4, {"q_proj", "v_proj"}, batch=2)
        contexts = {}
        for name, tier, size in (("fast", "fast", 12), ("batch", "batch", 40), ("compatible", "batch", 14)):
            contexts[name] = trainer.admit(name, request, (example(size),) * 4,
                                           tmp_path / f"{name}-{enabled}.tar", lambda _: None, tier=tier)
        first = trainer._plan()
        assert first[0].assignment == "fast"
        owners = {row.assignment for row in first}
        if enabled:
            assert owners == {"fast", "compatible"}
        else:
            assert "batch" in owners
        assert trainer._plan()[0].assignment == "batch"
        assert all(ctx.step.cursor == 0 and ctx.step.denominator == 2 for ctx in contexts.values())
        assert {done.assignment: done.steps for done in finish(trainer)} == dict.fromkeys(contexts, 2)


def test_fast_rows_first_preserves_rotation_remainders_and_optimizer_state(tmp_path):
    base = tiny_base()
    rows = tuple(EncodedExample(tuple(range(1, 13)), (-100,) * (12 - n) + tuple(range(13 - n, 13)))
                 for n in (1, 2, 3, 2, 1))
    outcomes = []
    for enabled in (False, True):
        trainer = SharedTrainer(tmp_path, CPU, 0, base=copy.deepcopy(base), actual_lengths=True,
                                token_budget=36, fast_rows_first=enabled)
        contexts = {}
        losses = {name: [] for name in ("fast", "batch-a", "batch-b")}
        for name, seed in zip(losses, (7, 11, 19), strict=True):
            contexts[name] = trainer.admit(
                name, job(4, {"q_proj", "v_proj"}, batch=2, epochs=2, seed=seed), rows,
                tmp_path / f"{name}-{enabled}.tar", losses[name].append,
                tier="fast" if name == "fast" else "batch",
            )
        initial = trainer._plan()
        assert sum(row.assignment == "fast" for row in initial) == (2 if enabled else 1)
        assert trainer._plan()[0].assignment == "batch-a"
        assert trainer._plan()[0].assignment == "batch-b"
        assert all(ctx.step.cursor == 0 for ctx in contexts.values())
        assert all(ctx.step.denominator == sum(row.supervised_tokens for _, row in ctx.step.rows)
                   for ctx in contexts.values())
        trainer.turn = 0
        results = finish(trainer)
        assert {done.assignment: done.steps for done in results} == dict.fromkeys(contexts, 6)
        assert all(len(values) == 6 and all(math.isfinite(value) for value in values) for values in losses.values())
        for expected, actual in zip(base.parameters(), trainer.base.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            assert actual.grad is None
        outcomes.append({name: (
            params(ctx.adapter),
            {key: {k: v.detach().clone() for k, v in ctx.optimizer.state[p].items()}
             for key, p in ctx.adapter.named_parameters()},
        ) for name, ctx in contexts.items()})
    for name, (weights, state) in outcomes[0].items():
        actual_weights, actual_state = outcomes[1][name]
        close(actual_weights, weights)
        for key in state:
            for field in state[key]:
                torch.testing.assert_close(actual_state[key][field], state[key][field], atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("third_rank", [4, 8])
def test_split_and_grouped_routing_keep_independent_gradients_and_updates(tmp_path, third_rank):
    base = tiny_base()
    runs = []
    for mode in ({}, {"split_routing": True}, {"split_routing": True, "grouped_lora": True, "foreach_unscale": True},
                 {"split_routing": True, "contiguous_lora": True},
                 {"split_routing": True, "join_residuals": True},
                 {"split_routing": True, "join_residuals": True, "grouped_autograd": True}):
        trainer = SharedTrainer(tmp_path, CPU, 0, base=copy.deepcopy(base), supervised_head=True, **mode)
        contexts = {}
        for name, rank, targets in (("a", 4, ALL_TARGETS), ("b", 4, ALL_TARGETS), ("c", third_rank, ATTENTION_TARGETS)):
            contexts[name] = trainer.admit(name, job(rank, targets, epochs=2), ROWS, tmp_path / f"{name}.tar",
                                           lambda _loss: None)
            contexts[name].scale = 128.0
        results = finish(trainer)
        assert len(results) == 3 and all(x.steps == 4 for x in results)
        runs.append({name: (params(c.adapter), dict(c.adapter.named_parameters()), c.optimizer)
                     for name, c in contexts.items()})
    for trial in runs[1:]:
        for name, (outputs, weights, optimizer) in trial.items():
            expected, baseline_weights, baseline_optimizer = runs[0][name]
            close(outputs, expected)
            for key, p in weights.items():
                close(optimizer.state[p], baseline_optimizer.state[baseline_weights[key]], atol=1e-7)


def test_selective_contiguous_dispatch_uses_compatible_material_work():
    router = SharedModel(tiny_base(), selective_contiguous=True)
    a = router.new_adapter(spec(8, ALL_TARGETS), 1)
    b = router.new_adapter(spec(8, ATTENTION_TARGETS), 2)
    different_rank = router.new_adapter(spec(4, ALL_TARGETS), 3)
    assert router._uniform_targets([(a, slice(0, 2)), (b, slice(2, 4))], 64) == ATTENTION_TARGETS
    assert not router._uniform_targets([(a, slice(0, 1)), (b, slice(1, 2))], 128)
    assert not router._uniform_targets([(a, slice(0, 2)), (b, slice(2, 4))], 63)
    assert not router._uniform_targets([(a, slice(0, 2)), (b, slice(2, 5))], 128)
    assert not router._uniform_targets([(a, slice(0, 2)), (different_rank, slice(2, 4))], 128)
    router.close()


def test_fused_residual_preserves_fp32_scale_and_backward_exactly():
    router = SharedModel(tiny_base(), fused_residual=True)
    output = torch.linspace(-2, 2, 24, dtype=torch.float16).reshape(2, 3, 4).requires_grad_()
    residual = torch.linspace(0.002, 1, 24).reshape_as(output).requires_grad_()
    incoming = torch.linspace(-1, 1, 24, dtype=output.dtype).reshape_as(output)
    reference = (output + residual * 2).to(output.dtype)
    fused = router._add_residual(output, residual, 2)
    torch.testing.assert_close(fused, reference, rtol=0, atol=0)
    for actual, expected in zip(torch.autograd.grad(fused, (output, residual), incoming),
                                torch.autograd.grad(reference, (output, residual), incoming), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    router.close()


@pytest.mark.parametrize("mode", ["a-fp16", "ab-fp16"])
def test_low_precision_gemm_updates_fp32_masters_without_cross_owner_gradients(mode):
    router = SharedModel(tiny_base(), lora_compute=mode)
    part = torch.linspace(-0.2, 0.5, 8).reshape(2, 4)
    source = torch.stack((part, -part))
    first = torch.full((2, 2, 4), 0.125, requires_grad=True)
    second = torch.full((2, 3, 2), 0.25, requires_grad=True)
    expected = source[0] @ first[0].T @ second[0].T
    result = router._residual(router._batched_linear, source, first, second)
    torch.testing.assert_close(result[0], expected, atol=1e-4, rtol=1e-3)
    result[0].sum().backward()
    for master in (first, second):
        assert master.dtype == master.grad.dtype == torch.float32
        assert master.grad[0].abs().sum() > 0
        assert torch.count_nonzero(master.grad[1]) == 0
    router.close()
