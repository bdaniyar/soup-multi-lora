import json
import math
import os
import tarfile
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load
from transformers import Qwen3Config, Qwen3ForCausalLM

from soup_lora.archive import ADAPTER_FILES
from soup_lora.data import EncodedExample
from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, JobRequest, LoraSpec
from soup_lora.training import (
    SingleAdapterTrainer,
    accumulate_gradients,
    attach_adapter,
    configure_cuda_training,
    logical_batches,
    make_optimizer,
    train_logical_step,
    trainable_parameters,
)

CPU = torch.device("cpu")
ROWS = (
    EncodedExample((1, 2, 3), (-100, -100, 3)),
    EncodedExample((4, 5, 6, 7, 8), (-100, 5, 6, 7, 8)),
    EncodedExample((9, 10, 11, 12), (-100, -100, 11, 12)),
)
LORA = LoraSpec(r=4, alpha=8, targets=["q_proj", "v_proj"])


def test_cuda_training_configuration_sets_strict_algorithms(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        configure_cuda_training()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cuda.enable_cudnn_sdp(cudnn)


def tiny_base():
    config = Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, pad_token_id=0, use_cache=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(713)
        return Qwen3ForCausalLM(config).requires_grad_(False)


def grads(model):
    return tuple(param.grad.detach().clone() for param in trainable_parameters(model))


def max_error(left, right):
    return max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(left, right, strict=True))


def test_token_weighted_full_and_split_gradients_and_updates():
    assert [row.supervised_tokens for row in ROWS] == [1, 4, 2]
    full = attach_adapter(tiny_base(), LORA, 17).train()
    split = attach_adapter(tiny_base(), LORA, 17).train()
    full_loss, _ = accumulate_gradients(full, ROWS, 0, CPU, 3)
    split_loss, _ = accumulate_gradients(split, ROWS, 0, CPU, 1)
    full_grad, split_grad = grads(full), grads(split)
    torch.testing.assert_close(full_loss, split_loss, atol=1e-6, rtol=1e-4)
    for a, b in zip(full_grad, split_grad, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)

    # A second independently initialized model demonstrates the incorrect objective.
    equal_means = attach_adapter(tiny_base(), LORA, 17).train()
    for row in ROWS:
        accumulate_gradients(equal_means, (row,), 0, CPU, 1, loss_scale=1 / len(ROWS))
    assert max_error(full_grad, grads(equal_means)) > 1e-4

    full_parameters, split_parameters = trainable_parameters(full), trainable_parameters(split)
    full_opt, split_opt = make_optimizer(full_parameters, 1e-4), make_optimizer(split_parameters, 1e-4)
    for _ in range(2):
        train_logical_step(full, full_opt, ROWS, 0, CPU, 3)
        train_logical_step(split, split_opt, ROWS, 0, CPU, 1)

    for a, b in zip(full_parameters, split_parameters, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(full_opt.state[a][key], split_opt.state[b][key], atol=1e-6, rtol=1e-4)
    print(json.dumps({
        "cpu_parity": {
            "loss_abs_error": float((full_loss - split_loss).abs()),
            "gradient_max_abs_error": max_error(full_grad, split_grad),
            "parameter_max_abs_error_after_two_steps": max_error(full_parameters, split_parameters),
            "equal_means_gradient_max_abs_error": max_error(full_grad, grads(equal_means)),
        }
    }))


def test_epoch_remainders_and_seeded_coverage():
    rows = tuple(EncodedExample((1, i), (-100, i)) for i in range(2, 12))
    steps = list(logical_batches(rows, 4, 2, 42))
    assert [len(step) for step in steps] == [4, 4, 2, 4, 4, 2]
    for start in (0, 3):
        assert {row for step in steps[start : start + 3] for row in step} == set(rows)
    assert steps == list(logical_batches(rows, 4, 2, 42))
    assert steps != list(logical_batches(rows, 4, 2, 43))


@pytest.mark.parametrize(
    "rank,targets", [(4, LORA.targets), (16, sorted(ATTENTION_TARGETS)), (64, sorted(ALL_TARGETS))]
)
def test_initialization_rank_targets_and_rng(rank, targets):
    spec = LoraSpec(r=rank, alpha=2 * rank, targets=targets)
    base = tiny_base()
    state = torch.random.get_rng_state()
    model = attach_adapter(base, spec, 44)
    assert torch.equal(state, torch.random.get_rng_state())
    weights = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert len(weights) == 2 * len(targets)
    for name, param in weights.items():
        assert param.dtype == torch.float32
        assert any(f".{target}.lora_" in name for target in targets)
        if ".lora_A." in name:
            assert param.shape[0] == rank
            assert torch.count_nonzero(param)
            assert float(param.detach().abs().max()) <= 1 / math.sqrt(param.shape[1])
        else:
            assert param.shape[1] == rank and not torch.count_nonzero(param)
    other = attach_adapter(tiny_base(), spec, 45)
    other_weights = tuple(trainable_parameters(other))
    assert set(p.data_ptr() for p in weights.values()).isdisjoint(p.data_ptr() for p in other_weights)
    assert max_error(weights.values(), other_weights) > 0


def test_clipping_frozen_weights_and_adamw_update():
    base = tiny_base()
    frozen = {name: v.detach().clone() for name, v in base.named_parameters()}
    model = attach_adapter(base, LORA, 18).train()
    params = trainable_parameters(model)
    before = [p.detach().clone() for p in params]
    optimizer = make_optimizer(params, 2e-4)
    hook = params[1].register_hook(lambda grad: grad * 1000)
    result = train_logical_step(model, optimizer, ROWS, 0, CPU, 2)
    hook.remove()
    assert result.grad_norm > 1
    assert float(torch.nn.utils.get_total_norm([p.grad for p in params])) <= 1.0
    for old, p in zip(before, params, strict=True):
        update = p.grad / (p.grad.abs() + 1e-8)
        expected = old * (1 - 2e-4 * 0.01) - 2e-4 * update
        torch.testing.assert_close(p, expected, atol=1e-7, rtol=1e-5)
        assert optimizer.state[p]["step"].item() == 1
        assert optimizer.state[p]["exp_avg"].dtype == torch.float32
        assert optimizer.state[p]["exp_avg_sq"].dtype == torch.float32
    restored = model.unload()
    for name, p in restored.named_parameters():
        assert not p.requires_grad and p.grad is None
        assert torch.equal(p, frozen[name])


def test_nonfinite_gradient_retries_without_counting_an_update():
    model = attach_adapter(tiny_base(), LORA, 28).train()
    params = trainable_parameters(model)
    opt = make_optimizer(params, 1e-4)
    calls = 0

    def inf_once(grad):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert not opt.state
            return torch.full_like(grad, float("inf"))
        return grad

    hook = params[1].register_hook(inf_once)
    result = train_logical_step(model, opt, ROWS, 0, CPU, 3, loss_scale=128)
    hook.remove()
    reference = attach_adapter(tiny_base(), LORA, 28).train()
    reference_params = trainable_parameters(reference)
    reference_opt = make_optimizer(reference_params, 1e-4)
    train_logical_step(reference, reference_opt, ROWS, 0, CPU, 3)
    assert result.retries == 1 and result.loss_scale == 32
    assert calls == 2
    assert all(opt.state[p]["step"].item() == 1 for p in params)
    assert not (set(opt.state) & set(reference_opt.state))
    assert max_error(params, reference_params) <= 1e-7


def unpack(path: Path, output: Path):
    output.mkdir()
    with tarfile.open(path) as archive:
        items = archive.getmembers()
        assert tuple(item.name for item in items) == ADAPTER_FILES
        assert all(item.isreg() for item in items)
        archive.extractall(output, filter="data")
    config = json.loads((output / ADAPTER_FILES[0]).read_text())
    tensors = load((output / ADAPTER_FILES[1]).read_bytes())
    return config, tensors


def test_sequential_jobs_export_reload_and_isolation(tmp_path, payload):
    base_dir = tmp_path / "tiny-base"
    tiny_base().save_pretrained(base_dir)
    trainer = SingleAdapterTrainer(base_dir, CPU, pad_id=0)
    frozen = {name: value.detach().clone() for name, value in trainer.base.named_parameters()}
    job = JobRequest.model_validate(payload)
    first_losses, repeated_losses = [], []
    for name, trained, losses in (
        ("first", job, first_losses),
        ("other", job.model_copy(update={"train": job.train.model_copy(update={"seed": 7})}), []),
        ("repeat", job, repeated_losses),
    ):
        trainer(trained, ROWS, tmp_path / f"{name}.tar", losses.append)
        assert len(losses) == 4 and all(map(math.isfinite, losses))
        assert all(torch.equal(p, frozen[n]) for n, p in trainer.base.named_parameters())
        assert not hasattr(trainer.base, "peft_config")
        assert trainer.model_load_count == 1

    config, first = unpack(tmp_path / "first.tar", tmp_path / "unpacked")
    _, other = unpack(tmp_path / "other.tar", tmp_path / "other")
    _, repeat = unpack(tmp_path / "repeat.tar", tmp_path / "repeat")
    assert config["r"] == 4 and config["lora_alpha"] == 8 and config["lora_dropout"] == 0
    assert set(config["target_modules"]) == {"q_proj", "v_proj"}
    assert config["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert len(first) == 4
    assert {x for x in first if "lora_A.weight" in x or "lora_B.weight" in x} == set(first)
    assert all(p.shape == ((4, 32) if "lora_A" in k else ((32 if ".q_proj." in k else 16), 4))
               for k, p in first.items())
    assert set(first) == set(repeat) == set(other)
    assert max_error(first.values(), (repeat[key] for key in first)) == 0
    assert max_error(first.values(), (other[key] for key in first)) > 0
    assert first_losses == repeated_losses
    reloaded = PeftModel.from_pretrained(tiny_base(), tmp_path / "unpacked").eval()
    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        loss = float(reloaded(input_ids=ids, labels=ids).loss)
    assert math.isfinite(loss)
    print(json.dumps({"cpu_export_reload": {"commits_per_job": 4, "inference_loss": loss}}))
