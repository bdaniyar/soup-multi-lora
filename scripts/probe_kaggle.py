"""Small CUDA compatibility and real Qwen3 checks for a private Kaggle session."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from soup_lora.archive import ADAPTER_FILES, export_adapter
from soup_lora.assets import MODEL_ID, MODEL_REVISION, fetch_snapshot
from soup_lora.data import EncodedExample, collate, encode_example
from soup_lora.schema import ALL_TARGETS, Example, LoraSpec
from soup_lora.training import (
    SingleAdapterTrainer,
    attach_adapter,
    make_optimizer,
    train_logical_step,
    trainable_parameters,
)

SMALL_LORA = LoraSpec(r=4, alpha=8, targets=sorted(ALL_TARGETS))
PROBE_LR = 2e-4
SHORT_ROWS = (
    EncodedExample((1, 4, 5, 6), (-100, -100, 5, 6)),
    EncodedExample((1, 8, 9, 10, 11, 12, 13), (-100, -100, 9, 10, 11, 12, 13)),
    EncodedExample((1, 14, 15, 16, 17), (-100, -100, -100, 16, 17)),
)


def base_hash(base) -> str:
    digest = hashlib.sha256()
    for name, parameter in base.named_parameters():
        digest.update(name.encode())
        digest.update(memoryview(parameter.detach().to("cpu").contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def memory(device):
    mib = 2**20
    return {
        "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / mib,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved(device) / mib,
    }


def state_check(optimizer, params):
    assert all(p.dtype == torch.float32 and p.grad is not None and p.grad.isfinite().all() for p in params)
    assert all(
        optimizer.state[p]["step"].item() == 1
        and optimizer.state[p]["exp_avg"].dtype == torch.float32
        and optimizer.state[p]["exp_avg_sq"].dtype == torch.float32
        for p in params
    )


def sdpa_checks(device, results):
    backends = (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION)
    for case in ("causal", "padded", "native_gqa"):
        for backend in backends:
            q = torch.randn((2, 16, 64, 128), device=device, dtype=torch.float16, requires_grad=True)
            heads = 8 if case == "native_gqa" else 16
            k, v = [torch.randn((2, heads, 64, 128), device=device, dtype=torch.float16, requires_grad=True)
                    for _ in range(2)]
            mask = None
            if case == "padded":
                mask = torch.ones((2, 1, 64, 64), device=device, dtype=torch.bool).tril()
                mask[1, :, :, -8:] = False
            result = {"case": case, "backend": str(backend)}
            try:
                with sdpa_kernel(backend):
                    y = torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=case == "native_gqa",
                    )
                    assert y.dtype == torch.float16
                    y.float().square().mean().backward()
                    assert all(t.grad is not None and t.grad.isfinite().all() for t in (q, k, v))
                    torch.cuda.synchronize(device)
                result["status"] = "forward_and_backward_ok"
            except RuntimeError as exc:
                result.update(status="unavailable", error=str(exc)[:300])
                if backend == SDPBackend.MATH:
                    results.append(result)
                    raise
            results.append(result)


def test_tiny(device, result):
    config = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=128, pad_token_id=0, use_cache=False,
    )
    torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(713)
        base = Qwen3ForCausalLM(config).to(device=device, dtype=torch.float16).requires_grad_(False)
    frozen = base_hash(base)
    model = attach_adapter(base, SMALL_LORA, 19).train()
    params = trainable_parameters(model)
    before = [p.detach().clone() for p in params]
    optimizer = make_optimizer(params, 2e-4)
    step = train_logical_step(model, optimizer, SHORT_ROWS, 0, device, 1, loss_scale=128, profile=True)
    state_check(optimizer, params)
    assert any(not torch.equal(a, b) for a, b in zip(before, params, strict=True))
    assert all(not p.requires_grad and p.grad is None and p.dtype == torch.float16
               for name, p in model.named_parameters() if "lora_" not in name)
    assert base_hash(model.unload()) == frozen
    result.update({
        "tiny_loss": step.loss, "tiny_grad_norm": step.grad_norm,
        "tiny_retries": step.retries, "tiny_stage_seconds": step.seconds,
        "tiny_memory": memory(device), "trainable_dtype": "float32",
        "optimizer_moment_dtype": "float32", "frozen_base_sha256": frozen,
    })


def environment():
    versions = {}
    for name in ("torch", "torchao", "peft", "transformers", "accelerate", "safetensors",
                 "soup-cli", "fastapi", "pydantic", "uvicorn", "tokenizers", "huggingface-hub"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    command = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    return {
        "python": sys.version.split()[0], "packages": versions, "torch_imported": torch.__version__,
        "cuda_build": torch.version.cuda, "device_count": torch.cuda.device_count(),
        "nvidia_smi": subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines(),
    }


def check_environment(info):
    assert sys.version_info[:2] == (3, 13)
    assert info["torch_imported"] == info["packages"]["torch"] == "2.11.0+cu130"
    assert torch.version.cuda == "13.0" and torch.cuda.device_count() == 2
    assert all(torch.cuda.get_device_capability(i) == (7, 5) for i in range(2))
    assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))


def compatibility(evidence):
    for i in range(2):
        device = torch.device("cuda", i)
        with torch.cuda.device(device):
            report = {
                "index": i, "name": torch.cuda.get_device_name(i),
                "capability": torch.cuda.get_device_capability(i),
                "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
                "sdpa": [],
            }
            evidence["devices"].append(report)
            sdpa_checks(device, report["sdpa"])
            test_tiny(device, report)


def compare_layouts(names, initial, outputs, gradients):
    largest = {"absolute_error": -1.0}
    gradient_diff_sq = gradient_sq = update_diff_sq = update_sq = 0.0
    flipped = significant_flipped = count = 0
    for name, before, p_full, p_split, g_full, g_split in zip(
        names, initial, outputs["full"], outputs["split"], gradients["full"], gradients["split"], strict=True,
    ):
        update_diff = (p_full - p_split).abs()
        offset = int(update_diff.argmax())
        maximum = float(update_diff.flatten()[offset])
        grad_rms = float(g_full.square().mean().sqrt())
        if maximum > largest["absolute_error"]:
            largest = {
                "absolute_error": maximum, "parameter": name,
                "full_gradient": float(g_full.flatten()[offset]),
                "split_gradient": float(g_split.flatten()[offset]),
                "full_gradient_tensor_rms": grad_rms,
            }
        opposite = (g_full * g_split) < 0
        significant = torch.maximum(g_full.abs(), g_split.abs()) >= max(1e-8, 0.01 * grad_rms)
        flipped += int(opposite.sum())
        significant_flipped += int((opposite & significant).sum())
        count += g_full.numel()
        gradient_diff_sq += float((g_full - g_split).square().sum())
        gradient_sq += float(g_full.square().sum())
        update_diff_sq += float(update_diff.square().sum())
        update_sq += float((p_full - before).square().sum())
    return {
        "gradient_relative_l2_error": math.sqrt(gradient_diff_sq / gradient_sq),
        "parameter_max_abs_error": largest["absolute_error"],
        "update_relative_l2_error": math.sqrt(update_diff_sq / update_sq),
        "opposite_gradient_sign_count": flipped,
        "significant_opposite_sign_count": significant_flipped,
        "parameter_count": count,
        "largest_coordinate_disagreement": largest,
        "initial_elementwise_update_gate_passed": largest["absolute_error"] <= 5e-5,
    }


def real_model(evidence, cache, index):
    device = torch.device("cuda", index)
    with torch.cuda.device(device):
        start = time.perf_counter()
        snapshot = fetch_snapshot(cache, weights=True)
        evidence["download_seconds"] = time.perf_counter() - start
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        rows = tuple(encode_example(tokenizer, example, 128) for example in (
            Example(instruction="Name a color.", output="Green."),
            Example(instruction="Translate into Kazakh.", input="Hello", output="Сәлем!"),
            Example(instruction="What is LoRA?", output="It trains low-rank updates to a frozen model."),
        ))
        evidence.update({
            "model": MODEL_ID, "model_revision": MODEL_REVISION, "device": index,
            "training": {"seed": 27, "rank": SMALL_LORA.r, "targets": SMALL_LORA.targets,
                         "lr": PROBE_LR, "batch_size": len(rows), "max_len": 128, "updates_per_variant": 1,
                         "supervised_tokens_by_example": [row.supervised_tokens for row in rows]},
        })
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        trainer = SingleAdapterTrainer(snapshot, device, pad_id)
        torch.cuda.synchronize(device)
        evidence["load_seconds"] = time.perf_counter() - start
        base = trainer.base
        frozen = base_hash(base)
        results, outputs, gradients = {}, {}, {}
        initial = None
        for name, micro in (("full", len(rows)), ("split", 1)):
            model = attach_adapter(base, SMALL_LORA, 27, MODEL_REVISION).train()
            params = trainable_parameters(model)
            names = [name for name, param in model.named_parameters() if param.requires_grad]
            before = [param.detach().cpu().clone() for param in params]
            if initial is None:
                initial = before
            else:
                assert all(torch.equal(a, b) for a, b in zip(initial, before, strict=True))
            optimizer = make_optimizer(params, PROBE_LR)
            torch.cuda.reset_peak_memory_stats(device)
            step = train_logical_step(
                model, optimizer, rows, pad_id, device, micro, loss_scale=128, profile=True,
            )
            state_check(optimizer, params)
            outputs[name] = [p.detach().cpu().clone() for p in params]
            gradients[name] = [p.grad.detach().cpu().clone() for p in params]
            # On the first AdamW step, bias-corrected moments are g and g^2.
            expected = [
                old * (1 - PROBE_LR * 0.01) - PROBE_LR * grad / (grad.abs() + 1e-8)
                for old, grad in zip(before, gradients[name], strict=True)
            ]
            residual = max(
                float((actual - oracle).abs().max())
                for actual, oracle in zip(outputs[name], expected, strict=True)
            )
            results[name] = {
                "loss": step.loss, "unclipped_grad_norm": step.grad_norm,
                "retries": step.retries, "loss_scale": step.loss_scale,
                "micro_batch_size": step.micro_batch_size, "stage_seconds": step.seconds,
                "adamw_first_update_max_abs_residual": residual,
                **memory(device),
            }
            evidence["variants"] = results
            if name == "full":
                base = model.unload()
                del model, optimizer, params
        loss_abs = abs(results["full"]["loss"] - results["split"]["loss"])
        evidence["parity"] = {"loss_abs_error": loss_abs, **compare_layouts(names, initial, outputs, gradients)}
        ids, mask, labels = collate(rows, pad_id, device)
        with torch.inference_mode():
            model.eval()
            original_loss = float(model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss)
        with TemporaryDirectory() as work:
            work = Path(work)
            archive = work / "adapter.tar"
            start = time.perf_counter()
            export_adapter(model, archive, MODEL_ID)
            evidence["export_seconds"] = time.perf_counter() - start
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                assert tuple(m.name for m in members) == ADAPTER_FILES and all(m.isreg() for m in members)
                tar.extractall(work, filter="data")
            base = model.unload()
            evidence["base_sha256"] = base_hash(base)
            assert evidence["base_sha256"] == frozen
            del model, optimizer, params
            ticks = time.perf_counter()
            restored = PeftModel.from_pretrained(base, work, local_files_only=True).eval()
            torch.cuda.synchronize(device)
            evidence["reload_seconds"] = time.perf_counter() - ticks
            with torch.inference_mode():
                reloaded_loss = float(restored(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss)
            evidence["archive"] = {"members": list(ADAPTER_FILES), "bytes": archive.stat().st_size}
        evidence["reload"] = {"pre_export_loss": original_loss, "reloaded_loss": reloaded_loss}
        assert math.isfinite(reloaded_loss) and abs(original_loss - reloaded_loss) <= 0.003
        assert loss_abs <= 0.003 and evidence["parity"]["gradient_relative_l2_error"] <= 0.01
        assert all(r["adamw_first_update_max_abs_residual"] <= 2e-7 for r in results.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("compat", "real"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".local/hf-cache"))
    parser.add_argument("--device", type=int, default=0, choices=(0, 1))
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    evidence = {"stage": args.stage, "source_commit": args.commit, "status": "failed", "devices": []}
    start = time.perf_counter()
    try:
        evidence["environment"] = environment()
        check_environment(evidence["environment"])
        if args.stage == "compat":
            compatibility(evidence)
        else:
            real_model(evidence, args.cache, args.device)
        evidence["status"] = "passed"
    except Exception as error:
        evidence["error"] = {"type": type(error).__name__, "detail": str(error)[:300]}
        raise
    finally:
        evidence["wall_seconds"] = time.perf_counter() - start
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
        print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()
