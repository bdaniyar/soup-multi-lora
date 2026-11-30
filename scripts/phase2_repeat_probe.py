"""Compare same-seed repeats under default and strict CUDA algorithms."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

from .phase2_experiment import workload
from soup_lora.assets import MODEL_REVISION, fetch_snapshot


def run(cache: Path, output: Path) -> dict:
    import torch
    from safetensors.torch import load
    from transformers import AutoTokenizer

    from soup_lora.data import PrepareExamples
    from soup_lora.schema import JobRequest
    from soup_lora.training import SingleAdapterTrainer, attach_adapter

    snapshot = fetch_snapshot(cache, weights=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    device = torch.device("cuda:0")
    trainer = SingleAdapterTrainer(snapshot, device, tokenizer.pad_token_id)
    prepare = PrepareExamples(tokenizer)
    waves = workload()
    original = JobRequest.model_validate(waves[0][1][1])
    other = JobRequest.model_validate(waves[1][0][1])
    rows = {job.job_id: prepare(job) for job in (original, other)}
    initial = []
    for job in (original, other, original):
        model = attach_adapter(trainer.base, job.lora, job.train.seed, MODEL_REVISION)
        digest = hashlib.sha256()
        for name, param in model.named_parameters():
            if param.requires_grad:
                digest.update(name.encode())
                digest.update(param.detach().cpu().numpy().tobytes())
        initial.append(digest.hexdigest())
        trainer.base = model.unload()
        del model

    results = {}
    for strict in (False, True):
        torch.use_deterministic_algorithms(strict)
        torch.backends.cuda.enable_cudnn_sdp(not strict)
        name = "strict" if strict else "default"
        losses = []
        adapters = []
        for i, job in enumerate((original, original, other, original)):
            archive = output / f"{name}-{i}.tar"
            values = []
            trainer(job, rows[job.job_id], archive, values.append)
            losses.append(values)
            with tarfile.open(archive) as tar:
                adapters.append(load(tar.extractfile("adapter_model.safetensors").read()))
            archive.unlink()

        def difference(index):
            a, b = adapters[0], adapters[index]
            assert set(a) == set(b)
            return {
                "weight_max_abs": max(float((a[k] - b[k]).abs().max()) for k in a),
                "loss_max_abs": max(abs(x - y) for x, y in zip(losses[0], losses[index], strict=True)),
            }

        results[name] = {
            "adjacent": difference(1),
            "after_other_job": difference(3),
            "losses": losses,
        }
    return {
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(device),
        "model_revision": MODEL_REVISION, "model_loads": trainer.model_load_count,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "initial_adapter_sha256": initial, "repeats": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    result = run(args.cache, args.output)
    (args.output / "repeat.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
