import logging
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from soup_cli.data.loss_mask import IGNORE_INDEX

from .archive import export_adapter
from .assets import MODEL_ID, MODEL_REVISION
from .data import EncodedExample, collate
from .schema import JobRequest, LoraSpec

logger = logging.getLogger(__name__)
Rows = tuple[EncodedExample, ...]
Progress = Callable[[float], None]


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float
    loss_scale: float
    micro_batch_size: int
    retries: int
    seconds: dict[str, float]


def logical_batches(rows: Rows, batch_size: int, epochs: int, seed: int) -> Iterator[Rows]:
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(rows)
        rng.shuffle(order)
        for offset in range(0, len(order), batch_size):
            yield tuple(order[offset : offset + batch_size])


def attach_adapter(base, spec: LoraSpec, seed: int, revision: str | None = None):
    """Isolate PEFT's initialization RNG from the service and the next job."""
    device = next(base.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed % (2**64))
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed % (2**64))
        return get_peft_model(
            base,
            LoraConfig(
                r=spec.r,
                lora_alpha=spec.alpha,
                target_modules=spec.targets,
                lora_dropout=0,
                bias="none",
                task_type="CAUSAL_LM",
                init_lora_weights=True,
            ),
            autocast_adapter_dtype=True,
            revision=revision,
        )


def trainable_parameters(model) -> tuple[torch.nn.Parameter, ...]:
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not named or any("lora_" not in name or param.dtype != torch.float32 for name, param in named):
        raise RuntimeError("expected only FP32 LoRA parameters to be trainable")
    return tuple(param for _, param in named)


def make_optimizer(parameters, lr: float) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        parameters, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
        foreach=False, fused=False,
    )


def _clock(device: torch.device, profile: bool) -> float:
    if profile and device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def accumulate_gradients(
    model,
    rows: Rows,
    pad_id: int,
    device: torch.device,
    micro_batch_size: int,
    *,
    loss_scale: float = 1.0,
    profile: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Accumulate the gradients of one adapter's full logical step."""
    denominator = sum(row.supervised_tokens for row in rows)
    if denominator == 0:
        raise ValueError("logical step has no supervised answer tokens")
    loss = torch.zeros((), device=device, dtype=torch.float32)
    seconds = {"forward": 0.0, "backward": 0.0}
    for offset in range(0, len(rows), micro_batch_size):
        ids, mask, labels = collate(rows[offset : offset + micro_batch_size], pad_id, device)
        start = _clock(device, profile)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        token_sum = F.cross_entropy(
            logits[:, :-1].float().flatten(0, 1),
            labels[:, 1:].reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        after_forward = _clock(device, profile)
        (token_sum * (loss_scale / denominator)).backward()
        seconds["forward"] += after_forward - start
        seconds["backward"] += _clock(device, profile) - after_forward
        loss += token_sum.detach()
    return loss / denominator, seconds


def train_logical_step(
    model,
    optimizer: torch.optim.AdamW,
    rows: Rows,
    pad_id: int,
    device: torch.device,
    micro_batch_size: int,
    *,
    loss_scale: float = 1.0,
    profile: bool = False,
) -> StepResult:
    params = tuple(param for group in optimizer.param_groups for param in group["params"])
    retries = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        try:
            loss, seconds = accumulate_gradients(
                model, rows, pad_id, device, micro_batch_size,
                loss_scale=loss_scale, profile=profile,
            )
        except torch.OutOfMemoryError:
            if device.type != "cuda" or micro_batch_size == 1:
                optimizer.zero_grad(set_to_none=True)
                raise
            oom = True
        else:
            oom = False
        if oom:
            micro_batch_size = max(1, micro_batch_size // 2)
            retries += 1
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        update_start = _clock(device, profile)
        grads = tuple(param.grad for param in params)
        if any(grad is None for grad in grads):
            raise RuntimeError("missing adapter gradient")
        if loss_scale != 1.0:
            for grad in grads:
                grad.div_(loss_scale)
        norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0)
        if bool(torch.isfinite(norm) & torch.isfinite(loss)):
            torch.nn.utils.clip_grads_with_norm_(params, 1.0, norm)
            # If the optimizer raises, its state could have changed. Never replay it here.
            optimizer.step()
            seconds["optimizer"] = _clock(device, profile) - update_start
            return StepResult(float(loss), float(norm), loss_scale, micro_batch_size, retries, seconds)
        optimizer.zero_grad(set_to_none=True)
        if loss_scale < 2**-7 or retries >= 10:
            raise FloatingPointError("nonfinite loss or adapter gradient")
        # The failed attempt has no optimizer mutation or progress update.
        loss_scale /= 4
        retries += 1


class SingleAdapterTrainer:
    """One resident frozen base and exactly one independent adapter at a time."""

    def __init__(self, model_path: Path, device: torch.device, pad_id: int):
        self.model_path = model_path
        self.device = device
        self.pad_id = pad_id
        self.base = self.load_base()

    def load_base(self):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        return (
            AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=dtype,
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .requires_grad_(False)
            .to(self.device)
            .eval()
        )

    def __call__(self, job: JobRequest, rows: Rows, destination: Path, progress: Progress) -> None:
        if self.base is None:
            self.base = self.load_base()
        # A failed injection must never leave a partially injected base for another job.
        base, self.base = self.base, None
        model: PeftModel = attach_adapter(base, job.lora, job.train.seed, MODEL_REVISION)
        try:
            model.train()
            optimizer = make_optimizer(trainable_parameters(model), job.train.lr)
            # Conservative initial padded-token ceiling for full vocabulary logits.
            micro = max(1, 1024 // job.train.max_len)
            scale = 128.0 if self.device.type == "cuda" else 1.0
            for step_rows in logical_batches(rows, job.train.batch_size, job.train.epochs, job.train.seed):
                step = train_logical_step(
                    model, optimizer, step_rows, self.pad_id, self.device, micro, loss_scale=scale,
                )
                micro, scale = step.micro_batch_size, step.loss_scale
                progress(step.loss)
            export_adapter(model, destination, MODEL_ID)
        finally:
            try:
                self.base = model.unload().eval()
            except Exception:
                logger.error("Could not unload the adapter. Reloading the base for the next job.")
