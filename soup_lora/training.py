import logging
import os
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
from .schema import LoraSpec, TrainingRequest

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
    oom_retries: int = 0


@dataclass(frozen=True)
class TrainingReport:
    started: float
    finished: float
    total_step_seconds: float
    max_step_seconds: float
    export_seconds: float
    retries: int
    oom_retries: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    min_encoded_tokens: int
    max_encoded_tokens: int
    max_physical_examples: int
    step_seconds: tuple[float, ...]
    physical_batches: int
    useful_tokens: int
    padded_tokens: int
    forward_seconds: float
    backward_seconds: float
    optimizer_seconds: float


def logical_batches[T](rows: tuple[T, ...], batch_size: int, epochs: int, seed: int) -> Iterator[tuple[T, ...]]:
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


def make_optimizer(parameters, lr: float, *, fused: bool = False) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        parameters, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
        foreach=False, fused=fused,
    )


def configure_cuda_training() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    # PyTorch 2.11 does not guarantee deterministic cuDNN attention backward.
    torch.backends.cuda.enable_cudnn_sdp(False)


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
    oom_retries = 0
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
            oom_retries += 1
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
            return StepResult(float(loss), float(norm), loss_scale, micro_batch_size, retries, seconds, oom_retries)
        optimizer.zero_grad(set_to_none=True)
        if loss_scale < 2**-7 or retries >= 10:
            raise FloatingPointError("nonfinite loss or adapter gradient")
        # The failed attempt has no optimizer mutation or progress update.
        loss_scale /= 4
        retries += 1


class SingleAdapterTrainer:
    """One resident frozen base and exactly one independent adapter at a time."""

    def __init__(self, model_path: Path, device: torch.device, pad_id: int, *, profile: bool = False):
        if device.type == "cuda":
            configure_cuda_training()
        self.model_path = model_path
        self.device = device
        self.pad_id = pad_id
        self.profile = profile
        self.model_load_count = 0
        self.base = self.load_base()

    def load_base(self):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        base = (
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
        self.model_load_count += 1
        return base

    def __call__(self, job: TrainingRequest, rows: Rows, destination: Path, progress: Progress) -> TrainingReport:
        if self.base is None:
            self.base = self.load_base()
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        # A failed injection must never leave a partially injected base for another job.
        base, self.base = self.base, None
        model: PeftModel = attach_adapter(base, job.lora, job.train.seed, MODEL_REVISION)
        try:
            model.train()
            optimizer = make_optimizer(trainable_parameters(model), job.train.lr)
            # Conservative initial padded-token ceiling for full vocabulary logits.
            micro = max(1, 1024 // job.train.max_len)
            scale = 128.0 if cuda else 1.0
            retries = oom_retries = 0
            total_step_seconds = max_step_seconds = 0.0
            max_physical_examples = 0
            step_seconds = []
            useful = padded = batches = 0
            times = {"forward": 0.0, "backward": 0.0, "optimizer": 0.0}
            started = perf_counter()
            for step_rows in logical_batches(rows, job.train.batch_size, job.train.epochs, job.train.seed):
                step_started = perf_counter()
                step = train_logical_step(
                    model, optimizer, step_rows, self.pad_id, self.device, micro,
                    loss_scale=scale, profile=self.profile,
                )
                elapsed = perf_counter() - step_started
                total_step_seconds += elapsed
                max_step_seconds = max(max_step_seconds, elapsed)
                retries += step.retries
                oom_retries += step.oom_retries
                micro, scale = step.micro_batch_size, step.loss_scale
                max_physical_examples = max(max_physical_examples, min(len(step_rows), micro))
                if self.profile:
                    step_seconds.append(elapsed)
                    for stage in times:
                        times[stage] += step.seconds[stage]
                    for offset in range(0, len(step_rows), micro):
                        group = step_rows[offset : offset + micro]
                        lengths = [len(row.input_ids) for row in group]
                        useful += sum(lengths)
                        padded += len(group) * max(lengths)
                        batches += 1
                progress(step.loss)
            finished = perf_counter()
            export_adapter(model, destination, MODEL_ID)
            return TrainingReport(
                started, finished, total_step_seconds, max_step_seconds, perf_counter() - finished,
                retries, oom_retries,
                torch.cuda.max_memory_allocated(self.device) if cuda else 0,
                torch.cuda.max_memory_reserved(self.device) if cuda else 0,
                min(len(row.input_ids) for row in rows), max(len(row.input_ids) for row in rows),
                max_physical_examples, tuple(step_seconds), batches, useful, padded,
                times["forward"], times["backward"], times["optimizer"],
            )
        finally:
            try:
                self.base = model.unload().eval()
            except Exception:
                logger.error("Could not unload the adapter. Reloading the base for the next job.")
