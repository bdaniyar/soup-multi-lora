import math
from collections import defaultdict
from contextvars import ContextVar
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig
from safetensors.torch import save_file
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from .archive import publish_archive
from .assets import MODEL_ID, MODEL_REVISION
from .schema import ALL_TARGETS, LoraSpec


class GroupedResidual(torch.autograd.Function):
    """First-order grouped LoRA with the same batched GEMM layouts as eager autograd."""

    @staticmethod
    def forward(ctx, source, *weights):
        count = len(weights) // 2
        first = torch.stack(weights[:count])
        second = torch.stack(weights[count:])
        inputs = source.to(first.dtype)
        hidden = torch.bmm(inputs, first.transpose(1, 2))
        ctx.save_for_backward(inputs, first, second, hidden)
        ctx.source_dtype = source.dtype
        return torch.bmm(hidden, second.transpose(1, 2))

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        inputs, first, second, hidden = ctx.saved_tensors
        hidden_gradient = torch.bmm(gradient, second)
        source_gradient = torch.bmm(hidden_gradient, first).to(ctx.source_dtype) if ctx.needs_input_grad[0] else None
        # Mirror BmmBackward's operand order followed by transpose, rather
        # than choosing an algebraically equivalent GEMM with different layout.
        first_gradient = torch.bmm(inputs.transpose(1, 2), hidden_gradient).transpose(1, 2)
        second_gradient = torch.bmm(hidden.transpose(1, 2), gradient).transpose(1, 2)
        return source_gradient, *first_gradient.unbind(0), *second_gradient.unbind(0)


def repeated_kv_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    if attention_mask is not None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, **kwargs)
    # Turing's efficient SDPA supports equal head counts. Native GQA would
    # otherwise select math SDPA for an unmasked Qwen3 training batch.
    groups = module.num_key_value_groups
    output = F.scaled_dot_product_attention(
        query, repeat_kv(key, groups), repeat_kv(value, groups),
        dropout_p=dropout, scale=scaling, is_causal=module.is_causal and query.shape[2] > 1,
    )
    return output.transpose(1, 2).contiguous(), None


class SharedAdapter:
    def __init__(self, projections: dict[str, nn.Linear], spec: LoraSpec, seed: int):
        self.spec = spec
        self.scale = spec.alpha / spec.r
        self.weights: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        generator = torch.Generator(device="cpu").manual_seed(seed % (2**64))
        for name, layer in projections.items():
            if name.rsplit(".", 1)[-1] not in spec.targets:
                continue
            a = torch.empty((spec.r, layer.in_features), dtype=torch.float32, device="cpu")
            b = torch.empty((layer.out_features, spec.r), dtype=torch.float32, device="cpu")
            # Match PEFT's two Linear initializers followed by its explicit reset.
            for parameter in (a, b, a):
                nn.init.kaiming_uniform_(parameter, a=math.sqrt(5), generator=generator)
            b.zero_()
            self.weights[name] = tuple(
                nn.Parameter(tensor.to(layer.weight).float()) for tensor in (a, b)
            )
        if not self.weights:
            raise ValueError("adapter has no matching linear projections")

    def named_parameters(self):
        for name, (a, b) in self.weights.items():
            yield f"base_model.model.{name}.lora_A.weight", a
            yield f"base_model.model.{name}.lora_B.weight", b

    def parameters(self):
        return (parameter for _, parameter in self.named_parameters())

    def load_weights(self, weights):
        current = dict(self.named_parameters())
        if current.keys() != weights.keys():
            raise ValueError("adapter parameter names do not match")
        with torch.no_grad():
            for name, parameter in current.items():
                if parameter.shape != weights[name].shape:
                    raise ValueError(f"wrong adapter shape for {name}")
                parameter.copy_(weights[name])

    def export(self, destination: Path) -> None:
        config = LoraConfig(
            r=self.spec.r, lora_alpha=self.spec.alpha, target_modules=self.spec.targets,
            lora_dropout=0, bias="none", task_type="CAUSAL_LM", inference_mode=True,
            base_model_name_or_path=MODEL_ID, revision=MODEL_REVISION,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as staging:
            files = Path(staging)
            config.save_pretrained(files)
            save_file(
                {name: value.detach().cpu().contiguous() for name, value in self.named_parameters()},
                files / "adapter_model.safetensors", metadata={"format": "pt"},
            )
            publish_archive(files, destination)


class SharedModel:
    """Route LoRA residuals after each common, frozen Qwen projection."""

    def __init__(self, base: nn.Module, *, causal_sdpa: bool = False, grouped_lora: bool = False,
                 split_routing: bool = False, contiguous_lora: bool = False,
                 selective_contiguous: bool = False, lora_compute: str = "fp32",
                 fused_residual: bool = False, join_residuals: bool = False, grouped_autograd: bool = False):
        self.base = base.requires_grad_(False)
        self.causal_sdpa = causal_sdpa
        self.grouped_lora = grouped_lora or contiguous_lora or selective_contiguous or join_residuals or grouped_autograd
        self.contiguous_lora = contiguous_lora or selective_contiguous
        self.selective_contiguous = selective_contiguous
        self.lora_compute = lora_compute
        self.fused_residual = fused_residual
        self.join_residuals = join_residuals
        self.grouped_autograd = grouped_autograd
        self.split_routing = split_routing
        if causal_sdpa:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

            ALL_MASK_ATTENTION_FUNCTIONS.register("soup_repeated_kv_sdpa", sdpa_mask)
            ALL_ATTENTION_FUNCTIONS.register("soup_repeated_kv_sdpa", repeated_kv_sdpa)
        self.projections = {
            name: module for name, module in base.named_modules()
            if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in ALL_TARGETS
        }
        self.routes: ContextVar[tuple] = ContextVar("lora_row_routes", default=())
        self.uniform_targets: ContextVar[frozenset] = ContextVar("lora_uniform_targets", default=frozenset())
        self.joined_targets: ContextVar[frozenset] = ContextVar("lora_joined_targets", default=frozenset())
        self.source_splits: ContextVar[dict | None] = ContextVar("lora_source_splits", default=None)
        self.hooks = [module.register_forward_hook(self._hook(name))
                      for name, module in self.projections.items()]

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def new_adapter(self, spec: LoraSpec, seed: int) -> SharedAdapter:
        return SharedAdapter(self.projections, spec, seed)

    def forward(self, owners: tuple[SharedAdapter | None, ...], *, decoder_only: bool = False, **inputs):
        if len(owners) != inputs["input_ids"].shape[0]:
            raise ValueError("one adapter owner is required for every physical row")
        offset = 0
        groups = []
        for owner, group in groupby(owners):
            end = offset + sum(1 for _ in group)
            groups.append((owner, slice(offset, end)))
            offset = end
        token = self.routes.set(tuple(groups))
        uniform = self.uniform_targets.set(
            self._uniform_targets(groups, inputs["input_ids"].shape[1])
        ) if self.contiguous_lora else None
        joined = self.joined_targets.set(self._common_targets(groups)) if self.join_residuals else None
        splits = self.source_splits.set({}) if self.split_routing else None
        attention = self.base.config._attn_implementation if self.causal_sdpa else None
        try:
            if self.causal_sdpa:
                self.base.config._attn_implementation = "soup_repeated_kv_sdpa"
            model = self.base.model if decoder_only else self.base
            return model(**inputs)
        finally:
            if self.causal_sdpa:
                self.base.config._attn_implementation = attention
            if splits is not None:
                self.source_splits.reset(splits)
            if uniform is not None:
                self.uniform_targets.reset(uniform)
            if joined is not None:
                self.joined_targets.reset(joined)
            self.routes.reset(token)

    def _uniform_targets(self, groups, width):
        if len(groups) < 2 or any(owner is None for owner, _ in groups):
            return frozenset()
        layouts = {(owner.spec.r, owner.scale, rows.stop - rows.start) for owner, rows in groups}
        if len(layouts) != 1:
            return frozenset()
        if self.selective_contiguous:
            rank, _, rows = next(iter(layouts))
            if rank % 8 or rows < 2 or rows * width < 128:
                return frozenset()
        return frozenset.intersection(*(frozenset(owner.spec.targets) for owner, _ in groups))

    @staticmethod
    def _common_targets(groups):
        if len(groups) < 2 or any(owner is None for owner, _ in groups):
            return frozenset()
        if len({owner.scale for owner, _ in groups}) != 1:
            return frozenset()
        return frozenset.intersection(*(frozenset(owner.spec.targets) for owner, _ in groups))

    def _residual(self, project, source, first, second):
        # Conversion stays in the graph. Master weights and their accumulated
        # gradients are FP32, including when an individual GEMM takes FP16.
        first_dtype = first.dtype if self.lora_compute == "fp32" else torch.float16
        second_dtype = torch.float16 if self.lora_compute == "ab-fp16" else second.dtype
        hidden = project(source.to(first_dtype), first.to(first_dtype))
        return project(hidden.to(second_dtype), second.to(second_dtype)).to(second.dtype)

    @staticmethod
    def _batched_linear(source, weight):
        return torch.bmm(source, weight.transpose(1, 2))

    def _grouped_projection(self, source, first, second):
        if self.grouped_autograd and self.lora_compute == "fp32":
            return GroupedResidual.apply(source, *first, *second)
        return self._residual(self._batched_linear, source, torch.stack(first), torch.stack(second))

    def _add_residual(self, output, residual, scale):
        if self.fused_residual:
            # Scalar scaling and FP32 addition in one device operation.
            return torch.add(output, residual, alpha=scale).to(output.dtype)
        return (output + residual * scale).to(output.dtype)

    def _hook(self, name: str):
        target = name.rsplit(".", 1)[-1]
        def route(_module, inputs, output):
            groups = self.routes.get()
            if self.contiguous_lora and target in self.uniform_targets.get():
                # The group dimension is already present in row order. Keep a
                # single output add/cast; stacking the parameters preserves ownership.
                first, second = zip(*(owner.weights[name] for owner, _ in groups), strict=True)
                source = inputs[0].reshape(len(groups), -1, inputs[0].shape[-1])
                residual = self._grouped_projection(source, first, second)
                return self._add_residual(output, residual.reshape_as(output), groups[0][0].scale)
            if not any(adapter is not None and name in adapter.weights for adapter, _ in groups):
                return output
            source = inputs[0]
            join = self.join_residuals and target in self.joined_targets.get()
            if self.split_routing:
                if len(groups) == 1:
                    sources, outputs = (source,), (output,)
                else:
                    # One SplitWithSizesBackward rejoins gradients. Reuse the
                    # same split when multiple projections consume this input.
                    sizes = [rows.stop - rows.start for _, rows in groups]
                    splits = self.source_splits.get()
                    if id(source) not in splits:
                        splits[id(source)] = (source, source.split(sizes))
                    sources = splits[id(source)][1]
                    outputs = None if join else output.split(sizes)
            elif self.grouped_lora and len(groups) > 1:
                sources = tuple(source[rows] for _, rows in groups)
                outputs = None if join else tuple(output[rows] for _, rows in groups)
            else:
                pieces = []
                for adapter, rows in groups:
                    part = output[rows]
                    if adapter is not None and (pair := adapter.weights.get(name)) is not None:
                        a, b = pair
                        residual = self._residual(F.linear, source[rows], a, b)
                        part = self._add_residual(part, residual, adapter.scale)
                    pieces.append(part)
                return torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
            if self.grouped_lora and len(groups) > 1:
                return self._grouped_residuals(name, groups, sources, outputs, output)
            pieces = []
            for (adapter, _), part, rows in zip(groups, outputs, sources, strict=True):
                if adapter is not None and (pair := adapter.weights.get(name)) is not None:
                    a, b = pair
                    residual = self._residual(F.linear, rows, a, b)
                    part = self._add_residual(part, residual, adapter.scale)
                pieces.append(part)
            return torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
        return route

    def _grouped_residuals(self, name, groups, sources, outputs, output):
        buckets = defaultdict(list)
        joined = outputs is None
        pieces = [None] * len(groups) if joined else list(outputs)
        for i, ((adapter, _), rows) in enumerate(zip(groups, sources, strict=True)):
            if adapter is not None and (pair := adapter.weights.get(name)) is not None:
                a, b = pair
                buckets[(a.shape[0], rows.shape[0])].append((i, rows, a, b, adapter.scale))

        for bucket in buckets.values():
            if len(bucket) == 1:
                i, rows, a, b, scale = bucket[0]
                residual = self._residual(F.linear, rows, a, b)
                pieces[i] = residual if joined else self._add_residual(pieces[i], residual, scale)
                continue
            # Stack the original parameters in the graph so gradients return to their owners.
            inputs = torch.stack([rows for _, rows, _, _, _ in bucket]).flatten(1, -2)
            first = tuple(a for _, _, a, _, _ in bucket)
            second = tuple(b for _, _, _, b, _ in bucket)
            residuals = self._grouped_projection(inputs, first, second)
            for residual, (i, rows, _, _, scale) in zip(residuals, bucket, strict=True):
                residual = residual.reshape(*rows.shape[:-1], residual.shape[-1])
                pieces[i] = residual if joined else self._add_residual(pieces[i], residual, scale)
        merged = torch.cat(pieces, dim=0)
        # Every row has this target and the scale is common. Retain each
        # adapter's GEMM and join its residuals before one add and cast.
        return self._add_residual(output, merged, groups[0][0].scale) if joined else merged
