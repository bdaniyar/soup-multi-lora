from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import chain, groupby
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .data import EncodedExample, IGNORE_INDEX, collate
from .routing import SharedAdapter, SharedModel
from .schema import TrainingRequest
from .training import Progress, SingleAdapterTrainer, _clock, logical_batches, make_optimizer

IndexRow = tuple[int, EncodedExample]


@dataclass
class LogicalStep:
    number: int
    rows: tuple[IndexRow, ...]
    denominator: int
    cursor: int = 0
    loss: torch.Tensor | None = None
    overflows: int = 0


@dataclass
class Context:
    assignment: str
    request: TrainingRequest
    adapter: SharedAdapter
    optimizer: torch.optim.AdamW
    steps: Iterator[tuple[IndexRow, ...]]
    candidate: Path
    progress: Progress
    scale: float
    tier: str = "batch"
    priority_turn: int = -1
    step: LogicalStep | None = None
    committed: int = 0
    started: float = field(default_factory=perf_counter)
    shared_batches: int = 0
    batches: int = 0
    oom_retries: int = 0
    overflows: int = 0
    total_step_seconds: float = 0
    encoded_lengths: tuple[int, ...] = ()

    def advance(self) -> None:
        rows = next(self.steps, None)
        self.step = None if rows is None else LogicalStep(
            self.committed + 1, rows, sum(row.supervised_tokens for _, row in rows)
        )

    def replay(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.step.cursor = 0
        self.step.loss = None


@dataclass(frozen=True)
class PhysicalRow:
    assignment: str
    step: int
    index: int
    example: EncodedExample


@dataclass(frozen=True)
class SharedCompletion:
    assignment: str
    steps: int
    report: dict


@dataclass(frozen=True)
class SharedFailure:
    assignment: str
    reason: str


class SharedTrainer:
    """One shared autograd graph per tick and one independent state machine per adapter."""

    def __init__(
        self, model_path: Path, device: torch.device, pad_id: int, *,
        profile: bool = False, base=None, token_budget: int = 1024, supervised_head: bool = False,
        actual_lengths: bool = False, length_aware: bool = False, fused_adamw: bool = False,
        causal_sdpa: bool = False, limit_padding: bool = False, prioritize_steps: bool = False,
        grouped_lora: bool = False, split_routing: bool = False, foreach_unscale: bool = False,
        contiguous_lora: bool = False, selective_contiguous: bool = False, lora_compute: str = "fp32",
        fused_residual: bool = False, join_residuals: bool = False, shape_lookahead: bool = False,
        fast_width_guard: bool = False, fast_rows_first: bool = False, grouped_autograd: bool = False,
        record_batch: Callable[[dict], None] | None = None,
        observe_step: Callable[[Context, str], None] | None = None,
    ):
        self.device = device
        self.pad_id = pad_id
        self.profile = profile
        self.token_budget = token_budget
        self.supervised_head = supervised_head
        self.actual_lengths = actual_lengths
        self.length_aware = length_aware
        self.fused_adamw = fused_adamw
        self.causal_sdpa = causal_sdpa
        self.limit_padding = limit_padding
        self.shape_lookahead = shape_lookahead
        self.fast_width_guard = fast_width_guard
        self.fast_rows_first = fast_rows_first
        self.prioritize_steps = prioritize_steps
        self.foreach_unscale = foreach_unscale
        self.preferred_step = None
        self.preferred_fast_commits = 0
        self.record_batch = record_batch
        self.observe_step = observe_step
        self.model_load_count = 1 if base is None else 0
        self.base = SingleAdapterTrainer(model_path, device, pad_id, profile=profile).base if base is None else base
        self.base.train()
        self.model = SharedModel(self.base, causal_sdpa=causal_sdpa, grouped_lora=grouped_lora,
                                 split_routing=split_routing, contiguous_lora=contiguous_lora,
                                 selective_contiguous=selective_contiguous, lora_compute=lora_compute,
                                 fused_residual=fused_residual, join_residuals=join_residuals,
                                 grouped_autograd=grouped_autograd)
        self.active: dict[str, Context] = {}
        self.turn = 0

    def admit(
        self, assignment: str, job: TrainingRequest, rows: tuple[EncodedExample, ...],
        candidate: Path, progress: Progress, *, tier: str = "batch",
    ) -> Context:
        if assignment in self.active or not rows or any(not row.supervised_tokens for row in rows):
            raise ValueError("duplicate assignment or unsupervised examples")
        adapter = self.model.new_adapter(job.lora, job.train.seed)
        steps = logical_batches(tuple(enumerate(rows)), job.train.batch_size, job.train.epochs, job.train.seed)
        if self.length_aware:
            # Sort only inside an already constructed logical step.
            steps = (tuple(sorted(step, key=lambda item: len(item[1].input_ids))) for step in steps)
        context = Context(
            assignment, job, adapter, make_optimizer(adapter.parameters(), job.train.lr, fused=self.fused_adamw),
            steps,
            candidate, progress, 128.0 if self.device.type == "cuda" else 1.0,
            tier=tier,
            encoded_lengths=tuple(len(row.input_ids) for row in rows),
        )
        context.advance()
        self.active[assignment] = context
        return context

    def _plan(self) -> tuple[PhysicalRow, ...]:
        contexts = list(self.active.values())
        turn = self.turn % len(contexts)
        order = contexts[turn:] + contexts[:turn]
        self.turn += 1
        if self.prioritize_steps:
            order = self._step_order(order)
        first = order[0]
        fast_width = 0
        if self.fast_width_guard and first.tier == "fast" and any(c.tier == "batch" for c in order):
            fast_width = len(first.step.rows[first.step.cursor][1].input_ids)
        groups: dict[str, list[PhysicalRow]] = {context.assignment: [] for context in order}
        count = longest = useful = 0
        offsets = range(max(context.request.train.batch_size for context in order))
        offers = ((context, offset) for offset in offsets for context in order)
        if self.fast_rows_first and first.tier == "fast":
            # Fill the leading fast owner's current step before offering spare
            # capacity to neighbors. The next tick still rotates to the next
            # owner; batch-led ticks retain the original round-robin offers.
            offers = chain(((first, offset) for offset in offsets),
                           ((context, offset) for offset in offsets for context in order if context is not first))
        for context, offset in offers:
            step = context.step
            position = step.cursor + offset
            limit = context.request.train.batch_size if self.actual_lengths else max(
                1, 1024 // context.request.train.max_len
            )
            if position >= len(step.rows) or offset >= limit or len(groups[context.assignment]) != offset:
                continue
            index, example = step.rows[position]
            length = len(example.input_ids)
            if fast_width and context.tier == "batch" and 2 * max(length, fast_width) > 3 * min(length, fast_width):
                continue
            padded = (count + 1) * max(longest, length)
            if count and padded > self.token_budget:
                continue
            if self.limit_padding and 3 * (useful + length) < 2 * padded:
                continue
            groups[context.assignment].append(PhysicalRow(context.assignment, step.number, index, example))
            count += 1
            longest = max(longest, length)
            useful += length
        greedy = tuple(row for group in groups.values() for row in group)
        if self.shape_lookahead and self.actual_lengths and self.length_aware and len(order) > 1 and not fast_width:
            return self._shape_batch(order, greedy, useful, count * longest)
        return greedy

    def _shape_batch(self, order, greedy, useful, padded):
        """Try compatible prefixes without delaying the first owner's next row."""
        candidates = [tuple(PhysicalRow(context.assignment, context.step.number, index, row)
                            for index, row in context.step.rows[context.step.cursor:]) for context in order]
        lengths = [tuple(len(row.example.input_ids) for row in group) for group in candidates]
        first_width = lengths[0][0]
        best = greedy
        # Estimate fixed work per pass and attention work per padded position.
        def efficiency(tokens, positions, width):
            return tokens / (384 + positions * (1 + width / 1024))

        best_useful = useful
        best_efficiency = efficiency(useful, padded, padded // len(greedy))
        for width in sorted({length for group in lengths for length in group
                             if first_width <= length <= self.token_budget}):
            room = self.token_budget // width
            counts = [0] * len(order)
            selected = tokens = actual_width = 0
            for offset in range(max(map(len, lengths))):
                for i, group in enumerate(lengths):
                    if selected == room:
                        break
                    if offset < len(group) and group[offset] <= width:
                        counts[i] += 1
                        selected += 1
                        tokens += group[offset]
                        actual_width = max(actual_width, group[offset])
                if selected == room:
                    break
            positions = actual_width * selected
            if tokens <= best_useful or (self.limit_padding and 3 * tokens < 2 * positions):
                continue
            score = efficiency(tokens, positions, actual_width)
            if score >= best_efficiency:
                best_efficiency, best_useful = score, tokens
                best = tuple(row for group, n in zip(candidates, counts, strict=True) for row in group[:n])
        return best

    def _step_order(self, order: list[Context]) -> list[Context]:
        preferred = self.active.get(self.preferred_step)
        if preferred is None:
            fast = min((c for c in order if c.tier == "fast"), key=lambda c: c.priority_turn, default=None)
            if fast is None:
                self.preferred_fast_commits = 0
                return order
            batch = min((c for c in order if c.tier == "batch"), key=lambda c: c.priority_turn, default=None)
            preferred = batch if batch is not None and self.preferred_fast_commits >= 2 else fast
            preferred.priority_turn = self.turn
            self.preferred_step = preferred.assignment
        return [preferred, *(context for context in order if context is not preferred)]

    def backward(self, rows: tuple[PhysicalRow, ...]):
        """Build separate losses and differentiate their sum through one model call."""
        examples = tuple(row.example for row in rows)
        owners = tuple(self.active[row.assignment].adapter for row in rows)
        ids, mask, labels = collate(examples, self.pad_id, self.device)
        start = _clock(self.device, self.profile)
        # With right padding, no real query can see a pad token through causal
        # attention. All pad predictions remain excluded from the objective.
        inputs = dict(input_ids=ids, attention_mask=None if self.causal_sdpa else mask, use_cache=False)
        if self.supervised_head:
            sums = self._supervised_losses(rows, owners, inputs)
        else:
            sums = self._full_losses(rows, owners, inputs, labels)
        forward_done = _clock(self.device, self.profile)
        objective = sum(
            value * (self.active[name].scale / self.active[name].step.denominator)
            for name, value in sums.items()
        )
        objective.backward()
        backward_done = _clock(self.device, self.profile)
        return {name: value.detach() for name, value in sums.items()}, forward_done - start, backward_done - forward_done

    def _full_losses(self, rows, owners, inputs, labels):
        logits = self.model.forward(owners, **inputs).logits
        losses = {}
        offset = 0
        for assignment, group in groupby(rows, key=lambda row: row.assignment):
            end = offset + sum(1 for _ in group)
            loss = F.cross_entropy(
                logits[offset:end, :-1].float().flatten(0, 1),
                labels[offset:end, 1:].reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum",
            )
            losses[assignment] = loss if assignment not in losses else losses[assignment] + loss
            offset = end
        return losses

    def _supervised_losses(self, rows, owners, inputs):
        hidden = self.model.forward(owners, decoder_only=True, **inputs).last_hidden_state
        width = hidden.shape[1]
        indices, targets, sizes = [], [], []
        for assignment, group in groupby(enumerate(rows), key=lambda item: item[1].assignment):
            first = len(indices)
            for index, row in group:
                for column, label in enumerate(row.example.labels[1:]):
                    if label != IGNORE_INDEX:
                        indices.append(index * width + column)
                        targets.append(label)
            sizes.append((assignment, len(indices) - first))
        positions = torch.tensor(indices, dtype=torch.long, device=self.device)
        labels = torch.tensor(targets, dtype=torch.long, device=self.device)
        # The indices are unique and in physical row order. Strict CUDA uses the
        # deterministic index_select backward for gradients to the full decoder.
        selected = hidden.flatten(0, 1).index_select(0, positions)
        logits = self.base.lm_head(selected)
        tokens = F.cross_entropy(logits.float(), labels, reduction="none")
        losses = {}
        offset = 0
        for assignment, size in sizes:
            loss = tokens[offset:offset + size].sum()
            losses[assignment] = loss if assignment not in losses else losses[assignment] + loss
            offset += size
        return losses

    def _failed(self, context: Context, reason: str) -> SharedFailure:
        self.active.pop(context.assignment)
        return SharedFailure(context.assignment, reason)

    def _finish_step(self, context: Context):
        step = context.step
        params = tuple(context.adapter.parameters())
        grads = tuple(parameter.grad for parameter in params)
        if any(grad is None for grad in grads):
            return self._failed(context, "MissingAdapterGradient")
        if context.scale != 1.0:
            if self.foreach_unscale:
                torch._foreach_div_(grads, context.scale)
            else:
                for grad in grads:
                    grad.div_(context.scale)
        norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0)
        loss = None
        if self.foreach_unscale:
            norm_value, loss = torch.stack((norm, step.loss)).tolist()
            finite = isfinite(norm_value) and isfinite(loss)
        else:
            finite = bool(torch.isfinite(norm) & torch.isfinite(step.loss))
        if not finite:
            if context.scale < 2**-7 or step.overflows >= 10:
                return self._failed(context, "NonfiniteAdapterGradient")
            context.scale /= 4
            step.overflows += 1
            context.overflows += 1
            context.replay()
            return None
        if self.observe_step is not None:
            self.observe_step(context, "unscaled")
        torch.nn.utils.clip_grads_with_norm_(params, 1.0, norm)
        if self.observe_step is not None:
            self.observe_step(context, "clipped")
        try:
            context.optimizer.step()
        except RuntimeError as exc:
            # The state may have changed. An entire assignment can be restarted by the coordinator.
            return self._failed(context, f"Optimizer:{type(exc).__name__}")
        if self.observe_step is not None:
            self.observe_step(context, "updated")
        context.optimizer.zero_grad(set_to_none=True)
        context.committed += 1
        if context.assignment == self.preferred_step:
            self.preferred_step = None
            self.preferred_fast_commits = min(self.preferred_fast_commits + 1, 2) if context.tier == "fast" else 0
        context.progress(float(step.loss) if loss is None else loss)
        context.advance()
        if context.step is not None:
            return None

        finished = perf_counter()
        try:
            context.adapter.export(context.candidate)
        except (RuntimeError, OSError, ValueError) as exc:
            return self._failed(context, f"Export:{type(exc).__name__}")
        self.active.pop(context.assignment)
        return SharedCompletion(context.assignment, context.committed, {
            "started": context.started, "finished": finished, "export_seconds": perf_counter() - finished,
            "total_step_seconds": context.total_step_seconds,
            "physical_batches": context.batches, "shared_batches": context.shared_batches,
            "retries": context.oom_retries + context.overflows, "oom_retries": context.oom_retries,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0,
            "min_encoded_tokens": min(context.encoded_lengths), "max_encoded_tokens": max(context.encoded_lengths),
        })

    def tick(self) -> list[SharedCompletion | SharedFailure]:
        if not self.active:
            return []
        started = perf_counter()
        rows = self._plan()
        counts = {}
        for row in rows:
            counts[row.assignment] = counts.get(row.assignment, 0) + 1
        participants = [self.active[name] for name in counts]
        try:
            sums, forward, backward = self.backward(rows)
        except torch.OutOfMemoryError:
            sums = None
        if sums is None:
            for context in participants:
                context.oom_retries += 1
                context.replay()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if len(rows) == 1:
                return [self._failed(participants[0], "SingleRowOOM")]
            padded = len(rows) * max(len(row.example.input_ids) for row in rows)
            self.token_budget = max(1, min(self.token_budget, padded // 2))
            return []

        elapsed = perf_counter() - started
        for context in participants:
            step = context.step
            step.cursor += counts[context.assignment]
            partial = sums[context.assignment] / step.denominator
            step.loss = partial if step.loss is None else step.loss + partial
            context.batches += 1
            context.shared_batches += len(participants) > 1
            context.total_step_seconds += elapsed

        outputs = []
        optimizer_start = _clock(self.device, self.profile)
        for context in participants:
            if context.step.cursor == len(context.step.rows):
                result = self._finish_step(context)
                if result is not None:
                    outputs.append(result)
        if self.record_batch is not None:
            self.record_batch({
                "assignments": list(counts), "sequences": len(rows),
                "supervised_tokens": sum(row.example.supervised_tokens for row in rows),
                "useful_tokens": sum(len(row.example.input_ids) for row in rows),
                "padded_tokens": len(rows) * max(len(row.example.input_ids) for row in rows),
                "forward_calls": 1, "backward_calls": 1, "forward_seconds": forward,
                "backward_seconds": backward, "optimizer_and_export_seconds": _clock(self.device, self.profile) - optimizer_start,
                "started": started, "compute_finished": started + elapsed, "finished": perf_counter(),
            })
        return outputs
