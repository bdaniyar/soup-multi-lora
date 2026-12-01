# Training semantics

## Phase 3 implementation

A worker holds one frozen base and an independent adapter, AdamW instance, seeded epoch permutation, logical-step cursor and scale for each accepted job. One physical batch passes through the entire base. Its FP16 logits are split into row groups for FP32 cross-entropy. If the physical batch contains part of the current step for A and B, the backward scalar adds `CE_sum_A × scale_A / N_A` and `CE_sum_B × scale_B / N_B`. Each denominator is counted over that job's complete logical step, including answer tokens that arrive in later micro-batches.

Each adapter receives gradients only from its own row group. At its step boundary, unscale its gradients once, check finite values, clip at norm 1, update that AdamW, clear its gradients and advance its cursor. When a forward or backward raises OOM, clear every participant's partial gradients and resume each affected step from its first row with the smaller batch limit. An overflow clears and replays only the affected adapter's current step with a lower scale. An optimizer exception ends that attempt because its moments may have been mutated. A fresh retry receives independent parameters and moments. [Numerical criteria and observations](PHASE3_VERIFICATION.md)

The correctness oracle is an independent single-adapter PyTorch step running the same model, labels, examples, parameter initialization and AdamW settings. Compare shared execution to that oracle before comparing official quality against the reference. See [Requirements](REQUIREMENTS.md) for the contract.

## Job lifecycle

1. Validate the HTTP body, including the tier, LoRA configuration, training bounds and Alpaca row types. Record the service-generated ID. Convert each example using `soup_cli.data.formats.format_to_messages(row, "alpaca")`. The optional input follows the instruction separated by a newline. Format the two messages using the pinned Qwen3 tokenizer and chat template.
2. Use `soup_cli.data.loss_mask.build_assistant_only_labels` from Soup 0.78.0 with the job's `max_len`. Preserve the template's assistant role header, empty thinking block, answer and end marker as defined by that helper. Token IDs and labels share the truncation boundary. Supervise `labels[:, 1:]` against `logits[:, :-1]`. Non-assistant positions and padding have label `-100`. Check that each prepared row has a shifted target. The official generator requires at least four for its samples. Treat this generator filter as an observation, not as a new API restriction.
3. Create independent adapter tensors for the requested seven-projection subset. `A` is Kaiming-uniform, `B` is zero, dropout is zero, scaling is `alpha/r`. Use a per-job CPU generator to initialize and produce each epoch permutation without reseeding any worker-global RNG. Duplicates are separate fresh contexts even if deterministic initialization gives identical values.
4. Build each logical step from up to `batch_size` examples of that job, including the smaller final step of each epoch. Precount its shifted supervised tokens. Schedule micro-batches subject to padded-token and attention-size budgets. Within a step, different users' rows can use different ranks, targets, and lengths. Finish the step before checkpointing its cursor.
5. Run the frozen FP16 Qwen base with `use_cache=False`, independent batch rows, right padding and attention masks. Apply differentiable LoRA projections to the rows owned by each adapter. Compute the sum of FP32 cross-entropies for each adapter's supervised tokens and use its step denominator.
6. Backpropagate each physical batch; accumulate into each adapter's own gradients. After its whole logical step, unscale exactly once if scaled, check finiteness, clip that adapter at global norm 1.0, then apply that adapter's AdamW. Keep its update count and moment tensors independent. Zero gradients with no shared aliases. Return to step 4 until all required steps are committed.
7. Export regular PEFT LoRA A/B keys and config matching the original base. Start with PEFT save/load in the oracle. For the custom route use a clean PEFT wrapper on a CPU-side model skeleton or a verified canonical state-dict mapping, then test fresh `PeftModel.from_pretrained` on the original base. Export only config and safetensors. Publish the archive before reporting `done`.

## Whole-step loss and organizer clarification

On **2026-11-29 at approximately 21:41 Almaty time (UTC+5)**, Soup team lead Baubek clarified §1.4 in Telegram, as provided by the participant:

> Normalised over the whole step: the reference sums the loss over all answer tokens of all micro-batches in the step and divides once by their total count, so 4 × 2 gives the same loss and gradient as one batch of 8, which is what §1.4 requires.

For adapter `a` and logical step `s`, let `N[a,s]` be its count of nonignored, causally shifted answer tokens. Backpropagate each physical batch using:

```text
physical objective = sum over present adapters a of CE_sum(a, this batch) / N[a,s]
logical loss(a,s)  = sum over its micro-batches of CE_sum(a, batch) / N[a,s]
```

The joint objective is a sum. With frozen base weights and independent rows, \(dL_b/d\theta_a=0\) for \(a\ne b\). There is no additional division by adapter count, micro-batch count, rows or total tokens from other users. For two micro-batches containing 2 and 8 comparable per-token gradients of 1 and 3, the correct gradient is `(2*1+8*3)/10 = 2.6`. Equal averaging gives 2.0. A final smaller epoch batch has its own denominator. Count labels after causal shift and exact truncation, before padding/packing. If a split contains no targets, it contributes zero; the entire accepted logical step must have a positive denominator.

Use FP16 base computation, explicit FP32 LoRA weights and gradients, FP32 CE, and FP32 AdamW moments. FP32 adapter parameters do not guarantee FP16 activation gradients are safe. Start with the unscaled oracle and compare against FP32 and real loss gates. If AMP scaling is needed, keep one fixed scale over every partial gradient sharing a physical backward until the commit boundary, or group only compatible in-flight steps. In a shared pass, avoid changing scale mid-accumulation. Unscale once per optimizer, inspect nonfinite gradients, clip after unscale, then commit that adapter once. On overflow, clear and replay the uncommitted logical step at a lower scale or with a proven stable precision path. An AMP-skipped update must not advance the example/step cursor. Keep scale decisions from altering another job's data, state, or denominator. AdamW settings are betas (0.9, 0.999), eps 1e-8, weight decay 0.01, constant job lr, no warmup. Fused and foreach paths are optional after parity.

## Model, routing, and memory

Qwen3-0.6B has 28 decoder layers, hidden width 1024, FFN width 3072, 16 query heads and 8 KV heads of width 128, rotary positions, grouped-query attention and tied token embeddings/LM head. Vocabulary size is 151,936. Pin the same released base/tokenizer revision used for the stand and record its commit. [Model card](https://huggingface.co/Qwen/Qwen3-0.6B), [model config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json), [Transformers Qwen3 implementation](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen3/modeling_qwen3.py)

| Layer (per decoder block) | Input → output |
|---|---|
| `q_proj` | 1024 → 2048 |
| `k_proj`, `v_proj` | 1024 → 1024 each |
| `o_proj` | 2048 → 1024 |
| `gate_proj`, `up_proj` | 1024 → 3072 each |
| `down_proj` | 3072 → 1024 |

For a projection with frozen weight `W`, compute `x Wᵀ + (alpha/r) (x Aᵀ) Bᵀ`, where `A` has shape `[r, in]` and `B` has shape `[out, r]`. Base parameters have `requires_grad=False`. Do not wrap the training base in `no_grad`: when an earlier adapter changes a hidden state, gradients must flow back through downstream frozen operations. Batch the base matmul across rows. For each target, group the rows by adapter key, apply each adapter's two matmuls and combine with differentiable out-of-place gather/index-add or concatenation preserving original row order. Untargeted projections have identically zero adapter contribution. Use native rank per group first. Grouped GEMM or rank padding with exact masks is an optimization only after parity. Do not switch a global active adapter in the middle of a shared graph.

First use padded independent sequences. Bucket similar lengths to limit padding, while retaining logical example ownership and scheduling fairness. Multiple examples packed into a single sequence require block-diagonal causal attention (or an independently tested equivalent), reset positions per example, segment-aware routing at every target layer, and an ignored transition label at each segment boundary. A flat causal mask leaks context across tenants even when user tokens have ignored loss. Packed masks can also force a slow SDPA backend on T4. Measure against length bucketing before adding packing.

Approximate lower bounds on device memory, excluding allocator reserve and activation/backward temporaries:

- ~1.11 GiB for ~596M frozen FP16 parameters with tied embeddings. Both workers hold a local copy. FP16 weights save memory but cannot justify bypassing the backward graph.
- All targets have `28 × 22528 × r` trainable parameters. At r16, ~10.09M parameters or ~154 MiB for FP32 weights, gradients and two AdamW moments together. At r64 the same terms total ~616 MiB. q/v-only r16 is ~35 MiB by the same accounting. Master copies or foreach/fused scratch can increase peaks.
- Each hidden state at 2,048 padded tokens and width 1024 uses ~4 MiB in FP16 per stored tensor. Attention and MLP save several differently sized tensors per layer; naive attention can create per-head quadratic score tensors. Measure peak allocated, reserved and free bytes for hetero shapes and CPU↔GPU copies before raising concurrency.
- Full-vocab logits for 2,048 positions need ~594 MiB in FP16 or ~1.16 GiB in FP32 before cross-entropy temporaries. First gather only the hidden states whose next-token targets are supervised, then apply the same tied LM head and summed CE with original labels. This preserves exact softmax over all 151,936 classes. Benchmark supervised-position chunking or checkpointed/fused linear CE only if it actually reduces backward peak. Separate chunks held in one graph can still retain all their logits. Keep full-logit and eager modes as correctness and backend fallbacks.
- Recompute activations via gradient checkpointing only after measuring memory headroom against time. Ensure dropout is zero and checkpoint recomputation has the same routing and per-adapter state versions.

## Numerical tests

Use fixed tensors or a seeded tiny Qwen3-shaped model and explicit captured permutations. Run one CLI-level integration against pinned Soup helpers, then run identical checks on both T4s with the real model and small inputs. Thresholds below are initial engineering checks for controlled micro-tests, independent of the official quality gate.

| Test | Verification |
|---|---|
| Full vs split steps | Compare scalar objective, raw per-parameter grads and one AdamW update for 8 examples vs 4+4 (and 3+3+2). |
| Unequal supervised lengths | Build token counts with deliberately different micro means. Verify sum/count and show the old mean-of-means formula fails. Include ignored and truncated labels. |
| Smaller final batch | For 10 examples, batch 4, epochs 2, check 4/4/2 per epoch, six commits, each epoch covers all ten examples and denominator for 2 is recomputed. |
| Multiple adapters | Interleave r4 q/v and r16 all-target rows with different denominators and lengths. Compare each to isolated stepping; change B's targets while keeping A fixed. Ensure no gradient for inactive adapters. |
| Gradient clip and AdamW | Scale one job above norm 1 and another below. Compute norms after accumulation and unscale, check update, moments, decay and step counters independently. Include active all-zero grads vs inactive `grad=None`. |
| AMP/OOM retry | Inject nonfinite gradients or recoverable OOM after a partial micro-batch. Confirm no stale gradient, lost example, double commit, or state mutation for unrelated jobs. |
| Export parity | Reload each archive into unmodified PEFT, confirm target/rank/config and matching eval logits within tolerance. Capture base weight checksums before/after. |
| Logit slice and packing | Compare gathered logits and CE against eager all-token oracle. For packing, perturb another segment including its length and verify unchanged attention/positions/gradients for first segment. |

For tiny synthetic CPU FP64 grad checks start at rtol `1e-9`, atol `1e-11`. For deterministic FP32 comparisons start at rtol `1e-4`, atol `1e-6`, plus relative aggregate gradient norm error ≤ `1e-4`. For FP16 forward with FP32 loss/params, a first smoke budget is relative aggregate gradient error ≤1%, per-loss absolute drift ≤0.003 for equivalent single steps and finite gradients for all active tensors. Inspect per-module outliers and repeated-seed drift before choosing a release threshold. Near-zero components use absolute error. Larger discrepancies require investigation instead of increasing tolerance to pass. Mathematically equivalent kernels can reorder arithmetic; neither GPU result nor serialized bytes are required to be bitwise identical. Official quality and isolation thresholds still apply.
