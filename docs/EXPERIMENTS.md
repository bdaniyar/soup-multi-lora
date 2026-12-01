# Experiment plan

The table records measured outcomes as they become available. Public reference values are supplied benchmarks, and neither the score estimates nor the budgets below are measurements. The pass objective is ≥1.20, and 1.30–1.50 is an engineering target conditional on correct full runs.

| # | Hypothesis | How it will be tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Shared adapter batches improve throughput. | Mixed vs sequential adapter execution with a resident base on both GPUs. | Phase 3 synthetic trials: +18.1% and +18.7% useful tokens/s, 36 vs 59 physical forward/backward pairs per trial. | Preliminary throughput gain on a six-job synthetic workload. The registered cross-layout gradient check failed, and the steady-style confirmation remains pending. [Phase 3 verification](PHASE3_VERIFICATION.md) |
| 2 | Length buckets reduce padding and Mixed time. | Compare scheduler with and without length buckets. | Pending | Pending |
| 3 | Tiny jobs benefit from mixed-adapter batching. | Increase active distinct adapters at fixed step semantics and measure jobs/GPU-h. | Pending | Pending |
| 4 | Safe boundary preemption lowers fast p95. | Non-preemptive fast-first vs reselecting after committed optimizer steps. | Pending | Pending |
| 5 | Deadline-aware batching improves Burst deadline compliance. | Compare fast-first + FIFO with measured-laxity priority, bounded aging and the same batching limits. | Pending | Pending |
| 6 | Fused or foreach AdamW reduces optimizer overhead. | Compare default implementation against each explicit alternative. | Pending | Pending |
| 7 | Projecting only supervised positions reduces loss-path work and peak VRAM. | Compare all-token logits vs gathering causal positions before the same LM head. | Pending | Pending |
| 8 | Offloading inactive adapter state raises safe concurrency. | Keep all state resident vs boundary offload of paused jobs. | Pending | Pending |
| 9 | A T4-compatible backend improves step throughput. | Compare eager math vs verified efficient SDPA, or eager vs a compatible compiled path, one change at a time. | Pending | Pending |

## Controlled comparisons

Common controls are source revision, exact image and package manifest, same two GPUs unless the micro-test is explicitly single-device, model/tokenizer revision, job data/order/seed, same input arrivals, LR, logical steps and tensor dtypes. Warm the same shapes, measure several paired repetitions and log startup separately. CUDA events or synchronized timings measure GPU operations, monotonic clocks measure queue and completion. Compare repeated-seed variance and note measurement order or load variation. Avoid changes to generated job distribution or stand code. Common safety checks are archive round-trip, completed steps/deliveries, finite independent gradients, FP32 oracle parity on test shapes, and no change in token normalization. For release, the official per-scenario/per-job quality and isolation gates and full delivery are mandatory.

| # | Baseline → intervention / independent variable | Primary and guard metrics | Initial confirm criterion | Estimated later budget |
|---|---|---|---|---|
| 1 | One adapter active per pass → 2–4 with shared base GEMMs, same examples/per-job micro sizes where feasible. | Examples/s, real and padded tokens/s, GPU time/step, peak VRAM, held-out loss and cross-adapter parity. | ≥10% higher useful tokens/s on steady-style slices, no drift beyond parity and safety bounds. | 20–35 min |
| 2 | First-fit grouping → measured length buckets, same deadline policy and token cap. | Padding fraction, useful tokens/s, p95 fast latency, max late delay. | ≥20% relative padding reduction and ≥5% time gain or on-time improvement, with comparable fast p95 and complete delivery. | 10–20 min |
| 3 | Sequential Tiny jobs → mixed passes with 2, 4, then 8 active adapters if memory safe. | Jobs/GPU-h, optimizer/export time share, held-out losses. | ≥15% jobs/GPU-h gain without step-count or loss regressions. | 10–20 min |
| 4 | Whole-job nonpreemptive dispatch → step-boundary reselection, same workload and batch engine. | Fast p95/slowdown, batch on-time count, tail makespan and pause count. | ≥15% lower fast p95 in a queue stress slice, no lower total on-time count or missed eventual delivery. | 15–25 min |
| 5 | Strict fast-first + FIFO → estimated laxity, remaining work and aging on identical workers. | Burst batch on-time, fast on-time/p95, all-job makespan. | At least 5 more batch jobs on time on open Burst slice/full run, no reduction in fast on-time or overall rate. | 20–30 min |
| 6 | Explicit eager AdamW → foreach, then fused if available, identical FP32 state and clip. | Optimizer ms, total step time, peak memory, moment parity. | ≥10% optimizer improvement with equal semantics and ≥3% step benefit in Tiny. Roll back if peak hurts capacity. | 5–10 min |
| 7 | Every padded position projected → only positions with supervised next labels. | Logit/CE time, allocated and reserved peak, objective/gradient parity. | ≥20% peak reduction on a representative long slice or ≥10% CE path improvement, with parity. | 10–20 min |
| 8 | Resident paused states → async/controlled CPU offload at safe boundaries. | Max live adapters, peak VRAM/host RAM, transfer time, makespan/latency. | ≥25% increase in safe concurrent contexts, and equal-or-better useful throughput under pressure. No cursor/moment drift. | 10–20 min |
| 9 | Math/eager → forced eligible SDPA backend; test compilation separately after smoke. | Paired step latency, p95, cold time, exception count, memory, numerical parity. | ≥10% end-to-end step improvement, cold start ≤300 s and all gates retained. | 10–20 min |

The budgets are wall minutes in notebook sessions, often on T4 ×2. For two active devices the corresponding allocated device-hours are twice the session hours. Account quota charging can differ. Prioritize 1, 3, 7 and 5; other experiments need evidence that their bottleneck dominates. Track skipped/failed/rejected configurations with method and reason. Keep rejected hypotheses in the final Writeup.

Phase 3.1 verified three and four active contexts on one T4 with synthetic inputs. The production two-context candidate scored 0.5331 on the unchanged official open-seed stand and passed API, quality, isolation and delivery. Burst was the lowest ratio at 0.2907, with 17 of 56 on-time jobs. The earlier +18.1–18.7% throughput result remains scoped to the paired synthetic comparison. The official comparison uses the published reference. The first optimization experiments target Burst capacity and admission, with the numerical and official quality gates tracked separately. [Numerical diagnosis and priorities](PHASE3_NUMERICAL_DIAGNOSIS.md) · [Official baseline evidence](../benchmarks/official-open-baseline.json)

## Sequence and evidence

1. Local validation of formatting and synthetic HTTP/gradient/archive checks, then the small T4 import/injection/SDPA probe and a fresh real-model step with export on each GPU. Allow ~20–30 min.
2. Record persistent-model sequential timing, followed by mixed Torch parity with uneven lengths/ranks and a small canary/garbage-neighbor check. Allow ~20–40 min across both. Test isolated and cross-tenant paths first.
3. Use bounded synthetic or short external slices for specific hypotheses. Use official script scenario selection for full scenario-level comparisons only when useful, preserving its sources and reference. Rejudge release quality with unchanged official settings. Stop experiments with contract or correctness regressions, and record outcomes.
4. Run the full open stand on an early candidate and once on the selected release in a clean session. The harness estimates ~40 min per run, with extra budget for installation, cold start and review. Check both score gates and all jobs in isolation rounds. Keep an already working saved candidate while iterating.
5. Store small tables and metadata in `benchmarks/`, and generated artifacts/output in ignored dirs or the notebook. Capture commit, runtime/env, model revision, kit checksum/version, seed class, experiment flags, timings, on-time and total delivery, GPU-hour accounting, p95, quality deltas, isolation outcomes and raw result location. Omit tokens and raw tenant data.
