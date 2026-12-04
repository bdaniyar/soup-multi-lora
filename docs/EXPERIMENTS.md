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

## Phase 4 measurements

| # | Hypothesis | Test | Numeric result | Confirmed/rejected |
|---|---|---|---|---|
| A | Supervised-position projection reduces LM-head and CE overhead. | Paired full and selected paths at 1,024 padded tokens on both T4s. | Medium reserved VRAM 6.389 → 4.131 GiB, useful throughput +4.15–8.87%, maximum matched-layout raw-gradient error 0.1680%. | Confirmed on these fixtures. Official quality pending. |
| B | Raising the actual padded-token cap reduces fragmentation. | 1,024–4,096 tokens with short, medium and rank-64/short mixtures. | Medium 1,024 → 2,048 reduced 9 passes to 5. At 4,096 heavy peaked at 10.986 GiB reserved and had 17–19% lower useful throughput than the selected-head 1,024 control. | Confirmed for medium inputs. Rejected as a universal increase to 4,096. |
| C | Three or four available contexts improve batching. | Run two, three and four heterogeneous medium jobs. | Six of seven passes included three owners. Eight of nine passes included four. Reserved peaks were 6.746 and 7.297 GiB. | Confirmed participation. Capacity-to-throughput comparison needs the same complete workload. |
| D | Sorting by length inside logical steps consistently improves throughput. | Paired length sort at 2,048 with two, three and four contexts. | Four contexts reduced padding 16,664 → 15,204 and improved throughput 6.2–7.7%. Two contexts slowed slightly. | Rejected as a universal speedup. |
| E | Reserving one fast slot and aged token-work ordering improves deadline compliance. | Local scheduler regression plus combined Phase 4 Burst/Tiny diagnostic. | Burst 17 → 24 on-time and batch-tier time outside training 471.9 → 318.6 s median. Tiny 60 → 59 on-time. | Mixed result for the combined settings. Individual scheduler effect remains unmeasured. |
| F | Fused AdamW reduces optimizer overhead. | Paired eager and fused updates at 2,048 on T4. | Medium optimizer plus export 0.458–0.513 s → 0.227–0.228 s, useful throughput +3.1–6.9%. | Confirmed on the measured fixtures. |
| G | Right-padded causal SDPA with repeated KV heads improves throughput on T4. | Paired mixed-length and short jobs on each T4, fixed layout, two repetitions and standard PEFT reloading. Then a full run with the selected Phase 4 settings. | Mixed-length useful throughput +31.26–40.25% and peak reserved 11.16 → 7.16 GiB. Short throughput +0.56–1.90%. Maximum matched-layout raw gradient relative L2 0.7578%. | Confirmed for the measured mixed workload. The full candidate passed all gates. Its Burst ratio was unchanged from the combined targeted result. |
| H | An explicit padding bound and per-step length order improve the mixed-shape workload. | Same synthetic work with and without the padding bound and sort, separately from causal SDPA. | Padding 4,437 → 1,570 tokens and passes 19 → 21. Throughput −0.65–1.34% by itself and +3.5–6.3% when added to causal SDPA. | Rejected by itself. Combined variant remains experimental. |
| I | The selected Phase 4 profile reaches the required official open-seed score. | Unchanged full official stand on both T4s in a fresh saved version. | Score 0.5331 → 0.7433. All gates and all 198 deliveries passed. Burst remained the lowest ratio at 0.5292. | Rejected at 1.20. The result is the highest verified official score in the project. |

[Phase 4 report](PHASE4_OPTIMIZATION.md) · [Machine-readable results](../benchmarks/phase4-experiments.json)

## Phase 4.1 measurements

| # | Hypothesis | Test | Numeric result | Confirmed/rejected |
|---|---|---|---|---|
| 4.1-A | Better scheduling alone closes the passing-score gap. | Recalculate the maximum score with Phase 4 makespans and all jobs in SLA. | Estimated upper bound 1.0233 against 1.20. | Rejected at the observed makespans. |
| 4.1-B | Routing and LoRA operations are material GPU costs. | Two-device CUPTI profile on short, homogeneous r16 and mixed real-Qwen3 fixtures. | Routing and LoRA about 29.3–48.4% of linked accelerator time. Mixed 65,621 kernels in four profiled ticks. | Confirmed in profiled fixtures. The share of production makespan remains unmeasured. |
| 4.1-C | Compatible queue look-ahead and committed-step priority can improve fast deadlines without starving batch jobs. | Local capacity, aging, step-order and numerical regressions. | 50 local tests passed across the suite. Same-layout step-order control gave identical final adapter parameters. | Local semantics verified. Combined routing fast completion became slower on both T4s, 3.77/4.12 s → 4.41/4.27 s. Keep step priority off for the targeted run. |
| 4.1-D | Batch same-rank LoRA matrices and reuse row splits. | Same workloads, reverse execution order on the second T4. | Three homogeneous r16 adapters: 850/885 → 1,198/1,188 useful tokens/s; 25,011 → 18,955 device events. | Accepted for the combined trial. |
| 4.1-E | Limit padding with grouped routing. | Three real-model fixtures and independent matched-layout numerical controls. | Mixed throughput 984/1,026 → 1,548/1,549, peak reserved 7.32 → 6.44 GiB; max raw gradient difference 2.7152%, same-seed and neighbor differences zero. | Accepted for official scenario diagnostics. |
| 4.1-F | Unscale together or relax deterministic algorithms. | Paired single-factor comparisons on top of split routing. | Strict split 935/946 tok/s on homogeneous r16; foreach 893/929; relaxed CUDA 980/922. | Neither produced a consistent homogeneous gain. Retain strict CUDA and the original unscale path. |
| 4.1-G | Faster routing, less padding and balanced admission improve both service tiers. | Official Steady/Burst subset on two T4s. | Steady 341.5 s, 39/40 on time. Burst 540.7 s, 36/56 on time. All 96 quality checks passed. | Confirmed jointly for these scenarios. |
| 4.1-H | Contiguous output and a higher safe capacity improve throughput. | Paired T4 routing and allocator-gated 3,072 trials. | Homogeneous 1,181/1,108 → 1,227/1,324 tokens/s. Short and mixed routing gains inconsistent. 3,072 slower than 2,048 on both short and medium. | Retain grouped routing and the 2,048 cap for the full stand. |
| 4.1-I | The combined candidate retains quality and closes the passing-score gap. | Complete unchanged official open-seed evaluation with T4 ×2. | 0.7433 → 1.0394 against 1.20. All four gates passed and 198/198 adapters were delivered. Steady/Burst improved and Tiny missed two fast deadlines. | Quality confirmed. Passing threshold remains unmet. |

## Phase 4.2 measurements

| # | Hypothesis | Test | Numeric result | Confirmed/rejected |
|---|---|---|---|---|
| 4.2-A | Queue delay dominates Burst and compute time also matters for Mixed. | Reconstruct both clocks, join official drive to service telemetry and validate shapes offline. | Burst batch: 12/18 late jobs were unassigned at deadline, 358.25 s median queue. All three late Mixed fast jobs exceeded the deadline in their measured training window alone. | Confirmed for the Phase 4.1 run. |
| 4.2-B | Use contiguous routing only for compatible, large-enough groups. | Paired real-model fixtures and fixed-layout parity on both T4s. | Homogeneous useful throughput +12.26–26.06%, 18,955 → 14,383 CUDA events, raw gradients ≤0.8033% relative L2 error. Short and mixed effects straddled zero. | Accepted for targeted testing. |
| 4.2-C | FP16 LoRA GEMMs improve throughput while retaining FP32 master state. | Compare cast only through A and through both matrices, profile isolated GEMMs, and apply registered numerical checks on both T4s. | Tensor Core kernels observed. A and A+B FP16 reduced mixed peak reserved by about 1.24–1.29 GiB. Short throughput fell 2.12–8.61%. Raw gradient differences ≤2.2551%. | Numerical checks passed. Reject as the next throughput candidate. |
| 4.2-D | Four short, compatible resident adapters process a queue faster than three. | Fixed six-job synthetic queue on both T4s at capacities 2, 3 and 4. | Four versus three: +6.24–12.14% useful throughput, 12 → 10 passes, peak allocated 3.28–3.29 → 3.77 GiB. | Accepted for targeted testing with the short-job guard and existing 2,048 cap. |
| 4.2-E | Cost-aware admission improves both tiers. | Two paired HTTP runs per policy with the same staggered arrivals. | Cost shortened worst fast latency 2.8–8.5%, increased worst batch latency 7.4–12.3%, and changed makespan by −3.24% and +1.01%. | Retain balanced admission for the next candidate. |
| 4.2-F | Fusing scale and FP32 residual add reduces end-to-end LoRA time. | Per-device paired short, homogeneous and mixed trials with matching layouts. | 18,955 → 18,367 CUDA events, but homogeneous throughput fell 3.16–5.77%. Gradients and updates were exactly equal in the fuse-only intervention. | Reject as a throughput optimization for the next candidate. |
| 4.2-G | Selective routing and guarded fourth-context admission improve the official Steady and Burst scenarios. | Unchanged official scenario subset with the two options enabled. | Steady 353.1 → 334.6 s and 39 → 38 on time. Burst 519.3 → 509.6 s and 37 → 39 on time. Both quality checks passed and peak reserved was 14.37 GiB. | Both ratios improved. The missed fast deadline in Steady and 17 late Burst batch jobs remain. |
| 4.2-H | Joining residuals for common projections helps heterogeneous short batches. | Paired T4 test against selective contiguous with fixed layouts and numerical controls. | Short useful throughput +6.86–9.80%, mixed +1.14–3.65%. 17,986 → 16,875 mixed-tick events, exact checked gradients and updates. | Qualified for the Mixed/Tiny official subset. |
| 4.2-I | Joined residual routing with selective routing and guarded capacity improves Mixed and Tiny without a quality regression. | Unchanged official Mixed/Tiny subset through GPU Jupyter. | Mixed 404.3 → 392.6 s and 27 → 28 on time. Tiny 336.8 → 300.4 s and 58 → 59 on time. 90/90 quality checks passed. | Selected for the full stand. |
| 4.2-J | Bounded row-prefix search can reduce fragmentation at 2,048 padded tokens. | Local synthetic row-only planning and attempted two-T4 follow-up. | Local pass counts: short 3,208 → 2,533, mixed 7,948 → 7,266, larger batches 6,617 → 5,812. | GPU variant remains unqualified. Keep disabled. |
| 4.2-K | Selective routing, guarded capacity and joined residuals reach the full official threshold together. | Complete unchanged open-seed stand on one interactive T4 ×2 draft. | 1.0394 → 1.0506, all gates and 198 deliveries passed. Mixed ratio 0.9354 → 0.8840 and late jobs 25 → 27 overall. | Threshold hypothesis rejected. Preserve `517dee7` as the highest fully evaluated candidate. |

[Phase 4.2 results](PHASE42_OPTIMIZATION.md) · [Evidence manifest and data](../benchmarks/phase42-experiments.json)

## Phase 4.3 measurements

| # | Hypothesis | Test | Numeric result | Confirmed/rejected |
|---|---|---|---|---|
| 4.3-A | Physical row-prefix look-ahead reduces CUDA passes and improves useful throughput. | Paired short, medium and long workloads on both T4s with the Phase 4.2 routing configuration. | Passes unchanged at 8, 12 and 7. Medium throughput +3.94–4.02% and padded tokens 12,369 → 11,714. Short and long results straddled zero. Matched-layout parity was exact and 48 PEFT reloads passed. | Reject for the release candidate. Changed-layout numerical validation remains open. |

[Phase 4.3 results](PHASE43_OPTIMIZATION.md) · [Experiment data](../benchmarks/phase43-experiments.json)

## Sequence and evidence

1. Local validation of formatting and synthetic HTTP/gradient/archive checks, then the small T4 import/injection/SDPA probe and a fresh real-model step with export on each GPU. Allow ~20–30 min.
2. Record persistent-model sequential timing, followed by mixed Torch parity with uneven lengths/ranks and a small canary/garbage-neighbor check. Allow ~20–40 min across both. Test isolated and cross-tenant paths first.
3. Use bounded synthetic or short external slices for specific hypotheses. Use official script scenario selection for full scenario-level comparisons only when useful, preserving its sources and reference. Rejudge release quality with unchanged official settings. Stop experiments with contract or correctness regressions, and record outcomes.
4. Run the full open stand on an early candidate and once on the selected release in a clean session. The harness estimates ~40 min per run, with extra budget for installation, cold start and review. Check both score gates and all jobs in isolation rounds. Keep an already working saved candidate while iterating.
5. Store small tables and metadata in `benchmarks/`, and generated artifacts/output in ignored dirs or the notebook. Capture commit, runtime/env, model revision, kit checksum/version, seed class, experiment flags, timings, on-time and total delivery, GPU-hour accounting, p95, quality deltas, isolation outcomes and raw result location. Omit tokens and raw tenant data.
