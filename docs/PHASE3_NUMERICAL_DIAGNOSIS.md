# Phase 3.1 numerical diagnosis and official baseline

The reviewed candidate is `0227f0249698cdef5a9ca425fffa6a26ebd707a9`. The diagnostic tooling adds experiment code outside the service. The runnable candidate, strict CUDA settings, original thresholds, archives and previous reports remain reproducible at their recorded revisions.

## Numerical controls

The fixed-checkpoint probe uses the final remainder of the same synthetic B job used in Phase 3. For each layout, it restores the preceding PEFT adapter weights and the same optimizer state. B retains the same valid token IDs, attention and supervision mask, shifted answer-token denominator, loss scale and learning rate. The variants compare a solo row, a second row with its adapter disabled, the second row with its trained adapter enabled, replacement tokens at fixed shape, 32 extra padding positions on the solo row, and a solo repeat.

The probe records absolute gradient L2 and maximum error, reference norm and RMS, sign changes, per-tensor and per-layer errors, clipped gradients, actual AdamW updates and moments. Separate traces inspect embedding, the first block's projections before and after LoRA, SDPA, MLP, residuals and RMSNorm, final normalization, and the LM head. It reports CE and backward separately. The optional one-device FP32 control promotes the same stored FP16 checkpoint and checks available VRAM first.

The T4 evidence inherited from Phase 3 shows 16.103% relative raw-gradient error across different layouts and learned checkpoints. Forced math SDPA showed 8.570%. Holding B's weights fixed and adding a second row with its own LoRA disabled produced 10.098%. Enabling the neighbor at that exact shape produced a zero difference and zero nonzero cross-gradient coordinates. The registered 5% different-layout check remains failed. PyTorch documents shape-dependent arithmetic for mathematically equivalent batched and sliced operations. The earlier T4 evidence locates the effect at a changed execution shape and leaves the first divergent FP16 operation unidentified. [Phase 3 verification](PHASE3_VERIFICATION.md) · [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html#batched-computations-or-slice-computations)

## Phase 3.1 local results

The tiny FP32 Qwen model had the original pinned tokenizer. All comparisons use synthetic jobs. The solo raw-gradient norm was 0.134058 with tensor RMS aggregated across the adapter of 0.00316682. The preceding two reference norms were 0.128863 and 0.122047.

| Intervention | Absolute raw-gradient L2 | Relative raw-gradient L2 | Relative AdamW update L2 | Opposite-sign gradient coordinates |
|---|---:|---:|---:|---:|
| Add a disabled neighbor, 1×84 to 2×84 | 0 | 0 | 0 | 0 |
| Enable its trained adapter at 2×84 | 0 | 0 | 0 | 0 |
| Replace neighbor tokens at 2×84 | 0 | 0 | 0 | 0 |
| Extend solo padding, 1×84 to 1×116 | `2.42e-8` | `1.81e-7` | `1.19e-6` | 0 |
| Repeat solo at 1×84 | 0 | 0 | 0 | 0 |

The padding case had identical loss and a first observed forward difference at the first SDPA output, relative L2 `1.06e-7`. The first registered backward difference was at the LM head, relative L2 `5.84e-10`. The first AdamW moment differed by `8.16e-8` relative L2. The reference norm was comparable to the preceding steps on this fixture.

The three-context and four-context CPU tests each completed six physical passes with two full-group forward/backward pairs. Jobs committed steps `6, 3, 2` and `6, 3, 2, 2`. The probe verified seeded epoch and remainder order, independent FP32 moments, zero cross-gradients and bitwise identical weights for the unchanged job after replacing every other job's input tokens at fixed shape. All seven original exports reloaded with finite held-out loss in PEFT. The test uses the direct shared trainer. Production GPU admission stays at two.

On macOS, the local suite reported **40 passed, 2 skipped**. The two skipped tests require CUDA opt-in. Dependency and lock checks and `bash -n run.sh` passed. Local raw probe outputs are under `.local/phase31/cpu/`.

## Phase 3.1 T4 results

The fixed-checkpoint T4 probe used B's third step with 19 supervised tokens and an exact match to solo PEFT gradients. Changing from `1×84` to `2×84` with the neighbor adapter disabled gave **10.0984%** relative raw-gradient L2, absolute L2 **1.11542** and reference L2 **11.04550**. The reference RMS was 0.005157, and the preceding two raw-gradient norms were 18.355 and 11.878. A near-zero denominator does not explain this result. There were 78,350 sign flips in 4,587,520 coordinates, 53,818 with at least one magnitude above 1% of that tensor's RMS. After clipping, the relative error was 10.1106%. The actual AdamW update differed by 10.1351% relative L2 and at most 0.0003161 per coordinate. The first and second moments differed by 4.4015% and 1.8915% relative L2. Absolute loss difference was 0.002607. Layer 3 had the largest relative layer gradient delta at 47.0%. The archive has the complete tensor trace.

Both embedding and the first input RMSNorm matched exactly. The first observed difference came from the frozen layer-0 `q_proj` linear output, before applying LoRA and before SDPA. Its absolute L2 was 0.058656 and relative L2 was 0.000319. The first monitored backward difference appeared at the LM head. Changing solo padding from `1×84` to `1×116` first differed at the frozen `k_proj` and changed the adapter gradient by 3.9858% relative L2. Promoting the same stored checkpoint to FP32 reduced the `1×84` versus `2×84` gradient difference to 0.00924%. This isolates the first divergence to shape-dependent floating-point arithmetic in a frozen projection. It does not identify the exact CUDA kernel or account for every later contribution. Neither precision control changed the production FP16 configuration.

At fixed shape, enabling the trained neighbor and replacing its tokens both gave exactly zero loss, gradient and update differences. The cross-gradient was zero. The same-shape solo repeat was bitwise identical. The diagnostic completed with its isolation assertions passing and separately recorded that the 5% cross-layout gradient limit was exceeded. The original Phase 3 failures stay recorded.

| T4 synthetic group | Optimizer steps by job | Common forward/backward pairs | Allocated / reserved peak |
|---|---|---:|---:|
| Three adapters | 6, 3, 2 | 2 of 6 | 4.00 / 4.84 GiB |
| Four adapters | 6, 3, 2, 2 | 2 of 6 | 4.83 / 6.19 GiB |

Both groups used heterogeneous ranks and target sets. Each full-group trace had exactly one forward and one backward. Job replay confirmed epoch order, remainders and independent FP32 AdamW moments. Cross-gradients were zero for every adapter, and replacing all neighbor inputs at fixed shape left the unchanged job's losses and weights identical. All seven original PEFT exports reloaded with finite held-out loss. These fixtures fit on one T4. Production stays at two contexts per GPU.

Kaggle version 1 remained queued and was canceled before execution after the official run finished. The interactive retry took 206.214 s from Run All to confirmed Stop, with 128.037 s from first cell to the last update. The fixed and group probes took 31.154 s and 24.045 s. Quick Save version 2 preserves the execution. The downloaded archive with the complete logs is under `.local/phase31/diagnosis-v2/`. Both notebooks ended with Draft Session off and Kaggle reported zero active events. [Private diagnostics notebook, version 2](https://www.kaggle.com/code/dnaiyarbbb/notebookd2c4407440?scriptVersionId=376686266) · [GPU evidence](../benchmarks/phase3-kaggle.json)

## Official open-seed run

The notebook embeds the reviewed candidate and verifies its ZIP and per-file hashes. It checks all eleven mounted official kit files against the original download. It invokes the unmodified `run_stand.sh` with a fresh `/kaggle/working/solution` and separate `/kaggle/working/stand-out`. The official evaluator and cold service use separate overlays and caches. The wrapper records `nvidia-smi` externally through its shutdown window and through evaluator startup. The evidence ZIP retains required logs and JSON, and full stand outputs remain in the saved notebook.

Kaggle saved the private execution as version 1 and reported a successful runtime of 3,193.2 s on T4 ×2. The official open-seed score in `drive/score.json` was **0.5331**, with all four scenarios and the API, quality and isolation gates passing. All 186 scenario adapters, 11 isolation adapters and the API probe adapter were delivered. The passing score is 1.20. [Private saved run and logs](https://www.kaggle.com/code/dnaiyarbbb/notebookf52a67b1ab/log?scriptVersionId=376660656) · [Official kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data) · [Baseline evidence](../benchmarks/official-open-baseline.json)

| Scenario | Delivered | On time | Fast on time | Batch on time | Makespan (s) | GPU-hours | On-time jobs/GPU-hour | Reference | Score ratio | Fast p95 | Mean / worst Δ loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Steady | 40/40 | 30/40 | 3/13 | 27/27 | 569.1 | 0.3161 | 94.9 | 182.1 | 0.5211 | 9.86 | −0.002149 / 0.014194 |
| Burst | 56/56 | 17/56 | 2/6 | 15/50 | 916.9 | 0.5094 | 33.4 | 114.9 | 0.2907 | 7.60 | −0.000006 / 0.014670 |
| Mixed (`hetero`) | 30/30 | 23/30 | 3/9 | 20/21 | 558.8 | 0.3104 | 74.1 | 128.5 | 0.5767 | 13.54 | −0.000200 / 0.048404 |
| Tiny | 60/60 | 60/60 | 12/12 | 48/48 | 385.9 | 0.2144 | 279.9 | 302.8 | 0.9244 | 4.41 | +0.001489 / 0.065697 |

The canary learned with loss decreasing from 7.314 to 1.078. All three neighbor checks passed, with the largest absolute shift 0.001112. The garbage-neighbor difference was 0.00002596 against a tolerance of 0.03. The aggregate fast p95 slowdown was 8.853. Burst has the largest measured score shortfall, with 39 missed deadlines and a maximum batch wait of 917 s. Mixed has the highest fast-tier p95 slowdown.

Cold readiness took 77 s. The official wrapper took 3,146.749 s. All 198 successful training reports recorded zero OOM and overflow retries and the dispatcher logged zero requeues. The maximum training high-water marks across devices were 7.261 GiB allocated and 9.922 GiB reserved. CUDA memory telemetry is cumulative per worker. Each worker loaded its model once. Python 3.13.16, Torch 2.11.0+cu130 and the protected CUDA packages were verified at the preserved pins. PEFT 0.22.0 used the unquantized path with the image's torchao 0.10.0 integration disabled. Both snapshot manifests and all 11 kit hashes match locally.

Both GPU memory measurements reached 0 MiB within 0.578 s of the first observed five-second wrapper wait and were still at 0 MiB at evaluator launch. The harness sends SIGTERM to the service process group. Both worker exit codes were −15 and neither sent an IPC Stop acknowledgment on this path. Both worker PIDs were gone at the end. The prior direct-shutdown verification retains its separate Stop acknowledgments and exit codes.

All ten primary outputs are in the checksummed local archive under `.local/phase31/official-v1/`. Kaggle retained 7 GB of full output including the trained adapters in `stand-out` and the materialized solution. Exact quota billing is unavailable. [Saved version output](https://www.kaggle.com/code/dnaiyarbbb/notebookf52a67b1ab/output?scriptVersionId=376660656)

## Experiment order for Phase 4

| Priority | Experiment | Evidence and proposed measurement | Estimated T4 session time |
|---|---|---|---:|
| 1 | Burst throughput and admission | Only 2/6 fast and 15/50 batch jobs met SLA. Burst batch median latency was 526.1 s, including 65.2 s in the measured interleaved training window and a median 471.9 s outside that window. Compare admission at committed-step boundaries and measure capacity to catch delay shifted to the batch tier. | 15–25 min |
| 2 | Supervised-position LM head and full-vocabulary CE | Forward/backward dominated the measured synthetic compute. Compare causal loss and gradients with the full-logit path, then measure allocated/reserved memory and useful tokens per second by sequence length. The fraction of official training time attributable to the LM head still needs instrumentation. | 10–20 min |
| 3 | Padded-token cap, active adapters and length bucketing | Phase 3 shared mode measured 19,471 padded for 17,338 useful tokens. Longer rows went alone under the cap. Change one variable at a time, compare VRAM, held-out losses and step counts, and track Mixed fast p95 alongside Burst. | 15–25 min |
| 4 | Small LoRA projections, hooks, AdamW and export | The synthetic shared optimizer-plus-export sum was 2.655–2.811 s against 15.470–16.553 s of forward/backward across workers. Median official exports were 0.027–0.103 s across tiers and scenarios. Profile routing and AdamW separately before changing them. | 10–15 min |

Burst is the largest measured opportunity. Start the comparison with the official scenario and measure both deadline compliance and service throughput so a scheduling change can be evaluated alongside the LM head and capacity measurements. Before comparing release candidates, rerun the official quality and isolation gates and retain both the original numerical failures and the new matched-layout results. [Measured Phase 3 timings](PHASE3_VERIFICATION.md#dual-t4-http-and-throughput)

**READY FOR PHASE 4 WITH DOCUMENTED NUMERICAL LIMITATIONS.** The official open-seed quality, isolation, API and delivery gates passed. The score of 0.5331 establishes the performance baseline for review. The original different-layout FP16 gradient limit remains failed, and hidden-seed results are unmeasured.
