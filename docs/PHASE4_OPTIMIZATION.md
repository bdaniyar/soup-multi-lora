# Phase 4 performance optimization

Phase 4 starts from `a37335e68b3418cdc53e7a4c87ed8cc34a0c8ee5`. The first complete official run remains the baseline, with score **0.5331**, all gates passed and all 198 requests delivered. Its tested service source is `0227f0249698cdef5a9ca425fffa6a26ebd707a9`. The pass threshold is **1.20**. [Baseline metrics and evidence](../benchmarks/official-open-baseline.json)

## Baseline bottlenecks

| Scenario | Optimizer steps | Adapter participations in physical batches | Inferred physical passes | Participations per logical step | Median training window (s) | Median export (s) | Median POST (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steady | 600 | 3,361 | 1,740 | 5.60 | 52.05 | 0.099 | 0.541 |
| Burst | 1,044 | 5,560 | 2,836 | 5.33 | 62.56 | 0.098 | 0.538 |
| Mixed | 1,981 | 4,563 | 2,433 | 2.30 | 52.74 | 0.039 | 0.474 |
| Tiny | 2,087 | 2,087 | 1,107 | 1.00 | 20.98 | 0.092 | 0.189 |

Each mixed pass in the two-context baseline contributes two participations. The physical pass estimate subtracts one duplicate for each such pair. The Burst batch tier separately measured 526.1 s median end-to-end, 65.2 s median within the interleaved training window and 471.9 s median outside that window. Both GPUs had nominal job training windows covering most of the workload, about 892 and 916 seconds of the 916.9-second Burst. These windows include interleaving and CPU work. The preserved baseline images provide memory samples, with no exact historical GPU utilization or per-operation timing. The combined evidence identifies extensive fragmentation and insufficient throughput, with active-slot queueing cascading behind them. Export and POST medians are much smaller.

## Paired T4 controls

The pinned Qwen3-0.6B model ran on both Tesla T4s under Python 3.13.16 and Torch 2.11.0+cu130. Both used fresh adapters, the same inputs and optimizer settings per comparison and reversed configurations on the second device during the sweep. The two GPU processes ran concurrently in one session. This setup gives independent device results with possible shared CPU and disk contention. Each timed window includes adapter export and excludes model startup and job admission. The synchronized CUDA-event profile is separate.

The supervised-head path runs the same decoder over every causal input position. It gathers only hidden states at positions whose *next* token is supervised, projects those through Qwen's original tied head and computes FP32 cross-entropy over the full vocabulary. The per-adapter sum uses the original denominator over the whole optimizer step. With the same physical layout, the two-device maximum relative gradient error was 0.1680% raw and 0.1676% clipped. Maximum absolute post-update weight difference was 0.000134, maximum moment relative L2 was 0.0666%, and maximum absolute held-out loss difference was 0.001181. The same-layout neighbor-input replacement had exactly zero effect for the fixed adapter. The separately compared fused AdamW variant reached 0.7435% raw relative gradient and 0.001113 absolute held-out difference. All 16 archives across both GPUs reloaded through standard PEFT. The Phase 3 cross-layout 5% failure remains preserved.

| Change | Measured result | Decision |
|---|---|---|
| Supervised head at fixed 1,024 budget and original row cap | Medium workload, 4.15–8.87% more useful tokens/s. Peak reserved fell from 6.389 to 4.131 GiB. | Retain for targeted validation. |
| Actual length and 2,048 tokens | Medium workload, nine to five physical passes. Useful throughput reached 1,430–1,432 tok/s from 1,214–1,235 for the selected-only 1,024 control. Reserved peak 6.727 GiB. | Retain for targeted validation. |
| 3,072 or 4,096 tokens | Medium throughput stayed within about 1.2% of 2,048 on both devices. Heavy rank-64 and short mixed fixture peaked at 10.986 GiB at 4,096 and was slower than the 1,024 control. | Reject as a universal budget. |
| Three and four active adapters | Medium three-context workload had six of seven passes with three owners. Four contexts had eight of nine with four owners. Peak reserved was 6.746 and 7.297 GiB. Workload size increased with context count, so normalized rates are descriptive. | Target three contexts with a resident-state bound. |
| Length sorting within a step | At four contexts padding fell from 16,664 to 15,204 tokens and throughput rose 6.2–7.7%. It slightly reduced throughput in the two-context medium fixture. | Keep an opt-in flag. Omit from the first targeted configuration. |
| Fused AdamW | At 2,048 tokens, profiled medium optimizer plus export fell from 0.458–0.513 s to 0.227–0.228 s. Medium total throughput rose another 3.1–6.9%. | Retain for targeted validation. |
| Fast-slot reservation and aged work ordering | Local tests exercise fast admission, bounded aging and memory-based selection. Official deadline effect remains unmeasured. | Evaluate in the targeted run. |

In the medium profile, LM head and CE forward CUDA-event totals fell from approximately 70 and 75 ms to 16 and 8 ms. Synchronized backward wall time fell from 2.61–2.64 s to 2.47–2.54 s. Baseline forward/backward still dominate over isolated head and CE time. Routing and clipping remain candidates for profiling. The heavier mixed-shape test exposes the cost of padding short rows up to long ones, even when larger capacity reduces pass count. The experiment logged zero OOM or overflow retries.

The configured admission bound estimates FP32 parameters, gradients and two moments from the model's local geometry. It handles GPU activation pressure separately through the padded-token cap and the original retry/replay path. The experimental scheduler reserves one place on GPU 0 for fast work while its live jobs are batch-tier. For batch jobs it prefers lower encoded token work in a bounded look-ahead window, with FIFO for aged jobs. It uses only submitted jobs and service state. The selected projection, capacity, scheduler, length sorting and optimizer all have independent switches. The full-logit shared trainer and sequential PEFT modes remain available.

## Recovered official Burst and Tiny diagnostic

The notebook's saved run version 1 stayed queued and was canceled before execution. The subsequent interactive draft completed once. Its exported notebook retained the source, setup checks and targeted JSON. The draft already showed **Draft Session off** and **0 Active Events** during recovery. The final ZIP was created but its Kaggle working directory was empty after shutdown, so the ZIP could not be downloaded. The exported notebook and the three recovered cell logs are in `.local/phase4/targeted-recovered/`. The small sanitized summary and its checksums are tracked. [Targeted notebook](https://www.kaggle.com/code/dnaiyarbbb/notebookd6b7683c59/edit) · [Machine-readable summary](../benchmarks/phase4-official.json)

All 19 service archive members matched Git commit `5f4603d3101d624bbb77c198b7d9f184135aa4d2`; the embedded runner and diagnostic also matched that commit. The setup cell verified two T4 devices and the official kit hashes. The preserved stdout establishes successful dependency setup. It does not preserve the full runtime package inventory. The notebook ran supervised head, actual lengths, a 2,048 padded-token cap, three active contexts, fused AdamW, work-based scheduling and one reserved fast slot. The run reported 72.00 s readiness and took 24 min 55 s in the diagnostic process. Exact account billing is unavailable.

| Scenario | Makespan, baseline → targeted | Fast on time | Batch on time | Delivered | Jobs/GPU-hour | Ratio | Mean / worst loss delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Burst | 916.9 → 710.8 s | 2 → 3 / 6 | 15 → 21 / 50 | 56/56 | 33.4 → 60.8 | 0.2907 → 0.5292 | +0.0000503 / +0.0147873 |
| Tiny | 385.9 → 353.5 s | 12 → 11 / 12 | 48 → 48 / 48 | 60/60 | 279.9 → 300.4 | 0.9244 → 0.9921 | +0.0014765 / +0.0637130 |

Both quality checks and the public API probe passed. Both workers acknowledged Stop and exited with code 0. There were zero reported OOM or overflow retries. Maximum allocated and reserved memory were 9.38 and 13.85 GiB. The latter leaves about 1.15 GiB of a T4's 15 GiB above the measured reserved peak. Burst adapter participations in physical batches fell from 5,560 to 3,656. Median time spent outside training for Burst batch jobs fell from 471.9 to 318.6 s, still much larger than the 63.5 s training window. Tiny's one missed fast deadline disqualifies a universal deadline benefit claim. This combined experiment cannot attribute the deadline changes to individual flags. Isolation and the aggregate score require the full official run.

## Paired causal attention and length tuning

Both T4s ran two timed repetitions per variant with the same synthetic jobs, the pinned Qwen3 revision and Torch 2.11.0+cu130. The order of variants was reversed on the second GPU. The mixed-length fixture used three jobs, including rank 64 with all projections and long prompts. The short fixture used three jobs with batches of two to four rows. The timed scope was training and export after admission. The completed notebook took 354.71 s from source extraction to final ZIP. The draft was stopped at approximately eight minutes. [Private experiment notebook](https://www.kaggle.com/code/dnaiyarbbb/notebook9a8cad17ed/edit) · [Measurement and ZIP checksum](../benchmarks/phase4-experiments.json)

| Variant | Mixed-length useful tokens/s, device range | Short useful tokens/s, device range | Mixed-length reserved peak |
|---|---:|---:|---:|
| Burst/Tiny control | 1,101–1,213 | 894–895 | 11.16 GiB |
| Causal SDPA | 1,545–1,592 | 899–912 | 7.16 GiB |
| Length sort and padding bound | 1,087–1,205 | 898–914 | 13.71 GiB |
| Causal SDPA and padding bound | 1,643–1,647 | 916–934 | 7.26 GiB |

With right padding, every real query precedes all pad tokens. Causal attention therefore already blocks pads from every real query, and pad predictions have zero objective weight. Explicitly repeating Qwen3 key/value heads lets PyTorch choose equal-head efficient attention with the causal flag. The forward profile observed the efficient backend in all 28 layers for both masked and unmasked mixed inputs. The measured speedup therefore reflects changing the mask and SDPA execution path within that backend. Useful throughput increased 31.26–40.25% on mixed lengths and 0.56–1.90% on short rows. The physical batch layout stayed identical.

Maximum matched-layout raw/clipped gradient relative L2 was 0.7578%/0.7524%. Maximum absolute post-update weight difference was 0.000255. Maximum relative moment difference was 0.290%. The maximum held-out loss difference was 0.002149. Same-layout neighbor intervention produced exactly zero effect for the fixed adapter on both devices. All 12 archives reloaded through standard PEFT, with zero OOM or overflow retries across the timing cases. The separate Phase 3 cross-layout 5% failure remains recorded.

The 2/3 padding bound and sort together reduced mixed-fixture padding from 4,437 to 1,570 tokens but increased the number of forward/backward pairs from 19 to 21. On their own these options reduced useful throughput by 0.65–1.34%. Combined with causal SDPA they added approximately 3.5–6.3% over causal SDPA alone. That variant changes physical layouts and has no corresponding PEFT held-out parity result. The candidate for the full stand keeps the measured causal SDPA change and the Burst/Tiny rollout's physical planner and scheduler. Its exact source is `aff68d6d1f08ce7c794fda2df2ca9b6800329d04`. [Full private version](https://www.kaggle.com/code/dnaiyarbbb/notebook7d4a22a6d3?scriptVersionId=376780212)

## Reproduce and verify

- `uv run --locked pytest -q` ran **47 passed, 2 optional CUDA tests skipped**, one Starlette deprecation warning.
- `uv run --locked python -m scripts.phase4_baseline .local/phase31/official-v1/raw/stand-output` reconstructs the baseline profile from its preserved output.
- `uv run --locked python -m scripts.make_phase4_notebook --commit c2bc98f78f1d69736b48baeaab472eb7afd765e6` generates the paired synthetic notebook. Its two ZIPs are under `.local/phase4/t4-paired/`. The first Run All-to-Stop interval was 5 min 31 s. The draft later appeared active and was canceled through Active Events. Exact billing is unavailable. Kaggle displayed 26 hours remaining before the run.
- `uv run --locked python -m scripts.make_phase4_targeted --candidate 5f4603d3101d624bbb77c198b7d9f184135aa4d2 --commit 5f4603d3101d624bbb77c198b7d9f184135aa4d2 -- --supervised-head --actual-lengths --shared-token-budget 2048 --shared-capacity 3 --fused-adamw --schedule-by-work --reserve-fast` creates the targeted private notebook. Attach the official kit, use T4 ×2 and Internet, and choose Save & Run All once. The notebook verifies all kit files and uses the unmodified `stand_drive.py --scenarios burst,tiny`. Official quality output includes missing paths for scenarios outside this diagnostic. Its targeted summary reads the two selected quality results. Aggregate official score requires the full wrapper.
- `uv run --locked python -m scripts.make_phase4_notebook --tuning --commit b9a4a5106dbcbeccb3c00be7c19df7d71d33cea3 --output .local/phase4/soup-phase4-tuning.ipynb` creates the attention and padding A/B notebook.
- For the full official evaluation, run `uv run --locked python -m scripts.make_phase31_notebook official --phase4 --candidate aff68d6 --commit aff68d6 --output .local/phase4/soup-phase4-official.ipynb`. Import it in a private notebook, attach the official kit, enable T4 ×2 and Internet, and use Save & Run All once. The service uses the selected options through its normal `bash run.sh` entry point. The notebook invokes the unmodified `run_stand.sh`.

The new full version is running. The highest verified full official result is 0.5331. [Official score status](../benchmarks/phase4-official.json)
