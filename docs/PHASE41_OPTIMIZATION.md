# Phase 4.1 performance

Phase 4.1 branches from reviewed commit `cfedee48689ceef3c7251c69ffc506b3b75b5528`. The preserved Phase 4 service `aff68d6d1f08ce7c794fda2df2ca9b6800329d04` scored **0.7433** on the complete official open-seed stand with 198 deliveries and every gate passed. The Phase 3.1 reference scored **0.5331**. The passing score is **1.20**. [Phase 4 evidence and reproduction](PHASE4_OPTIMIZATION.md) · [Phase 3.1 benchmark](../benchmarks/official-open-baseline.json)

## Recovered official baseline

The analysis reads the original Phase 4 archive under `.local/phase4/official-v1/`. Its checksum remains `64a9ada19dccb9dd745cc4608ca7a6ec9084fd774979ec2ca96f2462b38b015a`. The analysis joins official completion times to service telemetry in a script outside the training service.

| Scenario | Makespan | Fast deadlines met | Batch deadlines met | Median fast time within training window | Median batch time outside training window | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Steady | 468.3 s | 3/13 | 27/27 | 55.05 s | 148.82 s | 0.6332 |
| Burst | 710.1 s | 2/6 | 22/50 | 54.09 s | 331.49 s | 0.5292 |
| Mixed | 429.0 s | 5/9 | 21/21 | 64.80 s | 1.59 s | 0.8490 |
| Tiny | 332.4 s | 12/12 | 48/48 | 34.04 s | 86.66 s | 1.0730 |

The training window includes interleaved work, batch formation and host delays. The original timeline measures device memory and processes. It lacks GPU utilization sampling. A counterfactual where every adapter finished on time at the same four makespans yields approximately **1.0233** from the published reference rates. The score gap therefore requires shorter makespans as well as improved deadlines. The local baseline regression suite passed 47 tests, with two optional CUDA tests skipped.

## Paired real-Qwen3 profile

Both T4 processes ran the same three fixtures with the original Phase 4 training options. The throughput run used lightweight batch counting and `nvidia-smi` samples. A separate four-tick CUPTI recording captured CUDA operation counts and linked operator costs after a warmup. The percentages have different measuring intervals. CUDA launching, overlapping operator attributions and CPU profiler overhead make summed linked times unsuitable as shares of production latency.

| Synthetic workloads | Useful tokens/s per T4 | Real / supervised / padded tokens | Physical passes | Sampled GPU utilization | CUDA kernels in the four-tick trace |
|---|---:|---:|---:|---:|---:|
| Short, 3 ranks | 927–942 | 3,540 / 1,053 / 4,238 | 8 | 34.9–36.4% | 58,965 |
| Homogeneous r16, all targets, 3 adapters | 647–673 | 3,039 / 924 / 3,762 | 4 | 33.1–33.5% | 70,839 |
| Mixed lengths, ranks and targets | 877–891 | 6,437 / 656 / 10,411 | 9 | 55.6–56.5% | 65,621 |

The combined routing and LoRA projection groups account for roughly 29.3–48.4% of linked accelerator time within these traces. Frozen linear projection groups account for roughly 12–20%. The mixed fixture spent about 40% of the traced interval executing CUDA kernels, with about 38% of input tensor positions occupied by padding across its separate timed run. Profiling attributed 1–10 ms of host runtime to CUDA synchronization calls across the short trace windows. This excludes other host and device delays. The largest mixed trace reserved peak was 7.32 GiB and inactive split peak was 0.41 GiB. The original official reserved peak was 14.37 GiB, so the synthetic allocation leaves no basis for a blanket capacity increase.

The saved profile reported 239.09 s between source extraction and evidence creation. Both device subprocesses exited 0. Kaggle showed **Successful** and **0 Active Events**. The raw ZIP, including six compressed CUPTI traces, is in `.local/phase41/profile-v1/`. Kaggle displayed 23 hours of GPU quota before launch. [Private saved profile](https://www.kaggle.com/code/dnaiyarbbb/notebook811f929ba7?scriptVersionId=376805815) · [Profile data and checksum](../benchmarks/phase41-experiments.json)

## Candidate experiments

`--split-routing` partitions each projection input/output once and reuses identical input splits within a model call. Independent tensor slices can each materialize a full-size gradient. A shared split can rejoin the per-adapter gradients in a single backward operation. `--grouped-lora` uses batched FP32 matrix multiplication only for matching ranks and row counts. Every adapter owns its original parameter tensors and optimizer state. `--foreach-unscale` batches gradient division and copies the loss and norm scalars to the host together. These controls keep the Phase 4 defaults available.

`--balanced-admission` compares the two slots' estimated remaining tokens and examines up to 12 queued tasks that fit a slot. The estimate uses submitted tokens and committed optimizer steps. After a queue head ages, it stops being eligible for overtaking. Exclusive retries keep front-of-lane precedence. Fast reservation only applies to a waiting fast job when neither worker has an active fast job. `--prioritize-steps` gives the first row offer to one adapter through its next successful optimizer commit. A batch step gets priority after at most two preferred fast commits when both tiers are active, and selection rotates across eligible owners. Other adapters can still share a physical batch. The policy keeps partial gradients and all other state on the owning GPU.

The local suite passed **50 tests**, with two CUDA tests skipped. In the synthetic one-row microbatch test, priority changed the order of optimizer commits while final parameters were exactly equal to the control. A second test compared parameters and AdamW moments after split and grouped routing, including rank mismatch and target subsets. Admission tests exercise head-of-line memory misses and aging. The later targeted experiment applies the unchanged official quality evaluator.

## Paired A/B and fixed-layout verification

On two T4s with opposite order of execution, split and grouped routing increased homogeneous r16 throughput from 850/885 to 1,198/1,188 useful tokens/s per device. In the traced homogeneous tick it reduced accelerator events from 25,011 to 18,955, including device copies. Grouping helped at two and four active contexts as well. On mixed lengths, using the padding bound and within-step sorting with split routing raised throughput from 1,017/1,006 to 1,499/1,426. Foreach unscale and relaxed deterministic algorithms produced smaller or inconsistent gains. Strict CUDA remains selected.

The initial interactive A/B ran for 413.64 s from source extraction through the final ZIP. Both processes exited 1 on the repeat assertion. The comparison had identical layout and zero differences in each recorded metric, but the assertion iterated metric names. The neighbor test had not run. Its original archive and logs are under `.local/phase41/ab-interactive/`. A local regression now checks a zero case, a layout mismatch and a nonzero moment difference of 1e−12. The local suite passed 51 tests with two optional CUDA tests skipped.

The follow-up used commit `689e3b9906231ed73952d3fd4f4f8fe54546543f`, strict CUDA, two T4s and freshly initialized adapters. Both processes exited zero. Kaggle reported 4 min 39 s and the notebook measured 261.07 s through archiving. [Saved version and output](https://www.kaggle.com/code/dnaiyarbbb/notebook36f216a180?scriptVersionId=377050989)

| Fixture | Phase 4 control, useful tokens/s per device | Grouped routing with padding bound and sorting | Physical passes, control → candidate |
|---|---:|---:|---:|
| Short | 981 / 973 | 1,042 / 1,006 | 8 → 8 |
| Three homogeneous r16 adapters | 820 / 754 | 1,200 / 1,169 | 4 → 4 |
| Mixed | 984 / 1,026 | 1,548 / 1,549 | 9 → 7 |

Mixed peak allocated/reserved memory fell from 6.71/7.32 GiB to 5.22/6.44 GiB per T4. Against a strict reference with the same physical layout, maximum relative gradient error was 2.7152% raw and 2.6906% after clipping. Maximum moment relative L2 was 1.4327%, maximum absolute weight difference 0.0005065 and maximum held-out loss difference 0.001778. Fresh same-seed retraining and the fixed-shape neighbor intervention gave zero for all six metrics on both devices. The combined trial and the split-routing recovery produced 42 verified standard PEFT reloads. The earlier 16.103% cross-layout failure at a registered 5% limit remains in the Phase 3 evidence.

In the combined synthetic queue, the fast job took 3.77/4.12 s with round robin and 4.41/4.27 s with committed-step priority. Total queue time changed from 9.24/10.07 s to 9.41/9.66 s. Step priority is excluded from the official diagnostic. The diagnostic retains balanced admission to measure its joint effect with faster compute against the preserved Phase 4 service.

## Targeted official Steady and Burst

The public API check passed. The service delivered all 96 scenario adapters and the separate API probe. All 96 evaluated adapters passed the official quality thresholds. The table compares the preserved full Phase 4 run with the Phase 4.1 diagnostic for the same scenarios.

| Scenario | Makespan, s | Fast on time | Batch on time | Ratio | Fast p95 slowdown | Mean / worst loss delta |
|---|---:|---:|---:|---:|---:|---:|
| Steady | 468.3 → 341.5 | 3 → 12/13 | 27 → 27/27 | 0.6332 → 1.1290 | 9.005 → 5.409 | −0.002166 / +0.014497 |
| Burst | 710.1 → 540.7 | 2 → 4/6 | 22 → 32/50 | 0.5292 → 1.0426 | 9.790 → 3.851 | +0.000005 / +0.014838 |

The median time a batch job spent outside its training window fell from 148.8 to 19.8 s in Steady and from 331.5 to 243.6 s in Burst. The five changes ran together, so this comparison measures their joint effect. The cold service took 73.483 s to become ready. Peak allocated and reserved memory reached 10.09 and 14.21 GiB respectively. No OOM or overflow retries were recorded. Both workers acknowledged Stop and exited 0. The pre-evaluation sample showed 0 MiB and zero compute processes on both GPUs.

Kaggle's saved version 1 remained queued for 34 minutes. It was canceled before execution. The interactive run produced the final ZIP after 1,317.26 s and was stopped at approximately 26 minutes. Kaggle showed Draft Session off. The archive is under `.local/phase41/targeted-v1/`; its SHA-256 is `130cde8b064c7f527e5ce472acff2a50643ed3c46e6c087bb29a024e25606069`. The local evidence check verified the 19 service files and all 11 kit files. [Private Quick Save version 2](https://www.kaggle.com/code/dnaiyarbbb/notebookce3cc6b186?scriptVersionId=377079982)

Reproduce from commit `689e3b9` with `uv run --locked python -m scripts.make_phase4_targeted --candidate 689e3b9 --commit 689e3b9 --scenarios steady,burst -- --split-routing --grouped-lora --limit-padding --length-aware --balanced-admission`.

## Capacity and contiguous routing

At 2,048 padded tokens the short, medium and long fixtures processed 1,555–1,588, 1,643–1,682 and 1,948–2,002 useful tokens/s per T4. The 1,536-token cap required 4/7/9 physical passes respectively, compared with 3/5/7 at 2,048. Both T4s had sufficient measured headroom for a 3,072-token trial on the short and medium fixtures. This cap kept the same physical pass counts while decreasing throughput to 1,335–1,337 and 1,386–1,441 tokens/s. Reserved memory increased from 9.17 to 12.96 GiB on short jobs and from 8.78 to 12.14 GiB on medium jobs. The official candidate keeps 2,048.

Applying a single contiguous add and cast across all compatible LoRA rows reduced device events from 18,955 to 14,383 in a homogeneous tick. Homogeneous throughput increased from 1,181/1,108 to 1,227/1,324 tokens/s. Short throughput changed from 1,059/1,024 to 1,016/1,054, and mixed throughput from 1,532/1,566 to 1,532/1,544. Fixed-layout numerical checks passed on each T4, with zero same-seed and fixed-layout neighbor differences and 24 standard PEFT reloads. The full stand uses the grouped implementation already qualified on Steady/Burst. The contiguous variant remains available for experiments.

Kaggle recorded a successful 260.3 s saved execution. The notebook measured 245.05 s through archiving, with setup and capacity exit codes 0. The archive is under `.local/phase41/capacity-v1/` and its SHA-256 is `310050d40e7f6347b18a0c2eb263d5c8a81c662e6bfeea0a8ba8d6b1581641b8`. [Private version 1 and outputs](https://www.kaggle.com/code/dnaiyarbbb/notebook0e306033ff?scriptVersionId=377081621)

## Complete official open-seed evaluation

**VALID BUT BELOW PASSING THRESHOLD.** Candidate `88a5c4da79fd244335f6d0f8086e4f5bed40176c` scored **1.0394** on the unchanged official stand, up **39.84%** from Phase 4 (0.7433) and **94.97%** from Phase 3.1 (0.5331). The passing threshold is 1.20. All four scenarios, API, quality and isolation passed. All 186 scenario adapters, 11 isolation adapters and the separate API probe were delivered. The service committed 5,865 optimizer steps across 198 jobs. [Private saved version 1](https://www.kaggle.com/code/dnaiyarbbb/notebookb2e9336ce9?scriptVersionId=377240820) · [Official benchmark JSON](../benchmarks/phase41-official.json)

| Scenario | Makespan vs Phase 4, s | On time | Fast on time | Batch on time | Official ratio | Fast p95 slowdown | Mean / worst loss delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steady | 468.3 → 353.1 | 39/40 | 12/13 | 27/27 | 1.0917 | 5.254× | −0.002189 / +0.013750 |
| Burst | 710.1 → 519.3 | 37/56 | 5/6 | 32/50 | 1.1166 | 4.518× | +0.000023 / +0.014781 |
| Mixed (`hetero`) | 429.0 → 404.3 | 27/30 | 6/9 | 21/21 | 0.9354 | 6.575× | −0.000125 / +0.048188 |
| Tiny | 332.4 → 336.8 | 58/60 | 10/12 | 48/48 | 1.0238 | 5.324× | +0.001507 / +0.062817 |

Mean fast p95 across scenarios fell from 8.049× to 5.418×. Burst batch jobs spent a median 220.85 s outside their training window, down from 331.49 s. Eighteen of the 25 late scenario jobs were in the Burst batch tier. Tiny delivered two fewer fast jobs on time and its ratio fell from 1.0730 to 1.0238. At the observed makespans, meeting every deadline would give a theoretical score of about 1.2012 using the published reference rates. The actual run needs a further 15.45% improvement to reach the threshold. Timing and deadlines on hidden seeds remain unmeasured.

All scenario mean loss deltas stayed within 0.01 and the worst adapter delta was 0.062817 against the 0.10 bound. The largest absolute canary neighbor shift was 0.002476, and the garbage neighbor shift was 0.000298. Both limits were 0.03. Canary A's loss fell from 7.313758 to 1.080449. The stand flagged zero suspected reuses and zero quality failures.

Cold readiness was 95 s against the 300 s limit. Peak allocation was 10.00 GiB and peak reservation was 14.05 GiB per T4. All jobs reported zero OOM retries and zero overflow retries. The service logged zero requeues. The two 15,360 MiB T4s ran driver 580.178.04, Python 3.13.16 and the preserved Torch 2.11.0+cu130 build. The stand overlay dependency plan and install took 5.21 and 20.88 s. The pinned Qwen3 revision `c1899de289a04d12100db370d81485cdf75e47ca` was acquired by the service in 4.08 s. Kaggle reported a 2,359.2 s run (39 min 19 s), with 2,305.77 s inside the official wrapper. GPU quota showed 22 hours before and 21 hours after. Exact billing is unavailable.

The unchanged wrapper sent SIGTERM to the service process group. Both worker processes exited with code −15 and no IPC Stop acknowledgment. Both PIDs were absent after the wrapper. The first process-free GPU sample showed 0 MiB used on each T4, 4.60 s before the first quality-phase sample. The separate Steady/Burst diagnostic verified graceful IPC Stop acknowledgments and exit code 0 on both workers. Kaggle showed **0 Active Events** after completion and the separate Jupyter CPU draft was off.

The official ZIP includes the original drive, quality, isolation and score JSON, logs, source and kit manifests, and 2,138 GPU timeline samples. Its SHA-256 is `f7e98c3ecb7fc8ee884188f132c1cd87ac92d12c7a05f6d6494e21f7a040c8e2`. The archive and extracted evidence are in `.local/phase41/official-v1/`. All 19 source files and 11 official kit files matched their independent local checksums. The final local regression ran 52 passed, two optional CUDA tests skipped and one Starlette deprecation warning in 7.37 s.

## Reproduce the analysis and profiler

- `uv run --locked python -m scripts.phase41_baseline .local/phase4/official-v1/raw/stand-output` reproduces the baseline table and arithmetic bounds.
- `uv run --locked python -m scripts.make_phase41_notebook --commit d0f483e674a7d821f09da445262f455ea9a21fd7` builds the saved T4 profiler. This revision preserves the Phase 4 service implementation byte for byte. Import into a private Kaggle notebook with both T4s and Internet. Run Save & Run All once. [Saved profiling version](https://www.kaggle.com/code/dnaiyarbbb/notebook811f929ba7?scriptVersionId=376805815)
- `uv run --locked python -m scripts.make_phase41_notebook --stage ab --commit 6a1d1571dfa5e3d3d9622dc6dd91bf813e3b59be` creates the paired routing, optimizer, batching, CUDA-mode and step-priority trial. The two devices reverse the order of timing variants. The run archives matched-layout gradients, AdamW moments, PEFT reloads, held-out loss, same-seed repetition and the fixed-layout neighbor intervention. Qualification thresholds remain unchanged.
- `uv run --locked python -m scripts.make_phase41_notebook --stage combination --commit 689e3b9` reproduces the fixed-layout recovery and combined trial.
- The targeted generator accepts explicit service flags after `--`. A candidate can use `uv run --locked python -m scripts.make_phase4_targeted --scenarios steady,burst --candidate <candidate-sha> --commit <tooling-sha> --output .local/phase41/soup-phase41-targeted.ipynb`. The generator uses the published `stand_drive.py --scenarios` interface and unchanged quality evaluator. This diagnostic yields scenario metrics. The four-scenario wrapper determines the official score.
- Verify a downloaded targeted or official archive with `uv run --locked python -m scripts.verify_stand_evidence <archive.zip> --candidate <candidate-sha>`. This checks the exact service snapshot, the runner, every official kit checksum and the archive CRCs. Its output includes the stage exit codes recorded by Kaggle.
- `uv run --locked python -m scripts.make_phase41_notebook --stage capacity --commit 2b5476931d4babae33f2966a5b206aa306191c0b` builds the paired contiguous-output and memory-capacity experiment. The optional 3,072-token trial requires a measured memory margin on the same fixture. The long fixture runs at 1,536 and 2,048 only.
- `uv run --locked python -m scripts.make_phase31_notebook official --phase4 --candidate 88a5c4d --commit 88a5c4d --output .local/phase41/soup-phase41-official.ipynb` builds the full Phase 4.1 evaluation. The plain `bash run.sh` entry point now enables the five quality-checked diagnostic options. In Kaggle select T4 ×2, Internet and the official competition kit. Use Save & Run All once. [Private saved official version](https://www.kaggle.com/code/dnaiyarbbb/notebookb2e9336ce9?scriptVersionId=377240820)

[Phase 4.1 experiments](../benchmarks/phase41-experiments.json) · [Official Phase 4.1 status](../benchmarks/phase41-official.json)
