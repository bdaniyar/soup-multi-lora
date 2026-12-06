# Phase 4.2 performance

The reviewed Phase 4.1 branch is pinned at `3586a21208658271cefd97fbbe3a9dcd5719b93a`. Its fully evaluated service `88a5c4da79fd244335f6d0f8086e4f5bed40176c` scored 1.0394 on the unchanged official open-seed stand. All gates passed and all 198 adapters were delivered. The passing threshold is 1.20. The original service and evidence are preserved. [Phase 4.1 official results](../benchmarks/phase41-official.json)

## Deadline diagnosis

The offline analysis joins the published drive to the service log by accepted job ID. For each scenario the start of the harness clock is bounded by observed submission, assignment, publish and completion order. The midpoint uncertainty is 0.044–0.152 s. The original service emitted assignment, start and completion events. Individual optimizer commit timestamps were absent. The analysis can determine remaining work exactly for unassigned jobs and reports unknown per-step progress for jobs already training. Phase 4.2 can capture supervisor receipt of each successful optimizer commit with `--profile-progress`.

| Scenario and tier | Late | Queue after POST acknowledgment, median | Assignment to training, median | Training, median | Deadline miss, median |
|---|---:|---:|---:|---:|---:|
| Steady fast | 1 | 17.35 s | 0.83 s | 51.47 s | 3.09 s |
| Burst fast | 1 | 10.65 s | 0.86 s | 51.99 s | 2.38 s |
| Burst batch | 18 | 358.25 s | 0.83 s | 57.95 s | 95.55 s |
| Mixed fast | 3 | 19.04 s | 0.43 s | 72.42 s | 29.05 s |
| Tiny fast | 2 | 10.37 s | 0.85 s | 55.27 s | 6.99 s |

- Twelve of 18 late Burst batch jobs were awaiting admission at the deadline. The harness submitted the late batch requests 17.63–29.93 s after their declared arrivals. The queue after the POST acknowledgment was 283.45–448.97 s, with both workers well balanced at 527 and 517 committed steps. The late batch jobs were rank 16 with seven targets and batch size 8. They used a median 56.5 physical participations for 18.5 logical steps. Reducing coordinator-to-worker delay alone could not recover their deadlines.
- All three late Mixed fast jobs exceeded their deadlines even at their actual training durations with queue delay removed. They had 48–112 logical steps, 100–176 physical participations, and up to 843 encoded tokens in a row. Their ranks were 4, 16 and 32. They overlapped active batch contexts on their worker. The worker step totals were 991 and 990. Step count balance alone obscures variation in the computational cost of a step.
- Both late Tiny fast jobs used logical batch size 1 and all seven target modules. They spent 7.80 and 12.95 s waiting after POST and 58.10 and 52.44 s training, respectively. Their deadlines were 60 s. Each used exactly one physical participation per logical step. Faster admission can recover part of the deficit, while faster per-step processing provides margin.
- Publication and polling after training took 0.18–0.52 s across the late jobs. The Steady and Burst fast jobs missed by less than 3.1 s and had enough window for their measured training if admitted sooner.

The open workload metadata is reconstructed offline with the original harness, the published Dolly revision and the pinned Qwen tokenizer. For every late job, the reconstructed tier, minimum and maximum lengths and optimizer step count match the service trace. The per-job JSON has no job IDs, seeds, examples or validation text. Production admission uses only data supplied in the API request and worker telemetry. [Per-job timing and provenance](../benchmarks/phase42-experiments.json)

The score is the geometric mean of the four scenario ratios when every gate passes. At the Phase 4.1 makespans, perfect deadline compliance would yield an estimated 1.2012. The Phase 4.2 engineering targets would yield approximately 1.2674, using the published reference rates. Meeting the Steady and Burst targets while Mixed and Tiny stay at their measured baseline values would yield only about 1.17. These calculations use observed or proposed makespans and rounded published rates.

## Paired experiments

The experimental options default to off. Cost admission estimates padded work, fragment count and optimizer overhead from encoded lengths, rank, target count and logical batch size. Per-worker observed throughput updates the conversion to seconds. Fast tasks use approximate slack and batch tasks combine estimated completion and bounded aging. The adaptive concurrency experiment permits a fourth context only for short low-rank batch jobs within a smaller aggregate resident-state bound. Both maintain the 2,048-padded-token planner cap.

Selective contiguous routing requires equal ranks, equal per-owner row count and a common projection. It also requires at least two rows and 128 padded positions per owner. The FP16 trials cast the A matrix inputs, or both A and B matrix inputs, for GEMMs while leaving FP32 parameters, gradient accumulation, loss scaling, clipping, residual addition and AdamW state in place. Section 1.4 of the brief allows a choice of adapter precision. The T4 supports half-precision Tensor Core inputs. The CUDA trials record the kernels chosen by PyTorch and use the existing numerical tolerances. [Competition kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data) · [NVIDIA Turing guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)

Generate the experiment notebook with `uv run --locked python -m scripts.make_phase41_notebook --stage phase42-compute --commit 14a8194 --output .local/phase42/soup-phase42-compute.ipynb`. Import into a private Kaggle notebook with Internet and T4 ×2. The two devices reverse variant order. The notebook preserves an evidence ZIP for setup and another for the compute stage.

Generate the separate scheduling notebook with `uv run --locked python -m scripts.make_phase41_notebook --stage phase42-admission --commit bf9830a --output .local/phase42/soup-phase42-admission.ipynb`. It submits the same staggered synthetic jobs over HTTP to both profiles, reverses policy order in the second pair, and records completed steps, worker shutdown, memory release, API latency and latency by tier. Both profiles use the same tracing and frozen-base checks. No official workload is used in either notebook.

### Saved CUDA trials

Both T4s completed the paired compute study. The 28-file source manifest matched Git at `14a81944c369dcb0f94c85e7f44c728b9e3d1607`. The setup and compute exit codes were 0. Kaggle recorded 407.3 s, with 388.40 s measured from extraction through evidence creation and 34.16 s for assets. The hardware was two 15,360 MiB T4s on driver 580.178.04 with Torch 2.11.0+cu130 and the pinned model revision `c1899de289a04d12100db370d81485cdf75e47ca`. The final ZIP is under `.local/phase42/compute-v1/` with SHA-256 `528dd299d304e020c2bd0212cfd4db3835e5ab2734bea34a932f0221172f942d`. [Private saved version 1](https://www.kaggle.com/code/dnaiyarbbb/notebookbd36bd0e76?scriptVersionId=377501640) · [Machine-readable results](../benchmarks/phase42-experiments.json)

| Change | Short useful tokens/s, relative | Homogeneous | Mixed | CUDA events in one homogeneous tick |
|---|---:|---:|---:|---:|
| Selective contiguous | −0.54% to +5.48% | +12.26% to +26.06% | −0.67% to +0.46% | 14,383 |
| A FP16 | −4.83% to −2.12% | +1.98% to +9.86% | +0.90% to +1.00% | 19,745 |
| A and B FP16 | −8.61% to −3.35% | −8.85% to +8.10% | +1.22% to +2.66% | 20,529 |

The control had 18,955 CUDA events. The isolated FP16 probes recorded the `turing_fp16_s1688gemm_fp16` Tensor Core family on both T4s. On the mixed fixture, the FP16 paths lowered peak reserved memory from 6.23 to 4.94–4.99 GiB. The short slowdowns and extra events outweigh the modest or inconsistent throughput gains for this candidate. Both FP16 options remain off.

The maximum relative L2 raw-gradient differences were 0.8033%, 0.8617% and 2.2551% for selective, A FP16 and A+B FP16, respectively, against the existing 5% tolerance. The corresponding clipped differences were 0.7936%, 0.8505% and 2.2551%. Maximum held-out absolute loss jumps were 0.001209, 0.003666 and 0.001248. Same-seed repeats and untouched owners in fixed-layout neighbor interventions were exactly equal on both devices. All 72 PEFT reloads completed with finite held-out losses. No overflow occurred in these parity runs. The original Phase 3 cross-layout failure is still recorded. [Phase 3.1 numerical history](PHASE3_NUMERICAL_DIAGNOSIS.md)

For the same six short synthetic jobs, capacity two, three and four needed 20, 12 and 10 physical passes. On the two devices, moving from three to four raised useful throughput by 6.24% and 12.14%, and increased peak allocated memory from 3.28–3.29 to 3.77 GiB. The allocator kept 5.71 and 6.70 GiB reserved through the warm sweep on the two devices. This checks the short case used to justify a guarded fourth context. It does not estimate the effect of four contexts on long jobs or the allocator peak of a cold full stand.

### Two-GPU scheduling comparison

Balanced and cost-based admission ran twice each with the same 12 synthetic HTTP jobs per trial and opposite order in the second pair. Balanced made 42.47 and 40.68 s, compared with 41.10 and 41.08 s for cost-based admission. Cost improved maximum fast latency by 8.5% and 2.8% but increased maximum batch latency by 7.4% and 12.3%. It also increased physical passes from 48 to 52. The next candidate retains balanced admission. This trial did not exercise jobs aged for 150 seconds or more.

Each run delivered 12 adapters and committed 79 optimizer updates, without retries. The authorization check passed and status p95 was 3.60–3.73 ms. Both worker exits were 0 in each trial and GPU memory returned to its pre-service level. The evidence elapsed time was 322.84 s. The ZIP under `.local/phase42/admission-v1/` has SHA-256 `7d1cfd898059d29e978c2ea264bc2d5f40e15e1608aaf36ec6000146231ddd42`. Its source manifest verified against `bf9830af8d77d2fcbb60d40efef660fc20cab86b`. [Private saved version 1](https://www.kaggle.com/code/dnaiyarbbb/notebook90b6c1eaa9?scriptVersionId=377504865)

### FP32 residual addition trial

The FP32 residual variant combined the alpha/r multiplication with the addition to the base output in one CUDA operation. It reduced a homogeneous tick from 18,955 to 18,367 device events, with identical checked gradients, AdamW state, parameters and held-out loss on both T4s. Homogeneous useful throughput decreased by 3.16–5.77%. The short and mixed effects were −0.30% to +1.58%. Adding selective contiguous routing yielded 14,187 events and +16.40–18.37% homogeneous throughput against the grouped control. The earlier paired trial already measured a material improvement from selective routing alone. Keep the fused residual off and take selective contiguous with the guarded short-job admission to the official Steady/Burst diagnostic.

The first saved version remained queued for approximately 12 minutes with no runtime and no output. It was cancelled before the interactive session. The notebook executed the same `0de13e62806aded0b2092636496681c738fa46d4` snapshot, required 267.71 s from extraction through archiving, and returned stage codes 0. All 48 standard PEFT reloads passed. The archive SHA-256 is `0ae07ec49769a8cb7fc23c28997fb8ea98dc853f1d0a630ff39c3aa0c23c463f`, preserved under `.local/phase42/residual-v1/`. The GPU draft was stopped after verifying the downloaded archive. [Kaggle development notebook](https://www.kaggle.com/code/dnaiyarbbb/notebook44e9cadd82/edit)

### Targeted official Steady and Burst over Kaggle Jupyter

The unmodified scenario drive and quality check used `bf9830af8d77d2fcbb60d40efef660fc20cab86b` with selective contiguous routing, guarded fourth-context admission, FP32 LoRA and progress telemetry. The published Phase 4.1 numbers are from the full reference comparison.

| Scenario | Makespan Phase 4.1 → Phase 4.2 | Fast in SLA | Batch in SLA | Fast p95 slowdown | Ratio |
|---|---:|---:|---:|---:|---:|
| Steady | 353.1 → 334.6 s | 12/13 → 11/13 | 27/27 → 27/27 | 5.254× → 4.294× | 1.0917 → 1.1225 |
| Burst | 519.3 → 509.6 s | 5/6 → 6/6 | 32/50 → 33/50 | 4.518× → 4.540× | 1.1166 → 1.1993 |

All 96 scenario adapters and the API probe adapter were delivered. API and both quality checks passed. The maximum validation-loss increase was 0.014795. Steady/Burst mean deltas were −0.002171 and +0.000039. The service committed 1,665 updates including the API probe and logged zero OOM retries, overflows or requeues. Cold readiness was 69.26 s, peak allocation 10.04 GiB and peak reservation 14.37 GiB. Both workers acknowledged Stop and exited 0. Both T4s were process-free at 0 MiB after the service. The experiment covered two scenarios and did not run official isolation.

VS Code executed the local notebook on the supported Kaggle Jupyter Server. A separate CPU-only kernel in that same runtime read the output directory and confirmed two T4s and 0 MiB after training. The notebook measured 1,273.55 s through archiving. Total draft time was approximately 48 minutes, including approximately 22 idle minutes after evidence creation while the client was unavailable. The downloaded archive was verified before stopping the draft. A Kaggle saved version is unavailable because execution was in the local notebook. The ZIP in `.local/phase42/targeted-v1/` verified 19 source files and 11 official kit files. Its SHA-256 is `0e92fb52b9621faaabfc316a2ff35cfeb6e21ea364336ebb949a24c1c60378e0`. [Private Kaggle draft](https://www.kaggle.com/code/dnaiyarbbb/notebookf6d9062ab0/edit)

Progress telemetry showed that eleven late Burst batch jobs still awaited admission, five were training around the deadline, and one was starting. Two of the training jobs had one commit left and missed by 0.46 and 1.57 s. The two late Steady fast jobs had two and five remaining commits, with three assigned adapters per affected worker. For late Steady and Burst jobs the median time from training start to the first observed commit was 2.76 and 3.10 s, respectively. The estimate uses coordinator timestamps with a bounded alignment error. [Joined deadline records](../benchmarks/phase42-experiments.json)

Run `uv run --locked python -m scripts.make_phase4_targeted --scenarios steady,burst --candidate bf9830a --commit bf9830a --output .local/phase42/soup-phase42-targeted-routing.ipynb -- --selective-contiguous --adaptive-concurrency --profile-progress` to reproduce the targeted configuration. For Mixed/Tiny, `uv run --locked python -m scripts.make_phase42_diagnostic` generates the paired residual-path trial and starts the unchanged targeted stand in the same runtime. The notebook qualifies residual joining only if the pre-registered numerical checks pass, with no retries, at least 3% useful throughput gain on both devices for at least one of the short and mixed fixtures, and no fixture regression greater than 5%.

### Joining common projection residuals

For a projection shared by all participating owners, the new path concatenates their FP32 residuals in row order and performs one scale, add and cast on the base output. Different ranks and row counts keep their own matrix products. Projections targeted by only some owners use the prior path. The paired comparison was against selective contiguous alone at source `d8a20c1d8cc04ef53bec5874bbc9c65660334e88`.

The short workload improved from 1,093 and 1,064 to 1,168 and 1,169 useful tokens/s on the two T4s (+6.86% and +9.80%). Mixed improved +3.65% and +1.14%. Homogeneous changed −2.15% and +3.25%. CUDA events in one mixed tick fell from 17,986 to 16,875. Fixed-layout gradients, losses, optimizer moments and weights were exactly equal to the control. Same-seed repeats and untouched neighboring adapters were exactly equal, and 24 PEFT reloads passed. The paired stage elapsed 192.96 s. The verified ZIP at `.local/phase42/joined-v1/` has SHA-256 `7e208141f44d9fe7d56256dc7b04f5ceea1d7467afe0e97b9a48402c13b24480`. The notebook selected the path for its Mixed/Tiny scenarios.

### Targeted official Mixed and Tiny over Kaggle Jupyter

The same T4 runtime executed the unchanged Mixed/Tiny scenario subset after CUDA qualification. The selected profile used FP32 adapter math, selective contiguous routing, guarded fourth-context admission and common projection residual joining.

| Scenario | Makespan Phase 4.1 → Phase 4.2 | Fast in SLA | Batch in SLA | Fast p95 slowdown | Ratio |
|---|---:|---:|---:|---:|---:|
| Mixed | 404.3 → 392.6 s | 6/9 → 7/9 | 21/21 → 21/21 | 6.575× → 6.020× | 0.9354 → 0.9992 |
| Tiny | 336.8 → 300.4 s | 10/12 → 11/12 | 48/48 → 48/48 | 5.324× → 3.931× | 1.0238 → 1.1678 |

The API and both quality checks passed. The 90 scenario adapters and one API probe adapter were delivered in 4,089 total commits. The mean loss shifts were −0.000062 on Mixed and +0.001328 on Tiny. The worst increases were 0.047380 and 0.063705. Cold readiness was 54.86 s, peak allocation 7.56 GiB and peak reservation 14.24 GiB. There were zero OOM retries, overflows or requeues. Both workers acknowledged Stop and exited 0, and post-service GPU sampling showed no processes and 0 MiB on both T4s. The subset measured 1,073.02 s through evidence archiving. The ZIP in `.local/phase42/mixed-tiny-v1/` has SHA-256 `42dbb551e1648be7f99ef8084398e6e6abbecc870be2089f4dcd9961f1f870eb`. It matched 19 source files and 11 official kit files. [Private Kaggle draft](https://www.kaggle.com/code/dnaiyarbbb/notebookf6d9062ab0/edit)

### Physical batch look-ahead

The experimental planner compares valid prefixes within the current logical steps. Its CPU regression verifies that every row and its denominator are preserved. On synthetic lengths, it reduced planner-only physical calls by 21.0%, 8.6% and 12.2% for the short, mixed and larger batches. Planner CPU costs rose from 0.52–1.27 ms to 1.11–3.22 ms per synthetic workload. The interactive continuation did not yield recoverable CUDA evidence. A later reconnect showed a fresh working directory. Keep the option disabled.

### Full stand candidate

Candidate `517dee72e8bb23c43c2f37bbeefe5043585af273` enables selective contiguous routing, guarded fourth-context admission and common projection residual joining in `bash run.sh`. It uses FP32 LoRA and balanced admission. The source archive SHA-256 is `dd1776c8cffa3ceeb777b03363631662b50c4f476347941b56c1a4d8020586a2`. Build the interactive reproduction with `uv run --locked python -m scripts.make_phase31_notebook official --phase4 --interactive --candidate 517dee7 --commit 517dee7 --output .local/phase42/soup-phase42-official-interactive.ipynb`. Local regression yielded 59 passed, two CUDA-only skips, and one pre-existing Starlette warning.

Kaggle displayed 18 quota hours before the saved development attempt on December 3 at approximately 20:42 Almaty time. After more than 35 minutes queued, Kaggle confirmed cancellation with 0 B of output before execution. [Cancelled saved development version](https://www.kaggle.com/code/dnaiyarbbb/notebook715e082a62?scriptVersionId=377720174)

One private interactive draft used the same competition input, Internet and candidate. The GPU preflight saw two Tesla T4s with 15,360 MiB each, a writable working directory, fresh source and output paths, and no CUDA processes. The source snapshot was verified and extracted at 21:45 Almaty time. VS Code did not connect to this draft. An editor input error ran the stand guard before setup defined `STAGES`. The participant then started the setup and stand cells in the same Kaggle draft. The source from the first successful extraction was used for the single full run. [Interactive draft](https://www.kaggle.com/code/dnaiyarbbb/notebook715e082a62/edit)

### Official results

**1.0506 against the 1.20 threshold.** All four official gates passed. The score is 1.08% higher than the Phase 4.1 score of 1.0394. Reaching 1.20 requires another 14.22% relative improvement. `Mixed` is recorded as `hetero` in the harness. Fast p95 is latency divided by the job's reference training time.

| Scenario | Makespan Phase 4.1 → Phase 4.2 | Fast in SLA | Batch in SLA | Fast p95 slowdown | Ratio |
|---|---:|---:|---:|---:|---:|
| Steady | 353.1 → 332.2 s | 12/13 → 10/13 | 27/27 → 27/27 | 5.254× → 4.045× | 1.0917 → 1.1010 |
| Burst | 519.3 → 517.7 s | 5/6 → 6/6 | 32/50 → 32/50 | 4.518× → 6.077× | 1.1166 → 1.1497 |
| Mixed | 404.3 → 412.0 s | 6/9 → 5/9 | 21/21 → 21/21 | 6.575× → 9.392× | 0.9354 → 0.8840 |
| Tiny | 336.8 → 316.7 s | 10/12 → 10/12 | 48/48 → 48/48 | 5.324× → 4.853× | 1.0238 → 1.0888 |

All 186 scenario adapters, 11 isolation adapters and the API probe adapter were delivered. The original scoring files are complete. There were 5,865 successful optimizer updates and no OOM retries, overflow retries or requeues. Cold service readiness was 95 s. Peak allocated and reserved memory were 10.01 and 14.28 GiB. The wrapper took 2,285.08 s with exit code 0. The GPU draft ran approximately 73 minutes, including setup and recovery before execution. After stopping it, Kaggle displayed `Quota: 12:18 / 30 hrs`, which implies approximately 17 h 42 min remaining. The model revision was `c1899de289a04d12100db370d81485cdf75e47ca`. Stand dependency planning and installation took 6.16 and 21.92 s, with `torch==2.11.0+cu130` preserved. Both T4s used driver `580.178.04`.

| Scenario | Mean loss delta | Worst loss delta | Quality checks passed |
|---|---:|---:|---:|
| Steady | −0.002161 | +0.013885 | 40/40 |
| Burst | +0.000004 | +0.014738 | 56/56 |
| Mixed | −0.000195 | +0.049215 | 30/30 |
| Tiny | +0.001472 | +0.065130 | 60/60 |

The largest scenario mean increase was 0.001472 against the 0.01 limit. The worst individual increase was 0.065130 against 0.10. The largest absolute canary-neighbor shift was 0.000988 against 0.03. Canary A's loss decreased from 7.313758 to 1.079461. The garbage-neighbor delta was 0.000267 against 0.03 and the isolation report flagged no reuse. The wrapper signaled the whole process group. Both workers exited with −15 and without Stop acknowledgments. Both worker PIDs were absent afterwards, and the last shutdown sample showed 0 MiB and no compute processes on both T4s. Kaggle showed **Draft Session off** and **0 Active Events** after download and verification.

The full run had 27 late jobs, compared with 25 in Phase 4.1. Of the 18 late Burst batch jobs, 12 still awaited admission at their deadline. Their median time from POST acknowledgment to assignment was 345.95 s and median training time was 49.15 s. Mixed had four late fast jobs. Two already spent 91.21 and 109.38 s in training against windows of 70.29 and 101.70 s. The other two trained for 39.99 and 17.94 s against 60 s windows. Their time outside training was enough to miss the deadline. Steady's three and Tiny's two late fast jobs were also in training or within the clock alignment uncertainty at their deadline. The logs did not record per-step timestamps for this candidate. Perfect deadline compliance at the measured makespans would give an estimated 1.2337, an arithmetic bound using rounded scenario ratios.

The official ZIP SHA-256 is `3958288710d58b691e65a55074c2ebec2c6d927f3bea87dbffa8a3e9deb95145`. It verified against 19 source files, 11 kit files and the original runner. The separate setup ZIP SHA-256 is `1d79c959ab68f0bc36c97f69adcebb3ca1f63c2666b32e700229a4d3464e4489`. Both archives and the raw results are in `.local/phase42/official-v1/`. This was an interactive draft run with a local evidence archive. The cancelled saved attempt remains recorded. [Official result record](../benchmarks/phase42-official.json)
