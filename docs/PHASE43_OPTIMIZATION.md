# Phase 4.3 performance

The reviewed checkpoint is `f181645a7f0d14b31afc112d50915a8f2b5fb405`. Its best fully evaluated service, `517dee72e8bb23c43c2f37bbeefe5043585af273`, scored 1.0506 on the complete official open-seed stand. All gates passed and 198 adapters were delivered. A score of 1.20 requires a further 14.22% increase. [Phase 4.2 evidence](../benchmarks/phase42-official.json)

## Physical batch look-ahead

Compare the verified grouped, split, selective-contiguous and joined FP32 routing configuration with the same settings and look-ahead enabled. Both T4s run short, uneven medium and long heterogeneous workloads with strict CUDA. Each timed pair reverses order within each device. The runs share logical steps, initial seeds, loss denominators and the 2,048 padded-token cap. Planner CPU time and per-owner progress are measured separately from the number of physical calls. Matched layouts require exact equivalence. A changed physical layout uses the existing Phase 3 thresholds, and same-seed repeats and same-layout neighbor interventions require exact equivalence.

Kaggle showed 17 hours of quota before the test. The setup archive verified 28 source files against candidate `a622b6c9942831c4c34a5e3b793ffc87c6979146`. The runtime reported two Tesla T4s with 15,360 MiB each and driver 580.178.04. Dependency and model preparation took 38.69 s. The setup ZIP SHA-256 is `91594ba500f195dfd812d1de24636f13e3c44f157b61b45ac8a83c26b5d1e5c3`. [Private interactive draft](https://www.kaggle.com/code/dnaiyarbbb/notebooka0eaab7c4b/edit)

| Fixture | Forward/backward calls, control → look-ahead | Padded tokens | Useful throughput change, T4 0 and 1 |
|---|---:|---:|---:|
| Short | 8 → 8 | 4,238 → 4,238 | +0.66%, −2.70% |
| Uneven medium | 12 → 12 | 12,369 → 11,714 | +3.94%, +4.02% |
| Long heterogeneous | 7 → 7 | 6,819 → 6,819 | +0.65%, −2.12% |

Medium planner CPU time increased from 0.38–0.44 to 0.96–0.97 ms per complete workload. The profiled medium tick changed from 16,816 to 19,827 CUDA events, and peak reservation rose from 7.91 to 8.02 GiB. All timed runs committed the same expected steps without retries. The paired numerical fixtures kept the same physical layout. Raw and clipped gradients, optimizer moments, parameters and held-out losses were identical. Same-seed and same-layout neighbor checks were exact, and all 48 PEFT reloads passed. The numerical fixtures did not validate the layout change observed in the separate medium timing fixture.

Keep look-ahead disabled for the candidate. The medium effect alone does not justify promotion and the three fixtures had no reduction in physical calls. The final ZIP verified 28 files and both zero stage codes. Its SHA-256 is `0b8eb15874f64ef8e555d81ec30fb01950521bc1b8ad731cb95856d25c685782`. The run took 282.35 s from source extraction to archiving. The reconnected editor showed **Draft Session off**, then Kaggle's account-wide events showed an active entry for the same notebook. Kaggle later confirmed cancellation of that account event before the backlog comparison started. [Machine-readable metrics](../benchmarks/phase43-experiments.json)

Reproduce the experiment with `uv run --locked python -m scripts.make_phase41_notebook --stage phase42-planner --interactive --commit a622b6c --output .local/phase43/soup-phase43-planner.ipynb`.

## Long-backlog admission

The full Phase 4.2 run left 12 of 18 late Burst batch jobs waiting for GPU admission at the deadline. The baseline batch queue usually switches from a 12-job look-ahead to serving the head at an age of 120 s. The experimental policy compares up to 24 compatible tasks, continuously discounts their estimated remaining time by age and prioritizes work that can still finish in the public 360 s batch window. A head older than 240 seconds can be passed at most twice before the next compatible admission. Fast requests keep their existing queue ordering. Work placement uses the estimated remaining cost and the completed training work observed on each device. The policy is opt-in through `--backlog-admission`.

The paired synthetic test uses 42 accepted jobs and 534 optimizer commits per policy with 36 batch jobs and 6 fast jobs. The targets are 60 s for fast requests and 360 s for batch requests. Backlog coverage requires observing tasks waiting beyond the old 120 s age boundary. Report full delivery, status latency, makespan, deadline counts, maximum queue age and actual GPU release before the official Burst subset.

Build the private draft with `uv run --locked python -m scripts.make_phase41_notebook --stage phase43-backlog --interactive --commit 15d38a4 --output .local/phase43/soup-phase43-backlog.ipynb`. The source ZIP SHA-256 is `ba1448cfd2e3aca17fa79cd2413ad3c3b5b3bcd22abcb4fc5301c911f7e98687` and all 28 embedded files were verified locally. The local suite passed 60 tests with two CUDA-only skips. [Private backlog draft](https://www.kaggle.com/code/dnaiyarbbb/notebook4716731b1b/edit)

On December 4, Kaggle initially declined to start B because A occupied its single interactive GPU slot. Stopping A from Active Events produced `Cancelled` and `0 Active Events`. Kaggle showed 16 hours of quota before B. The private T4 ×2 draft with Internet started run `20261204T082622.052298Z` at 13:26 Almaty time. Its embedded snapshot matched source commit `15d38a4`, all 28 files verified, setup completed, and all 11 kit checksums matched.

The 146 KB admission archive and 11 KB setup archive were recovered through Kaggle Output after the Jupyter/VS Code connection was unavailable. Both files were verified in `~/Downloads`. The admission ZIP passed its CRC check, its local SHA-256 is `336e765e2034de867fd633984b353cdf0943f3db27dbeedfbc848e79647083e9`, and the pinned 28-file source manifest and `setup=0, admission=0` stage codes passed local verification. The run took 501.83 seconds from its recorded start to its final evidence update. Kaggle showed 28 minutes of draft uptime at shutdown. The notebook was stopped only after archive verification. Its status changed to `Cancelled`, Draft Session showed off, and the account reported zero active events.

| Policy | Makespan | Useful tokens/s | Fast on time | Batch on time | Maximum batch queue | Peak reserved |
|---|---:|---:|---:|---:|---:|---:|
| Control | 201.06 s | 1,718 | 5/6 | 36/36 | 172.08 s | 9.62 GiB |
| Gradual backlog | 197.93 s | 1,745 | 6/6 | 36/36 | 156.25 s | 10.60 GiB |

Both policies accepted and delivered the same 42 jobs, committed 534 steps, exited both workers with code 0, and released GPU memory. The backlog variant improved makespan by 1.56%, useful throughput by 1.58%, maximum batch wait by 15.83 s, and met all six synthetic fast targets. It used 11 fewer physical batches and 6,925 fewer padded tokens. Batch delivery stayed at 36/36 in both variants. Twelve backlog tasks in the treatment began after 120 s, compared with ten in control, so gradual aging did not remove long queue waits. Peak reserved memory increased by 0.98 GiB. These measurements support keeping the opt-in policy for the targeted official Burst diagnostic. They do not establish an official score or qualify the full competition run.

To build the targeted Burst notebook after scheduler qualification:

```bash
uv run --locked python -m scripts.make_phase4_targeted \
  --candidate 15d38a4 --commit 15d38a4 --scenarios burst \
  --output .local/phase43/soup-phase43-burst.ipynb -- --backlog-admission --profile-progress
```

### Kaggle CLI Burst diagnostic

On December 4, the prepared current-source notebook was uploaded with the official Kaggle CLI as private kernel version 1 after checking that the target had no queued or running session. The existing title and slug were preserved. The CLI reported Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.16.1, PEFT 0.22.0 and soup-cli 0.78.0. Two Tesla T4 GPUs (15,360 MiB each) and driver 580.178.04 were verified. The official kit mounted at `/kaggle/input/soup-backend-multi-lora`; all 11 expected files matched their hashes. All 19 embedded source files matched candidate `c0219eadba1f2a316101861b825a3223ed7097d3` and snapshot `10fdd74e3434d5098651c2d2324c7e1e0ae376e4c1cdee6d70a0a2c81688c95d`.

The setup returned in 78.02 s, dependency installation took 23.25 s, and the targeted scenario process ran for 886.23 s. Burst delivered all 56 jobs in 509.9 s (0.2833 GPU-hours): 45/56 were on time, including 6/6 fast and 39/50 batch jobs. The reported subset ratio was 1.3821, with 158.8 in-SLA jobs per GPU-hour, against 1.1497 and 132.1 in Phase 4.2. Makespan moved from 517.7 s to 509.9 s; batch on-time delivery rose from 32/50 to 39/50 while fast delivery stayed 6/6. This subset ratio is not an aggregate competition score.

Quality passed for all 56 scored jobs (mean loss delta 0.0000285; maximum 0.01466), and all API checks passed. There were no OOM or overflow retries. Peak allocation/reservation was 9.90/14.34 GiB. Both workers acknowledged Stop and exited 0; post-shutdown GPU samples showed no compute processes and 0 MiB used on both T4s. Both downloaded evidence archives passed CRC verification: `soup-phase4-targeted-20261204T100208.432913Z-setup.zip` (SHA-256 `65fbf63c756567423cb13eba0154f636b03365059250a0020317e9689062edc4`) and `soup-phase4-targeted-20261204T100208.432913Z-targeted.zip` (SHA-256 `2cd447a9930306c7c34adf9b76f8d511a6a6e4118d59e05abce773b2cb3e8e6c`). They are preserved under `.local/phase43/cli-evidence/burst-v1`; machine-readable metrics are in [phase43-experiments.json](../benchmarks/phase43-experiments.json). The best fully evaluated score remains 1.0506 because this diagnostic ran Burst only.

## Fast-job width comparison

Two late Mixed fast jobs spent longer in training than their deadline allowed. The experimental `--fast-width-guard` uses round-robin leading owners. On a fast-led pass it skips a batch row when the ratio between its encoded width and the fast owner's next row exceeds 1.5. The original planner remains available on batch-led turns, preserving admission and completion opportunities. Every row stays in its original logical step with the same per-adapter token denominator. This targets excess padded computation on fast-led passes without prioritizing an owner across multiple commits.

The paired notebook uses a short rank-8 fast owner at 69–114 tokens and a long rank-64 fast owner at 397–442 tokens. Each shares a worker with one similar-width and one different-width batch owner. Evaluate time to the last fast commit, all-work wall time, padded tokens, physical calls, CUDA memory and any retry. Check exact parity at matched layouts and apply the registered mixed-layout thresholds if the layout changes. Same-seed runs and same-layout neighbor interventions must be exact. GPU qualification is pending. The local suite passed 61 tests with two CUDA-only skips.

Build the paired draft with `uv run --locked python -m scripts.make_phase41_notebook --stage phase43-fast-width --interactive --commit f88af16 --output .local/phase43/soup-phase43-fast-width.ipynb`.

The targeted diagnostic generator now includes the private interactive GPU preflight by default. Its Burst and Mixed/Tiny notebooks each passed local verification of all 19 embedded service files, 11 official kit checksums, runner bytes, scenario selection and service flags. The full local suite passed 61 tests, with two CUDA-only skips and one Starlette warning.

The next current-source qualification is prepared at `.local/phase43/soup-phase43-hetero-fast-width-c0219.ipynb`, pinned to `c0219eadba1f2a316101861b825a3223ed7097d3`, for `hetero,tiny` with `--fast-width-guard --profile-progress`. The notebook source archive and CRC verify locally; the CPU regression suite passed 61 tests with two CUDA-only skips. This targets the Phase 4.2 Hetero ratio of 0.884 and its 5/9 fast on-time result. The CLI pushed this notebook as version 2 only after version 1 completed and its evidence was saved. Version 2 remained queued for approximately 18 minutes and was cancelled before execution; the CLI confirmed `CANCEL_ACKNOWLEDGED`. The source and cancellation receipt are preserved at `.local/kaggle-cli/cancelled-v2`. A single retry as version 3 ran at approximately 18:30 Almaty time and completed through CLI. Its downloaded notebook cells exactly matched the prepared source; private visibility, T4 ×2, Internet and competition input were also verified through CLI. Current experiment state is in [phase43-experiments.json](../benchmarks/phase43-experiments.json).

```bash
uv run --locked python -m scripts.make_phase4_targeted \
  --candidate f88af16 --commit f88af16 --scenarios hetero,tiny \
  --output .local/phase43/soup-phase43-mixed-tiny.ipynb -- --fast-width-guard --profile-progress
```

### Hetero/Tiny CLI result and next latency hypothesis

Version 3 delivered and scored all 90 scenario adapters. Hetero makespan was 399.5 s (Phase 4.2: 412.0 s), fast on-time delivery was 7/9 (5/9), batch delivery stayed 21/21, and the ratio was 0.9821 (0.8840). Tiny makespan was 304.8 s (316.7 s), fast on-time delivery was 11/12 (10/12), batch stayed 48/48, and the ratio was 1.1506 (1.0888). These are targeted scenario ratios; there is no new aggregate official score.

Selected-scenario quality and API passed. Hetero mean/worst loss deltas were −0.000222/0.048907; Tiny was 0.001492/0.064417. No OOM or overflow retries occurred. Cold readiness was 78.00 s, targeted wall time 1,092.27 s, and peak allocated/reserved memory 7.85/14.32 GiB. Both workers acknowledged Stop and exited 0. The post-service sample showed no compute processes and 0 MiB used on both T4s. Setup and targeted stage codes were both 0. Both downloaded archives passed CRC; the targeted ZIP SHA-256 is `c2234733da8b1ece83d7a7a401fe177b6f908107ae22d9ce06b5c52dee00e91c` (119,195 bytes). The setup ZIP is `b3e2c897288e92cfd4f4329dd685f3d46d2505dafb072126de0f332584f4e13b` (25,063 bytes). Evidence is under `.local/phase43/cli-evidence/hetero-tiny-v3` and `~/Downloads/phase43-hetero-tiny-cli-v3`.

Offline timing reconstruction found two remaining late Hetero fast jobs. One trained for 111.33 s against a 101.70 s window and used 167 physical participations for 112 commits. The other trained for 57.06 s and waited about 8.01 s before training against a 60 s window, with 107 participations for 48 commits. The remaining late Tiny fast job trained for 46.97 s, waited 13.46 s, and finished at 60.59 s. The fast job's reference windows are used only for this offline diagnosis, outside the service.

The new opt-in `--fast-rows-first` hypothesis fills the leading fast owner's current logical step before offering remaining space to neighbors. Every next tick still rotates to another owner; batch-led ticks retain the original offer order. It does not retain priority across a commit, pause adapters, or change row membership, loss denominators, precision or optimizer state. The next paired T4 experiment compares the control, width guard, and width guard plus fast rows first. CUDA numerical qualification and the complete stand remain pending.

The local suite passed 62 tests with two CUDA-only skips and one existing Starlette warning. The first new CPU fixture, using identical token IDs at all input positions, failed its new 1e-6 absolute / 1e-4 relative parameter assertion: maximum weight difference 0.00003505, raw-gradient absolute difference 0.0000001267, and query-gradient norms 0–0.0000002301. That failed attempt is retained in the experiment JSON. The regression fixture now uses diverse token IDs and retains the same assertions; it checks rotation, partial epoch steps, loss denominators, unchanged base weights and AdamW state. Registered CUDA thresholds and the original Phase 3 numerical failure remain unchanged.

## Official evaluation

### CUDA qualification failure retained

The paired experiment at `de47b9042e4529f2a494e96ea026ae77d313a255` completed on both T4s, with both worker exit codes 0 and 78 finite standard PEFT reloads. On the long fast fixture, fast rows first reduced last-fast-commit time from 7.22/7.24 s to 4.80/4.82 s, while total useful throughput changed by +1.46%/−0.56%. On the short fixture, width guard reached 4.65/4.73 s against 5.95/6.28 s; adding fast rows first reached 4.76/4.79 s. These timing gains do not qualify either feature for release.

Both width guard and fast rows first failed the unchanged cross-layout numerical limits on both GPUs. Maximum raw/clipped gradient relative errors were 34.57%/35.06%, maximum weight difference 0.001288 and maximum AdamW moment relative error 15.91%. Same-seed repeats and same-layout neighbor interventions were exact. The fixture labelled matched-layout also changed physical layout and therefore failed its layout assertion; no tolerance was changed to accept it. Further work must correct that fixture and independently resolve or reject the cross-layout discrepancy.

The final compute archive SHA-256 is `7e69c6a9294a5dd2c3ca8bfdb1c217f8df09c1369ef262ce0aacf30e45bafe2b`. A separate release-only cell checked the existing child PIDs and GPUs after the experiment: both children exited 0, their PIDs were absent, GPU compute-process lists were empty, and both devices used 0 MiB. Its archive SHA-256 is `78877e05bc6c8e491d8a546dacfb40fdb85250e230d8945e1eab23cf078a0a11`. Both archives passed CRC; all 28 source manifest entries matched Git. Evidence is saved in `~/Downloads` and `.local/phase43/cli-evidence/fast-rows-interactive`. Setup/compute/release stage codes were 0; the numerical qualification flags were false. The draft was stopped after evidence verification: Draft Session off, interactive event Cancelled, 0 Active Events, 16 minutes displayed uptime. Remaining quota was 15.29 h.

The next full-stand candidate selects the measured backlog admission and retains the previous computation path. Width guard, fast rows first and shape look-ahead remain disabled. A CLI regression checks default policy selection, the prior control override, mutually exclusive cost admission and the disabled unqualified options. The local suite passed 63 tests with two CUDA-only skips and one existing warning before the full run.

Select a candidate after the paired GPU test, the long-backlog comparison and the official scenario subsets. [Experiment record](../benchmarks/phase43-experiments.json) · [Full official result record](../benchmarks/phase43-official.json)

Use the participant's updated December 5 deadline at 21:00 Almaty time. The Phase 4.2 wrapper took just over 38 minutes. Leave GPU quota for the clean final Save & Run All and a possible rerun, plus calendar time for the queue, output verification and the Writeup. Preserve the highest verified candidate while iterating on targeted measurements.

## Grouped FP32 backward experiment

After the latency variants failed numerical qualification, the next compute hypothesis preserves the existing physical batches and matrix operand layouts. The opt-in `--grouped-autograd` uses a first-order `torch.autograd.Function` around grouped FP32 LoRA GEMMs and returns each original adapter's gradient directly. It retains FP32 master parameters, the original input cast and residual add, and the independent optimizer path. It uses standard `torch.bmm`, with no CUDA or Triton kernel. Second-order differentiation is explicitly unsupported; training requires first derivatives. [PyTorch 2.11 custom autograd guidance](https://docs.pytorch.org/docs/2.11/notes/extending.html)

The local suite passed 66 tests with two CUDA-only skips and one existing warning. The new tests cover a double-precision finite-difference gradcheck, zero cross-owner gradients, exact eager output and first derivatives for FP16 inputs with FP32 parameters, and multistep adapter/AdamW parity through the full routing path. These are CPU measurements of correctness, with no T4 speed claim.

The paired GPU experiment will compare short, homogeneous and heterogeneous fixtures in reverse orders on both T4s, and measure CUDA events separately. Every numerical comparison for this path requires the same physical layout and exact checked metrics. The separate matched fixture now repeats one nontrivial encoded row at a fixed width across independently seeded adapters, ensuring that job shuffling cannot accidentally change its physical layout. The original changed-layout fixture and all failed results remain preserved. The full backlog-only stand pins the earlier candidate and does not enable this experiment.

The paired notebook was prepared locally from commit `d652d466cc858c70cce1a3414f90dfe178ed944a`. Its embedded 28-file source bundle matches Git (SHA-256 `37e5644291304f4b7e873f4001bd5429f3aa24bfe02ac8e5c9bb9223cb78c88d0`), and the notebook SHA-256 is `9a53ad53bf2b63e1307cb9c1abe54cae8bcc653aaaa2a419c60f2e0d84c02d37`. The queued full official version 5 was cancelled after 36 minutes and the CLI confirmed `CANCEL_ACKNOWLEDGED`. The targeted grouped-autograd notebook was then uploaded as private version 6 with T4 ×2, Internet and the official competition input; its current status is queued. No T4 result is claimed yet. The local prepared files are `.local/kaggle-cli/phase43-grouped-autograd/`.

The correct Kaggle kernel slug is `dnaiyarbbb/notebookcbbadef08a`; CLI status checks use that notebook URL slug, not the experiment title. Version 6 remained `KernelWorkerStatus.QUEUED` at 2026-12-04 20:41 Almaty time, about 26 minutes after upload; the CLI returned no logs. The authenticated Chrome app showed a different, previously cancelled notebook, and the browser access host could not open the correct tab. That stale notebook was not touched and no interactive session was started. Keep v6 as the sole GPU run while doing local work; do not cancel it without an available execution path or submit a duplicate.

### Opt-in fourth fast context candidate

While version 6 waits, the local candidate `--adaptive-fast-concurrency` extends the existing fourth-context admission guard to homogeneous fast jobs. Admission requires all four contexts to be fast tier, rank at most 16, maximum encoded row at most 256 tokens, typical length at most 128, and estimated live adapter state at most 768 MiB. The existing batch-tier guard remains available under `--adaptive-concurrency`; mixed-tier and oversized contexts cannot occupy the fourth slot. The new flag is off by default and does not alter request validation, training steps, loss normalization, precision, or optimizer semantics.

The full CPU regression suite passed 70 tests, with two CUDA-only skips and one existing Starlette deprecation warning. The new spawned-worker integration test assigned eight fast jobs as four per worker and verified both Stop acknowledgments. Two initial fixture attempts hit the repository’s deliberate crash seed (`101`), malformed-archive seed (`202`) and pre-shutdown assertion ordering; the seeds and assertion placement were corrected without changing production code or weakening checks. Unit tests cover opt-in behavior, the shared-worker capacity change and the tier, rank, shape and memory boundaries. This is not GPU or performance evidence: no T4 measurements, scenario result or official score exist for the candidate. Qualify it on T4 with the unchanged numerical and service gates before considering it for a full stand. The experiment record distinguishes this local-only hypothesis from the queued grouped-autograd run.

A follow-up Hetero/Tiny diagnostic is prepared locally at `.local/phase43/soup-phase43-adaptive-fast-concurrency-hetero-tiny.ipynb`. It pins candidate `6217f965a57bf99a283435b917a39653bce139b8`, embeds a 19-file source ZIP with SHA-256 `f2c5ec1254445165cfc1250d56dedabbe77a0405251c2ad4784890cd3b06daf9`, and has notebook SHA-256 `d54b9cdb86b234b827e12d25fa44d6f1237d53ef8b41c3c63d68049113bee2e6`. All embedded files were verified against Git and the notebook selects `hetero,tiny` with `--adaptive-fast-concurrency --profile-progress`. It is intentionally not uploaded or run while version 6 is queued.

For CLI staging, the prepared notebook was copied into `.local/kaggle-cli/phase43-adaptive-fast-concurrency/` with private visibility, GPU, Internet and the competition input configured in `kernel-metadata.json`. After version 6 completed and its evidence was saved, this notebook was pushed as private version 7. It was `RUNNING` at 2026-12-05 02:01 Almaty time; results remain pending. The source commit, source-bundle and notebook hashes are recorded in the experiment JSON.

### Grouped-autograd T4 result (private notebook version 6)

Kaggle CLI reported version 6 `COMPLETE`. The saved-run kernel slug is `dnaiyarbbb/notebookcbbadef08a`; the source snapshot remained commit `d652d466cc858c70cce1a3414f90dfe178ed944a`, bundle SHA-256 `37e5644291304f4b7e873f4001bd5429f3aa24bfe02ac8e5c9bb9223cb78c88d`. All 28 embedded source files were checked against that Git commit. Both evidence archives passed CRC and are stored under `.local/phase43/cli-evidence/grouped-autograd-v6` and `~/Downloads/phase43-grouped-autograd-v6`.

The run verified two Tesla T4 GPUs with 15,360 MiB each, driver 580.178.04, Python 3.13.16, PyTorch 2.11.0+cu130 and CUDA 13.0. Qwen3-0.6B revision was `c1899de289a04d12100db370d81485cdf75e47ca`. The prepared package installation took 19.76 s (4.60 s plan); cold assets took 32.73 s. The notebook run from source extraction through its final cell took 238.21 s. Peak allocation/reservation was 5.22/6.44 GiB. Setup and compute stages both returned 0. The saved kernel is terminal; Kaggle CLI provides no post-run per-device `nvidia-smi` sample, so post-run free-memory was not independently measured.

Matched-layout forward/backward, loss, clipping, weights, AdamW moments and held-out losses matched exactly on both GPUs (all reported deltas 0.0). The same-seed repeat and neighbor-isolation interventions passed; all four variants per fixture used three standard PEFT reloads per GPU, 48 reloads total across both matched and primary checks. Main and matched fixtures committed 3 and 4 steps respectively, with no overflows or OOM retries.

Performance did not qualify for promotion. On CUDA 0, grouped-autograd throughput changed +3.58% short, +4.06% homogeneous and +0.20% mixed. On CUDA 1 it changed −2.36%, −6.84% and −0.71%. Mean-device changes were +0.54%, −1.59% and −0.26%. Physical passes and padding were unchanged; the profiled physical batch retained 14,383 CUDA events for both implementations. Keep the implementation opt-in for later work; it is not part of the best official candidate and has no official-score result. The complete record is in [phase43-experiments.json](../benchmarks/phase43-experiments.json).
