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

The next current-source qualification is prepared at `.local/phase43/soup-phase43-hetero-fast-width-c0219.ipynb`, pinned to `c0219eadba1f2a316101861b825a3223ed7097d3`, for `hetero,tiny` with `--fast-width-guard --profile-progress`. The notebook source archive and CRC verify locally; the CPU regression suite passed 61 tests with two CUDA-only skips. This targets the Phase 4.2 Hetero ratio of 0.884 and its 5/9 fast on-time result. The CLI pushed this notebook as version 2 only after version 1 completed and its evidence was saved. Version 2 remained queued for approximately 18 minutes and was cancelled before execution; the CLI confirmed `CANCEL_ACKNOWLEDGED`. The source and cancellation receipt are preserved at `.local/kaggle-cli/cancelled-v2`. A single retry as version 3 entered `RUNNING` at approximately 18:30 Almaty time, verified two T4s, the same source snapshot and the official kit, and started the selected scenarios. The GPU result is pending. Current experiment state is in [phase43-experiments.json](../benchmarks/phase43-experiments.json).

```bash
uv run --locked python -m scripts.make_phase4_targeted \
  --candidate f88af16 --commit f88af16 --scenarios hetero,tiny \
  --output .local/phase43/soup-phase43-mixed-tiny.ipynb -- --fast-width-guard --profile-progress
```

## Official evaluation

Select a candidate after the paired GPU test, the long-backlog comparison and the official scenario subsets. [Experiment record](../benchmarks/phase43-experiments.json) · [Full official result record](../benchmarks/phase43-official.json)

Use the participant's updated December 5 deadline at 21:00 Almaty time. The Phase 4.2 wrapper took just over 38 minutes. Leave GPU quota for the clean final Save & Run All and a possible rerun, plus calendar time for the queue, output verification and the Writeup. Preserve the highest verified candidate while iterating on targeted measurements.
