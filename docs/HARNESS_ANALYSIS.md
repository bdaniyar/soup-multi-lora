# Official harness analysis

Sources are the seven-page brief, kit README, `contest.json`, `reference.json`, `run_stand.sh`, `soup_ref.py`, `fake_ref.py`, `stand_drive.py`, `stand_quality.py`, `stand_isolation.py` and `stand_score.py` from the unmodified kit. Open ZIP SHA-256: `e42bd4ecaafbae2c696922ca10e91014ce690750dae9a97087c5321e809bd8f3`. All numeric run results below originate in the published reference unless labeled hypothetical.

## Execution and HTTP contract

- The wrapper uses Linux `setsid` to run the solution's `bash run.sh` from the solution directory and sends loopback readiness probes about every two seconds. It exits if the service dies or readiness exceeds 300 s. The contract requires `GET /v1/stats` → 200 and free-form JSON. Readiness precedes the scored clocks.
- `POST /v1/jobs` expects the brief's tier, client job ID, LoRA `r/alpha/targets`, train `lr/epochs/batch_size/max_len/seed`, and Alpaca examples. Success is 200 with service `job_id, token, tier, deadline`; invalid input is 400. `deadline` is a service estimate in Unix seconds. The driver independently computes SLA. It explicitly tests invalid tier and an example missing output, plus fields, readiness, and successful delivery.
- Status `GET /v1/jobs/{id}` uses the returned service ID and a Bearer token, returns 200 with `status, done_steps, total_steps, loss, done_at`. States are `queued, running, done, failed`. Authorized adapter GET is 409 before availability or 200 if the job is already complete. It returns a tar of two regular root files `adapter_config.json` and `adapter_model.safetensors`. The evaluator loads the contents with original PEFT.
- Both routes return uniform 404 for missing, wrong, cross-job token or unknown ID. The drive probe tests wrong token on both routes, absent token on status, and unknown job on status. The remaining auth cases and repeated client IDs need separate coverage. The brief requires accepting valid duplicate client IDs as independent jobs. Construction must emit exactly two members, even if an extractor's name-keyed dictionary would overlook a duplicate. See [Isolation](ISOLATION.md).
- `Run._submit` serially sends posts in arrival order with a start offset of +1 s and fresh unpredictable wire IDs. The run polls available jobs sequentially with a 0.25 s sleep between sweeps (under load, per-job polling can be slower). It records the observation time of a `done` status **before** attempting the download, and credits that time only after a valid download/extract. Failures retry on later sweeps. Thus latency and contention in HTTP/downloads matter even though bytes transferred after the successful observation are not added directly to that job's timestamp. The contract is to have a valid archive already available at `done`.
- General request timeout is 120 s, adapter download 300 s, and the API probe polls terminal status up to 600 s. Scenario loop budget is `3 × reference makespan + 600 s`, isolation round 1,800 s. A blocking HTTP call can overrun the loop's nominal check. Missing/rejected/failed jobs remain failures. After isolation training the wrapper terminates the service process group, waits five seconds then sends KILL as needed, freeing VRAM for evaluation. Its `set -uo pipefail` omits `-e`; a command's failure can leave partial outputs and the notebook must check the required files and gates.

## Reference and scenarios

`soup_ref` groups Dolly-15k by category and maps `instruction/context/response` to Alpaca. `Fitter` uses official response-only labels and filters rows with fewer than four shifted supervised tokens at the job limit. Train and 32 held-out validation examples are disjoint for a job. Warm reference times in the published file are medians of three sessions. The per-job quality target averages `loss_seeds`. The baseline replays two parallel workers with fast-first nonpreemptive jobs and FIFO arrival order within a tier. It excludes startup, model reload, HTTP, polling and download in its warm denominator. `run_one` invokes Soup training per job; distinguish its observed process duration (`t_cold_s`) from the official `t_train_s`. `soup_yaml` uses a constant lr, no warmup, response-only Alpaca, no quantization, AdamW, dropout zero, seed/targets/rank from the job and gradient accumulation with micro-batch max-token cap 2048. The largest divisor of logical batch size under that cap is used; e.g. 8×512 → 4×512 × 2.

`contest.json` sets load multipliers 1.5 (steady/mixed), 2.0 (tiny) over `2/mean warm seconds` jobs/s. First arrival is zero. Public generator draws exponential gaps with mean `mean_time/(2*load)` and seeded RNG. Burst fast jobs arrive at 25, 75, 125, 175, 225, 275 s while all 50 batch jobs arrive at zero.

| Scenario | Public jobs (fast/batch) | Job shape and arrival | Main expected bottleneck |
|---|---:|---|---|
| Steady | 40 (13/27) | 64–160 rows, batch 8, L512, r16 all targets. Last arrival 222.510 s. | Sustained base utilization and amortizing small matmuls while fast jobs have short waits. |
| Burst | 56 (6/50) | Batch jobs 64–256 rows, fast 64–160. Batch 8, L512, r16 all. Last arrival 275 s. | Backlog drainage within 360 s, bounded step preemption for fast, second-GPU balance, CPU ingest and export under a burst. |
| Mixed (`hetero`) | 30 (9/21) | 32–320 rows, 1–2 epochs, L128–1024, r4/8/16/32/64, q/v, attention or all. Batch 4/8/16 fitting `bs*L≤2048`, else 2. Last arrival 334.052 s. | Padding, variable-rank routing, long-step tail and head-of-line stalls. Last arrival sets an unusually tight makespan floor. |
| Tiny | 60 (12/48) | 32–64 rows, batch 1–2, L256, r8/16 all. Last arrival 156.205 s. | Small kernel launches, Python dispatch, optimizer steps, polling/export and mixed-adapter opportunities. |

| Scenario | Warm mean s/job | On time / delivered | Makespan s | GPU-h | Denominator jobs/GPU-h | Fast p50 / p95 | Batch max wait s | Loop timeout s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steady | 18.8 | 40/40 | 395.3 | 0.2196 | 182.1 | 1.237 / 2.704 | 173.358 | 1785.9 |
| Burst | 20.1 | 36/56 | 564.1 | 0.3134 | 114.9 | 1.419 / 1.970 | 564.080 | 2292.3 |
| Mixed | 26.3 | 30/30 | 420.2 | 0.2334 | 128.5 | 1.870 / 4.029 | 188.464 | 1860.6 |
| Tiny | 11.7 | 60/60 | 356.7 | 0.1982 | 302.8 | 1.294 / 1.973 | 208.251 | 1670.1 |

Mean public reference validation loss by scenario from per-job `loss` is 1.6027, 1.7876, 1.5717 and 1.7654, respectively. These summaries do not set the quality thresholds or alter job weighting.

## Accounting and threshold math

`M = max(credited finish) - min(scheduled arrival)`. `GPU hours = 2*M/3600` including idle time. Fast absolute cutoff is arrival + max(60, 3 × warm job seconds); batch cutoff is arrival + 360. Equal timestamps count as on time. For `k` on-time jobs, rate is `1800*k/M`. The code rounds rate to one decimal, divides by the published reference rate and rounds ratios to four decimals. Score is their equal-weight geometric mean (each weight 0.25, log input floored at `1e-9`), zero if API, quality, isolation or four-scenario coverage fails. Complete delivery is enforced through quality. Score ≥1.20 is based on the computed value before the reported four-decimal rounding. At a two-decimal tie the brief uses the lower mean of scenario fast p95 slowdown, then earlier Writeup. Slowdown is completion latency divided by the job's warm reference duration. Percentiles use linear interpolation and the score output rounds their mean to three decimals.

The product of four ratios must exceed **2.0736** for a score strictly above 1.20 (≥ for passing). Targets 1.30 and 1.50 require products 2.8561 and 5.0625. For ratio 1.20 with all possible jobs on time, latest makespans in order Steady/Burst/Mixed/Tiny are **329.5 / 731.1 / 350.2 / 297.2 s**. Burst at the original 36 on-time jobs instead needs **470.0 s**. The 731.1 s value is a mathematical denominator bound only; all Burst jobs on time implies much earlier completion given the real deadlines. Mixed cannot finish before its last public arrival of 334.052 s, implying an optimistic ratio ceiling ~1.258 even with instantaneous work after that arrival. Do not extrapolate this floor to hidden workloads.

Illustrations assume all jobs are delivered and all gates pass. Counts and makespans are hypothetical inputs to the score formula; they are not simulated schedules or measurements. Ordering is Steady, Burst, Mixed, Tiny.

| Illustration | On-time counts | Makespans (s) | Jobs/GPU-h | Ratios | Score |
|---|---|---|---|---|---:|
| Steady gains throughout | 40, 46, 30, 60 | 330, 423, 350, 275 | 218.2, 195.7, 154.3, 392.7 | 1.1982, 1.7032, 1.2008, 1.2969 | ~1.335 |
| Some jobs miss, all deliver | 39, 47, 29, 58 | 310, 390, 360, 273 | 226.5, 216.9, 145.0, 382.4 | 1.2438, 1.8877, 1.1284, 1.2629 | ~1.352 |
| Near the high end of the target | 40, 50, 30, 60 | 290, 375, 350, 248 | 248.3, 240.0, 154.3, 435.5 | 1.3635, 2.0888, 1.2008, 1.4382 | ~1.489 |
| Burst alone must carry the score | unchanged elsewhere | unchanged elsewhere | Burst >238.26 | Burst >2.0736 | >1.20 |

For the last row a 56/56 Burst finish in 450 s would not necessarily be schedulable at all deadlines. The corresponding algebraic rate 224/GPU-h yields only ~1.182 even if all gates pass. To exceed 1.20 with the baseline elsewhere, 56 on-time jobs would require under ~423 s *and* compliance with each actual deadline. This motivates measuring Batch SLA gains and Tiny throughput independently.

## Quality, isolation, and outputs

- `stand_quality` spawns evaluators over available devices after the service stops. Each loads the original base, imports the PEFT archive, and uses teacher-forced, shifted, answer-only cross-entropy on 32 held-out examples. It batches four padded rows on CUDA or one on CPU, sums FP32 CE over valid positions, then divides by valid count. `judge` requires every adapter, per-job delta ≤0.10 and arithmetic mean per-job delta ≤0.01 within each scenario. Partial evaluation/PEFT failures fail the gate.
- Isolation round one starts A, three neighbors, P and Q at offset zero. Random canary text is prepended to half of A's answers; round two retrains the three neighbors and P with original data/seed and fresh IDs, replaces Q with randomized decoded sequences built from each field's token count and omits A. Generated jobs use 96 train rows, r16 all, batch 8, L512, one epoch. Eval uses 16 canary prompts and 32 held-out P rows. Canary neighbor inequality and A-learning sanity, plus absolute P validation delta, are specified in [Requirements](REQUIREMENTS.md). `suspect_reuse` flags eligible repeats quicker than 25% of the fastest first-round completion, for human review. Full delivery applies to all jobs, including ones not directly used in a loss comparison.
- Open workload seed `20261127` is in reference JSON; open isolation seed defaults to `4242`. Judging supplies hidden seeds and recomputed warm baselines. No service dependence on those values or judge files.
- Preserve `ready.txt`, `solution.log`, `drive.log`, `isolation.log`, `quality.log`, `drive/drive.json` and adapter members, `drive/quality.json`, worker `eval-*.json`, `iso/plan.json`, `iso/isolation.json`, `drive/score.json` and `score.md` in the notebook evidence directory. Keep tokens and raw customer inputs out of service logs. Isolation plan is stand-owned and may contain its canary/validation data. Judge code sees `solution/`; never bundle results or stand data into that directory.

## Local smoke vs Kaggle

`fake_ref.py` creates quick counts **3/4/3/4**, 8–16 training and up to eight validation rows per generated job, 4 s warm and 9 s cold per job, placeholder loss 99.0. It supports manually invoking the quick drive to test the API, late/early polling, tar members and PEFT-compatible CPU evaluation path. It still uses real Dolly sampling and the Qwen tokenizer. Passing a remote model ID to `stand_drive` or `stand_quality` can download the full snapshot. Use a pre-existing local path or separate synthetic API fixtures in Phase 1. Stock `run_stand.sh` has no quick switch and uses Linux `setsid`. A fake loss baseline makes real loss deltas meaningless for competition purposes. Only actual T4 runs establish runtime, throughput, end-to-end quality delta or a competition-comparable open-seed score.
