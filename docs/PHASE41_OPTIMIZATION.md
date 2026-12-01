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

| Synthetic workloads | Useful tokens/s across T4s | Real / supervised / padded tokens | Physical passes | Sampled GPU utilization | CUDA kernels in the four-tick trace |
|---|---:|---:|---:|---:|---:|
| Short, 3 ranks | 927–942 | 3,540 / 1,053 / 4,238 | 8 | 34.9–36.4% | 58,965 |
| Homogeneous r16, all targets, 3 adapters | 647–673 | 3,039 / 924 / 3,762 | 4 | 33.1–33.5% | 70,839 |
| Mixed lengths, ranks and targets | 877–891 | 6,437 / 656 / 10,411 | 9 | 55.6–56.5% | 65,621 |

The combined routing and LoRA projection groups account for roughly 31–49% of linked accelerator time within these traces. Frozen linear projection groups account for roughly 12–20%. The mixed fixture spent about 40% of the traced interval executing CUDA kernels, with about 38% of input tensor positions occupied by padding across its separate timed run. Profiling attributed 1–10 ms of host runtime to CUDA synchronization calls across the short trace windows. This excludes other host and device delays. The largest mixed trace reserved peak was 7.32 GiB and inactive split peak was 0.41 GiB. The original official reserved peak was 14.37 GiB, so the synthetic allocation leaves no basis for a blanket capacity increase.

The saved profile reported 239.09 s between source extraction and evidence creation. Both device subprocesses exited 0. Kaggle showed **Successful** and **0 Active Events**. The raw ZIP, including six compressed CUPTI traces, is in `.local/phase41/profile-v1/`. Kaggle displayed 23 hours of GPU quota before launch. [Private saved profile](https://www.kaggle.com/code/dnaiyarbbb/notebook811f929ba7?scriptVersionId=376805815) · [Profile data and checksum](../benchmarks/phase41-experiments.json)

## Candidate experiments

`--split-routing` partitions each projection input/output once and reuses identical input splits within a model call. Independent tensor slices can each materialize a full-size gradient. A shared split can rejoin the per-adapter gradients in a single backward operation. `--grouped-lora` uses batched FP32 matrix multiplication only for matching ranks and row counts. Every adapter owns its original parameter tensors and optimizer state. `--foreach-unscale` batches gradient division and copies the loss and norm scalars to the host together. These controls keep the Phase 4 defaults available.

`--balanced-admission` compares the two slots' estimated remaining tokens and examines up to 12 queued tasks that fit a slot. The estimate uses submitted tokens and committed optimizer steps. After a queue head ages, it stops being eligible for overtaking. Exclusive retries keep front-of-lane precedence. Fast reservation only applies to a waiting fast job when neither worker has an active fast job. `--prioritize-steps` gives the first row offer to one adapter through its next successful optimizer commit. A batch step gets priority after at most two preferred fast commits when both tiers are active, and selection rotates across eligible owners. Other adapters can still share a physical batch. The policy keeps partial gradients and all other state on the owning GPU.

The local suite passed **50 tests**, with two CUDA tests skipped. In the synthetic one-row microbatch test, priority changed the order of optimizer commits while final parameters were exactly equal to the control. A second test compared parameters and AdamW moments after split and grouped routing, including rank mismatch and target subsets. Admission tests exercise head-of-line memory misses and aging. GPU throughput and official quality for these candidates require the saved A/B and official evaluations.

## Reproduce the analysis and profiler

- `uv run --locked python -m scripts.phase41_baseline .local/phase4/official-v1/raw/stand-output` reproduces the baseline table and arithmetic bounds.
- `uv run --locked python -m scripts.make_phase41_notebook --commit d0f483e674a7d821f09da445262f455ea9a21fd7` builds the saved T4 profiler. This revision preserves the Phase 4 service implementation byte for byte. Import into a private Kaggle notebook with both T4s and Internet. Run Save & Run All once. [Saved profiling version](https://www.kaggle.com/code/dnaiyarbbb/notebook811f929ba7?scriptVersionId=376805815)
- `uv run --locked python -m scripts.make_phase41_notebook --stage ab --commit 6a1d1571dfa5e3d3d9622dc6dd91bf813e3b59be` creates the paired routing, optimizer, batching, CUDA-mode and step-priority trial. The two devices reverse the order of timing variants. The run archives matched-layout gradients, AdamW moments, PEFT reloads, held-out loss, same-seed repetition and the fixed-layout neighbor intervention. Qualification thresholds remain unchanged.
- A later candidate can use `uv run --locked python -m scripts.make_phase4_targeted --scenarios steady,burst --candidate <candidate-sha> --commit <tooling-sha> --output .local/phase41/soup-phase41-targeted.ipynb`. The generator uses the published `stand_drive.py --scenarios` interface and unchanged quality evaluator. This diagnostic yields scenario metrics. The four-scenario wrapper determines the official score.

[Phase 4.1 experiments](../benchmarks/phase41-experiments.json) · [Official Phase 4.1 status](../benchmarks/phase41-official.json)
