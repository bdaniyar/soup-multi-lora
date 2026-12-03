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

The score is the geometric mean of the four scenario ratios when every gate passes. At the Phase 4.1 makespans, perfect deadline compliance would yield an estimated 1.2012. The Phase 4.2 engineering targets in the brief would yield approximately 1.2674, using the published reference rates. Meeting the Steady and Burst targets while Mixed and Tiny stay at their measured baseline values would yield only about 1.17. These calculations use observed or proposed makespans and rounded published rates.

## Paired experiments

The experimental options default to off. Cost admission estimates padded work, fragment count and optimizer overhead from encoded lengths, rank, target count and logical batch size. Per-worker observed throughput updates the conversion to seconds. Fast tasks use approximate slack and batch tasks combine estimated completion and bounded aging. The adaptive concurrency experiment permits a fourth context only for short low-rank batch jobs within a smaller aggregate resident-state bound. Both maintain the 2,048-padded-token planner cap.

Selective contiguous routing requires equal ranks, equal per-owner row count and a common projection. It also requires at least two rows and 128 padded positions per owner. The FP16 trials cast the A matrix inputs, or both A and B matrix inputs, for GEMMs while leaving FP32 parameters, gradient accumulation, loss scaling, clipping, residual addition and AdamW state in place. Section 1.4 of the brief allows a choice of adapter precision. The T4 supports half-precision Tensor Core inputs. The CUDA trials record the kernels chosen by PyTorch and use the existing numerical tolerances. [Competition kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data) · [NVIDIA Turing guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)

Generate the experiment notebook with `uv run --locked python -m scripts.make_phase41_notebook --stage phase42-compute --commit 14a8194 --output .local/phase42/soup-phase42-compute.ipynb`. Import into a private Kaggle notebook with Internet and T4 ×2. The two devices reverse variant order. The notebook preserves an evidence ZIP for setup and another for the compute stage.

Generate the separate scheduling notebook with `uv run --locked python -m scripts.make_phase41_notebook --stage phase42-admission --commit bf9830a --output .local/phase42/soup-phase42-admission.ipynb`. It submits the same staggered synthetic jobs over HTTP to both profiles, reverses policy order in the second pair, and records completed steps, worker shutdown, memory release, API latency and latency by tier. Both profiles use the same tracing and frozen-base checks. No official workload is used in either notebook.
