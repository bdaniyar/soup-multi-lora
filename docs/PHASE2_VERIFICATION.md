# Phase 2 verification

Phase 2 adds a CPU coordinator and two persistent Qwen3-0.6B workers. The sequential Phase 1 engine remains the implementation used for each job. See [architecture](ARCHITECTURE.md) and the [Phase 1 record](PHASE1_VERIFICATION.md).

## Local checks

On macOS ARM64 with Python 3.13.14, `uv run --locked pytest -q` reported **33 passed, 2 skipped**, with one Starlette TestClient deprecation warning. The two skipped tests are the existing opt-in Phase 1 CUDA tests. Dependency and shell syntax checks passed. The spawned-process tests use a fake trainer confined to tests. They exercise both-worker readiness, overlapping assignments, progress messages, stale-event rejection, tier ordering, recovery, archive publication, authorization and shutdown. Regression tests cover a teardown longer than three seconds and the new CUDA configuration flags. The CPU trainer tests exercise real autograd, token normalization, AdamW, immutable base weights and PEFT export/reload on a tiny model. See [CPU evidence](../benchmarks/phase2-cpu.json).

## Workload and timing

- Each run uses six jobs across three waves. The first five use 32 examples, eight updates, rank 8 or 16, and `q_proj` plus `v_proj`. The repeated job uses the first job's examples, parameters, seed and caller ID after intervening jobs. The larger batch-tier job uses rank 64, all seven projections, eight examples, four updates, logical batch size 2 and `max_len=1024`.
- Both modes use the same pinned model, examples, training settings, physical micro-batch policy, export and FP16 precision. The `--audit` mode includes extra synchronization and frozen-base SHA-256 checks. The measured makespan starts at the first POST and ends after the final tar download. Cold startup starts at `bash run.sh`; the subsequent one-GPU reference uses the existing dependency overlay and checkpoint.
- Two T4s are allocated throughout the notebook. Allocated device-hours are `2 × makespan_seconds / 3600` in both modes. The additional active-device normalization charges one device to the sequential reference and two to the dual service. It answers a separate capacity question. One session can complete more jobs per wall-hour even when work per allocated GPU-hour stays flat under a different allocation.
- The reload fixture uses two independent synthetic examples. Standard PEFT reloads each archive and computes a finite assistant-only loss on the original frozen base. Matching physical batch layouts compares execution without the shape changes that affected the Phase 1 parity probe.

## Original Kaggle run and evidence recovery

The private notebook verified experiment source commit `b257bb4320a834b9ebe25fe00515da926a6c217d` and ZIP SHA-256 `a00bbf222b014a8e99fada20714ffe3afeae4a4832a15b5de18bbff4b6581214`. The first launch hit Kaggle's cap of one interactive GPU session. The Phase 1 draft session was stopped through **Manage active sessions** to release the slot. Its saved version was still listed as successful. The settings had GPU T4 ×2 and Internet on. Kaggle displayed 28 hours remaining before launching. [Private Phase 2 notebook](https://www.kaggle.com/code/dnaiyarbbb/soup-multi-lora-phase-2-verification/edit)

The recovered service log and notebook output establish these measurements.

| Metric | Observed |
|---|---:|
| Cold time to HTTP readiness | 85.205 s |
| Dependency resolution / installation | 6.405 / 23.442 s |
| Pinned model acquisition | 3.810 s |
| Tokenizer initialization | 0.848 s |
| Worker 0 process entry / model load | 0.187 / 2.894 s |
| Worker 1 process entry / model load | 0.139 / 2.845 s |
| Training overlap across all three waves | 5.999 s |

The coordinator logged `cuda_initialized=false`. Worker 0 was PID 213 on `cuda:0`, UUID `76004c9b-d52d-3207-dcda-10e2c8143cfe`. Worker 1 was PID 214 on `cuda:1`, UUID `eff799e8-0c04-f764-6332-9e85684bb5ca`. Both reported Tesla T4 and the same SHA-256 digest of the original FP16 base. The complete log confirms six delivered jobs, 44 optimizer steps and three jobs per GPU with one model load per worker. The rank-64 job encoded up to 836 tokens, used all seven projections, performed four optimizer steps in 4.752 s and exported its adapter in 0.608 s. Its maximum step took 1.238 s, peak allocated and reserved memory were 6.89 and 7.57 GiB, and it recorded zero retries.

The installer confirmed Python 3.13.16, Torch `2.11.0+cu130`, unchanged `torchao 0.10.0`, PEFT 0.22.0, Transformers 5.16.1, and Soup CLI 0.78.0. It used an overlay with the image's existing Torch/CUDA stack and public package hashes. The model revision was `c1899de289a04d12100db370d81485cdf75e47ca`. The eleven extracted official kit files were compared byte-for-byte with the original ZIP. [Kaggle evidence](../benchmarks/phase2-kaggle.json)

The recovered traceback pinpoints `phase2_experiment.py:250` in original commit `b257bb4`. The coordinator's three-second grace period expired while both workers were still alive. Its TERM fallback reaped both workers with exit code `-15`. The verification assertion correctly required exit code zero. The attempt did not reach the single-device workload or PEFT evaluator. Commit `54ecc5b` preserved results across later checks and exposed failure names. The service correction also needed to acknowledge receipt of `Stop` and allow bounded time for CUDA teardown. The Phase 2.1 driver verifies both acknowledgments, exit codes, PID absence and return to the initial GPU memory readings.

Phase 2.1 downloaded the original evidence ZIP and the notebook with cell outputs to `.local/phase2/attempt-1/`. The directory contains the complete log, driver traceback, original `phase2.json`, source manifest and timings. The earlier live log remains at `.local/phase2/attempt-1-live/dual-service.log`. I stopped the original draft at 13:02 Almaty time and verified `Draft Session off`. The last running label was 39 minutes, and the quota display read `01:10 / 30 hrs`. The notebook code ran for 114.737 seconds. Kaggle did not expose exact billed duration for this draft.

## Phase 2.1 draft measurements

The private Phase 2.1 draft verified source `d4b5767609af943f8ca41bda0778bbbd9a99f663` and ran both workloads. The Git revision includes the longer shutdown grace and the explicit `Stop` acknowledgement. Each mode delivered six adapters and 44 updates. The driver reached the PEFT evaluator, which verified 12 archive reloads, pinned base revision, tensor names, tensor shapes, serialized values and finite held-out loss. The only failed check reported was `same-worker duplicate parity`. Accordingly, the service's graceful-exit checks, PID absence, VRAM release and controlled placement checks passed. The expired GPU draft left its cell output available for export. Its original full ZIP was unavailable in the editor after the runtime stopped, so numerical duplicate deltas, individual PID exit logs and HTTP latency samples from this run are absent from local evidence. Both the exported notebook and its cell output are under `.local/phase2/attempt-2/`.

| Metric | Two T4 workers | One active T4 reference |
|---|---:|---:|
| Readiness | 72.162 s cold | 16.244 s warm |
| Six-job makespan | 22.682 s | 36.938 s |
| Jobs per wall-hour | 952.3 | 584.8 |
| Jobs per allocated GPU-hour, two devices reserved | 476.2 | 292.4 |
| Jobs per active GPU-hour | 476.2 | 584.8 |
| Measured training overlap | 5.062 s | 0 s |

The instrumented dual run improved wall time by 1.63× and used approximately 81% as many completed jobs per active GPU-hour as the single-device reference. Warm startup loaded the model from the cache created by the cold run. Both still performed their first job on a fresh training process. The audit includes tensor hashes, CUDA synchronization and archive download. These figures apply to this synthetic workload.

The archived cell output does not contain the two exact numerical values behind the duplicate failure. Private version 1 remained queued with zero output files. It was canceled after the targeted CUDA diagnostic reproduced the discrepancy and established a correction. [Private saved version 1](https://www.kaggle.com/code/dnaiyarbbb/notebookcda46911a3?scriptVersionId=376249967)

## Same-seed CUDA diagnosis

The targeted probe loaded the pinned Qwen3 once on one T4. It confirmed equal initialization hashes for repeated jobs and reproduced the weight and training loss deviations even when two repeats were adjacent. The first training loss was identical and the traces diverged after the first update. Both trial modes used the same fixed cuBLAS workspace. Strict deterministic PyTorch algorithms with cuDNN SDPA disabled removed the observed differences, including after the intervening job. This experiment attributes the deviation to CUDA algorithm nondeterminism under the original settings. It exercised both switches together. PyTorch 2.11 source shows why the efficient SDPA backward reduction is one possible contributor. [PyTorch 2.11 CUDA attention backward](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/cuda/attention_backward.cu#L869-L909)

| Repeat comparison | Default weight max abs | Default training loss max abs | Strict weight and loss max abs |
|---|---:|---:|---:|
| Adjacent repeats | 6.70772046e-4 | 0.002580404 | 0 |
| After a different job | 5.66801056e-4 | 0.001985192 | 0 |

The complete probe ZIP is in `.local/phase2/repeat-probe/`. The run's notebook cells took 89.522 s and I verified the draft was off after downloading. Commit `f804895` applies the tested configuration to CUDA training on every worker and to the single-device reference. The same-seed test uses the original tolerance of `1e-6` in both modes.

## Final verification with strict CUDA

**READY FOR PHASE 3.** Source `f8048955dc0fb33d922d8ed2b01b427dc6bf0367` completed with exit code 0 and all verification checks passed. The Tesla T4s had 15,360 MiB each, driver 580.178.04, and PyTorch `2.11.0+cu130` on Python 3.13.16. The protected image packages were preserved. Cold dependency resolution took 7.342 s, installation 21.165 s, model acquisition 3.994 s, and tokenizer initialization 0.675 s. The two GPU loads took 2.814 and 2.818 s. Before both workers were ready, 199 HTTP probes returned 503. The coordinator reported `cuda_initialized=false`.

| Metric | Two T4 workers | One active T4 reference |
|---|---:|---:|
| Readiness | **82.916 s cold** | **16.488 s warm** |
| Six-job makespan | 25.127 s | 40.252 s |
| Jobs and optimizer steps | 6 / 44 | 6 / 44 |
| Jobs per wall-hour | 859.6 | 536.6 |
| Allocated GPU-hours in the measured window | 0.01396 | 0.02236 |
| Jobs per allocated GPU-hour | 429.8 | 268.3 |
| Jobs per active GPU-hour | 429.8 | 536.6 |
| HTTP status latency p50 / p95 / max | 1.26 / 3.73 / 7.16 ms | 1.18 / 1.97 / 42.23 ms |

The dual run overlapped GPU training for 7.219 s and was **1.60× faster** from the first POST to the last tar download. It delivered roughly 80% of single-device throughput per active GPU-hour. Six synthetic jobs on fresh processes include warmup effects. For example, the first two dual logical steps on separate workers took 2.435 s and 2.365 s, while the first steps in the following wave took 0.258 s and 0.226 s. Latencies are loopback HTTP measurements from 822 dual and 736 sequential status responses. The performance comparison used strict CUDA on both service paths, with the same audit instrumentation.

| Device | PID | GPU UUID | Assignments | Peak allocated / reserved |
|---|---:|---|---|---:|
| `cuda:0` | 217 | `32e1aa76-e10b-23ce-d516-8ee0c59ce1fa` | B, C, rank 64 | 6.940 / 7.617 GiB |
| `cuda:1` | 218 | `99f0d6e3-c714-a041-f611-7c4f90fedf08` | A, D, repeat | 2.543 / 2.615 GiB |

Each worker loaded once, and all jobs reported the same unchanged base SHA-256. Both acknowledged `Stop`, exited with code 0, and were reaped. After service termination, the coordinator and worker PIDs were absent and both device readings returned to 0 MiB. Dual service shutdown took 4.473 s. The single reference released both GPU readings to the same baseline in its shutdown check. The driver sent SIGTERM to the service entry processes and recorded their `-15` exit separately from the dual worker codes.

The rank-64 workload had eight sequences of 836 encoded tokens, `max_len=1024`, all seven projections, a logical batch of two and a physical micro-batch of one. The dual worker committed four updates in 5.195 s, with step times of 1.361, 1.275, 1.280 and 1.278 s. It exported the 161,546,240-byte tar in 0.513 s. Sequential rank 64 took 5.303 s across four updates, used the same peak allocated and reserved memory, and exported in 0.524 s. Neither mode logged an overflow or OOM retry for the workload.

All 12 tars passed file checks and reloaded through standard PEFT with the pinned Qwen3 revision. The evaluation verified 112 tensors per standard adapter and 392 per rank-64 adapter, including names, shapes and values. Held-out loss on two independent synthetic examples was finite for all adapters and ranged from 1.452331 to 2.011475. The maximum absolute adapter-weight difference and held-out loss difference were both **0** for each of six matched dual/single comparisons. They were also both **0** for the same-seed A/repeat jobs on each service path, including after intervening jobs.

The final notebook ran its cells for 188.153 s. The observed interval from requesting GPU Run All to clicking Stop was 280.211 s. This is an operator timing, and exact billed duration is unavailable. The quota showed `02:36 / 30 hrs` before the final run. The final draft was off and the active-events list showed no running or queued GPU work. Private Quick Save version 2 renders the passed cell output, and the downloaded ZIP and executed notebook are under `.local/phase2/attempt-final/`. ZIP SHA-256 is `e8131ca16d5da6eeae8bc0452da6bc328e1337746f7dc2d0fb23099651095fb4`. [Private saved version 2](https://www.kaggle.com/code/dnaiyarbbb/notebookcda46911a3?scriptVersionId=376260491) · [Kaggle benchmark JSON](../benchmarks/phase2-kaggle.json)

The final run covers this fixture, one Kaggle image and two T4s. Shared-adapter batching and the official quality, isolation and scoring gates remain outside this verification.

## Reproduction

1. Generate `.local/phase2/soup-phase2-strict.ipynb` with `uv run --locked python -m scripts.make_phase2_notebook --commit f8048955dc0fb33d922d8ed2b01b427dc6bf0367 --output .local/phase2/soup-phase2-strict.ipynb`. Its 16 source files are embedded in ZIP SHA-256 `b4a70f04a74481b8acb8157d567405a056a5c5daffa23e462dc19291e6eca238`. The targeted diagnostic is reproducible with `--repeat-probe --commit aa13d7d4c754aa6441c84e4e5c72978515ed47d3`.
2. Import it into a private Kaggle draft and enable GPU T4 ×2 and internet. Choose **Save Version → Save & Run All** for a single saved GPU run with persistent output. **Run All** in the editor is the interactive alternative. The dual fixture waits for the first job to enter `running` before submitting the original and repeated input in the first and third waves. It verifies placement and overlap from events. The sequential reference gets the same job order, data, batch policy and seeds.
3. Download the evidence ZIP and notebook from the run's **Output**. For an interactive run, use **Save Version → Quick Save** to preserve cell output without starting a second GPU run, then stop the draft. Check that `Draft Session off` is visible and **Manage active sessions** has no running GPU draft.

The official stand was outside Phase 2.1.

## Phase 1 numerical record

The real-Qwen3 full/split experiment reported an absolute loss difference of **0.002666**, clipped gradient relative L2 difference of **0.8984%**, AdamW formula error at most **7.28e-11**, parameter-update relative L2 difference of **11.03%** and maximum coordinate update difference of approximately **0.00039993**. The original elementwise parameter threshold failed. Mean loss over all shifted supervised tokens defines the same mathematical objective for full and split execution. Different FP16 shapes can change intermediate rounding, and the AdamW formula check addresses the optimizer's implementation on the gradients it actually receives. These checks and synthetic held-out loss address distinct questions. See [Phase 1 results](../benchmarks/phase1-kaggle.json).

## Как устроен сервис

Координатор FastAPI проверяет запрос, форматирует и токенизирует данные на CPU и хранит публичное состояние задания. Он отправляет каждому воркеру короткую команду с путём к подготовленным данным. Воркер возвращает через отдельный IPC-канал события готовности, успешного обновления, завершения и heartbeat. Идентификаторы запуска воркера и попытки защищают реестр от запоздавших сообщений. После успешных шагов координатор проверяет tar, атомарно публикует его и только затем сообщает `done`.

Два процесса запускаются через `spawn`. Каждый видит только назначенный T4, поэтому контекст CUDA, тензоры, состояние оптимизатора и генераторы случайных чисел принадлежат одному воркеру. Оба пользуются одним локальным снимком весов, загруженным при старте. На GPU у каждого остаётся своя замороженная FP16-копия Qwen3. Для каждого задания воркер создаёт новые FP32-матрицы LoRA и новый AdamW, а после экспорта освобождает это состояние. Обратный проход использует замороженные слои, чтобы посчитать градиенты адаптера.

Для одного логического шага Trainer суммирует cross-entropy по токенам ответа и делит каждую часть на число таких токенов во всём шаге. Затем он проверяет градиенты, ограничивает их норму значением 1.0 и делает одно обновление. В Phase 3 внутри воркера можно будет направлять строки разных клиентов через одну копию базовой модели, сохраняя отдельные накопления градиентов, оптимизаторы и экспорт. API и протокол управления воркерами дают точку интеграции для этой работы.
