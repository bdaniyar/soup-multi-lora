# Phase 2 verification

Phase 2 adds a CPU coordinator and two persistent Qwen3-0.6B workers. The sequential Phase 1 engine remains the implementation used for each job. See [architecture](ARCHITECTURE.md) and the [Phase 1 record](PHASE1_VERIFICATION.md).

## Local checks

On macOS ARM64 with Python 3.13.14, `uv run --locked pytest -q` reported **32 passed, 2 skipped**, with one Starlette TestClient deprecation warning. The two skipped tests are the existing opt-in Phase 1 CUDA tests. Dependency and shell syntax checks passed. The spawned-process tests use a fake trainer confined to tests. They exercise both-worker readiness, overlapping assignments, progress messages, stale-event rejection, tier ordering, recovery, archive publication, authorization and shutdown. The new regression fixture exits cleanly after simulating a teardown longer than three seconds. The CPU trainer tests exercise real autograd, token normalization, AdamW, immutable base weights and PEFT export/reload on a tiny model. See [CPU evidence](../benchmarks/phase2-cpu.json).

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

The private saved rerun was requested at 19:38 Almaty time. Its last observed state was `Queued`, with no output files. The draft had been stopped. The archived cell output does not contain the two numerical values behind the duplicate-check failure. One plausible cause is CUDA SDPA backward reduction order. PyTorch 2.11 uses a one-split limit for the efficient backward kernel when strict deterministic algorithms are enabled. A comparison of actual reproductions and adapter initialization would be needed to establish whether this explains the observed failure. The duplicate tolerance remains `1e-6`. [Private saved version 1](https://www.kaggle.com/code/dnaiyarbbb/notebookcda46911a3?scriptVersionId=376249967) · [PyTorch 2.11 CUDA attention backward source](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/cuda/attention_backward.cu#L869-L909)

## Reproduction

1. Generate `.local/phase2/soup-phase2-final.ipynb` with `uv run --locked python -m scripts.make_phase2_notebook --commit d4b5767609af943f8ca41bda0778bbbd9a99f663 --output .local/phase2/soup-phase2-final.ipynb`. Its 16 source files are embedded in ZIP SHA-256 `f28396c17be161cde97aae72b518e676f9038bde074228e05287b19e333e12aa`.
2. Import it into a private Kaggle draft and enable GPU T4 ×2 and internet. Choose **Save Version → Save & Run All** for a single saved GPU run with persistent output. **Run All** in the editor is the interactive alternative. The dual fixture waits for the first job to enter `running` before submitting the original and repeated input in the first and third waves. It verifies placement and overlap from events. The sequential reference gets the same job order, data, batch policy and seeds.
3. Download the evidence ZIP and notebook from the run's **Output**. For an interactive run, use **Save Version → Quick Save** to preserve cell output without starting a second GPU run, then stop the draft. Check that `Draft Session off` is visible and **Manage active sessions** has no running GPU draft.

The official stand was outside Phase 2.1.

## Phase 1 numerical record

The real-Qwen3 full/split experiment reported an absolute loss difference of **0.002666**, clipped gradient relative L2 difference of **0.8984%**, AdamW formula error at most **7.28e-11**, parameter-update relative L2 difference of **11.03%** and maximum coordinate update difference of approximately **0.00039993**. The original elementwise parameter threshold failed. Mean loss over all shifted supervised tokens defines the same mathematical objective for full and split execution. Different FP16 shapes can change intermediate rounding, and the AdamW formula check addresses the optimizer's implementation on the gradients it actually receives. These checks and synthetic held-out loss address distinct questions. See [Phase 1 results](../benchmarks/phase1-kaggle.json).

## Как устроен сервис

Координатор FastAPI проверяет запрос, форматирует и токенизирует данные на CPU и хранит публичное состояние задания. Он отправляет каждому воркеру короткую команду с путём к подготовленным данным. Воркер возвращает через отдельный IPC-канал события готовности, успешного обновления, завершения и heartbeat. Идентификаторы запуска воркера и попытки защищают реестр от запоздавших сообщений. После успешных шагов координатор проверяет tar, атомарно публикует его и только затем сообщает `done`.

Два процесса запускаются через `spawn`. Каждый видит только назначенный T4, поэтому контекст CUDA, тензоры, состояние оптимизатора и генераторы случайных чисел принадлежат одному воркеру. Оба пользуются одним локальным снимком весов, загруженным при старте. На GPU у каждого остаётся своя замороженная FP16-копия Qwen3. Для каждого задания воркер создаёт новые FP32-матрицы LoRA и новый AdamW, а после экспорта освобождает это состояние. Обратный проход использует замороженные слои, чтобы посчитать градиенты адаптера.

Для одного логического шага Trainer суммирует cross-entropy по токенам ответа и делит каждую часть на число таких токенов во всём шаге. Затем он проверяет градиенты, ограничивает их норму значением 1.0 и делает одно обновление. В Phase 3 внутри воркера можно будет направлять строки разных клиентов через одну копию базовой модели, сохраняя отдельные накопления градиентов, оптимизаторы и экспорт. API и протокол управления воркерами дают точку интеграции для этой работы.
