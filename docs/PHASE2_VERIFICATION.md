# Phase 2 verification

Phase 2 adds a CPU coordinator and two persistent Qwen3-0.6B workers. The sequential Phase 1 engine remains the implementation used for each job. See [architecture](ARCHITECTURE.md) and the [Phase 1 record](PHASE1_VERIFICATION.md).

## Local checks

On macOS ARM64 with Python 3.13.14, `uv run --locked pytest -q` reported **31 passed, 2 skipped**, with one Starlette TestClient deprecation warning. The two skipped tests are the existing opt-in Phase 1 CUDA tests. Dependency and shell syntax checks passed. The spawned-process tests use a fake trainer confined to tests. They exercise both-worker readiness, overlapping assignments, progress messages, stale-event rejection, tier ordering, recovery, archive publication, authorization and shutdown. The CPU trainer tests still exercise real autograd, token normalization, AdamW, immutable base weights and PEFT export/reload on a tiny model. See [CPU evidence](../benchmarks/phase2-cpu.json).

## Workload and timing

- Each run uses six jobs across three waves. The first five use 32 examples, eight updates, rank 8 or 16, and `q_proj` plus `v_proj`. The repeated job uses the first job's examples, parameters, seed and caller ID after intervening jobs. The larger batch-tier job uses rank 64, all seven projections, eight examples, four updates, logical batch size 2 and `max_len=1024`.
- Both modes use the same pinned model, examples, training settings, physical micro-batch policy, export and FP16 precision. The `--audit` mode includes extra synchronization and frozen-base SHA-256 checks. The measured makespan starts at the first POST and ends after the final tar download. Cold startup starts at `bash run.sh`; the subsequent one-GPU reference uses the existing dependency overlay and checkpoint.
- Two T4s are allocated throughout the notebook. Allocated device-hours are `2 × makespan_seconds / 3600` in both modes. The additional active-device normalization charges one device to the sequential reference and two to the dual service. It answers a separate capacity question. One session can complete more jobs per wall-hour even when work per allocated GPU-hour stays flat under a different allocation.
- The reload fixture uses two independent synthetic examples. Standard PEFT reloads each archive and computes a finite assistant-only loss on the original frozen base. Matching physical batch layouts compares execution without the shape changes that affected the Phase 1 parity probe.

## Kaggle run and evidence

The private notebook verified experiment source commit `b257bb4320a834b9ebe25fe00515da926a6c217d` and ZIP SHA-256 `a00bbf222b014a8e99fada20714ffe3afeae4a4832a15b5de18bbff4b6581214`. The first launch hit Kaggle's cap of one interactive GPU session. The Phase 1 draft session was stopped through **Manage active sessions** to release the slot. Its saved version was still listed as successful. The settings had GPU T4 ×2 and Internet on. Kaggle displayed 28 hours remaining before launching. [Private Phase 2 notebook](https://www.kaggle.com/code/dnaiyarbbb/soup-multi-lora-phase-2-verification/edit)

The live service log and notebook output establish these measurements.

| Metric | Observed |
|---|---:|
| Cold time to HTTP readiness | 85.205 s |
| Dependency resolution / installation | 6.405 / 23.442 s |
| Pinned model acquisition | 3.810 s |
| Tokenizer initialization | 0.848 s |
| Worker 0 process entry / model load | 0.187 / 2.894 s |
| Worker 1 process entry / model load | 0.139 / 2.845 s |
| Training overlap observed in first two waves | 5.092 s |

The coordinator logged `cuda_initialized=false`. Worker 0 was PID 213 on `cuda:0`, UUID `76004c9b-d52d-3207-dcda-10e2c8143cfe`. Worker 1 was PID 214 on `cuda:1`, UUID `eff799e8-0c04-f764-6332-9e85684bb5ca`. Both reported Tesla T4 and the same SHA-256 digest of the original FP16 base. In the downloaded live log each worker completed two eight-step jobs with one model load and an unchanged base digest. The notebook subsequently reported completion of all six synthetic jobs, including the four-step rank-64 job. The live copy predates the last two completion events. For its recorded jobs, peak memory was 2.49 GiB allocated / 3.17 GiB reserved on T4 0 and 2.50 / 2.73 GiB on T4 1. These peaks cover the first two waves.

The installer confirmed Python 3.13.16, Torch `2.11.0+cu130`, unchanged `torchao 0.10.0`, PEFT 0.22.0, Transformers 5.16.1, and Soup CLI 0.78.0. It used an overlay with the image's existing Torch/CUDA stack and public package hashes. The model revision was `c1899de289a04d12100db370d81485cdf75e47ca`. The eleven extracted official kit files were compared byte-for-byte with the original ZIP. [Kaggle evidence](../benchmarks/phase2-kaggle.json)

The experiment script reported failure after the dual workload completed. The macOS session locked while the full evidence ZIP was visible and the CUDA draft was still running. The live log is in `.local/phase2/attempt-1-live/dual-service.log`. The failure traceback, final-wave metrics, warm sequential comparison, matched-layout parity, PEFT reload, notebook version and confirmed stop still need verification. Kaggle last displayed an approximately two-minute-old draft. The official stand was not run.

### Recover and repeat the check

1. Open the private Phase 2 Kaggle editor. If its draft is still running, open **Output** and download `soup-phase2-20261130T072222.700840Z.zip` from `/kaggle/working`. Then click **Stop session** and verify that the draft is off. The ZIP contains `driver.log` and `phase2.json` for diagnosis along with the complete service log.
2. Import the ready-to-run `.local/phase2/soup-phase2-retry.ipynb` into the private Phase 2 notebook via **File → Import Notebook**. It is reproducible with `uv run --locked python -m scripts.make_phase2_notebook --commit 54ecc5b36b8fc809e8223a7d3c18d6615304b219 --output .local/phase2/soup-phase2-retry.ipynb`. This revision preserves per-mode HTTP measurements and reports individual failed checks even when completing the rest of the workload.
3. Verify GPU T4 ×2 and Internet, then **Run All**. Download the new evidence ZIP and use **Save Version → Quick Save** to preserve the private notebook outputs. Stop the draft and verify it is off.

The infrastructure is ready for review. A Phase 3 handoff needs the remaining GPU evidence, and later official evaluation must still measure quality, isolation and the score.

## Phase 1 numerical record

The real-Qwen3 full/split experiment reported an absolute loss difference of **0.002666**, clipped gradient relative L2 difference of **0.8984%**, AdamW formula error at most **7.28e-11**, parameter-update relative L2 difference of **11.03%** and maximum coordinate update difference of approximately **0.00039993**. The original elementwise parameter threshold failed. Mean loss over all shifted supervised tokens defines the same mathematical objective for full and split execution. Different FP16 shapes can change intermediate rounding, and the AdamW formula check addresses the optimizer's implementation on the gradients it actually receives. These checks and synthetic held-out loss address distinct questions. See [Phase 1 results](../benchmarks/phase1-kaggle.json).

## Как устроен сервис

Координатор FastAPI проверяет запрос, форматирует и токенизирует данные на CPU и хранит публичное состояние задания. Он отправляет каждому воркеру короткую команду с путём к подготовленным данным. Воркер возвращает через отдельный IPC-канал события готовности, успешного обновления, завершения и heartbeat. Идентификаторы запуска воркера и попытки защищают реестр от запоздавших сообщений. После успешных шагов координатор проверяет tar, атомарно публикует его и только затем сообщает `done`.

Два процесса запускаются через `spawn`. Каждый видит только назначенный T4, поэтому контекст CUDA, тензоры, состояние оптимизатора и генераторы случайных чисел принадлежат одному воркеру. Оба пользуются одним локальным снимком весов, загруженным при старте. На GPU у каждого остаётся своя замороженная FP16-копия Qwen3. Для каждого задания воркер создаёт новые FP32-матрицы LoRA и новый AdamW, а после экспорта освобождает это состояние. Обратный проход использует замороженные слои, чтобы посчитать градиенты адаптера.

Для одного логического шага Trainer суммирует cross-entropy по токенам ответа и делит каждую часть на число таких токенов во всём шаге. Затем он проверяет градиенты, ограничивает их норму значением 1.0 и делает одно обновление. В Phase 3 внутри воркера можно будет направлять строки разных клиентов через одну копию базовой модели, сохраняя отдельные накопления градиентов, оптимизаторы и экспорт. API и протокол управления воркерами дают точку интеграции для этой работы.
