# soup-multi-lora
High-throughput multi-tenant LoRA fine-tuning service on dual NVIDIA T4 GPUs — Soup Backend Challenge.

The service trains independent LoRA adapters in shared batches on both T4s. Phase 4.2 scored 1.0506 on the full official open-seed stand with all mandatory gates passed and all 198 adapters delivered. Phase 4.1 scored 1.0394. The passing threshold is 1.20. [Phase 4.2 official evidence](benchmarks/phase42-official.json) · [Measurements and reproduction](docs/PHASE42_OPTIMIZATION.md)

## Local setup

Use Python 3.13 through uv. Run project Python with `uv run python`. The unmodified official kit lives under `.local/harness/soup-backend-multi-lora/` and the Kaggle rules snapshot under `.local/kaggle/`. Keep those local, along with credentials and weights. Small evidence can be tracked in `benchmarks/`.

## Local tests and sequential reference

Run the CPU tests with the original pinned tokenizer and tiny local Qwen3 models:

```bash
uv sync --locked
uv run --locked python -m soup_lora.assets tokenizer
uv run --locked pytest -q
```

On Kaggle, start the shared-training backend with `bash run.sh`. It downloads the pinned base once and serves on `127.0.0.1:8000`. Readiness requires both GPU workers. Use `bash run.sh --sequential-workers` for the dual-GPU sequential control or `bash run.sh --device cuda:0` for the single-device PEFT reference.

The Phase 4.3 candidate enables gradual backlog admission; `--no-backlog-admission` restores the prior admission control. `--cost-admission` selects the separate cost policy. Width guard and fast rows first remain disabled because their CUDA cross-layout numerical checks failed. The highest fully evaluated official score remains 1.0506. [Phase 4.3 evidence](docs/PHASE43_OPTIMIZATION.md)

## Kaggle development experiments

1. Run `uv run --locked python -m scripts.make_phase3_notebook --commit HEAD` from the repo root. The notebook verifies the source ZIP and each individual file SHA-256.
2. Import `.local/phase3/soup-phase3.ipynb` into a new private Kaggle notebook with GPU T4 ×2 and Internet enabled. The staged tests cover matched PEFT parity, mixed-adapter isolation, and the two-worker HTTP comparison with independent synthetic inputs.
3. Run all cells. Download the latest `soup-phase3-*.zip` from **Output**, save a private quick version and stop the draft session.

Use `--followup` for fixed-layout isolation and dual-T4 HTTP after the mixed-layout probe, and `--math-control` to rerun the targeted SDPA check with its original bounds.

For Phase 3.1, generate the focused numeric and higher-concurrency probes with `uv run --locked python -m scripts.make_phase31_notebook diagnosis`. For the official baseline, use `uv run --locked python -m scripts.make_phase31_notebook official`. Use T4 ×2 with Internet in both cases. For the official notebook, attach the competition kit in **Input** and use **Save & Run All** once. The generated files are in `.local/phase31/`. [Phase 3.1 diagnosis](docs/PHASE3_NUMERICAL_DIAGNOSIS.md) · [Official baseline evidence](benchmarks/official-open-baseline.json)

Phase 4 experiments use `uv run --locked python -m scripts.make_phase4_notebook` for paired T4 comparisons. Pass `--tuning` for the causal SDPA and padding experiment. The targeted Burst/Tiny generator accepts independently selectable service options. Start the selected Phase 4 candidate with `bash run.sh`. The full-logit shared and sequential controls remain available. [Phase 4 report and notebook commands](docs/PHASE4_OPTIMIZATION.md)

Phase 4.2 records paired T4 routing, concurrency and HTTP admission measurements and keeps the open-seed official evidence separate. The report pins each notebook generator to the source revision that produced the measurements. [Phase 4.2 optimization and reproduction](docs/PHASE42_OPTIMIZATION.md)

The Phase 1 generator is still available as `uv run --locked python scripts/make_phase1_notebook.py --commit HEAD`. Its weight-free checks precede real training, and its installer checks that Kaggle's Torch and CUDA packages are preserved.

For prior experiments, use the source pins in the respective reports. [Phase 1 verification](docs/PHASE1_VERIFICATION.md) · [Phase 2 verification](docs/PHASE2_VERIFICATION.md) · [Phase 3 verification](docs/PHASE3_VERIFICATION.md)

## Planning documents

- [Requirements](docs/REQUIREMENTS.md) and [official harness analysis](docs/HARNESS_ANALYSIS.md)
- [Environment and first GPU probe](docs/ENVIRONMENT.md)
- [Architecture](docs/ARCHITECTURE.md), [training semantics](docs/TRAINING_SEMANTICS.md), and [isolation](docs/ISOLATION.md)
- [Experiment plan](docs/EXPERIMENTS.md), [Kaggle workflow](docs/KAGGLE_WORKFLOW.md), and [roadmap](docs/ROADMAP.md)
- [Project instructions](AGENTS.md) and [Apache 2.0 license](LICENSE)

Use the participant's updated submission deadline of December 5, 2026 at 21:00 Almaty time (UTC+5). [Competition](https://www.kaggle.com/competitions/soup-backend-multi-lora)
