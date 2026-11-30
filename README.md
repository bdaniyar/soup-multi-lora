# soup-multi-lora
High-throughput multi-tenant LoRA fine-tuning service on dual NVIDIA T4 GPUs — Soup Backend Challenge.

Phase 0 documents the competition contract, technical design and validation plan. The passing threshold is 1.20. Scores and runtime measurements will come from actual Kaggle T4 runs.

## Local setup

Use Python 3.13 through uv. Run project Python with `uv run python`. The unmodified official kit lives under `.local/harness/soup-backend-multi-lora/` and the Kaggle rules snapshot under `.local/kaggle/`. Keep those local, along with credentials and weights. Small evidence can be tracked in `benchmarks/`.

## Local tests and sequential reference

Run the CPU tests with the original pinned tokenizer and tiny local Qwen3 models:

```bash
uv sync --locked
uv run --locked python -m soup_lora.assets tokenizer
uv run --locked pytest -q
```

On Kaggle, start the two-worker backend with `bash run.sh`. It downloads the pinned base once and serves on `127.0.0.1:8000`. Readiness requires both GPU workers. Run `bash run.sh --device cuda:0` for the single-device reference. For an offline CPU fixture or existing snapshot, set `SOUP_MODEL_PATH` and run `uv run --locked python -m soup_lora --device cpu`.

## Kaggle development experiments

1. Run `uv run --locked python -m scripts.make_phase2_notebook --commit HEAD` from the repo root. The notebook embeds a committed snapshot and verifies the ZIP and individual file SHA-256 checksums.
2. Import `.local/phase2/soup-phase2.ipynb` into a new private Kaggle notebook with GPU T4 ×2 and Internet enabled. The official kit can be attached separately using **Add Input**. The experiment runs against the HTTP API with synthetic fixtures and leaves `/kaggle/working/stand-out` available for the official stand.
3. Run all cells. Download `soup-phase2-*.zip` from **Output**, save a private quick version of the notebook and stop the draft session.

The Phase 1 generator is still available as `uv run --locked python scripts/make_phase1_notebook.py --commit HEAD`. Its weight-free checks precede real training, and its installer checks that Kaggle's Torch and CUDA packages are preserved.

See [Phase 1 verification](docs/PHASE1_VERIFICATION.md) and [Phase 2 verification](docs/PHASE2_VERIFICATION.md) for evidence.

## Planning documents

- [Requirements](docs/REQUIREMENTS.md) and [official harness analysis](docs/HARNESS_ANALYSIS.md)
- [Environment and first GPU probe](docs/ENVIRONMENT.md)
- [Architecture](docs/ARCHITECTURE.md), [training semantics](docs/TRAINING_SEMANTICS.md), and [isolation](docs/ISOLATION.md)
- [Experiment plan](docs/EXPERIMENTS.md), [Kaggle workflow](docs/KAGGLE_WORKFLOW.md), and [roadmap](docs/ROADMAP.md)
- [Project instructions](AGENTS.md) and [Apache 2.0 license](LICENSE)

Competition deadline is December 6, 2026 at 21:00 Almaty time (UTC+5). [Competition](https://www.kaggle.com/competitions/soup-backend-multi-lora)
