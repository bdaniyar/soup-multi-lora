# soup-multi-lora
High-throughput multi-tenant LoRA fine-tuning service on dual NVIDIA T4 GPUs — Soup Backend Challenge.

Phase 0 documents the competition contract, technical design and validation plan. The passing threshold is 1.20. Scores and runtime measurements will come from actual Kaggle T4 runs.

## Local setup

Use Python 3.13 through uv. Run project Python with `uv run python`; use `uv run pytest` once test dependencies are added. The unmodified official kit lives under `.local/harness/soup-backend-multi-lora/` and the Kaggle rules snapshot under `.local/kaggle/`. Keep those local, along with credentials and weights. Small evidence can be tracked in `benchmarks/`.

## Planning documents

- [Requirements](docs/REQUIREMENTS.md) and [official harness analysis](docs/HARNESS_ANALYSIS.md)
- [Environment and first GPU probe](docs/ENVIRONMENT.md)
- [Architecture](docs/ARCHITECTURE.md), [training semantics](docs/TRAINING_SEMANTICS.md), and [isolation](docs/ISOLATION.md)
- [Experiment plan](docs/EXPERIMENTS.md), [Kaggle workflow](docs/KAGGLE_WORKFLOW.md), and [roadmap](docs/ROADMAP.md)
- [Project instructions](AGENTS.md) and [Apache 2.0 license](LICENSE)

Competition deadline is December 6, 2026 at 21:00 Almaty time (UTC+5). [Competition](https://www.kaggle.com/competitions/soup-backend-multi-lora)
