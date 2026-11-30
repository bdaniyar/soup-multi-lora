# soup-multi-lora
High-throughput multi-tenant LoRA fine-tuning service on dual NVIDIA T4 GPUs — Soup Backend Challenge.

Phase 0 documents the competition contract, technical design and validation plan. The passing threshold is 1.20. Scores and runtime measurements will come from actual Kaggle T4 runs.

## Local setup

Use Python 3.13 through uv. Run project Python with `uv run python`. The unmodified official kit lives under `.local/harness/soup-backend-multi-lora/` and the Kaggle rules snapshot under `.local/kaggle/`. Keep those local, along with credentials and weights. Small evidence can be tracked in `benchmarks/`.

## Phase 1 verification

Run the CPU tests with the original pinned tokenizer and tiny local Qwen3 models:

```bash
uv sync --locked
uv run --locked python -m soup_lora.assets tokenizer
uv run --locked pytest -q
```

Start the real single-adapter backend with `bash run.sh` on CUDA. It downloads the pinned base before serving on `127.0.0.1:8000`. For an offline fixture or an existing model snapshot, set `SOUP_MODEL_PATH` and select `--device cpu` if appropriate.

Build a checksummed development notebook from a committed revision with `uv run --locked python scripts/make_phase1_notebook.py --commit HEAD`. Import the generated `.local/phase1/soup-phase1.ipynb` into a private Kaggle notebook. Enable T4 ×2 and internet, run the weight-free checks before the real model cell, download the evidence ZIP and stop the session. The install cell guards the image Torch and CUDA packages.

See [Phase 1 verification](docs/PHASE1_VERIFICATION.md) for tests, evidence and limitations.

## Planning documents

- [Requirements](docs/REQUIREMENTS.md) and [official harness analysis](docs/HARNESS_ANALYSIS.md)
- [Environment and first GPU probe](docs/ENVIRONMENT.md)
- [Architecture](docs/ARCHITECTURE.md), [training semantics](docs/TRAINING_SEMANTICS.md), and [isolation](docs/ISOLATION.md)
- [Experiment plan](docs/EXPERIMENTS.md), [Kaggle workflow](docs/KAGGLE_WORKFLOW.md), and [roadmap](docs/ROADMAP.md)
- [Project instructions](AGENTS.md) and [Apache 2.0 license](LICENSE)

Competition deadline is December 6, 2026 at 21:00 Almaty time (UTC+5). [Competition](https://www.kaggle.com/competitions/soup-backend-multi-lora)
