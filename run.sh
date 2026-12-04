#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if [[ -n "${SOUP_KAGGLE_PYTHON:-}" ]]; then
    runner=("$SOUP_KAGGLE_PYTHON")
elif [[ -d /kaggle/working ]]; then
    overlay="${SOUP_KAGGLE_ENV:-${TMPDIR:-/tmp}/soup-phase2-service-env}"
    if [[ ! -x "$overlay/bin/python" ]]; then
        python -m venv --system-site-packages --without-pip "$overlay"
    fi
    runner=("$overlay/bin/python")
    "${runner[@]}" scripts/install_kaggle.py
else
    runner=(uv run --locked python)
fi

export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
model_path="${SOUP_MODEL_PATH:-}"
if [[ -z "$model_path" ]]; then
    model_path=$("${runner[@]}" -m soup_lora.assets model --cache-dir "${SOUP_HF_CACHE:-.local/hf-cache}")
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
exec "${runner[@]}" -m soup_lora --model-path "$model_path" --adaptive-fast-concurrency "$@"
