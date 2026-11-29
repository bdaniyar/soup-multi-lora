import os
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from soup_lora.assets import MODEL_REVISION


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def tokenizer():
    default = Path(".local/hf-cache/models--Qwen--Qwen3-0.6B/snapshots") / MODEL_REVISION
    path = Path(os.environ.get("SOUP_TOKENIZER_PATH", default))
    if not (path / "tokenizer.json").is_file():
        pytest.fail("Fetch only the pinned tokenizer with uv run python -m soup_lora.assets tokenizer")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


@pytest.fixture
def payload():
    return {
        "job_id": "client-id",
        "tier": "fast",
        "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
        "train": {"lr": 0.0001, "epochs": 2, "batch_size": 2, "max_len": 128, "seed": 27},
        "examples": [
            {"instruction": "Name a color.", "output": "Green."},
            {"instruction": "Name a city.", "input": "In Kazakhstan", "output": "Almaty."},
            {"instruction": "Name a language.", "output": "Қазақ тілі."},
        ],
    }
