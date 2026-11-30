import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get("SOUP_RUN_GPU_TESTS") != "1", reason="requires explicit T4 ×2 opt-in"),
]


def test_t4_compatibility_probe():
    from scripts import probe_kaggle

    evidence = {"devices": []}
    probe_kaggle.check_environment(probe_kaggle.environment())
    probe_kaggle.compatibility(evidence)
    assert len(evidence["devices"]) == 2


def test_real_pinned_qwen3_update_archive_and_reload():
    from scripts import probe_kaggle

    evidence = {}
    probe_kaggle.check_environment(probe_kaggle.environment())
    probe_kaggle.real_model(evidence, Path(".local/hf-cache"), 0)
    assert "reloaded_loss" in evidence["reload"]
