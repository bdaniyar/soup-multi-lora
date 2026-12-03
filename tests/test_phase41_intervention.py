import pytest

from scripts.phase41_ab import check_exact_intervention


def test_exact_intervention_checks_numeric_values_and_layout():
    metrics = {"a": {"raw_gradient": 0.0, "heldout": 0.0}, "b": {"moment": 0.0}}
    check_exact_intervention(True, metrics)
    with pytest.raises(AssertionError, match="physical layout"):
        check_exact_intervention(False, metrics)
    metrics["b"]["moment"] = 1e-12
    with pytest.raises(AssertionError, match="moment"):
        check_exact_intervention(True, metrics)
