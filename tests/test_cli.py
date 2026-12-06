from pathlib import Path

import pytest

from soup_lora.__main__ import parse_arguments


def test_candidate_admission_defaults_and_control_overrides():
    required = ["--model-path", "unused-local-model"]
    default = parse_arguments(required)
    assert default.model_path == Path("unused-local-model")
    assert default.prepare_workers == 1
    assert default.backlog_admission and not default.cost_admission
    assert not default.fast_width_guard and not default.fast_rows_first
    assert not default.grouped_autograd
    assert not default.shape_lookahead
    assert not default.adaptive_fast_concurrency
    assert not default.per_worker_fast_reserve
    assert not default.fast_slack_admission
    fast_capacity = parse_arguments([*required, "--adaptive-fast-concurrency"])
    assert fast_capacity.adaptive_fast_concurrency
    parallel_prepare = parse_arguments([*required, "--prepare-workers", "4"])
    assert parallel_prepare.prepare_workers == 4
    per_worker_reserve = parse_arguments([*required, "--per-worker-fast-reserve"])
    assert per_worker_reserve.per_worker_fast_reserve
    fast_slack = parse_arguments([*required, "--fast-slack-admission"])
    assert fast_slack.fast_slack_admission
    fast_capacity_off = parse_arguments([*required, "--no-adaptive-fast-concurrency"])
    assert not fast_capacity_off.adaptive_fast_concurrency
    control = parse_arguments([*required, "--no-backlog-admission"])
    assert not control.backlog_admission and not control.cost_admission
    cost = parse_arguments([*required, "--cost-admission"])
    assert cost.cost_admission and not cost.backlog_admission
    with pytest.raises(SystemExit):
        parse_arguments([*required, "--cost-admission", "--backlog-admission"])


def test_release_wrapper_enables_only_the_qualified_reserve_policy():
    wrapper = Path("run.sh").read_text()
    assert "--per-worker-fast-reserve" in wrapper
    assert "--adaptive-fast-concurrency" not in wrapper
