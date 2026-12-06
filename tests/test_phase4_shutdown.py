from scripts.phase4_shutdown import shutdown_result


def worker(pid, *, acknowledged=True, exit_code=0):
    return {"pid": pid, "stop_acknowledged": acknowledged, "exit_code": exit_code}


def gpu(*, memory=(0, 0), processes=()):
    return {
        "devices": [f"{index}, GPU-{index}, {used}" for index, used in enumerate(memory)],
        "processes": list(processes),
    }


def test_targeted_shutdown_requires_worker_acks_clean_exits_and_released_gpus():
    result = shutdown_result([worker(10), worker(11)], gpu(), lambda pid: False)
    assert result["pass"]
    assert result["all_stop_acknowledged"]
    assert result["all_worker_pids_absent"]
    assert result["gpu_released"]


def test_targeted_shutdown_rejects_forced_exit_or_retained_gpu_memory():
    forced = shutdown_result([worker(10, acknowledged=False, exit_code=-15), worker(11)],
                             gpu(), lambda pid: False)
    retained = shutdown_result([worker(10), worker(11)], gpu(memory=(1024, 0)), lambda pid: False)
    live_pid = shutdown_result([worker(10), worker(11)], gpu(), lambda pid: pid == 11)
    assert not forced["pass"]
    assert not retained["pass"]
    assert not live_pid["pass"]
