"""Strictly validate worker acknowledgments and GPU cleanup after targeted runs."""


def shutdown_result(workers, gpu, pid_exists):
    devices = gpu.get("devices") or []
    processes = gpu.get("processes")
    try:
        memory_mib = [int(row.rsplit(",", 1)[1].strip()) for row in devices]
    except (AttributeError, IndexError, ValueError):
        memory_mib = []
    pids = [worker["pid"] for worker in workers if worker.get("pid") is not None]
    acknowledged = len(workers) == 2 and all(
        worker.get("stop_acknowledged") is True and worker.get("exit_code") == 0
        for worker in workers
    )
    pids_absent = len(pids) == 2 and all(not pid_exists(pid) for pid in pids)
    gpu_released = len(memory_mib) == 2 and all(value == 0 for value in memory_mib) and processes == []
    return {
        "worker_count": len(workers),
        "all_stop_acknowledged": acknowledged,
        "worker_exit_codes": [worker.get("exit_code") for worker in workers],
        "all_worker_pids_absent": pids_absent,
        "gpu_memory_mib_after": memory_mib,
        "gpu_processes_after": processes,
        "gpu_released": gpu_released,
        "pass": acknowledged and pids_absent and gpu_released,
    }
