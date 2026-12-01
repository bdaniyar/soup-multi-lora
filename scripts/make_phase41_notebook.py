"""Generate a private pinned-source T4 notebook for the Phase 4.1 profiler."""

import argparse
import json
from pathlib import Path

from .make_phase1_notebook import cell, source_cell
from .make_phase31_notebook import SERVICE_PATHS
from .make_phase3_notebook import build as phase3_notebook


def notebook(commit):
    result = phase3_notebook(commit)
    result["cells"][0] = cell(
        "# Soup Multi-LoRA Phase 4.1 baseline profiler\n\n"
        "Use T4 ×2 and Internet in a private notebook. Save & Run All once. "
        "Both GPUs run the same pinned real-model synthetic workloads. Timed runs and CUPTI traces are separate. "
        "Download the final evidence ZIP from Output.\n", markdown=True,
    )
    paths = SERVICE_PATHS + (
        "scripts/phase2_experiment.py", "scripts/phase3_experiment.py", "scripts/phase31_numerics.py",
        "scripts/phase31_official.py", "scripts/phase4_baseline.py", "scripts/phase4_experiment.py",
        "scripts/phase41_profile.py",
    )
    result["cells"][1] = source_cell(commit, paths, "/kaggle/working/phase41-profile-evidence")
    setup = "".join(result["cells"][2]["source"]).split("\ndef run(stage, dependency):", 1)[0]
    result["cells"][2] = cell(setup.replace("soup-phase3-", "soup-phase41-profile-"))
    result["cells"][3:] = [cell("""from contextlib import ExitStack

if status['setup'] != 0:
    raise RuntimeError('Setup failed')
codes = []
env = {**ENV, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
with ExitStack() as scope:
    processes = []
    try:
        for i in range(2):
            log = scope.enter_context((RUN / f'profile-{i}.log').open('w'))
            command = [PYTHON, '-m', 'scripts.phase41_profile', '--snapshot', snapshot,
                       '--output', RUN, '--scratch', SCRATCH / f'profiling-{i}', '--device', f'cuda:{i}']
            processes.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True))
        for proc in processes:
            try:
                codes.append(proc.wait(timeout=360))
            except subprocess.TimeoutExpired:
                codes.append(124)
    finally:
        for proc in processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        preserve('profile', max((abs(code) for code in codes), default=1))
for i, code in enumerate(codes):
    print(f'cuda:{i} exit code {code}', flush=True)
    print((RUN / f'profile-{i}.log').read_text(errors='replace')[-4000:], flush=True)
if len(codes) != 2 or any(codes):
    raise RuntimeError(f'Profile failed; see saved evidence ({codes})')
""")]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", type=Path, default=Path(".local/phase41/soup-phase41-profile.ipynb"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook(args.commit), indent=1) + "\n")
    print(args.output.resolve())
