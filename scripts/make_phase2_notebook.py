"""Create a private Phase 2 experiment notebook from a committed source revision."""

import argparse
import json
from pathlib import Path

from .make_phase1_notebook import cell, source_cell

PATHS = (
    "pyproject.toml", "run.sh", "soup_lora", "scripts/install_kaggle.py",
    "scripts/kaggle-constraints.txt", "scripts/phase2_experiment.py",
)


def make_notebook(commit: str) -> dict:
    overview = """# Soup Multi-LoRA Phase 2 verification

Use a private Kaggle notebook with accelerator GPU T4 ×2 and internet enabled. The checks exercise the real HTTP backend using independent synthetic examples. The original checkpoint is downloaded before the two spawned workers start. The notebook then compares the same workload with the single-device reference and reloads the exported adapters through standard PEFT.

Attach the official kit separately using **Add Input** and the competition dataset. Its mount and `/kaggle/working/stand-out` are reserved for the official stand. The service and these experiments do not read official harness input. No full stand is run by these cells.

Download the evidence ZIP from **Output**, then stop the draft session. The ZIP includes failed-attempt logs if a stage aborts.
"""
    experiment = """# A fresh overlay and HF cache are created once for this run.
from tempfile import mkdtemp
import shutil
import signal

stand_out = Path('/kaggle/working/stand-out')
stand_out.mkdir(exist_ok=True)
scratch_parent = Path(mkdtemp(prefix='soup-phase2-'))
scratch = scratch_parent / 'run'
command = [sys.executable, '-m', 'scripts.phase2_experiment',
           '--output', str(RUN), '--scratch', str(scratch), '--commit', COMMIT]
print('Starting cold dual-GPU verification.')
log = RUN / 'driver.log'
env = dict(os.environ, PYTHONUNBUFFERED='1')
with log.open('w') as output:
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = process.wait(timeout=900)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        code = 124
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
print('Experiment exit code:', code)
result = RUN / 'phase2.json'
if result.exists():
    report = json.loads(result.read_text())
    print('Status:', report['status'], 'wall seconds:', report.get('wall_seconds'))
    if 'error' in report:
        print('Error:', report['error'])
    for mode in ('dual', 'single'):
        measured = report.get(mode)
        if measured:
            print(mode, 'ready:', measured['ready_seconds'], 'makespan:', measured['makespan_seconds'],
                  'overlap:', measured['train_overlap_seconds'])
end = datetime.now(timezone.utc)
(RUN / 'notebook.json').write_text(json.dumps({
    'commit': COMMIT, 'source_zip_sha256': BUNDLE_SHA, 'exit_code': code,
    'first_cell_utc': started.isoformat(), 'last_cell_utc': end.isoformat(),
    'first_to_last_cell_seconds': (end-started).total_seconds(),
}, indent=2))
archive = shutil.make_archive(str(Path('/kaggle/working') / ('soup-phase2-' + RUN.name)), 'zip', RUN)
print('Download evidence:', archive)
print(log.read_text(errors='replace')[-12000:])
"""
    return {
        "nbformat": 4, "nbformat_minor": 2,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [
            cell(overview, markdown=True),
            source_cell(commit, PATHS, "/kaggle/working/phase2-evidence"),
            cell(experiment),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", type=Path, default=Path(".local/phase2/soup-phase2.ipynb"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(make_notebook(args.commit), indent=1) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
