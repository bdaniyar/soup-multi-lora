"""Build a checksummed private Kaggle notebook for Phase 3 verification."""

import argparse
import json
from pathlib import Path

from .make_phase1_notebook import cell, source_cell


PATHS = (
    "pyproject.toml", "run.sh", "soup_lora",
    "scripts/kaggle-constraints.txt", "scripts/install_kaggle.py",
    "scripts/phase2_experiment.py", "scripts/phase3_experiment.py",
    "docs/PHASE3_VERIFICATION.md",
)


def build(commit, *, followup=False, math_control=False):
    intro = """# Soup Multi-LoRA Phase 3 verification

Use a private Kaggle Python notebook with GPU T4 ×2 and Internet on. Run the cells in order. This notebook installs into a clean overlay, acquires the original checkpoint once, checks solo parity first, verifies mixed backward and isolation, and finally exercises both GPUs through HTTP. All training and held-out examples are synthetic.

Each stage creates an evidence ZIP. Download the last available ZIP and any earlier failed output from **Output**. Use **Quick Save** for the rendered cell output and stop the interactive session once evidence is downloaded.
"""
    setup = """# Prepare fresh dependencies and checkpoint once for all stages.
import shutil, signal
from tempfile import mkdtemp

SCRATCH = Path(mkdtemp(prefix='soup-phase3-'))
OVERLAY = SCRATCH / 'env'
PYTHON = OVERLAY / 'bin/python'
ENV = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
           PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')
status = {}

def preserve(stage, code):
    status[stage] = code
    end = datetime.now(timezone.utc)
    (RUN / 'notebook.json').write_text(json.dumps({'commit': COMMIT, 'source_zip_sha256': BUNDLE_SHA,
        'stage_codes': status, 'elapsed_seconds': (end-started).total_seconds(),
        'last_update_utc': end.isoformat()}, indent=2))
    archive = shutil.make_archive(str(Path('/kaggle/working') / ('soup-phase3-' + RUN.name + '-' + stage)), 'zip', RUN)
    print('Evidence:', archive, flush=True)

boot_start = time.perf_counter()
setup_code = 1
try:
    with (RUN / 'hardware.log').open('w') as log:
        subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,driver_version',
                        '--format=csv,noheader'], stdout=log, check=True, timeout=10)
    hardware = (RUN / 'hardware.log').read_text().splitlines()
    assert len(hardware) == 2 and all('T4' in line for line in hardware)
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(OVERLAY)
    with (RUN / 'install.log').open('w') as log:
        subprocess.run([PYTHON, 'scripts/install_kaggle.py', '--evidence', RUN / 'install.json'],
                       cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    with (RUN / 'model.log').open('w') as log:
        snapshot = Path(subprocess.check_output([PYTHON, '-m', 'soup_lora.assets', 'model',
                '--cache-dir', SCRATCH / 'hub'], cwd=ROOT, env=ENV, stderr=log, text=True, timeout=180).strip())
    assert (snapshot / 'model.safetensors').is_file()
    print('Assets ready for strict CUDA tests.', flush=True)
    setup_code = 0
finally:
    (RUN / 'preparation.json').write_text(json.dumps({'cold_assets_seconds': time.perf_counter()-boot_start,
        'status': setup_code}, indent=2))
    preserve('setup', setup_code)

def run(stage, dependency):
    if status.get(dependency) != 0:
        print('Skipping', stage, 'after failed or unfinished', dependency)
        return
    env = {**ENV, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    log = RUN / (stage + '.log')
    print('Starting', stage, flush=True)
    with log.open('w') as stream:
        process = subprocess.Popen([PYTHON, '-m', 'scripts.phase3_experiment', stage, '--snapshot', snapshot,
            '--output', RUN, '--scratch', SCRATCH / stage], cwd=ROOT, env=env, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=900)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    preserve(stage, code)
    print(log.read_text(errors='replace')[-7000:])
    print(stage, 'exit code', code)
"""
    stages = ("run('matched', 'setup')\n", "run('mixed', 'matched')\n", "run('http', 'mixed')\n")
    if followup:
        intro += "\nThis follow-up runs the mixed-gradient diagnostic against the same frozen model and then compares both HTTP modes. The failed cross-layout acceptance check remains separately reported.\n"
        stages = ("run('diagnose', 'setup')\n", "run('http', 'diagnose')\n")
    if math_control:
        intro += "\nThis control forces PyTorch math SDPA for both training paths and tests the same mixed-layout thresholds. It does not run the HTTP benchmark.\n"
        stages = ("run('math', 'setup')\n",)
    return {
        "nbformat": 4, "nbformat_minor": 2,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [
            cell(intro, markdown=True),
            source_cell(commit, PATHS, "/kaggle/working/phase3-evidence"),
            cell(setup),
            *(cell(stage) for stage in stages),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", type=Path, default=Path(".local/phase3/soup-phase3.ipynb"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--followup", action="store_true")
    mode.add_argument("--math-control", action="store_true")
    args = parser.parse_args()
    notebook = build(args.commit, followup=args.followup, math_control=args.math_control)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(args.output.resolve())
