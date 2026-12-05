"""Generate private Kaggle notebooks for the official stand and isolated Phase 3.1 probes."""

import argparse
import base64
import hashlib
import json
import subprocess
import zlib
from pathlib import Path

from .make_phase1_notebook import cell, source_cell
from .make_phase3_notebook import build as phase3_notebook
from .phase31_official import OUTPUTS

REVIEWED = "0227f0249698cdef5a9ca425fffa6a26ebd707a9"
KIT_NAMES = (
    "README.md", "backend-brief-en.pdf", "contest.json", "fake_ref.py", "reference.json",
    "run_stand.sh", "soup_ref.py", "stand_drive.py", "stand_isolation.py",
    "stand_quality.py", "stand_score.py",
)
SERVICE_PATHS = (
    "LICENSE", "pyproject.toml", "uv.lock", "run.sh", "soup_lora",
    "scripts/kaggle-constraints.txt", "scripts/install_kaggle.py",
)
EVIDENCE = "/kaggle/working/phase31-official-evidence"


def official_notebook(candidate, tools_commit, kit, *, phase4=False, interactive=False):
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", tools_commit + "^{commit}"], cwd=root, text=True).strip()
    runner = subprocess.check_output(["git", "show", revision + ":scripts/phase31_official.py"], cwd=root)
    kit_hashes = {name: hashlib.sha256((kit / name).read_bytes()).hexdigest() for name in KIT_NAMES}
    intro = """# Soup Multi-LoRA Phase 3.1 official open baseline

Create a private Kaggle notebook with GPU T4 ×2 and Internet. Attach the official Soup Backend Multi-LoRA kit as a read-only input. Use **Save & Run All** once with this notebook. The unchanged official wrapper starts the cold service, drives Steady, Burst, Mixed and Tiny, trains the isolation rounds, stops the service, and evaluates quality, isolation and score. The attached kit is checked byte for byte. The official stand and its results stay outside the pinned solution. Download the small evidence ZIP after the saved run.
"""
    snapshot = source_cell(candidate, SERVICE_PATHS, EVIDENCE)
    lines = snapshot["source"]
    index = lines.index("ROOT.mkdir(parents=True, exist_ok=True)\n")
    lines[index] = "ROOT.mkdir(parents=True, exist_ok=False)\n"
    setup = f"""# Verify the mounted kit and install only the stand's protected dependency overlay.
import importlib.util
import shutil
import zlib
from tempfile import mkdtemp

RUNNER_COMMIT = {revision!r}
RUNNER_SHA = {hashlib.sha256(runner).hexdigest()!r}
KIT_HASHES = {kit_hashes!r}
runner_file = RUN / 'runner.py'
runner_bytes = zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(runner)).decode()!r}, validate=True))
assert hashlib.sha256(runner_bytes).hexdigest() == RUNNER_SHA
runner_file.write_bytes(runner_bytes)
spec = importlib.util.spec_from_file_location('official_runner', runner_file)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
OUT = Path('/kaggle/working/stand-out')
WORK = Path(mkdtemp(prefix='soup-stand-overlay-'))
PYTHON = WORK / 'env/bin/python'
ENV = {{k: v for k, v in os.environ.items() if k not in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}}
ENV.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
           PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
OUTPUTS = {OUTPUTS!r}
STAGES = {{}}

def preserve(stage, code):
    STAGES[stage] = code
    now = datetime.now(timezone.utc)
    (RUN / 'notebook.json').write_text(json.dumps({{
        'candidate_commit': COMMIT, 'candidate_zip_sha256': BUNDLE_SHA, 'runner_commit': RUNNER_COMMIT,
        'runner_sha256': RUNNER_SHA, 'stage_codes': STAGES, 'started_utc': started.isoformat(),
        'updated_utc': now.isoformat(), 'elapsed_seconds': (now-started).total_seconds(),
    }}, indent=2))
    copy = RUN / 'stand-output'
    for name in OUTPUTS:
        path = OUT / name
        if path.is_file():
            dst = copy / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dst)
    target = str(Path('/kaggle/working') / ('soup-phase31-official-' + RUN.name + '-' + stage))
    print('Evidence:', shutil.make_archive(target, 'zip', RUN), flush=True)

setup_code = 1
try:
    kit_path = runner.official_kit(Path('/kaggle/input'), KIT_HASHES)
    (RUN / 'harness.json').write_text(json.dumps({{'mount': str(kit_path), 'sha256': KIT_HASHES}}, indent=2))
    with (RUN / 'hardware.log').open('w') as handle:
        subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,driver_version',
                        '--format=csv,noheader'], stdout=handle, check=True, timeout=15)
    hw = (RUN / 'hardware.log').read_text().splitlines()
    assert len(hw) == 2 and all('T4' in line for line in hw), hw
    stat = shutil.disk_usage('/kaggle/working')
    (RUN / 'disk.json').write_text(json.dumps({{'total': stat.total, 'free': stat.free}}))
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(WORK / 'env')
    with (RUN / 'install.log').open('w') as handle:
        subprocess.run([PYTHON, ROOT / 'scripts/install_kaggle.py', '--evidence', RUN / 'install.json'],
                       env=ENV, stdout=handle, stderr=subprocess.STDOUT, timeout=200, check=True)
    print('Verified official kit:', kit_path, flush=True)
    setup_code = 0
finally:
    preserve('setup', setup_code)
"""
    run = """# Start the unchanged official shell wrapper once.
code = 1
try:
    assert STAGES['setup'] == 0
    print('Starting official real-time open-seed stand.', flush=True)
    code = subprocess.call([PYTHON, runner_file, '--kit', kit_path, '--solution', ROOT,
                            '--out', OUT, '--evidence', RUN], env=ENV, cwd='/kaggle/working')
    if (OUT / 'score.md').is_file():
        print((OUT / 'score.md').read_text())
    if (RUN / 'wrapper.log').is_file():
        print((RUN / 'wrapper.log').read_text(errors='replace')[-4000:])
finally:
    preserve('official', code)
if code:
    raise RuntimeError(f'Official wrapper or evidence check exited {code}. Inspect the preserved ZIP.')
"""
    if phase4:
        intro = intro.replace("Phase 3.1 official open baseline", "Phase 4 official open-seed evaluation")
        setup = setup.replace("soup-phase31-official-", "soup-phase4-official-")
        run = run.replace("    if (RUN / 'wrapper.log').is_file():", """    report = RUN / 'official-open-summary.json'
    if report.is_file():
        summary = json.loads(report.read_text())
        shutdown = summary.pop('shutdown')
        summary['service_worker_pids_absent'] = shutdown['all_service_worker_pids_absent_after_wrapper']
        summary['gpu_process_free_before_quality'] = shutdown['first_observed_gpu_process_free_during_shutdown'] is not None
        summary['worker_stop_events'] = shutdown['stop_events']
        print(json.dumps(summary, indent=2), flush=True)
    if (RUN / 'wrapper.log').is_file():""")
    preflight_cells = []
    if interactive:
        intro = intro.replace(
            "Use **Save & Run All** once with this notebook.",
            "Connect to the private draft through **Run → Kaggle Jupyter Server**. "
            "Run the GPU preflight and confirm two T4s, then execute the remaining cells once.",
        ).replace("after the saved run", "before stopping the draft")
        preflight_cells.append(cell("""# Verify the remote GPU kernel before extracting the candidate.
import os
import subprocess
from pathlib import Path

working = Path('/kaggle/working')
assert working.is_dir() and os.access(working, os.W_OK), 'Expected a writable Kaggle working directory.'
assert not any((working / name).exists() for name in ('solution', 'stand-out')), 'Expected fresh stand paths.'
gpu_rows = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader'], text=True,
).splitlines()
assert len(gpu_rows) == 2 and all('Tesla T4' in row for row in gpu_rows), gpu_rows
compute_processes = subprocess.check_output(
    ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True,
).strip()
assert not compute_processes, 'Expected no CUDA compute processes before the cold stand.'
print('Jupyter GPU preflight:', gpu_rows, 'fresh solution and stand output', flush=True)
"""))
    return {
        "nbformat": 4, "nbformat_minor": 2,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [cell(intro, markdown=True), *preflight_cells, snapshot, cell(setup), cell(run)],
    }


def diagnosis_notebook(commit):
    notebook = phase3_notebook(commit)
    notebook["cells"][0] = cell(
        "# Soup Multi-LoRA Phase 3.1 synthetic diagnosis\n\n"
        "Use a separate private Kaggle notebook with T4 ×2 and Internet. Run all cells once. "
        "Preserve the ZIPs and stop the draft. These probes use synthetic examples only.\n",
        markdown=True,
    )
    paths = SERVICE_PATHS + (
        "scripts/phase2_experiment.py", "scripts/phase3_experiment.py", "scripts/phase31_numerics.py",
    )
    notebook["cells"][1] = source_cell(commit, paths, "/kaggle/working/phase31-diagnosis-evidence")
    setup = notebook["cells"][2]["source"]
    setup_text = "".join(setup).replace("scripts.phase3_experiment", "scripts.phase31_numerics")
    setup_text = setup_text.replace("soup-phase3-", "soup-phase31-diagnosis-")
    notebook["cells"][2] = cell(setup_text)
    notebook["cells"][3:] = [cell("run('fixed', 'setup')\n"), cell("run('concurrency', 'fixed')\n")]
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("official", "diagnosis"))
    parser.add_argument("--commit", default="HEAD", help="revision of the experiment tooling")
    parser.add_argument("--candidate", default=REVIEWED, help="official service source revision")
    parser.add_argument("--phase4", action="store_true", help="include the Phase 4 compact result summary")
    parser.add_argument("--interactive", action="store_true", help="include the GPU preflight for a private draft")
    parser.add_argument("--kit", type=Path, default=Path(".local/harness/soup-backend-multi-lora"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.interactive and args.mode != "official":
        parser.error("--interactive applies to official stand notebooks")
    notebook = (official_notebook(args.candidate, args.commit, args.kit,
                                  phase4=args.phase4, interactive=args.interactive)
                if args.mode == "official" else diagnosis_notebook(args.commit))
    output = args.output or Path(f".local/phase31/soup-phase31-{args.mode}.ipynb")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(output.resolve())
