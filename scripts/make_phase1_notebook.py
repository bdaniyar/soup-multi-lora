"""Build a private Kaggle development notebook from a committed source revision."""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

SOURCE_PATHS = (
    "pyproject.toml", "run.sh", "soup_lora",
    "scripts/install_kaggle.py", "scripts/kaggle-constraints.txt", "scripts/probe_kaggle.py",
)


def cell(source: str, *, markdown: bool = False) -> dict:
    content = {"cell_type": "markdown" if markdown else "code",
               "source": source.splitlines(keepends=True), "metadata": {}}
    if not markdown:
        content.update(execution_count=None, outputs=[])
    return content


def source_cell(commit: str, paths: tuple[str, ...], evidence_dir: str) -> dict:
    checkout = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", commit + "^{commit}"], cwd=checkout, text=True,
    ).strip()
    bundle = subprocess.check_output(
        ["git", "archive", "--format=zip", revision, *paths], cwd=checkout,
    )
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        manifest = {entry.filename: hashlib.sha256(archive.read(entry)).hexdigest()
                    for entry in archive.infolist() if not entry.is_dir()}
    sha256 = hashlib.sha256(bundle).hexdigest()
    encoded = base64.b64encode(bundle).decode("ascii")
    first = f"""# Verify and unpack the pinned development source.
import base64, hashlib, io, json, os, subprocess, sys, time, venv, zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

COMMIT = {revision!r}
BUNDLE_SHA = {sha256!r}
MANIFEST = {manifest!r}
bundle = base64.b64decode({encoded!r}, validate=True)
assert hashlib.sha256(bundle).hexdigest() == BUNDLE_SHA
ROOT = Path('/kaggle/working/solution')
ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    members = [entry for entry in archive.infolist() if not entry.is_dir()]
    assert len(members) == len(MANIFEST) and {{entry.filename for entry in members}} == set(MANIFEST)
    for entry in members:
        path = PurePosixPath(entry.filename)
        assert not path.is_absolute() and '..' not in path.parts
        data = archive.read(entry)
        assert hashlib.sha256(data).hexdigest() == MANIFEST[entry.filename]
        destination = ROOT.joinpath(*path.parts)
        assert destination.resolve().is_relative_to(ROOT.resolve())
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)

started = datetime.now(timezone.utc)
RUN = Path({evidence_dir!r}) / started.strftime('%Y%m%dT%H%M%S.%fZ')
RUN.mkdir(parents=True)
(RUN / 'source.json').write_text(json.dumps(
    {{'commit': COMMIT, 'zip_sha256': BUNDLE_SHA, 'manifest': MANIFEST, 'started_utc': started.isoformat()}}, indent=2))
print('Source:', COMMIT, 'snapshot:', BUNDLE_SHA, 'evidence:', RUN)
"""
    return cell(first)


def make_notebook(commit: str) -> dict:
    install = """# Resolve and install in an overlay that inherits Kaggle's CUDA Torch.
OVERLAY = Path('/tmp/soup-phase1-env')
PYTHON = OVERLAY / 'bin/python'
if not PYTHON.exists():
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(OVERLAY)
print(subprocess.check_output([str(PYTHON), '-m', 'pip', '--version'], text=True).strip(), flush=True)

def run_stage(name, args):
    log = RUN / (name + '.log')
    env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
               HF_HUB_DISABLE_TELEMETRY='1', PYTHONUNBUFFERED='1')
    print('Starting', name, 'log:', log, flush=True)
    with log.open('w') as stream:
        try:
            result = subprocess.run([str(PYTHON), *args], cwd=ROOT, env=env,
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=480)
            code = result.returncode
        except subprocess.TimeoutExpired:
            print('Stage timed out after 480 seconds.', file=stream)
            code = 124
    print(log.read_text(errors='replace')[-15000:])
    print(name, 'exit code:', code)
    return code

install_code = run_stage('install', ['scripts/install_kaggle.py', '--evidence', str(RUN / 'install.json')])
"""
    compat = """# No model weights. Verifies Torch, built-in SDPA, PEFT and AdamW on both T4s.
compat_code = None
if install_code == 0 and (RUN / 'install.json').is_file():
    compat_code = run_stage('compat', ['-m', 'scripts.probe_kaggle', 'compat', '--commit', COMMIT,
                                       '--evidence', str(RUN / 'compat.json')])
else:
    print('Compatibility probe skipped because the protected install failed.')
"""
    real = """# Run only after the tiny two-device check passes.
real_code = None
if compat_code == 0 and json.loads((RUN / 'compat.json').read_text())['status'] == 'passed':
    real_code = run_stage('real', ['-m', 'scripts.probe_kaggle', 'real', '--commit', COMMIT,
                                   '--cache', '/kaggle/working/.soup-model-cache',
                                   '--evidence', str(RUN / 'real.json')])
else:
    print('Real model probe skipped because the tiny CUDA check failed.')
"""
    finish = """# Preserve small evidence and then stop the interactive GPU session.
import shutil
end = datetime.now(timezone.utc)
(RUN / 'experiment.json').write_text(json.dumps({
    'source_commit': COMMIT, 'first_cell_utc': started.isoformat(), 'last_cell_utc': end.isoformat(),
    'first_to_last_cell_seconds': (end - started).total_seconds(),
    'exit_codes': {'install': install_code, 'compat': compat_code, 'real': real_code},
}, indent=2))
print(shutil.make_archive(str(Path('/kaggle/working') / ('soup-phase1-' + RUN.name)), 'zip', RUN))
"""
    return {
        "nbformat": 4, "nbformat_minor": 2,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [
            cell(
                "# Soup Multi-LoRA Phase 1 development checks\n\n"
                "Use a private Kaggle notebook with GPU T4 ×2 and Internet enabled. "
                "Execute the cells in order. The tiny check runs on both devices before downloading the real model. "
                "The official harness is separate and is not used by these experiments. "
                "Keep any failed-run logs, download the evidence ZIP, and stop the session after the checks.\n",
                markdown=True,
            ),
            source_cell(commit, SOURCE_PATHS, "/kaggle/working/phase1-evidence"),
            cell(install), cell(compat), cell(real), cell(finish),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", type=Path, default=Path(".local/phase1/soup-phase1.ipynb"))
    args = parser.parse_args()
    notebook = make_notebook(args.commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
