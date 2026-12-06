"""Generate a private pinned-source T4 notebook for the Phase 4.1 profiler."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

from .make_phase1_notebook import cell, source_cell
from .make_phase31_notebook import SERVICE_PATHS
from .make_phase3_notebook import build as phase3_notebook

ADMISSION_STAGES = ("phase42-admission", "phase43-backlog")


def notebook(commit, stage="profile", *, interactive=False):
    result = phase3_notebook(commit)
    title = {"profile": "# Soup Multi-LoRA Phase 4.1 baseline profiler",
             "ab": "# Soup Multi-LoRA Phase 4.1 paired optimization trials",
             "combination": "# Soup Multi-LoRA Phase 4.1 combined routing and padding",
             "capacity": "# Soup Multi-LoRA Phase 4.1 contiguous grouped routing and token capacity",
             "phase42-compute": "# Soup Multi-LoRA Phase 4.2 paired compute trials",
             "phase42-residual": "# Soup Multi-LoRA Phase 4.2 paired FP32 residual trials",
             "phase42-joined": "# Soup Multi-LoRA Phase 4.2 shared projection residuals",
             "phase42-planner": "# Soup Multi-LoRA Phase 4.2 physical batch look-ahead",
             "phase42-admission": "# Soup Multi-LoRA Phase 4.2 paired HTTP admission trials",
             "phase43-backlog": "# Soup Multi-LoRA Phase 4.3 long-backlog admission trial",
             "phase43-fast-width": "# Soup Multi-LoRA Phase 4.3 fast-job width guard",
             "phase43-grouped-autograd": "# Soup Multi-LoRA Phase 4.3 grouped FP32 backward"}[stage]
    description = ("Run the same synthetic arrivals with both admission policies in opposite order."
                   if stage == "phase42-admission" else
                   "Run the same 42 synthetic HTTP jobs for each policy, including a prolonged backlog."
                   if stage == "phase43-backlog" else
                   "Both GPUs run the same pinned real-model synthetic workloads. Timed runs and kernel measurements are separate.")
    execution = ("Run all cells once in the private interactive draft. The setup checks both T4s before training. "
                 if interactive else "Save & Run All once. ")
    result["cells"][0] = cell(
        title + "\n\n"
        "Use T4 ×2 and Internet in a private notebook. " + execution
        + description + " "
        "Download the final evidence ZIP from Output.\n", markdown=True,
    )
    paths = SERVICE_PATHS + (
        "scripts/phase2_experiment.py", "scripts/phase3_experiment.py", "scripts/phase31_numerics.py",
        "scripts/phase31_official.py", "scripts/phase4_baseline.py", "scripts/phase4_experiment.py",
        "scripts/phase41_profile.py",
    )
    if stage != "profile":
        paths += ("scripts/phase41_ab.py",)
    if (stage.startswith("phase42-") and stage not in ADMISSION_STAGES) or stage in ("phase43-fast-width", "phase43-grouped-autograd"):
        paths += ("scripts/phase42_compute.py",)
    if stage in ADMISSION_STAGES:
        paths += ("scripts/phase42_admission.py",)
    result["cells"][1] = source_cell(commit, paths, f"/kaggle/working/phase41-{stage}-evidence")
    setup = "".join(result["cells"][2]["source"]).split("\ndef run(stage, dependency):", 1)[0]
    result["cells"][2] = cell(setup.replace("soup-phase3-", f"soup-phase41-{stage}-"))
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
    if stage in ADMISSION_STAGES:
        runner = """# Run the same arrivals in both service profiles.
code = 1
env = {**ENV, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
try:
    assert status['setup'] == 0
    code = subprocess.call([PYTHON, '-m', 'scripts.phase42_admission', '--snapshot', snapshot,
                            '--output', RUN, '--scratch', SCRATCH / 'paired-http'], cwd=ROOT, env=env)
finally:
    preserve('admission', code)
report = RUN / 'admission.json'
if report.is_file():
    print(report.read_text())
if code:
    raise RuntimeError(f'Synthetic HTTP trial exited {code}; evidence saved.')
"""
        if stage == "phase43-backlog":
            runner = runner.replace("'--snapshot', snapshot", "'--backlog-trial', '--snapshot', snapshot")
        result["cells"][3] = cell(runner)
    elif stage != "profile":
        runner = "".join(result["cells"][3]["source"])
        runner = (runner.replace("scripts.phase41_profile", "scripts.phase41_ab").replace("'profile'", "'ab'")
                  .replace("f'profile-", "f'ab-").replace("timeout=360", "timeout=600"))
        if stage == "combination":
            runner = runner.replace("'--snapshot'", "'--confirm-combination', '--snapshot'")
            runner = runner.replace("'ab'", "'combination'").replace("f'ab-", "f'combination-")
        if stage == "capacity":
            runner = runner.replace("'--snapshot'", "'--capacity-trial', '--snapshot'")
            runner = runner.replace("'ab'", "'capacity'").replace("f'ab-", "f'capacity-")
        if stage.startswith("phase42-") or stage in ("phase43-fast-width", "phase43-grouped-autograd"):
            runner = (runner.replace("scripts.phase41_ab", "scripts.phase42_compute")
                      .replace("'ab'", "'compute'").replace("f'ab-", "f'compute-"))
        if stage in ("phase42-residual", "phase42-joined", "phase42-planner"):
            runner = runner.replace("'--snapshot'", f"'--{stage.removeprefix('phase42-')}-trial', '--snapshot'")
        if stage == "phase43-fast-width":
            runner = runner.replace("'--snapshot'", "'--fast-width-trial', '--snapshot'")
        if stage == "phase43-grouped-autograd":
            runner = runner.replace("'--snapshot'", "'--grouped-autograd-trial', '--snapshot'")
        result["cells"][3] = cell(runner)
    return result


def continuation(previous, revision, generated):
    """Reuse the installed overlay and checkpoint after an interactive paired run."""
    previous = subprocess.check_output(["git", "rev-parse", previous + "^{commit}"], text=True).strip()
    revision = subprocess.check_output(["git", "rev-parse", revision + "^{commit}"], text=True).strip()
    paths = ("scripts/phase41_ab.py", "scripts/phase3_experiment.py")
    unchanged = (*SERVICE_PATHS, "scripts/phase2_experiment.py", "scripts/phase31_numerics.py",
                 "scripts/phase31_official.py", "scripts/phase4_baseline.py", "scripts/phase4_experiment.py",
                 "scripts/phase41_profile.py")
    subprocess.run(["git", "diff", "--exit-code", "--quiet", previous, revision, "--", *unchanged], check=True)
    replacements = {}
    for path in paths:
        data = subprocess.check_output(["git", "show", f"{revision}:{path}"])
        replacements[path] = (hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode())
    return f"""# Reuse the paired run's verified installation and pinned model.
assert COMMIT == {previous!r} and status.get('setup') == 0
assert (snapshot / 'model.safetensors').is_file()
prior_root, prior_run = ROOT, RUN
ROOT = SCRATCH / 'combination-source'
ROOT.mkdir()
for path, sha in MANIFEST.items():
    data = (prior_root / path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
    dest = ROOT / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
MANIFEST = dict(MANIFEST)
for path, (sha, encoded) in {replacements!r}.items():
    data = base64.b64decode(encoded, validate=True)
    assert hashlib.sha256(data).hexdigest() == sha
    (ROOT / path).write_bytes(data)
    MANIFEST[path] = sha
COMMIT = {revision!r}
started = datetime.now(timezone.utc)
RUN = Path('/kaggle/working/phase41-combination-evidence') / started.strftime('%Y%m%dT%H%M%S.%fZ')
RUN.mkdir(parents=True)
(RUN / 'source.json').write_text(json.dumps({{'commit':COMMIT, 'manifest':MANIFEST,
    'parent_run':str(prior_run),'parent_bundle_sha256':BUNDLE_SHA}}, indent=2))
for filename in ('hardware.log','install.json','preparation.json'):
    shutil.copy2(prior_run / filename, RUN / filename)
def preserve(stage, code):
    now = datetime.now(timezone.utc)
    (RUN / 'notebook.json').write_text(json.dumps({{'commit':COMMIT,'stage_codes':{{stage:code}},
        'started_utc':started.isoformat(), 'elapsed_seconds':(now-started).total_seconds()}}, indent=2))
    print('Evidence:', shutil.make_archive(str(RUN.parents[1] / ('soup-phase41-combination-' + RUN.name)),
        'zip', RUN), flush=True)
SCRATCH = SCRATCH / 'combination'
SCRATCH.mkdir()
""" + "".join(generated["cells"][-1]["source"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--stage", choices=(
        "profile", "ab", "combination", "capacity", "phase42-compute", "phase42-residual", "phase42-joined",
        "phase42-planner", "phase42-admission", "phase43-backlog", "phase43-fast-width", "phase43-grouped-autograd",
    ), default="profile")
    parser.add_argument("--continue-from", help="emit a continuation cell for the given running A/B revision")
    parser.add_argument("--interactive", action="store_true", help="prepare the notebook for interactive development")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.continue_from and args.stage != "combination":
        parser.error("--continue-from requires --stage combination")
    suffix = "txt" if args.continue_from else "ipynb"
    output = args.output or Path(f".local/phase41/soup-phase41-{args.stage}.{suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    generated = notebook(args.commit, args.stage, interactive=args.interactive)
    content = (continuation(args.continue_from, args.commit, generated) if args.continue_from
               else json.dumps(generated, indent=1) + "\n")
    output.write_text(content)
    print(output.resolve())
