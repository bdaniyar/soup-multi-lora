"""Generate the Phase 4 private paired T4 experiment."""

import argparse
import json
from pathlib import Path

from .make_phase1_notebook import cell, source_cell
from .make_phase31_notebook import SERVICE_PATHS
from .make_phase3_notebook import build as phase3_notebook


def notebook(commit, *, tuning=False):
    result = phase3_notebook(commit)
    result["cells"][0] = cell(
        "# Soup Multi-LoRA Phase 4 paired T4 experiments\n\n"
        "Import into a private Kaggle notebook with T4 ×2 and Internet enabled. "
        "Run once. The first stage verifies the source, dependencies and original model. "
        "The second compares full and supervised-only output projection and optimizer parity. "
        "The third compares physical capacity, lengths, group sizes and fused AdamW on the same synthetic jobs. "
        "Download the final evidence ZIP and save a Quick Version before stopping the draft.\n",
        markdown=True,
    )
    paths = SERVICE_PATHS + (
        "scripts/phase2_experiment.py", "scripts/phase3_experiment.py",
        "scripts/phase31_numerics.py", "scripts/phase4_experiment.py",
    )
    result["cells"][1] = source_cell(commit, paths, "/kaggle/working/phase4-evidence")
    setup = "".join(result["cells"][2]["source"]).split("\ndef run(stage, dependency):", 1)[0]
    result["cells"][2] = cell(setup.replace("soup-phase3-", "soup-phase4-"))
    result["cells"][3:] = [cell("""def run_pair(stage):
    if status['setup'] != 0:
        raise RuntimeError('Cannot run the experiment after setup failure')
    env = {**ENV, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    codes = []
    from contextlib import ExitStack
    with ExitStack() as scope:
        procs = []
        for i in range(2):
            log = scope.enter_context((RUN / f'{stage}-{i}.log').open('w'))
            command = [PYTHON, '-m', 'scripts.phase4_experiment', stage, '--snapshot', snapshot,
                       '--output', RUN, '--scratch', RUN / f'{stage}-scratch-{i}', '--device', f'cuda:{i}']
            if i == 1 and stage in ('sweep', 'tuning'):
                command.append('--reverse')
            procs.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True))
        try:
            for process in procs:
                try:
                    codes.append(process.wait(timeout=420))
                except subprocess.TimeoutExpired:
                    codes.append(124)
        finally:
            for process in procs:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            for i in range(2):
                shutil.rmtree(RUN / f'{stage}-scratch-{i}')
    preserve(stage, max(abs(code) for code in codes))
    for i, code in enumerate(codes):
        print(f'{stage} cuda:{i} exit {code}')
        print((RUN / f'{stage}-{i}.log').read_text(errors='replace')[-2500:])

run_pair('parity')
"""), cell("run_pair('sweep')\n")]
    if tuning:
        result["cells"][0] = cell(
            "# Phase 4 paired attention and length experiment\n\n"
            "Use T4 ×2 and Internet in this private notebook. Run once with new adapters and "
            "synthetic jobs. Download the evidence ZIP and stop the draft.\n", markdown=True,
        )
        runner = "".join(result["cells"][3]["source"]).replace("run_pair('parity')", "run_pair('tuning')")
        result["cells"][3:] = [cell(runner + """
for i in range(2):
    path = RUN / f'tuning-{i}.json'
    if not path.exists():
        path = RUN / f'tuning-partial-{i}.json'
    if path.exists():
        stats = json.loads(path.read_text())
        print(json.dumps({
            'device': stats['device'], 'status': stats['status'], 'seconds': stats.get('seconds'),
            'backends': stats.get('sdpa_dispatch'), 'threshold_failures': stats.get('threshold_failures'),
            'parity': {case: {name: detail['maxima'] for name, detail in payload['comparison'].items()}
                       for case, payload in stats.get('cases', {}).items()},
            'runs': {work: {variant: [{k: row[k] for k in ('seconds', 'physical_passes', 'padded_tokens',
                            'useful_tokens_per_second', 'peak_reserved_bytes', 'retries')}
                         for row in runs] for variant, runs in measurements.items()}
                     for work, measurements in stats.get('runs', {}).items() if not work.endswith('_profile')},
        }, indent=2))
""")]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--tuning", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".local/phase4/soup-phase4-paired.ipynb"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook(args.commit, tuning=args.tuning), indent=1) + "\n")
    print(args.output.resolve())
