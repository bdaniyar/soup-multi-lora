"""Build the paired residual test followed by the unchanged Mixed/Tiny subset."""

import argparse
import json
from pathlib import Path

from .make_phase1_notebook import cell
from .make_phase4_targeted import build as targeted
from .make_phase41_notebook import notebook as paired


def build(revision, kit):
    base = paired(revision, "phase42-joined")
    source = "".join(base["cells"][1]["source"]).replace(
        "Path('/kaggle/working/solution')", "Path('/kaggle/working/.phase42-joined-probe')"
    )
    base["cells"][1] = cell(source)
    selection = cell("""# Select the same variant for both official scenario diagnostics.
selected_join = False
try:
    reports = [json.loads((RUN / f'compute-{device}.json').read_text()) for device in (0,1)]
    qualified = status.get('compute') == 0 and all(
        row['parity']['joined']['passed'] and all(
            not measurement['joined']['retries'] for measurement in row['timing'].values()
        ) for row in reports
    )
    gains = [{name: trial['joined']['useful_tokens_per_second'] / trial['control']['useful_tokens_per_second'] - 1
              for name,trial in row['timing'].items()} for row in reports]
    selected_join = qualified and any(
        min(row[name] for row in gains) >= 0.03 for name in ('mixed','short')
    ) and min(value for row in gains for value in row.values()) >= -0.05
    print('Joined residual selector:', {'qualified': qualified, 'gains': gains, 'selected': selected_join}, flush=True)
except (FileNotFoundError, KeyError, ValueError) as error:
    print('Joined residual evidence incomplete:', type(error).__name__, flush=True)
""")
    stand = targeted(revision, revision, kit, ["--selective-contiguous", "--adaptive-concurrency", "--profile-progress"],
                     scenarios="hetero,tiny")
    run = "".join(stand["cells"][3]["source"]).replace("encoded = ", """if selected_join:
    flags.append('--join-residuals')
print('Selected flags:', flags, flush=True)
encoded = """, 1)
    stand["cells"][3] = cell(run)
    intro = cell("# Soup Multi-LoRA Phase 4.2 Mixed/Tiny diagnostics\n\n"
                 "Runs paired CUDA qualification and then the unchanged Mixed/Tiny scenario subset "
                 "in one private T4 ×2 runtime.", markdown=True)
    base["cells"] = [intro, *base["cells"][1:], selection, *stand["cells"][1:]]
    return base


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--revision", default="d8a20c1d8cc04ef53bec5874bbc9c65660334e88")
    cli.add_argument("--kit", type=Path, default=Path(".local/harness/soup-backend-multi-lora"))
    cli.add_argument("--output", type=Path, default=Path(".local/phase42/soup-phase42-mixed-tiny.ipynb"))
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build(args.revision, args.kit), indent=1) + "\n")
    print(args.output.resolve())
