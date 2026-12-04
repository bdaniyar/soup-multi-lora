"""Build a private Kaggle diagnostic for a subset of the official scenarios."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

from .make_phase1_notebook import cell
from .make_phase31_notebook import official_notebook
from .phase31_official import SCENARIOS


def build(candidate, tools_commit, kit, flags, scenarios="burst,tiny", *, interactive=False):
    names = scenarios.split(",")
    if len(set(names)) != len(names) or not set(names).issubset(SCENARIOS):
        raise ValueError(f"Unknown or duplicate official scenarios: {scenarios}")
    result = official_notebook(candidate, tools_commit, kit, interactive=interactive)
    execution = (
        "Connect through Run → Kaggle Jupyter Server or use the private draft editor. "
        "Run the GPU preflight, then the remaining cells once. Download the evidence before stopping the session."
        if interactive else "Use Save & Run All once."
    )
    result["cells"][0] = cell(
        f"# Soup Multi-LoRA targeted official diagnostics\n\nSelected scenarios: {scenarios}. "
        f"Attach the official kit to a private notebook and select GPU T4 ×2 with Internet. {execution} "
        "This invokes the unchanged stand_drive.py with its supported --scenarios option. "
        "Use the evidence ZIP for scenario measurements. This is a partial run without an official aggregate score.\n",
        markdown=True,
    )
    target_path = "scripts/phase4_targeted.py"
    program = subprocess.check_output(["git", "show", f"{tools_commit}:{target_path}"])
    supports_scenarios = b'cli.add_argument("--scenarios"' in program
    if not supports_scenarios and scenarios != "burst,tiny":
        raise ValueError("The selected tooling revision supports only Burst and Tiny")
    scenario_args = ["--scenarios", scenarios] if supports_scenarios else []
    old_setup = "".join(result["cells"][-2]["source"])
    old_setup = old_setup.replace("('soup-phase31-official-'", "('soup-phase4-targeted-'")
    old_setup = old_setup.replace("OUTPUTS = ", "OUTPUTS = ('ready.txt', 'solution.log', 'drive.log', 'quality.log', 'drive/drive.json', 'drive/quality.json')\n_UNUSED = ")
    result["cells"][-2] = cell(old_setup)
    result["cells"][-1] = cell(f"""# Save the targeted evidence even when the public checks fail.
flags = {flags!r}
encoded = {base64.b64encode(program).decode()!r}
target = RUN / 'targeted.py'
program = base64.b64decode(encoded, validate=True)
assert hashlib.sha256(program).hexdigest() == {hashlib.sha256(program).hexdigest()!r}
target.write_bytes(program)
code = 1
try:
    assert STAGES['setup'] == 0
    print('Starting selected scenarios through the public drive.', flush=True)
    code = subprocess.call([PYTHON, target, '--kit', kit_path, '--solution', ROOT, '--out', OUT,
                            '--evidence', RUN, '--flags', json.dumps(flags), *{scenario_args!r}], env=ENV, cwd='/kaggle/working')
finally:
    preserve('targeted', code)
if code:
    raise RuntimeError(f'Targeted stage exited {{code}}; evidence saved.')
""")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--kit", type=Path, default=Path(".local/harness/soup-backend-multi-lora"))
    parser.add_argument("--output", type=Path, default=Path(".local/phase4/soup-phase4-targeted.ipynb"))
    parser.add_argument("--scenarios", default="burst,tiny")
    parser.add_argument("--interactive", action=argparse.BooleanOptionalAction, default=True,
                        help="include the remote GPU preflight (default for development)")
    parser.add_argument("flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    flags = args.flags[1:] if args.flags[:1] == ["--"] else args.flags
    result = build(args.candidate, args.commit, args.kit, flags, scenarios=args.scenarios,
                   interactive=args.interactive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(args.output.resolve())
