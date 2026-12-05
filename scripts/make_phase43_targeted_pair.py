"""Build a pinned private Kaggle notebook for paired Phase 4.3 service scenarios."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.make_phase1_notebook import cell, source_cell
from scripts.make_phase31_notebook import SERVICE_PATHS, official_notebook


def build(candidate, tools_commit, kit, scenarios, treatment_flags=("--fast-slack-admission",)):
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", candidate + "^{commit}"], cwd=root, text=True,
    ).strip()
    tooling = subprocess.check_output(
        ["git", "rev-parse", "--verify", tools_commit + "^{commit}"], cwd=root, text=True,
    ).strip()
    notebook = official_notebook(revision, tooling, kit, phase4=True, interactive=True)
    notebook["cells"][0] = cell(
        "# Soup Multi-LoRA Phase 4.3 paired scheduling diagnostic\n\n"
        f"Scenarios: `{scenarios}`. Run once in a private T4 ×2 notebook with Internet and the official kit. "
        "This compares the same pinned candidate under the control policy and a treatment policy. "
        f"Treatment flags: `{', '.join(treatment_flags)}`. Both runs retain per-worker fast reservation "
        "and profile progress. Each run saves its own output, "
        "checks API, quality, delivery and graceful worker/GPU shutdown, then the notebook records deltas. "
        "This is a targeted diagnostic without an aggregate official score.\n",
        markdown=True,
    )
    paths = (*SERVICE_PATHS, "scripts/phase4_shutdown.py", "scripts/phase4_targeted.py")
    snapshot = source_cell(revision, paths, "/kaggle/working/phase43-targeted-pair-evidence")
    for index, line in enumerate(snapshot["source"]):
        if line == "ROOT.mkdir(parents=True, exist_ok=True)\n":
            snapshot["source"][index] = "ROOT.mkdir(parents=True, exist_ok=False)\n"
            break
    else:
        raise RuntimeError("source cell is missing its expected clean extraction root")
    notebook["cells"][2] = snapshot

    targeted = subprocess.check_output(
        ["git", "show", f"{revision}:scripts/phase4_targeted.py"], cwd=root,
    )
    targeted_sha = hashlib.sha256(targeted).hexdigest()
    run = f"""# Preserve a control ZIP before the treatment starts, then save the pair comparison.
TARGET = ROOT / 'scripts' / 'phase4_targeted.py'
TARGET_SHA = {targeted_sha!r}
assert hashlib.sha256(TARGET.read_bytes()).hexdigest() == TARGET_SHA
SCENARIOS = {scenarios!r}
TREATMENT_FLAGS = {tuple(treatment_flags)!r}
SHARED_MODEL_CACHE = Path('/kaggle/working') / ('.soup-phase43-model-cache-' + RUN.name)
VARIANTS = {{
    'targeted-control': ['--per-worker-fast-reserve', '--profile-progress'],
    'targeted-treatment': ['--per-worker-fast-reserve', *TREATMENT_FLAGS, '--profile-progress'],
}}
RESULTS = {{}}
for label, flags in VARIANTS.items():
    variant_out = OUT / label
    variant_evidence = RUN / label
    variant_evidence.mkdir()
    env = dict(ENV)
    env['PYTHONPATH'] = str(ROOT / 'scripts') + os.pathsep + str(RUN) + os.pathsep + env.get('PYTHONPATH', '')
    command = [str(PYTHON), str(TARGET), '--kit', str(kit_path), '--solution', str(ROOT),
               '--out', str(variant_out), '--evidence', str(variant_evidence),
               '--flags', json.dumps(flags), '--scenarios', SCENARIOS,
               '--model-cache', str(SHARED_MODEL_CACHE)]
    runner_log = variant_evidence / 'runner.log'
    with runner_log.open('w') as log:
        result = subprocess.run(command, env=env, cwd='/kaggle/working',
                                stdout=log, stderr=subprocess.STDOUT)
    code = result.returncode
    if variant_out.exists():
        shutil.copytree(variant_out, variant_evidence / 'stand-output', dirs_exist_ok=True)
    if code:
        preserve(label, code)
        shutil.rmtree(SHARED_MODEL_CACHE, ignore_errors=True)
        print(runner_log.read_text(errors='replace')[-5000:], flush=True)
        raise RuntimeError(f'{{label}} failed; its evidence ZIP has been saved.')
    RESULTS[label] = json.loads((variant_evidence / 'targeted.json').read_text())
    print(f'{{label}} runner exit code: {{code}}; full log is in its evidence archive.', flush=True)
    if label == 'targeted-control':
        # The control archive is already published. Keep its measurements in
        # RESULTS, but exclude its multi-gigabyte adapters from the later
        # treatment archive to avoid downloading duplicate evidence.
        preserve(label, code)
        shutil.rmtree(variant_evidence)

comparison = {{}}
for scenario in SCENARIOS.split(','):
    control = RESULTS['targeted-control']['scenarios'][scenario]
    treatment = RESULTS['targeted-treatment']['scenarios'][scenario]
    cm, tm = control['metrics'], treatment['metrics']
    comparison[scenario] = {{
        'control': control,
        'treatment': treatment,
        'delta': {{
            'ratio': tm['ratio_vs_reference'] - cm['ratio_vs_reference'],
            'makespan_seconds': tm['makespan_s'] - cm['makespan_s'],
            'in_sla': tm['in_sla'] - cm['in_sla'],
            'fast_on_time': treatment['tiers']['fast']['on_time'] - control['tiers']['fast']['on_time'],
            'batch_on_time': treatment['tiers']['batch']['on_time'] - control['tiers']['batch']['on_time'],
            'fast_end_to_end_p50_seconds': (treatment['tiers']['fast']['end_to_end']['p50_s']
                - control['tiers']['fast']['end_to_end']['p50_s']),
            'fast_end_to_end_p95_seconds': (treatment['tiers']['fast']['end_to_end']['p95_s']
                - control['tiers']['fast']['end_to_end']['p95_s']),
            'batch_end_to_end_p95_seconds': (treatment['tiers']['batch']['end_to_end']['p95_s']
                - control['tiers']['batch']['end_to_end']['p95_s']),
            'all_client_post_p50_seconds': (treatment['post_timing']['all']['client_post']['p50_s']
                - control['post_timing']['all']['client_post']['p50_s']),
            'all_client_post_p95_seconds': (treatment['post_timing']['all']['client_post']['p95_s']
                - control['post_timing']['all']['client_post']['p95_s']),
            'all_self_prepare_p50_seconds': (treatment['post_timing']['all']['self_prepare']['p50_s']
                - control['post_timing']['all']['self_prepare']['p50_s']),
            'all_self_prepare_p95_seconds': (treatment['post_timing']['all']['self_prepare']['p95_s']
                - control['post_timing']['all']['self_prepare']['p95_s']),
            'all_post_ack_span_seconds': (treatment['post_timing']['all']['arrival_to_post_ack']['max_s']
                - control['post_timing']['all']['arrival_to_post_ack']['max_s']),
            'client_post_p50_seconds': (treatment['post_timing']['batch']['client_post']['p50_s']
                - control['post_timing']['batch']['client_post']['p50_s']),
            'client_post_p95_seconds': (treatment['post_timing']['batch']['client_post']['p95_s']
                - control['post_timing']['batch']['client_post']['p95_s']),
            'self_prepare_p50_seconds': (treatment['post_timing']['batch']['self_prepare']['p50_s']
                - control['post_timing']['batch']['self_prepare']['p50_s']),
            'self_prepare_p95_seconds': (treatment['post_timing']['batch']['self_prepare']['p95_s']
                - control['post_timing']['batch']['self_prepare']['p95_s']),
            'batch_post_ack_span_seconds': (treatment['post_timing']['batch']['arrival_to_post_ack']['max_s']
                - control['post_timing']['batch']['arrival_to_post_ack']['max_s']),
            'batch_queue_wait_p95_seconds': (treatment['post_timing']['batch']['queue_to_worker_start']['p95_s']
                - control['post_timing']['batch']['queue_to_worker_start']['p95_s']),
            'fast_slowdown_p95': tm['fast_slowdown_p95'] - cm['fast_slowdown_p95'],
            'batch_max_wait_seconds': tm['batch_max_wait_s'] - cm['batch_max_wait_s'],
        }},
    }}
comparison_path = RUN / 'comparison.json'
comparison_path.write_text(json.dumps({{
    'candidate_commit': COMMIT, 'targeted_runner_sha256': TARGET_SHA, 'scenarios': SCENARIOS,
    'variants': VARIANTS, 'comparison': comparison,
}}, indent=2) + '\\n')
published_comparison = Path('/kaggle/working') / ('soup-phase43-pair-' + RUN.name + '.json')
shutil.copyfile(comparison_path, published_comparison)
summary = {{}}
for scenario, row in comparison.items():
    summary[scenario] = {{
        'control_ratio': row['control']['metrics']['ratio_vs_reference'],
        'treatment_ratio': row['treatment']['metrics']['ratio_vs_reference'],
        'control_makespan_s': row['control']['metrics']['makespan_s'],
        'treatment_makespan_s': row['treatment']['metrics']['makespan_s'],
        'control_in_sla': row['control']['metrics']['in_sla'],
        'treatment_in_sla': row['treatment']['metrics']['in_sla'],
        'delta': row['delta'],
    }}
print('Compact paired summary:', json.dumps(summary, sort_keys=True), flush=True)
preserve('targeted-treatment', 0)
shutil.rmtree(SHARED_MODEL_CACHE, ignore_errors=True)
"""
    notebook["cells"][4] = cell(run)
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--tools-commit", required=True)
    parser.add_argument("--kit", type=Path, default=Path(".local/harness/soup-backend-multi-lora"))
    parser.add_argument("--scenarios", default="hetero,burst")
    parser.add_argument("--treatment-flag", action="append", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    treatment_flags = tuple(args.treatment_flag or ("--fast-slack-admission",))
    notebook = build(args.candidate, args.tools_commit, args.kit, args.scenarios, treatment_flags)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(args.output.resolve())
