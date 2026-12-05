"""Verify a downloaded Kaggle evidence ZIP against Git and the local official kit."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

from .make_phase31_notebook import KIT_NAMES, SERVICE_PATHS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(path, candidate, kit):
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    def check(actual, expected, name):
        if actual != expected:
            raise ValueError(f"Evidence mismatch: {name}")

    revision = git("rev-parse", "--verify", candidate + "^{commit}").decode().strip()
    with ZipFile(path) as evidence:
        run = json.loads(evidence.read("notebook.json"))
        recorded_manifest = json.loads(evidence.read("source.json"))["manifest"]
        targeted_run = any("targeted" in stage for stage in run.get("stage_codes", {}))
    # Paired A/B notebooks embed the targeted runner in the source bundle and
    # run it from there, so every archive of such a run, including setup, uses
    # that larger bundle. The service paths are always required.
    paired_run = "scripts/phase4_targeted.py" in recorded_manifest
    source_paths = SERVICE_PATHS
    if targeted_run or paired_run:
        source_paths = (*source_paths, "scripts/phase4_shutdown.py")
    if paired_run:
        source_paths = (*source_paths, "scripts/phase4_targeted.py")
    bundle = git("archive", "--format=zip", revision, *source_paths)
    with ZipFile(io.BytesIO(bundle)) as files:
        manifest = {f.filename: digest(files.read(f)) for f in files.infolist() if not f.is_dir()}
    with ZipFile(path) as evidence:
        check(evidence.testzip(), None, "ZIP CRC")
        source = json.loads(evidence.read("source.json"))
        run = json.loads(evidence.read("notebook.json"))
        check(source["commit"], revision, "source commit")
        check(run["candidate_commit"], revision, "notebook candidate commit")
        check(source["zip_sha256"], digest(bundle), "Git archive")
        check(run["candidate_zip_sha256"], digest(bundle), "notebook source archive")
        check(source["manifest"], manifest, "service file manifest")
        expected_kit = {name: digest((kit / name).read_bytes()) for name in KIT_NAMES}
        check(json.loads(evidence.read("harness.json"))["sha256"], expected_kit, "official kit")
        runner = git("show", run["runner_commit"] + ":scripts/phase31_official.py")
        check(run["runner_sha256"], digest(runner), "runner checksum")
        check(evidence.read("runner.py"), runner, "runner bytes")
        if targeted_run and not paired_run:
            targeted = git("show", run["runner_commit"] + ":scripts/phase4_targeted.py")
            check(evidence.read("targeted.py"), targeted, "targeted runner bytes")
    return {
        "file": path.name, "sha256": digest(path.read_bytes()), "candidate": revision,
        "tooling": run["runner_commit"], "paired_bundle": paired_run,
        "source_files_verified": len(manifest),
        "kit_files_verified": len(expected_kit), "recorded_stage_codes": run["stage_codes"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--candidate", required=True)
    cli.add_argument("--kit", type=Path, default=Path(".local/harness/soup-backend-multi-lora"))
    args = cli.parse_args()
    print(json.dumps(verify(args.archive, args.candidate, args.kit), indent=2))
