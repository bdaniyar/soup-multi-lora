"""Install the pinned service packages without replacing Kaggle's Torch stack."""

import argparse
import importlib.metadata as metadata
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

EXPECTED_TORCH = "2.11.0+cu130"


def protected(name: str) -> bool:
    # torchao is observed separately. The service needs no quantization package.
    return name.startswith(("nvidia-", "cuda-", "cupy", "torch", "triton", "pytorch-triton"))


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


def installed() -> dict[str, str]:
    versions = {}
    for distribution in metadata.distributions():
        versions.setdefault(normalize(distribution.metadata["Name"]), distribution.version)
    return versions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    deps = [item for item in deps if not protected(normalize(item.split("==")[0]))]
    before = installed()
    platform = {"python": sys.version.split()[0], "torch": before.get("torch"), "torchao": before.get("torchao")}
    print(json.dumps({"runtime_before": platform}), flush=True)
    if sys.version_info[:2] != (3, 13) or before.get("torch") != EXPECTED_TORCH:
        raise SystemExit("Unexpected Kaggle image. Inspect evidence before changing dependencies.")

    runtime = {name: version for name, version in before.items() if protected(name)}
    # Disable private index and pip configuration for the public install.
    env = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull
    pip = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check"]
    install = [*pip, "install", "--index-url", "https://pypi.org/simple", "--only-binary", ":all:"]
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        constraints = work / "image.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in sorted(runtime.items())))
        plan = work / "plan.json"
        subprocess.run(
            [*install, "--dry-run", "--report", str(plan), "-c", str(constraints),
             "-c", str(root / "scripts/kaggle-constraints.txt"), *deps],
            env=env, check=True,
        )
        planned = json.loads(plan.read_text())["install"]
        if any(protected(normalize(item["metadata"]["name"])) for item in planned):
            raise SystemExit("Install plan would modify Torch, CUDA or another protected image package.")
        pins = {}
        for item in planned:
            name = normalize(item["metadata"]["name"])
            sha256 = item["download_info"]["archive_info"]["hashes"]["sha256"]
            pins[name] = {"version": item["metadata"]["version"], "sha256": sha256}
        plan_seconds = time.perf_counter() - start
        install_started = time.perf_counter()
        if pins:
            locked = work / "install.txt"
            locked.write_text("".join(
                f"{name}=={pin['version']} --hash=sha256:{pin['sha256']}\n" for name, pin in sorted(pins.items())
            ))
            subprocess.run([*install, "--no-deps", "--require-hashes", "-r", str(locked)], env=env, check=True)
        install_seconds = time.perf_counter() - install_started
    after = installed()
    if any(after.get(name) != version for name, version in runtime.items()):
        raise SystemExit("Protected package versions changed unexpectedly.")
    evidence = {
        "runtime_before": platform,
        "protected_packages_verified": runtime,
        "plan_seconds": plan_seconds,
        "install_seconds": install_seconds,
        "installed_plan": pins,
        "runtime_after": {name: after.get(name) for name in sorted(
            {"torch", "torchao", "transformers", "peft", "soup-cli", "accelerate",
             "safetensors", "fastapi", "pydantic", "uvicorn", "tokenizers", "huggingface-hub"}
        )},
    }
    if args.evidence:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
