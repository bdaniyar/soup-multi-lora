import argparse
import logging
from pathlib import Path
from time import perf_counter

from huggingface_hub import snapshot_download

from .telemetry import event

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
TOKENIZER_FILES = (
    "config.json",
    "merges.txt",
    "vocab.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def fetch_snapshot(cache: Path, *, weights: bool) -> Path:
    patterns = [*TOKENIZER_FILES]
    if weights:
        patterns.append("model.safetensors")
    return Path(
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=cache,
            allow_patterns=patterns,
            token=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("contents", choices=("tokenizer", "model"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".local/hf-cache"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    started = perf_counter()
    snapshot = fetch_snapshot(args.cache_dir, weights=args.contents == "model")
    event("model_acquisition", seconds=perf_counter() - started, revision=MODEL_REVISION, contents=args.contents)
    print(snapshot)


if __name__ == "__main__":
    main()
