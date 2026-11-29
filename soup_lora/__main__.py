import argparse
from pathlib import Path

import torch
import uvicorn
from transformers import AutoTokenizer

from .data import PrepareExamples
from .service import create_app
from .training import SingleAdapterTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path(".local/adapters"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    trainer = SingleAdapterTrainer(args.model_path, device, pad_id)
    app = create_app(PrepareExamples(tokenizer), trainer, args.artifacts)
    # Access logs would expose job IDs. Tokens and request bodies are never logged.
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
