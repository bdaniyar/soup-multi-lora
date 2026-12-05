import argparse
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import uvicorn
from transformers import AutoTokenizer

from .data import PrepareExamples
from .service import create_app, create_service_app
from .telemetry import event


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path(".local/adapters"))
    parser.add_argument("--prepare-workers", type=int, choices=(1, 2, 4), default=1,
                        help="synchronously prepare request examples with private tokenizer copies")
    parser.add_argument("--device", help="use the Phase 1 single-device reference")
    parser.add_argument("--sequential-workers", action="store_true", help="use the Phase 2 dual-GPU reference")
    parser.add_argument("--supervised-head", action=argparse.BooleanOptionalAction, default=True,
                        help="project only shifted supervised positions")
    parser.add_argument("--shared-token-budget", type=int, choices=(1024, 1536, 2048, 3072, 4096), default=2048)
    parser.add_argument("--shared-capacity", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--actual-lengths", action=argparse.BooleanOptionalAction, default=True,
                        help="use actual padded tokens as the only row cap")
    parser.add_argument("--length-aware", action=argparse.BooleanOptionalAction, default=True,
                        help="sort rows within each logical step by encoded length")
    parser.add_argument("--causal-sdpa", action=argparse.BooleanOptionalAction, default=True,
                        help="use repeated KV heads and causal right-padded SDPA")
    parser.add_argument("--limit-padding", action=argparse.BooleanOptionalAction, default=True,
                        help="keep at least two thirds of each batch useful")
    parser.add_argument("--shape-lookahead", action="store_true",
                        help="consider compatible row prefixes before selecting a physical batch")
    parser.add_argument("--fast-width-guard", action="store_true",
                        help="avoid wide padding differences on a fast owner's first row turn")
    parser.add_argument("--fast-rows-first", action="store_true",
                        help="fill a leading fast owner's current logical step before sharing spare capacity")
    parser.add_argument("--balanced-admission", action=argparse.BooleanOptionalAction, default=True,
                        help="match queued work to available GPU slots")
    admission = parser.add_mutually_exclusive_group()
    admission.add_argument("--cost-admission", action="store_true",
                           help="estimate remaining work from submitted shapes and observed worker speed")
    admission.add_argument("--backlog-admission", action=argparse.BooleanOptionalAction, default=None,
                           help="prefer compatible batch work with gradual queue aging")
    parser.add_argument("--adaptive-concurrency", action=argparse.BooleanOptionalAction, default=True,
                        help="permit four short, low-rank batch contexts on a worker within the adapter memory bound")
    parser.add_argument("--adaptive-fast-concurrency", action=argparse.BooleanOptionalAction, default=False,
                        help=("permit a fourth short, low-rank context when a worker has fast work, "
                              "including safe batch mixes"))
    parser.add_argument("--per-worker-fast-reserve", action="store_true",
                        help="reserve fast work independently on each GPU worker")
    parser.add_argument("--fast-slack-admission", action="store_true",
                        help="order waiting fast jobs by estimated remaining deadline slack")
    parser.add_argument("--prioritize-steps", action="store_true", help="favor fast logical steps with bounded batch aging")
    parser.add_argument("--grouped-lora", action=argparse.BooleanOptionalAction, default=True,
                        help="batch equal-rank and equal-row-count adapter projections")
    parser.add_argument("--grouped-autograd", action="store_true",
                        help="use explicit first-order batched GEMM backward for grouped FP32 LoRA")
    parser.add_argument("--contiguous-lora", action="store_true", help="apply the grouped residual to all compatible rows at once")
    parser.add_argument("--selective-contiguous", action=argparse.BooleanOptionalAction, default=True,
                        help="use contiguous residuals for compatible groups with sufficient rows and tokens")
    parser.add_argument("--lora-compute", choices=("fp32", "a-fp16", "ab-fp16"), default="fp32",
                        help="numeric type for LoRA GEMMs; master parameters and AdamW remain FP32")
    parser.add_argument("--fused-residual", action="store_true", help="apply alpha/r during the FP32 LoRA output add")
    parser.add_argument("--join-residuals", action=argparse.BooleanOptionalAction, default=True,
                        help="combine shared-target residuals before adding them to the frozen projection")
    parser.add_argument("--split-routing", action=argparse.BooleanOptionalAction, default=True,
                        help="use one differentiable split per projection")
    parser.add_argument("--foreach-unscale", action="store_true", help="unscale together and read finite scalars once per adapter")
    parser.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=True,
                        help="use fused AdamW for shared adapter updates")
    parser.add_argument("--reserve-fast", action=argparse.BooleanOptionalAction, default=True,
                        help="reserve one active slot across the two devices")
    parser.add_argument("--schedule-by-work", action=argparse.BooleanOptionalAction, default=True,
                        help="prefer shorter batch jobs with bounded aging")
    parser.add_argument("--profile-batches", action="store_true", help="emit shared batch telemetry without frozen-weight hashing")
    parser.add_argument("--profile-progress", action="store_true", help="emit per-step timing for deadline diagnostics")
    parser.add_argument("--audit", action="store_true", help="measure timing and frozen weight digests")
    args = parser.parse_args(argv)
    if args.backlog_admission is None:
        args.backlog_admission = not args.cost_admission
    return args


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO)

    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prepare = PrepareExamples(tokenizer, workers=args.prepare_workers)
    event("tokenizer_ready", seconds=perf_counter() - start, pid=os.getpid(),
          prepare_workers=args.prepare_workers, tokenizer_class=type(tokenizer).__name__)

    if args.device is None:
        from .dispatcher import DualService
        from .worker import SharedOptions

        visible = tuple(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(","))
        visible = tuple(device.strip() for device in visible[:2] if device.strip())
        if len(visible) != 2 or len(set(visible)) != 2:
            parser.error("dual mode requires two distinct visible GPUs")
        torch_module = sys.modules.get("torch")
        initialized = bool(torch_module and torch_module.cuda.is_initialized())
        if initialized:
            raise RuntimeError("the dual coordinator already initialized CUDA")
        event("coordinator_started", pid=os.getpid(), cuda_initialized=initialized)
        options = SharedOptions(
            capacity=args.shared_capacity, supervised_head=args.supervised_head,
            token_budget=args.shared_token_budget, actual_lengths=args.actual_lengths,
            length_aware=args.length_aware, fused_adamw=args.fused_adamw,
            reserve_fast=args.reserve_fast, profile_batches=args.profile_batches,
            schedule_by_work=args.schedule_by_work,
            causal_sdpa=args.causal_sdpa, limit_padding=args.limit_padding,
            balanced_admission=args.balanced_admission, prioritize_steps=args.prioritize_steps,
            cost_admission=args.cost_admission, backlog_admission=args.backlog_admission,
            adaptive_concurrency=args.adaptive_concurrency,
            adaptive_fast_concurrency=args.adaptive_fast_concurrency,
            per_worker_fast_reserve=args.per_worker_fast_reserve,
            fast_slack_admission=args.fast_slack_admission,
            grouped_lora=args.grouped_lora, foreach_unscale=args.foreach_unscale,
            grouped_autograd=args.grouped_autograd,
            contiguous_lora=args.contiguous_lora,
            selective_contiguous=args.selective_contiguous, lora_compute=args.lora_compute,
            fused_residual=args.fused_residual,
            join_residuals=args.join_residuals,
            profile_progress=args.profile_progress,
            split_routing=args.split_routing,
            shape_lookahead=args.shape_lookahead,
            fast_width_guard=args.fast_width_guard,
            fast_rows_first=args.fast_rows_first,
        )
        if not args.sequential_workers:
            event("shared_options", **asdict(options))
        app = create_service_app(
            DualService(prepare, args.artifacts, args.model_path, pad_id, visible, audit=args.audit,
                        shared=not args.sequential_workers, shared_options=options)
        )
    else:
        import torch

        from .training import SingleAdapterTrainer
        from .worker import frozen_digest

        device = torch.device(args.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        started = perf_counter()
        trainer = SingleAdapterTrainer(args.model_path, device, pad_id, profile=args.audit)
        loaded = perf_counter()
        original_digest = frozen_digest(trainer.base) if args.audit else None
        event("reference_ready", pid=os.getpid(), device=str(device), load_seconds=loaded - started)

        def train(job, rows, destination, progress):
            report = trainer(job, rows, destination, progress)
            if args.audit:
                after = frozen_digest(trainer.base)
                if after != original_digest:
                    raise RuntimeError("frozen reference digest changed")
                event(
                    "job_completed", job_id=destination.parent.name, worker=0, pid=os.getpid(),
                    generation=1, steps=((len(rows) + job.train.batch_size - 1) // job.train.batch_size) * job.train.epochs,
                    model_load_count=trainer.model_load_count, base_sha256=after, training=asdict(report),
                )

        app = create_app(prepare, train, args.artifacts)
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
