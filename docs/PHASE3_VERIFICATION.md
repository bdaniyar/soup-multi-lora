# Phase 3 shared multi-adapter verification

## Acceptance criteria registered before the experiments

The control uses the pinned Qwen3 base, Phase 2 PEFT initialization and the original token-normalized objective. Match initial adapter weights exactly in the controlled probes. Strict CUDA algorithms stay enabled with the Phase 2 cuBLAS workspace and cuDNN SDPA settings. Held-out data is generated independently of the training examples and stays outside the service.

| Metric | Matched physical layout | Different physical layout |
|---|---:|---:|
| Absolute training-loss difference | 0.0005 | 0.02 |
| Relative L2 of raw or clipped gradients | 0.001 | 0.05 |
| Maximum absolute parameter difference across three updates | 0.00001 | 0.0012 |
| Relative L2 error for AdamW moments | 0.001 | 0.10 |
| Absolute synthetic held-out loss difference | 0.0005 | 0.03 |

The first column checks implementation parity at fixed physical shapes. The second allows for different FP16 reduction orders. Phase 1's shape change produced 0.002666 loss delta, 0.8984% relative clipped-gradient error, 11.03% relative parameter-update error, and a maximum coordinate update delta around 0.00039993 after its one-step probe. Its original elementwise assertion remains a failure. The synthetic bounds above apply only to these experiments. The original mathematical requirement and official quality gate remain separate. [Phase 1 verification](PHASE1_VERIFICATION.md)

Ownership checks require zero cross-adapter gradients and no optimizer updates on absent adapters. Replacing a neighbor's tokens within the same physical layout requires bitwise equality for the unchanged adapter. An intervention that changes padding shape uses the synthetic held-out delta limit of 0.03. Use stage A for one-adapter routing parity, B for shared mixed training, and C for isolation after B passes. D and E use real HTTP on two GPUs and the same workload in both modes. An unsuccessful check preserves measured values and its traceback.

The phase uses two live contexts per worker and starts with a 1,024-padded-token ceiling, the Phase 2 physical ceiling. The worker also preserves each job's Phase 2 micro-batch size as a per-job upper bound. Observed peaks are specific to the fixtures. Training handles pre-update OOM by clearing all affected uncommitted gradients before replay, reducing batch capacity, and giving a one-row OOM a fresh exclusive retry. Each adapter can lower its own loss scale only after discarding its partial gradients.

## Reproduction

Build an exact committed snapshot with `uv run --locked python -m scripts.make_phase3_notebook --commit HEAD`. Import `.local/phase3/soup-phase3.ipynb` into a separate private Kaggle notebook. Enable T4 ×2 and Internet and run the cells in order. Download the most recent evidence ZIP and earlier failures. The setup cell starts from a fresh cache and records protected installs and hardware. Evidence is written after each stage. The HTTP comparisons use the same prepared checkpoint and dependency overlay, with fresh processes for each mode and a second synthetic trial through the existing workers.
