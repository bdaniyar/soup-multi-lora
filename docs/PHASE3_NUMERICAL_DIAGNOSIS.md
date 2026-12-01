# Phase 3.1 numerical diagnosis and official baseline

The reviewed candidate is `0227f0249698cdef5a9ca425fffa6a26ebd707a9`. The diagnostic tooling adds experiment code outside the service. The runnable candidate, strict CUDA settings, original thresholds, archives and previous reports remain reproducible at their recorded revisions.

## Numerical controls

The fixed-checkpoint probe uses the final remainder of the same synthetic B job used in Phase 3. For each layout, it restores the preceding PEFT adapter weights and the same optimizer state. B retains the same valid token IDs, attention and supervision mask, shifted answer-token denominator, loss scale and learning rate. The variants compare a solo row, a second row with its adapter disabled, the second row with its trained adapter enabled, replacement tokens at fixed shape, 32 extra padding positions on the solo row, and a solo repeat.

The probe records absolute gradient L2 and maximum error, reference norm and RMS, sign changes, per-tensor and per-layer errors, clipped gradients, actual AdamW updates and moments. Separate traces inspect embedding, the first block's projections before and after LoRA, SDPA, MLP, residuals and RMSNorm, final normalization, and the LM head. It reports CE and backward separately. The optional one-device FP32 control promotes the same stored FP16 checkpoint and checks available VRAM first.

The T4 evidence inherited from Phase 3 shows 16.103% relative raw-gradient error across different layouts and learned checkpoints. Forced math SDPA showed 8.570%. Holding B's weights fixed and adding a second row with its own LoRA disabled produced 10.098%. Enabling the neighbor at that exact shape produced a zero difference and zero nonzero cross-gradient coordinates. The registered 5% different-layout check remains failed. PyTorch documents shape-dependent arithmetic for mathematically equivalent batched and sliced operations. The earlier T4 evidence locates the effect at a changed execution shape and leaves the first divergent FP16 operation unidentified. [Phase 3 verification](PHASE3_VERIFICATION.md) · [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html#batched-computations-or-slice-computations)

## Phase 3.1 local results

The tiny FP32 Qwen model had the original pinned tokenizer. All comparisons use synthetic jobs. The solo raw-gradient norm was 0.134058 with tensor RMS aggregated across the adapter of 0.00316682. The preceding two reference norms were 0.128863 and 0.122047.

| Intervention | Absolute raw-gradient L2 | Relative raw-gradient L2 | Relative AdamW update L2 | Opposite-sign gradient coordinates |
|---|---:|---:|---:|---:|
| Add a disabled neighbor, 1×84 to 2×84 | 0 | 0 | 0 | 0 |
| Enable its trained adapter at 2×84 | 0 | 0 | 0 | 0 |
| Replace neighbor tokens at 2×84 | 0 | 0 | 0 | 0 |
| Extend solo padding, 1×84 to 1×116 | `2.42e-8` | `1.81e-7` | `1.19e-6` | 0 |
| Repeat solo at 1×84 | 0 | 0 | 0 | 0 |

The padding case had identical loss and a first observed forward difference at the first SDPA output, relative L2 `1.06e-7`. The first registered backward difference was at the LM head, relative L2 `5.84e-10`. The first AdamW moment differed by `8.16e-8` relative L2. The reference norm was comparable to the preceding steps on this fixture. The corresponding real-model T4 norms, earliest operation and actual optimizer delta require the CUDA experiment.

The three-context and four-context CPU tests each completed six physical passes with two full-group forward/backward pairs. Jobs committed steps `6, 3, 2` and `6, 3, 2, 2`. The probe verified seeded epoch and remainder order, independent FP32 moments, zero cross-gradients and bitwise identical weights for the unchanged job after replacing every other job's input tokens at fixed shape. All seven original exports reloaded with finite held-out loss in PEFT. The test uses the direct shared trainer. Production GPU admission stays at two. Higher-concurrency T4 execution is pending.

On macOS, the local suite reported **40 passed, 2 skipped**. The two skipped tests require CUDA opt-in. Dependency and lock checks and `bash -n run.sh` passed. Local raw probe outputs are under `.local/phase31/cpu/`.

## Official open-seed run

The notebook embeds the reviewed candidate and verifies its ZIP and per-file hashes. It checks all eleven mounted official kit files against the original download. It invokes the unmodified `run_stand.sh` with a fresh `/kaggle/working/solution` and separate `/kaggle/working/stand-out`. The official evaluator and cold service use separate overlays and caches. The wrapper records `nvidia-smi` externally through its shutdown window and through evaluator startup. The evidence ZIP retains required logs and JSON, and full stand outputs remain in the saved notebook.

Execution is pending at the Kaggle import dialog. The local official observer was checked against a synthetic result fixture, and the kit hashes matched the original ZIP. No official Phase 3.1 score, gate or runtime is available. [Private Kaggle draft](https://www.kaggle.com/code/dnaiyarbbb/notebookf52a67b1ab/edit) · [Official kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data) · [Baseline status](../benchmarks/official-open-baseline.json)

## Provisional experiment order for Phase 4

| Priority | Experiment | Evidence and proposed measurement | Estimated T4 session time |
|---|---|---|---:|
| 1 | Supervised-position LM head and full-vocabulary CE | Shared forward/backward dominated the measured synthetic compute. Compare exact causal loss and gradients with the full-logit path, then measure allocated/reserved memory and useful tokens per second by sequence length. | 10–20 min |
| 2 | Padded-token cap, active adapters and length bucketing | Phase 3 shared mode measured 19,471 padded for 17,338 useful tokens, and longer rows went alone under the cap. Change one variable at a time with verified three/four-context headroom, held-out losses and unchanged step counts. | 15–25 min |
| 3 | Burst admission and fast-tier delay | Use measured official on-time splits and p95 to compare scheduling at committed-step boundaries. Check complete delivery and unchanged per-job batch contents. | 15–25 min |
| 4 | Small LoRA projections, hooks, AdamW and export | Profile separately first. The synthetic shared optimizer-plus-export sum was 2.655–2.811 s against 15.470–16.553 s of forward/backward across workers. Verify optimizer moments and exact archive contents after each intervention. | 10–15 min |

The score contribution with the largest measured improvement opportunity is pending the four-scenario baseline. Before comparing release candidates, rerun the official quality and isolation gates and retain both the original numerical failures and the new matched-layout results. [Measured Phase 3 timings](PHASE3_VERIFICATION.md#dual-t4-http-and-throughput)
