# Phase 1 verification

This branch implements a sequential PEFT correctness oracle for future shared training. One worker trains one job at a time on one device. The CUDA compatibility probe independently checks both T4s. The phase has no official harness performance score.

## Implementation

- [Request schema](../soup_lora/schema.py) validates requested ranks, target groups, alpha, training bounds and Alpaca fields. The service permits small valid fixtures below the scenario generator's usual example count.
- [Data preparation](../soup_lora/data.py) calls the pinned Soup formatting and assistant-only label helpers with the original Qwen tokenizer. It validates shifted supervision before admission and collates right padding with a separate attention mask and ignored labels.
- [Training](../soup_lora/training.py) loads a single frozen base. Each job gets a fresh PEFT adapter, restored initialization RNG scope, a job-local example shuffle, AdamW, and a private update count. The logical denominator is the count of all nonignored shifted labels in the step. Each micro-batch contributes its summed CE divided by that denominator. FP32 LoRA state, logits-to-FP32 CE, per-job clipping and one AdamW update follow accumulation. CUDA uses an explicit per-step gradient scale, retries pre-update nonfinite gradients at a lower scale and retries pre-update OOM with smaller micro-batches. If an optimizer operation raises after state might have mutated, the service records failure instead of replaying an uncertain update.
- [API and archive](../soup_lora/service.py) use a dedicated FIFO training thread separate from HTTP workers, fresh job IDs and bearer tokens, and constant-time token-digest checks. The trainer writes a two-member tar in the destination filesystem and publishes it by atomic rename. The API transitions to `done` after the final progress report and archive publication.
- [Bootstrap](../run.sh), [installer](../scripts/install_kaggle.py), [constraints](../scripts/kaggle-constraints.txt) and [notebook generator](../scripts/make_phase1_notebook.py) keep the Mac uv environment separate from Kaggle's system-site-packages overlay. The Kaggle installer constrains the existing Torch/CUDA family, rejects a dry-run plan that would replace it, and installs only resolved wheels identified by SHA-256.

## Local evidence

Source for the initial local checks and embedded GPU notebook: `c809323b8067f97f30d71cde11bde3d3065d461a`. macOS ARM64 with Python 3.13.14, Torch 2.11.0 CPU, Transformers 5.16.1, PEFT 0.22.0, Soup CLI 0.78.0 and the remaining pins in [CPU evidence](../benchmarks/phase1-cpu.json). `uv pip check` passed for all 50 locally installed packages. The CPU tests used the pinned tokenizer and randomized tiny Qwen3 weights. A separate real loopback smoke invoked `bash run.sh` with the fixture model and downloaded an actual trained two-file PEFT tar.

| Check | Observed local result |
|---|---|
| Pytest | 27 passed, 2 CUDA tests skipped by opt-in, 1 Starlette warning about future TestClient HTTPX support. |
| Unequal supervision | Three rows had 1, 4 and 2 shifted answer tokens. Compared one full step with three physical micro-batches. |
| FP32 loss and gradient | Absolute loss error `4.77e-07`. Maximum elementwise gradient error `2.98e-08`. Equal weighting of micro-batch means yielded `0.08816` max gradient error in the negative control. |
| AdamW parity and clipping | Maximum parameter error after two AdamW updates `1.16e-09`. The tests verified isolated FP32 moments, norm bound, formula for the first update, and no base updates. |
| Remainder and retry | Steps `4/4/2` per epoch for 10 examples, exactly six across two epochs. Injected one nonfinite gradient, reduced scale from 128 to 32, and matched the single successful reference update. |
| Export and isolation | Three sequential jobs committed four steps each. Same-seed jobs separated by another job produced identical adapter tensors on the CPU fixture. Standard PEFT reload yielded finite inference loss `3.49937`. |
| HTTP loopback | Readiness in `2.3373 s` on the CPU tiny fixture, one real update, tar download 200, missing-token download 404, two regular members. This timing applies only to the local fixture. |

The initial CPU run exposed three test assumptions. The official formatter preserves leading input whitespace, the Qwen template ends the user cell with its marker rather than a literal trailing newline, and safetensors dictionaries need name-based comparisons. Those assertions were corrected against the official helpers and fresh export. Transformers reports that the pinned template lacks a generation-mask tag. The Soup helper's fallback is verified by the golden tests for the assistant header, empty thinking block, answer and end marker.

## Kaggle experiment

The authenticated Chrome session opened the existing environment-check notebook and preserved it. A separate [private Phase 1 draft](https://www.kaggle.com/code/dnaiyarbbb/soup-multi-lora-phase-1-verification/edit) imported the checksummed source snapshot. The UI showed 29 hours remaining before startup. GPU T4 ×2 and internet were enabled. The harness was separate and unnecessary for these probes.

The initial virtual-environment bootstrap stopped before creating an install log. The partial overlay could not import pip and its site customizer could not import `wrapt`. Image pip 26.2.2 worked. I retried in the same session with a fresh `--system-site-packages` overlay that inherits image pip and skips `ensurepip`. The protected resolver took 5.51 s, and wheel installation took 20.78 s. Torch remained `2.11.0+cu130`. Both devices reported CUDA 13.0, driver 580.178.04, 15,360 MiB and sm_75.

The tiny-Qwen3 check passed on both T4s with finite FP16 forward and backward, FP32 LoRA parameters and AdamW moments, one optimizer update and identical frozen-weight SHA-256 before and after. Math SDPA supported all three tested shapes. Efficient SDPA supported causal and padded equal-head shapes and rejected unequal-head native GQA. Flash and cuDNN attention rejected the tested sm_75 paths. Neither T4 reported native BF16. PEFT 0.22.0 warned that it disabled optional torchao integration with image torchao 0.10.0, then trained unquantized LoRA successfully. The image's torchao package was left in place. See [Kaggle evidence](../benchmarks/phase1-kaggle.json).

The first pinned Qwen3-0.6B run loaded and trained on cuda:0 with rank 4 across all seven projections, three examples, seed 27 and LR 0.0002. The three examples had 11, 13 and 20 supervised tokens. Full versus split loss differed by 0.002666, and the clipped gradient relative L2 error was 0.8984%. Both met the predefined budgets of 0.003 and 1%. The max parameter difference after AdamW was 0.00039993, above the initial 0.00005 check. That assertion stopped the experiment before export. The failed attempt is kept in the evidence JSON and the local downloaded notebook.

The audited retry ran source `900692849375b21e2fa8b865a7fe07effe37056a`. It kept the original loss and gradient budgets. Both layouts repeated the initial loss and gradient errors, and each first AdamW update matched the closed-form update for its own clipped gradients to `7.28e-11` max absolute error. The full-versus-split update relative L2 error was **11.03%**. The original elementwise check still failed. The largest difference was in layer 0's value-projection LoRA B, where gradients were `-9.995e-05` and `+4.109e-05` against a tensor RMS of `0.004441`. AdamW divides by a magnitude estimate, so a sign change at these scales can produce an update difference close to twice the learning rate. The audit counted 4,402 opposite signs out of 2,523,136 coordinates, including 921 with at least one magnitude above 1% of that tensor's RMS and 1e-8. The split engine computes the intended objective and the optimizer performs the correct update on the gradients it receives. Compare next-phase per-parameter results against an oracle with matched precision and physical batch shape when practical, and use loss and official quality checks across layouts.

| Audited run on cuda:0 | Observed result |
|---|---|
| Timing of protected resolution and wheel install | 5.955 s resolution, 20.990 s install. |
| Pinned model acquisition and loading | 3.963 s download, 1.873 s load. Model revision `c1899de289a04d12100db370d81485cdf75e47ca`. |
| Full 3-example step | Forward 0.537 s, backward 0.130 s, optimizer 0.147 s. Peak 1,566.81 MiB allocated and 1,618 MiB reserved. |
| Split 1+1+1 step | Forward 0.310 s, backward 0.383 s, optimizer 0.054 s. Peak 1,316.95 MiB allocated and 1,618 MiB reserved. The second run reused the allocator, so reserved bytes are not an independent comparison. |
| Export and reload | Export 0.189 s, reload 0.412 s. Tar size 10,147,840 bytes and exactly two regular root members. The frozen base digest was unchanged. Standard PEFT reload yielded finite loss 4.339212894439697, identical to pre-export loss. |

Each layout performed one profiled update on a tiny workload. Differences in stage timings include warmup and allocator effects. These figures do not verify production startup within five minutes or establish scenario throughput.

The private [Kaggle notebook](https://www.kaggle.com/code/dnaiyarbbb/soup-multi-lora-phase-1-verification/edit) has the audited revision saved as version 2 and the initial source saved as version 1. The sanitized [Kaggle evidence](../benchmarks/phase1-kaggle.json) contains the initial parity failure, dependency and backend details, and the audited result. The ignored local files `.local/phase1/kaggle-run-output.ipynb` and `.local/phase1/soup-phase1-20261130T065635.428021Z.zip` contain the raw notebook outputs and retry logs.

The audited retry ran for 89.95 s from first to last cell and took about 2 min 33 s from the Chrome run request to the stop request, including provisioning and evidence download. The earlier runtime included the interrupted bootstrap and diagnostic work. After tool inactivity a stale editor showed a 44-minute timer before refreshing to off. The UI did not provide an exact billed duration for that runtime. Reopening the corrected editor briefly reconnected an accelerator, which I stopped after downloading the prior notebook output. The audited retry was also stopped after its evidence was downloaded. Kaggle showed **Draft Session off** after saving version 2.

## Reproduce the checks

```bash
uv sync --locked
uv run --locked python -m soup_lora.assets tokenizer
uv run --locked pytest -q -s
uv run --locked python scripts/make_phase1_notebook.py --commit 900692849375b21e2fa8b865a7fe07effe37056a
```

The generator writes `.local/phase1/soup-phase1.ipynb`. Import it in a private Kaggle notebook via **File → Import Notebook**. Use **GPU T4 x2** with internet on. Run the cells in order. The third code cell verifies both devices with a tiny randomly initialized model, including built-in SDPA paths, FP32 AdamW state, finite gradients and immutable base weights. The real-model cell requires that compatibility result, downloads Qwen3 once to a shared cache, compares full and split logical steps on cuda:0, then verifies standard PEFT reload. The final cell creates an evidence ZIP. Download the ZIP from the notebook Output panel and stop the session. Preserve logs from failed stages.

The implementation supports local and private development use. See [Kaggle rules and participation notes](KAGGLE_WORKFLOW.md#participation-ai-tools-and-source-sharing) before using it in a submitted solution.

## Phase 2 readiness

Ready to use the sequential engine as a reference and begin dual-GPU orchestration after review. The tiny CUDA check ran on both T4s, and the real pinned model trained, exported and reloaded on cuda:0. The full official stand, cold-start SLA on Kaggle, long r64 workloads, shared multi-adapter training and competition quality thresholds remain unmeasured. Keep the original FP16 coordinate failure visible in later comparisons.
