<!--
Fallback writeup for the Phase 4.1 submission. Remove this comment before publishing.
Attached notebook: dnaiyarbbb/notebookb2e9336ce9, saved version 1 (scriptVersionId 377240820), the
notebook's only and latest version. Its outputs contain /kaggle/working/solution and /kaggle/working/stand-out.
Every number below comes from that run (commit 88a5c4d) or from experiments completed before it.
Fill in "Development process" according to the organizer's answer on AI assistance.
-->

# Soup Multi-LoRA: shared-batch multi-tenant LoRA training on two T4s

## Summary

This service trains independent LoRA adapters for many users on a single frozen Qwen3-0.6B on each GPU. Each GPU worker combines rows from up to three users' adapters into one forward and backward pass. A FastAPI coordinator validates and tokenizes requests and schedules fast and batch jobs across both T4s.

On the open seed, the unchanged official harness scored **1.0394**, below the **1.20** passing threshold. The API, quality, isolation and all-four-scenarios gates passed. All 186 scenario adapters, all 11 isolation adapters and the API probe adapter were delivered. Scores on the hidden seed are unknown, and the open-seed result does not predict them.

## Results: official harness, open seed

The attached notebook is version 1. It ran commit `88a5c4d` (source bundle SHA-256 `7f93021a…`) on two Tesla T4s.

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| Steady | 39/40 | 40 | 0.196 | 198.8 | 182.1 | 1.0917 | 2.70 / 5.25 | 197 | pass | −0.0022 / 0.0138 |
| Burst | 37/56 | 56 | 0.288 | 128.3 | 114.9 | 1.1166 | 3.47 / 4.52 | 519 | pass | 0.0000 / 0.0148 |
| Hetero | 27/30 | 30 | 0.225 | 120.2 | 128.5 | 0.9354 | 3.95 / 6.58 | 241 | pass | −0.0001 / 0.0482 |
| Tiny | 58/60 | 60 | 0.187 | 310.0 | 302.8 | 1.0238 | 3.60 / 5.32 | 196 | pass | 0.0015 / 0.0628 |

- **Score:** 1.0394, the geometric mean of the four ratios. It is below the 1.20 threshold. The tie-break mean fast p95 was 5.418.
- **On time by tier:**

  | Scenario | Fast | Batch |
  |---|---|---|
  | Steady | 12/13 | 27/27 |
  | Burst | 5/6 | 32/50 |
  | Hetero | 6/9 | 21/21 |
  | Tiny | 10/12 | 48/48 |

  18 of the 25 late scenario jobs were Burst batch jobs.
- **Makespans:**

  | Scenario | Makespan |
  |---|---|
  | Steady | 353.1 s |
  | Burst | 519.3 s |
  | Hetero | 404.3 s |
  | Tiny | 336.8 s |

  The service committed 5,865 optimizer steps across 198 jobs.
- **Quality:** every scenario's mean loss delta was within 0.01. The worst adapter delta was 0.0628, against a limit of 0.10.
- **Isolation:**
  - The largest canary neighbour shift was 0.0025, and the garbage-neighbour shift was 0.0003. Both limits are 0.03.
  - Canary A's loss fell from 7.314 to 1.080.
  - No reuse was suspected.
- **Resources:**
  - Cold readiness took 95 s, against the 300 s limit.
  - Peak usage per T4 was 10.00 GiB allocated and 14.05 GiB reserved.
  - There were no OOM retries, overflow retries or requeues.

Earlier complete official open-seed runs:

| Run | Score |
|---|---|
| Phase 3.1 two-context candidate | 0.5331 |
| Phase 4 | 0.7433 |
| This submission | 1.0394 |

## How the service works

### API and admission

- **Server.** One Uvicorn/FastAPI process serves `POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/adapter` and `GET /v1/stats` on `127.0.0.1:8000`.
- **Validation and tokenization.** A strict Pydantic model validates each request, and an invalid job gets 400 before it is accepted. A valid job is tokenized with the pinned Qwen3 tokenizer, using the Alpaca formatting and Qwen3 chat template from Soup CLI 0.78.0. Text is truncated at the job's `max_len`, and only the shifted assistant tokens are labelled.
- **IDs and tokens.**
  - Each accepted POST gets a fresh random job ID and a per-job secret token, even if the client repeats an ID.
  - The service stores only a digest of the token and compares it in constant time.
  - A missing, wrong, cross-job or unknown token returns 404.
  - The adapter endpoint returns 409 until the archive is published.
- **Deadlines.** The returned fast deadline is `max(60 s, 3 × estimate)`. The estimate is the job's encoded tokens × epochs divided by the measured worker throughput. Batch jobs get arrival + 360 s.

### Scheduling

- **Fast first.** Fast jobs are served first. A waiting fast job reserves one slot across the two devices when neither worker has an active fast job.
- **Balanced admission.**
  - The dispatcher compares the two workers' estimated remaining tokens and examines up to 12 queued tasks that fit the free slot.
  - The estimate uses the submitted tokens and the committed optimizer steps.
  - Shorter batch jobs are preferred, but once the queue head has aged it can no longer be overtaken.
- **Placement and delivery.** An active job stays pinned to its worker. Late jobs remain eligible, and every job is delivered.

### Workers and shared batches

Two spawned worker processes each see one T4. Each holds one resident FP16 copy of the original Qwen3-0.6B with the base weights frozen. A worker trains up to three adapter contexts at once, and an idle worker waits up to 80 ms to group its first jobs.

- **Pass size.** One physical pass is capped at 2,048 actual padded tokens and must stay at least two-thirds useful. Rows are sorted by length within each logical step.
- **Shared projections.** Each frozen projection runs once over the whole mixed batch. Each projection input is split once per model call. Then each row's FP32 LoRA residual is applied only for the adapter that owns the row. Adapters with equal rank and row count are batched into one FP32 matrix multiply. Each adapter keeps its own parameter tensors.
- **Attention.** Attention is causal SDPA over right-padded rows with repeated KV heads. Rows of different users never attend to each other.
- **LM head.** The LM head and cross-entropy are computed only at the shifted supervised positions.

### Training semantics, per adapter

- **Initialization.** A is fresh Kaiming-uniform and B is zero. Scaling is alpha/r and dropout is 0.
- **Independence.** Each adapter has its own RNG, data permutation, optimizer and gradients. Nothing is reused between jobs, even for identical payloads.
- **Step count.** Each job runs exactly `ceil(n / batch_size) × epochs` logical optimizer steps. The epoch remainder becomes a smaller final step.
- **Loss.**
  - A step's loss is the sum of its shifted supervised token losses divided by that adapter's supervised-token count for the step.
  - When a step is split across physical passes, the normalized contributions accumulate to the same gradient as the full batch.
  - Different users never share a denominator.
- **Update.** After accumulation and any unscaling, each adapter is clipped at norm 1.0. It then takes one AdamW update: betas (0.9, 0.999), eps 1e-8, weight decay 0.01, constant learning rate, no warmup. AdamW is fused but still per adapter. LoRA parameters, gradients and moments are FP32.

### Export, delivery and recovery

- **Export.** A finished adapter is exported as a PEFT tar containing exactly `adapter_config.json` and `adapter_model.safetensors` as regular root files.
- **Publication.** The coordinator checks the tar and publishes it atomically before reporting `done`.
- **Recovery.** Workers send heartbeats, and the coordinator detects failed starts, exits and a 60 s heartbeat timeout. Each worker slot can be replaced once. A lost job restarts once from its original inputs.

### Startup

- **Environment.** `run.sh` creates a Python overlay that keeps the Kaggle image's Torch 2.11.0+cu130 build. It installs the pinned dependency constraints, which took 5.2 s to plan and 20.9 s to install.
- **Model.** It downloads the pinned Qwen3 revision `c1899de2…` in 4.1 s and starts the service.
- **After readiness.** The service runs offline (`HF_HUB_OFFLINE=1`) and does not read harness files.

## Hypothesis table

Rows record paired T4 experiments, official open-seed subsets or full runs, as stated. Every experiment was completed before or with the submitted commit. Rejected and mixed outcomes are kept.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Shared mixed-adapter batches raise throughput over sequential adapters. | Synthetic six-job workload, mixed vs sequential, resident base on both GPUs. | Useful tokens/s +18.1% and +18.7%; 36 vs 59 forward/backward pairs per trial. | Confirmed on the synthetic workload. |
| 2 | Projecting only supervised positions cuts LM-head/CE cost. | Paired full vs selected head at 1,024 padded tokens, both T4s. | Reserved VRAM 6.389 → 4.131 GiB; useful throughput +4.15–8.87%; max matched-layout gradient error 0.168%. | Confirmed. |
| 3 | Raising the padded-token cap reduces fragmentation. | Caps of 1,024–4,096 tokens with short, medium and r64 mixtures. | Medium jobs at 2,048: 9 → 5 passes. At 4,096: heavy jobs peaked at 10.99 GiB, throughput 17–19% below the 1,024 control. | Confirmed for 2,048; rejected for 4,096. |
| 4 | Three or four contexts take part in shared passes. | Two, three and four heterogeneous medium jobs. | 6 of 7 passes had three owners; 8 of 9 had four. Reserved peaks 6.746 and 7.297 GiB. | Participation confirmed. Throughput effect needs the full workload. |
| 5 | Sorting rows by length within a step always helps. | Paired sort at 2,048 with two to four contexts. | Four contexts: padding 16,664 → 15,204, throughput +6.2–7.7%. Two contexts were slightly slower. | Rejected as a universal speedup; used only together with #8. |
| 6 | Fused AdamW reduces optimizer overhead. | Paired eager vs fused updates at 2,048 tokens. | Optimizer + export 0.458–0.513 s → 0.227–0.228 s; throughput +3.1–6.9%. | Confirmed. |
| 7 | Causal right-padded SDPA with repeated KV heads helps on T4. | Paired mixed-length and short jobs per T4, fixed layout, PEFT reload. | Mixed throughput +31.26–40.25%; peak reserved 11.16 → 7.16 GiB; short +0.56–1.90%. Max matched-layout gradient error 0.758%. | Confirmed. |
| 8 | A padding bound with per-step length order helps the mixed workload. | Same work with and without the bound and sort. | Padding 4,437 → 1,570 tokens. Alone: throughput −0.65 to −1.34%. With causal SDPA: +3.5–6.3%. | Rejected alone; kept in combination. |
| 9 | Fast-slot reservation and aged token-work ordering improve deadlines. | Combined Burst/Tiny official-scenario diagnostic. | Burst on time 17 → 24; Tiny 60 → 59. | Mixed. Individual effect not isolated. |
| 10 | The Phase 4 profile reaches 1.20. | Full unchanged official stand. | 0.5331 → 0.7433, all gates passed. | Rejected at 1.20. |
| 11 | Better scheduling alone could close the gap. | Score recomputed at the Phase 4 makespans with every job on time. | Upper bound ≈ 1.0233. | Rejected. Makespans must also shrink. |
| 12 | Routing and LoRA operations are a material GPU cost. | Two-device CUPTI profile on three real-Qwen3 fixtures. | 29.3–48.4% of linked accelerator time. Mixed fixture about 38% padding. | Confirmed in the profiled fixtures. |
| 13 | Queue look-ahead and committed-step priority help fast jobs without starving batch. | Local regressions plus a two-T4 synthetic queue. | Final parameters exactly equal to control. Fast job 3.77/4.12 s → 4.41/4.27 s with step priority. | Semantics verified; step priority left off. |
| 14 | Batching same-rank LoRA matrices and splitting inputs once speeds routing. | Same workloads, reverse order on the second T4. | Three r16 adapters: 850/885 → 1,198/1,188 useful tokens/s. CUDA events 25,011 → 18,955. | Confirmed. |
| 15 | The padding bound works with grouped routing. | Three real-model fixtures plus matched-layout numerical checks. | Mixed 984/1,026 → 1,548/1,549 tokens/s; reserved 7.32 → 6.44 GiB. Max raw-gradient error 2.7152%. Same-seed and neighbour differences zero. | Confirmed; enabled. |
| 16 | Joint unscale or relaxed CUDA determinism helps. | Paired single-factor tests on split routing. | Strict 935/946 tok/s; foreach 893/929; relaxed 980/922. | Rejected (no consistent gain). |
| 17 | Faster routing, less padding and balanced admission improve both tiers. | Official Steady/Burst subset, open seed. | Steady ratio 0.6332 → 1.1290 (makespan 468.3 → 341.5 s, 39/40 on time). Burst 0.5292 → 1.0426 (710.1 → 540.7 s, 36/56). 96/96 quality checks passed. | Confirmed jointly. |
| 18 | A 3,072-token cap or contiguous LoRA output beats the 2,048 grouped setup. | Paired T4 capacity and routing trials. | Short/medium useful tokens/s at 2,048: 1,555–1,588 / 1,643–1,682. At 3,072: 1,335–1,337 / 1,386–1,441, reserved 9.17 → 12.96 GiB on short jobs. Contiguous output: homogeneous 1,181/1,108 → 1,227/1,324 tok/s; short 1,059/1,024 → 1,016/1,054; mixed 1,532/1,566 → 1,532/1,544. | Rejected for this submission; 2,048 grouped kept. |
| 19 | The combined Phase 4.1 candidate reaches 1.20. | Full unchanged official stand (results above). | 0.7433 → 1.0394, all gates and all 198 deliveries passed. | Rejected at 1.20. Quality confirmed. |

## Known limitations

- **Below threshold.** The open-seed score of 1.0394 is below 1.20. Hetero (0.9354) and Tiny (1.0238) are the weakest ratios.
  - Tiny met 10 of 12 fast deadlines, and Burst met 32 of 50 batch deadlines.
  - Even if every job had met its deadline at the observed makespans, the score would have been about 1.2012. Reaching the threshold needs both better deadlines and shorter makespans.
- **Burst queueing.** Burst batch jobs spent a median 220.9 s outside their training window.
- **Shutdown.** The official wrapper ends the service with a process-group SIGTERM. Both workers exited with code −15 without acknowledging the coordinator's Stop. Their processes were gone afterwards and GPU memory was released, and scoring and delivery were not affected. In a separate Steady/Burst diagnostic, both workers acknowledged Stop and exited 0.
- **Numerics.** Shared mixed-layout batches change floating-point reduction order compared with sequential training. Against a strict reference with the same physical layout, the maximum relative raw-gradient difference was 2.7152%. The official quality gate passed in every scenario.

## Reproduction

The attached notebook embeds a pinned source snapshot: 19 files, each checked against a SHA-256 manifest. It runs on GPU T4 ×2 with Internet on and the official kit attached as input. The notebook:

1. Verifies all 11 kit files against pinned checksums.
2. Builds `/kaggle/working/solution` with `run.sh`.
3. Runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` on the open seed.

Both folders remain in the notebook output. Kaggle reported a 2,359 s run.

## Third-party code and licences

| Component | Version | Licence | Use |
|---|---|---|---|
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | revision `c1899de2` | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE) | Frozen base model, downloaded by `run.sh` |
| [Soup CLI](https://pypi.org/project/soup-cli/0.78.0/) | 0.78.0 | Apache 2.0 | Alpaca formatting and loss-mask helpers |
| [PyTorch](https://pypi.org/project/torch/2.11.0/) | 2.11.0 (image build cu130) | BSD-3-Clause | Training runtime |
| [Transformers](https://pypi.org/project/transformers/5.16.1/) | 5.16.1 | Apache 2.0 | Qwen3 model and tokenizer |
| [PEFT](https://github.com/huggingface/peft/releases/tag/v0.22.0) | 0.22.0 | Apache 2.0 | Adapter config and export format, reference oracle |
| [Accelerate](https://pypi.org/project/accelerate/1.16.0/) | 1.16.0 | Apache 2.0 | PEFT dependency |
| [safetensors](https://github.com/huggingface/safetensors) | 0.8.0 | Apache 2.0 | Adapter weight format |
| [tokenizers](https://pypi.org/project/tokenizers/0.23.1/), [huggingface-hub](https://pypi.org/project/huggingface-hub/1.31.0/) | 0.23.1, 1.31.0 | Apache 2.0 | Tokenization, pinned model download |
| [FastAPI](https://pypi.org/project/fastapi/0.165.0/), [Pydantic](https://pypi.org/project/pydantic/2.13.4/) | 0.165.0, 2.13.4 | MIT | HTTP API and validation |
| [Uvicorn](https://pypi.org/project/uvicorn/0.55.0/), [Click](https://pypi.org/project/click/8.4.2/) | 0.55.0, 8.4.2 | BSD-3-Clause | HTTP server, CLI |
| [Official harness kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data) | competition input | Apache 2.0 (listing) | Attached input, used only by the notebook's harness run |

All other transitive packages are pinned in `scripts/kaggle-constraints.txt` inside the solution. Prior art is cited for ideas only, with no code used: [Punica](https://arxiv.org/abs/2310.18547), [S-LoRA](https://arxiv.org/abs/2311.03285), [mLoRA](https://www.vldb.org/pvldb/vol18/p1948-tang.pdf), [tLoRA](https://arxiv.org/abs/2602.07263). Our code is released under Apache 2.0.

## Development process

<!-- Participant: complete according to the organizer's answer on generative coding assistance. -->
