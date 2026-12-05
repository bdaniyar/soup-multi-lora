<!--
Writeup for the v16 run. Remove this comment before publishing.
Attached notebook: dnaiyarbbb/notebook504ee3b1e2, the Quick Save version that keeps the outputs of the
interactive Run All of the imported v16 notebook (commit 7d8ee04). Its outputs contain
/kaggle/working/solution and /kaggle/working/stand-out. Every result number below comes from that run.
Fill in "Development process" according to the organizer's answer on AI assistance.
-->

# Soup Multi-LoRA: shared-batch multi-tenant LoRA training on two T4s

## Summary

The service trains independent LoRA adapters for many users on one frozen Qwen3-0.6B per GPU. Each GPU worker mixes rows from up to three or four users' adapters in one forward and backward pass. A FastAPI coordinator validates and tokenizes requests, then schedules fast and batch jobs across both T4s.

On the open seed, the full unchanged official harness gave a score of **1.119**. That is below the **1.20** passing threshold. API, quality, isolation and all-four-scenario checks passed, and every scenario job was delivered (186/186). Results on the hidden seed are not known, and open-seed results do not predict them. Repeated open-seed runs of the same configuration varied by up to 0.15 in the Burst ratio.

## Results: official harness, open seed

The attached notebook, version 1, ran commit `7d8ee04`. The source bundle SHA-256 is `9cef5ce6…`, and the run used 2× Tesla T4.

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| Steady | 39/40 | 40 | 0.198 | 196.8 | 182.1 | 1.081 | 2.90 / 4.73 | 173 | pass | −0.0022 / 0.0141 |
| Burst | 42/56 | 56 | 0.288 | 145.8 | 114.9 | 1.269 | 3.13 / 5.30 | 518 | pass | 0.0000 / 0.0147 |
| Hetero | 28/30 | 30 | 0.229 | 122.3 | 128.5 | 0.952 | 3.00 / 5.95 | 245 | pass | −0.0003 / 0.0498 |
| Tiny | 60/60 | 60 | 0.165 | 364.2 | 302.8 | 1.203 | 2.71 / 3.47 | 209 | pass | 0.0015 / 0.0646 |

- **Score:** 1.119 (geometric mean of the four ratios). The threshold of 1.20 was not reached.
- **Gates:** API, quality, isolation and all four scenarios passed. Mean fast p95 for the tie-break was 4.862.
- **Isolation canaries:** neighbour losses with and without A differed by at most 0.0015. A learned its canary: loss 7.314 → 1.083. The garbage-neighbour delta was 0.0002.
- **Startup:** cold readiness took 86 s, against a 300 s limit. That includes dependency install, model download, two-worker boot and warmup.
- **Shutdown:** both GPU workers acknowledged Stop and exited with code 0. No service process remained after the wrapper, and both GPUs were free before the quality phase.

Score progression of complete official open-seed runs during development:

| Version | Score |
|---|---|
| Phase 3.1 | 0.5331 |
| Phase 4 | 0.7433 |
| Phase 4.1 | 1.0394 |
| Phase 4.2 | 1.0506 |
| Phase 4.3, commit `583dae3` | 1.174 |
| Phase 4.3, commit `7d8ee04` (this run, same scheduling configuration plus the shutdown fix) | 1.119 |

## How the service works

### API and admission

- **Endpoints.** One Uvicorn/FastAPI process serves `POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/adapter` and `GET /v1/stats` on `127.0.0.1:8000`.
- **Validation and preparation.** A strict Pydantic model validates every request, and invalid jobs get 400 before acceptance. Valid jobs are tokenized with the pinned Qwen3 tokenizer, using Soup CLI 0.78.0's Alpaca formatting and Qwen3 chat template. Inputs are truncated at the job's `max_len`, and only the assistant's shifted tokens are labeled.
- **Job identity and access.** Each accepted POST gets a fresh server job ID and a per-job secret token, even if the client resends the same ID. A missing, wrong, cross-job or unknown token returns 404. The adapter endpoint returns 409 until the archive is published.
- **Deadlines.** The returned deadline is an estimate in Unix seconds. For fast jobs it comes from the job's encoded tokens and the measured worker throughput, with the public 60-second floor. Batch jobs use arrival + 360 s.

### Scheduling

- **Fast first, with bounded batch aging.** Fast jobs go first. Each GPU worker keeps fast capacity for itself, so one busy device does not block fast work on the other.
- **Backlog admission.** Batch work is admitted gradually with queue aging. Waiting batch jobs are matched to free worker slots by estimated work, and shorter compatible jobs are preferred within the aging bound.
- **Worker binding.** An active job stays on its worker until it finishes. Late jobs remain eligible and are always delivered.

### Workers and shared batches

Two spawned processes each see one T4 and hold one resident FP16 copy of the original Qwen3-0.6B, with base weights frozen. A worker runs up to three adapter contexts at once, and a guarded fourth when the jobs are short and low-rank. Each physical pass is capped at 2,048 actual padded tokens.

- **Shared forward pass.** Each frozen projection runs once over the whole mixed batch. LoRA residuals are routed per row to the owning adapter.
  - Same-rank adapters are batched into grouped GEMMs.
  - Large compatible groups use contiguous residuals.
  - Residuals for the same target are joined before being added to the frozen output.
- **Attention and loss.** Attention is causal SDPA over right-padded rows, with repeated KV heads. The LM head and cross-entropy are computed only at shifted supervised positions.
- **Precision.** LoRA parameters, gradients and AdamW moments stay in FP32.
- **Isolation.** Rows from different users never attend to each other. Each row is owned by exactly one adapter, one logical step and one example.

### Training semantics, per adapter

- **Initialization.** Fresh Kaiming-uniform A and zero B, alpha/r scaling, dropout 0.
- **Independent state.** Each adapter has its own RNG, data permutation, optimizer and gradients. Nothing is reused between jobs, even for identical payloads.
- **Steps.** Each job runs exactly `ceil(n / batch_size) × epochs` logical optimizer steps, with a smaller final step for the epoch remainder.
- **Loss.** Each step's loss is the sum of the step's shifted supervised token losses, divided by that adapter's supervised-token count for the step. When the step is split into micro-batches, the contributions accumulate to the same gradient as the full batch. Denominators are never shared between users.
- **Update.** After accumulation and any unscaling, each adapter is clipped at norm 1.0, then takes one AdamW update: betas (0.9, 0.999), eps 1e-8, weight decay 0.01, constant learning rate, no warmup. The AdamW is fused but still per adapter.

### Export, delivery and recovery

- **Export and publication.** A finished adapter is exported as a PEFT tar holding exactly `adapter_config.json` and `adapter_model.safetensors` as regular root files. The coordinator checks the tar and publishes it atomically before reporting `done`.
- **Recovery.** The coordinator watches heartbeats and worker exits. A lost worker is replaced within a bounded budget, and its uncommitted jobs restart from their original inputs.

### Startup

`run.sh` builds a Python overlay that keeps the image's Torch/CUDA build and installs the pinned dependency constraints. It downloads the pinned model revision `c1899de2…` and starts the service. After readiness the service runs offline (`HF_HUB_OFFLINE=1`) and reads no harness files.

## Hypothesis table

Results come from paired T4 experiments or from official open-seed subsets and full runs, as stated in each row. Rejected and inconclusive hypotheses are kept.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Shared mixed-adapter batches raise throughput over sequential adapters. | Synthetic six-job workload, mixed vs sequential, resident base on both GPUs. | Useful tokens/s +18.1% and +18.7%. Forward/backward pairs per trial: 36 vs 59. | Confirmed on the synthetic workload. |
| 2 | Projecting only supervised positions cuts LM-head/CE cost. | Paired full vs selected head at 1,024 padded tokens, both T4s. | Reserved VRAM 6.389 → 4.131 GiB. Throughput +4.15–8.87%. Max matched-layout gradient error 0.168%. | Confirmed. |
| 3 | Raising the padded-token cap reduces fragmentation. | Caps of 1,024–4,096 tokens on short, medium and r64 mixtures. | At 2,048, medium passes went 9 → 5. At 4,096, heavy jobs peaked at 10.99 GiB and throughput was 17–19% lower than at 1,024. | Confirmed at 2,048; rejected at 4,096. |
| 4 | Sorting rows by length within a step always helps. | Paired length sort with 2–4 contexts. | With 4 contexts, throughput +6.2–7.7%. With 2 contexts it was slightly slower. | Rejected as a universal speedup. |
| 5 | Fused AdamW reduces optimizer overhead. | Paired eager vs fused updates at 2,048 tokens. | Optimizer + export 0.458–0.513 s → 0.227–0.228 s. Throughput +3.1–6.9%. | Confirmed. |
| 6 | Causal right-padded SDPA with repeated KV heads helps on T4. | Paired mixed-length and short jobs per T4, fixed layout, PEFT reload. | Mixed throughput +31.3–40.3%. Peak reserved 11.16 → 7.16 GiB. Short throughput +0.6–1.9%. | Confirmed. |
| 7 | A padding bound by itself improves throughput. | Same work with and without the bound, without causal SDPA. | Padding 4,437 → 1,570 tokens, throughput −0.65 to −1.34%. Combined with SDPA: +3.5–6.3%. | Rejected alone; kept in combination. |
| 8 | Better scheduling alone can reach 1.20. | Upper bound recomputed from Phase 4 makespans with every job in SLA. | Upper bound 1.0233. | Rejected. |
| 9 | Routing and LoRA operations are a material GPU cost. | Two-device CUPTI profile on real Qwen3 fixtures. | 29.3–48.4% of linked accelerator time. | Confirmed in the profiled fixtures. |
| 10 | Batching same-rank LoRA matrices speeds routing. | Same workloads, order reversed on the second T4. | Three r16 adapters: 850/885 → 1,198/1,188 useful tokens/s. CUDA events 25,011 → 18,955. | Confirmed. |
| 11 | Joint unscale or relaxed CUDA determinism helps. | Paired single-factor tests on split routing. | Strict 935/946 tok/s, foreach 893/929, relaxed 980/922. | Rejected (no consistent gain). |
| 12 | Queue delay, not compute, dominates Burst misses. | Official drive log joined to service telemetry. | 12 of 18 late batch jobs were still unassigned at their deadline. Median queue 358 s. | Confirmed. |
| 13 | Contiguous routing for large compatible groups helps. | Paired fixtures and fixed-layout parity, both T4s. | Homogeneous throughput +12.3–26.1%. Gradient error ≤0.80%. Short/mixed effect not significant. | Confirmed for homogeneous groups. |
| 14 | FP16 LoRA GEMMs (FP32 master state) improve throughput. | A-only and A+B FP16 vs FP32 on both T4s. | Peak reserved −1.24 to −1.29 GiB. Short throughput −2.1 to −8.6%. | Rejected. |
| 15 | Four short resident contexts beat three. | Fixed six-job queue at capacity 2, 3 and 4. | Throughput +6.2–12.1%, passes 12 → 10, peak allocated 3.29 → 3.77 GiB. | Confirmed with a short-job guard. |
| 16 | Cost-aware admission improves both tiers. | Two paired HTTP runs per policy, same arrivals. | Worst fast latency −2.8 to −8.5%. Worst batch latency +7.4 to +12.3%. Makespan −3.2% / +1.0%. | Rejected. |
| 17 | Fusing scale and FP32 residual add speeds LoRA. | Per-device paired short, homogeneous and mixed trials. | CUDA events 18,955 → 18,367. Homogeneous throughput −3.2 to −5.8%. | Rejected. |
| 18 | Joining residuals of shared targets helps short heterogeneous batches. | Paired T4 test, fixed layouts. | Short throughput +6.9–9.8%, mixed +1.1–3.7%. Checked gradients exact. | Confirmed. |
| 19 | Physical row-prefix look-ahead reduces passes. | Paired short/medium/long workloads, both T4s. | Pass counts unchanged (8, 12, 7). Medium throughput +3.9–4.0%. | Rejected. |
| 20 | Gradual backlog admission improves Burst. | Official Burst subset, open seed. | Batch in SLA 32/50 → 39/50. Subset ratio 1.150 → 1.382. | Confirmed on the subset; enabled. |
| 21 | Fast-width guard and fast-rows-first reduce fast latency safely. | Official Hetero/Tiny subset, plus cross-layout numerical checks. | Hetero ratio 0.884 → 0.982, Tiny 1.089 → 1.151. Cross-layout raw-gradient error up to 34.6%. | Rejected for release (numerical check failed). |
| 22 | Per-worker fast reserve plus the above reaches 1.20. | Two full unchanged official stand runs, `583dae3` and `7d8ee04` (the results above). | 1.174 and 1.119. | Rejected at 1.20. |
| 23 | Ordering waiting fast jobs by deadline slack helps both tiers. | Paired official Hetero/Burst subsets on T4. | Hetero ratio 0.996 → 1.027. Burst 1.391 → 1.269. | Rejected. |
| 24 | Prioritizing fast logical steps with bounded batch aging helps. | Paired official Hetero/Burst subsets on T4. | Hetero 0.937 → 0.946, Burst 1.242 → 1.317. The same default ranged 1.242–1.391 (Burst) between runs. | Inconclusive (within run-to-run spread); disabled. |
| 25 | Burst POST latency comes from synchronous tokenization. | Burst subset with in-handler timing. | Tokenization was 98.6% of summed POST time (32.8 of 33.3 s), about 3.5 ms per example. | Confirmed. |
| 26 | Four parallel tokenizers recover Burst SLA. | Same Burst pair; the only change was `--prepare-workers=4`. | POST p95 1.149 → 0.703 s. In SLA 42 → 42, ratio 1.252 → 1.258. Late jobs queued 270–431 s vs 4–31 s for acknowledgment. | Rejected (Burst is bound by the GPU queue). |
| 27 | Missing worker Stop acknowledgments come from the wrapper's process-group SIGTERM. | Local process-group test reproducing the wrapper's SIGTERM-then-SIGKILL, with a negative control. | Locally: without the fix, workers exit −15 with no acknowledgment; with it, both acknowledge and exit 0 in under 5 s. On T4 in this full run: both workers acknowledged Stop and exited 0, and GPU memory on both devices returned to 0 before the quality phase. | Confirmed. |

## Known limitations

- The open-seed score of 1.119 is below the 1.20 threshold. The Hetero ratio (0.952) and Steady ratio (1.081) are the weakest. Hetero missed 2 of 30 jobs and Steady 1 of 40.
- Burst is limited by GPU queue capacity. Late batch jobs wait 270–431 s before training. Admission-side optimizations (#25–26) do not change this.
- Run-to-run spread on the open seed is large: Burst ratio 1.242–1.391, Hetero 0.937–1.013 in paired subsets. The two full runs of the same scheduling configuration scored 1.174 and 1.119. Single-run differences smaller than that are not evidence.
- Shared mixed-layout batches change floating-point reduction order compared with sequential training. Matched-layout gradient checks stayed within the registered tolerances, and the official quality gate passed in every scenario.

## Reproduction

The attached notebook embeds a pinned source snapshot of commit `7d8ee04`: 19 files with per-file SHA-256 manifest checks. It runs on GPU T4 ×2 with Internet on and the official kit attached as input. It verifies the 11 kit files against pinned checksums, unpacks the solution to `/kaggle/working/solution` and runs the unchanged official stand wrapper on the open seed, writing `/kaggle/working/stand-out`. Both folders are kept in the notebook output. The saved version keeps the outputs of a top-to-bottom Run All in a fresh GPU session. Running all cells again reproduces the run.

## Third-party code and licences

| Component | Version | Licence | Use |
|---|---|---|---|
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | revision `c1899de2` | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE) | Frozen base model, downloaded by `run.sh` |
| [Soup CLI](https://pypi.org/project/soup-cli/0.78.0/) | 0.78.0 | Apache 2.0 | Alpaca formatting and loss-mask helpers |
| [PyTorch](https://pypi.org/project/torch/2.11.0/) | 2.11.0 (image build cu130) | BSD-3-Clause | Training runtime |
| [Transformers](https://pypi.org/project/transformers/5.16.1/) | 5.16.1 | Apache 2.0 | Qwen3 model and tokenizer |
| [PEFT](https://github.com/huggingface/peft/releases/tag/v0.22.0) | 0.22.0 | Apache 2.0 | Adapter config/export format, reference oracle |
| [Accelerate](https://pypi.org/project/accelerate/1.16.0/) | 1.16.0 | Apache 2.0 | PEFT dependency |
| [safetensors](https://github.com/huggingface/safetensors) | 0.8.0 | Apache 2.0 | Adapter weight format |
| [tokenizers](https://pypi.org/project/tokenizers/0.23.1/), [huggingface-hub](https://pypi.org/project/huggingface-hub/1.31.0/) | 0.23.1, 1.31.0 | Apache 2.0 | Tokenization, pinned model download |
| [FastAPI](https://pypi.org/project/fastapi/0.165.0/), [Pydantic](https://pypi.org/project/pydantic/2.13.4/) | 0.165.0, 2.13.4 | MIT | HTTP API and validation |
| [Uvicorn](https://pypi.org/project/uvicorn/0.55.0/), [Click](https://pypi.org/project/click/8.4.2/) | 0.55.0, 8.4.2 | BSD-3-Clause | HTTP server, CLI |
| [Official harness kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data) | competition input | Apache 2.0 (listing) | Attached input, used only by the notebook's harness run |

Other transitive packages are pinned in `scripts/kaggle-constraints.txt` inside the solution. Prior art, cited for ideas only and with no code used: [Punica](https://arxiv.org/abs/2310.18547), [S-LoRA](https://arxiv.org/abs/2311.03285), [mLoRA](https://www.vldb.org/pvldb/vol18/p1948-tang.pdf) and [tLoRA](https://arxiv.org/abs/2602.07263). Our code is released under Apache 2.0.

## Development process

<!-- Participant: complete according to the organizer's answer on generative coding assistance. -->
