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

The first column checks implementation parity at fixed physical shapes. The second allows for different FP16 reduction orders. Phase 1's shape change produced 0.002666 loss delta, 0.8984% relative clipped-gradient error, 11.03% relative parameter-update error, a maximum coordinate update delta around 0.00039993 and an AdamW formula error at most `7.28e-11`. Its original elementwise assertion remains a failure. The synthetic bounds above apply only to these experiments. The original mathematical requirement and official quality gate remain separate. [Phase 1 verification](PHASE1_VERIFICATION.md)

Ownership checks require zero cross-adapter gradients and no optimizer updates on absent adapters. Replacing a neighbor's tokens within the same physical layout requires bitwise equality for the unchanged adapter. An intervention that changes padding shape uses the synthetic held-out delta limit of 0.03. Use stage A for one-adapter routing parity, B for shared mixed training, and C for isolation after B passes. D and E use real HTTP on two GPUs and the same workload in both modes. An unsuccessful check preserves measured values and its traceback.

The phase uses two live contexts per worker and starts with a 1,024-padded-token ceiling, the Phase 2 physical ceiling. The worker also preserves each job's Phase 2 micro-batch size as a per-job upper bound. Observed peaks are specific to the fixtures. Training handles pre-update OOM by clearing all affected uncommitted gradients before replay, reducing batch capacity, and giving a one-row OOM a fresh exclusive retry. Each adapter can lower its own loss scale only after discarding its partial gradients.

## Local correctness

On macOS, 40 tests passed and two optional CUDA tests were skipped. Dependency, lock and shell checks passed. The suite covers interleaved rows, frozen base tensors, zero cross-adapter gradients, inactive parameters, separate clipping and AdamW moments, three active ranks, asynchronous logical-step commits and worker refill. The tests inject overflow and OOM after partial backward, verify exactly-once step commits after replay, and stop a worker with two active jobs to verify both are recovered with fresh attempt IDs. The FP64 projection test checks the analytical derivative and FP32 adapter parameters. The tiny FP32 Qwen probe used the pinned tokenizer and returned exact matched PEFT gradients, weights, moments and held-out loss. Its mixed raw-gradient relative L2 maximum was `2.362e-7` and the maximum weight difference was `7.451e-9`. [CPU measurements](../benchmarks/phase3-cpu.json)

## Original T4 verification

The first private run, source `7b45857d6e48360b3e7dbd85a2c26c531f0d57c4`, used two Tesla T4s with 15,360 MiB each and driver 580.178.04. The clean assets setup took 34.032 s. Python 3.13.16, PyTorch `2.11.0+cu130`, PEFT 0.22.0, Transformers 5.16.1 and Soup 0.78.0 were preserved in the protected overlay.

Stage A passed with zero loss, gradient, AdamW, weight and synthetic held-out deltas across three updates. Its freshly reloaded r8 adapter had the expected weights. Stage B then executed three physical forward/backward pairs with A and B present in every pair. Physical batch sizes were 5, 5 and 2. A had raw relative gradient error 0.999%, and B had 0.767% and 0.835% in its first two updates. B's final remainder reached 16.103% raw and 16.103% clipped relative gradient error, above the registered 5% limit. B's maximum weight error was 0.000901, maximum relative moment error 7.05%, and held-out absolute loss delta 0.000186. The stage failed and this run skipped HTTP. The operator interval from Run All to Stop was 275.961 s, and the draft was verified off. [GPU evidence](../benchmarks/phase3-kaggle.json)

## Fixed-checkpoint follow-up

Source `910d0e2c5c4bda6bc0001b0f6856c2ed2a2e2819` reproduced both 16.1% failures. For B's final logical step, the probe compared two checkpoints and two physical layouts.

| Controlled comparison | Relative raw-gradient L2 |
|---|---:|
| Custom solo and PEFT at the original solo shape | 0 |
| Add a padded row with its adapter disabled, same B weights | 10.098% |
| Enable the neighbor's adapter, same weights and padded layout | 0 |
| Substitute the weights from earlier shared updates, same solo layout | 11.071% |

The derivative of B's loss with respect to A's parameters had zero nonzero coordinates. Substituting garbage tokens at the same padded shape preserved A's weights bitwise and produced zero per-step loss delta. Changing B's seed and lengths shifted A's held-out loss by 0.005570. The held-out synthetic canary improved from 7.264 on the frozen base to 5.338 after A trained. B's canary loss changed by 0.003573 relative to its sequential control. The original failures are separate from the passed diagnostic assertions.

The additional SDPA control used the same seed, data, objectives and thresholds at source `0272ca409b27229b731ed536eb004c89f29e6fb5`. It forced PyTorch math SDPA for both comparators. The 57.711 s check still failed: B reached 8.570% raw and 8.576% clipped relative gradient error, with maximum absolute weight delta 0.001006, maximum moment relative L2 3.76%, and held-out absolute loss delta 0.001369. Kernel selection alone did not resolve the failure. The normal service retains the approved strict CUDA settings. [PyTorch SDPA kernel selection](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.sdpa_kernel.html)

## Dual-T4 HTTP and throughput

The follow-up used the same pinned checkpoint (`c1899de289a04d12100db370d81485cdf75e47ca`), jobs, seeds and strict FP16 settings for both modes. Each mode trained six jobs and committed all 55 expected optimizer updates per trial. The first trial ran after worker readiness. The second reused the same workers and models. Both covered heterogeneous q/v, attention and all-linear jobs. The rank-64, all-linear job trained eight 685–692-token rows in four logical steps. The starting padded-token cap put these long rows in exclusive physical passes for this workload.

| Both T4s | Makespan, first / repeat (s) | Jobs/GPU-hour | Useful tok/s | Padded tok/s | Status p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Shared worker | 25.220 / 24.439 | 428.2 / 441.9 | 687.5 / 709.4 | 772.0 / 796.7 | 3.58 / 4.00 |
| Sequential worker | 29.788 / 29.020 | 362.6 / 372.2 | 582.0 / 597.4 | 638.0 / 654.9 | 3.64 / 3.96 |

The HTTP workload had 17,338 useful input tokens per trial. Shared work completed 36 physical forwards/backwards per trial, compared with 59 sequential pairs. Of the 36, 23 carried both adapters, with 8 on GPU 0 and 15 on GPU 1, and 1–7 total rows per physical batch. Each mixed trace recorded one forward call and one backward call. Mixed GPU work overlapped for 2.994 s in the first trial and 2.498 s in the repeat. The first/repeat sums across workers were 7.666/6.611 s for shared forward, 8.887/8.858 s for shared backward, and 2.811/2.655 s for shared optimizer plus export. The sequential timers were 9.561/8.356 s forward, 10.641/10.311 s backward and 2.237/1.949 s optimizer. The shared last timer includes export.

Shared training peaked at 5.868/7.547 GiB allocated/reserved on GPU 0 and 3.258/4.004 GiB on GPU 1. Sequential training peaked at 2.682/3.117 GiB on GPU 0 and 5.882/7.246 GiB on GPU 1. The rank-64 job landed on different GPUs in the two modes. All attempts recorded zero training OOM or overflow retries. These peaks cover two live adapters per GPU and this workload only.

All 24 archives were delivered, opened with standard `PeftModel.from_pretrained`, and produced finite held-out losses. The largest paired absolute loss delta was 0.001588. The largest absolute post-training weight difference on this HTTP workload was 0.001559. The three-step stage B parameter bound was applied in stage B. Both HTTP modes checked authorization and archive readiness. From cached assets the shared service became ready in 25.079 s, and sequential took 25.173 s. The clean asset step took 33.562 s separately, including 5.369 s to plan the overlay, 21.279 s to install it and 3.619 s to acquire the model. The overlay preserved Torch and CUDA, and PEFT disabled the incompatible preinstalled torchao 0.10.0 integration. The default training path uses no quantization. Each worker loaded one base. Every Stop was acknowledged, all four worker exits had code 0, both servers and their worker PIDs disappeared, and both devices returned to 0 MiB in `nvidia-smi`. The complete HTTP cell took 190.846 s including repeated trials and reload.

The 18.1–18.7% increase in useful tokens/s is a paired synthetic result. The modes ran in the same order in one Kaggle runtime. Official quality, deadlines, hidden-seed behavior and score still need the unchanged official stand.

## Saved evidence and readiness

The private Kaggle notebook has three verified Quick Save versions. Version 1 preserves the initial parity failure. Version 2 has the fixed-checkpoint diagnosis and both HTTP modes. Version 3 isolates the math SDPA failure. The source ZIP hashes, per-file manifests, evidence ZIP checksums, measurements and local artifact paths are in the benchmark JSON. Raw logs and tracebacks are under `.local/phase3/attempt-1/`, `.local/phase3/attempt-2/` and `.local/phase3/attempt-3/` in this checkout. The 11 local official kit files match the original ZIP. [Private notebook and version history](https://www.kaggle.com/code/dnaiyarbbb/notebooke4207c561b?scriptVersionId=376650561) · [GPU evidence index](../benchmarks/phase3-kaggle.json)

Kaggle displayed 27 hours remaining initially. The three Run All to Stop intervals were 275.961 s, 603.612 s and 189.717 s, totaling about 17 min 49 s of operator-observed time. Exact billed time was unavailable. Each draft was stopped after evidence download. The final notebook showed **Draft Session off** and **0 Active Events**.

**Phase 4 readiness: hold for review.** Shared forward/backward on both T4s, fixed-layout gradient isolation, independent AdamW updates and HTTP delivery are verified on the reported fixtures. The registered 5% gradient bound for different layouts failed twice in the default CUDA path and again with forced math SDPA. The fixed-checkpoint tests isolate a shape-dependent effect and eliminate adapter cross-gradients on the tested layouts. The precise FP16 operation responsible remains unverified. Three or more simultaneous contexts passed on CPU only. T4 admission stayed at two, and the official stand was left for a later phase.

## Reproduction

Build an exact committed snapshot with `uv run --locked python -m scripts.make_phase3_notebook --commit HEAD`. Import `.local/phase3/soup-phase3.ipynb` into a separate private Kaggle notebook. Enable T4 ×2 and Internet and run the cells in order. Download the most recent evidence ZIP and earlier failures. The setup cell starts from a fresh cache and records protected installs and hardware. Evidence is written after each stage. The HTTP comparisons use the same prepared checkpoint and dependency overlay, with fresh processes for each mode and a second synthetic trial through the existing workers.

Use `--followup` for the fixed-checkpoint diagnostic and HTTP comparison, or `--math-control` for the separate attention-backend probe.

Phase 3.1 locates the first observed FP16 divergence at a frozen projection, verifies three and four simultaneous adapters on one T4 and obtains an official open-seed score of 0.5331 with all correctness gates passing. The original 5% different-layout failure remains recorded. The measurements above remain tied to the original Phase 3 runs. [Phase 3.1 numerical diagnosis](PHASE3_NUMERICAL_DIAGNOSIS.md) · [Official open baseline](../benchmarks/official-open-baseline.json)
