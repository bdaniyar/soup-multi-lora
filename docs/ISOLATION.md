# Tenant isolation and delivery

## API boundary

Generate a random server ID for each accepted POST and an independent bearer with at least 256 random bits from `secrets.token_urlsafe(32)`. Treat client IDs as opaque input and accept valid repeats. Keep a token digest per server ID, compare fixed-length digests using constant-time comparison, keep plaintext out of logs and stats, and apply the same uniform 404 body for missing, malformed, incorrect, cross-job or unknown authorization. Check authorization before reporting status or existence. Scope the lookup to an immutable server-owned job key. Valid token for an unfinished archive yields 409; avoid returning raw training failures or paths to the client.

## Training ownership invariants

Each accepted job owns examples, prepared IDs and masks, seeded RNG, step cursor, optimizer state and adapter A/B arrays. It initializes and trains afresh even when payloads, seeds and client IDs repeat. Share the read-only frozen weights and compiled operators only. Do not share representations, token caches containing user text, parameter views, gradients, optimizer moments or user-specific checkpoints. Each row maps to an immutable job ID and each group indexes the exact adapter and targeted projection. Shape/rank metadata is safe for scheduling. No routing derived from dataset strings, benchmark identifiers, seed patterns or request order.

Standard padded batching separates attention by row. If later packing, block attention across every segment, reset position IDs and ignore boundary next-token labels. Adapter routing is per segment at every targeted layer. Keep denominators, clipping, AdamW step counters and updates per adapter. Freeze and inspect the base hash. Use separate per-job random generators and seed derivation from that job's provided seed, without globals. Rollback or restart must preserve committed cursor semantics and must not mutate a neighbor. See [Training](TRAINING_SEMANTICS.md).

## Archive and offline boundary

Use a private staging directory keyed by the server-generated ID. Build tar members explicitly from a fixed allowlist of regular files, named exactly `adapter_config.json` and `adapter_model.safetensors` at the root. Reject symlinks, devices, duplicate names, absolute paths, `..`, directory records and any extra member. Do not concatenate raw client data into path names or shell arguments. Let the service registry map ID to the canonical immutable archive path under its own artifact directory. Validate file count/content and publish by atomic rename before `done`. Stream the completed archive without blocking the API; check authorization each time.

Keep harness kit and outputs outside the service working directory and config. Service code consumes only job payloads, its vetted local model/tokenizer, and its own telemetry/storage. The harness alone holds the validation and canary plan. Finish all package/model fetches before readiness, use local-only model loads and offline environment switches, disable telemetry, and test that training/downloads work with external egress denied and the harness path inaccessible. Do not pass secrets or harness paths to workers. Loopback serving remains required.

## Test plan

| Scope | Checks |
|---|---|
| Unit | Constant response contract for missing/invalid/foreign tokens and unknown IDs, generated ID/token freshness, archive content type and two-member allowlist, malicious path strings and symlinks, no token/payload log retention, no registry read-before-auth disclosure. |
| Integration with a fake worker | Submit the same client ID twice and receive separate IDs/tokens. Both jobs run freshly. Poll both routes throughout queued, running, done and failure. Attempt cross-token requests on status and archive before and after export. Inject export failure/partial files, and prove single rename occurs before terminal status. Check late job delivery and post-readiness operation without harness access. |
| CPU/autograd | Compare one job's outputs/grads/AdamW state in isolation and in a mixed batch. Perturb neighbor text, length, rank and LR. Assert invariant labels, no shared tensor storages, same step count and expected approximate parity. Test padding, attention, last-token labels, clipping, fresh repeated jobs and restart. |
| GPU synthetic and real-model | Rerun equivalent mixed/solo steps on both T4s in FP16 with FP32 CE and adapter state. Inject a distinctive synthetic canary in one job and perturb another job's data. Compare independent adapter losses and state to the solo run; inspect GPU residency, finite grads and export round-trip. Run the stock canary/garbage/quality evaluation externally in Phase 5. |
| Manual audit | Check startup/service code uses no harness references or external I/O after readiness. Review retained archives, logs and release bundle. Verify no sample inputs, tokens, judge-only data or model weights reach Git or the embedded source snapshot. |

Official gate values and scope are in [Requirements](REQUIREMENTS.md) and [Harness analysis](HARNESS_ANALYSIS.md). The open checks are QA tools. Production must use the same path for any valid job.
