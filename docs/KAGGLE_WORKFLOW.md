# Kaggle reproducibility and submission

The participant's updated submission deadline is **2026-12-05 at 21:00 Almaty time (UTC+5)**. The latest notebook version saved before the deadline is evaluated. Keep the development repository private. The rules permit code in the notebook itself or a GitHub checkout at a pinned commit. Use source embedded in the final notebook to remove personal credential dependencies. The jury reuses the notebook's saved `/kaggle/working/solution` in a fresh two-T4 environment. [Competition overview](https://www.kaggle.com/competitions/soup-backend-multi-lora/overview), [rules](https://www.kaggle.com/competitions/soup-backend-multi-lora/rules)

## Reproducible notebook plan

1. Enable **GPU T4 ×2** and internet. Attach the official harness kit shown in the competition Data tab as notebook input. Resolve its directory from the attached dataset and verify the expected 11-file manifest and optional pinned file hashes. The open ZIP hash is a provenance record for the local archive. Kaggle's mounted files can be verified by payload checksum instead. Keep the mount read-only and pass its paths only to stand commands. Print Python, platform, dependency, device and CUDA metadata. [Official kit](https://www.kaggle.com/competitions/soup-backend-multi-lora/data)
2. Build a readable tracked-source snapshot from the selected commit, with the commit SHA, per-file SHA-256, dependency locks and LICENSE/notice files. Keep `run.sh`, runtime code and pinned config in that snapshot. Exclude Git metadata, local rules, harness, caches, datasets, weights, secrets and prior run outputs. Materialize into `/kaggle/working/solution` using an idempotent safe path/file manifest, verify its hashes afterward, and make the snapshot reviewable in the notebook. No setup actions by the reader. A pinned clone is fine for private development with a repo-scoped read-only secret obtained at runtime. Do not put it in cell source, command arguments/clone URLs, prints or logs, and do not assume the jury inherits a personal secret.
3. Build separate resolved dependencies for the intended Kaggle interpreter, preserving the image Torch/CUDA build. Lock exact versions and hashes, confirm `pip check` and the actual `python` called by the stand. The saved `run.sh` must be self-sufficient for the jury on a clean machine within 300 s, including package/model fetch, two-worker boot and warmup. Resolve one pinned released model revision, start the service from local assets, and expose readiness only when workers are healthy. After readiness the service performs no external fetches and has no harness-data access. Record cold timing rather than relying on a warmed notebook cache to prove startup. [Environment and probe](ENVIRONMENT.md)
4. Use `bash "$HARNESS_DIR/run_stand.sh" /kaggle/working/solution /kaggle/working/stand-out` with the official open reference. Save kit, Git and environment provenance separately in a small report. Leave `stand-out` intact in the notebook outputs. Verify `ready.txt`, `drive/drive.json`, `drive/quality.json`, `iso/isolation.json`, `drive/score.json`, and `score.md`. The wrapper can continue after a processing failure; assert every expected file, four scenarios, valid archives, full delivery including all isolation jobs, and pass flags. A threshold miss must be reported as such. [Harness analysis](HARNESS_ANALYSIS.md)
5. Monitor storage before running. Retain official stand output and the runnable solution directory. Use other scratch space for retrievable service archives during the run. Keep small sanitized summaries, config, experiment results and manifests trackable under `benchmarks/`. Avoid committing adapters or raw job logs. Plan enough account quota and runtime for a clean Save & Run All, a failed run, and a rerun. [Kaggle notebook environment](https://www.kaggle.com/docs/notebooks)
6. Use **Save & Run All** for the final submission notebook in a clean environment and inspect the saved solution and stand output. Submit **one Writeup** with that notebook attached. Include service behavior, actual configuration and measurements, the hypothesis table with numeric results and supported/rejected conclusions, all links/licenses for third-party code, and known limitations. Verify the correct notebook version is visible to reviewers before the deadline.

**Submission readiness, checked 2026-12-05 16:30 Almaty.**

- **The scored v11 run is not the latest version.** The 1.174 run is [version 11](https://www.kaggle.com/code/dnaiyarbbb/phase43-prioritize-steps-pair-v13?scriptVersionId=378256229) of `dnaiyarbbb/phase43-prioritize-steps-pair-v13`, and it is COMPLETE.
  - Its outputs hold `solution/` and `stand-out/`. Its `score.md` and `score.json` match the verified evidence archive byte for byte.
  - Its saved code embeds the 19-file `583dae3` bundle `6d9dde6c…`, including `LICENSE`.
  - The kernel's latest saved version is 13, a paired Hetero/Burst diagnostic. Its `solution/` is `2d36206` and it has no `/kaggle/working/stand-out`.
- **The jury evaluates the latest version** (brief §5.2). Attaching this kernel therefore submits version 13, not version 11.
- **No supported way to pin version 11.** CLI 2.2.5 and its `kagglesdk` cannot pin an older version, and `kernels push` always creates and runs a new one. Visibility can be changed only in the Kaggle UI, and that does not change which version is evaluated.
- **Usable alternatives.** A kernel whose latest version is a complete official run can be attached as it is:
  - The existing one is `dnaiyarbbb/notebookb2e9336ce9` (Phase 4.1, 1.039, all gates).
  - `phase43-full-official-v15` will be another once its queued run completes.
- **Writeup draft.** The draft is [WRITEUP_DRAFT.md](WRITEUP_DRAFT.md). Its results section must match the notebook that is finally attached.

**Update, 2026-12-05 19:34 Almaty.** The batch queue did not start v15 in 5 hours, so the last full run used an interactive draft instead.

- **Run.** The v16 notebook (`7d8ee04`) ran once with Run All in `dnaiyarbbb/notebook504ee3b1e2` on T4 ×2. It scored 1.119 with all gates and both worker Stop acknowledgments.
- **Saved version with output.** **Save Version → Quick Save → Advanced Settings → Save Output → Save output for this version when creating a Quick Save** created version 1 (scriptVersionId 378532359). That version is COMPLETE and keeps `/kaggle/working`, including `solution/` and `stand-out/`. A Quick Save with the default *Never save output* keeps no files.
- **Writeup.** With the participant's approval, the submitted Writeup now attaches this notebook, uses [WRITEUP_V16_DRAFT.md](WRITEUP_V16_DRAFT.md) and reports 1.119.
- **Deviation.** This is not a Save & Run All batch commit. The saved outputs come from one top-to-bottom Run All in a fresh session.

## Interactive experiments through Kaggle Jupyter Server

The participant's latest workflow uses the authenticated official CLI first for private development uploads, configuration, execution, monitoring and downloads. A private interactive draft with the supported Jupyter Server connection is the fallback when CLI execution is unavailable or saved-run queues stall. With Jupyter, the local `.ipynb` stays in the workspace while its cells execute on Kaggle. Reserve **Save & Run All** for the final submission notebook. Reassess a queued development run after 10 minutes. Before starting a replacement, confirm that the queued version has not begun and that Kaggle reports its cancellation. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [VS Code remote kernels](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management#_existing-jupyter-server)

The participant's standing authorization covers routine development actions in their authenticated Chrome session. After verifying notebook source and flags, use **Add Input → Competition Datasets** and search **Soup Backend: multi-LoRA**, or use the [competition page](https://www.kaggle.com/competitions/soup-backend-multi-lora), then attach the official dataset. In notebook Settings choose **GPU T4 ×2** and turn **Internet** on. Before training, verify the kit is mounted under `/kaggle/input` and its required files match the pinned checksums. Start one interactive session per experiment, run the prepared stages once, and retrieve evidence before stopping. Keep **Save & Run All** for the final evaluation.

Do not request manual help for routine input attachment, GPU/Internet configuration, execution, monitoring or archive retrieval while authorized browser controls work. If Chrome's browser host or native window controls fail, attempt the supported Jupyter Server route once. If neither route is available, stop browser troubleshooting and continue with local regression checks and the next targeted notebook preparation; record the blocker and do not claim a GPU result. Never inspect cookies, credentials or unrelated account content.

The Phase 4.1 connection check ran in a separate CPU draft while the saved T4 ×2 stand was running. The local VS Code notebook used Jupyter extension 2025.9.1 and Kaggle's remote Python 3.13.18 on x86_64. A cell confirmed the official kit mount and wrote a small ZIP under `/kaggle/working`. A second cell read the same bytes through Jupyter output. The ZIP passed its CRC check and the local SHA-256 matched the remote digest `95cffa083abb21d9ab16024f7580598707593063b412569ddd5ddf1318ac9d0d`. It is preserved at `.local/phase41/jupyter-smoke/soup-jupyter-smoke.zip`. The CPU draft showed **Draft Session off** after the check. Use the file browser for larger experiment ZIPs. GPU execution through the VS Code connection and direct download through Jupyter's `/tree` remain untested in this check.

Phase 4.2 verified GPU execution from VS Code on the supported Kaggle Jupyter Server. The local notebook ran the Steady/Burst subset on two T4s. A second CPU-only kernel on the same server read the shared output directory and `nvidia-smi`. The ZIP was downloaded via Kaggle Output and verified before stopping the draft. [Phase 4.2 evidence](PHASE42_OPTIMIZATION.md#targeted-official-steady-and-burst-over-kaggle-jupyter)

## Official Kaggle CLI development runs

Use the official [`kaggle` CLI](https://github.com/Kaggle/kaggle-cli) as an alternative execution and evidence-retrieval route when its supported authentication is available. Its [kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) can upload and run a private notebook, report status, show logs, and download output. The [kernel metadata reference](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) documents the fields below. Keep Chrome/Jupyter as an available interactive route; never start a CLI push while the same notebook already has a running or queued version.

Install the CLI in an isolated Python 3.13 `uv` tool environment, then invoke that installed executable directly:

```bash
uv tool install --upgrade --python 3.13 --with six kaggle
~/.local/bin/kaggle --version
```

The `six` extra is included because the tested CLI package installation omitted that runtime dependency in this environment. Do not use `uv tool run kaggle` here: it may resolve a separate temporary environment instead of the installed Python 3.13 tool. The tested CLI version was 2.2.5. Never print an access token, environment value, credential file, authenticated URL, or request header. Check authentication using a harmless authenticated command such as `~/.local/bin/kaggle kernels list --mine --page-size 5`. If it reports that authentication is required, the participant must run `~/.local/bin/kaggle auth login` and complete Kaggle's OAuth flow; do not initiate login or ask for a token on their behalf.

Before upload, query the existing kernel and check its status. Use its exact `<username>/<kernel-slug>` ID when updating an existing private notebook. If its status is running or queued, monitor that run and do not push another version. `kernels push` uploads and starts execution by default, so one push is one run. Keep each source notebook and metadata in its own directory. If two experiments target the same kernel ID, push the second only after the first run is terminal and its evidence is retrieved and verified.

The metadata file must name the actual account and kernel slug, its current title, and the exact notebook filename. Kaggle links titles and slugs; preserve both for an existing kernel unless intentionally renaming it. For the Phase 4.3 diagnostics, both prepared notebooks update the already imported private kernel `dnaiyarbbb/notebookcbbadef08a`, whose current title is also `notebookcbbadef08a`; their source files and experiment flags are different, so run them sequentially:

```json
{
  "id": "<username>/<existing-kernel-slug>",
  "title": "notebookcbbadef08a",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "competition_sources": ["soup-backend-multi-lora"],
  "code_file": "<notebook-filename>.ipynb"
}
```

The existing-kernel metadata uses the real ID `dnaiyarbbb/notebookcbbadef08a` and `code_file` matching the notebook in its directory. Phase 4.3 version 13 was pushed to that ID with the new title `phase43-prioritize-steps-pair-v13`. Kaggle renamed the kernel, so versions 11–13 are now under `dnaiyarbbb/phase43-prioritize-steps-pair-v13`, and the old slug returns 404. Use the new slug with an explicit version suffix for those versions. A later experiment that needs its own kernel should use a new `id` whose slug matches its title. Version 14 does this as `dnaiyarbbb/phase43-prepare-workers-burst-pair-v14`, version 1. That new kernel mounted the competition input at `/kaggle/input/competitions/soup-backend-multi-lora` rather than `/kaggle/input/soup-backend-multi-lora`. The runner searches `/kaggle/input` recursively for exactly one `run_stand.sh` whose 11 kit files match the pinned checksums, so no path is hard-coded. Still read the reported mount in each run's `harness.json`. The required competition attachment, accelerator, Internet, and private visibility are expressed in metadata; still verify their effective values and the mounted official kit in the notebook output before counting the run as valid. Push the Burst diagnostic first:

```bash
~/.local/bin/kaggle kernels status dnaiyarbbb/notebookcbbadef08a
~/.local/bin/kaggle kernels push -p .local/kaggle-cli/phase43-burst --accelerator NvidiaTeslaT4
~/.local/bin/kaggle kernels status dnaiyarbbb/notebookcbbadef08a
~/.local/bin/kaggle kernels logs dnaiyarbbb/notebookcbbadef08a
```

Poll `kernels status` and inspect logs until the version is terminal; avoid an unbounded log-follow and do not run a Chrome or Jupyter copy concurrently. Use an explicit version suffix for status, logs, pull and output once the push returns its version number. Download the small evidence archives first into a fresh `~/Downloads` subdirectory:

```bash
~/.local/bin/kaggle kernels output dnaiyarbbb/notebookcbbadef08a/1 \
  -p "$HOME/Downloads/phase43-burst-cli-v1" --file-pattern '(^|/)soup-.*\.zip$'
```

An unfiltered output download includes every exported adapter and can take much longer than retrieving the evidence ZIPs. The evidence archives already contain the logs, measurements and provenance required for review; retrieve other outputs separately when needed. Verify files, SHA-256, ZIP CRC, embedded candidate/source checksums, official kit mount and checksums, both GPU models, completed stages, failure logs, worker exit codes, Stop acknowledgments, orphan-process checks, and GPU-memory release. Use `uv run --locked python -m scripts.verify_stand_evidence <archive> --candidate <commit>` to compare the embedded source, runner and kit against Git and the local original kit. Paired A/B archives include `scripts/phase4_targeted.py` in their 21-file source bundle, and the verifier detects them from the recorded manifest. This command checks provenance; inspect API, delivery, quality and shutdown results separately. A saved version can also fail after its GPU stages if `/kaggle/working` fills up. Version 12 hit `ENOSPC` while papermill was saving the notebook, so check the free space before archiving multi-gigabyte adapter outputs. Preserve the original failed outputs too. Only after that verification may the sequential Hetero/Tiny diagnostic update the same kernel:

```bash
~/.local/bin/kaggle kernels status dnaiyarbbb/notebookcbbadef08a
~/.local/bin/kaggle kernels push -p .local/kaggle-cli/phase43-hetero-tiny --accelerator NvidiaTeslaT4
```

Repeat status, logs, output download and evidence verification in a separate `~/Downloads/phase43-hetero-tiny` directory. If CLI authentication is unavailable, do not push and do not infer that no interactive run is active; report the exact missing OAuth action and preserve the local prepared notebook. The CLI route does not relax correctness gates or replace the required final **Save & Run All**.

`kaggle quota --format json` reports the remaining accelerator quota without exposing credentials. CLI 2.2.5 has no kernel-session cancellation command. If a development version stays queued, reassess at 10 minutes; use the exact queued event's **Stop Session** action in Kaggle only when cancellation is needed, then require terminal cancellation through `kernels status` before any replacement. `CANCEL_ACKNOWLEDGED` was verified for Phase 4.3 version 2. Do not infer account-wide draft inactivity from a saved-version status: inspect Active Events if that distinction matters. The generated SDK contains `CancelKernelSession`, but for Phase 4.3 version 5 its request returned HTTP 403 and did not acknowledge cancellation; do not infer that it worked, guess another session ID, or delete a kernel to clear a queued run. If the UI is inaccessible, keep the single queued job, continue local work, and do not start a replacement until cancellation or completion is confirmed.

The official `kagglesdk` shipped with CLI 2.2.5 also exposes `ApiCreateKernelSessionRequest` and `create_kernel_session`. This fallback was exercised after Phase 4.3 version 4 was cancelled: an authenticated `KaggleApi.build_kaggle_client()` called `client.kernels.kernels_api_client.create_kernel_session` with the existing private notebook slug, Python notebook type, its current Kaggle docker image, `NvidiaTeslaT4`, and Internet enabled. Kaggle created one interactive T4 ×2 draft with the latest CLI-uploaded source and competition input. The source commit and bundle checksum were checked in the editor before Run All. Keep the returned operation name and numeric `kernelSessionId` available for follow-up; never print the complete operation response, connection URL or credentials. Creation is asynchronous and does not itself execute cells. Use the existing draft's supported Jupyter connection or editor for execution. Saved-version CLI status does not describe this separate interactive session.

## Local notebook import

Import workspace notebooks through Kaggle's native file picker. **Cmd+Shift+G** is unreliable here; do not use it and do not paste an absolute path.

1. Open the correct private Kaggle notebook.
2. Select **File → Import Notebook → Browse Files**.
3. In the macOS file picker, select **Documents** in the sidebar. Open these folders one at a time, waiting for each directory listing before opening the next: `code_materials` → `events` → `intern_tasks` → `soup_multilora` → `soup-multi-lora` → `.local` → the phase folder.
4. Select the notebook file and click **Open**. Complete the import in Kaggle.
5. Verify the notebook title, embedded source commit, scenario selection, and service flags against the prepared experiment before starting a session. Then check the required accelerator, Internet setting, and official kit input.

For the Phase 4.3 Burst diagnostic, the directory is `phase43` and the file is `soup-phase43-burst-backlog.ipynb`. If `.local` is not visible, press **Cmd+Shift+.** in the file picker to reveal hidden files and directories, then continue with individual folder clicks. For future phases, follow the same folder-by-folder navigation and change only the phase directory and notebook filename.

1. In a private development notebook, set the required GPU, Internet and competition input. Start one draft session. Open **Run → Kaggle Jupyter Server** and copy the **VS Code Compatible URL** directly into **Select Kernel → Select Another Kernel → Existing Jupyter Server** in the local notebook. Use the connection URL only in the client connection prompt. Keep it out of cells, chat, logs, shell arguments and Git.
2. Verify the kernel before training. From VS Code run `nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader` in a short Jupyter cell and confirm two Tesla T4s plus write access to `/kaggle/working`. Use a pinned development notebook and check its source manifest, model revision and attached kit. Run the chosen benchmark once.
3. Reuse the runtime and checked assets for sequential development probes when possible. Use independent source, scratch and output paths. For a complete official evaluation, keep the official wrapper, seed, reference, cold service readiness and fresh output directory. A reused development cache can support comparisons with documented warm assets.
4. Retrieve evidence from the running server before stopping the draft. Prefer the authenticated Jupyter Contents API. In a local terminal, run the snippet below and paste the **VS Code Compatible URL** into the hidden prompt. The server URL and its authentication token stay out of shell history, command arguments, source, and logs. Jupyter Server accepts `GET /api/contents/{path}?content=1&format=base64` and returns file content encoded as base64. Its optional `hash=1` response can also provide a remote digest. The snippet writes a CRC-checked ZIP atomically into `~/Downloads` and refuses to overwrite a different file with the same name. [Jupyter Server Contents API](https://jupyter-server.readthedocs.io/en/latest/developers/rest-api.html)

```bash
uv run --locked python - <<'PY'
import base64
import hashlib
import io
import json
import os
import zipfile
from getpass import getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

server_url = getpass("VS Code Compatible URL (hidden): ")
remote_path = "soup-phase41-phase43-backlog-20261204T082622.052298Z-admission.zip"
parts = urlsplit(server_url)
if parts.scheme != "https" or not parts.hostname:
    raise SystemExit("Expected the HTTPS URL copied from Kaggle Jupyter Server.")
if parts.hostname not in ("kaggle.com", "www.kaggle.com") and not parts.hostname.endswith(".kaggle.net"):
    raise SystemExit("Expected a Kaggle Jupyter Server host.")
base_path = parts.path.rstrip("/")
if base_path.endswith(("/tree", "/lab")):
    base_path = base_path.rsplit("/", 1)[0]
api_path = base_path + "/api/contents/" + quote(remote_path, safe="/")
query = parse_qsl(parts.query, keep_blank_values=True)
query.extend((("content", "1"), ("format", "base64"), ("hash", "1")))
api_url = urlunsplit(("https", parts.netloc, api_path, urlencode(query), ""))
try:
    class SameOriginRedirect(HTTPRedirectHandler):
        def redirect_request(self, request, file_pointer, code, message, headers, new_url):
            source = urlsplit(request.full_url)
            target = urlsplit(new_url)
            if (source.scheme, source.netloc) != (target.scheme, target.netloc):
                raise URLError("Cross-origin redirect refused.")
            return super().redirect_request(request, file_pointer, code, message, headers, new_url)

    opener = build_opener(SameOriginRedirect())
    with opener.open(Request(api_url, headers={"Accept": "application/json"}), timeout=60) as response:
        payload = json.load(response)
except HTTPError as error:
    raise SystemExit(f"Jupyter Contents API returned HTTP {error.code}.") from None
except URLError:
    raise SystemExit("Could not reach the authenticated Jupyter Server.") from None
data = base64.b64decode(payload["content"], validate=True)
if payload.get("name") != Path(remote_path).name:
    raise SystemExit("The Contents API returned a different filename.")
remote_hash = payload.get("hash")
algorithm = (payload.get("hash_algorithm") or "").lower().replace("-", "")
local_hash = hashlib.sha256(data).hexdigest()
if algorithm == "sha256" and remote_hash != local_hash:
    raise SystemExit("The Jupyter server and downloaded SHA-256 checksums differ.")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    bad_member = archive.testzip()
    if bad_member is not None:
        raise SystemExit("Downloaded evidence failed its ZIP CRC check.")
destination = Path.home() / "Downloads" / Path(remote_path).name
if destination.exists():
    if destination.read_bytes() != data:
        raise SystemExit("A different file already exists at the destination.")
    print(json.dumps({"file": str(destination), "bytes": len(data), "sha256": local_hash}))
    raise SystemExit(0)
temporary = destination.with_suffix(destination.suffix + ".part")
temporary.write_bytes(data)
os.replace(temporary, destination)
print(json.dumps({"file": str(destination), "bytes": len(data),
                  "sha256": local_hash}))
PY
```

If the remote kernel can read the archive but the Contents API connection cannot be established, reconnect the local notebook to the supported Jupyter Server and use its file browser to download the file. Then fall back to Chrome. Open the notebook using the exact Kaggle notebook ID, refresh **Output → /kaggle/working**, select **More actions → Download** beside the required ZIP, and check the download notification. Do not rely on an old editor tab or notebook title alone.

After any download, check the file exists in `~/Downloads`, compute its SHA-256, test its ZIP CRC, and verify embedded source commit, manifest, stage exit codes, and relevant output. Use `uv run --locked python -m scripts.verify_stand_evidence <archive.zip> --candidate <commit>` for official-stand archives. For synthetic Phase 4.3 admission archives, compare the ZIP's source metadata with the pinned notebook and inspect the archived admission report plus both run results, shutdown ACKs, worker exit codes, absent PIDs, and GPU memory samples. Keep the verified copy under ignored `.local/` paths and commit only small sanitized metrics. Never rerun a finished experiment solely to obtain evidence.
5. Stop a draft only after its evidence is verified. Confirm **Draft Session off**, the account event is **Cancelled**, and Kaggle reports **0 Active Events**. The connection shares the draft's lifetime and quota. Kaggle can shut down an inactive draft, and local notebook execution does not create a Kaggle saved version. [Kaggle session documentation](https://www.kaggle.com/docs/notebooks)

Generate a full development stand notebook with `uv run --locked python -m scripts.make_phase31_notebook official --phase4 --interactive --candidate <service-commit> --commit <runner-commit> --output .local/official-interactive.ipynb`. The preflight checks both devices, writable storage, fresh solution and output paths, and absence of CUDA compute processes. Run it separately before the source, kit and stand cells. If VS Code cannot attach, use the Kaggle editor in the same interactive draft. Check the completed cells and resume from the first unexecuted stage. Source extraction requires a fresh directory.

## Participation, AI tools and source sharing

Rules B.1 makes this a solo entry. The official text has general eligibility, registration and agreement requirements and prohibits prohibited private sharing of relevant source between participants. Rules B.6 discusses licensed automated ML tools such as AutoML and accessibility/reasonableness criteria for external models/data/tools. It does not expressly permit or prohibit Codex as a coding assistant and leaves uncertainty about permitted scope and disclosure. Individual work and original-work/rights obligations still apply. Ask the organizer whether participant-directed research, plan review, and generative code assistance are permitted and what must be disclosed. Preserve the reply and follow it. Do not infer permission from the gradient clarification. The participant can proceed with their own implementation while that question is pending.

Rules B.5 permits Apache 2.0 or CC BY 4.0 for the winning source/submission, and Kaggle's Foundational Rules §6 requires an OSI-approved commercial-use license for public code sharing through the competition forum or notebook. Foundational Rules prevail on conflicts. Apache 2.0 aligns with both for our own code. Respect separate model/dataset/third-party licenses, rights and notices. Keep the GitHub project private. Before optional public sharing or the final submission, confirm the attached notebook's reviewer visibility and the organizer's expectations. No private solution exchange with other participants. [Kaggle Rules and Foundational Rules](https://www.kaggle.com/competitions/soup-backend-multi-lora/rules)

The full rendered rules text was saved locally on November 29, 2026 in `.local/kaggle/competition-rules.txt`. Use the current Rules tab for changes. The local copy stays ignored.
