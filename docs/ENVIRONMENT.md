# Environment and dependency plan

## Evidence and decision

Keep regular CPython **3.13** and `>=3.13,<3.14`. Local M3 is macOS ARM64 with 16 GiB, uv 0.11.24, Python 3.13.14 under `.venv`. Use `uv run python` and, once installed, `uv run pytest`. Conda's bare Python can resolve elsewhere. Local work uses CPU tiny-model and synthetic tests; MPS is optional and provides no T4 evidence.

The participant manually verified Kaggle GPU Linux x86-64 with Python 3.13.16, `torch 2.11.0+cu130`, CUDA 13.0, NVIDIA driver 580.178.04, two T4s, 15,360 MiB each, sm_75 support and successful FP16 matmul on both. They also reported Kaggle CPU Python 3.13.18 with `torch 2.11.0+cpu`. These observations do not establish PEFT injection, model loading, SDPA backward, peak memory or startup cost. PyTorch 2.11 official CUDA 13 builds support Linux x86-64 Turing and newer, and PyPI exposes 3.13 wheels for both Linux x86-64 and macOS ARM64. Reuse the verified Kaggle binary. [PyTorch 2.11 release](https://github.com/pytorch/pytorch/releases/tag/v2.11.0), [PyPI wheel metadata](https://pypi.org/project/torch/2.11.0/#files)

## Candidate pins from primary metadata, checked 2026-11-29

Every pin below admits CPython 3.13 in metadata. A binary-only `uv pip compile` resolved this matrix with the Soup base wheel and PyPI Torch 2.11.0 for macOS ARM64 (50 distributions) and Linux x86-64 manylinux 2.28 (69 distributions). This checks dependency resolution only. On Kaggle use the installed build and validate the image manifest before producing transitive locks.

| Package | Candidate | macOS scope | Kaggle scope and evidence |
|---|---|---|---|
| PyTorch | `2.11.0` local, exact installed `2.11.0+cu130` GPU | ARM64 cp313 CPU wheel for later tiny ML tests | Reuse installed build. Do not get a different CUDA/CPU wheel as a transitive upgrade. BSD-3-Clause. [PyPI](https://pypi.org/project/torch/2.11.0/) |
| Transformers | `5.16.1` | Only model, format and tiny ML tests | Soup train extra minimum; pure Python wheel, Qwen3, requires tokenizers 0.23.x (≥0.23.1), safetensors ≥0.8, Hub ≥1.5,<2. Apache 2.0. [Metadata](https://pypi.org/pypi/transformers/5.16.1/json) |
| PEFT | `0.22.0` | Oracle and export tests | Meets Soup's ≥0.20,<1.0. Qwen adapter injection/load and torchao behavior need a probe. Apache 2.0. [Metadata](https://pypi.org/pypi/peft/0.22.0/json), [release](https://github.com/huggingface/peft/releases/tag/v0.22.0) |
| Accelerate | `1.16.0` | Transitive for PEFT | Requires Torch ≥2.6. Keep workers independent, with no distributed training requirement. Apache 2.0. [Metadata](https://pypi.org/pypi/accelerate/1.16.0/json) |
| safetensors | `0.8.0` | ARM64 abi3 wheel for export tests | Linux x86-64 abi3 wheel, PEFT weight format. Apache 2.0. [Metadata](https://pypi.org/pypi/safetensors/0.8.0/json), [license](https://github.com/huggingface/safetensors/blob/main/LICENSE) |
| Soup CLI | `0.78.0` | Base package for formatting/labels | Wheel is Python-only, metadata requires 3.11–3.13. The stand imports its format/mask helpers. Apache 2.0. [Metadata including train extra](https://pypi.org/pypi/soup-cli/0.78.0/json) |
| FastAPI | `0.165.0` | API tests | Python-only, requires Starlette ≥1.6 and Pydantic ≥2.9. MIT. [Metadata](https://pypi.org/pypi/fastapi/0.165.0/json) |
| Pydantic | `2.13.4` | API validation | Requires pydantic-core `2.46.4`. cp313 native wheels checked for both targets. MIT. [Pydantic](https://pypi.org/pypi/pydantic/2.13.4/json), [Core](https://pypi.org/pypi/pydantic-core/2.46.4/json) |
| Uvicorn | `0.55.0` | Plain default server | Use base install (no standard extras initially), one worker. BSD-3-Clause. [Metadata](https://pypi.org/pypi/uvicorn/0.55.0/json) |
| pytest | `9.2.0` | Development group | Optional in GPU test environment only. MIT. [Metadata](https://pypi.org/pypi/pytest/9.2.0/json) |
| HF Hub, tokenizers, HTTPX | `1.31.0`, `0.23.1`, `0.28.1` | Hub/tokenizers for ML fixtures, HTTPX for API tests | Selected pins fit verified Transformers bounds. Tokenizers has abi3 wheels on both targets. Hub needs Click ≥8.4.2; Soup caps it below 8.5. Candidate Click 8.4.2. HF packages Apache 2.0, HTTPX BSD-3-Clause. [Hub](https://pypi.org/pypi/huggingface-hub/1.31.0/json), [tokenizers](https://pypi.org/pypi/tokenizers/0.23.1/json), [HTTPX](https://pypi.org/pypi/httpx/0.28.1/json) |

The official README prescribes `soup-cli[train]==0.78.0`. This extra also resolves Torch, bitsandbytes, datasets, TRL and other packages. `soup_ref.run_one` launches Soup training only for benchmark generation. The drive and evaluation use `soup_cli.data.formats` and `loss_mask` plus Torch, Transformers, PEFT and Hub; the Soup base wheel source confirms those helpers do not import TRL/bitsandbytes. Try the documented full extra on the judge-facing stand environment with the Torch guard if needed, and verify the smaller dependency set in the first smoke. Do not add quantization libraries to the service path by default. Candidate extra-only pins (if needed to run the Soup training CLI itself) include TRL `0.29.0`, datasets `4.8.4` and bitsandbytes `0.49.2`. Check full resolution and import compatibility separately, especially TRL/Transformers and datasets' fsspec range. No reference weights or scores need regeneration for a public stand run. [TRL metadata](https://pypi.org/pypi/trl/0.29.0/json), [datasets metadata](https://pypi.org/pypi/datasets/4.8.4/json), [bitsandbytes metadata](https://pypi.org/pypi/bitsandbytes/0.49.2/json)

## Kaggle details and startup strategy

- **torchao.** The brief and README warn that image `torchao==0.10` may stop PEFT injecting standard LoRA. PEFT's optional dispatch checked availability before deciding whether the target weight was quantized, and older releases raised for an installed torchao below their minimum. The `v0.22.0` source checks for <0.16.0 and warns/returns false, a direct fix for ordinary unquantized layers. Test a plain Linear and seven-target tiny Qwen first. If the exact notebook stack hits the old mismatch, follow the harness's targeted uninstall in that runtime and verify both interpreters. Avoid monkeypatching package internals or upgrading torchao to enable unused quantization. [Upstream report](https://github.com/huggingface/peft/issues/3964), [pinned source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/import_utils.py#L177)
- **Attention.** T4 has native FP16 Tensor Cores, with no native BF16. Force model `dtype=torch.float16` regardless of the checkpoint config's BF16 default. Keep adapter parameters, CE and moments in FP32. Verify SDPA forward **and backward** on both devices with actual Qwen-sized heads, MHA/GQA representations, causal masks and padded input. Math is the correctness fallback. Efficient attention is a candidate and may reject some mask/layout variants; probe it. Do not assume PyTorch Flash or cuDNN dispatch on sm_75. With GQA, retaining the model's explicit KV repetition can be the compatibility path if native GQA is limited by backend. [NVIDIA Turing guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html), [PyTorch 2.11 SDPA](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html)
- **Optional acceleration.** Main FlashAttention-2 release supports Ampere and newer and points to a separate scoped Turing project. Upstream Triton currently lists NVIDIA SM ≥8.0. An installed Triton wheel is not evidence it can compile T4 kernels. Use eager first. Try Inductor or Liger fused linear CE only if the exact path builds/runs with backward on this image and beats eager within startup limits. Standard PyTorch gathered positions and foreach/fused AdamW are simpler alternatives. Installs that require source compilation stay out of the default run. [FlashAttention](https://github.com/Dao-AILab/flash-attention#installation-and-features), [Triton](https://github.com/triton-lang/triton#compatibility), [Liger](https://github.com/linkedin/Liger-Kernel)
- **Keep image Torch.** Snapshot the clean image manifest and set constraints for exact image versions of Torch and related CUDA packages present. Inspect install dry-run/report before mutation and reject plans that replace Torch, its CUDA runtime dependencies, or native extensions inadvertently. A compatible overlay can inherit image Torch if both service and stand explicitly use their intended Python; the official wrapper resolves `python` from PATH. If resolution fails, adjust other pins or the overlay before replacing PyTorch. Validate hashes of resolved wheels and `pip check`, record the selected interpreter and matching versions, and capture the same metadata after install. Do not copy the macOS venv or ARM wheels to Kaggle.
- **Time budget.** Measure cold pip resolution/install, model fetch, two worker loads and warm-up separately in a clean session. Model cache and optional wheel cache may accelerate the notebook, but the jury extracts only the solution directory. The first reproducible candidate must start in ≤300 s without pre-existing outputs. Aim for ≤240 s. The Qwen revision observed at `c1899de289a04d12100db370d81485cdf75e47ca` lists a 1.503 GB weight file. At hypothetical 10 MB/s sustained transfer that alone takes ~150 s, before installation or deserialization. Resolve one immutable local snapshot before spawning. A cold T4 run must establish actual timing. [Hugging Face file metadata](https://huggingface.co/api/models/Qwen/Qwen3-0.6B?blobs=true)

## Phase 1 probe

Run this small, **weight-download-free** probe in a later T4 ×2 session after inspecting the install plan. Record outputs, not tokens or notebook credentials. It tests import, real-device LoRA injection/backward and candidate SDPA paths. Follow it with one fresh model-format/adapter round-trip and cold readiness test on two devices.

```python
import importlib.metadata as md

for package in ("torch", "torchao", "transformers", "peft", "accelerate",
                "safetensors", "soup-cli", "fastapi", "pydantic", "uvicorn"):
    try:
        print(package, md.version(package))
    except md.PackageNotFoundError:
        print(package, "absent")

import torch
from peft import LoraConfig, get_peft_model
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen3Config, Qwen3ForCausalLM

assert torch.__version__ == "2.11.0+cu130", torch.__version__
assert torch.cuda.device_count() == 2
print("CUDA", torch.version.cuda, "arch list", torch.cuda.get_arch_list())
print("Soup helpers", format_to_messages.__name__, build_assistant_only_labels.__name__)
for index in range(2):
    device = torch.device("cuda", index)
    assert torch.cuda.get_device_capability(index) == (7, 5)
    with torch.cuda.device(index):
        print(torch.cuda.get_device_name(index), torch.cuda.mem_get_info(),
              "native BF16", torch.cuda.is_bf16_supported(including_emulation=False))
    for mask_case in ("causal", "padded"):
        for backend in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION,
                        SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION):
            q, k, v = [torch.randn(2, 16, 64, 128, device=device,
                                   dtype=torch.float16, requires_grad=True)
                       for _ in range(3)]
            mask = torch.ones((2, 1, 64, 64), device=device, dtype=torch.bool).tril()
            mask[1, :, :, -8:] = False
            try:
                with sdpa_kernel(backend):
                    y = torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, attn_mask=mask if mask_case == "padded" else None,
                        is_causal=mask_case == "causal")
                    y.float().square().mean().backward()
                    assert all(t.grad is not None and t.grad.isfinite().all()
                               for t in (q, k, v))
                    torch.cuda.synchronize(device)
                print(index, mask_case, backend, "ok")
            except RuntimeError as error:
                if backend == SDPBackend.MATH:
                    raise
                print(index, mask_case, backend, type(error).__name__, str(error)[:180])
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, use_cache=False,
                      max_position_embeddings=128, pad_token_id=0,
                      bos_token_id=1, eos_token_id=2)
    model = get_peft_model(
        Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.float16),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, task_type="CAUSAL_LM",
                   target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                   "gate_proj", "up_proj", "down_proj"]),
    ).train()
    ids = torch.randint(3, 128, (2, 32), device=device)
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    assert loss.isfinite()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert "lora_" in name and parameter.dtype == torch.float32
            assert parameter.grad is not None and parameter.grad.isfinite().all()
        else:
            assert parameter.grad is None
    print(index, "tiny Qwen3 PEFT backward ok", float(loss.detach()))
```

## License records

Track original dependency URL, exact version/ref, license and any notice copied into the release. The project uses Apache 2.0. The original Qwen3-0.6B model card lists Apache 2.0 and Dolly-15k lists CC BY-SA 3.0. The harness listing declares Apache 2.0 and remains an official notebook input. Preserve upstream notices and link packages used, including any optional libraries, in the Writeup. Do not include model weights, datasets or generated adapters in source. [Qwen license](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE), [Dolly-15k card](https://huggingface.co/datasets/databricks/databricks-dolly-15k), [harness data](https://www.kaggle.com/competitions/soup-backend-multi-lora/data)
