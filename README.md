<h1 align="center">Seidan</h1>

<p align="center"><b>English</b> | <a href="./README_JP.md">日本語</a></p>

<p align="center"><b>Multi-Tier MoE Inference Runtime for Windows &amp; NVIDIA GPUs</b><br>
Primary GPU VRAM + Secondary V100 Tier + System RAM Streaming · OpenAI &amp; Anthropic Compatible Headless API</p>

<p align="center">
  <a href="#license-credits--trademarks"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6" alt="Platform: Windows 10/11">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-12.8%20--%2012.9-76B900" alt="CUDA 12.8 - 12.9">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/API-OpenAI%20%2F%20Anthropic-6f42c1" alt="API: OpenAI / Anthropic">
</p>

---

**Seidan** is a high-performance inference runtime engineered to run massive sparse Mixture-of-Experts (MoE) models on consumer and workstation Windows PCs by streaming expert weights across **Primary GPU VRAM**, an optional **Secondary Tesla V100 GPU**, and **System RAM** with CUDA graphs, aged-LFU caching, MTP speculative decoding, **2,200+ tok/s Fast Prefill** (including Full-Prompt Vision Fast Prefill), and a **source-built standalone CPU Vision encoder** (`seidan-vision.exe`).

### Currently Supported Models

- **GLM-5.3-Flash** (`UD-IQ2_XXS`, `UD-IQ3_XXS`, Vision `mmproj-BF16`) — [Reference Benchmark Tables (`readme_GLM_5.3_Flash.md`)](./readme_GLM_5.3_Flash.md) | [日本語版 (`readme_GLM_5.3_FlashJP.md`)](./readme_GLM_5.3_FlashJP.md)
  - Supports **Huihui-ai abliterated** GGUF (default preset in `1_download_model.bat`; refusal-removed community fine-tune — users are solely responsible for their usage and compliance) and **Unsloth** GGUF (*note: Unsloth GGUF runtime execution is not yet verified on real hardware*).

### Roadmap

- Modular model adapters to support additional large sparse MoE and next-generation architectures under the same multi-tier runtime.

---

## Key Features

- **Day-1 Reproducible 2,200+ tok/s Fast Prefill & Full-Prompt Vision Fast Prefill**:
  - Includes prebuilt multi-arch Fast Prefill native DLL (`prebuilt/fastpf/prefix_native.dll`, SHA-256 pinned, supporting **`sm_80` / `sm_86` / `sm_89` / `sm_120`** — Ampere / Ada / Blackwell) and expert routing profile (`prebuilt/profile/glm53-ud-profile.bin`) right in the repository for out-of-the-box benchmark reproduction (with automatic fallback to the built-in standard engine path on unsupported architectures such as `sm_70` / `sm_75` / `sm_90`).
  - **Full-Prompt Vision Fast Prefill** (`--fast-prefill-vision-full 1`, plus Hybrid Vision Prefix `--fast-prefill-vision-prefix 1`) injects image embeddings directly inside the Fast Prefill pass, accelerating 128K multimodal prompts by up to **3.7x (2,200+ tok/s)**.
  - **Low-Memory Multi-Pass Fast Prefill** (Chunk-Streamed IQ `C=16`/`C=8` + `SEIDAN_FASTPF_KV_IN_PLACE=1` for FP16): 128K Japanese measurements under RTX 5090 VRAM-capped environments reach **~1,583–1,605 tok/s (`UD-IQ2_XXS`, 5 passes, Q8 KV)** and **~1,130–1,175 tok/s (`UD-IQ3_XXS`, 7 passes, Q4 KV)** at 16 GB, and **~2,260–2,509 tok/s (2 passes, FP16 + `kv_in_place`)** at 24 GB with exact same-tile parity.
- **Multi-Architecture CUDA Fatbin (`sm_70` – `sm_120`) & Source-Built Static Vision**:
  - `0_build_windows.cmd` builds both `build\seidan-serve.exe` (`sm_70;75;80;86;89;120`) and a standalone static CPU `vision\seidan-vision.exe` (zero extra DLLs) directly from source.
  - Headless API multimodal requests use your downloaded model's Shard 1 directly alongside `mmproj-BF16.gguf` (no separate `glm53-vocab.gguf` needed).
  - *(Note: real-hardware validation so far has been performed on RTX 5090 + Tesla V100; 24 GB / 16 GB figures are VRAM-capped measurements on RTX 5090.)*
- **Fast-Prefill-First Hardware Auto-Recommendation (`[Z]`)**:
  - On first launch (or whenever you press `[Z]` in `2_start_server.bat`), Seidan detects your primary GPU's installed VRAM and architecture, **reserves Fast Prefill cache first** (on `sm_80` / `sm_86` / `sm_89` / `sm_120`), allocates the remaining VRAM budget to the best `(context, kv_cache_quant)` within Fast Prefill's multi-pass limit, and warns if currently free VRAM is tight.
- **Opt-in MLA KV Cache Quantization (`--kv-cache-quant fp16|q8|q4`)**:
  - Default `fp16` is 100% bitwise invariant.
  - Group-32 `q8` (`544 B/row`) saves **~47% latent VRAM** (`+716 MiB` at 128K / `+1.4 GiB` at 256K) while accelerating decode bandwidth (`+7.7%` measured) with minimal KL (`0.003–0.020`). Group-32 `q4` (`288 B/row`) saves **~72% latent VRAM** (`+1.07 GiB` at 128K).
- **Fast Cold Start & Multi-Slot Host-RAM Prefix Cache**:
  - `SEIDAN_COLD_OVERLAP=1` overlaps arena reading with V100 H2D staging during cold boot. Host pinning completes before the arena read starts, so no page is registered while it is being written.
  - `--prefix-cache-ram-gib 16` caches turn-boundary KV/KDA states in host RAM for **~2.45x** rollback and multi-chat switching with exact token parity.
  - Opt-in `--prefix-cache-auto-pin 1` (default OFF) also pins **shared prefixes** (a common system prompt / tool definitions across conversations and sub-agents): the second request with the same prefix splits its prefill at the shared boundary, keeps that state in a protected part of the RAM budget (`--prefix-cache-pin-gib`, default `min(25%, 8 GiB)`), and later conversations prefill only their own suffix. `--prefix-cache-report 1` adds the cache counters to `DONE`, `/metrics` and `/v1/status`; `POST /v1/prefix_cache/clear` (`{"scope": "all"|"pins"|"turns"}`) empties it. The cache lives in the engine process only and is empty after an engine restart.
- **Automatic Multi-GPU Coordination**:
  - Automatically detects **Primary GPU + Secondary Tesla V100** (or **Tesla V100 × 2** as Primary + Secondary) and allocates expert capacity across the secondary GPU (`--v100-experts -1`).
- **OpenAI & Anthropic Compatible Headless API**:
  - `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/v1/status`, `/metrics`.
  - Streaming SSE, image inputs (base64 `data:` URLs by default), reasoning/thinking blocks, tool calling, and privacy-strict JSONL request telemetry.

---

## System Requirements

- **OS**: Windows 10 / 11 (64-bit). **ASCII-only directory path** (e.g., `C:\Seidan`) is recommended to avoid Windows ANSI codepage issues with native tools.
- **CPU**: x86-64 CPU supporting **AVX2 / FMA / F16C / BMI2** (required by the engine CPU backend and the static CPU `seidan-vision.exe` build).
- **GPU**: NVIDIA GPU with CUDA Compute Capability >= 7.0 (16 GB VRAM minimum recommended; 24–32 GB for 256K context; **Fast Prefill DLL supports `sm_80` / `sm_86` / `sm_89` / `sm_120`** — Ampere / Ada / Blackwell, with automatic fallback to standard prefill on `sm_70` / `sm_75` / `sm_90`; optional secondary Tesla V100 32 GB auto-detected).
- **System RAM**: **128 GB – 160 GB+ recommended** (`UD-IQ2_XXS` ~95 GiB / `UD-IQ3_XXS` ~112 GiB full-RAM expert residency).
- **Build & Runtime Tooling**:
  - Visual Studio 2022 (Desktop development with C++ / MSVC C++20) + Ninja + CMake 3.24+ + Git
  - **NVIDIA CUDA Toolkit 12.8 – 12.9** *(CUDA 13.x removed `sm_70` / Volta support and is not supported yet)*
  - Python 3.11+ (`1_download_model.bat` / `2_start_server.bat` automatically create `.venv` and install `requirements.txt`)
- **Privacy, Local Telemetry & Error Logs**: The API server binds to `127.0.0.1` by default, restricts Vision to `data:` URLs by default (see [`SECURITY.md`](./SECURITY.md)), and writes local logs only to `logs/` (`server-<iq2|iq3>.log` for API startup/runtime errors, `seidan-serve-<iq2|iq3>.log` for native engine/model-load/Vision logs, and `metrics-<iq2|iq3>.jsonl` for privacy-strict request telemetry) — no data is ever transmitted externally.

---

## Quick Start (3 Steps)

For step-by-step instructions (including non-interactive agent CLI commands), see [`AGENTS.md`](./AGENTS.md).

```bat
git clone https://github.com/nailad1031/Seidan.git
cd Seidan
```

1. **Step 0 — Build Engine & Vision Helper (`0_build_windows.cmd`)**
   ```bat
   0_build_windows.cmd
   ```
   Builds `[1/2] build\seidan-serve.exe` (`sm_70;75;80;86;89;120`) and `[2/2] vision\seidan-vision.exe` (static CPU binary for multimodal API requests).
   To target only your local GPU architecture for faster builds:
   ```bat
   set CUDA_ARCHS=120
   rem Optional: set SEIDAN_GGML_DIR=C:\path\to\llama.cpp
   0_build_windows.cmd
   ```
2. **Step 1 — Download a Model (`1_download_model.bat`)**
   - Run `1_download_model.bat` to download a supported GGUF model (`UD-IQ2_XXS` / `UD-IQ3_XXS`) directly from Hugging Face — Vision `mmproj-BF16.gguf` (~1.1 GiB) is automatically downloaded alongside the model (pass `--no-vision` to skip).
   - After download completes, a relative-path reference pack (`packs/`) is generated automatically.
3. **Step 2 — Start the API Server (`2_start_server.bat`)**
   - On first launch, Seidan automatically detects your GPU VRAM, reserves Fast Prefill budget first, and calibrates safe settings (press `[Z]` anytime to re-run auto-recommendation).
   - Run `2_start_server.bat`:
     - `[1]` Start the OpenAI / Anthropic compatible API server (`http://127.0.0.1:8090/v1`)
     - `[2]` Configure model, context length, KV cache quantization (`fp16` / `q8` / `q4`), temperature / `top_p` / `top_k`, VRAM cache (`--cache-gib`), port, V100 tier, and Vision settings (saved to `config/user_settings.json`)
     - `[3]` Run environment diagnostics (GPU / CUDA DLL / RAM / FastPF DLL SHA-256 / Vision / model integrity)
   - `[Z]` offers Standard (FP16) and Speed (Q8 with the engine's v2_q default). The current model is kept when its pack is ready. The CLI equivalent is `2_start_server.bat --auto-recommend --profile standard|speed --model keep|auto` (defaults to `standard` and `keep`).
   - On a primary CC 12.0 GPU with at least 32000 MiB, the Huihui 256K presets use B2048. At the 32607 MiB reference capacity, Standard uses 12.5 GiB for IQ3 and 14.25 GiB for IQ2. Speed uses 14.0 GiB for IQ3 and 15.25 GiB for IQ2. The launcher checks installed and free VRAM before starting, and reports any cache reduction.
   - **Stopping the server / Unloading the model**: Press **`Ctrl+C`** in the `2_start_server.bat` console window or **close the window (`×`)**. Seidan manages the engine in a Windows Job Object, so all GPU VRAM and System RAM are cleanly released on exit.

---

## Environment Variables (`SEIDAN_*`)

Seidan uses the `SEIDAN_*` prefix for runtime configuration and diagnostics (legacy `SPARSION_*`, `STRATA_GLM_*`, and `STRATA_*` names remain supported as fallbacks):

> **Note (`2_start_server.bat` vs direct `seidan-serve`):** When launching via `2_start_server.bat` (`scripts/launcher.py`), settings in `config/user_settings.json` and the generated `config/runtime-active.json` (CLI flags and `env` block) take precedence over shell environment variables. KDA's `auto` mode uses the precedence in the table below. Shell `SEIDAN_*` overrides apply directly when invoking `seidan-serve` / `serve.server` manually without launcher-generated overrides (except `SEIDAN_API_KEY` and `SEIDAN_METRICS_JSONL`, which are always honored).

| Variable | Description |
|---|---|
| `SEIDAN_API_KEY` | Optional API key required on `/v1/*` endpoints (`Authorization: Bearer ...` or `x-api-key`) |
| `SEIDAN_METRICS_JSONL` | Path or `1`/`0` to control privacy-strict JSONL request telemetry |
| `SEIDAN_PREFIX_DIAG` | Enable prefix reuse diagnostics (`1`) |
| `SEIDAN_KDA_GRAPH_KEYED` | `kda_graph_keyed=on/off` writes `1/0` to runtime `env` and takes precedence over the shell. The default `auto` offers `1` via `env_defaults` on a primary CC 12.0 GPU for IQ2 and for quantized-KV IQ3 (while keeping IQ3 FP16 at the engine default). Any explicitly set `SEIDAN_KDA_GRAPH_KEYED`, `SPARSION_KDA_GRAPH_KEYED`, or `STRATA_GLM_KDA_GRAPH_KEYED` takes precedence in `auto`, including `0` or an empty value. The engine checks the aliases in that order. `--graphs 0` disables the graph. |
| `SEIDAN_V100_GRAPH` | Enable CUDA graph capture on secondary V100 tier (`1`/`0`) |
| `SEIDAN_CACHE_DECAY` | Decay factor for `aged_lfu` expert cache (`0.50`–`0.999`) |
| `SEIDAN_CACHE_TWO_SPEED` | Two-speed aged-LFU parameters (`fast,slow,weight`) |
| `SEIDAN_ELASTIC_FINE` | Enable fine-grained elastic VRAM expert cache (`1`/`0`) |
| `SEIDAN_BRIDGE_GRAPH` | Enable CUDA graph capture across dense/MoE bridge (`1`/`0`) |
| `SEIDAN_TOKEN_PF` | Token-to-expert prefetch layer range (e.g. `3,6`) |
| `SEIDAN_MTP_TRACE` | Enable MTP speculative decoding acceptance trace (`1`) |
| `SEIDAN_FAST_PREFILL_VISION_PREFIX` | Enable Hybrid Vision Prefix Fast Prefill (`1`/`0`, CLI `--fast-prefill-vision-prefix` takes precedence) |
| `SEIDAN_FAST_PREFILL_VISION_FULL` | Enable Full-Prompt Vision Fast Prefill via DLL `_img_v1`/`_img_v2` (`1`/`0`, CLI `--fast-prefill-vision-full` takes precedence) |
| `SEIDAN_FASTPF_KV_IN_PLACE` | Direct Fast Prefill KV write into Engine FP16 MLA buffers (`1`/`0`; auto-enabled by `launcher.py` for FP16, auto-disabled when `--kv-cache-quant q8\|q4` is active) |
| `SEIDAN_COLD_OVERLAP` | Enable overlapped cold-start arena read & V100 staging (`1`/`0`) |
| `SEIDAN_KV_CACHE_QUANT` | Opt-in MLA latent KV cache quantization (`fp16` default, `q8`, or `q4`; CLI `--kv-cache-quant` takes precedence) |
| `SEIDAN_PREFIX_CACHE_RAM_GIB` | Host-RAM multi-slot prefix cache budget in GiB (`0`–`128`; CLI `--prefix-cache-ram-gib` takes precedence) |
| `SEIDAN_PREFIX_CACHE_AUTO_PIN` | Opt-in shared-prefix auto-pin (`1`/`0`, default `0`; needs a RAM budget > 0, ignored with a warning otherwise; CLI `--prefix-cache-auto-pin` takes precedence) |
| `SEIDAN_PREFIX_CACHE_PIN_*` | Auto-pin tuning (`_GIB`, `_MAX`, `_MIN_TOKENS`, `_MAX_SUFFIX`, `_ALIGN`, `_SNAP_WINDOW`, `_FIRST`, `_FIRST_MIN_SUFFIX`, `_HISTORY`, `_PROBATION`, `_HALF_LIFE`); read only when auto-pin is on, CLI `--prefix-cache-pin-*` takes precedence |
| `SEIDAN_PREFIX_CACHE_REPORT` | Prefix cache counters in `DONE` / `/metrics` / `/v1/status` (`1`/`0`, default = the auto-pin value) |
| `SEIDAN_PREFIX_CACHE_EVICT` | Turn-entry eviction order: `lru` (default) or `lineage` (older ancestors of a conversation first) |
| `SEIDAN_PREFIX_CACHE_KV_NATIVE` | With `--kv-cache-quant q8\|q4`, keep the RAM prefix cache's latent rows in the quantized format (`544` / `288 B/row` instead of F16 `1024`; restored without re-quantizing). `1`/`0`, default `1`; no effect with `fp16`; prefix image files stay F16; CLI `--prefix-cache-kv-native` takes precedence |
| `SEIDAN_FAST_PREFILL_DEVICE` | Optional CUDA device index override for Fast Prefill DLL (`sm_80/86/89/120`) |

---

## Repository Layout

```text
Seidan/
├── CMakeLists.txt             # Top-level CMake build (target: seidan-serve)
├── 0_build_windows.cmd        # Step 0: builds seidan-serve.exe + static vision/seidan-vision.exe
├── 1_download_model.bat       # Step 1: interactive model & mmproj downloader + pack builder
├── 2_start_server.bat         # Step 2: FastPF-first auto-recommend, diagnostics & API launcher
├── AGENTS.md                  # Step-by-step setup & verification guide (users & AI agents)
├── cmake/                     # CMake helper modules
├── include/                   # Public engine headers
├── src/                       # C++/CUDA multi-tier inference engine
├── third_party/ggml/          # GGML shared definitions & license
├── tools/vision/              # Static CPU Vision encoder source build (seidan-vision.exe)
├── prebuilt/
│   ├── fastpf/                # Prebuilt Fast Prefill DLL (prefix_native.dll + LICENSE.txt)
│   └── profile/               # Expert frequency profile (glm53-ud-profile.bin, MIT)
├── serve/                     # OpenAI / Anthropic compatible headless API server
├── scripts/                   # Launcher, HF model downloader, GGUF pack builder
├── config/                    # Default user settings template
├── models/                    # Model weights directory (e.g., models/GLM-5.3-Flash/UD-IQ3_XXS/)
├── README.md                  # Documentation (English)
├── README_JP.md               # Documentation (Japanese)
├── readme_GLM_5.3_Flash.md    # GLM-5.3-Flash reference benchmark tables (English)
├── readme_GLM_5.3_FlashJP.md  # GLM-5.3-Flash reference benchmark tables (Japanese)
├── requirements.txt           # Python runtime dependencies
├── LICENSE                    # MIT License (public source code & prebuilt/profile/)
├── SECURITY.md                # Default security model & vulnerability reporting
├── NOTICE                     # Copyright summary, upstream provenance & license scope
├── FAST_PREFILL_LICENSE.txt   # Binary license terms for prebuilt/fastpf/prefix_native.dll
└── THIRD_PARTY_LICENSES.txt   # Third-party attributions and full license texts
```

---

## License, Credits & Trademarks

1. **Public Source Code (`LICENSE`)**:
   - All source code, scripts, documentation, and `prebuilt/profile/glm53-ud-profile.bin` in this repository are licensed under the **MIT License** (see [`LICENSE`](./LICENSE)).
2. **Upstream Provenance & Attributions (`NOTICE`)**:
   - Seidan builds upon **[Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors) and incorporates headers/definitions from **[llama.cpp](https://github.com/ggml-org/llama.cpp)** & **[ggml](https://github.com/ggml-org/ggml)** (MIT License, Copyright (c) 2023-2026 The ggml authors). See [`NOTICE`](./NOTICE) for the full attribution summary.
3. **Prebuilt Fast Prefill DLL (`prebuilt/fastpf/prefix_native.dll`, Outside MIT Scope)**:
   - `prebuilt/fastpf/prefix_native.dll` is **not** licensed under MIT; it is provided in binary form under [`FAST_PREFILL_LICENSE.txt`](./FAST_PREFILL_LICENSE.txt) (compiled using **[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)** v4.8.0 [BSD-3-Clause], ggml [MIT], Strata [MIT], and the static NVIDIA CUDA 12.8 Runtime library under the NVIDIA CUDA Toolkit EULA). Full notices are in [`THIRD_PARTY_LICENSES.txt`](./THIRD_PARTY_LICENSES.txt).
4. **Model Weights**:
   - No model weights are bundled in this repository. Models and `mmproj` files downloaded via `1_download_model.bat` are fetched directly from Hugging Face and remain subject to their respective upstream licenses.
5. **Trademarks & Non-Affiliation**:
   - NVIDIA, CUDA, cuBLAS, GeForce, RTX, Tesla, Microsoft, Windows, Visual Studio, OpenAI, Anthropic, Hugging Face, Zhipu AI / Z.ai, GLM, Unsloth, and Huihui-ai are trademarks or registered trademarks of their respective owners. Seidan is an independent project and is not affiliated with or endorsed by any of these entities.
