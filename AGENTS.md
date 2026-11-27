# Seidan — Setup & Verification Guide (`AGENTS.md`)

This guide is designed for both **first-time users** and **AI coding agents** (Codex, Claude Code, Antigravity, etc.) setting up, building, diagnosing, and running **Seidan** on Windows from a fresh `git clone` with full **2,200+ tok/s Fast Prefill** and **multimodal API Vision** support out of the box.

---

## 1. Setup Flow (Single Repository Distribution)

```bat
git clone https://github.com/nailad1031/Seidan.git
cd Seidan
0_build_windows.cmd
1_download_model.bat
2_start_server.bat
```

What is included directly in the repository:
- **Engine & Vision sources**: `0_build_windows.cmd` builds both `build\seidan-serve.exe` (`sm_70;75;80;86;89;120`) and a standalone static CPU `vision\seidan-vision.exe` (zero extra Vision DLLs).
- **Prebuilt Fast Prefill DLL**: `prebuilt\fastpf\prefix_native.dll` (SHA-256 pinned, `sm_80;86;89;120`, licensed under `FAST_PREFILL_LICENSE.txt`) enables **2,200+ tok/s** Fast Prefill and Full-Prompt Vision Fast Prefill immediately on supported Ampere / Ada / Blackwell GPUs (auto-fallback to built-in standard prefill on `sm_70` / `sm_75` / `sm_90`).
- **Expert Routing Profile**: `prebuilt\profile\glm53-ud-profile.bin` (48 KB pure frequency table, MIT) ensures benchmark decode throughput from turn 1.

---

## 2. Prerequisites (Windows 10 / 11 x64)

- **Install Path**: Use an **ASCII-only** directory path (e.g., `C:\Seidan`) to avoid Windows ANSI codepage issues.
- **CPU**: x86-64 CPU with **AVX2 / FMA / F16C / BMI2** (required for engine CPU backend and static CPU `vision\seidan-vision.exe`).
- **GPU**: NVIDIA GPU with Compute Capability >= 7.0 (16 GB VRAM minimum recommended; 24–32 GB for 256K context; Fast Prefill supports **`sm_80` / `sm_86` / `sm_89` / `sm_120`** — Ampere / Ada / Blackwell, auto-fallback on `sm_70` / `sm_75` / `sm_90`; optional secondary Tesla V100 32 GB tier auto-detected).
- **Driver & CUDA Toolkit**: **NVIDIA CUDA Toolkit 12.8 – 12.9** *(CUDA 13.x removed `sm_70` / Volta support and is not supported yet)* and a matching CUDA 12.8+ NVIDIA driver.
- **System RAM**: 128 GB – 160 GB+ recommended for full-RAM expert residency on GLM-5.3-Flash (`UD-IQ2_XXS` ~95 GiB / `UD-IQ3_XXS` ~112 GiB).
- **Build Tools**: Visual Studio 2022 (Desktop development with C++ / MSVC x64), CMake 3.24+, Ninja, Git on `PATH`.
- **Python**: Python 3.11+ (`1_download_model.bat` and `2_start_server.bat` automatically create `.venv` and install `requirements.txt`).

---

## 3. Step-by-Step Installation & Verification

### Step 0 — Build Engine & Vision Helper (`0_build_windows.cmd`)

From a Windows Command Prompt in the repository root:

```bat
0_build_windows.cmd
```

What this does automatically:
1. Locates Visual Studio 2022 `vcvars64.bat` (Community / Professional / Enterprise / BuildTools).
2. **`[1/2]` Engine (`build\seidan-serve.exe`)**: Fetches the pinned [`llama.cpp`](https://github.com/ggml-org/llama.cpp) revision (`third_party/ggml/VERSION.txt`) via CMake `FetchContent` (unless `SEIDAN_GGML_DIR` is set to a local checkout) and compiles `seidan-serve.exe` targeting `sm_70;75;80;86;89;120` with `-DSTRATA_PORTABLE=ON`.
3. **`[2/2]` Vision Helper (`vision\seidan-vision.exe`)**: Fetches the pinned upstream `llama.cpp` archive containing the GLM-5V `mtmd` projector (`tools/vision/CMakeLists.txt`), applies the idempotent GLM-5V token-limit patch (`tools/vision/patch_glm5v_clip.cmake`), and builds a standalone static CPU `vision\seidan-vision.exe` (no external Vision DLLs required).

Optional environment overrides for faster local builds:
```bat
rem Build only for your GPU architecture (70=V100, 75=RTX20, 80=A100, 86=RTX30, 89=RTX40, 120=RTX50)
set CUDA_ARCHS=120
rem Optional: reuse an existing local llama.cpp checkout for the engine build
set SEIDAN_GGML_DIR=C:\path\to\llama.cpp
0_build_windows.cmd
```

Verify both built binaries (CPU-only, safe without loading a model):
```bat
build\seidan-serve.exe --help
vision\seidan-vision.exe --help
```

---

### Step 1 — Download a Model & Vision `mmproj` (`1_download_model.bat`)

Interactive mode (double-click or run in terminal):
```bat
1_download_model.bat
```

`1_download_model.bat` automatically creates `.venv` and installs `requirements.txt` (`jinja2`, `regex`, `pillow`, `psutil`, `huggingface-hub`).

Non-interactive / Agent CLI mode:
> **Consent Required for AI Agents**: Model downloads consume **95–112 GiB** of disk space and bandwidth, and the default Huihui-ai preset is a community **abliterated** (refusal-removed) fine-tune. AI agents **must confirm model choice, disk space, and explicit user approval** before running `--download ... --yes`.

```bat
rem Check current model & Vision status
1_download_model.bat --status

rem Dry-run URL & destination check (no download)
1_download_model.bat --download huihui-iq2 --dry-run

rem Download default Huihui-ai GLM-5.3-Flash UD-IQ2_XXS (~95 GiB) or UD-IQ3_XXS (~112 GiB)
rem (automatically downloads Vision mmproj-BF16.gguf ~1.1 GiB alongside the model; add --no-vision to skip)
1_download_model.bat --download huihui-iq2 --yes
1_download_model.bat --download huihui-iq3 --yes

rem Unsloth GGUF presets are also selectable (note: unsloth runtime execution is currently unverified)
1_download_model.bat --download unsloth-iq2 --yes
1_download_model.bat --download unsloth-iq3 --yes

rem Download Vision mmproj (~1.1 GiB) standalone (if skipped earlier or models were placed manually)
rem Note: seidan-vision.exe reads tokenizer metadata directly from your downloaded model's Shard 1 (no separate vocab GGUF needed)
1_download_model.bat --download vision --yes

rem Rebuild relative-path pack from manually placed GGUFs
1_download_model.bat --rebuild-pack iq2
1_download_model.bat --rebuild-pack iq3
```

#### Model Directory Layout
Models are organized per model family and quantization under `models/` (Unsloth downloads are isolated under `unsloth/` to prevent shard mixing with Huihui-ai):
```text
models/
└── GLM-5.3-Flash/
    ├── UD-IQ2_XXS/          # Huihui-ai abliterated (default, 4 shards, ~95 GiB)
    ├── UD-IQ3_XXS/          # Huihui-ai abliterated (default, 4 shards, ~112 GiB)
    └── unsloth/
        ├── UD-IQ2_XXS/      # Unsloth (optional, isolated)
        └── UD-IQ3_XXS/      # Unsloth (optional, isolated)
```
*(Future models follow the same `models/<ModelName>/<Quant>/` convention.)*

Relative-path reference packs are generated under `packs/` (`packs/glm53-iq2xxs/`, `packs/glm53-iq3xxs/`, or `packs/glm53-unsloth-iq*` for Unsloth).

---

### Step 2 — Diagnose Environment & Start API Server (`2_start_server.bat`)

1. **Run hardware & dependency diagnostics first (CPU-only / safe)**:
   ```bat
   2_start_server.bat --check
   ```
   Confirm `診断結果: 問題なし (OK)` (Python packages, GPU detection, CUDA/MSVC DLLs including `cublasLt64_12.dll`, `build\seidan-serve.exe`, `vision\seidan-vision.exe`, `prebuilt\fastpf\prefix_native.dll` SHA-256 check, `prebuilt\profile\glm53-ud-profile.bin`, `serve\server.py`).

2. **Interactive menu (configure settings & start server)**:
   ```bat
   2_start_server.bat
   ```
   - `[1]` Start OpenAI / Anthropic compatible API server (`http://127.0.0.1:8090/v1`)
   - `[2]` Edit `config/user_settings.json` (model, context length, KV cache quant `fp16|q8|q4`, cache GiB, V100 tier, port, Vision)
   - `[3]` Re-run environment diagnostics
   - `[Z]` Re-run **Fast-Prefill-first** hardware auto-recommendation

3. **Non-interactive / Agent smoke checks**:
   ```bat
   rem Dry-run mock server (no GPU / no model required)
   2_start_server.bat --mock

   rem Re-run hardware auto-recommendation without starting the server
   2_start_server.bat --auto-recommend

   rem Generate runtime-active.json only (CPU-only inspection)
   2_start_server.bat --generate-config

   rem Start real server directly using saved config/user_settings.json
   2_start_server.bat --start
   ```

4. **Health & API verification (once server is running)**:
   ```bat
   curl http://127.0.0.1:8090/v1/status
   curl http://127.0.0.1:8090/v1/models
   ```

5. **Stopping the server & unloading the model**:
   - Press **`Ctrl+C`** in the `2_start_server.bat` console window (recommended — flushes logs/metrics and returns to the launcher menu; if `cmd.exe` prompts `Terminate batch job (Y/N)?`, press `N` to return to the menu or `Y` to exit), **or simply close the `2_start_server.bat` window (`×`)**.
   - On Windows, Seidan attaches the server and `seidan-serve.exe` to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so closing the window or pressing `Ctrl+C` normally unloads the model and frees GPU VRAM and pinned System RAM automatically (if Job Object assignment fails on a restricted environment, a warning is printed and `Ctrl+C` should be used).

---

## 4. Recommended Settings by Primary GPU VRAM (`[Z]` Fast-Prefill-First Allocator)

On first launch (or via **`[Z]`** / `2_start_server.bat --auto-recommend`), Seidan runs a **2-phase Fast-Prefill-first VRAM allocator** based on installed GPU VRAM (and warns if live free VRAM is currently tight):
1. **Step 1**: Reserves the base model/runtime footprint + **Fast Prefill VRAM cache floor first** (on `sm_80` / `sm_86` / `sm_89` / `sm_120`) so Fast Prefill is guaranteed usable.
2. **Step 2**: Allocates the remaining VRAM budget to the largest `(context, kv_cache_quant)` combination that stays within Fast Prefill's `<= 8`-pass budget.

| Primary GPU VRAM (`sm_80/86/89/120`) | Model | FastPF Cache (Step 1) | Context / KV Quant (Step 2) | `--max-batch` | Notes |
|---|---|---|---|---|---|
| **32 GB** (e.g., RTX 5090) | `IQ3` / `IQ2` | `12.5 GiB` | `256K` (`262144`) / `fp16` | `2048` | Full speed (`2,200+ tok/s` 128K Fast Prefill) |
| **24 GB** (e.g., RTX 4090 / 3090) | `IQ3` / `IQ2` | `8.0 GiB` / `9.0 GiB` | `256K` (`262144`) / `fp16` *(falls back to `q8` below ~23.7 GiB usable)* | `256` | 2-pass Fast Prefill (`kv_in_place=1`) with >1 GiB WDDM headroom |
| **20 GB** (e.g., RTX 4000 Ada) | `IQ2` / `IQ3` | `6.0 GiB` / `5.5 GiB` | `256K` (`IQ2`) / `128K` (`IQ3`) / `q8` | `256` | Multi-pass Fast Prefill ON |
| **16 GB** (e.g., RTX 5080 / 4080 / 5060 Ti 16GB) | `IQ2` / `IQ3` | `3.8 GiB` / `3.4 GiB` | `128K` / `q8` (`IQ2`), `128K` / `q4` (`IQ3`) | `256` / `128` | Multi-pass Fast Prefill ON (5 passes `IQ2` / 7 passes `IQ3`, `<= 8` passes) |

*(On unsupported architectures such as Tesla V100 `sm_70`, RTX 20 `sm_75`, or Hopper `sm_90`, Fast Prefill automatically falls back to the built-in standard prefill path. On `< 16 GB` GPUs, Fast Prefill is automatically disabled with a warning.)*

For measured reference speeds across 32 GB / 24 GB / 16 GB × (Single / +V100), see [`readme_GLM_5.3_Flash.md`](./readme_GLM_5.3_Flash.md) ([日本語](./readme_GLM_5.3_FlashJP.md)).

---

## 5. Troubleshooting (Common Setup Pitfalls)

- **Multiple CUDA Toolkits installed**: Set `CUDA_PATH` and prepend `%CUDA_PATH%\bin` to `PATH` before running `0_build_windows.cmd` (CUDA 12.8–12.9 required).
- **`cl.exe` / `vcvars64.bat` not found**: Install Visual Studio 2022 "Desktop development with C++" workload, or launch `0_build_windows.cmd` from *x64 Native Tools Command Prompt for VS 2022*.
- **Missing `cudart64_12.dll` or `cublasLt64_12.dll` at runtime**: Ensure `%CUDA_PATH%\bin` (CUDA 12.8+) is installed; `2_start_server.bat` automatically prepends `%CUDA_PATH%\bin` to `PATH`.
- **Vision requests fail or show `OFF`**: Confirm `vision\seidan-vision.exe` (built by `0_build_windows.cmd`), `vision\GLM-5.3-Flash-mmproj-BF16.gguf` (`1_download_model.bat --download vision --yes`), and your active model's Shard 1 are all present. Note that by default only base64 `data:` image URLs are accepted (see [`SECURITY.md`](./SECURITY.md)).
- **Error Logs & Troubleshooting**: All startup, model-loading, Vision, and runtime errors are saved locally under `logs/`:
  - `logs\server-<iq2|iq3>.log`: API server startup, port bind, config, and Python runtime logs (automatically rotated at 10 MiB × 3)
  - `logs\seidan-serve-<iq2|iq3>.log`: Native engine stderr, model loading, Fast Prefill safe-mode, and `seidan-vision.exe` stderr logs
  - `logs\metrics-<iq2|iq3>.jsonl`: Privacy-strict per-request `err_code` and throughput metrics
- **Port `8090` already in use**: Change `port` in `2_start_server.bat` → `[2]` (saved to `config/user_settings.json`).
- **Agents modifying code**: Never commit local paths, API keys, model weights (`*.gguf`), logs, or `config/user_settings.json`. Keep license boundaries intact (`LICENSE` for public source & `prebuilt/profile/`, `FAST_PREFILL_LICENSE.txt` for `prebuilt/fastpf/prefix_native.dll`, `THIRD_PARTY_LICENSES.txt` for third-party notices).
