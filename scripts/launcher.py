"""Interactive API Server Launcher & Settings Manager for Seidan Runtime.

Zero hardcoded paths: every path is resolved dynamically relative to `<ROOT>`
(the parent directory of `scripts/`). Generates `config/runtime-active.json`
from `config/user_settings.json` and launches `serve.server`.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
SETTINGS_PATH = CONFIG_DIR / "user_settings.json"
DEFAULT_SETTINGS_PATH = CONFIG_DIR / "user_settings.default.json"
ACTIVE_CONFIG_PATH = CONFIG_DIR / "runtime-active.json"

FASTPF_DLL_SHA256 = "09827689c290ff69c713b768ffdee166561b966beef9ffba0112b485b34ea778"

def _load_vram_guard():
    path = ROOT / "serve" / "vram_guard.py"
    spec = importlib.util.spec_from_file_location("_seidan_vram_guard", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_VRAM_GUARD = _load_vram_guard()
KDA_GRAPH_KEY = _VRAM_GUARD.KDA_GRAPH_KEY
KDA_GRAPH_ALIASES = _VRAM_GUARD.KDA_GRAPH_ALIASES
HEADROOM_MIB = _VRAM_GUARD.HEADROOM_MIB
vram_headroom_low = _VRAM_GUARD.vram_headroom_low

PRESET_FIELDS = ("model_key", "context", "kv_cache_quant", "max_batch", "cache_gib")
PRESET_RULE_VERSION = 1
PRESET_PROFILES = ("standard", "speed")
REFERENCE_VRAM_MIB = 32607
REFERENCE_FREE_MIB = {"iq3": 1703.4, "iq2": 3090.0}
VERIFIED_32G_FP16_B2048_CACHE = 12.5
REFERENCE_MARGIN_MIB = HEADROOM_MIB + 128 + 4
CACHE_32G = {"standard": {"iq3": 12.5, "iq2": 14.25}, "speed": {"iq3": 14.0, "iq2": 15.25}}
CACHE_24G = {"iq3": 8.0, "iq2": 9.0}
CACHE_32G_FLOOR = {"fp16": {"iq3": 9.25, "iq2": 8.75}, "q8": {"iq3": 12.5, "iq2": 12.0}}

MODEL_SPECS = {
    "iq2": {
        "display": "GLM-5.3-Flash UD-IQ2_XXS (高速 / Multi-arch DLL v3)",
        "model_dir": "GLM-5.3-Flash/UD-IQ2_XXS",
        "pack_dir": "glm53-iq2xxs",
        "fastpf_dll_rel": "prebuilt/fastpf/prefix_native.dll",
        "fastpf_owner": "seidan-iq2",
        "model_name_huihui": "glm5.3-flash-ud-iq2_xxs-huihui-ai",
        "model_name_unsloth": "glm5.3-flash-ud-iq2_xxs",
        "ram_recommended_gib": 108,
    },
    "iq3": {
        "display": "GLM-5.3-Flash UD-IQ3_XXS (高精度 / Multi-arch DLL v3)",
        "model_dir": "GLM-5.3-Flash/UD-IQ3_XXS",
        "pack_dir": "glm53-iq3xxs",
        "fastpf_dll_rel": "prebuilt/fastpf/prefix_native.dll",
        "fastpf_owner": "seidan-iq3",
        "model_name_huihui": "glm5.3-flash-ud-iq3_xxs-huihui-ai",
        "model_name_unsloth": "glm5.3-flash-ud-iq3_xxs",
        "ram_recommended_gib": 128,
    },
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "schema_version": 1,
    "hardware_calibrated": False,
    "preset_origin": "manual",
    "auto_profile": None,
    "kda_graph_keyed": "auto",
    "model_key": "iq2",
    "model_source": "huihui",
    "context": 262144,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.0,
    "cache_gib": 12.5,
    "max_batch": 0,
    "kv_cache_quant": "fp16",
    "prefix_cache_ram_gib": 16.0,
    "prefix_cache_auto_pin": False,     # GLMNEXT-32 Phase 2: shared-prefix auto-pin (opt-in until the GPU checks)
    "v100_experts": "auto",
    "fast_prefill": "auto",
    "vision_enabled": "auto",
    "vision_threads": 8,
    "host": "127.0.0.1",
    "port": 8090,
    "api_key": "",
    "allow_unauthenticated_lan": False,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_settings(gpus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    base = dict(DEFAULT_SETTINGS)
    for candidate in (DEFAULT_SETTINGS_PATH, SETTINGS_PATH):
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    base.update(loaded)
            except Exception as exc:
                print(f"[WARN] 設定ファイル読み込み警告 ({candidate.name}): {exc}")
    if base.get("preset_origin") == "auto":
        primary = select_primary_gpu(detect_gpus() if gpus is None else gpus)
        if not matching_auto_profile(base, primary):
            mark_manual(base)
    else:
        mark_manual(base)
    return base


def save_settings(cfg: dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=CONFIG_DIR, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            stream.write(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
        staged.replace(SETTINGS_PATH)
    finally:
        staged.unlink(missing_ok=True)


def filter_visible_gpus(gpus: list[dict[str, Any]], cuda_visible: str | None = None) -> list[dict[str, Any]]:
    """Apply CUDA_VISIBLE_DEVICES filtering matching NVIDIA CUDA spec (stops enumeration at first invalid token)."""
    if cuda_visible is None:
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is None:
        return gpus
    raw = cuda_visible.strip()
    if raw == "":
        return []
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            break  # Empty token is invalid in CUDA_VISIBLE_DEVICES
        if tok.startswith("-"):
            break  # CUDA stops parsing at first negative index
        matches: list[dict[str, Any]] = []
        if tok.isdigit():
            tok_num = int(tok)
            for g in gpus:
                try:
                    if int(g["index"]) == tok_num:
                        matches.append(g)
                except (TypeError, ValueError):
                    if str(g["index"]) == tok:
                        matches.append(g)
        else:
            for g in gpus:
                uuid = g.get("uuid") or ""
                if uuid and (tok == uuid or uuid.startswith(tok)):
                    matches.append(g)
        # NVIDIA CUDA spec: stop parsing at first unrecognized, ambiguous, or duplicate device token.
        if len(matches) != 1:
            break
        hit = matches[0]
        if hit["index"] in seen_ids:
            break
        seen_ids.add(hit["index"])
        g_copy = dict(hit)
        g_copy["cuda_index"] = len(out)
        g_copy["index_int"] = len(out)
        out.append(g_copy)
    return out


def detect_gpus() -> list[dict[str, Any]]:
    """Query nvidia-smi without initializing CUDA or opening any GPU context, honoring CUDA_VISIBLE_DEVICES."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return []
        gpus = []
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            has_free = len(parts) >= 6
            cc_raw = parts[5] if has_free else parts[4]
            cc_parts = cc_raw.split(".")
            try:
                cc_major = int(cc_parts[0])
                cc_minor = int(cc_parts[1]) if len(cc_parts) > 1 else 0
            except Exception:
                cc_major, cc_minor = 0, 0
            try:
                vram_mib = int(float(parts[3]))
            except Exception:
                vram_mib = 0
            try:
                free_vram_mib = int(parts[4]) if has_free else None
            except ValueError:
                free_vram_mib = None
            try:
                idx_int = int(parts[0])
            except Exception:
                idx_int = len(gpus)
            gpus.append({
                "index": parts[0],
                "index_int": idx_int,
                "uuid": parts[1],
                "name": parts[2],
                "vram_mib": vram_mib,
                "free_vram_mib": free_vram_mib,
                "compute_cap": cc_raw,
                "cc_major": cc_major,
                "cc_minor": cc_minor,
            })
        return filter_visible_gpus(gpus)
    except Exception:
        return []


def select_primary_gpu(gpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Match serve.cpp's primary GPU selection: CC >= 7.0, highest (major, minor, vram_mib), lowest index."""
    eligible = [g for g in gpus if g.get("cc_major", 0) >= 7]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda g: (g.get("cc_major", 0), g.get("cc_minor", 0), g.get("vram_mib", 0), -g.get("index_int", 0)),
    )


def detect_memory_gib() -> tuple[float, float]:
    """Return (total_ram_gib, avail_ram_gib) on Windows without mandatory psutil."""
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        return vm.total / (1024 ** 3), vm.available / (1024 ** 3)
    except Exception:
        pass
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullTotalPhys / (1024 ** 3), st.ullAvailPhys / (1024 ** 3)
    return 0.0, 0.0


def find_nvidia_pip_bins() -> list[Path]:
    """Locate optional pip-installed NVIDIA CUDA/cuBLAS DLL dirs in site-packages."""
    found: list[Path] = []
    for sp in sys.path:
        if not sp:
            continue
        p = Path(sp) / "nvidia"
        if not p.is_dir():
            continue
        for sub in ("cuda_runtime/bin", "cublas/bin"):
            cand = p / sub
            if cand.is_dir() and cand not in found:
                found.append(cand)
    return found


def resolve_v100_experts(setting: Any, gpus: list[dict[str, Any]]) -> int:
    if setting == "auto":
        primary = select_primary_gpu(gpus)
        primary_idx = primary["index"] if primary else None
        # Supports both (RTX 50/40/30/A100 + Tesla V100) AND (Tesla V100 x 2)!
        has_secondary_v100 = any(
            g["index"] != primary_idx
            and "v100" in g["name"].lower()
            and str(g.get("compute_cap", "")).startswith("7.0")
            for g in gpus
        )
        return -1 if has_secondary_v100 else 0
    if setting in ("off", False, "0", 0):
        return 0
    if setting in ("on", True, "-1", -1):
        return -1
    return int(setting)


def is_fastpf_gpu_supported(gpu: dict[str, Any] | None) -> bool:
    """Return True iff the GPU matches prefix_native.dll's compiled architectures (sm_80/86/89/120).

    Note: Hopper (CC 9.0) is excluded because the DLL ships cubins for sm_80/86/89/120
    and PTX only for sm_120 (not sm_90).
    """
    if gpu is None:
        return False
    cc = str(gpu.get("compute_cap", "")).strip()
    major = int(gpu.get("cc_major", 0))
    if cc in {"8.0", "8.6", "8.7", "8.9"}:
        return True
    if major >= 12:
        return True
    return False


def resolve_fast_prefill(setting: Any, model_key: str, gpus: list[dict[str, Any]]) -> tuple[bool, Path | None, str]:
    mk = normalize_model_key(model_key)
    dll_path = ROOT / MODEL_SPECS[mk]["fastpf_dll_rel"]
    if not dll_path.is_file():
        legacy_dll = ROOT / "build" / "fastpf-dll-v3" / "prefix_native.dll"
        if legacy_dll.is_file():
            dll_path = legacy_dll
    if setting in ("off", False, "0", 0):
        return False, None, "OFF (設定)"
    if not dll_path.is_file():
        return False, None, "OFF (DLL なし)"
    actual_sha = sha256_file(dll_path)
    if actual_sha.lower() != FASTPF_DLL_SHA256.lower():
        return False, None, f"OFF (SHA-256 不一致: {actual_sha[:12]}...)"
    primary = select_primary_gpu(gpus)
    supported = is_fastpf_gpu_supported(primary)
    if setting == "auto":
        if supported and primary is not None:
            return True, dll_path, f"ON ({primary['name']} CC {primary['compute_cap']} 検出)"
        cc_label = f"CC {primary['compute_cap']}" if primary is not None else "GPU 未検出"
        return False, None, f"OFF (非対応アーキテクチャ: {cc_label} / 対応: sm_80,86,89,120)"
    return True, dll_path, "ON (強制)"


def resolve_vision_vocab_model(model_key: str = "iq2", model_source: str = "huihui") -> Path | None:
    """Resolve Vision --model GGUF: uses the selected model's Shard 1 (vocab/metadata), falling back to legacy vocab."""
    pack_dir = pack_dir_for(model_key, model_source)
    model_json = pack_dir / "glm_model.json"
    if model_json.is_file():
        try:
            meta = json.loads(model_json.read_text(encoding="utf-8"))
            shards = meta.get("shards") or []
            if shards:
                sp = Path(shards[0]["path"])
                if not sp.is_absolute():
                    sp = (pack_dir / sp).resolve()
                if sp.is_file():
                    return sp
        except Exception:
            pass
    legacy_vocab = ROOT / "vision" / "glm53-vocab.gguf"
    if legacy_vocab.is_file():
        return legacy_vocab
    return None


def resolve_vision(setting: Any, model_key: str = "iq2", model_source: str = "huihui") -> tuple[bool, str]:
    exe = ROOT / "vision" / "seidan-vision.exe"
    mmproj = ROOT / "vision" / "GLM-5.3-Flash-mmproj-BF16.gguf"
    vocab_model = resolve_vision_vocab_model(model_key, model_source)
    ready = exe.is_file() and mmproj.is_file() and (vocab_model is not None)
    if setting in ("off", False, "0", 0):
        return False, "OFF (設定)"
    if setting == "auto":
        if ready:
            return True, "ON (自動検出)"
        if not exe.is_file():
            return False, "OFF (seidan-vision.exe 未ビルド)"
        if not mmproj.is_file():
            return False, "OFF (mmproj 未導入)"
        return False, "OFF (モデル未導入)"
    if ready:
        return True, "ON (強制)"
    return False, "OFF (Vision ファイル不足)"


def resolve_profile_path() -> Path | None:
    for rel in ("prebuilt/profile/glm53-ud-profile.bin", "profile/glm53-ud-profile.bin"):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return None


def normalize_model_key(model_key: Any) -> str:
    mk = str(model_key or "iq2").strip().lower()
    return mk if mk in MODEL_SPECS else "iq2"


def pack_dir_for(model_key: str, model_source: str = "huihui") -> Path:
    mk = normalize_model_key(model_key)
    if str(model_source or "huihui").strip().lower() == "unsloth":
        name = "glm53-unsloth-iq2xxs" if mk == "iq2" else "glm53-unsloth-iq3xxs"
    else:
        name = MODEL_SPECS[mk]["pack_dir"]
    return ROOT / "packs" / name


def pack_ready_status(model_key: str, model_source: str = "huihui") -> tuple[bool, str]:
    mk = normalize_model_key(model_key)
    pack_dir = pack_dir_for(mk, model_source)
    model_json = pack_dir / "glm_model.json"
    if not model_json.is_file():
        return False, "未準備 (1_download_model.bat を実行してください)"
    try:
        meta = json.loads(model_json.read_text(encoding="utf-8"))
        missing = []
        for s in meta.get("shards", []):
            sp = Path(s["path"])
            if not sp.is_absolute():
                sp = (pack_dir / sp).resolve()
            if not sp.is_file():
                missing.append(s["name"])
        if missing:
            return False, f"GGUF シャード不足 ({len(missing)} 件: {missing[0]})"
        return True, f"準備完了 ({len(meta.get('shards', []))} shards)"
    except Exception as exc:
        return False, f"pack 読み込みエラー: {exc}"


def resolve_engine_exe() -> Path:
    build_dir_env = os.environ.get("BUILD_DIR", "").strip()
    if build_dir_env:
        bd = Path(build_dir_env)
        if not bd.is_absolute():
            bd = ROOT / bd
        cand = bd / "seidan-serve.exe"
        if cand.is_file():
            return cand
    for rel in ("build/seidan-serve.exe", "build-portable/seidan-serve.exe"):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return ROOT / "build" / "seidan-serve.exe"


def _parse_auto_pin(value: Any) -> bool | None:
    """prefix_cache_auto_pin: True / False (also "1"/"0", "true"/"false", "on"/"off"); anything else is unspecified."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    return None


def resolve_prefix_cache(settings: dict[str, Any]) -> tuple[list[str], str]:
    """GLMNEXT-32: the engine's prefix cache arguments and the menu note.
    - prefix_cache_ram_gib: a float (16.5 stays 16.5), passed as f"{x:g}" (16 -> "16"); negative / non-finite -> 0.
    - prefix_cache_auto_pin unspecified: exactly the arguments of before (ram > 0: --prefix-cache-ram-gib; 0: none).
    - true with ram > 0: --prefix-cache-auto-pin 1.  true with ram <= 0: no auto-pin; --prefix-cache-ram-gib 0
      --prefix-cache-auto-pin 0 explicitly, so an inherited SEIDAN_* environment cannot turn either on.
    - false: as unspecified plus --prefix-cache-auto-pin 0 (an inherited SEIDAN_PREFIX_CACHE_AUTO_PIN=1 is stopped)."""
    raw = settings.get("prefix_cache_ram_gib", 16)
    try:
        gib = 0.0 if isinstance(raw, bool) else float(raw)   # JSON true is not 1 GiB
    except (TypeError, ValueError):
        gib = 0.0
    if not math.isfinite(gib) or gib < 0:
        gib = 0.0
    auto_pin = _parse_auto_pin(settings.get("prefix_cache_auto_pin"))
    args: list[str] = []
    if auto_pin is True and gib <= 0:
        return ["--prefix-cache-ram-gib", "0", "--prefix-cache-auto-pin", "0"], "OFF (auto-pin OFF: prefix_cache_ram_gib=0)"
    if gib > 0:
        args += ["--prefix-cache-ram-gib", f"{gib:g}"]
    if auto_pin is True:
        args += ["--prefix-cache-auto-pin", "1"]
    elif auto_pin is False:
        args += ["--prefix-cache-auto-pin", "0"]
    if gib <= 0:
        note = "OFF"
    else:
        note = f"RAM {gib:g} GiB" + (" | auto-pin ON" if auto_pin else " | auto-pin OFF")
    return args, note


def build_runtime_config(settings: dict[str, Any], gpus: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    if gpus is None:
        gpus = detect_gpus()
    model_key = normalize_model_key(settings.get("model_key", "iq2"))
    spec = MODEL_SPECS[model_key]
    source = str(settings.get("model_source", "huihui")).strip().lower()
    if source not in ("huihui", "unsloth"):
        source = "huihui"
    model_name = spec["model_name_unsloth"] if source == "unsloth" else spec["model_name_huihui"]

    def posix(p: Path) -> str:
        return str(p.resolve()).replace("\\", "/")

    pack_dir = pack_dir_for(model_key, source)
    tok_dir = pack_dir / "tokenizer"
    exe_path = resolve_engine_exe()
    profile_path = resolve_profile_path()
    logs_dir = ROOT / "logs"
    fastpf_dir = ROOT / "fastpf"
    temp_dir = ROOT / "Temp"
    for d in (logs_dir, fastpf_dir, temp_dir):
        d.mkdir(parents=True, exist_ok=True)

    context = int(settings.get("context", 262144))
    cache_gib = float(settings.get("cache_gib", 12.5))
    kv_cache_quant = str(settings.get("kv_cache_quant", "fp16")).strip().lower()
    if kv_cache_quant not in ("fp16", "q8", "q4"):
        kv_cache_quant = "fp16"
    prefix_cache_args, prefix_cache_note = resolve_prefix_cache(settings)   # GLMNEXT-32 (float GiB, auto-pin)
    primary_gpu = select_primary_gpu(gpus)
    max_batch = effective_max_batch(settings, primary_gpu)
    v100_experts = resolve_v100_experts(settings.get("v100_experts", "auto"), gpus)
    use_fastpf, fastpf_dll, fastpf_note = resolve_fast_prefill(settings.get("fast_prefill", "auto"), model_key, gpus)
    if use_fastpf and context < 8192:
        use_fastpf = False
        fastpf_note = "OFF (context < 8192)"
    elif use_fastpf and settings.get("fast_prefill", "auto") == "auto" and cache_gib < 2.6:
        use_fastpf = False
        fastpf_note = "OFF (cache_gib < 2.6 GiB)"
    use_vision, vision_note = resolve_vision(settings.get("vision_enabled", "auto"), model_key, source)

    args: list[str] = [
        "--pack", posix(pack_dir),
    ]
    if profile_path is not None and profile_path.is_file():
        args += ["--profile", posix(profile_path)]
    args += [
        "--cache-gib", f"{cache_gib:g}",
        "--v100-experts", str(v100_experts),
        "--context", str(context),
        "--max-batch", str(max_batch),
        "--mtp", "1",
        "--cpu-threads", "0",
        "--prefill-group", "4",
        "--prompt-end-reuse", "1",
        "--fill-5090", "-1",
        "--mtp-expert-cache", "1",
        "--mtp-moe-rows", "16",
        "--prompt-ring-lend", "1",
        "--dsa-raw-capacity", "8256",
        "--elastic-cache", "1",
        "--image-mtp", "1",
        "--image-prefix-reuse", "1",
    ]
    args += prefix_cache_args
    # Always pass --kv-cache-quant explicitly (including fp16) so inherited SEIDAN_KV_CACHE_QUANT cannot override it.
    args += ["--kv-cache-quant", kv_cache_quant]

    if use_fastpf and fastpf_dll is not None:
        base_tps = "250" if (primary_gpu is not None and primary_gpu.get("vram_mib", 32768) < 23000) else "600"
        args += [
            "--fast-prefill-dll", posix(fastpf_dll),
            "--fast-prefill-sha256", FASTPF_DLL_SHA256,
            "--fast-prefill-api", "2",
            "--fast-prefill-report-dir", posix(fastpf_dir),
            "--fast-prefill-max", str(context),
            "--fast-prefill-faces", "1",
            "--fast-prefill-workspaces", "1",
            "--fast-prefill-restart", "2",
            "--fast-prefill-min", "8192",
            "--fast-prefill-base-tps", base_tps,
            "--fast-prefill-owner", spec["fastpf_owner"],
            "--fast-prefill-optional", "1",
            "--fast-prefill-calib", "1",
            "--fast-prefill-calib-margin", "0.10",
            "--fast-prefill-est-scale", "1.0",
            "--fast-prefill-fail-limit", "3",
            "--fast-prefill-vision-prefix", "1",
            "--fast-prefill-vision-full", "1",
            "--fast-prefill-reserve-mib", "512",
        ]

    args += [
        "--pf-after-launch", "1",
        "--doorbell-us", "1500",
        "--dsa-select-split", "1",
        "--dsa-scores-reg", "1",
        "--cache-policy", "aged_lfu",
        "--mtp-async-h2d", "1",
        "--mtp-draft-graph", "1",
        "--aged-reset-new-prompt", "1",
        "--batch-prefetch-t", "256",
        "--decode-summary", "1",
    ]

    env_map: dict[str, str] = {
        "SEIDAN_COLD_OVERLAP": "1",
        "SEIDAN_FASTPF_KV_IN_PLACE": "1" if (use_fastpf and kv_cache_quant == "fp16") else "0",
        "SEIDAN_IDS_DOORBELL_MS": "1000",
        "SEIDAN_PREFIX_DIAG": "1",
        "SEIDAN_DSA_SELECT_PARALLEL_EQ": "1",
        "SEIDAN_MTP_TRACE": "1",
        "SEIDAN_HIT_FIRST": "2",
        "SEIDAN_DRAFT_PICK_WIDE": "1",
        "SEIDAN_TRUNK_PICK": "1",
        "SEIDAN_SMALL": "1",
        "SEIDAN_IDS_DOORBELL_CLASSIFY": "1",
        "SEIDAN_CACHE_DECAY": "0.95",
        "SEIDAN_V100_FLAG": "1" if v100_experts != 0 else "0",
        "SEIDAN_V100_GRAPH": "1" if v100_experts != 0 else "0",
        "SEIDAN_EARLY_PF": "0,1,8,1000",
        "SEIDAN_MOE_BATCH_STAGE": "1",
        "SEIDAN_FAST_PREFILL_OPT": "1" if use_fastpf else "0",
        "SEIDAN_FAST_FINITE_SWAR": "1",
        "SEIDAN_BRIDGE_GRAPH": "1",
        "SEIDAN_ELASTIC_FINE": "1",
        "SEIDAN_CACHE_TWO_SPEED": "0.75,0.98,0.30",
        "SEIDAN_TOKEN_PF": "3,6",
    }

    kda_setting = settings.get("kda_graph_keyed", "auto")
    env_defaults: dict[str, str] = {}
    if kda_setting in ("on", "off"):
        env_map[KDA_GRAPH_KEY] = "1" if kda_setting == "on" else "0"
    elif is_cc_120(primary_gpu) and not (model_key == "iq3" and kv_cache_quant == "fp16"):
        env_defaults[KDA_GRAPH_KEY] = "1"
    inherited_kda = next((key for key in KDA_GRAPH_ALIASES if key in os.environ), None)
    if KDA_GRAPH_KEY in env_map:
        kda_note = f"{str(kda_setting).upper()} (settings)"
    elif inherited_kda is not None:
        value = os.environ[inherited_kda]
        if value == "1":
            kda_note = f"ON ({inherited_kda})"
        elif value in ("0", ""):
            kda_note = f"OFF ({inherited_kda})"
        else:
            kda_note = f"INVALID ({inherited_kda})"
    else:
        kda_note = "ON (launcher default)" if env_defaults else "OFF (engine default)"

    sampling: dict[str, Any] = {
        "temperature": float(settings.get("temperature", 1.0)),
        "top_p": float(settings.get("top_p", 0.95)),
        "top_k": int(settings.get("top_k", 40)),
    }
    min_p = float(settings.get("min_p", 0.0))
    if min_p > 0.0:
        sampling["min_p"] = min_p

    runtime_cfg: dict[str, Any] = {
        "exe": posix(exe_path),
        "cwd": posix(ROOT),
        "tokenizer": posix(tok_dir),
        "model_name": model_name,
        "log": posix(logs_dir / f"seidan-serve-{model_key}.log"),
        "args": args,
        "host": str(settings.get("host", "127.0.0.1")),
        "port": int(settings.get("port", 8090)),
        "sampling": sampling,
        "env": env_map,
        "engine_restart_keepalive_s": 10,
        "fast_prefill_report_keep": 64,
        "fast_prefill_safe_mode": use_fastpf,
        "fast_prefill_safe_mode_strikes": 2,
        "fast_prefill_safe_mode_window_s": 1800,
        "fast_prefill_safe_mode_start_retry": use_fastpf,
        "metrics_jsonl": posix(logs_dir / f"metrics-{model_key}.jsonl"),
        "metrics_jsonl_max_bytes": 52428800,
        "metrics_jsonl_backups": 5,
        "privacy_strict": True,
        "status_expose_tail": False,
    }

    if env_defaults:
        runtime_cfg["env_defaults"] = env_defaults
    if settings.get("api_key"):
        runtime_cfg["api_key"] = str(settings["api_key"])
    if settings.get("allow_unauthenticated_lan") is True:
        runtime_cfg["allow_unauthenticated_lan"] = True

    if use_vision:
        vocab_model = resolve_vision_vocab_model(model_key, source)
        if vocab_model is not None:
            runtime_cfg["vision"] = {
                "exe": posix(ROOT / "vision" / "seidan-vision.exe"),
                "mmproj": posix(ROOT / "vision" / "GLM-5.3-Flash-mmproj-BF16.gguf"),
                "model": posix(vocab_model),
                "gpu": False,
                "threads": int(settings.get("vision_threads", 8)),
                "max_tokens": 1024,
                "timeout_s": 90,
                "max_positions": context,
                "temp_dir": posix(temp_dir),
            }

    notes = {
        "v100": f"{'ON (' + str(v100_experts) + ')' if v100_experts != 0 else 'OFF (単体GPU)'}",
        "fastpf": fastpf_note,
        "vision": vision_note,
        "prefix_cache": prefix_cache_note,
        "kda": kda_note,
    }
    return runtime_cfg, notes


def run_diagnostics(settings: dict[str, Any]) -> int:
    print("\n" + "=" * 72)
    print("  環境・ハードウェア診断 (Seidan)")
    print("=" * 72)
    issues = 0

    # 1. Python & packages
    print(f"[Python] {sys.version.split()[0]} ({sys.executable})")
    for pkg, mod in [("jinja2", "jinja2"), ("regex", "regex"), ("Pillow", "PIL"), ("psutil", "psutil"), ("huggingface-hub", "huggingface_hub")]:
        ok = importlib.util.find_spec(mod) is not None
        mark = "OK" if ok else ("任意/未導入" if pkg == "huggingface-hub" else "NG (要 pip install)")
        if not ok and pkg != "huggingface-hub":
            issues += 1
        print(f"  - {pkg:<16}: {mark}")

    # 2. GPU
    gpus = detect_gpus()
    if not gpus:
        print("[GPU] nvidia-smi が見つからないか GPU を検出できませんでした。")
        issues += 1
    else:
        primary = select_primary_gpu(gpus)
        v100_auto = resolve_v100_experts("auto", gpus)
        for g in gpus:
            role = " [Primary]" if primary and g["index"] == primary["index"] else (
                " [Secondary V100 Tier]" if v100_auto != 0 and "v100" in g["name"].lower() and g["compute_cap"].startswith("7.0") else ""
            )
            print(f"[GPU {g['index']}] {g['name']} | VRAM {g['vram_mib'] / 1024:.1f} GiB | CC {g['compute_cap']}{role}")
        if primary is None:
            print("  [NG] Compute Capability 7.0 以上の NVIDIA GPU（V100 / RTX 20 / 30 / 40 / 50 / A100）が見つかりません。")
            issues += 1

    # 3. Runtime DLLs
    cuda_bin_dirs: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cb = Path(cuda_path) / "bin"
        if cb.is_dir():
            cuda_bin_dirs.append(cb)
    search_paths = [ROOT / "prebuilt" / "fastpf", ROOT / "build", ROOT / "build" / "fastpf-dll-v3"]
    search_paths += cuda_bin_dirs + find_nvidia_pip_bins()
    search_paths += [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if os.name == "nt":
        search_paths.append(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32")

    def locate_dll(name: str) -> Path | None:
        for d in search_paths:
            cand = d / name
            if cand.is_file():
                return cand
        return None

    print("[ネイティブ依存 DLL]")
    for dll, req in [("cudart64_12.dll", True), ("msvcp140.dll", True), ("cublasLt64_12.dll", False)]:
        hit = locate_dll(dll)
        if hit:
            print(f"  - {dll:<18}: OK ({hit})")
        else:
            note = "NG (CUDA 12.8 Runtime 必要)" if req else "未検出 (Fast Prefill のみ必要・通常推論は不要)"
            if req:
                issues += 1
            print(f"  - {dll:<18}: {note}")

    # 4. RAM
    tot_ram, avail_ram = detect_memory_gib()
    mk = normalize_model_key(settings.get("model_key", "iq2"))
    msrc = str(settings.get("model_source", "huihui")).strip().lower()
    need_ram = MODEL_SPECS[mk]["ram_recommended_gib"]
    print(f"[システム RAM] 合計 {tot_ram:.1f} GiB / 空き {avail_ram:.1f} GiB (選択モデル推奨目安: {need_ram} GiB 以上)")
    if tot_ram > 0 and tot_ram < 96:
        print("  [警告] 物理 RAM が 96 GiB 未満です。ページファイル拡張でも極端に低速または起動不可になる可能性があります。")

    # 5. Engine & Model files
    print("[バイナリ & モデル状態]")
    exe_path = resolve_engine_exe()
    exe_ok = exe_path.is_file()
    if not exe_ok:
        issues += 1
    print(f"  - {'seidan-serve.exe':<30}: {'OK (' + str(exe_path.relative_to(ROOT)) + ')' if exe_ok else 'NG (0_build_windows.cmd でビルドしてください)'}")
    vis_exe = ROOT / "vision" / "seidan-vision.exe"
    print(f"  - {'vision/seidan-vision.exe':<30}: {'OK' if vis_exe.is_file() else '未ビルド (0_build_windows.cmd でビルド可)'}")
    prof_path = resolve_profile_path()
    print(f"  - {'glm53-ud-profile.bin':<30}: {'OK (' + str(prof_path.relative_to(ROOT)) + ')' if prof_path else '任意/未配置 (既定エキスパート配置で動作可)'}")
    _, _, fpf_diag = resolve_fast_prefill("auto", mk, gpus)
    print(f"  - {'Fast Prefill DLL':<30}: {fpf_diag}")
    srv_ok = (ROOT / "serve" / "server.py").is_file()
    if not srv_ok:
        issues += 1
    print(f"  - {'serve/server.py':<30}: {'OK' if srv_ok else 'NG (ファイル欠損)'}")
    for mkey in ("iq2", "iq3"):
        ok, msg = pack_ready_status(mkey, msrc)
        print(f"  - Model {mkey.upper():<24}: {msg}")

    print("-" * 72)
    print(f"診断結果: {'問題なし (OK)' if issues == 0 else f'要確認項目 {issues} 件'}")
    print("=" * 72)
    return 0 if issues == 0 else 1


def is_cc_120(primary_gpu: dict[str, Any] | None) -> bool:
    return primary_gpu is not None and (primary_gpu.get("cc_major"), primary_gpu.get("cc_minor")) == (12, 0)


def mark_manual(settings: dict[str, Any]) -> None:
    settings.update(preset_origin="manual", auto_profile=None)


def matching_auto_profile(settings: dict[str, Any], primary_gpu: dict[str, Any] | None) -> bool:
    profile = settings.get("auto_profile")
    return (
        settings.get("preset_origin") == "auto"
        and isinstance(profile, dict)
        and profile.get("rule_version") == PRESET_RULE_VERSION
        and profile.get("profile") in PRESET_PROFILES
        and primary_gpu is not None
        and bool(primary_gpu.get("uuid"))
        and profile.get("gpu_uuid") == primary_gpu["uuid"]
        and profile.get("vram_mib") == primary_gpu.get("vram_mib")
        and all(key in profile and profile[key] == settings.get(key) for key in PRESET_FIELDS)
    )


def record_auto_profile(settings: dict[str, Any], profile: str, primary_gpu: dict[str, Any] | None) -> None:
    if not primary_gpu or not primary_gpu.get("uuid") or not primary_gpu.get("vram_mib"):
        mark_manual(settings)
        return
    settings.update(preset_origin="auto", auto_profile={
        "rule_version": PRESET_RULE_VERSION,
        "profile": profile,
        **{key: settings[key] for key in PRESET_FIELDS},
        "gpu_uuid": primary_gpu["uuid"],
        "vram_mib": primary_gpu["vram_mib"],
    })


def effective_max_batch(settings: dict[str, Any], primary_gpu: dict[str, Any] | None) -> int:
    default = 256 if primary_gpu is not None and primary_gpu.get("vram_mib", 32768) < 28000 else 2048
    configured = int(settings.get("max_batch", 0) or 0)
    return configured if configured > 0 else default


def _kv_budget_gib(ctx: int, kv: str) -> float:
    # Retain the existing allocator's approximate KV costs at the legacy tier boundaries.
    return round(ctx / 262144 * {"fp16": 3.43, "q8": 1.82, "q4": 1.08}[kv], 2)


def _base_budget_gib(model: str, max_batch: int, gpu: dict[str, Any]) -> float:
    base = 11.64 if model == "iq3" else 10.63
    if not is_fastpf_gpu_supported(gpu):
        base -= 0.70
    if max_batch <= 128:
        return base - 0.28
    if max_batch <= 256:
        return base
    # Legacy tier estimates. Above B2048, allow for increasing scratch instead of assuming B2048 size.
    return base + 2.80 * max(1.0, max_batch / 2048)


def _measured_32g(gpu: dict[str, Any] | None) -> bool:
    return is_cc_120(gpu) and gpu.get("vram_mib", 0) >= 32000


def _reference_peak_mib(model: str, kv: str, ctx: int, max_batch: int, cache_gib: float) -> float:
    # D_ref (display/driver residency immediately before the reference launch) is unmeasured.
    # Use D_ref=0 for a conservative peak, and give credit only for measured scratch and latent savings.
    scratch_saved = 2800 if max_batch <= 512 else 1850 if max_batch <= 1024 else 0
    if max_batch > 2048:
        scratch_saved = -2800 * (max_batch / 2048 - 1)
    latent_row = {"fp16": 1024, "q8": 544, "q4": 288}[kv]
    latent_saved = (1024 * 262144 - latent_row * ctx) * 12 / (1 << 20)
    return REFERENCE_VRAM_MIB - REFERENCE_FREE_MIB[model] + 1024 * (cache_gib - 12.5) - scratch_saved - latent_saved


def _quarter_floor(gib: float) -> float:
    return math.floor(gib * 4) / 4


def budget_limit_gib(model: str, kv: str, ctx: int, max_batch: int, primary_gpu: dict[str, Any] | None) -> float | None:
    """Installed-VRAM ceiling for this configuration. Live free memory is a separate constraint."""
    if not primary_gpu or not primary_gpu.get("vram_mib"):
        return None
    total = primary_gpu["vram_mib"]
    if _measured_32g(primary_gpu):
        peak_without_cache = _reference_peak_mib(model, kv, ctx, max_batch, 0)
        return max(0.0, _quarter_floor((min(total, REFERENCE_VRAM_MIB) - peak_without_cache - REFERENCE_MARGIN_MIB) / 1024))
    kv_gib = _kv_budget_gib(ctx, kv)
    base = _base_budget_gib(model, max_batch, primary_gpu)
    ceiling = total / 1024 - base - kv_gib
    if 23000 <= total < 28000:
        # Keep verified 24GB anchors and exact latent savings (1440 MiB Q8 / 2208 MiB Q4 at 256K).
        reference_base = _base_budget_gib(model, 256, primary_gpu)
        scale = ctx / 262144.0
        exact_saved_gib = {"fp16": 0.0, "q8": 1440.0 / 1024.0, "q4": 2208.0 / 1024.0}.get(kv, 0.0) * scale
        ctx_saved_gib = max(0.0, _kv_budget_gib(262144, "fp16") - _kv_budget_gib(ctx, "fp16"))
        ceiling = min(ceiling, _quarter_floor(CACHE_24G[model] + reference_base - base + ctx_saved_gib + exact_saved_gib))
    return max(0.0, round(ceiling, 6))


def _settings_budget(settings: dict[str, Any], primary: dict[str, Any] | None) -> tuple[str, str, int, int]:
    model = normalize_model_key(settings.get("model_key"))
    kv = str(settings.get("kv_cache_quant", "fp16")).strip().lower()
    return model, kv if kv in ("fp16", "q8", "q4") else "fp16", int(settings["context"]), effective_max_batch(settings, primary)


def _apply_recalculated_preset(settings: dict[str, Any], replacement: dict[str, Any]) -> None:
    settings.update({key: replacement[key] for key in (*PRESET_FIELDS, "preset_origin", "auto_profile")})


def enforce_vram_budget(settings: dict[str, Any], gpus: list[dict[str, Any]]) -> bool:
    """Validate provenance and keep saved cache settings within the installed-VRAM ceiling."""
    primary = select_primary_gpu(gpus)
    is_auto = matching_auto_profile(settings, primary)
    if not is_auto:
        mark_manual(settings)
    limit = budget_limit_gib(*_settings_budget(settings, primary), primary)
    cache = float(settings["cache_gib"])
    if not math.isfinite(cache) or not 0 < cache <= 1024:
        print("[VRAM] Cache は 0 より大きく 1024 以下の数を指定してください。")
        return False
    if limit is None or cache <= limit:
        return True
    if is_auto:
        replacement, message = recommend_settings_for_hardware(
            settings, gpus, profile=settings["auto_profile"]["profile"], selected_model=settings["model_key"],
        )
        if replacement["cache_gib"] <= budget_limit_gib(*_settings_budget(replacement, primary), primary):
            _apply_recalculated_preset(settings, replacement)
            print(f"[VRAM] 自動プリセットを再計算しました（Cache {cache:g} GiB は搭載 VRAM の予算超過）。\n{message}")
            return True
    safe_cache = _quarter_floor(limit)
    if safe_cache <= 0:
        print("[VRAM] キャッシュを確保できません。モデル、KV、コンテキストまたは max_batch を見直してください。")
        return False
    settings["cache_gib"] = safe_cache
    if is_auto:
        record_auto_profile(settings, settings["auto_profile"]["profile"], primary)
    print(f"[VRAM] 搭載 VRAM の予算に合わせて Cache を {cache:g} → {safe_cache:g} GiB に下げました。")
    return True


def _free_vram_mib(primary: dict[str, Any]) -> int | float | None:
    free = primary.get("free_vram_mib")
    return free if isinstance(free, (int, float)) and 0 <= free <= primary.get("vram_mib", 0) else None


def apply_launch_vram_gate(settings: dict[str, Any], primary: dict[str, Any] | None) -> dict[str, Any] | None:
    """Apply transient VRAM pressure to the runtime configuration only."""
    if not primary:
        return settings
    model, kv, ctx, batch = _settings_budget(settings, primary)
    cache = float(settings["cache_gib"])
    free = _free_vram_mib(primary)
    total = primary.get("vram_mib", 0)
    is_auto = matching_auto_profile(settings, primary)
    safe_cache = cache
    if _measured_32g(primary) and settings.get("model_source", "huihui") == "huihui":
        verified_baseline = VERIFIED_32G_FP16_B2048_CACHE if (kv == "fp16" and batch == 2048) else None
        if free is None:
            if verified_baseline is not None and cache > verified_baseline:
                safe_cache = verified_baseline
                print("[VRAM] 起動前の空き VRAM を取得できません。32GB のキャッシュ増量は保留します。")
            elif verified_baseline is None and is_auto:
                safe_cache = min(cache, VERIFIED_32G_FP16_B2048_CACHE)
                print("[VRAM] 起動前の空き VRAM を取得できません。32GB のキャッシュ増量は保留します。")
        else:
            required = _reference_peak_mib(model, kv, ctx, batch, cache) + REFERENCE_MARGIN_MIB
            if free < required:
                target_cache = _quarter_floor(cache - (required - free) / 1024)
                floor = CACHE_32G_FLOOR.get(kv, {}).get(model, 0.25)
                if target_cache < floor and is_auto:
                    print(
                        f"[VRAM] 空き {free:g} MiB では {kv.upper()} の FastPF キャッシュ下限 {floor:g} GiB を確保できません。\n"
                        "       他の GPU アプリを終了するか、[Z] 自動再判定 / [6] Cache 変更 / 短いコンテキストを選択してください。"
                    )
                    return None
                print(f"[VRAM] 起動前の空き {free:g} MiB / 設定時の保守見積 {required:.0f} MiB。")
                if verified_baseline is not None:
                    # Do not derate below the v0.2.0 verified 12.5 GiB baseline (reference Fmin already includes desktop D_ref).
                    if not is_auto and cache <= verified_baseline:
                        safe_cache = cache
                    else:
                        safe_cache = max(target_cache, min(cache, verified_baseline))
                else:
                    safe_cache = target_cache
    elif free is not None and 23000 <= total < 28000:
        required = (_base_budget_gib(model, batch, primary) - 1.50 + _kv_budget_gib(ctx, kv) + cache) * 1024
        if free < required:
            # For 24GB presets, allow at most one quarter-GiB transient derating and warn without refusing launch.
            derated = round(CACHE_24G[model] - 0.25, 8)
            safe_cache = max(min(cache, derated), round(cache - 0.25, 8)) if cache > derated else cache
            print(f"[VRAM] 24GB 帯の空き {free:g} MiB が起動時目安 {required:.0f} MiB を下回っています（警告のみで起動継続）。")
    if safe_cache <= 0:
        print("[VRAM] 起動前の空き VRAM がキャッシュの最小予算を下回っています。")
        return None
    if safe_cache < cache:
        print(f"[VRAM] 今回の起動のみ Cache を {cache:g} → {safe_cache:g} GiB に下げました。")
        return {**settings, "cache_gib": safe_cache}
    return settings


def recommend_settings_for_hardware(
    settings: dict[str, Any],
    gpus: list[dict[str, Any]] | None = None,
    *,
    preserve_ready_model: bool = True,
    profile: str = "standard",
    selected_model: str | None = None,
    total_ram_gib: float | None = None,
    pack_status=None,
) -> tuple[dict[str, Any], str]:
    """Choose the model and reserve FastPF cache before allocating the legacy tiers' KV budget."""
    if gpus is None:
        gpus = detect_gpus()
    primary = select_primary_gpu(gpus)
    tot_ram = detect_memory_gib()[0] if total_ram_gib is None else total_ram_gib
    pack_status = pack_ready_status if pack_status is None else pack_status
    updated = dict(settings)
    updated["hardware_calibrated"] = True
    updated["fast_prefill"] = "auto"
    updated["v100_experts"] = "auto"
    cur_mk = normalize_model_key(settings.get("model_key", "iq2"))
    cur_src = str(settings.get("model_source", "huihui")).strip().lower()

    if primary is None:
        rec_mk = "iq2"
        updated["context"] = 131072
        updated["kv_cache_quant"] = "q8"
        updated["cache_gib"] = 4.2
        updated["max_batch"] = 256
        if selected_model is not None:
            updated["model_key"] = selected_model
        elif preserve_ready_model:
            if pack_status(cur_mk, cur_src)[0]:
                updated["model_key"] = cur_mk
            else:
                alt_mk = "iq3" if cur_mk == "iq2" else "iq2"
                updated["model_key"] = alt_mk if pack_status(alt_mk, cur_src)[0] else rec_mk
        else:
            updated["model_key"] = rec_mk
        mark_manual(updated)
        return updated, "[警告] 対応 GPU (CC >= 7.0) が未検出のため安全プリセット (128K / KV: Q8 / Cache 4.2 GiB) を設定しました。"

    vram_mib = int(primary.get("vram_mib", 0))
    vram_gib = vram_mib / 1024.0
    gpu_name = primary.get("name", "GPU")
    fastpf_capable = is_fastpf_gpu_supported(primary)
    vram_warn = ""
    model_note = ""

    # Step 0: Determine target model_key (preserving already-downloaded model when preserve_ready_model=True)
    ideal_mk = "iq3" if vram_mib >= 23000 else "iq2"
    if selected_model is not None:
        chosen_mk = selected_model
    elif preserve_ready_model:
        ideal_ready = pack_status(ideal_mk, cur_src)[0]
        cur_ready = pack_status(cur_mk, cur_src)[0]
        if cur_ready and (not ideal_ready or cur_mk != ideal_mk):
            chosen_mk = cur_mk
            if cur_mk != ideal_mk:
                model_note = f"\n  [補足] 導入済みの {cur_mk.upper()} を維持しました（推奨モデル {ideal_mk.upper()} は未導入または別選択）。"
        elif ideal_ready:
            chosen_mk = ideal_mk
        else:
            alt_mk = "iq2" if ideal_mk == "iq3" else "iq3"
            chosen_mk = alt_mk if pack_status(alt_mk, cur_src)[0] else ideal_mk
    else:
        chosen_mk = ideal_mk
    updated["model_key"] = chosen_mk

    # Step 1: Reserve the model/runtime footprint and the tier's Fast Prefill cache.
    max_batch = 2048 if vram_mib >= 28000 else 128 if vram_mib < 19000 and chosen_mk == "iq3" else 256
    base_gib = _base_budget_gib(chosen_mk, max_batch, primary)
    promoted = _measured_32g(primary) and cur_src == "huihui" and _free_vram_mib(primary) is not None
    effective_profile = profile if promoted else "standard"
    if profile == "speed" and not promoted:
        vram_warn = "\n  [補足] 速度優先は空き VRAM を取得できる 32GB (CC 12.0) の Huihui パック向けです。標準設定を適用します。"
    elif _measured_32g(primary) and cur_src == "huihui" and not promoted:
        vram_warn = "\n  [VRAM] 空き VRAM を取得できないため、32GB の増量設定を保留します。"

    # 16 GB class GPUs (e.g. RTX 4080/5080) report ~16,303 MiB (~15.92 GiB).
    # Below 15,800 MiB (~15.43 GiB), Fast Prefill's minimum cache + base + KV cannot fit safely.
    if vram_mib < 15800:
        tier = "16GB 未満 (非推奨)"
        updated["context"] = 32768
        updated["kv_cache_quant"] = "q4"
        updated["cache_gib"] = 1.5
        updated["max_batch"] = 128
        updated["fast_prefill"] = "off"
        vram_warn = (
            f"\n  [警告] VRAM {vram_gib:.1f} GiB は最小推奨 (16 GiB クラス / Fast Prefill 下限) 未満です。"
            "Fast Prefill を無効化した最小設定にしましたが、OOM の可能性が高いため 16 GiB 以上の GPU を推奨します。"
        )
        alloc_note = "Step1 FastPF確保: 不可 (16 GiB クラス未満のため OFF) → Step2 最小構成: 32K / KV: Q4"
    else:
        require_q4_at_128k = False
        if promoted:
            tier = "32GB クラス (CC 12.0)"
            cache_gib = CACHE_32G[effective_profile][chosen_mk]
            max_fastpf_ctx = 262144
        elif vram_mib >= 28000:
            tier = "32GB クラス"
            cache_gib = 12.5
            max_fastpf_ctx = 262144
        elif vram_mib >= 23000:
            tier = "24GB クラス"
            # Verified 3-run settings: IQ3=8.0 GiB / IQ2=9.0 GiB -> 256K FP16 + 2-pass FastPF with >1.0 GiB free.
            cache_gib = CACHE_24G[chosen_mk]
            max_fastpf_ctx = 262144
        elif vram_mib >= 19000:
            tier = "20GB クラス"
            cache_gib = 5.5 if chosen_mk == "iq3" else 6.0
            max_fastpf_ctx = 131072 if chosen_mk == "iq3" else 262144
        else:
            tier = "16GB クラス"
            # Verified 3-run settings:
            #   IQ3: 128K / KV: Q4 / batch=128 / cache=3.4 GiB (7-pass FastPF, >1.0 GiB free)
            #   IQ2: 128K / KV: Q8 / batch=256 / cache=3.8 GiB (5-pass FastPF, >1.3 GiB free)
            cache_gib = 3.4 if chosen_mk == "iq3" else 3.8
            max_fastpf_ctx = 131072
            require_q4_at_128k = (chosen_mk == "iq3")

        # Step 2: Choose a KV layout within the same installed-VRAM budget used by the edit and launch paths.
        rem_for_kv_gib = vram_gib - base_gib - cache_gib
        candidates = [
            (262144, "fp16"), (262144, "q8"), (131072, "q8"), (131072, "q4"),
            (98304, "q8"), (65536, "q8"), (65536, "q4"), (32768, "q4"),
        ]
        chosen_ctx = chosen_kv = chosen_kv_gib = None
        if promoted:
            chosen_ctx = 262144
            chosen_kv = "q8" if effective_profile == "speed" else "fp16"
            cache_gib = min(cache_gib, budget_limit_gib(chosen_mk, chosen_kv, chosen_ctx, max_batch, primary))
            rem_for_kv_gib = vram_gib - base_gib - cache_gib
            chosen_kv_gib = _kv_budget_gib(chosen_ctx, chosen_kv)
        else:
            for ctx_c, kv_c in candidates:
                if fastpf_capable and ctx_c > max_fastpf_ctx:
                    continue
                if require_q4_at_128k and ctx_c >= 131072 and kv_c != "q4":
                    continue
                if cache_gib <= budget_limit_gib(chosen_mk, kv_c, ctx_c, max_batch, primary):
                    chosen_ctx, chosen_kv = ctx_c, kv_c
                    chosen_kv_gib = _kv_budget_gib(ctx_c, kv_c)
                    break

        if chosen_ctx is None:
            # Defensive fallback: never emit a negative-headroom config.
            updated["context"] = 32768
            updated["kv_cache_quant"] = "q4"
            updated["cache_gib"] = max(1.5, round(max(0.0, vram_gib - base_gib - 0.20), 1))
            updated["max_batch"] = 128
            updated["fast_prefill"] = "off"
            vram_warn += (
                f"\n  [警告] VRAM {vram_gib:.1f} GiB で {chosen_mk.upper()} の Fast Prefill 余裕が不足するため、"
                "安全側へフォールバック (FastPF OFF / 32K / KV: Q4) しました。"
            )
            alloc_note = f"Step1 FastPF確保: 余裕不足 ({rem_for_kv_gib:.2f} GiB) → 安全フォールバック 32K / KV: Q4"
        else:
            updated["context"] = chosen_ctx
            updated["kv_cache_quant"] = chosen_kv
            updated["cache_gib"] = cache_gib
            updated["max_batch"] = max_batch
            updated["fast_prefill"] = "auto"
            fpf_label = (
                f"FastPF優先確保 {cache_gib} GiB (CC {primary.get('compute_cap')})"
                if fastpf_capable
                else f"Cache {cache_gib} GiB (CC {primary.get('compute_cap')} は FastPF 非対応のため自動OFF)"
            )
            alloc_note = (
                f"Step1 {fpf_label} → Step2 搭載VRAM残余 {rem_for_kv_gib:.2f} GiB から "
                f"{chosen_ctx // 1024}K / KV: {chosen_kv.upper()} (KV目安 {chosen_kv_gib:.2f} GiB) を選択"
            )
            free_mib = _free_vram_mib(primary)
            need_mib = (_reference_peak_mib(chosen_mk, chosen_kv, chosen_ctx, max_batch, cache_gib) + REFERENCE_MARGIN_MIB
                        if promoted else ((base_gib - 1.50) + cache_gib + chosen_kv_gib) * 1024)
            if free_mib is not None and free_mib < need_mib:
                vram_warn += (
                    f"\n  [VRAM] 現在の空き {free_mib:.0f} MiB / 起動時目安 {need_mib:.0f} MiB。"
                    "起動時に空き VRAM を再確認します。"
                )

    record_auto_profile(updated, effective_profile, primary)
    profile_note = ""
    if promoted:
        profile_note = "速度優先 (Q8+v2_q)" if effective_profile == "speed" else "標準 (FP16)"
        profile_note = f"\n  プロファイル: {profile_note} | FastPF 想定パス数 1/1/2/4 (16K/32K/128K/256K)"

    ram_note = ""
    if tot_ram > 0:
        if updated["model_key"] == "iq3" and tot_ram < 120.0:
            ram_note = f"\n  [補足] システム RAM が {tot_ram:.0f} GiB のため、メモリ不足になる場合は IQ2 へ切り替えてください (IQ3 推奨 128 GiB)。"
        elif updated["model_key"] == "iq2" and tot_ram < 108.0:
            ram_note = f"\n  [補足] システム RAM が {tot_ram:.0f} GiB です (IQ2 推奨 108 GiB 以上)。ページファイル拡張またはメモリ増設を推奨します。"

    ctx_k = updated["context"] // 1024
    msg = (
        f"[自動推奨設定を適用] {gpu_name} ({vram_gib:.1f} GiB → {tier})\n"
        f"  配分  : {alloc_note}\n"
        f"  設定  : モデル={updated['model_key'].upper()} | コンテキスト={ctx_k}K ({updated['context']}) | "
        f"KV={updated['kv_cache_quant'].upper()} | VRAM Cache={updated['cache_gib']} GiB | "
        f"max_batch={updated['max_batch']} | FastPF={updated['fast_prefill']}"
        f"{profile_note}{model_note}{vram_warn}{ram_note}"
    )
    return updated, msg


def ensure_hardware_calibrated(settings: dict[str, Any], gpus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run first-time hardware auto-recommendation if user_settings.json is absent or not yet calibrated."""
    if not settings.get("hardware_calibrated"):
        settings, init_msg = recommend_settings_for_hardware(settings, gpus=gpus, preserve_ready_model=True)
        save_settings(settings)
        print("\n" + init_msg)
    return settings


def choose_recommended_settings(settings: dict[str, Any], gpus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    answer = input("1=標準 (FP16) / 2=速度優先 (Q8+v2_q) [1]: ").strip()
    if answer not in ("", "1", "2"):
        print("キャンセルしました。")
        return settings
    updated, message = recommend_settings_for_hardware(settings, gpus, profile="speed" if answer == "2" else "standard")
    print("\n" + message)
    return updated


def edit_settings_menu(settings: dict[str, Any]) -> dict[str, Any]:
    while True:
        kvq = str(settings.get("kv_cache_quant", "fp16")).lower()
        print("\n" + "=" * 72)
        print("  設定変更メニュー (変更は config/user_settings.json に保存されます)")
        print("=" * 72)
        mk_safe = normalize_model_key(settings.get("model_key", "iq2"))
        settings["model_key"] = mk_safe
        print(f"  [1] モデル選択        : {mk_safe.upper()} ({MODEL_SPECS[mk_safe]['display']})")
        print(f"  [2] コンテキスト長    : {settings['context']} tokens ({settings['context'] // 1024}K)")
        print(f"  [Q] KVキャッシュ量子化: {kvq.upper()}  (fp16=無劣化 / q8=省VRAM+高速 / q4=最小VRAM)")
        print(f"  [3] Temperature       : {settings['temperature']}  (0 = greedy / 推奨 1.0 or 0.6)")
        print(f"  [4] top_p             : {settings['top_p']}  (0 < top_p <= 1.0)")
        print(f"  [5] top_k             : {settings['top_k']}  (1 .. 64)")
        print(f"  [6] VRAM Cache (GiB)  : {settings['cache_gib']}  (32GB CC 12.0 標準 IQ3: 12.5 / IQ2: 14.25)")
        print(f"  [7] Host / Port       : {settings['host']}:{settings['port']}")
        print(f"  [8] Fast Prefill      : {settings['fast_prefill']}  (auto / on / off)")
        print(f"  [9] V100 併用         : {settings['v100_experts']}  (auto / 0=OFF / -1=自動充填)")
        print(f"  [V] Vision 画像入力   : {settings['vision_enabled']}  (auto / on / off)")
        print(f"  [K] API キー          : {'設定済み' if settings.get('api_key') else '未設定 (localhost 専用推奨)'}")
        print("  [Z] 推奨設定 (標準 / 速度優先)")
        print("  [R] デフォルト設定にリセット")
        print("  [0] メインメニューへ戻る")
        print("=" * 72)
        ch = input("変更する項目を選んでください: ").strip().lower()
        if ch in ("0", ""):
            return settings
        previous = dict(settings)
        if ch == "1":
            val = input("モデルを選択 (1=IQ2 [高速・省メモリ], 2=IQ3 [高精度]): ").strip()
            if val in ("1", "iq2"):
                settings["model_key"] = "iq2"
            elif val in ("2", "iq3"):
                settings["model_key"] = "iq3"
            else:
                print("キャンセルしました。")
                continue
        elif ch == "2":
            print("プリセット: [1] 32K (32768)  [2] 64K (65536)  [3] 96K (98304)  [4] 128K (131072)  [5] 256K (262144)  または数値を直接入力")
            print("Q8+v2_q の速度優先を選ぶには [Z] を使ってください。")
            val = input("コンテキスト長: ").strip().lower()
            presets = {
                "1": 32768, "32k": 32768,
                "2": 65536, "64k": 65536,
                "3": 98304, "96k": 98304,
                "4": 131072, "128k": 131072,
                "5": 262144, "256k": 262144,
            }
            try:
                ctx = presets[val] if val in presets else int(val)
                if not (4096 <= ctx <= 262144):
                    raise ValueError("4096..262144 の範囲で指定してください")
                if ctx % 4 != 0:
                    raise ValueError("コンテキスト長は 4 の倍数で指定してください")
                if ctx < 8192 and settings.get("fast_prefill", "auto") != "off":
                    print("[補足] 8192 未満では Fast Prefill は自動無効になります。")
                settings["context"] = ctx
            except Exception as exc:
                print(f"[ERROR] {exc}")
                continue
        elif ch == "q":
            val = input("KV キャッシュ量子化を選択 (1=fp16 [無劣化], 2=q8 [推奨・省VRAM+高速], 3=q4 [最小VRAM]): ").strip().lower()
            kv_map = {"1": "fp16", "fp16": "fp16", "2": "q8", "q8": "q8", "3": "q4", "q4": "q4"}
            if val in kv_map:
                settings["kv_cache_quant"] = kv_map[val]
            else:
                print("fp16 / q8 / q4 (または 1/2/3) のいずれかを入力してください。")
                continue
        elif ch == "z":
            updated = choose_recommended_settings(settings)
            if updated is settings:
                continue
            settings = updated
        elif ch == "3":
            try:
                t = float(input("Temperature (0.0=greedy, 例: 1.0 / 0.7 / 0.6): ").strip())
                if t < 0.0 or t > 5.0:
                    raise ValueError("0.0..5.0 の範囲で指定してください")
                settings["temperature"] = t
            except Exception as exc:
                print(f"[ERROR] {exc}")
                continue
        elif ch == "4":
            try:
                tp = float(input("top_p (0.01 .. 1.0, 例: 0.95): ").strip())
                if not (0.0 < tp <= 1.0):
                    raise ValueError("0 < top_p <= 1.0 の範囲で指定してください")
                settings["top_p"] = tp
            except Exception as exc:
                print(f"[ERROR] {exc}")
                continue
        elif ch == "5":
            try:
                tk = int(input("top_k (1 .. 64, 例: 40): ").strip())
                if not (1 <= tk <= 64):
                    raise ValueError("1..64 の整数で指定してください")
                settings["top_k"] = tk
            except Exception as exc:
                print(f"[ERROR] {exc}")
                continue
        elif ch == "6":
            try:
                cg = float(input("VRAM Expert Cache GiB (例: 12.5 / 8.0 / 6.0 / 3.0): ").strip())
                if not (0.5 <= cg <= 80.0):
                    raise ValueError("0.5..80.0 の範囲で指定してください")
                settings["cache_gib"] = cg
            except Exception as exc:
                print(f"[ERROR] {exc}")
                continue
        elif ch == "7":
            h = input(f"Host (現在 {settings['host']}, Enter で維持, LAN 公開は 0.0.0.0): ").strip()
            if h:
                settings["host"] = h
                if h not in ("127.0.0.1", "localhost", "::1") and not settings.get("api_key"):
                    print("[注意] 外部公開 (非 localhost) には API キーが必要です。")
                    k = input("API キーを今設定してください (空Enter の場合は無認証 LAN 公開の確認へ進みます): ").strip()
                    if k:
                        settings["api_key"] = k
                        settings["allow_unauthenticated_lan"] = False
                    else:
                        yn = input("API キーなしで LAN 公開を明示許可しますか？ (非推奨) [y/N]: ").strip().lower()
                        if yn == "y":
                            settings["allow_unauthenticated_lan"] = True
                        else:
                            print("安全のため Host を 127.0.0.1 のまま維持します。")
                            settings["host"] = "127.0.0.1"
                            settings["allow_unauthenticated_lan"] = False
                elif h in ("127.0.0.1", "localhost", "::1"):
                    settings["allow_unauthenticated_lan"] = False
            p = input(f"Port (現在 {settings['port']}, Enter で維持): ").strip()
            if p:
                try:
                    pi = int(p)
                    if not (1024 <= pi <= 65535):
                        raise ValueError("1024..65535 で指定してください")
                    settings["port"] = pi
                except Exception as exc:
                    print(f"[ERROR] {exc}")
                    continue
        elif ch == "8":
            v = input("Fast Prefill (auto / on / off): ").strip().lower()
            if v in ("auto", "on", "off"):
                settings["fast_prefill"] = v
            else:
                print("auto / on / off のいずれかを入力してください。")
                continue
        elif ch == "9":
            v = input("V100 併用 (auto / 0=OFF / -1=自動充填 / 数値): ").strip().lower()
            if v == "auto":
                settings["v100_experts"] = "auto"
            else:
                try:
                    settings["v100_experts"] = int(v)
                except ValueError:
                    print("auto または整数を入力してください。")
                    continue
        elif ch == "v":
            v = input("Vision 画像入力 (auto / on / off): ").strip().lower()
            if v in ("auto", "on", "off"):
                settings["vision_enabled"] = v
            else:
                print("auto / on / off のいずれかを入力してください。")
                continue
        elif ch == "k":
            v = input("API キー (空Enter で解除): ").strip()
            settings["api_key"] = v
            if v:
                settings["allow_unauthenticated_lan"] = False
        elif ch == "r":
            preserved_source = str(settings.get("model_source", "huihui"))
            base = dict(DEFAULT_SETTINGS)
            base["model_source"] = preserved_source
            settings, msg = recommend_settings_for_hardware(base, preserve_ready_model=True)
            print("デフォルト設定へリセットし、この PC 向けの推奨値を適用しました。")
            print(msg)
        else:
            print("無効な選択です。")
            continue
        if ch in ("1", "2", "q", "6"):
            gpus = detect_gpus()
            primary = select_primary_gpu(gpus)
            if ch == "1" and settings["model_key"] != previous["model_key"] and matching_auto_profile(previous, primary):
                replacement, msg = recommend_settings_for_hardware(
                    settings, gpus, profile=previous["auto_profile"]["profile"], selected_model=settings["model_key"],
                )
                _apply_recalculated_preset(settings, replacement)
                print("[VRAM] モデルの変更に合わせて自動プリセットを再計算しました。")
                print(msg)
            if not enforce_vram_budget(settings, gpus):
                settings = previous
                continue
        settings["hardware_calibrated"] = True
        save_settings(settings)
        print("[保存完了] config/user_settings.json を更新しました。")


def _create_win_kill_job() -> int | None:
    """Create a Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so descendants never outlive the server."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetInformationJobObject.restype = ctypes.c_int

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            kernel32.CloseHandle(ctypes.c_void_p(job))
            return None
        return int(job)
    except Exception:
        return None


def _assign_win_job(job: int | None, proc: subprocess.Popen[str]) -> bool:
    if os.name != "nt" or not job:
        return False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        return bool(kernel32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(proc._handle))))
    except Exception:
        return False


def _close_win_job(job: int | None, *, terminate: bool = False) -> None:
    if os.name != "nt" or not job:
        return
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if terminate:
            kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.TerminateJobObject.restype = ctypes.c_int
            kernel32.TerminateJobObject(ctypes.c_void_p(job), 1)
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        kernel32.CloseHandle(ctypes.c_void_p(job))
    except Exception:
        pass


def _rotate_log_if_needed(path: Path, max_bytes: int = 10 * 1024 * 1024, backups: int = 3, *, force: bool = False) -> bool:
    """Rotate server log file when it exceeds max_bytes (or when force=True). Returns False if rename failed."""
    try:
        if not path.is_file():
            return True
        if not force and path.stat().st_size < max_bytes:
            return True
        for idx in range(backups, 0, -1):
            src = path if idx == 1 else path.with_name(f"{path.name}.{idx - 1}")
            dst = path.with_name(f"{path.name}.{idx}")
            if src.is_file():
                try:
                    src.replace(dst)
                except OSError:
                    if idx == 1:
                        return False
        return not path.is_file()
    except OSError:
        return False


def _append_server_log(path: Path, text: str, *, max_bytes: int = 10 * 1024 * 1024, backups: int = 3) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = text if text.endswith("\n") else text + "\n"
        raw = payload.encode("utf-8", errors="replace")
        if path.is_file() and path.stat().st_size + len(raw) > max_bytes:
            if not _rotate_log_if_needed(path, max_bytes=max_bytes, backups=backups, force=True):
                return
        if len(raw) > max_bytes:
            raw = raw[:max_bytes]
            payload = raw.decode("utf-8", errors="ignore")
        with path.open("a", encoding="utf-8", errors="replace", newline="\n") as fh:
            fh.write(payload)
    except OSError:
        pass


def record_launch_headroom(
    log: Path, offset: int, saved: dict[str, Any], running: dict[str, Any], gpus: list[dict[str, Any]],
) -> str | None:
    """Read only this launch's appended diagnostics and apply one reduction for the next launch."""
    try:
        with log.open("rb") as stream:
            stream.seek(offset)
            for raw_line in stream:
                if raw_line.startswith(b"INFO ") and (reason := vram_headroom_low(raw_line.decode("utf-8", "replace"))):
                    break
            else:
                return None
    except OSError:
        return None
    primary = select_primary_gpu(gpus)
    current = load_settings(gpus)
    running_cache = float(running["cache_gib"])
    reduced = round(running_cache - 0.25, 8)
    floor = 2.6
    if _measured_32g(primary):
        model, kv, _, _ = _settings_budget(running, primary)
        floor = CACHE_32G_FLOOR.get(kv, {}).get(model, floor)
    elif primary and 23000 <= primary.get("vram_mib", 0) < 28000:
        floor = CACHE_24G[running["model_key"]] - 0.25
    warning = f"[VRAM] vram_headroom_low=1 reason={reason}"
    if reduced < floor:
        return f"{warning}。FastPF のキャッシュ下限に達しています。"
    if matching_auto_profile(saved, primary) and current.get("auto_profile") == saved["auto_profile"] and (
        current.get("model_source") == saved.get("model_source")
    ):
        current["cache_gib"] = reduced
        record_auto_profile(current, saved["auto_profile"]["profile"], primary)
        save_settings(current)
        saved.update(cache_gib=reduced, auto_profile=current["auto_profile"])
        return f"{warning}。次回起動用に Cache を {running_cache:g} → {reduced:g} GiB に下げました。"
    return f"{warning}。次回起動前に Cache {reduced:g} GiB を検討してください。"


def prepare_runtime_settings(settings: dict[str, Any], gpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    before = dict(settings)
    if not enforce_vram_budget(settings, gpus):
        return None
    if settings != before and SETTINGS_PATH.is_file():
        save_settings(settings)
    return apply_launch_vram_gate(settings, select_primary_gpu(gpus))


def start_server(settings: dict[str, Any], *, mock: bool = False) -> int:
    gpus = detect_gpus()
    saved_settings = settings
    if not mock:
        calibrated = ensure_hardware_calibrated(settings, gpus=gpus)
        settings.update(calibrated)
        running = prepare_runtime_settings(settings, gpus)
        if running is None:
            return 1
        settings = running
    model_key = normalize_model_key(settings.get("model_key", "iq2"))
    model_source = str(settings.get("model_source", "huihui")).strip().lower()
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    server_log_path = logs_dir / f"server-{model_key}.log"
    _rotate_log_if_needed(server_log_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not mock:
        ok, msg = pack_ready_status(model_key, model_source)
        if not ok:
            err_msg = f"[ERROR] モデル ({model_key.upper()} / {model_source}) の準備が完了していません: {msg}"
            print(f"\n{err_msg}")
            print("        先に 1_download_model.bat を実行してモデルをダウンロードしてください。")
            print(f"        ログ出力先: {server_log_path}")
            _append_server_log(server_log_path, f"[{ts}] {err_msg}")
            return 1
        exe_path = resolve_engine_exe()
        if not exe_path.is_file():
            err_msg = f"[ERROR] エンジン実行ファイルが見つかりません: {exe_path}"
            print(f"\n{err_msg}")
            print("        先に 0_build_windows.cmd を実行してビルドしてください。")
            print(f"        ログ出力先: {server_log_path}")
            _append_server_log(server_log_path, f"[{ts}] {err_msg}")
            return 1

    runtime_cfg, notes = build_runtime_config(settings, gpus=gpus)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_CONFIG_PATH.write_text(json.dumps(runtime_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    child_env = os.environ.copy()
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    child_env["PYTHONUNBUFFERED"] = "1"
    cuda_bins: list[str] = []
    cuda_path_env = os.environ.get("CUDA_PATH")
    if cuda_path_env:
        cb = Path(cuda_path_env) / "bin"
        if (cb / "cublasLt64_12.dll").is_file() or (cb / "cudart64_12.dll").is_file():
            cuda_bins.append(str(cb))
    extra_bins = (
        [str(ROOT / "prebuilt" / "fastpf"), str(resolve_engine_exe().parent), str(ROOT / "build")]
        + cuda_bins
        + [str(p) for p in find_nvidia_pip_bins()]
    )
    child_env["PATH"] = os.pathsep.join(extra_bins + [child_env.get("PATH", "")])
    child_env["PYTHONPATH"] = str(ROOT) + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")

    cmd = [
        sys.executable, "-u", "-m", "serve.server",
        "--engine", "mock" if mock else "seidan",
        "--config", str(ACTIVE_CONFIG_PATH),
        "--host", str(runtime_cfg["host"]),
        "--port", str(runtime_cfg["port"]),
    ]

    kvq = str(settings.get("kv_cache_quant", "fp16")).upper()
    engine_log_path = Path(runtime_cfg["log"])
    metrics_log_path = Path(runtime_cfg["metrics_jsonl"])
    try:
        engine_log_offset = engine_log_path.stat().st_size
    except FileNotFoundError:
        engine_log_offset = 0
    except OSError:
        engine_log_offset = None
    banner = (
        f"=== Seidan API Server Start [{ts}] ===\n"
        f"  mode={('mock' if mock else 'seidan')} model={runtime_cfg['model_name']} ({model_key.upper()}) "
        f"context={settings['context']} kv={kvq} cache_gib={settings['cache_gib']} "
        f"v100={notes['v100']} fastpf={notes['fastpf']} vision={notes['vision']} kda={notes['kda']} "
        f"bind=http://{runtime_cfg['host']}:{runtime_cfg['port']}/v1\n"
        f"  engine_log={engine_log_path} | metrics_jsonl={metrics_log_path}\n"
    )
    print("\n" + "=" * 72)
    print("  Seidan API サーバを起動します (停止: Ctrl+C)")
    print("=" * 72)
    print(f"  モデル        : {runtime_cfg['model_name']} ({model_key.upper()})")
    print(f"  コンテキスト  : {settings['context']} tokens ({settings['context'] // 1024}K) | KVキャッシュ: {kvq}")
    print(f"  サンプリング  : temp={runtime_cfg['sampling']['temperature']}, top_p={runtime_cfg['sampling']['top_p']}, top_k={runtime_cfg['sampling']['top_k']}")
    print(f"  V100 / FastPF : V100={notes['v100']} | FastPF={notes['fastpf']}")
    print(f"  Vision / KDA  : {notes['vision']} | KDA={notes['kda']}")
    print(f"  Prefix Cache  : {notes.get('prefix_cache', '-')}")
    print(f"  API URL       : http://{runtime_cfg['host']}:{runtime_cfg['port']}/v1")
    print(f"  サーバログ    : {server_log_path}")
    print(f"  エンジンログ  : {engine_log_path}")
    print("=" * 72 + "\n", flush=True)

    max_log_bytes = 10 * 1024 * 1024
    secret_keys = sorted(
        {
            s for s in (
                str(runtime_cfg.get("api_key") or ""),
                os.environ.get("SEIDAN_API_KEY", ""),
                os.environ.get("SPARSION_API_KEY", ""),
                os.environ.get("STRATA_API_KEY", ""),
            )
            if s
        },
        key=len,
        reverse=True,
    )

    def _mask_secret(text: str) -> str:
        for sk in secret_keys:
            text = text.replace(sk, "[REDACTED_API_KEY]")
        return text

    log_fh = None
    log_write_failed = False
    try:
        log_fh = server_log_path.open("a", encoding="utf-8", errors="replace", newline="\n")
        header_txt = "\n" + banner
        header_bytes = len(header_txt.encode("utf-8", errors="replace"))
        cur_size = log_fh.tell()
        if cur_size > 0 and cur_size + header_bytes > max_log_bytes:
            log_fh.close()
            log_fh = None
            if not _rotate_log_if_needed(server_log_path, max_bytes=max_log_bytes, backups=3, force=True):
                print(
                    f"[警告] サーバログ ({server_log_path}) が他プロセスで参照中のためローテーションできません。"
                    "上限保護のためファイル出力をスキップし、コンソール出力のみで継続します。",
                    flush=True,
                )
                log_write_failed = True
            else:
                log_fh = server_log_path.open("a", encoding="utf-8", errors="replace", newline="\n")
        if log_fh is not None:
            log_fh.write(header_txt)
            log_fh.flush()
    except OSError as exc:
        print(f"[警告] サーバログを開けませんでした ({server_log_path}: {type(exc).__name__}: {exc})。コンソール出力のみで継続します。", flush=True)
        log_fh = None
        log_write_failed = True

    job_handle = _create_win_kill_job()
    if os.name == "nt" and not job_handle:
        print("[警告] Windows Job Object の作成に失敗しました。ウィンドウの × ボタンではなく Ctrl+C で終了してください。", flush=True)
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if job_handle and not _assign_win_job(job_handle, proc):
            _close_win_job(job_handle, terminate=False)
            job_handle = None
            print("[警告] Windows Job Object への子プロセス割り当てに失敗しました。停止時は Ctrl+C での終了を推奨します。", flush=True)
    except OSError as exc:
        _close_win_job(job_handle, terminate=False)
        job_handle = None
        err_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        err_line = f"[{err_ts}] [ERROR] サーバプロセスの起動に失敗しました: {type(exc).__name__}: {exc}"
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass
            log_fh = None
        if not log_write_failed:
            _append_server_log(server_log_path, err_line, max_bytes=max_log_bytes)
        print(f"\n{err_line}")
        print(f"        サーバログ: {server_log_path}")
        return 1

    def _write_log_chunk(chunk: str) -> None:
        nonlocal log_fh, log_write_failed
        if log_fh is None or log_write_failed:
            return
        try:
            raw_bytes = chunk.encode("utf-8", errors="replace")
            pos = 0
            total = len(raw_bytes)
            while pos < total:
                cur_size = log_fh.tell()
                rem_cap = max_log_bytes - cur_size
                if rem_cap <= 0 or (cur_size > 0 and total - pos > rem_cap):
                    log_fh.flush()
                    log_fh.close()
                    log_fh = None
                    if not _rotate_log_if_needed(server_log_path, max_bytes=max_log_bytes, backups=3, force=True):
                        log_write_failed = True
                        print(
                            "[警告] サーバログが他プロセスで参照中のためローテーションできません。"
                            "上限保護のためファイル出力を停止し、コンソール出力のみで継続します。",
                            file=sys.stderr,
                            flush=True,
                        )
                        return
                    log_fh = server_log_path.open("a", encoding="utf-8", errors="replace", newline="\n")
                    cur_size = log_fh.tell()
                    rem_cap = max_log_bytes - cur_size
                    if rem_cap <= 0:
                        log_write_failed = True
                        log_fh.close()
                        log_fh = None
                        return
                take = min(total - pos, max(1, rem_cap))
                # Avoid splitting a multi-byte UTF-8 sequence when slicing an oversized single line.
                end = pos + take
                while end < total and (raw_bytes[end] & 0xC0) == 0x80 and end > pos:
                    end -= 1
                if end == pos:
                    end = pos + take
                part_txt = raw_bytes[pos:end].decode("utf-8", errors="replace")
                log_fh.write(part_txt)
                log_fh.flush()
                pos = end
        except OSError as exc:
            log_write_failed = True
            print(f"[警告] サーバログ書き込みエラー ({type(exc).__name__}: {exc})。コンソール出力のみで継続します。", file=sys.stderr, flush=True)
            if log_fh is not None:
                try:
                    log_fh.close()
                except OSError:
                    pass
                log_fh = None

    def _stop_child(wait_first_s: float = 0.0) -> None:
        nonlocal job_handle
        if proc is not None and proc.poll() is None and wait_first_s > 0:
            try:
                proc.wait(timeout=wait_first_s)
            except Exception:
                pass
        if job_handle:
            # Kernel-enforced termination of the entire process tree, including grandchildren whose parent already exited.
            _close_win_job(job_handle, terminate=True)
            job_handle = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
        if proc is None or proc.poll() is not None:
            return
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                proc.wait(timeout=3)
                return
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=5)
            return
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass

    rc = 1
    report_headroom = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            safe_line = _mask_secret(line)
            sys.stdout.write(safe_line)
            sys.stdout.flush()
            _write_log_chunk(safe_line)
        rc = proc.wait()
        report_headroom = rc == 0
        end_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _write_log_chunk(f"[{end_ts}] === Seidan API Server Exited (rc={rc}) ===\n")
    except KeyboardInterrupt:
        # Give serve/server.py (which also receives Console Ctrl+C) up to 10 s for graceful engine & metrics shutdown.
        _stop_child(wait_first_s=10.0)
        report_headroom = True
        stop_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _write_log_chunk(f"[{stop_ts}] [STOP] ユーザー操作 (Ctrl+C) によりサーバを終了しました。\n")
        print("\n[停止] ユーザー操作によりサーバを終了しました。")
        return 0
    finally:
        _stop_child(wait_first_s=0.0)
        if not mock and report_headroom and engine_log_offset is not None:
            try:
                headroom_message = record_launch_headroom(engine_log_path, engine_log_offset, saved_settings, settings, gpus)
                if headroom_message:
                    print(headroom_message)
                    _write_log_chunk(headroom_message + "\n")
            except OSError as exc:
                print(f"[VRAM] 次回起動用の設定を保存できませんでした ({type(exc).__name__})。")
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass

    if rc != 0:
        print("\n" + "!" * 72)
        print(f"  [ERROR] サーバが異常終了しました (終了コード: {rc})")
        print("  原因確認・エラー報告には以下のログファイルを参照してください:")
        print(f"    1. API サーバログ (起動・Python側例外) : {server_log_path}")
        print(f"    2. エンジンログ   (モデル読込・Vision) : {engine_log_path}")
        print(f"    3. メトリクスログ (リクエスト err_code): {metrics_log_path}")
        print("!" * 72)
    return rc


def interactive_main() -> int:
    settings = load_settings()
    settings = ensure_hardware_calibrated(settings)
    while True:
        gpus = detect_gpus()
        mk = normalize_model_key(settings.get("model_key", "iq2"))
        msrc = str(settings.get("model_source", "huihui")).strip().lower()
        ok, mstatus = pack_ready_status(mk, msrc)
        _, notes = build_runtime_config(settings, gpus=gpus)
        gpu_summary = ", ".join(f"{g['name']} ({g['vram_mib']//1024}GB)" for g in gpus) if gpus else "未検出"
        kvq = str(settings.get("kv_cache_quant", "fp16")).upper()
        print("\n" + "=" * 72)
        print("  Seidan API Server Launcher")
        print("=" * 72)
        print(f"  ルート      : {ROOT}")
        print(f"  検出 GPU    : {gpu_summary}")
        print(f"  選択モデル  : {mk.upper()} ({msrc}) [{mstatus}]")
        print(f"  コンテキスト: {settings['context']} tokens ({settings['context'] // 1024}K) | KV: {kvq} | VRAM Cache: {settings['cache_gib']} GiB")
        print(f"  サンプリング: temperature={settings['temperature']}, top_p={settings['top_p']}, top_k={settings['top_k']}")
        print(f"  実行モード  : V100={notes['v100']} | FastPF={notes['fastpf']} | Vision={notes['vision']} | KDA={notes['kda']}")
        print(f"  Prefix Cache: {notes.get('prefix_cache', '-')}")
        print(f"  接続先      : http://{settings['host']}:{settings['port']}/v1")
        print("-" * 72)
        print("  [1] API サーバを起動する")
        print("  [2] 設定を変更する (モデル / コンテキスト長 / KV量子化 / Temperature / VRAM / ポート等)")
        print("  [3] 環境・ハードウェア診断 (GPU / CUDA / RAM / モデル状態)")
        print("  [Z] 推奨設定 (標準 / 速度優先)")
        print("  [0] 終了")
        print("=" * 72)
        choice = input("番号を選択してください [1/2/3/Z/0]: ").strip().lower()
        if choice == "1":
            rc = start_server(settings)
            print(f"\n[終了コード: {rc}] メニューへ戻ります。")
        elif choice == "2":
            settings = edit_settings_menu(settings)
        elif choice == "3":
            run_diagnostics(settings)
            input("Enter キーでメニューへ戻ります...")
        elif choice == "z":
            updated = choose_recommended_settings(settings, gpus)
            if updated is settings:
                continue
            settings = updated
            save_settings(settings)
            print("[保存完了] config/user_settings.json を更新しました。")
        elif choice in ("0", "q", "exit"):
            return 0
        else:
            print("1, 2, 3, Z, 0 のいずれかを入力してください。")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", action="store_true", help="メニューを表示せず直接サーバ起動")
    ap.add_argument("--mock", action="store_true", help="GPU を使わない mock エンジンで起動 (疎通テスト用)")
    ap.add_argument("--check", action="store_true", help="環境・ハードウェア診断を実行して終了")
    ap.add_argument("--auto-recommend", action="store_true", help="GPU VRAM に応じて推奨設定を自動適用・保存して終了")
    ap.add_argument("--profile", choices=PRESET_PROFILES, default="standard", help="--auto-recommend の設定プロファイル")
    ap.add_argument("--model", choices=("keep", "auto"), default="keep", help="--auto-recommend のモデル選択")
    ap.add_argument("--generate-config", action="store_true", help="runtime-active.json を生成して終了")
    ap.add_argument("--set", action="append", default=[], help="設定を上書き保存 (例: --set context=131072 --set temperature=0.7)")
    args = ap.parse_args()

    settings = load_settings()
    if args.set:
        explicit = set()
        for kv in args.set:
            if "=" not in kv:
                ap.error(f"--set は key=value 形式で指定してください: {kv}")
            k, v = kv.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k not in DEFAULT_SETTINGS or k in ("preset_origin", "auto_profile"):
                ap.error(f"未知の設定キーです: {k}")
            cur = DEFAULT_SETTINGS[k]
            try:
                if isinstance(cur, bool):
                    val: Any = v.lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, int):
                    val = int(v)
                elif isinstance(cur, float):
                    val = float(v)
                else:
                    val = v
            except ValueError as exc:
                ap.error(f"--set {k}={v}: 型が不正です ({exc})")
            if k == "context" and (not (4096 <= val <= 262144) or val % 4 != 0):
                ap.error(f"--set context={val}: 4096..262144 の 4 の倍数を指定してください")
            if k == "model_key":
                val = str(val).strip().lower()
                if val not in MODEL_SPECS:
                    ap.error(f"--set model_key={val}: iq2 または iq3 を指定してください")
            if k == "model_source":
                val = str(val).strip().lower()
                if val not in ("huihui", "unsloth"):
                    ap.error(f"--set model_source={val}: huihui または unsloth を指定してください")
            if k == "kv_cache_quant":
                val = str(val).strip().lower()
                if val not in ("fp16", "q8", "q4"):
                    ap.error(f"--set kv_cache_quant={val}: fp16 / q8 / q4 を指定してください")
            if k == "kda_graph_keyed" and val not in ("auto", "on", "off"):
                ap.error("--set kda_graph_keyed は auto / on / off を指定してください")
            if k == "cache_gib" and not (0 < val <= 1024):
                ap.error("--set cache_gib は 0 より大きく 1024 以下の数を指定してください")
            if k == "port" and not (1024 <= val <= 65535):
                ap.error(f"--set port={val}: 1024..65535 を指定してください")
            settings[k] = val
            explicit.add(k)
        if explicit.intersection((*PRESET_FIELDS, "fast_prefill", "v100_experts")):
            settings["hardware_calibrated"] = True
        if explicit.intersection((*PRESET_FIELDS, "model_source")):
            mark_manual(settings)
        if explicit.intersection(PRESET_FIELDS) and not enforce_vram_budget(settings, detect_gpus()):
            return 1
        save_settings(settings)

    if args.auto_recommend:
        settings, msg = recommend_settings_for_hardware(
            settings, preserve_ready_model=args.model == "keep", profile=args.profile,
        )
        save_settings(settings)
        print(msg)
        return 0
    if args.generate_config:
        gpus = detect_gpus()
        running = prepare_runtime_settings(settings, gpus)
        if running is None:
            return 1
        runtime_cfg, _ = build_runtime_config(running, gpus=gpus)
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        ACTIVE_CONFIG_PATH.write_text(json.dumps(runtime_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Generated {ACTIVE_CONFIG_PATH}")
        return 0
    if args.check:
        return run_diagnostics(settings)
    if args.start or args.mock:
        return start_server(settings, mock=args.mock)
    return interactive_main()


if __name__ == "__main__":
    raise SystemExit(main())
