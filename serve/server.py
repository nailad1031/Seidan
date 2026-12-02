"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine strata --config strata.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import atexit
from bisect import bisect_right
import collections
import base64
import datetime
import hashlib
import hmac
import http.client
import ipaddress
import codecs
import json
import math
import os
import queue
import re
import socket
import ssl
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve.vram_guard import KDA_GRAPH_ALIASES, KDA_GRAPH_KEY, vram_headroom_low  # noqa: E402
from serve.frontend import (ChatTemplate, Event, OutputParser, anthropic_to_messages,  # noqa: E402
                            images_of, openai_to_messages)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402

IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
_ENGINE_TRANSFER_KEYS = ("h2d_bytes", "d2h_bytes", "v100_bytes",
                         "prompt_h2d_bytes", "prompt_d2h_bytes", "prompt_v100_bytes")
_ENGINE_MTP_DONE_KEYS = ("mtp_accepted", "mtp_offered", "decode_passes", "mtp_sampling")
_PROMPT_SNAPSHOT_KEYS = ("prompt_snapshot_used", "prompt_snapshot_saved", "prompt_snapshot_bytes",
                         "prompt_snapshot_save_us", "prompt_snapshot_restore_us")
_PROMPT_REUSE_REASONS = frozenset(("off", "no_snapshot", "full_prefix", "image", "prompt_mismatch", "restored",
                                    "restore_failed",
                                    # W206 (GLMNEXT-26): the engine's other values (serve_protocol.hpp 555-557, 584)
                                    "fast_restart", "image_unverified", "image_kind", "image_mismatch",
                                    # GLMNEXT-32 Phase 1 (M1): the RAM prefix cache's values (other_redacted before)
                                    "ram_cache", "ram_restore_failed"))
# GLMNEXT-32 Phase 2 (--prefix-cache-report 1): the DONE line's prefix cache keys - decimal integers, and three enums
_PREFIX_CACHE_DONE_KEYS = ("prefix_cache_reused", "prefix_cache_restore_us", "prefix_cache_save_us", "prefix_pin_len",
                           "prefix_pin_saved", "prefix_pin_promoted", "prefix_pin_save_us", "prefix_cache_slots",
                           "prefix_cache_pins", "prefix_cache_used_mib", "prefix_cache_pin_used_mib", "prefix_cache_hits",
                           "prefix_cache_misses", "prefix_cache_evictions", "prefix_cache_pin_hits",
                           "prefix_cache_pin_saves", "prefix_cache_pin_demotions", "prefix_cache_no_room",
                           "prefix_cache_reserve_overrun")
_PREFIX_CACHE_KINDS = frozenset(("none", "turn", "pin"))
_PREFIX_PIN_REASONS = frozenset((
    "off", "short", "no_gain", "covered", "image_clamp", "image_no_reuse", "no_lcp", "own_history", "oversized",
    "pin_full", "promote", "lcp", "first", "hint", "fast_short_prefix", "suffix_long", "fast_unplanned",
    "vision_full_route", "vision_prefix_route", "cancelled", "export_failed", "invalid"))
_PREFIX_PIN_ROUTES = frozenset(("none", "current", "text_fast", "vision_prefix"))
_PREFIX_CACHE_ENUM_KEYS = {"prefix_cache_kind": _PREFIX_CACHE_KINDS, "prefix_pin_reason": _PREFIX_PIN_REASONS,
                           "prefix_pin_route": _PREFIX_PIN_ROUTES}
_PREFIX_CACHE_MAX_DIGITS = 20               # a longer "number" is not a DONE value (ignored)
# the cache's current values / cumulative counters, DONE key -> prefix_cache_state key
_PREFIX_CACHE_STATE_KEYS = {"prefix_cache_slots": "slots", "prefix_cache_pins": "pins",
                            "prefix_cache_used_mib": "used_mib", "prefix_cache_pin_used_mib": "pin_used_mib",
                            "prefix_cache_hits": "hits", "prefix_cache_misses": "misses",
                            "prefix_cache_evictions": "evictions", "prefix_cache_pin_hits": "pin_hits",
                            "prefix_cache_pin_saves": "pin_saves", "prefix_cache_pin_demotions": "pin_demotions",
                            "prefix_cache_no_room": "no_room"}
_PREFIX_CACHE_CLEAR_SCOPES = ("all", "pins", "turns")


def _prefix_cache_hit_rate(state: dict) -> float | None:
    hits, misses = _valid_int(state.get("hits")) or 0, _valid_int(state.get("misses")) or 0
    return round(hits / (hits + misses), 4) if hits + misses > 0 else None


def _build_prefix_cache_subobject(last: dict) -> dict | None:
    """GLMNEXT-32 Phase 2: the request's prefix cache fields (numbers and enum words only - never tokens or hashes).
    save_ms is the Phase 1 prompt-end save only; pin_save_ms the pin export (M6).  None without the report keys."""
    if not isinstance(last, dict) or "prefix_cache_kind" not in last:
        return None

    def ms(key):
        v = _valid_int(last.get(key))
        return round(v / 1000.0, 3) if v is not None else None

    def flag(key):
        v = _valid_int(last.get(key))
        return bool(v) if v is not None else None
    return {"kind": last.get("prefix_cache_kind"), "reused": _valid_int(last.get("prefix_cache_reused")),
            "pin_len": _valid_int(last.get("prefix_pin_len")), "pin_saved": flag("prefix_pin_saved"),
            "pin_promoted": flag("prefix_pin_promoted"), "pin_reason": last.get("prefix_pin_reason"),
            "pin_route": last.get("prefix_pin_route"), "restore_ms": ms("prefix_cache_restore_us"),
            "save_ms": ms("prefix_cache_save_us"), "pin_save_ms": ms("prefix_pin_save_us")}


def _parse_prefix_cache_cleared(line: str) -> dict:
    """INFO prefix_cache_cleared scope=<s> slots=<n> pins=<p> used_mib=<u> pin_used_mib=<q> -> a dict (numbers only)."""
    out: dict = {}
    for kv in line.split()[2:]:
        k, sep, v = kv.partition("=")
        if not sep:
            continue
        if k == "scope" and v in _PREFIX_CACHE_CLEAR_SCOPES:
            out[k] = v
        elif k in ("slots", "pins", "used_mib", "pin_used_mib") and v.isascii() and v.isdecimal() and \
                len(v) <= _PREFIX_CACHE_MAX_DIGITS:
            out[k] = int(v)
    return out


class PrefixCacheUnsupported(RuntimeError):
    """GLMNEXT-32 Phase 2: the engine has no auto-pin prefix cache (PCACHE is not accepted): HTTP 501."""
# W206 (b): the gamma0 engine's stdout INFO lines of the fast prefill (serve_fast_prefill.hpp 110, 139): kept in the
# engine log and, parsed, in the request's record (only these keys; values are numbers or short tokens)
_FAST_ROUTE_KEYS = ("use", "restart", "reason", "n", "begin", "passes", "est_s", "current_est_s", "plan_reason",
                    "est_raw_s", "k_fast", "tps_cur", "margin")
_FAST_REQUEST_KEYS = ("route", "fallback", "n", "passes", "est_s", "ms", "dll_ms", "import_ms", "warm_ms", "reason",
                      "detail", "free_before_call", "free_after_call", "warm_evicted", "mtp_stale",
                      "warm_fix", "convert_ms", "lend_bytes",
                      "est_raw_s", "cold", "calib")   # W179 + R5.1.1 detail/est_s + GLMNEXT-83 WP5b
_FAST_FLOAT_KEYS = frozenset(("k_fast", "tps_cur", "margin"))
_FAST_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
# W206 (d): an ERR that says the engine can no longer serve (engine.cu 4658, 5875: broken survives reset; the fast
# prefill's broken route throws its P.broken detail, serve_fast_prefill.hpp 150, which always starts with "fast prefill")
_ENGINE_UNUSABLE = re.compile(r"unusable after an earlier|^(glm engine: )?fast prefill")
_FAST_FILE = re.compile(r"fp-\d+-\d+-(model\.tsv|report\.json)")
# GLMNEXT-83 WP1: DLL-caused unusable ERR matcher, closed trigger-kind enum, stale info keys on degraded restart, and T0 E2 check
_FAST_PREFILL_UNUSABLE = re.compile(r"^(?:glm engine: )?fast prefill|unusable after an earlier .*\(fast prefill")
_SAFE_MODE_KINDS = frozenset(("broken", "died_in_fast", "timeout_in_fast", "start_failed"))
_FAST_INFO_KEYS = ("fast_prefill", "api", "faces", "workspaces", "min", "max",
                   "max_passes", "restart", "base_tps", "dll_sha256", "report_dir",
                   "fast_prefill_optional", "fast_prefill_off_class",
                   "fast_prefill_off_stage", "fast_prefill_off_code")
_FAST_OPEN_FAILED_PREFIX = "ERROR fast_prefill_open_failed "
_T0_BLOCK_CLASSES = frozenset(("config", "integrity"))

# R5.1.1 privacy-safe JSONL telemetry whitelists (zero free-text leakage)
_TEL_APIS = {"/v1/chat/completions": "openai", "/v1/messages": "anthropic"}
_JST = datetime.timezone(datetime.timedelta(hours=9))
_ALLOWED_ROLES = frozenset(("system", "user", "assistant", "tool", "developer"))
_ALLOWED_FINISH_REASONS = frozenset(("stop", "length", "tool_calls", "cancel", "disconnect", "error", "rejected"))
_ALLOWED_SAMPLING_MODES = frozenset(("greedy", "sampled", "sampled_penalty"))
_ALLOWED_ERR_CODES = frozenset((
    "auth_failed", "bad_json", "bad_request", "context_exceeded",
    "vision_unavailable", "vision_timeout", "vision_failed",
    "client_gone", "engine_err", "engine_died",
    "engine_unusable", "engine_unusable_capped", "engine_timeout",
    "engine_restart_failed", "mcp_forbidden", "internal_error",
))
_ALLOWED_PREFIX_COMPARISON = frozenset((
    "first_request", "prefix_match", "mismatch", "prompt_shorter",
    "unknown_previous_fed", "ambiguous_previous_fed",
))
_ALLOWED_FED_STATE = frozenset((
    "exact", "ambiguous_cancel", "ambiguous_mtp_eog",
    "unknown_error", "unknown_token_count", "process_restart",
))
_ALLOWED_MISMATCH_PART = frozenset(("prompt", "generated", "end"))
_ALLOWED_MISMATCH_ROLE = frozenset(("system", "user", "assistant", "tool", "unknown"))
_ALLOWED_MISMATCH_SECTION = frozenset(("template", "content", "thinking", "tool_call"))
_ALLOWED_FAST_ROUTES = frozenset(("fast", "cancelled", "refused", "failed", "broken"))
_SAFE_REASON_RE = re.compile(r"^(?:-|(?=[a-z])[a-z0-9_.-]{1,64})$")
_ERR_PATH_RE = re.compile(r"(?:[A-Za-z]:[/\\][^\s;,'\"()\[\]{}]+|\\\\[^\s;,'\"()\[\]{}]+|/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+)")
_ERR_NON_PRINT_RE = re.compile(r"[^\x20-\x7e]+")


def _safe_role(role) -> str:
    return role if isinstance(role, str) and role in _ALLOWED_ROLES else "other"


def _last_message_chars(messages) -> int | None:
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict):
        return 0
    c = last.get("content")
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return sum(len(p.get("text", "")) for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
    return 0


def _finite_float(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except (OverflowError, ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


def _valid_int(v) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def _safe_reason(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, str) and _SAFE_REASON_RE.match(v):
        return v
    return "other_redacted"


def _sanitize_engine_err(text: str, limit: int = 200) -> str:
    """L7: mask file paths, strip control/non-ASCII chars, and cap length for engine error messages."""
    s = _ERR_PATH_RE.sub("<path>", str(text or ""))
    s = _ERR_NON_PRINT_RE.sub(" ", s)
    s = " ".join(s.split())
    return s[:limit]


def _log_exception_safe(e: BaseException, context: str, privacy_strict: bool = True) -> None:
    """L6: when privacy_strict is True, log only exception class and file:line:func frames (never str(e))."""
    if not privacy_strict:
        traceback.print_exc()
        return
    try:
        frames = traceback.extract_tb(e.__traceback__)
        loc = " -> ".join(f"{os.path.basename(fr.filename)}:{fr.lineno}:{fr.name}" for fr in frames[-6:])
    except Exception:
        loc = ""
    msg = f"internal error in {context}: {type(e).__name__}" + (f" ({loc})" if loc else "")
    print(msg, file=sys.stderr, flush=True)


def _classify_sampling(sampling: dict | None) -> dict:
    """Resolve effective sampling numbers and mode (matches StrataEngine.sampling_keys and serve_protocol.hpp)."""
    if not isinstance(sampling, dict):
        return {
            "sampling_mode": None, "temp": None, "top_p": None, "top_k": None, "min_p": None,
            "presence_penalty": None, "frequency_penalty": None, "repetition_penalty": None,
        }
    t = _finite_float(sampling.get("temperature"))
    temp = t if (t is not None and t >= 0.0) else None
    tp = _finite_float(sampling.get("top_p"))
    top_p = tp if (tp is not None and 0.0 < tp <= 1.0) else None
    tk_raw = _valid_int(sampling.get("top_k"))
    top_k = (tk_raw if 1 <= tk_raw <= 64 else 64) if (tk_raw is not None and tk_raw >= 0) else None
    mp = _finite_float(sampling.get("min_p"))
    min_p = mp if (mp is not None and 0.0 <= mp <= 1.0) else None
    pp = _finite_float(sampling.get("presence_penalty"))
    pf = _finite_float(sampling.get("frequency_penalty"))
    rp = _finite_float(sampling.get("repetition_penalty"))
    pen_on = (
        (rp is not None and rp != 1.0)
        or (pf is not None and pf != 0.0)
        or (pp is not None and pp != 0.0)
    )
    temp_on = temp is not None and temp > 0.0
    mode = "sampled_penalty" if pen_on else ("sampled" if temp_on else "greedy")
    return {
        "sampling_mode": mode, "temp": temp, "top_p": top_p, "top_k": top_k, "min_p": min_p,
        "presence_penalty": pp, "frequency_penalty": pf, "repetition_penalty": rp,
    }


def _classify_err_code(exc: BaseException, context: str = "") -> str:
    """Map an exception to a strictly whitelisted err_code enum (never leaks str(exc))."""
    if isinstance(exc, json.JSONDecodeError):
        return "bad_json"
    if isinstance(exc, (_ClientGone, ConnectionError)):
        return "client_gone"
    if isinstance(exc, EngineUnusable):
        return "engine_unusable_capped" if "not started again automatically" in str(exc) else "engine_unusable"
    if isinstance(exc, EngineDied):
        low = str(exc).lower()
        if "sent nothing for" in low or "timed out" in low or "not ready within" in low:
            return "engine_timeout"
        if "could not be started" in low:
            return "engine_restart_failed"
        return "engine_died"
    if isinstance(exc, VisionError):
        if getattr(exc, "http_status", 500) == 504 or "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
            return "vision_timeout"
        return "vision_failed"
    if isinstance(exc, ValueError):
        low = str(exc).lower()
        if "exceeds the context" in low or "no room to answer" in low:
            return "context_exceeded"
        if "image encoder unavailable" in low or "without the vision encoder" in low:
            return "vision_unavailable"
        return "engine_err" if context == "engine" else "bad_request"
    return "internal_error"


def _build_prefix_subobject(last: dict) -> dict | None:
    """Extract strictly whitelisted numeric/enum prefix fields (NEVER includes token windows)."""
    if not isinstance(last, dict):
        return None
    pd = last.get("prefix_diag") if isinstance(last.get("prefix_diag"), dict) else None
    has_snap = any(k in last for k in ("prompt_reuse_reason", "prompt_snapshot_used",
                                       "prompt_snapshot_saved", "prompt_snapshot_error"))
    if pd is None and not has_snap:
        return None
    rr_raw = last.get("prompt_reuse_reason", pd.get("prompt_reuse_reason") if pd else None)
    reuse_reason = (rr_raw if rr_raw in _PROMPT_REUSE_REASONS else "other_redacted") if rr_raw is not None else None
    su_raw = last.get("prompt_snapshot_used", pd.get("prompt_snapshot_used") if pd else None)
    snapshot_used = bool(su_raw) if su_raw is not None else None
    ss_raw = last.get("prompt_snapshot_saved")
    snapshot_saved = bool(ss_raw) if ss_raw is not None else None
    se_raw = last.get("prompt_snapshot_error", pd.get("prompt_snapshot_error") if pd else None)
    snapshot_error = (se_raw if se_raw in _PROMPT_SNAPSHOT_ERRORS else "other_redacted") if se_raw is not None else None
    comp_raw = pd.get("comparison") if pd else None
    comparison = comp_raw if comp_raw in _ALLOWED_PREFIX_COMPARISON else None
    first_mismatch = _valid_int(pd.get("first_mismatch")) if pd else None
    prev_fed_len = _valid_int(pd.get("previous_fed_length")) if pd else None
    fs_raw = pd.get("fed_state") if pd else None
    fed_state = fs_raw if fs_raw in _ALLOWED_FED_STATE else None
    after_cancel = bool(pd["after_cancel"]) if (pd and pd.get("after_cancel") is not None) else None
    after_error = bool(pd["after_error"]) if (pd and pd.get("after_error") is not None) else None
    sp_raw = _finite_float(pd.get("since_previous_s")) if pd else None
    since_prev_s = round(sp_raw, 3) if sp_raw is not None else None
    loc = None
    if pd:
        prev_loc = pd.get("previous_location")
        cur_loc = pd.get("current_location")
        loc = prev_loc if isinstance(prev_loc, dict) else (cur_loc if isinstance(cur_loc, dict) else None)
    mp_raw = loc.get("part") if loc else None
    mr_raw = loc.get("role") if loc else None
    ms_raw = loc.get("section") if loc else None
    return {
        "reuse_reason": reuse_reason,
        "snapshot_used": snapshot_used,
        "snapshot_saved": snapshot_saved,
        "snapshot_error": snapshot_error,
        "comparison": comparison,
        "first_mismatch": first_mismatch,
        "prev_fed_len": prev_fed_len,
        "fed_state": fed_state,
        "after_cancel": after_cancel,
        "after_error": after_error,
        "since_prev_s": since_prev_s,
        "mismatch_part": mp_raw if mp_raw in _ALLOWED_MISMATCH_PART else None,
        "mismatch_role": mr_raw if mr_raw in _ALLOWED_MISMATCH_ROLE else None,
        "mismatch_section": ms_raw if ms_raw in _ALLOWED_MISMATCH_SECTION else None,
    }


def _build_fast_prefill_subobject(last: dict) -> dict | None:
    """Extract strictly whitelisted numeric/enum fast_prefill fields."""
    if not isinstance(last, dict):
        return None
    fp = last.get("fast_prefill")
    if not isinstance(fp, dict):
        return None
    req_fp = fp.get("request") if isinstance(fp.get("request"), dict) else None
    if not req_fp:
        return None
    route_fp = fp.get("route") if isinstance(fp.get("route"), dict) else {}
    rt_raw = req_fp.get("route")
    route = (rt_raw if rt_raw in _ALLOWED_FAST_ROUTES else "other_redacted") if rt_raw is not None else None
    fb_raw = req_fp.get("fallback")
    fallback = bool(fb_raw) if fb_raw is not None else None
    ms_v = _finite_float(req_fp.get("ms"))
    dll_ms_v = _finite_float(req_fp.get("dll_ms"))
    est_raw = req_fp.get("est_s") if "est_s" in req_fp else route_fp.get("est_s")
    est_v = _finite_float(est_raw)
    fbc_v = _finite_float(req_fp.get("free_before_call"))
    headroom_reason = fp.get("vram_headroom_reason")
    return {
        **({"vram_headroom_low": True, "vram_headroom_reason": headroom_reason} if headroom_reason else {}),
        "route": route,
        "fallback": fallback,
        "passes": _valid_int(req_fp.get("passes")),
        "ms": round(ms_v, 1) if ms_v is not None else None,
        "dll_ms": round(dll_ms_v, 1) if dll_ms_v is not None else None,
        "est_s": round(est_v, 3) if est_v is not None else None,
        "free_before_mib": round(fbc_v / 1048576.0, 1) if fbc_v is not None else None,
        "reason": _safe_reason(req_fp.get("reason")),
        "detail": _safe_reason(req_fp.get("detail")),
        "warm_fix": _valid_int(req_fp.get("warm_fix")),
        "warm_evicted": _valid_int(req_fp.get("warm_evicted")),
        "mtp_stale": _valid_int(req_fp.get("mtp_stale")),
    }


class _ReqTelemetry:
    """Request-local telemetry accumulator for 1-line-per-request privacy-safe JSONL."""

    def __init__(self, api: str, req_seq: int, t_req_start: float | None = None):
        self.api = api if api in ("openai", "anthropic") else "openai"
        self.req_seq = int(req_seq)
        self.t_req_start = time.perf_counter() if t_req_start is None else t_req_start
        self.stream = False
        self.msg_count: int | None = None
        self.tool_count: int | None = None
        self.has_image: bool | None = None
        self.image_count: int | None = None
        self.prompt_tokens: int | None = None
        self.reused_tokens: int | None = None
        self.last_role: str | None = None
        self.last_chars: int | None = None
        self.queue_wait_ms: float | None = None
        self.image_prepare_ms: float | None = None
        self.t_first_raw: float | None = None
        self.prefill_ms: float | None = None
        self.decode_ms: float | None = None
        self.gen_tokens: int = 0
        self.decode_window_samples: list[float] = []
        self.sampling_mode: str | None = None
        self.temp: float | None = None
        self.top_p: float | None = None
        self.top_k: int | None = None
        self.min_p: float | None = None
        self.presence_penalty: float | None = None
        self.frequency_penalty: float | None = None
        self.repetition_penalty: float | None = None
        self.max_tokens: int | None = None
        self.thinking: bool | None = None
        self.finish_reason: str = "stop"
        self.client_disconnected: bool = False
        self.stop_to_done_ms: float | None = None
        self.engine_unusable: bool = False
        self.engine_restarted: bool = False
        self.http_status: int = 200
        self.err_code: str | None = None
        self.expert_hit_rate: float | None = None
        self.mtp_accepted: int | None = None
        self.mtp_offered: int | None = None
        self.decode_passes: int | None = None
        self.mcp_rounds: int = 0
        self.prefix: dict | None = None
        self.fast_prefill: dict | None = None
        self.prefix_cache: dict | None = None             # GLMNEXT-32 Phase 2 (--prefix-cache-report 1 only)
        self.fast_prefill_safe_mode: bool | None = None
        self.rounds_seen: int = 0

    def set_sampling(self, sampling: dict | None) -> None:
        info = _classify_sampling(sampling)
        self.sampling_mode = info["sampling_mode"]
        self.temp = info["temp"]
        self.top_p = info["top_p"]
        self.top_k = info["top_k"]
        self.min_p = info["min_p"]
        self.presence_penalty = info["presence_penalty"]
        self.frequency_penalty = info["frequency_penalty"]
        self.repetition_penalty = info["repetition_penalty"]

    def note_first_raw(self, t_mono: float) -> None:
        if self.t_first_raw is None and t_mono is not None:
            self.t_first_raw = t_mono

    def record_run_result(self, last: dict, frontend, n: int, finish: str, win_samples: list[float],
                          stop_to_done_ms: float | None = None, had_tool_calls: bool = False) -> None:
        """One Service.run round (an MCP request has several): decode time and tokens add up over the rounds, the
        prompt-side numbers (reuse, prefill, prefix/fast_prefill) are the final round's, TTFT the first round's."""
        self.rounds_seen += 1
        if frontend is not None:
            fr_first = getattr(frontend, "first_raw", None)
            if fr_first is not None and (self.t_first_raw is None or fr_first < self.t_first_raw):
                self.t_first_raw = fr_first          # the pipe's first raw token (GLM) precedes the parsed one
            ipm = _finite_float(getattr(frontend, "image_prepare_ms", None))
            if ipm is not None and self.has_image:
                self.image_prepare_ms = round(ipm, 1)
            if stop_to_done_ms is None:
                stop_to_done_ms = getattr(frontend, "stop_to_done_ms", None)
        s2d = _finite_float(stop_to_done_ms)
        if s2d is not None:
            self.stop_to_done_ms = round(max(0.0, s2d), 1)
        if win_samples:
            self.decode_window_samples.extend(float(x) for x in win_samples)
        last = last if isinstance(last, dict) else {}
        rv = _valid_int(last.get("reused"))
        self.reused_tokens = rv if rv is not None else None
        pm = _finite_float(last.get("prompt_ms"))
        self.prefill_ms = round(pm, 1) if pm is not None else None
        dm = _finite_float(last.get("decode_ms"))
        if dm is not None:
            self.decode_ms = round((self.decode_ms or 0.0) + dm, 1)
        gen_v = _valid_int(last.get("generated"))
        self.gen_tokens += gen_v if (gen_v is not None and gen_v >= 0) else max(0, int(n))
        hits, lookups = _valid_int(last.get("hits")), _valid_int(last.get("lookups"))
        if hits is not None and lookups is not None and lookups > 0:
            self.expert_hit_rate = round(hits / lookups, 4)
        ma = _valid_int(last.get("mtp_accepted"))
        if ma is None:
            ma = _valid_int(last.get("drafts_accepted"))
        mo = _valid_int(last.get("mtp_offered"))
        if mo is None:
            mo = _valid_int(last.get("drafts_offered"))
        dp = _valid_int(last.get("decode_passes"))
        if ma is not None:
            self.mtp_accepted = (self.mtp_accepted or 0) + ma
        if mo is not None:
            self.mtp_offered = (self.mtp_offered or 0) + mo
        if dp is not None:
            self.decode_passes = (self.decode_passes or 0) + dp
        self.prefix = _build_prefix_subobject(last)
        self.prefix_cache = _build_prefix_cache_subobject(last)
        self.fast_prefill = _build_fast_prefill_subobject(last)
        if finish == "stop" and had_tool_calls:
            finish = "tool_calls"
        if not self.client_disconnected and finish in _ALLOWED_FINISH_REASONS:
            self.finish_reason = finish

    def to_record(self, t_req_end: float | None = None) -> dict:
        end = time.perf_counter() if t_req_end is None else t_req_end
        total_ms = round(max(0.0, (end - self.t_req_start) * 1000.0), 1)
        ttft_ms = (
            round(max(0.0, (self.t_first_raw - self.t_req_start) * 1000.0), 1)
            if self.t_first_raw is not None else None
        )
        prefill_tokens = (
            max(0, self.prompt_tokens - self.reused_tokens)
            if self.prompt_tokens is not None and self.reused_tokens is not None else None
        )
        prefix_hit_ratio = (
            round(self.reused_tokens / self.prompt_tokens, 4)
            if self.prompt_tokens and self.prompt_tokens > 0 and self.reused_tokens is not None else None
        )
        prefill_tok_s = (
            round(prefill_tokens / (self.prefill_ms / 1000.0), 1)
            if prefill_tokens and prefill_tokens > 0 and self.prefill_ms and self.prefill_ms > 0 else None
        )
        decode_tok_s = (
            round(self.gen_tokens / (self.decode_ms / 1000.0), 1)
            if self.gen_tokens > 0 and self.decode_ms and self.decode_ms > 0 else None
        )
        win_p50 = (
            round(float(statistics.median(self.decode_window_samples)), 1)
            if self.decode_window_samples else None
        )
        fr = self.finish_reason if self.finish_reason in _ALLOWED_FINISH_REASONS else "error"
        ec = self.err_code if self.err_code in _ALLOWED_ERR_CODES else None
        lr = self.last_role if (self.last_role is None or self.last_role in _ALLOWED_ROLES or self.last_role == "other") else "other"
        sm = self.sampling_mode if self.sampling_mode in _ALLOWED_SAMPLING_MODES else None
        rec = {
            "ts_jst": datetime.datetime.now(_JST).isoformat(timespec="milliseconds"),
            "schema_ver": 1,
            "req_seq": self.req_seq,
            "api": self.api,
            "stream": bool(self.stream),
            "msg_count": self.msg_count,
            "tool_count": self.tool_count,
            "has_image": self.has_image,
            "image_count": self.image_count,
            "prompt_tokens": self.prompt_tokens,
            "reused_tokens": self.reused_tokens,
            "prefill_tokens": prefill_tokens,
            "prefix_hit_ratio": prefix_hit_ratio,
            "last_role": lr,
            "last_chars": self.last_chars,
            "queue_wait_ms": self.queue_wait_ms,
            "image_prepare_ms": self.image_prepare_ms,
            "ttft_ms": ttft_ms,
            "prefill_ms": self.prefill_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_ms": self.decode_ms,
            "gen_tokens": int(self.gen_tokens),
            "decode_tok_s": decode_tok_s,
            "decode_tok_s_window_p50": win_p50,
            "total_ms": total_ms,
            "sampling_mode": sm,
            "temp": self.temp,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": self.max_tokens,
            "thinking": self.thinking,
            "finish_reason": fr,
            "client_disconnected": bool(self.client_disconnected),
            "stop_to_done_ms": self.stop_to_done_ms,
            "engine_unusable": bool(self.engine_unusable),
            "engine_restarted": bool(self.engine_restarted),
            "http_status": int(self.http_status),
            "err_code": ec,
            "expert_hit_rate": self.expert_hit_rate,
            "mtp_accepted": self.mtp_accepted,
            "mtp_offered": self.mtp_offered,
            "decode_passes": self.decode_passes,
            "mcp_rounds": int(self.mcp_rounds),
            "prefix": self.prefix,
            "fast_prefill": self.fast_prefill,
        }
        if self.fast_prefill_safe_mode is not None:
            rec["fast_prefill_safe_mode"] = bool(self.fast_prefill_safe_mode)
        if self.prefix_cache is not None:                 # GLMNEXT-32 Phase 2: only when the engine reports it
            rec["prefix_cache"] = dict(self.prefix_cache)
        return rec


class MetricsJsonlWriter:
    """Non-blocking, fail-open, Windows-safe rotating JSONL writer (bounded queue + daemon thread)."""

    _BACKOFFS = (5.0, 15.0, 60.0)
    _WARN_INTERVAL_S = 300.0
    _MAX_BATCH = 32

    def __init__(
        self,
        path: str | Path,
        max_bytes: int = 52428800,
        backups: int = 5,
        queue_size: int = 256,
        rotate_retry_delay_s: float = 0.05,
        rotate_defer_s: float = 10.0,
    ):
        self.path = Path(path)
        self.max_bytes = max(128, int(max_bytes))
        self.backups = max(1, int(backups))
        self.queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self.dropped_count = 0
        self._closed = False
        self._lock = threading.Lock()
        self._rotate_retry_delay_s = float(rotate_retry_delay_s)
        self._rotate_defer_s = float(rotate_defer_s)
        self._next_rotate_retry_at = 0.0
        self._next_write_retry_at = 0.0
        self._backoff_idx = 0
        self._last_warn_at = 0.0
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self._thread = threading.Thread(target=self._worker, daemon=True, name="metrics-jsonl")
        self._thread.start()

    def _inc_dropped(self, n: int = 1) -> int:
        with self._lock:
            self.dropped_count += n
            return self.dropped_count

    def emit(self, record: dict) -> bool:
        try:
            if self._closed:
                return False
            line = json.dumps(record, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n"
            self.queue.put_nowait(line)
            return True
        except queue.Full:
            self._inc_dropped(1)
            return False
        except Exception:
            self._inc_dropped(1)
            return False

    def flush(self, timeout: float = 2.0) -> bool:
        if self._closed or not self._thread.is_alive():
            return True
        ev = threading.Event()
        try:
            self.queue.put(ev, timeout=max(0.05, min(0.5, timeout)))
        except Exception:
            return False
        return ev.wait(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.queue.put(None, timeout=max(0.05, min(0.5, timeout)))
        except Exception:
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(None)
            except Exception:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _backup_path(self, index: int) -> Path:
        return Path(f"{self.path}.{index}")

    def _retry_fs(self, fn) -> bool:
        for attempt in range(3):
            try:
                fn()
                return True
            except (PermissionError, OSError):
                if attempt < 2:
                    time.sleep(self._rotate_retry_delay_s)
        return False

    def _rotate(self, now: float) -> None:
        if not self.path.exists():
            return
        # Find the lowest vacant backup slot 1..backups so a locked .1 never causes repeated unlink of oldest.
        free_idx = None
        for k in range(1, self.backups + 1):
            if not self._backup_path(k).exists():
                free_idx = k
                break
        if free_idx is None:
            oldest = self._backup_path(self.backups)
            if not self._retry_fs(lambda p=oldest: p.unlink(missing_ok=True)):
                self._next_rotate_retry_at = time.monotonic() + self._rotate_defer_s
                return
            free_idx = self.backups
        for i in range(free_idx - 1, 0, -1):
            src = self._backup_path(i)
            dst = self._backup_path(i + 1)
            if src.exists():
                if not self._retry_fs(lambda s=src, d=dst: os.replace(s, d)):
                    self._next_rotate_retry_at = time.monotonic() + self._rotate_defer_s
                    return
        if not self._retry_fs(lambda: os.replace(self.path, self._backup_path(1))):
            self._next_rotate_retry_at = time.monotonic() + self._rotate_defer_s
            return

    def _write_batch(self, lines: list[str]) -> None:
        now = time.monotonic()
        if now < self._next_write_retry_at:
            self._inc_dropped(len(lines))
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if now >= self._next_rotate_retry_at and self.path.exists():
                try:
                    size = self.path.stat().st_size
                except OSError:
                    size = 0
                if size >= self.max_bytes:
                    self._rotate(now)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.writelines(lines)
                f.flush()
            self._backoff_idx = 0
            self._next_write_retry_at = 0.0
        except Exception as e:
            dropped = self._inc_dropped(len(lines))
            delay = self._BACKOFFS[min(self._backoff_idx, len(self._BACKOFFS) - 1)]
            self._backoff_idx = min(self._backoff_idx + 1, len(self._BACKOFFS) - 1)
            self._next_write_retry_at = time.monotonic() + delay
            if self._last_warn_at == 0.0 or (now - self._last_warn_at) >= self._WARN_INTERVAL_S:
                self._last_warn_at = now
                err_no = getattr(e, "errno", None)
                try:
                    print(f"metrics_jsonl write error: errno={err_no} dropped={dropped}",
                          file=sys.stderr, flush=True)
                except Exception:
                    pass

    def _worker(self) -> None:
        while True:
            item = self.queue.get()
            batch: list[str] = []
            events: list[threading.Event] = []
            stop = False
            if item is None:
                stop = True
            elif isinstance(item, threading.Event):
                events.append(item)
            elif isinstance(item, str):
                batch.append(item)
            while not stop and len(batch) < self._MAX_BATCH:
                try:
                    nxt = self.queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop = True
                elif isinstance(nxt, threading.Event):
                    events.append(nxt)
                elif isinstance(nxt, str):
                    batch.append(nxt)
            if batch:
                self._write_batch(batch)
            for ev in events:
                ev.set()
            if stop:
                break


def resolve_metrics_jsonl_config(
    cfg: dict,
    cli_path: str | None = None,
    env: dict | None = None,
    config_path: str | None = None,
) -> dict:
    """Resolve R5.1.1 metrics_jsonl & privacy settings. Priority: env > CLI > config > OFF."""
    env_map = os.environ if env is None else env
    ps = cfg.get("privacy_strict", True)
    if not isinstance(ps, bool):
        raise SystemExit(f"config privacy_strict={ps!r}: expected true or false")
    et = cfg.get("status_expose_tail", False)
    if not isinstance(et, bool):
        raise SystemExit(f"config status_expose_tail={et!r}: expected true or false")
    mb = cfg.get("metrics_jsonl_max_bytes", 52428800)
    if isinstance(mb, bool) or not isinstance(mb, int) or not (1048576 <= mb <= 524288000):
        raise SystemExit(f"config metrics_jsonl_max_bytes={mb!r}: expected integer 1048576..524288000")
    bk = cfg.get("metrics_jsonl_backups", 5)
    if isinstance(bk, bool) or not isinstance(bk, int) or not (1 <= bk <= 30):
        raise SystemExit(f"config metrics_jsonl_backups={bk!r}: expected integer 1..30")

    def _derive_from_log(log_val) -> Path | None:
        if not isinstance(log_val, str) or not log_val.strip():
            return None
        p = Path(log_val.strip())
        stem = p.stem
        if stem.startswith("seidan-serve-"):
            name = "metrics-" + stem[len("seidan-serve-"):] + ".jsonl"
        elif stem.startswith("sparsion-serve-"):
            name = "metrics-" + stem[len("sparsion-serve-"):] + ".jsonl"
        elif stem.startswith("glm-serve-"):
            name = "metrics-" + stem[len("glm-serve-"):] + ".jsonl"
        else:
            name = f"metrics-{stem}.jsonl"
        return p.parent / name

    def _resolve_explicit(raw: str) -> Path:
        p = Path(raw)
        if not p.is_absolute():
            base = Path(cfg["cwd"]) if cfg.get("cwd") else (
                Path(config_path).resolve().parent if config_path else Path.cwd()
            )
            p = (base / p).resolve()
        return p

    out_path: Path | None = None
    warning: str | None = None
    env_val = env_map.get("SEIDAN_METRICS_JSONL")
    if env_val is None:
        env_val = env_map.get("SPARSION_METRICS_JSONL")
    if env_val is None:
        env_val = env_map.get("STRATA_METRICS_JSONL")
    if env_val is not None and str(env_val).strip() != "":
        low = str(env_val).strip().lower()
        if low in ("0", "false", "off"):
            out_path = None
        elif low in ("1", "true", "on"):
            out_path = _derive_from_log(cfg.get("log"))
            if out_path is None:
                warning = "metrics_jsonl=true requires a path or config.log; disabled"
        else:
            out_path = _resolve_explicit(str(env_val).strip())
    elif cli_path is not None and str(cli_path).strip() != "":
        out_path = _resolve_explicit(str(cli_path).strip())
    else:
        cv = cfg.get("metrics_jsonl")
        if cv is None or cv is False or cv == "":
            out_path = None
        elif cv is True:
            out_path = _derive_from_log(cfg.get("log"))
            if out_path is None:
                warning = "metrics_jsonl=true requires a path or config.log; disabled"
        elif isinstance(cv, str):
            out_path = _resolve_explicit(cv.strip())
        else:
            raise SystemExit(f"config metrics_jsonl={cv!r}: expected false, true, null or a file path")

    return {
        "path": out_path,
        "max_bytes": mb,
        "backups": bk,
        "privacy_strict": ps,
        "status_expose_tail": et,
        "warning": warning,
    }


def _fast_fields(line: str, keys) -> dict:
    out = {}
    for kv in line.split()[2:]:
        k, sep, v = kv.partition("=")
        if not sep or k not in keys or not _FAST_TOKEN.fullmatch(v):
            continue
        try:
            out[k] = (int(v) if v.lstrip("-").isdigit()
                      else float(v) if (k.endswith(("_s", "ms")) or k in _FAST_FLOAT_KEYS)
                      else v)
        except ValueError:
            continue
        if isinstance(out[k], float) and (out[k] != out[k] or out[k] in (float("inf"), float("-inf"))):
            out[k] = v                   # W179: nan / inf stay the engine's token, so the record stays strict JSON
    return out


def strip_fast_prefill_args(args) -> list[str]:
    """GLMNEXT-83 WP1 (§3.1.4): remove --fast-prefill-* flags and their non-'--' values from engine argv.
    Does not touch environment variables or config files on disk."""
    out, i = [], 0
    args = list(args)
    while i < len(args):
        if isinstance(args[i], str) and args[i].startswith("--fast-prefill-"):
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def _has_fast_prefill_args(args) -> bool:
    return len(strip_fast_prefill_args(args)) < len(args)


def safe_mode_config_from_cfg(cfg: dict) -> dict:
    """GLMNEXT-83 WP1 (§3.1.1): parse optional fast_prefill_safe_mode* keys (default off = R5.1.1)."""
    enabled = cfg.get("fast_prefill_safe_mode") is True
    raw_strikes = cfg.get("fast_prefill_safe_mode_strikes")
    strikes = (raw_strikes
               if isinstance(raw_strikes, int) and not isinstance(raw_strikes, bool) and raw_strikes >= 1
               else 2)
    raw_win = cfg.get("fast_prefill_safe_mode_window_s")
    window_s = (float(raw_win)
                if isinstance(raw_win, (int, float)) and not isinstance(raw_win, bool)
                and math.isfinite(float(raw_win)) and float(raw_win) > 0
                else 1800.0)
    start_retry = cfg.get("fast_prefill_safe_mode_start_retry") is True
    return {"enabled": enabled, "strikes": strikes, "window_s": window_s, "start_retry": start_retry}


def _startup_log_blocks_t0(log_path: str | None, start_offset: int) -> bool:
    """GLMNEXT-83 WP1 (T0, security P3 & privacy §4.6): scan only bytes appended to log_path since start_offset,
    inspecting only lines starting with 'ERROR fast_prefill_open_failed '. Returns True (fail-closed, block T0)
    when log_path is absent or unreadable, or when any line has class=config or class=integrity."""
    if not log_path:
        return True
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            end = f.tell()
            if start_offset < 0 or start_offset > end:
                start_offset = 0
            f.seek(start_offset)
            chunk = f.read().decode("utf-8", "replace")
    except OSError:
        return True
    for raw_line in chunk.splitlines():
        line = raw_line.strip()
        if not line.startswith(_FAST_OPEN_FAILED_PREFIX):
            continue
        for kv in line[len(_FAST_OPEN_FAILED_PREFIX):].split():
            k, sep, v = kv.partition("=")
            if sep and k == "class" and v in _T0_BLOCK_CLASSES:
                return True
    return False


_LOGS: dict = {}
_LOGS_LOCK = threading.Lock()


def shared_log(path: str):
    """W206 (c, N8): one file object per log path for every child that writes it (the engine's stderr, the vision
    encoder's stderr, our own lines).  Two separate "a" opens give two file pointers: a child's writes do not seek
    to the end on Windows, so the vision encoder wrote over the engine's first lines (frontend-engine.log 1-10)."""
    key = os.path.normcase(os.path.abspath(path))
    with _LOGS_LOCK:
        f = _LOGS.get(key)
        if f is None or f.closed:
            f = open(path, "a", encoding="utf-8")
            _LOGS[key] = f
        return f
_PROMPT_SNAPSHOT_ERRORS = frozenset(("none", "alloc", "host_alloc", "unavailable", "boundary", "capacity", "injected", "copy", "sync", "save"))


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 prefix_cache: bool = False):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        self.prefix_cache = prefix_cache                  # GLMNEXT-32 Phase 2: a fake auto-pin cache (tests)
        self.prefix_cache_clears: list[str] = []
        end = [min(tokenizer.eog_ids)] if hasattr(tokenizer, "eog_ids") else tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t

    def prefix_cache_clear(self, scope: str = "all", timeout_s: float = 10.0) -> dict:
        """GLMNEXT-32 Phase 2: PrefixCacheUnsupported (501) by default; MockEngine(..., prefix_cache=True): cleared."""
        if scope not in _PREFIX_CACHE_CLEAR_SCOPES:
            raise ValueError("scope must be all, pins or turns")
        if not self.prefix_cache:
            raise PrefixCacheUnsupported("this engine has no auto-pin prefix cache")
        self.prefix_cache_clears.append(scope)
        return {"scope": scope, "slots": 0, "pins": 0, "used_mib": 0, "pin_used_mib": 0}


from serve.glm_vision import VisionError


class _ClientGone(ConnectionError):
    """W130: the client left while its images were encoded (a keep-alive write failed)."""


class _EarlyHeaders:
    """W130 (patch B): while a stream request's new images are encoded, send the SSE headers after
    vision.stream_header_after_s and an SSE comment every stream_keepalive_s, so a client's header/body timeouts
    (undici 300 s) do not fire.  GlmVision.prepare calls progress() only for new images, with an upper bound of the
    prompt's ids (max_tokens per new image); the headers go early only if that surely fits the context, so the
    context 400 stays an HTTP 400.  A warm cache, a text request or a quick encode writes nothing early."""

    def __init__(self, handler, svc, max_new):
        self.h, self.svc, self.max_new = handler, svc, max_new
        self.lock, self.done = threading.Lock(), threading.Event()
        self.thread, self.sent, self.gone = None, False, False
        svc.vision.hooks.progress = self.progress

    def fits(self, bound):                          # Service.prepare's context checks, on the bound
        room = self.svc.engine.max_context - CTX_SLACK - bound
        if room < 1 or bound > getattr(self.svc.vision, "max_positions", bound):
            return False
        return self.max_new is None or self.max_new <= 0 or self.max_new <= room or self.svc.fit_max_tokens

    def progress(self, bound, done, todo):          # request thread, before each new image
        if self.gone and self.svc.vision.stop_encode_on_disconnect:
            raise _ClientGone("the client left while its images were encoded")
        if self.thread is None and self.fits(bound):
            self.thread = threading.Thread(target=self._beat, daemon=True, name="early-headers")
            self.thread.start()

    def _beat(self):
        wait = self.svc.vision.stream_header_after_s
        while not self.done.wait(wait):
            with self.lock:
                if self.done.is_set():
                    return
                try:
                    if not self.sent:
                        self.sent = True                # no status can be sent after this, even if the write fails
                        self.h._sse()
                    self.h.wfile.write(b": keep-alive\n\n")   # the same SSE comment as during a long prefill
                    self.h.wfile.flush()
                except OSError:
                    self.gone = True
                    return
            wait = self.svc.vision.stream_keepalive_s

    def stop(self):                                 # -> True when the headers went out
        with self.lock:
            self.done.set()
        if self.thread is not None:
            self.thread.join()
        self.svc.vision.hooks.progress = None
        return self.sent


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineUnusable(ValueError):
    """W179: the engine's ERR said it can no longer serve (W206 (d)).  A ValueError like every other ERR (a stream
    says it as before), but a non-stream request gets 503 server_error, not 400: the request was not the cause."""


def _prefix_layout(ids, tok):
    """Best-effort rendered-marker labels, never message text. Offsets are in actual token bytes.

    A literal marker inside assistant content is ambiguous; these labels are hints, not a
    claim about original client message indexes. System tool schemas are not tool calls.
    """
    pieces = [tok.token_bytes(t) if hasattr(tok, "token_bytes") else
              tok.decode([t]).encode("utf-8") for t in ids]
    data = b"".join(pieces)
    offsets, offset = [], 0
    for piece in pieces:
        offsets.append(offset)
        offset += len(piece)
    role, message, section = "unknown", -1, "template"
    events = [(0, role, message, section)]
    pattern = rb"<\|(system|user|assistant|observation)\|>|</?think>|</?tool_call>"
    for match in re.finditer(pattern, data):
        tag = match.group()
        if match.group(1):
            role = match.group(1).decode("ascii")
            role = "tool" if role == "observation" else role
            message += 1
            section = "content"
        elif role == "assistant":
            section = {b"<think>": "thinking", b"</think>": "content",
                       b"<tool_call>": "tool_call", b"</tool_call>": "content"}[tag]
        else:
            continue
        events.append((match.start(), role, message, section))
    starts = [e[0] for e in events]
    spans = []
    for i, pos in enumerate(offsets):
        label = events[bisect_right(starts, pos) - 1][1:]
        if not spans or spans[-1][1:] != label:
            spans.append((i, *label))
    return spans


class _PrefixDiag:
    """Opt-in GLM Sequence.fed mirror. Only bounded token windows reach logs/metrics.

    Length completion leaves the last emitted token unforwarded. Greedy MTP can feed
    EOG before Sequence stops emitting the round. Cancellation can happen either side
    of forward, or reset a partial prompt callback. Keep possible lengths in these
    cases; a following positive reused can resolve them. ERR has unknown cache state.
    """
    def __init__(self):
        self.previous = None
        self.emitted = []
        self.sequence = 0

    @staticmethod
    def _where(state, index):
        if state is None or index is None or state["fed"] is None:
            return None
        ids = state["fed"]
        if index >= len(ids):
            return {"part": "end"}
        label = {"part": "prompt" if index < state["prompt_length"] else "generated"}
        spans = state["layout"]
        if spans:
            span = spans[bisect_right([s[0] for s in spans], index) - 1]
            label.update(role=span[1], rendered_message_index=span[2], section=span[3],
                         classification="rendered_markers_heuristic")
        return label

    # A token that is a template marker (role tag, think / tool-call tag) carries no user text, so its id is kept.
    _MARKER = re.compile(rb"<\|[^|<>]{1,40}\|>|</?think>|</?tool_call>|</?arg_key>|</?arg_value>|\[gMASK\]|<sop>|<eop>")

    @staticmethod
    def _kind(tok, token):
        """Masked token for the diagnostic window (user 2026-10-18: no recoverable text in the logs).

        Template markers keep their id; a whitespace-only token becomes "ws"; every other token becomes "text"
        (its id is not recorded, so no fragment of a question or of thinking can be decoded from the log).
        """
        types = getattr(tok, "token_types", None) if tok is not None else None
        if types is not None and 0 <= token < len(types) and types[token] in (2, 3, 4):
            return token
        try:
            piece = (tok.token_bytes(token) if hasattr(tok, "token_bytes") else
                     tok.decode([token]).encode("utf-8")) if tok is not None else None
        except (ValueError, IndexError, KeyError, TypeError):
            piece = None
        if piece is None:
            return "text"
        if _PrefixDiag._MARKER.fullmatch(piece):
            return token
        return "ws" if not piece.strip() else "text"

    @staticmethod
    def _window(ids, index, tok=None):
        if ids is None or index is None:
            return None
        start = max(0, index - 4)
        return {"start": start, "tokens": [_PrefixDiag._kind(tok, t) for t in ids[start:index + 5]]}

    @staticmethod
    def _window_same(previous, current, index):
        """Per position of the window: is the previous token the same as the current one (computed on the real ids)."""
        if previous is None or index is None:
            return None
        start = max(0, index - 4)
        a, b = previous[start:index + 5], current[start:index + 5]
        return [i < len(a) and i < len(b) and a[i] == b[i] for i in range(max(len(a), len(b)))]

    def begin(self):
        self.emitted = []
        self.prompt_read = None
        self.sequence += 1
        self.started = time.monotonic()

    def finish(self, ids, last, image, cancel, closed, tok, mtp_stop_possible, image_prefix_reuse=False):
        """W229 (fix4 1): image_prefix_reuse = the engine said INFO image_prefix_reuse=1 at its start (it keeps the
        prefix with an image), so an image no longer means image_disables_reuse (it stays True without the INFO)."""
        now = time.monotonic()
        previous = self.previous
        prior = previous["fed"] if previous else []
        lengths = list(previous["lengths"]) if previous else [0]
        reused = last.get("reused")
        if prior is not None and reused and reused in lengths and ids[:reused] == prior[:reused]:
            lengths = [reused]  # native observation resolves a previously ambiguous tail
        if prior is not None and len(lengths) == 1:
            prior = prior[:lengths[0]]
        index, comparison = None, "first_request"
        if previous:
            if prior is None:
                comparison = "unknown_previous_fed"
            else:
                common = next((i for i, (a, b) in enumerate(zip(prior, ids)) if a != b),
                              min(len(prior), len(ids)))
                if common < min(lengths):
                    index = common
                    comparison = "prompt_shorter" if common == len(ids) else "mismatch"
                elif len(lengths) > 1:
                    comparison = "ambiguous_previous_fed"
                else:
                    comparison = "prefix_match"  # extra current tokens do not prevent reuse
        native_finish = last.get("finish")
        state = "exact"
        fed = list(ids) + self.emitted[:-1]
        fed_lengths = [len(fed)]
        if native_finish is None:
            state, fed = "unknown_error", None
        elif native_finish == "cancel":
            state = "ambiguous_cancel"
            fed = list(ids) + self.emitted
            fed_lengths = ([len(fed) - 1, len(fed)] if self.emitted else
                           sorted({0, self.prompt_read or last.get("reused") or 0}))
            fed = fed[:max(fed_lengths)]
        elif last.get("generated") != len(self.emitted):
            state, fed = "unknown_token_count", None
        elif native_finish == "stop" and mtp_stop_possible and not image and len(self.emitted) > 1:
            state = "ambiguous_mtp_eog"
            fed = list(ids) + self.emitted
            fed_lengths = [len(fed) - 1, len(fed)]
        layout = []
        if tok is not None and fed is not None:
            try:
                layout = _prefix_layout(fed, tok)
            except (ValueError, IndexError, KeyError, TypeError):
                pass  # e.g. image sentinel ids: exact token comparison still remains useful
        current = {"fed": list(ids), "prompt_length": len(ids), "layout": []}
        if tok is not None:
            try:
                current["layout"] = _prefix_layout(ids, tok)
            except (ValueError, IndexError, KeyError, TypeError):
                pass
        record = {
            "version": 2, "request_sequence": self.sequence,
            "previous_fed_length": lengths[0] if prior is not None and len(lengths) == 1 else None,
            "previous_fed_length_range": [min(lengths), max(lengths)] if prior is not None else None,
            "previous_prompt_length": previous["prompt_length"] if previous else None,
            "prompt_length": len(ids), "reused": last.get("reused"),
            **({"prompt_snapshot_used": bool(last["prompt_snapshot_used"])} if "prompt_snapshot_used" in last else {}),
            **{key: last[key] for key in ("prompt_reuse_reason", "prompt_snapshot_error") if key in last},
            **({"fast_prefill": last["fast_prefill"]} if "fast_prefill" in last else {}),   # W206 (b)
            "comparison": comparison, "first_mismatch": index,
            "previous_location": self._where(previous, index),
            "current_location": self._where(current, index),
            "previous_window": self._window(prior[:min(lengths)] if prior is not None else None, index, tok),
            "current_window": self._window(ids, index, tok),
            "window_same": self._window_same(prior[:min(lengths)] if prior is not None else None, ids, index),
            "window_masking": "text tokens masked; template markers kept as ids; ws = whitespace only",
            "previous_has_image": previous["image"] if previous else False,
            "has_image": bool(image),
            "image_disables_reuse": (not image_prefix_reuse) and bool(image or (previous and previous["image"])),
            "previous_finish": previous["finish"] if previous else None,
            "after_cancel": previous["cancel"] if previous else False,
            "after_error": previous["error"] if previous else False,
            "since_previous_s": round(self.started - previous["ended"], 6) if previous else None,
            "previous_fed_state": previous["state"] if previous else "empty",
            "fed_state": state, "fed_length": fed_lengths[0] if fed is not None and len(fed_lengths) == 1 else None,
            "fed_length_range": [min(fed_lengths), max(fed_lengths)] if fed is not None else None,
            "raw_generated": len(self.emitted), "native_finish": native_finish,
        }
        self.previous = {"fed": fed, "prompt_length": len(ids), "layout": layout, "state": state,
                         "lengths": fed_lengths,
                         "image": bool(image), "ended": now,
                         "finish": "error" if native_finish is None else native_finish,
                         "cancel": bool(cancel or native_finish == "cancel" or (closed and native_finish != "stop")),
                         "error": native_finish is None}
        self.emitted = []
        return record


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line:
                    say("arena", f"loading the experts into RAM ({size}) and locking part of them for the GPU.\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, *, safe_mode: dict | None = None, _t0_retry: bool = False):
        if not hasattr(self, "spawn_configured"):        # GLMNEXT-83 WP1 (§3.1.4): keep original configured args across restart()
            self.spawn_configured = (exe, list(args), cwd, log, env)
            self._safe_mode_strikes = []
            self._safe_mode_degraded = False
            self._safe_mode_kind = None
            self._safe_mode_degraded_at_unix = None
            self._safe_mode_removed_args = 0
            self._safe_mode_state = None
            if safe_mode is not None:
                self.fast_prefill_safe_mode = bool(safe_mode.get("enabled", False))
                self.fast_prefill_safe_mode_strikes = int(safe_mode.get("strikes", 2))
                self.fast_prefill_safe_mode_window_s = float(safe_mode.get("window_s", 1800.0))
                self.fast_prefill_safe_mode_start_retry = bool(safe_mode.get("start_retry", False))
            self._refresh_safe_mode_state()
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        diag_env = env if env is not None else os.environ
        self.prefix_diag = _PrefixDiag() if (
            diag_env.get("SEIDAN_PREFIX_DIAG") == "1" or diag_env.get("SPARSION_PREFIX_DIAG") == "1" or diag_env.get("STRATA_GLM_PREFIX_DIAG") == "1"
        ) else None
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.log = shared_log(log) if log else subprocess.DEVNULL     # W206 (c): one file pointer per log
        self.report_dir = next((b for a, b in zip(args, args[1:]) if a == "--fast-prefill-report-dir"), None)
        self.unusable = None             # W206 (d): the ERR that said the engine can no longer serve
        log_start_offset = 0
        if log:
            try:
                log_start_offset = os.path.getsize(log)
            except OSError:
                log_start_offset = 0
        loading = threading.Event()                     # set once READY: the narrator below stops
        if log:
            threading.Thread(target=narrate_start, args=(log, log_start_offset, args, loading),
                             daemon=True).start()
        try:
            self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8",
                                         bufsize=1, env=env)
        except BaseException:                           # W138: the narrator above would say "still starting" for good
            loading.set()
            raise
        self.max_context = 0
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        try:                             # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        for line in self.proc.stdout:
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                break
        loading.set()
        if self.max_context <= 0:
            orig_err = RuntimeError("the engine exited before it was ready" + (f" (see {log})" if log else ""))
            # GLMNEXT-83 WP1 (T0): optional single retry without --fast-prefill-* when engine exited before READY
            if (not _t0_retry and bool(getattr(self, "fast_prefill_safe_mode", False))
                    and bool(getattr(self, "fast_prefill_safe_mode_start_retry", False))
                    and not getattr(self, "_safe_mode_degraded", False)
                    and not getattr(self, "ready_timed_out", False)
                    and _has_fast_prefill_args(args)):
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
                if self.log not in (None, subprocess.DEVNULL):
                    try:
                        self.log.flush()
                    except (OSError, ValueError):
                        pass
                if not _startup_log_blocks_t0(log, log_start_offset):
                    if self._activate_safe_mode("start_failed"):
                        try:
                            self.__init__(*self.spawn, _t0_retry=True)
                            return
                        except Exception:
                            raise orig_err from None
            raise orig_err
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        if getattr(self, "_safe_mode_degraded", False):  # GLMNEXT-83 WP1 (§3.1.5): degraded start advertises fast_prefill=0
            for k in _FAST_INFO_KEYS:
                self.info.pop(k, None)
            self.info["fast_prefill"] = 0
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        self._pump_thread = threading.Thread(target=self._pump, daemon=True)
        self._pump_thread.start()

    def _pump(self):
        proc, lines = self.proc, self.lines              # W206: this process's own pipe and queue
        for line in proc.stdout:
            lines.put(line)
        if self.proc is proc:                            # W206: not a newer process started by restart() meanwhile
            self.ended = True                           # its output closed: it is gone, even before the OS says so
        lines.put(None)

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - check the engine log for details.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and not getattr(self, "unusable", None) and self.proc.poll() is None

    def _is_fast_prefill_err(self, text: str) -> bool:
        """GLMNEXT-83 WP1 (§3.1.2, §4.2): structured route=broken first, DLL-caused ERR regex second."""
        fast = getattr(self, "_fast", None)
        if isinstance(fast, dict):
            req = fast.get("request")
            if isinstance(req, dict) and req.get("route") == "broken":
                return True
        return bool(_FAST_PREFILL_UNUSABLE.search(text))

    def _in_fast_prefill(self) -> bool:
        """GLMNEXT-83 WP1 (§3.1.2): True while route.use == 1/'1' has arrived and request line has not yet."""
        fast = getattr(self, "_fast", None)
        if not isinstance(fast, dict):
            return False
        route = fast.get("route")
        if not isinstance(route, dict):
            return False
        return str(route.get("use")) == "1" and "request" not in fast

    def _refresh_safe_mode_state(self, now: float | None = None) -> dict:
        """GLMNEXT-83 WP1 (§4.1): atomically replace the read-only snapshot dict (FIFO writer only; no extra lock)."""
        now = self._clock() if now is None else now
        window = float(getattr(self, "fast_prefill_safe_mode_window_s", 1800.0))
        strikes = tuple(t for t in getattr(self, "_safe_mode_strikes", ()) if now - t < window)
        self._safe_mode_strikes = list(strikes)
        active = bool(getattr(self, "_safe_mode_degraded", False))
        raw_kind = getattr(self, "_safe_mode_kind", None)
        kind = raw_kind if (active and raw_kind in _SAFE_MODE_KINDS) else None
        snap = {
            "enabled": bool(getattr(self, "fast_prefill_safe_mode", False)),
            "active": active,
            "kind": kind,
            "strikes_in_window": len(strikes),
            "strikes_max": int(getattr(self, "fast_prefill_safe_mode_strikes", 2)),
            "window_s": window,
            "degraded_at_unix": getattr(self, "_safe_mode_degraded_at_unix", None) if active else None,
            "removed_args": int(getattr(self, "_safe_mode_removed_args", 0)) if active else 0,
            "start_retry": bool(getattr(self, "fast_prefill_safe_mode_start_retry", False)),
            "_strike_times": strikes,
        }
        self._safe_mode_state = snap
        return snap

    def _activate_safe_mode(self, kind: str, now: float | None = None) -> bool:
        """GLMNEXT-83 WP1 (§3.1.3-3.1.6): strip --fast-prefill-* from in-memory self.spawn and mark DEGRADED."""
        if kind not in _SAFE_MODE_KINDS or getattr(self, "_safe_mode_degraded", False):
            return False
        exe, args, cwd, log, env = self.spawn
        stripped = strip_fast_prefill_args(args)
        removed = len(args) - len(stripped)
        if removed <= 0:
            return False
        self.spawn = (exe, stripped, cwd, log, env)
        self._safe_mode_degraded = True
        self._safe_mode_kind = kind
        self._safe_mode_degraded_at_unix = round(time.time(), 3)
        self._safe_mode_removed_args = removed
        dmsg = f"fast_prefill_safe_mode event=degraded kind={kind} removed_args={removed}"
        print(dmsg, flush=True)
        self._log_line(dmsg)
        self._refresh_safe_mode_state(now=now)
        return True

    def _record_fast_strike(self, kind: str, now: float | None = None) -> bool:
        """GLMNEXT-83 WP1 (§3.1.2-3.1.6): record at most 1 strike per request; return True if this strike degraded."""
        if kind not in _SAFE_MODE_KINDS:
            return False
        if not bool(getattr(self, "fast_prefill_safe_mode", False)) or getattr(self, "_safe_mode_degraded", False):
            return False
        if not _has_fast_prefill_args(self.spawn[1]):
            return False
        if getattr(self, "_in_generate", False) and getattr(self, "_fast_strike_recorded", False):
            return False
        self._fast_strike_recorded = True
        now = self._clock() if now is None else now
        window = float(getattr(self, "fast_prefill_safe_mode_window_s", 1800.0))
        limit = int(getattr(self, "fast_prefill_safe_mode_strikes", 2))
        strikes = [t for t in getattr(self, "_safe_mode_strikes", ()) if now - t < window]
        strikes.append(now)
        self._safe_mode_strikes = strikes
        smsg = (f"fast_prefill_safe_mode event=strike kind={kind} "
                f"strikes={len(strikes)}/{limit} window_s={window:g}")
        print(smsg, flush=True)
        self._log_line(smsg)
        if len(strikes) >= limit:
            degraded = self._activate_safe_mode(kind, now=now)
            if degraded:                                 # the one degraded restart may pass the cap (_self_exit_gate)
                self._degraded_restart_pending = True
            return degraded
        self._refresh_safe_mode_state(now=now)
        return False

    def safe_mode_state(self) -> dict | None:
        """GLMNEXT-83 WP1 (§3.1.6, §4.1): /metrics /health /JSONL view. None when disabled (byte-identical to R5.1.1)."""
        if not bool(getattr(self, "fast_prefill_safe_mode", False)):
            return None
        snap = getattr(self, "_safe_mode_state", None)
        now = self._clock()
        window = float(getattr(self, "fast_prefill_safe_mode_window_s", 1800.0))
        strikes_max = int(getattr(self, "fast_prefill_safe_mode_strikes", 2))
        start_retry = bool(getattr(self, "fast_prefill_safe_mode_start_retry", False))
        if snap is None:
            return {
                "enabled": True, "active": False, "kind": None, "strikes_in_window": 0,
                "strikes_max": strikes_max, "window_s": window, "degraded_at_unix": None,
                "removed_args": 0, "start_retry": start_retry,
            }
        in_win = sum(1 for t in snap["_strike_times"] if now - t < window)
        return {
            "enabled": True,
            "active": bool(snap["active"]),
            "kind": snap["kind"],
            "strikes_in_window": in_win,
            "strikes_max": strikes_max,
            "window_s": window,
            "degraded_at_unix": snap["degraded_at_unix"],
            "removed_args": int(snap["removed_args"]),
            "start_retry": start_retry,
        }

    def _note_err(self, text: str, *, allow_safe_mode: bool = True):
        """W206 (d, N1): an ERR saying the engine can no longer serve (broken survives reset(): every later request
        would end with ERR while the process lives) ends the process now, so the next request starts it again through
        the existing restart path (keep-alives, W138 cool-down).  Off with engine_restart_on_unusable false."""
        self._last_err = text                            # _self_exit_gate: what the engine said before it ended itself
        if not getattr(self, "restart_on_unusable", True) or not _ENGINE_UNUSABLE.search(text):
            return False
        # W179 (W177 F1): at most unusable_restart_max of these restarts in unusable_restart_window_s; past that the
        # engine is left as it is (R4: it stays, every request gets the ERR; Unload / Load starts it, and counts anew)
        now, window = self._clock(), self.unusable_restart_window_s
        times = [t for t in getattr(self, "unusable_restarts", ()) if now - t < window]
        self.unusable_restarts = times                   # not reset by restart() (__init__ does not set it)
        # GLMNEXT-83 WP1 (T1, §3.1.3): check DLL-caused strike / degradation BEFORE the unusable_restart_max cap
        # so the one degraded restart (with stripped args) still goes through even if the cap was reached.
        degraded_now = False
        if allow_safe_mode and self._is_fast_prefill_err(text):
            degraded_now = self._record_fast_strike("broken", now=now)
        if not degraded_now and len(times) >= self.unusable_restart_max:
            safe_err = _sanitize_engine_err(text)
            self.unusable_capped_err = safe_err          # W229 (fix4 2) + R5.1.1 L7 sanitized
            msg = (f"the engine said it can no longer serve ({safe_err}); not started again: "
                   f"{len(times)} restarts for this in the last {window / 60:g} min (limit); Unload and Load it")
            print(msg, flush=True)
            self._log_line(msg)
            return "capped"
        times.append(now)
        self.unusable_capped_err = None                  # W229: the window let it start again (not stuck any more)
        self.unusable = _sanitize_engine_err(text)
        msg = f"the engine said it can no longer serve ({self.unusable}); it is started again with the next request"
        print(msg, flush=True)
        self._log_line(msg)
        try:
            self.proc.kill()
        except OSError:
            pass
        return True

    _clock = staticmethod(time.monotonic)                # W179: the cap's clock (a test replaces it)
    unusable_restart_max, unusable_restart_window_s = 3, 1800.0     # W179: defaults; main() reads the config keys
    unusable_capped_err = None   # W229 (fix4 2): the ERR that hit the cap (not restarted); None after a DONE / restart
    prefill_quiet_poll_s = 1.0   # W229 (fix4 3): the quiet wait while the prompt is read (PP / fast prefill seen)
    fast_prefill_safe_mode = False                       # GLMNEXT-83 WP1 (§3.1.1): off by default (R5.1.1)
    fast_prefill_safe_mode_strikes = 2
    fast_prefill_safe_mode_window_s = 1800.0
    fast_prefill_safe_mode_start_retry = False

    def unusable_state(self) -> dict:
        """W179: the cap of the unusable restarts, for /metrics (engine.unusable_restart).  W229 (fix4 2): capped only
        says "the next broken ERR is not restarted" (true while it serves after 3 restarts too); currently_unusable
        says it is broken now past the cap (its ERR in last_error): until a request ends with DONE, a restart, or the
        window lets the next broken ERR start it again.  alive() and /health status stay as they were (R4)."""
        now, window = self._clock(), self.unusable_restart_window_s
        n = sum(1 for t in getattr(self, "unusable_restarts", ()) if now - t < window)
        capped = bool(getattr(self, "restart_on_unusable", True)) and n >= self.unusable_restart_max
        err = self.unusable_capped_err if capped else None
        return {"restarts_in_window": n, "max": self.unusable_restart_max, "window_s": window, "capped": capped,
                "currently_unusable": err is not None, "last_error": err}

    def _log_line(self, text: str):
        if self.log is subprocess.DEVNULL or self.log is None:
            return
        try:
            self.log.write(text.rstrip("\r\n") + "\n")
            self.log.flush()
        except (OSError, ValueError):
            pass

    def _note_info(self, line: str):
        """W206 (b, N2): INFO fast_prefill_route / fast_prefill_request (engine stdout) -> the engine log and this
        request's record.  Other stdout INFO lines after READY stay ignored as before."""
        if line.startswith("INFO fast_prefill_route "):
            self._fast["route"] = _fast_fields(line, _FAST_ROUTE_KEYS)
        elif line.startswith("INFO fast_prefill_request "):
            self._fast["request"] = _fast_fields(line, _FAST_REQUEST_KEYS)
            if reason := vram_headroom_low(line):
                self._fast["vram_headroom_reason"] = reason
        else:
            return
        self._log_line(line)

    def _prune_report_dir(self):
        """W206 (e, N4): keep the newest fast_prefill_report_keep fp-<pid>-<seq>-{model.tsv,report.json} files of
        --fast-prefill-report-dir (the engine writes two per fast request and never removes them; the engine reads
        neither after the call - engine.cu 6186-6244).  Runs between requests (the FIFO: no call in flight).  Off
        (the R4 behaviour) without the config key."""
        keep = getattr(self, "report_keep", None)
        if not keep or not self.report_dir:
            return
        try:
            files = [e for e in os.scandir(self.report_dir) if e.is_file() and _FAST_FILE.fullmatch(e.name)]
            files.sort(key=lambda e: e.stat().st_mtime, reverse=True)
            for e in files[keep:]:
                try:
                    os.remove(e.path)
                except OSError:
                    pass
        except OSError:
            pass

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    RESTART_TRIES, RESTART_COOLDOWN_S = 3, 300.0     # W138: failed starts in a row before the cooldown, its length
    SELF_EXIT_CODE = 3        # the engine ended itself: a fast prefill call without a drain proof (ERR, then exit 3)
    _degraded_restart_pending = False

    def _self_exit_code(self):
        """The old process's exit code when it has ended (it is waited for briefly once its output closed), else None."""
        proc = getattr(self, "proc", None)
        if proc is None:
            return None
        try:
            code = proc.poll()
            if code is None and getattr(self, "ended", False):
                code = proc.wait(timeout=5)
            return code
        except Exception:                                # noqa: BLE001 - not known: not a self-exit
            return None

    def _self_exit_gate(self, *, count: bool = True):
        """An engine that ended itself with exit code 3 (a fast prefill call without a drain proof: it printed its ERR
        and left without its teardown) is an engine that can no longer serve: with engine_restart_on_unusable false,
        or after unusable_restart_max of these restarts in unusable_restart_window_s, it is not started again
        automatically - the same answer as a live unusable engine past the cap (Unload and Load it; EngineUnusable, a
        503).  An exit whose ERR already started this restart through _note_err (self.unusable) is not counted twice,
        an already-counted dead process is not counted again if a start attempt failed before replacing self.proc,
        and the one degraded restart of fast_prefill_safe_mode passes the cap (as in _note_err).  Any other exit code:
        nothing (the restart as before)."""
        proc = getattr(self, "proc", None)
        if proc is None or self._self_exit_code() != self.SELF_EXIT_CODE or getattr(self, "unusable", None):
            return
        if getattr(self, "_self_exit_counted_proc", None) is proc:
            return
        said = _sanitize_engine_err(getattr(self, "_last_err", None) or "fast prefill: quarantined (no drain proof)")
        if not getattr(self, "restart_on_unusable", True):
            msg = (f"the engine ended itself (exit code {self.SELF_EXIT_CODE}: {said}); it is not started again "
                   "automatically (engine_restart_on_unusable is false); Unload and Load it in the Monitor")
            print(msg, flush=True)
            self._log_line(msg)
            raise EngineUnusable(msg)
        now, window = self._clock(), self.unusable_restart_window_s
        times = [t for t in getattr(self, "unusable_restarts", ()) if now - t < window]
        self.unusable_restarts = times
        if not getattr(self, "_degraded_restart_pending", False) and len(times) >= self.unusable_restart_max:
            self.unusable_capped_err = said              # /metrics: currently_unusable, as for a live engine
            msg = (f"the engine ended itself (exit code {self.SELF_EXIT_CODE}: {said}); it is not started again "
                   f"automatically (the limit of restarts for this: {len(times)} in the last {window / 60:g} min); "
                   "Unload and Load it in the Monitor")
            print(msg, flush=True)
            self._log_line(msg)
            raise EngineUnusable(msg)
        if not count:
            return
        times.append(now)
        self._self_exit_counted_proc = proc
        msg = f"the engine ended itself (exit code {self.SELF_EXIT_CODE}: {said}); it is started again"
        print(msg, flush=True)
        self._log_line(msg)

    def restart(self):
        """Start the engine again (the same command) after it died; the new process has its own line queue."""
        self._self_exit_gate(count=False)                # enforce engine_restart_on_unusable and cap before cooldown
        fails, since = getattr(self, "restart_failures", 0), getattr(self, "restart_failed_at", 0.0)
        wait = self.RESTART_COOLDOWN_S - (time.monotonic() - since)
        if fails >= self.RESTART_TRIES and wait > 0:  # W138: no load after load while it cannot start
            raise EngineDied(f"the engine could not be started {fails} times in a row; it is tried again in "
                             f"{wait:.0f} s (or Unload and Load it in the Monitor)")
        self._self_exit_gate(count=True)                 # count this exited process at most once when launching
        self._degraded_restart_pending = False
        try:
            self.proc.kill()
        except OSError:
            pass
        try:                                             # W207: the old process has ended (its 5090 / V100 memory is
            self.proc.wait(timeout=30)                   # given back) before the new one sizes --fill-5090 -1 and
        except Exception:                                # --v100-experts -1; at once when it had already ended
            pass
        pump = getattr(self, "_pump_thread", None)       # W206: the old pump has seen its EOF before "ended" is reset
        if pump is not None:
            pump.join(10)
        info = dict(self.info)
        diag = self.prefix_diag
        ctx, can_stop, old = self.max_context, self.can_stop, self.proc
        self.ended, self.max_context, self.ready_timed_out = False, 0, False
        limit = getattr(self, "restart_ready_timeout_s", None)    # W134 (K2, off unless configured)
        timer = threading.Timer(limit, self._kill_unready, (old,)) if limit else None
        if timer is not None:
            timer.daemon = True
            timer.start()
        try:
            self.__init__(*self.spawn)
        except Exception as e:                    # W134 (K1): a failed start keeps the context and stays "ended", so the
            try:                                  # next request starts it again (it used to leave max_context 0: every
                self.proc.kill()                  # request a 400 "exceeds the context (0)" until the server restarted)
            except OSError:
                pass
            why = f"not ready within {limit:g} s" if self.ready_timed_out else _sanitize_engine_err(str(e))
            self.max_context, self.can_stop, self.info, self.prefix_diag, self.ended = ctx, can_stop, info, diag, True
            if getattr(self, "_safe_mode_degraded", False):
                for k in _FAST_INFO_KEYS:
                    self.info.pop(k, None)
                self.info["fast_prefill"] = 0
            self.restart_failures, self.restart_failed_at = fails + 1, time.monotonic()     # W138
            print(f"the engine could not be started again: {why}", flush=True)
            raise EngineDied("the engine could not be started again") from None
        finally:
            if timer is not None:
                timer.cancel()
        self.restart_failures = 0                             # W138
        self.unusable_capped_err = None                       # W229 (fix4 2): a new process
        if getattr(self, "_safe_mode_degraded", False):       # GLMNEXT-83 WP1 (§3.1.5): drop stale fast prefill keys
            for k in _FAST_INFO_KEYS:
                info.pop(k, None)
        self.info = {**info, **self.info}
        if getattr(self, "_safe_mode_degraded", False):
            for k in _FAST_INFO_KEYS:
                self.info.pop(k, None)
            self.info["fast_prefill"] = 0
        self._prune_report_dir()                              # W179: at each start too (the old process has ended)
        if diag is not None:
            if diag.previous:
                diag.previous.update(fed=[], lengths=[0], layout=[], state="process_restart")
            self.prefix_diag = diag

    def _kill_unready(self, old):
        """W134 (K2): engine_restart_ready_timeout_s passed and the started engine has not said READY: end it, so
        restart() fails (503 / an error event) instead of waiting for good."""
        if self.proc is not old and self.max_context <= 0:
            self.ready_timed_out = True
            try:
                self.proc.kill()
            except OSError:
                pass

    def prefix_cache_clear(self, scope: str = "all", timeout_s: float = 10.0) -> dict:
        """GLMNEXT-32 Phase 2 (M3): PCACHE CLEAR <scope> on the engine pipe; the caller holds the FIFO (between
        requests).  -> the INFO prefix_cache_cleared values.  PrefixCacheUnsupported: no auto-pin cache (not sent, or
        ERR expected GEN); ValueError: a bad scope; EngineDied: EOF; TimeoutError: no answer within timeout_s (a late
        answer is applied by the next request, never taken for a token)."""
        if scope not in _PREFIX_CACHE_CLEAR_SCOPES:
            raise ValueError("scope must be all, pins or turns")
        if (getattr(self, "info", {}) or {}).get("prefix_cache_pin") != 1:
            raise PrefixCacheUnsupported("this engine has no auto-pin prefix cache (--prefix-cache-auto-pin 1)")
        try:
            self.proc.stdin.write(f"PCACHE CLEAR {scope}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("the engine did not answer PCACHE CLEAR in time")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError("the engine did not answer PCACHE CLEAR in time") from None
            if line is None:
                self.lines.put(None)                     # the next reader sees the end too
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if line.startswith("INFO prefix_cache_cleared"):
                return _parse_prefix_cache_cleared(line)
            if line.startswith("ERR"):
                text = line[4:].strip()
                if text.startswith("expected GEN"):
                    raise PrefixCacheUnsupported("the engine does not accept PCACHE (no auto-pin prefix cache)")
                if text.startswith("prefix_cache_clear bad_scope"):
                    raise ValueError("scope must be all, pins or turns")
                raise RuntimeError(_sanitize_engine_err(text))

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        # Optional keyed extensions never shift/reinterpret the existing positional fields.
        for field in f[11:]:
            key, sep, value = field.partition("=")
            if sep and key == "prompt_reuse_reason" and value in _PROMPT_REUSE_REASONS:
                self.last[key] = value
            if sep and key == "prompt_snapshot_error" and value in _PROMPT_SNAPSHOT_ERRORS:
                self.last[key] = value
            if sep and key in _ENGINE_TRANSFER_KEYS + _PROMPT_SNAPSHOT_KEYS + _ENGINE_MTP_DONE_KEYS and value.isascii() and value.isdecimal():
                try:
                    count = int(value)
                except ValueError:                       # malformed/overlong extension: keep valid DONE fields
                    continue
                self.last[key] = count
            # GLMNEXT-32 Phase 2 (--prefix-cache-report 1): decimal values of bounded length, enums by whitelist
            if sep and key in _PREFIX_CACHE_ENUM_KEYS:
                if value in _PREFIX_CACHE_ENUM_KEYS[key]:
                    self.last[key] = value
            elif sep and key in _PREFIX_CACHE_DONE_KEYS and value.isascii() and value.isdecimal() and \
                    len(value) <= _PREFIX_CACHE_MAX_DIGITS:
                self.last[key] = int(value)
        return self.last

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
        return keys + StrataEngine.projection_key(sampling)

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, frontend_timing=None):
        diag = self.prefix_diag
        if diag is None:
            yield from self._generate(ids, max_new, sampling, cancel, embeddings, frontend_timing)
            return
        diag.begin()
        before, closed = self.last, False
        try:
            yield from self._generate(ids, max_new, sampling, cancel, embeddings, frontend_timing)
        except GeneratorExit:
            closed = True
            raise
        finally:
            last = self.last if self.last is not before else {}
            args = self.spawn[1]
            mtp = not any(a == "--mtp" and b == "0" for a, b in zip(args, args[1:]))
            # Use the values actually sent, not ignored/invalid frontend values.
            keys = self.sampling_keys(sampling or {}).split()
            greedy = not any(k.startswith(("temperature=", "penalty_repeat=", "penalty_freq=", "penalty_present="))
                             for k in keys)
            record = diag.finish(ids, last, embeddings, cancel.is_set(), closed,
                                 getattr(frontend_timing, "prefix_tokenizer", None), mtp and greedy,
                                 image_prefix_reuse=self.info.get("image_prefix_reuse") == 1)   # W229 (fix4 1)
            self.last = {**last, "prefix_diag": record}
            if frontend_timing is not None:
                frontend_timing.prefix_diag = record
            # R5.1.1 policy #3 (L8): when metrics JSONL is active, suppress duplicate prefix_diag stdout unless
            # SPARSION_PREFIX_DIAG_STDOUT=1 (or legacy STRATA_GLM_PREFIX_DIAG_STDOUT=1).
            spawn_env = self.spawn[4] if len(self.spawn) > 4 and isinstance(self.spawn[4], dict) else None
            pd_out_raw = os.environ.get("SEIDAN_PREFIX_DIAG_STDOUT")
            if pd_out_raw is None:
                pd_out_raw = os.environ.get("SPARSION_PREFIX_DIAG_STDOUT")
            if pd_out_raw is None:
                pd_out_raw = os.environ.get("STRATA_GLM_PREFIX_DIAG_STDOUT")
            if pd_out_raw is None and spawn_env is not None:
                pd_out_raw = spawn_env.get("SEIDAN_PREFIX_DIAG_STDOUT")
            if pd_out_raw is None and spawn_env is not None:
                pd_out_raw = spawn_env.get("SPARSION_PREFIX_DIAG_STDOUT")
            if pd_out_raw is None and spawn_env is not None:
                pd_out_raw = spawn_env.get("STRATA_GLM_PREFIX_DIAG_STDOUT")
            if pd_out_raw is not None and str(pd_out_raw).strip() != "":
                emit_pd_stdout = str(pd_out_raw).strip().lower() in ("1", "true", "on")
            else:
                emit_pd_stdout = not getattr(self, "_metrics_jsonl_active", False)
            if emit_pd_stdout:
                print("prefix_diag " + json.dumps(record, separators=(",", ":")), flush=True)

    def _generate(self, ids, max_new, sampling, cancel, embeddings=None, frontend_timing=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (every prefill_quiet_poll_s
        once a PP / INFO fast_prefill_route line came and until the first token, W229):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        self.progress = None
        self._fast = {}                                  # W206 (b)
        self._fast_strike_recorded = False               # GLMNEXT-83 WP1: at most 1 strike per request
        self._last_err = None                            # this request's ERR text (_self_exit_gate)
        self.last_stop_to_done_ms = None                 # R5.1.1: this request's STOP -> DONE/ERR/EOF (ms)
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        if embeddings and self.info.get("vision_input")=="GPI1":
            path=Path(embeddings).resolve().as_posix().encode("utf-8").hex()
            head=f"GEN {int(max_new)}{self.sampling_keys(sampling or {})} vision={path}"
        else:
            head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
                f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
        if frontend_timing is not None:
            frontend_timing.gen_started = time.perf_counter()
        try:
            self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            if self._in_fast_prefill():                  # GLMNEXT-83 WP1 (T2)
                self._record_fast_strike("died_in_fast")
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        limit = getattr(self, "progress_timeout_s", None)    # W134 (K3, off unless configured)
        quiet_since = time.monotonic()
        # W229 (fix4 3): from the first PP / INFO fast_prefill_route line to the first token (the prompt is read) the
        # wait is prefill_quiet_poll_s: the fast prefill's PP lines stop after its est_s while the DLL still runs, and
        # a 10 s wait made the keep-alives (and noticing a client that left: STOP) 10 s apart.  Decode keeps 10 s.
        reading = False
        self._in_generate = True
        try:
            while True:
                wait = self.prefill_quiet_poll_s if reading else 10
                try:
                    line = self.lines.get(timeout=min(wait, limit) if limit else wait)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if limit and time.monotonic() - quiet_since >= limit:
                        if self._in_fast_prefill():      # GLMNEXT-83 WP1 (T3): timeout kill while fast prefill running
                            self._record_fast_strike("timeout_in_fast")
                        try:                              # silent for engine_progress_timeout_s: end it, the next
                            self.proc.kill()              # request starts it again
                        except OSError:
                            pass
                        raise EngineDied(f"the engine sent nothing for {limit:g} s and was stopped")
                    yield None
                    continue
                quiet_since = time.monotonic()
                if line is None:
                    if self._in_fast_prefill():          # GLMNEXT-83 WP1 (T2): stdout EOF while fast prefill running
                        self._record_fast_strike("died_in_fast")
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                if line.startswith("T "):
                    reading = False                                  # W229: decode: the 10 s wait again
                    token = int(line[2:])
                    if self.prefix_diag is not None:
                        self.prefix_diag.emitted.append(token)
                    if frontend_timing is not None:
                        frontend_timing.raw_token()           # before stop filtering, parsing or downstream yields
                    if cancel.is_set():
                        return
                    yield token
                elif line.startswith("PP "):
                    reading = True                                   # W229 (fix4 3)
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                        if self.prefix_diag is not None:
                            self.prefix_diag.prompt_read = self.progress[0]
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("DONE"):
                    last = self._parse_done(line)
                    if last.get("finish") != "cancel":               # W229/W201 (fix4 2): cancel DONE does not prove healthy
                        self.unusable_capped_err = None
                    if self._fast:
                        last["fast_prefill"] = dict(self._fast)      # W206 (b)
                    if frontend_timing is not None:
                        frontend_timing.native_done(last)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    text = line[4:].strip()
                    kind = self._note_err(text)                      # W206 (d)
                    if kind == "capped":                             # W179: the cap; R4's behaviour, 503
                        raise EngineUnusable(text + "; it is not started again automatically (the limit of restarts "
                                             "for this); Unload and Load it in the Monitor")
                    if kind:
                        text += "; the engine is started again with the next request"
                        raise EngineUnusable(text)                   # W179: 503 when not streamed
                    raise ValueError(text)
                elif line.startswith("INFO fast_prefill_"):
                    if line.startswith("INFO fast_prefill_route "):
                        reading = True                               # W229 (fix4 3): the fast prefill starts
                    self._note_info(line)                            # W206 (b)
                elif line.startswith("INFO prefix_cache_cleared"):  # GLMNEXT-32 (M3): a PCACHE answer that came late
                    self.prefix_cache_late_clear = _parse_prefix_cache_cleared(line)
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                t_stop = None
                if self.can_stop:
                    t_stop = time.perf_counter()
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        if self._in_fast_prefill():      # GLMNEXT-83 WP1 (T2): stdin write failure during fast prefill
                            self._record_fast_strike("died_in_fast")
                while True:
                    line = self.lines.get()
                    if line is not None and line.startswith("INFO fast_prefill_"):
                        self._note_info(line)                        # W206 (b)
                    if line is not None and line.startswith("INFO prefix_cache_cleared"):   # GLMNEXT-32 (M3)
                        self.prefix_cache_late_clear = _parse_prefix_cache_cleared(line)
                    if line is not None and line.startswith("ERR"):
                        self._note_err(line[4:].strip(), allow_safe_mode=False)  # W206 (d); WP1: no strike on drain ERR
                    if line is None or line.startswith("ERR"):
                        if t_stop is not None:                       # R5.1.1: STOP -> ERR/EOF (self.last untouched)
                            s2d = round((time.perf_counter() - t_stop) * 1000.0, 1)
                            self.last_stop_to_done_ms = s2d
                            if frontend_timing is not None:
                                frontend_timing.stop_to_done_ms = s2d
                        break
                    if line.startswith("T ") and frontend_timing is not None:
                        frontend_timing.raw_token()           # include raw tokens discarded during STOP/drain
                    if line.startswith("T ") and self.prefix_diag is not None:
                        self.prefix_diag.emitted.append(int(line[2:]))
                    if line.startswith("DONE"):
                        last = self._parse_done(line)
                        if t_stop is not None:                       # R5.1.1: STOP -> DONE (kept out of `last`)
                            s2d = round((time.perf_counter() - t_stop) * 1000.0, 1)
                            self.last_stop_to_done_ms = s2d
                            if frontend_timing is not None:
                                frontend_timing.stop_to_done_ms = s2d
                        if last.get("finish") != "cancel":           # W229/W201 (fix4 2): cancel DONE does not prove healthy
                            self.unusable_capped_err = None
                        if self._fast:
                            last["fast_prefill"] = dict(self._fast)  # W206 (b)
                        if frontend_timing is not None:
                            frontend_timing.native_done(last)
                        break
            self._in_generate = False
            self._prune_report_dir()                                 # W206 (e)

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def _resolve_public_ips(hostname: str, port: int) -> list[str]:
    """Resolve hostname and require every returned IP to be globally routable (anti-SSRF)."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("invalid or disallowed image source") from exc
    if not infos:
        raise ValueError("invalid or disallowed image source")
    ips: list[str] = []
    for info in infos:
        addr_str = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr_str)
        except ValueError as exc:
            raise ValueError("invalid or disallowed image source") from exc
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError("invalid or disallowed image source")
        if str(ip) not in ips:
            ips.append(str(ip))
    return ips


def _assert_public_url(url: str) -> list[str]:
    """Validate that an http(s) URL resolves solely to globally routable IPs (anti-SSRF)."""
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid or disallowed image source")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return _resolve_public_ips(parsed.hostname, port)


class _PinnedPublicHTTPConnection(http.client.HTTPConnection):
    """Connects directly to an already-validated public IP to prevent DNS-rebinding SSRF."""
    def connect(self):
        ips = _resolve_public_ips(self.host, self.port)
        last_err: OSError | None = None
        for ip in ips:
            try:
                self.sock = socket.create_connection((ip, self.port), self.timeout, self.source_address)
                if self._tunnel_host:
                    self._tunnel()
                return
            except OSError as exc:
                last_err = exc
        raise last_err or OSError("failed to connect to validated public IP")


class _PinnedPublicHTTPSConnection(http.client.HTTPSConnection):
    """Connects directly to an already-validated public IP while preserving TLS SNI / hostname verification."""
    def connect(self):
        ips = _resolve_public_ips(self.host, self.port)
        last_err: OSError | None = None
        for ip in ips:
            raw_sock = None
            try:
                raw_sock = socket.create_connection((ip, self.port), self.timeout, self.source_address)
                server_hostname = self._tunnel_host if self._tunnel_host else self.host
                if self._tunnel_host:
                    self.sock = raw_sock
                    self._tunnel()
                    raw_sock = self.sock
                self.sock = self._context.wrap_socket(raw_sock, server_hostname=server_hostname)
                return
            except OSError as exc:
                if raw_sock is not None:
                    try:
                        raw_sock.close()
                    except OSError:
                        pass
                last_err = exc
        raise last_err or OSError("failed to connect to validated public IP")


class _SafePublicHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_PinnedPublicHTTPConnection, req)


class _SafePublicHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self):
        super().__init__(context=ssl.create_default_context())

    def https_open(self, req):
        return self.do_open(_PinnedPublicHTTPSConnection, req, context=self._context)


class _SafePublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _assert_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_PUBLIC_VISION_OPENER = urllib.request.build_opener(
    _SafePublicHTTPHandler(), _SafePublicHTTPSHandler(), _SafePublicRedirectHandler()
)


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    def __init__(self, cfg: dict, log=None, env: dict | None = None):
        args = [cfg["exe"], "--mmproj", cfg["mmproj"], "--model", cfg["model"]]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        self.allow_remote_urls = bool(cfg.get("allow_remote_urls", False))
        self.allow_local_paths = bool(cfg.get("allow_local_paths", False))
        self.allowed_dirs = tuple(cfg.get("allowed_dirs") or ())
        self.dir = Path(tempfile.mkdtemp(prefix="seidan-vision-"))
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL,
                                     text=True, encoding="utf-8", bufsize=1, env=env)
        line = self.proc.stdout.readline()
        if not line.startswith("READY"):
            raise RuntimeError("the vision encoder did not start: " + line.strip())
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}

    @staticmethod
    def load(
        source: str,
        *,
        allow_remote_urls: bool = False,
        allow_local_paths: bool = False,
        allowed_dirs: tuple[str, ...] = (),
        limit: int = 64 * 1024 * 1024,
    ) -> bytes:
        if not isinstance(source, str) or not source:
            raise ValueError("invalid or disallowed image source")
        if source.startswith("data:"):
            parts = source.split(",", 1)
            if len(parts) != 2:
                raise ValueError("invalid or disallowed image source")
            if len(parts[1]) > ((limit + 2) // 3) * 4 + 1024:
                raise ValueError("image data exceeds64MiB")
            data = base64.b64decode(parts[1])
            if len(data) > limit:
                raise ValueError("image data exceeds64MiB")
            return data
        if source.startswith(("http://", "https://")):
            if not allow_remote_urls:
                raise ValueError("remote image URLs are disabled by default; send a data: URL or set vision.allow_remote_urls=true")
            _assert_public_url(source)
            req = urllib.request.Request(source, headers={"User-Agent": "seidan"})
            with _SAFE_PUBLIC_VISION_OPENER.open(req, timeout=60) as r:
                data = r.read(limit + 1)
            if len(data) > limit:
                raise ValueError("image data exceeds64MiB")
            return data
        if not allow_local_paths:
            raise ValueError("local image paths are disabled by default; send a data: URL or set vision.allow_local_paths=true with vision.allowed_dirs")
        # Always reject UNC paths before touching the filesystem (prevents Windows SMB/NTLM credential leaks).
        if source.startswith(("\\\\", "//")):
            raise ValueError("invalid or disallowed image source")
        raw_path = source
        if source.lower().startswith("file://"):
            parsed = urlsplit(source)
            if parsed.netloc and parsed.netloc.lower() not in ("localhost",):
                raise ValueError("invalid or disallowed image source")
            raw_path = urllib.request.url2pathname(parsed.path)
            if raw_path.startswith(("\\\\", "//")):
                raise ValueError("invalid or disallowed image source")
        if not allowed_dirs:
            raise ValueError("invalid or disallowed image source")
        try:
            candidate = Path(raw_path).resolve(strict=True)
            allowed_roots = [Path(d).resolve() for d in allowed_dirs if d]
            if not any(candidate.is_relative_to(root) for root in allowed_roots):
                raise ValueError("invalid or disallowed image source")
            if not candidate.is_file():
                raise ValueError("invalid or disallowed image source")
            if candidate.stat().st_size > limit:
                raise ValueError("image data exceeds64MiB")
            return candidate.read_bytes()
        except ValueError:
            raise
        except OSError:
            raise ValueError("invalid or disallowed image source") from None

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG."""
        if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode(self, source: str) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens)."""
        data = self.normalize(self.load(
            source,
            allow_remote_urls=self.allow_remote_urls,
            allow_local_paths=self.allow_local_paths,
            allowed_dirs=self.allowed_dirs,
        ))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            self.proc.stdin.write(f"ENC {img} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def engine_health_info(engine) -> dict:
    """Effective numerical settings advertised by the pipe engine."""
    keys = ("rank_combine", "profile_sha256", "pack_metadata_sha256", "resolved_rank_version", "rank_N", "rank_N_l",
            "prefill_expert_mmq", "prefill_expert_mmq_contract", "prefill_expert_output_changes")
    return {k: v for k, v in getattr(engine, "info", {}).items() if k in keys}


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32")."""
    args = list(cfg["args"])
    from serve.glm_frontend import configured_pack
    if configured_pack(cfg):
        return args                           # GLM owns the V100 tier, not Qwen's layer split.
    if len(gpu_list(cfg)) > 1 and "--layer-split" not in args:
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    return args


def child_env(cfg: dict, parent_env=None) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ if parent_env is None else parent_env)
    if os.name == "nt":
        env = {key.upper(): value for key, value in env.items()}
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        key = str(k)
        env[key.upper() if os.name == "nt" else key] = str(v)
    for k, v in (cfg.get("env_defaults") or {}).items():
        key = str(k)
        aliases = KDA_GRAPH_ALIASES if key == KDA_GRAPH_KEY else (key,)
        # Check presence, including the empty string.
        if all(alias not in env for alias in aliases):
            env[key.upper() if os.name == "nt" else key] = str(v)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    def encode(self, text, parse_special=False):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if parse_special and text.startswith(s, i):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


class _GlmFrontendTiming:
    """One prepared ids object's clocks, then one native GEN's raw observations.
    Wall intervals use perf_counter; they are server observations, not client/GPU clocks.
    """
    def __init__(self, prepare_started=None):
        self.ids = self.path = None
        self.prepare_started = prepare_started
        self.prepare_finished = self.gen_started = None
        self.image_prepare_ms = 0.0 if prepare_started is not None else None
        self.first_raw = self.last_raw = self.done_at = None
        self.model_token_count = 0
        self.done = None

    def raw_token(self):
        now = time.perf_counter()
        if self.first_raw is None:
            self.first_raw = now
        self.last_raw = now
        self.model_token_count += 1

    def native_done(self, last):
        self.done_at = time.perf_counter()
        self.done = dict(last)                     # only this GEN may supply its DONE

    def snapshot(self):
        def ms(start, end):
            return round((end - start) * 1000.0, 3) if start is not None and end is not None else None
        span = self.last_raw - self.first_raw if self.model_token_count >= 2 else None
        intervals = self.model_token_count - 1
        return {"scope": "model_round", "image_prepare_ms": self.image_prepare_ms,
                "prepare_ms": ms(self.prepare_started, self.prepare_finished),
                "post_prepare_wait_ms": ms(self.prepare_finished, self.gen_started),
                "ttft_ms": ms(self.prepare_started, self.first_raw),
                "e2e_ms": ms(self.prepare_started, self.done_at),
                "model_token_count": self.model_token_count,
                "decode_tok_s": round(intervals / span, 3) if span is not None and span > 0 else None,
                "tpot_itl_ms": round(span * 1000.0 / intervals, 3) if span is not None and span > 0 else None,
                "native_done_received": self.done is not None}


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "glm5.3-flash",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.fifo = threading.Lock()
        self.restart_keepalive_s = None               # W134 (3): keep-alives while the engine starts again (None = off)
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0}
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        # R5.1.1: privacy-safe telemetry (DESIGN Part A). The JSONL writer is off unless main() connects one.
        self.metrics_writer = None                       # MetricsJsonlWriter | None
        self.privacy_strict = True                       # L1-L7: no tool names / text / raw errors in logs
        self.status_expose_tail = False                  # L5: GET /status keeps no answer tail / tool name
        self._req_seq = 0
        self._req_seq_lock = threading.Lock()
        self._tel_local = threading.local()              # the request thread's _ReqTelemetry (Service.run reads it)
        self.glm = hasattr(tokenizer, "eog_ids")
        self.stop_ids = set(tokenizer.eog_ids) if self.glm else set(
            tokenizer.encode(IM_END, parse_special=True) + tokenizer.encode("<|endoftext|>", parse_special=True))
        # GLMNEXT-32 Phase 2 (M3): the prefix cache's state for /metrics and /v1/status, read and written only under
        # status_lock (the HTTP threads never read engine.last).  None: the engine reports no prefix cache.
        self.prefix_cache_state = self._prefix_cache_initial()

    def _prefix_cache_initial(self) -> dict | None:
        """The state after an engine start (its INFO line before READY): enabled, the budgets, every count 0."""
        info = getattr(self.engine, "info", {}) or {}
        if "prefix_cache_pin" not in info:
            return None
        state = {"enabled": True, "auto_pin": info.get("prefix_cache_pin") == 1,
                 "budget_mib": _valid_int(info.get("prefix_cache_budget_mib")),
                 "pin_budget_mib": _valid_int(info.get("prefix_cache_pin_budget_mib"))}
        state.update({k: 0 for k in _PREFIX_CACHE_STATE_KEYS.values()})
        return state

    def _prefix_cache_after_restart(self) -> None:
        """E14 (R2-N5): every engine restart (both restart paths of run()) starts with an empty cache."""
        with self.status_lock:
            self.prefix_cache_state = self._prefix_cache_initial()
            if getattr(self.engine, "prefix_cache_late_clear", None) is not None:
                self.engine.prefix_cache_late_clear = None    # a late clear of the previous engine is stale

    def _note_prefix_cache(self, last: dict | None, cleared: dict | None = None) -> None:
        """Under status_lock: a finished request's counters, or a PCACHE CLEAR's values."""
        st = self.prefix_cache_state
        if st is None:
            return

        def apply_cleared(values: dict | None) -> None:
            if isinstance(values, dict):
                for name in ("slots", "pins", "used_mib", "pin_used_mib"):
                    v = _valid_int(values.get(name))
                    if v is not None:
                        st[name] = v

        late = getattr(self.engine, "prefix_cache_late_clear", None)
        if late:                                          # a clear that answered after its timeout
            self.engine.prefix_cache_late_clear = None
            apply_cleared(late)                           # older than this request's DONE: applied before it
        if isinstance(last, dict):
            for key, name in _PREFIX_CACHE_STATE_KEYS.items():
                v = _valid_int(last.get(key))
                if v is not None:
                    st[name] = v
        apply_cleared(cleared)                            # an explicit clear's answer is the newest

    def prefix_cache_clear(self, scope: str = "all", fifo_timeout_s: float = 30.0) -> tuple[int, dict]:
        """POST /v1/prefix_cache/clear (M3): PCACHE CLEAR inside the FIFO (between requests) -> (status, body).
        200 cleared (the state updated before the answer), 400 a bad scope, 501 no auto-pin cache, 503 busy / the
        engine gone, 504 no answer in time, 500 anything else."""
        if not isinstance(scope, str) or scope not in _PREFIX_CACHE_CLEAR_SCOPES:
            return 400, {"error": {"type": "invalid_request_error", "message": "scope must be all, pins or turns"}}
        if not hasattr(self.engine, "prefix_cache_clear"):
            return 501, {"error": {"type": "not_supported", "message": "this engine has no auto-pin prefix cache"}}
        if not self.fifo.acquire(timeout=fifo_timeout_s):
            return 503, {"error": {"type": "busy", "message": "the engine is busy; try again"}}
        try:
            try:
                res = self.engine.prefix_cache_clear(scope, getattr(self, "prefix_cache_clear_timeout_s", 10.0))
            except PrefixCacheUnsupported as e:
                return 501, {"error": {"type": "not_supported", "message": str(e)}}
            except ValueError as e:
                return 400, {"error": {"type": "invalid_request_error", "message": str(e)}}
            except EngineDied as e:
                return 503, {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
            except TimeoutError as e:
                return 504, {"error": {"type": "timeout", "message": str(e)}}
            except Exception:                             # noqa: BLE001 - never the engine's raw text to the client
                return 500, {"error": {"type": "server_error", "message": "the prefix cache could not be cleared"}}
            with self.status_lock:
                self._note_prefix_cache(None, res)
                st = dict(self.prefix_cache_state) if self.prefix_cache_state is not None else {}
            body = {"cleared": scope, "slots": st.get("slots", res.get("slots")), "pins": st.get("pins", res.get("pins")),
                    "used_mib": st.get("used_mib", res.get("used_mib")),
                    "pin_used_mib": st.get("pin_used_mib", res.get("pin_used_mib"))}
            return 200, body
        finally:
            self.fifo.release()

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"could not save the shared settings: {e}", flush=True)
        return self.shared

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None))

    def attach_metrics_writer(self, writer) -> None:
        """R5.1.1: connect (or, with None, disconnect) the JSONL writer.  While one is connected the engine's
        `prefix_diag {...}` stdout line is not repeated (L8; STRATA_GLM_PREFIX_DIAG_STDOUT=1 keeps it)."""
        self.metrics_writer = writer
        try:
            self.engine._metrics_jsonl_active = writer is not None
        except Exception:
            pass

    def new_telemetry(self, api: str) -> "_ReqTelemetry":
        """R5.1.1: a request's telemetry, numbered under a lock (1, 2, ... since the server started)."""
        with self._req_seq_lock:
            self._req_seq += 1
            seq = self._req_seq
        return _ReqTelemetry(api, seq)

    def emit_telemetry(self, tel: "_ReqTelemetry", status) -> None:
        """R5.1.1: settle the request's status / finish / err_code and hand its one line to the writer.  Never
        raises and never blocks (the writer only enqueues); a no-op without a writer."""
        try:
            if status is None:                      # nothing was answered: the client left, or a bug (500)
                status = 499 if tel.client_disconnected else 500
            status = int(status)
            tel.http_status = status
            gone = tel.client_disconnected or tel.finish_reason in ("disconnect", "cancel")
            if status == 499:
                tel.finish_reason = "disconnect"
                if tel.err_code is None:
                    tel.err_code = "client_gone"
            elif status >= 400:
                if not gone:                        # refused before the engine ran = rejected; after it = error
                    tel.finish_reason = "error" if status >= 500 or tel.rounds_seen > 0 else "rejected"
                if tel.err_code is None:
                    tel.err_code = {401: "auth_failed", 403: "mcp_forbidden", 415: "mcp_forbidden"}.get(
                        status, "bad_request" if status < 500 else "internal_error")
            elif tel.err_code is not None and not gone:
                tel.finish_reason = "error"         # an error written into a stream that had started (HTTP 200)
            if tel.err_code in ("engine_unusable", "engine_unusable_capped"):
                tel.engine_unusable = True
            if hasattr(self.engine, "unusable_state"):
                try:
                    if self.engine.unusable_state().get("currently_unusable"):
                        tel.engine_unusable = True
                except Exception:
                    pass
            if hasattr(self.engine, "safe_mode_state"):
                try:
                    sm = self.engine.safe_mode_state()
                    if sm is not None:
                        tel.fast_prefill_safe_mode = bool(sm.get("active"))
                except Exception:
                    pass
            writer = getattr(self, "metrics_writer", None)
            if writer is not None:
                writer.emit(tel.to_record())
        except Exception:
            pass

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating."""
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            s = dict(self.status)
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        return s["generated"] / max(1e-6, time.time() - s["first_token"])

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            hist = list(self.history)
            totals = dict(self.totals)
            pcs = dict(self.prefix_cache_state) if self.prefix_cache_state is not None else None   # GLMNEXT-32
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        sm = self.engine.safe_mode_state() if hasattr(self.engine, "safe_mode_state") else None
        engine = {"model": self.model, "max_context": self.engine.max_context, "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {}),
                  **({"unusable_restart": self.engine.unusable_state()}           # W179: the cap of (d)
                     if hasattr(self.engine, "unusable_state") else {}),
                  **({"fast_prefill_safe_mode": sm} if sm is not None else {})}   # GLMNEXT-83 WP1 (§3.1.6)
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        out = {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
               "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
               "hardware_static":
               tel["static"], "history": tel["history"], "time": now}
        if pcs is not None:                               # GLMNEXT-32 Phase 2: only when the engine reports a cache
            out["prefix_cache"] = {k: pcs.get(k) for k in ("used_mib", "slots", "pins", "pin_used_mib", "hits", "misses")}
            out["prefix_cache"]["hit_rate"] = _prefix_cache_hit_rate(pcs)
            out["prefix_cache"].update({k: pcs.get(k) for k in ("evictions", "pin_hits", "pin_saves", "pin_demotions",
                                                                "no_room")})
        return out

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            pcs = dict(self.prefix_cache_state) if self.prefix_cache_state is not None else None   # GLMNEXT-32
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        out = {
            "service": "seidan", "model": self.model,
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": 1, "requested": 1},       # one request at a time; more wait their turn
            "dialects": ["/v1/chat/completions", "/v1/messages"],
            "vision": {"enabled": images, "available": images, "error": None},
            "activity": {"requests": totals["requests"] + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}
        if pcs is not None:                               # GLMNEXT-32 Phase 2: only when the engine reports a cache
            out["prefix_cache"] = {"enabled": True, "auto_pin": bool(pcs.get("auto_pin")),
                                   "budget_gib": scaled(pcs.get("budget_mib"), 1024, 2),
                                   "used_gib": scaled(pcs.get("used_mib"), 1024, 2),
                                   "slots": pcs.get("slots"), "pinned": pcs.get("pins"),
                                   "hit_rate": _prefix_cache_hit_rate(pcs)}
        return out

    def prepare(self, messages, tools, kwargs, max_new=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context."""
        prepared = _GlmFrontendTiming(time.perf_counter()) if self.glm else None
        self.discard_prepared_image()
        try:
            if self.engine.max_context <= 0:          # W134 (K1): only while the engine starts again (this runs before
                raise EngineDied("the engine is starting again, try again in a minute or two")   # the FIFO): a 503,
            prompt = self.template.render(messages, tools=tools, **kwargs)    # not a 400 "exceeds the context (0)"
            ids = self.tok.encode(prompt, parse_special=True)
            self.embeddings.path = None
            images = images_of(messages)
            if images and self.glm:
                if self.vision is None or not hasattr(self.vision,"prepare"):
                    raise ValueError("GLM image encoder unavailable in this configuration")
                image_started = time.perf_counter()
                try:
                    with self.fifo:
                        ids,path=self.vision.prepare(prompt,images,self.tok)
                finally:
                    prepared.image_prepare_ms = round((time.perf_counter() - image_started) * 1000.0, 3)
                self.embeddings.path=path
            elif images:
                if self.vision is None:
                    raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                     "'vision'), so it cannot read images")
                pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
                start = self.tok.encode(VISION_START, parse_special=True)[0]
                # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
                # run on the GPU at the same time - an encode during a running request left that request stuck at
                # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
                # same FIFO as the requests.
                with self.fifo:
                    encoded = [self.vision.encode(src) for src in images]
                # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
                # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
                # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
                literal = self.tok.encode(IMAGE_PAD, parse_special=False)
                out, k = [], 0
                for j, t in enumerate(ids):
                    if t == pad and j > 0 and ids[j - 1] == start and k < len(encoded):
                        out += [pad] * encoded[k][1]
                        k += 1
                    elif t == pad:
                        out += literal
                    else:
                        out.append(t)
                if k != len(encoded):
                    raise ValueError("the prompt and its images do not match")
                ids = out
                combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
                with open(combined, "wb") as f:
                    for path, _ in encoded:
                        f.write(path.read_bytes())
                self.embeddings.path = combined
            room = self.engine.max_context - CTX_SLACK - len(ids)
            if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
                if room < 1:
                    raise ValueError(f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                     f"({self.engine.max_context}); requests are never truncated")
                max_new = room
            elif max_new > room:
                if not self.fit_max_tokens:
                    raise ValueError(f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                     f"({self.engine.max_context}); requests are never truncated")
                max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
            if prepared is not None:
                prepared.ids, prepared.path = ids, getattr(self.embeddings, "path", None)
                prepared.prepare_finished = time.perf_counter()
                self.embeddings.preparation = prepared
            return ids, kwargs.get("enable_thinking", True) is not False, max_new
        except BaseException:
            self.discard_prepared_image()
            raise

    def discard_prepared_image(self):
        path=getattr(self.embeddings,"path",None)
        self.embeddings.preparation = None                  # abandon/error/new prepare clears clocks as well as files
        self.embeddings.path=None
        if path:Path(path).unlink(missing_ok=True)

    def _note(self, n, evs):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            self.rate.append((time.time(), n))          # the live rate's window over the last RATE_WINDOW_S
            strict = getattr(self, "privacy_strict", True)
            expose = getattr(self, "status_expose_tail", False)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    # R5.1.1 L1/L5: the tool's name goes neither to the progress line nor to GET /status by default
                    s["phase"] = "writing a tool call" if strict else f"writing a tool call: {ev.call.name}"
                    if expose:
                        s["tool"] = ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                if expose:                                   # R5.1.1 L5: opt-in only (status_expose_tail true)
                    s["tail"] = (s.get("tail", "") + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(1e-6, now - s["first_token"])
            print(f"{s['phase']}: {s['generated']} of max {s.get('max_tokens')} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def _finish_run(self, ids, n, finish, sampling, cancel, raw_ids, last, frontend):
        """Finalize this request while its caller still owns the FIFO. Never reread engine.last here."""
        timings = request_timings(len(ids), n, last)
        frontend_fields = frontend.snapshot() if frontend is not None else None
        if frontend_fields is not None:
            timings = {**(timings or {}), "frontend": frontend_fields}
        with self.status_lock:
            started = self.status.get("started", time.time())
            loaded = str((getattr(self.engine, "info", {}) or {}).get("cvec", 0)) not in ("0", "", "None")
            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
            self.history.append({
                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                if loaded else None,
                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                "engine_generated": last.get("generated"),
                **{k: last[k] for k in _PROMPT_SNAPSHOT_KEYS + ("prompt_reuse_reason", "prompt_snapshot_error") if k in last},
                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                if n and last.get("generated") and last.get("decode_ms") else None,
                "hit_rate": hit_rate,
                **({"prefix_diag": last["prefix_diag"]} if "prefix_diag" in last else {}),
                **({"fast_prefill": last["fast_prefill"]} if "fast_prefill" in last else {}),   # W206 (b)
                **({"frontend": frontend_fields} if frontend_fields is not None else {}),
                **({"transfers": timings["transfers"]} if timings and "transfers" in timings else {}),
                **({"prefix_cache": pc_sub} if (pc_sub := _build_prefix_cache_subobject(last)) else {})})   # GLMNEXT-32
            self._note_prefix_cache(last)                 # GLMNEXT-32 Phase 2 (M3)
            t = self.totals
            t["requests"] += 1
            t["prompt_tokens"] += len(ids)
            t["reused"] += last.get("reused") or 0
            t["output_tokens"] += n
            t["prompt_ms"] += last.get("prompt_ms") or 0.0
            t["decode_ms"] += last.get("decode_ms") or 0.0
            if timings is not None:
                self.last_timings = dict(timings, at=int(time.time()))
            self.last_request_at = time.time()
            now = time.time()
            el = now - started
            ft = self.status.get("first_token")
            rate = n / max(1e-6, now - ft) if ft else 0.0
            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
            print(f"done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                  f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
            if raw_ids and (
                    os.environ.get("SEIDAN_UNSAFE_CONTENT_DEBUG") == "1" or os.environ.get("SPARSION_UNSAFE_CONTENT_DEBUG") == "1"
                    or os.environ.get("STRATA_UNSAFE_CONTENT_DEBUG") == "1") and \
                    not getattr(self, "privacy_strict", True):
                print(f"raw: {self.tok.decode(raw_ids)!r}", flush=True)     # R5.1.1 L4: explicit opt-in only
            elif raw_ids and (os.environ.get("SEIDAN_DEBUG") or os.environ.get("SPARSION_DEBUG") or os.environ.get("STRATA_DEBUG")):
                print(f"raw_summary: tokens={len(raw_ids)}", flush=True)
            self.status["busy"] = False
        return timings

    def _restart_with_pings(self):
        """W134 (3): the engine's restart (a minute or two) on a thread, a ("ping", None) every restart_keepalive_s
        meanwhile (a stream's keep-alive; it also notices a client that left).  The FIFO stays held until the restart
        has ended, also when the consumer stops early, so no request meets a half-started engine."""
        failed = []

        def go():
            try:
                self.engine.restart()
            except BaseException as e:                # noqa: BLE001 - handed to the request below
                failed.append(e)
        t = threading.Thread(target=go, daemon=True, name="engine-restart")
        t.start()
        try:
            while True:
                t.join(self.restart_keepalive_s)
                if not t.is_alive():
                    break
                yield "ping", None
        finally:
            t.join()
        if failed:
            raise failed[0]

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..})."""
        frontend, emb, timings = None, None, None
        queued = False
        tel = getattr(getattr(self, "_tel_local", None), "current", None)   # R5.1.1: the request's telemetry
        win_samples, win, win_last = [], collections.deque(), None           # the decode window rate (p50)
        had_tool_calls = False
        try:
            if self.glm:
                prepared = getattr(self.embeddings, "preparation", None)
                if prepared is not None and prepared.ids is ids:
                    frontend, emb = prepared, prepared.path
                    self.embeddings.preparation = None       # single-use; a later run cannot reuse this origin
                    if getattr(self.embeddings, "path", None) == emb:
                        self.embeddings.path = None          # the running request now owns the file
                else:
                    self.discard_prepared_image()            # mismatched ids must not borrow clocks or images
                    frontend = _GlmFrontendTiming()          # unknown preparation origin stays null
            else:
                emb = getattr(self.embeddings, "path", None)
            defaults = {**self.sampling_defaults, **self.shared}
            if defaults:
                req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
                sampling = {**defaults, **req_values}
            if tel is not None:
                try:
                    tel.set_sampling(sampling if isinstance(sampling, dict) else {})
                except Exception:
                    pass
            if self.glm:
                from serve.glm_frontend import GlmOutputParser
                parser = GlmOutputParser(thinking=thinking, tools=tools, stream_tools=True)
            else:
                parser = OutputParser(thinking=thinking, tools=tools, stream_tools=True)
            detok, n, finish = self.tok.stream() if self.glm else Detokenizer(self.tok), 0, "length"
            raw_ids = []
            with self.status_lock:
                self.status["queued"] += 1
                queued = True
            t_fifo = time.perf_counter()
            with self.fifo:
                if tel is not None:                        # R5.1.1: time waiting for the FIFO (summed over rounds)
                    tel.queue_wait_ms = round((tel.queue_wait_ms or 0.0) + (time.perf_counter() - t_fifo) * 1000.0, 1)
                with self.status_lock:
                    self.status["queued"] -= 1
                    queued = False
                active = False
                before = None
                native_timing = frontend is not None and isinstance(self.engine, StrataEngine)
                try:
                    if hasattr(self.engine, "alive") and not self.engine.alive():
                        code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                        print(f"the engine had stopped (exit code {code}); starting it again "
                              "(a minute or two) ...", flush=True)
                        if self.restart_keepalive_s:
                            yield from self._restart_with_pings()
                        else:
                            self.engine.restart()
                        print("the engine is running again", flush=True)
                        self._prefix_cache_after_restart()   # GLMNEXT-32 (E14, R2-N5): a new process, an empty cache
                        if tel is not None:
                            tel.engine_restarted = True      # R5.1.1: a restart that worked (a failed one: err_code)
                    # Snapshot only after FIFO admission/restart: a preceding queued request may have finished.
                    before = getattr(self.engine, "last", None)
                    with self.status_lock:
                        self.status.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                           started=time.time(), first_token=None, tool=None, tail="", max_tokens=max_new)
                        self.last_request_at = time.time()
                        self.rate.clear()
                        active = True
                    last_print = time.time()
                    if native_timing:
                        if self.engine.prefix_diag is not None:
                            frontend.prefix_tokenizer = self.tok
                        gen = self.engine.generate(ids, max_new, sampling, cancel, embeddings=emb,
                                                   frontend_timing=frontend)
                    else:
                        gen = self.engine.generate(ids, max_new, sampling, cancel, embeddings=emb) if emb else \
                            self.engine.generate(ids, max_new, sampling, cancel)
                    try:
                        for t in gen:
                            if t is None:
                                last_print = self._progress(last_print)
                                yield "ping", None
                                continue
                            if frontend is not None and not native_timing:
                                frontend.raw_token()         # custom GLM iterator; no native DONE is invented
                            n += 1
                            if tel is not None:              # R5.1.1: TTFT and the 2 s window rate, O(1) per token
                                now_p = time.perf_counter()
                                tel.note_first_raw(now_p)
                                win.append((now_p, n))
                                while len(win) > 1 and now_p - win[0][0] > RATE_WINDOW_S:
                                    win.popleft()
                                if win_last is None:
                                    win_last = now_p
                                elif now_p - win_last >= RATE_MIN_SPAN_S and now_p - win[0][0] >= RATE_MIN_SPAN_S:
                                    win_samples.append((n - win[0][1]) / (now_p - win[0][0]))
                                    win_last = now_p
                            if t in self.stop_ids:
                                finish = "stop"
                                raw_ids.append(t)
                                break
                            raw_ids.append(t)
                            evs = parser.feed(detok.push(t))
                            if any(ev.kind == "tool_call" for ev in evs):
                                had_tool_calls = True
                            self._note(n, evs)
                            last_print = self._progress(last_print)
                            for ev in evs:
                                yield "event", ev
                        if cancel.is_set():
                            finish = "cancel"
                    except EngineDied as e:
                        finish = "error"
                        if tel is not None:
                            tel.err_code = _classify_err_code(e, "engine")
                        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                        if getattr(self, "privacy_strict", True) and " Its log line: " in note:
                            note = note[:note.index(" Its log line: ")] + "."   # R5.1.1 L7: no engine log text
                        print(f"{e}. {note} The next request starts the engine again."
                              f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                              flush=True)
                        raise
                    except ValueError as e:
                        finish = "error"
                        if tel is not None:
                            tel.err_code = _classify_err_code(e, "engine")
                            if isinstance(e, EngineUnusable):
                                tel.engine_unusable = True
                        msg = _sanitize_engine_err(str(e), 300) if getattr(self, "privacy_strict", True) else e
                        print(f"the engine reported an error: {msg}", flush=True)     # R5.1.1 L7
                        raise
                    finally:
                        gen.close()                          # STOP/drain and DONE capture precede final metrics
                except GeneratorExit:
                    finish = "disconnect"
                    raise
                except BaseException:
                    if finish != "disconnect":
                        finish = "error"
                    raise
                finally:
                    if active:
                        if native_timing:
                            last = dict(frontend.done or {}) # request-owned DONE, including STOP/drain
                            if hasattr(frontend, "prefix_diag"):
                                last["prefix_diag"] = frontend.prefix_diag
                        else:
                            fresh = getattr(self.engine, "last", None)
                            last = dict(fresh or {}) if fresh is not before else {}
                        timings = self._finish_run(ids, n, finish, sampling, cancel, raw_ids, last, frontend)
                        if tel is not None:
                            try:                             # R5.1.1: numbers only; never fails the request
                                tel.record_run_result(last, frontend, n, finish, win_samples,
                                                      getattr(self.engine, "last_stop_to_done_ms", None),
                                                      had_tool_calls)
                            except Exception:
                                pass
                        # Completion metrics and busy-status cleanup finish before releasing this FIFO.
        finally:
            if queued:
                with self.status_lock:
                    self.status["queued"] -= 1
            if frontend is not None:
                frontend.ids = frontend.path = None
            if emb:
                Path(emb).unlink(missing_ok=True)              # after native drain; only this request's file
                if getattr(self.embeddings, "path", None) == emb:
                    self.embeddings.path = None
        if self.glm:
            for ev in parser.feed(detok.finish()):
                yield "event", ev
        for ev in parser.finish():
            yield "event", ev
        yield "done", {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                       "timings": timings}


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    transfers = {key: last[key] for key in _ENGINE_TRANSFER_KEYS
                 if isinstance(last.get(key), int) and not isinstance(last[key], bool) and last[key] >= 0}
    if transfers:
        transfers["scope"] = "successful_engine_operations_excluding_startup"
        for direction in ("h2d", "d2h", "v100"):
            total, prompt = f"{direction}_bytes", f"prompt_{direction}_bytes"
            if total in transfers and prompt in transfers and transfers[total] >= transfers[prompt]:
                transfers[f"decode_{direction}_bytes"] = transfers[total] - transfers[prompt]
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {}),
            **({"transfers": transfers} if transfers else {})}


def _convert(to_messages, req):
    """W134 (K4): the API's request -> template messages; a request of the wrong shape (messages a string, a content
    a number, a message without its role ...) is the client's error, a 400, not a closed connection."""
    try:
        return to_messages(req)
    except (AttributeError, TypeError, KeyError) as e:
        if not isinstance(req.get("messages", []), list):
            raise ValueError("messages must be an array of message objects") from None
        raise ValueError(f"malformed request: check the types of messages, their content and the other fields "
                         f"({type(e).__name__}: {e})") from None


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set SPARSION_DEBUG=1 to enable."""
    if not (os.environ.get("SEIDAN_DEBUG") or os.environ.get("SPARSION_DEBUG") or os.environ.get("STRATA_DEBUG")):
        return
    last = messages[-1] if messages else {}
    # R5.1.1 L3: no text preview and no client-chosen role string; the role is whitelisted, the text only counted
    role = _safe_role(last.get("role")) if isinstance(last, dict) and last else "none"
    chars = _last_message_chars(messages) or 0
    mt, mct = req.get("max_tokens"), req.get("max_completion_tokens")
    mt = mt if mt is None or (isinstance(mt, int) and not isinstance(mt, bool)) else "invalid"
    mct = mct if mct is None or (isinstance(mct, int) and not isinstance(mct, bool)) else "invalid"
    print(f"req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={mt!r}/{mct!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last_role={role} last_chars={chars}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        round_run = svc.run(ids, thinking, tools, max_new, sampling, cancel)
        try:
            for kind, x in round_run:
                if kind == "done":
                    done = x
                    continue
                if kind == "event":
                    ev: Event = x
                    if ev.call is not None and ev.call.name in mcp_names:
                        if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                            yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                        elif ev.kind == "tool_call":
                            calls.append(ev.call)
                        continue                             # its argument pieces are not streamed to the client
                    if ev.kind == "tool_call":
                        own_calls += 1
                    elif ev.kind == "content":
                        text.append(ev.text)
                    elif ev.kind == "reasoning":
                        reasoning.append(ev.text)
                yield kind, x
        finally:
            round_run.close()
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        tel = getattr(getattr(svc, "_tel_local", None), "current", None)
        if tel is not None:
            tel.mcp_rounds = rounds                      # R5.1.1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            who = "mcp tool" if getattr(svc, "privacy_strict", True) else f"tool {c.name}"   # R5.1.1 L2
            print(f"{who}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req)
        if tel is not None:                              # R5.1.1: the final round's prompt
            tel.prompt_tokens, tel.max_tokens, tel.thinking = len(ids), max_new, bool(thinking)
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": svc.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    model_run = run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel)
    try:
        for kind, x in model_run:
            if kind == "ping":
                yield None
            elif kind == "mcp":
                c = chunk({})
                c["strata_mcp"] = x
                yield c
            elif kind == "event":
                ev: Event = x
                if ev.kind == "reasoning" and ev.text:
                    yield chunk({"reasoning_content": ev.text})
                elif ev.kind == "content" and ev.text:
                    yield chunk({"content": ev.text})
                elif ev.kind == "tool_start":
                    streamed[ev.call.id] = calls
                    calls += 1
                    yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                                 "function": {"name": ev.call.name, "arguments": ""}}]})
                elif ev.kind == "tool_args":
                    yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
                elif ev.kind == "tool_call" and ev.call.id in streamed:
                    continue
                elif ev.kind == "tool_call":
                    yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                                 "function": {"name": ev.call.name,
                                                              "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                    calls += 1
            else:
                finish = "tool_calls" if calls and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
                last = chunk({}, finish)
                pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
                last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                                 "total_tokens": pt + x["completion_tokens"],
                                 # the part of the prompt the conversation cache already held (OpenAI's field)
                                 "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
                if x.get("timings"):
                    last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
                yield last
    finally:
        model_run.close()


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed = set()
    model_run = svc.run(ids, thinking, tools, max_new, req, cancel)
    try:
        for kind, x in model_run:
            if kind == "ping":
                yield None
                continue
            if kind == "event":
                ev: Event = x
                if ev.kind == "tool_args":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                    continue
                if ev.kind == "tool_call" and ev.call.id in streamed:
                    continue
                want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
                if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                    continue
                if ev.kind == "tool_start":
                    streamed.add(ev.call.id)
                    used_tool = True
                if open_kind != want or want == "tool_use":
                    if open_kind is not None:
                        yield close()
                    index += 1
                    open_kind = want
                    block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                             "text": {"type": "text", "text": ""},
                             "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                          ev.call.name if ev.call else "", "input": {}}}[want]
                    yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
                if want == "thinking":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "thinking_delta", "thinking": ev.text}}
                elif want == "text":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "text_delta", "text": ev.text}}
                elif ev.kind == "tool_start":
                    pass                                # its input follows as tool_args pieces
                else:
                    used_tool = True
                    yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                        "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
            else:
                if open_kind is not None:
                    yield close()
                stop = "tool_use" if used_tool and x["finish"] == "stop" else \
                    {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
                # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
                # which is cache_read_input_tokens (message_start could only say the whole prompt)
                reused = min(x.get("reused") or 0, len(ids))
                delta = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                         "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                                   "output_tokens": x["completion_tokens"]}}
                if svc.glm and x.get("timings"):
                    delta["timings"] = x["timings"]
                yield "message_delta", delta
                yield "message_stop", {"type": "message_stop"}
    finally:
        model_run.close()


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["usage"].update(e["usage"])
            if e.get("timings"):
                msg["timings"] = e["timings"]
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self._sse_started = True                        # W138: an answer has started (no 500 after it)
            if getattr(self, "_resp_status", None) is None:
                self._resp_status = int(code)               # R5.1.1: the status this request answered with
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _host_only(self, raw_host: str) -> str:
            h = (raw_host or "").strip().lower()
            if not h:
                return ""
            if h.startswith("["):
                end = h.find("]")
                return h[1:end] if end != -1 else h
            if ":" in h:
                return h.rsplit(":", 1)[0]
            return h

        def _check_host_and_origin(self, *, require_json_if_browser: bool = False) -> bool:
            """Block DNS rebinding (Host allowlist when unauthenticated) and browser cross-site CSRF (Origin check)."""
            host_hdr = (self.headers.get("Host") or "").strip()
            if not svc.api_key:
                allowed = getattr(svc, "allowed_hosts", None)
                if allowed is None:
                    allowed = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
                host_name = self._host_only(host_hdr)
                if host_name and host_name not in allowed:
                    self._json(403, {"error": {"type": "forbidden",
                                               "message": "disallowed Host header (configure allowed_hosts or SEIDAN_API_KEY)"}})
                    return False
            origin = self.headers.get("Origin")
            if origin is not None:
                o = origin.strip()
                allowed_origins = getattr(svc, "allowed_origins", set()) or set()
                if not o or o.lower() == "null":
                    self._json(403, {"error": {"type": "forbidden", "message": "cross-origin browser requests are not allowed"}})
                    return False
                parsed_o = urlsplit(o)
                origin_netloc = (parsed_o.netloc or "").lower()
                if o.lower() not in allowed_origins and (not host_hdr or origin_netloc != host_hdr.lower()):
                    self._json(403, {"error": {"type": "forbidden", "message": "cross-origin browser requests are not allowed"}})
                    return False
                if require_json_if_browser:
                    ctype = (self.headers.get("Content-Type") or "").strip().lower()
                    if not ctype.startswith("application/json"):
                        self._json(415, {"error": {"type": "invalid_request_error", "message": "send application/json"}})
                        return False
            return True

        def _read_body(self) -> bytes | None:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except (TypeError, ValueError):
                self._json(400, {"error": {"type": "invalid_request_error", "message": "invalid Content-Length"}})
                return None
            if length < 0:
                self._json(400, {"error": {"type": "invalid_request_error", "message": "invalid Content-Length"}})
                return None
            max_bytes = int(getattr(svc, "max_body_bytes", 512 * 1024 * 1024))
            if length > max_bytes:
                self._json(413, {"error": {"type": "invalid_request_error",
                                           "message": f"request body exceeds {max_bytes // (1024 * 1024)} MiB limit"}})
                return None
            return self.rfile.read(length) if length > 0 else b""

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if hmac.compare_digest(given.encode("utf-8"), svc.api_key.encode("utf-8")):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            if not self._check_host_and_origin(require_json_if_browser=False):
                return
            path = self.path.split("?")[0].rstrip("/")
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "":
                self._json(200, {
                    "status": "ok",
                    "service": "glm-5.3-flash-api",
                    "model": svc.model,
                    "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/models", "/health"],
                })
            elif path == "/health":
                # W229 (fix4 2): engine_unusable = broken now past the cap of restarts (status stays "ok", HTTP 200)
                unusable = (bool(svc.engine.unusable_state().get("currently_unusable"))
                            if hasattr(svc.engine, "unusable_state") else False)
                sm = svc.engine.safe_mode_state() if hasattr(svc.engine, "safe_mode_state") else None
                health = {"status": "ok", "max_context": svc.engine.max_context, "model": svc.model,
                          "images": svc.vision is not None, "api_key": bool(svc.api_key),
                          "engine_unusable": unusable, **engine_health_info(svc.engine)}
                if sm is not None:
                    health["fast_prefill_safe_mode"] = bool(sm["active"])
                self._json(200, health)
            elif path == "/status":
                if not self._authorized():
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
                             "meta": {"n_ctx": svc.engine.max_context},
                             "architecture": {"input_modalities": ["text", "image"] if svc.vision is not None else ["text"],
                                              "output_modalities": ["text"]}}
                    self._json(200, {"object": "list", "data": [model] if loaded else []})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                    slot = {"id": 0, "n_ctx": svc.engine.max_context, "is_processing": busy}
                    self._json(200, [slot] if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            # R5.1.1: one privacy-safe JSONL line per inference request, on every path (DESIGN A.4): emitted once, in
            # this finally, after the stream, Service.run and the engine's STOP/drain have all ended.
            self._resp_status = None
            path = self.path.split("?")[0].rstrip("/")
            api = _TEL_APIS.get(path)
            tel = None
            if api is not None:
                try:
                    tel = svc.new_telemetry(api)
                    svc._tel_local.current = tel
                except Exception:
                    tel = None
            self._tel = tel
            try:
                self._do_post()
            except ConnectionError:
                if tel is not None:
                    tel.client_disconnected, tel.finish_reason = True, "disconnect"
                raise
            finally:
                if tel is not None:
                    try:
                        svc._tel_local.current = None
                    except Exception:
                        pass
                    svc.emit_telemetry(tel, self._resp_status)

        def _prefix_cache_clear(self):
            """POST /v1/prefix_cache/clear {"scope": "all"|"pins"|"turns"} (default all)."""
            try:
                raw = self._read_body()
                if raw is None:
                    return
                req = json.loads(raw or b"{}")
            except ValueError:
                self._json(400, {"error": {"type": "invalid_request_error", "message": "the body must be JSON"}})
                return
            if not isinstance(req, dict):
                self._json(400, {"error": {"type": "invalid_request_error", "message": "the body must be a JSON object"}})
                return
            code, body = svc.prefix_cache_clear(req.get("scope", "all"))
            self._json(code, body)

        def _tel_error(self, e, context=""):
            """R5.1.1: a fixed err_code for this request (the first one wins; never the exception's text)."""
            tel = getattr(self, "_tel", None)
            if tel is None:
                return
            try:
                if tel.err_code is None:
                    tel.err_code = _classify_err_code(e, context)
                if isinstance(e, EngineUnusable):
                    tel.engine_unusable = True
                if isinstance(e, (_ClientGone, ConnectionError)):
                    tel.client_disconnected, tel.finish_reason = True, "disconnect"
            except Exception:                            # (finish_reason is settled in Service.emit_telemetry)
                pass

        def _tel_gone(self):
            tel = getattr(self, "_tel", None)
            if tel is not None:
                tel.client_disconnected, tel.finish_reason = True, "disconnect"

        def _do_post(self):
            if not self._check_host_and_origin(require_json_if_browser=True):
                if getattr(self, "_tel", None) is not None:
                    self._tel.err_code, self._tel.finish_reason = "mcp_forbidden", "rejected"
                return
            if not self._authorized():
                if getattr(self, "_tel", None) is not None:
                    self._tel.err_code, self._tel.finish_reason = "auth_failed", "rejected"
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            if path == "/settings":
                self._settings()
                return
            if path == "/v1/prefix_cache/clear":             # GLMNEXT-32 Phase 2 (M3)
                self._prefix_cache_clear()
                return
            self._sse_started = False                        # W134: _sse() sets it; after that no status can go out
            try:
                raw_body = self._read_body()
                if raw_body is None:
                    return
                req = json.loads(raw_body or b"{}")
                if path in ("/v1/chat/completions", "/v1/messages") and not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")    # W134 (K4): [1, 2] had no answer
                if getattr(self, "_tel", None) is not None:
                    self._tel.stream = bool(req.get("stream"))
                if path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineUnusable as e:                      # W179: (d)'s ERR, not streamed: the server's fault
                self._tel_error(e, "engine")
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                self._tel_error(e)
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started (not streamed)
                self._tel_error(e, "engine")
                self._json(503, {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
            except VisionError as e:
                self._tel_error(e)
                self._json(e.http_status,{"error":{"type":"server_error","message":str(e)}})
            except ConnectionError as e:                     # the client left: nothing to answer (as before)
                self._tel_error(e)
                raise
            except Exception as e:                           # W134 (K4): any other failure -> 500 before the stream (it
                self._tel_error(e)                           # closed the connection without an answer); the details
                _log_exception_safe(e, "request", svc.privacy_strict)     # R5.1.1 L6 (was traceback.print_exc())
                if not self._sse_started:                    # stay in this log, not in the answer
                    try:
                        self._json(500, {"error": {"type": "server_error",
                                                   "message": f"internal error ({type(e).__name__})"}})
                    except OSError:
                        pass
            finally:
                svc.discard_prepared_image()


        def _tel_sampling(self, req):
            """R5.1.1: the sampling numbers known before prepare (Service.run replaces them with the merged ones)."""
            tel = getattr(self, "_tel", None)
            if tel is None:
                return
            try:
                given = {k: v for k, v in req.items() if v is not None} if isinstance(req, dict) else {}
                tel.set_sampling({**svc.sampling_defaults, **svc.shared, **given})
                mt = _valid_int(req.get("max_completion_tokens")) or _valid_int(req.get("max_tokens"))
                tel.max_tokens = mt if mt is not None and mt > 0 else None
            except Exception:
                pass

        def _tel_input(self, messages, tools, max_new):
            tel = getattr(self, "_tel", None)
            if tel is None:
                return
            try:                                             # sizes and a whitelisted role only, never text
                tel.msg_count = len(messages)
                tel.tool_count = len(tools or [])
                tel.image_count = len(images_of(messages))
                tel.has_image = tel.image_count > 0
                last = messages[-1] if messages else None
                tel.last_role = _safe_role(last.get("role")) if isinstance(last, dict) else None
                tel.last_chars = _last_message_chars(messages)
            except Exception:
                pass

        def _tel_prepared(self, ids, max_new, thinking):
            tel = getattr(self, "_tel", None)
            if tel is not None:
                tel.prompt_tokens, tel.max_tokens, tel.thinking = len(ids), int(max_new), bool(thinking)

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive():
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": 1, "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Seidan " + str(version)
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self._check_host_and_origin(require_json_if_browser=True):
                return False
            if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1].lower() != self.headers.get("Host", "").lower():
                self._json(403, {"error": {"message": f"{what} only from Seidan's own page"}})
                return False
            return True

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            if not self._own_page("settings can be changed"):
                return
            body = self._read_body()
            if body is None:
                return
            try:
                req = json.loads(body or b"{}")
                shared = svc.set_shared(req.get("defaults") if isinstance(req, dict) else None)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self._sse_started = True
            if getattr(self, "_resp_status", None) is None:
                self._resp_status = 200                     # R5.1.1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _prepare(self, req, messages, tools, kw, max_new, anthropic=False):
            """svc.prepare -> (ids, thinking, max_new, sent); W130: a stream's SSE headers may go out early while new
            images are encoded.  An error after them is written like an error during generation (None = answered)."""
            v = svc.vision
            early = (_EarlyHeaders(self, svc, max_new) if req.get("stream") and svc.glm and hasattr(v, "hooks")
                     and v.stream_header_after_s is not None else None)
            try:
                prepared = svc.prepare(messages, tools, kw, max_new)
                sent = early is not None and early.stop()
                if sent and early.gone:                   # the client left: do not start the engine for it
                    svc.discard_prepared_image()
                    self._tel_gone()
                    return None
                return (*prepared, sent)
            except Exception as e:                       # W132: any exception after the early headers -> a stream error
                if early is None or not early.stop():
                    raise
                self._tel_error(e)
                if isinstance(e, _ClientGone):
                    return None
                msg = str(e)
                if not isinstance(e, (ValueError, VisionError)):   # like the mid-stream internal error (W134 K4)
                    _log_exception_safe(e, "prepare", svc.privacy_strict)           # R5.1.1 L6
                    msg = f"internal error ({type(e).__name__})"
                kind = "invalid_request_error" if isinstance(e, ValueError) else "api_error" if anthropic else "server_error"
                err = {"type": "error", "error": {"type": kind, "message": msg}} if anthropic else \
                    {"error": {"type": kind, "message": msg}}
                try:
                    self.wfile.write((b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n") if anthropic else
                                     (b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n"))
                except OSError:
                    pass
                return None
            except BaseException:
                if early is not None:
                    early.stop()
                raise

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            self._tel_sampling(req)
            messages, tools, kw = _convert(openai_to_messages, req)
            if svc.glm:
                from serve.glm_frontend import request_kwargs
                kw = request_kwargs(req, kw)
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            self._tel_input(messages, tools, max_new)
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    if getattr(self, "_tel", None) is not None:
                        self._tel.err_code, self._tel.finish_reason = "mcp_forbidden", "rejected"
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
                if getattr(self, "_tel", None) is not None:
                    self._tel.tool_count = len(tools or [])
            prepared = self._prepare(req, messages, tools, kw, max_new)
            if prepared is None:
                return
            ids, thinking, max_new, sent = prepared
            self._tel_prepared(ids, max_new, thinking)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if not req.get("stream"):
                try:return self._json(200,openai_collect(chunks))
                finally:
                    cancel.set();chunks.close()
                    if run is not None:run.close()
            try:
                if not sent:
                    self._sse()
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                self._tel_gone()                             # R5.1.1
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                self._tel_error(e, "engine")
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                self._tel_error(e, "engine")
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

            except VisionError as e:
                self._tel_error(e)
                err={"error":{"type":"server_error","message":str(e)}}
                self.wfile.write(b"data: "+json.dumps(err).encode()+b"\n\ndata: [DONE]\n\n")
            except Exception as e:                           # W134 (K4): any other failure mid-stream: say so and end
                self._tel_error(e)                           # the stream properly (it stopped with no error, no [DONE])
                _log_exception_safe(e, "openai stream", svc.privacy_strict)         # R5.1.1 L6
                err = {"error": {"type": "server_error", "message": f"internal error ({type(e).__name__})"}}
                try:
                    self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
                except OSError:
                    pass
            finally:
                cancel.set();chunks.close()
                if run is not None:run.close()
                svc.discard_prepared_image()

        def _anthropic(self, req):
            req = svc.with_shared(req, "anthropic")
            self._tel_sampling(req)
            messages, tools, kw = _convert(anthropic_to_messages, req)
            if svc.glm:
                from serve.glm_frontend import request_kwargs
                kw = request_kwargs(req, kw, anthropic=True)
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            self._tel_input(messages, tools, max_new)
            prepared = self._prepare(req, messages, tools, kw, max_new, anthropic=True)
            if prepared is None:
                return
            ids, thinking, max_new, sent = prepared
            self._tel_prepared(ids, max_new, thinking)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            if not req.get("stream"):
                try:return self._json(200,anthropic_collect(events))
                finally:cancel.set();events.close()
            try:
                if not sent:
                    self._sse()
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._tel_gone()                             # R5.1.1
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                self._tel_error(e, "engine")
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                self._tel_error(e, "engine")
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except VisionError as e:
                self._tel_error(e)
                err={"type":"error","error":{"type":"api_error","message":str(e)}}
                self.wfile.write(b"event: error\ndata: "+json.dumps(err).encode()+b"\n\n")
            except Exception as e:                           # W134 (K4): as in _openai
                self._tel_error(e)
                _log_exception_safe(e, "anthropic stream", svc.privacy_strict)      # R5.1.1 L6
                err = {"type": "error", "error": {"type": "api_error", "message": f"internal error ({type(e).__name__})"}}
                try:
                    self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
                except OSError:
                    pass
            finally:
                cancel.set();events.close()
                svc.discard_prepared_image()


    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    privacy_strict = True

    def handle_error(self, request, client_address) -> None:
        # R5.1.1 Must-1: prevent socketserver's default traceback.print_exc() from dumping chained __context__ str(e)
        if getattr(self, "privacy_strict", True):
            exc = sys.exc_info()[1]
            if exc is not None:
                _log_exception_safe(exc, "connection", True)
            return
        super().handle_error(request, client_address)


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or open 2_start_server.bat and pick a smaller model (UD-IQ2_XXS).", flush=True)


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.privacy_strict = bool(svc.privacy_strict)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


SHARED_KEYS = ("reasoning_effort", "temperature", "top_p", "top_k", "seed", "max_tokens", "experimental_speed_projection")


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if value not in ("none", "low", "medium", "high"):
                raise ValueError("reasoning_effort: none, low, medium or high")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise ValueError("top_k: an integer 1..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p") else value
    return out


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"config sampling.penalty_last_n={value!r}: expected a non-negative integer")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def seconds_from_config(cfg: dict, key: str, low: float, high: float):
    """W134: an optional number of seconds in the run config (absent or null = off); a bad value refuses to start."""
    value = cfg.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise SystemExit(f"config {key}={value!r}: expected null (off) or {low:g}..{high:g} seconds")
    return float(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "seidan", "sparsion", "strata"], default="mock")
    ap.add_argument("--config", help="Seidan engine config (JSON: exe, args, cwd, tokenizer, model_name)")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=(os.environ.get("SEIDAN_API_KEY") or os.environ.get("SPARSION_API_KEY") or os.environ.get("STRATA_API_KEY", "")),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $SEIDAN_API_KEY")
    ap.add_argument("--allow-unauthenticated-lan", action="store_true",
                    help="explicitly allow binding to a non-loopback address without an API key (NOT recommended)")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--metrics-jsonl", default=None,
                    help="R5.1.1: write one privacy-safe JSON line per request (numbers and fixed codes only) to this "
                         "file (also \"metrics_jsonl\" in the config; $SEIDAN_METRICS_JSONL wins; default off)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}   # Notepad adds a BOM
    # R5.1.1: checked before the minutes of loading (a bad value stops here); env > CLI > config > off
    metrics_cfg = resolve_metrics_jsonl_config(cfg, a.metrics_jsonl, config_path=a.config)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    effective_api_key = a.api_key or cfg.get("api_key", "")
    is_loopback = a.host in ("127.0.0.1", "localhost", "::1")
    allow_unauth_lan = bool(a.allow_unauthenticated_lan) or (cfg.get("allow_unauthenticated_lan") is True)
    if not is_loopback and not effective_api_key and not allow_unauth_lan:
        ap.error(
            f"refusing to bind to non-loopback address '{a.host}' without an API key. "
            "Set SEIDAN_API_KEY / --api-key / \"api_key\" in config, or pass --allow-unauthenticated-lan "
            "(\"allow_unauthenticated_lan\": true) to opt in explicitly."
        )
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        ap.error(f"port {a.port} is already in use - is Seidan (or another server) already running? "
                 f"Close it, or start this one with a different --port")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    from serve.glm_frontend import configured_pack, engine_executable, ServerGlmTemplate
    glm_pack = configured_pack(cfg, a.tokenizer)
    if glm_pack:
        from serve.glm_tokenizer import GlmTokenizer
        tok = GlmTokenizer.from_pack(glm_pack)
        template = ServerGlmTemplate(glm_pack)
    if a.engine in ("seidan", "sparsion", "strata") and not glm_pack and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if not glm_pack and (tpath / "vocab.json").exists():
        try:
            import strata_tokenizer as ST
        except ImportError:
            ap.error("non-GLM packs require strata_tokenizer, which is not bundled in this build; use a GLM-5.3-Flash pack")
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((tpath / "token_type.json").read_text())
        tok = ST.Tokenizer(tokens, merges, types)
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    # W134: keep-alives during an engine restart (3) and the restart/silence limits (Q5 K2/K3) - all off by default
    limits = {k: seconds_from_config(cfg, k, lo, hi) for k, lo, hi in (
        ("engine_restart_keepalive_s", 1, 60), ("engine_restart_ready_timeout_s", 60, 7200),
        ("engine_progress_timeout_s", 30, 3600))}
    sm_cfg = safe_mode_config_from_cfg(cfg)             # GLMNEXT-83 WP1 (§3.1.1): optional safe-mode config
    if a.engine in ("seidan", "sparsion", "strata"):
        if not cfg:
            ap.error(f"--engine {a.engine} needs --config")
        vision = None
        env = child_env(cfg)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"sampling defaults from the config: {pretty}", flush=True)
        if glm_pack and cfg.get("vision"):
            from serve.glm_vision import GlmVision
            vision=GlmVision(cfg["vision"],Vision.load,Vision.normalize,
                             log=shared_log(cfg["log"]) if cfg.get("log") else None,env=env)   # W206 (c)
        elif cfg.get("vision"):
            print("loading the vision encoder ...", flush=True)
            vision = Vision(cfg["vision"], log=shared_log(cfg["log"]) if cfg.get("log") else None,   # W206 (c)
                            env=env)
        print("loading the model (the first start takes a minute or two) ...", flush=True)
        if len(gpu_list(cfg)) > 1 and not glm_pack:
            print(f"layer split across GPUs {gpu_list(cfg)} ({cfg.get('layer_split') or 'auto'})", flush=True)
        if glm_pack:
            args = list(cfg.get("args") or [])
            if "--pack" not in args:
                args += ["--pack", str(glm_pack)]
            engine = StrataEngine(engine_executable(cfg), args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=env,
                                  safe_mode=sm_cfg)
        else:
            engine = StrataEngine(cfg["exe"], engine_args(cfg), cwd=cfg.get("cwd"), log=cfg.get("log"), env=env,
                                  safe_mode=sm_cfg)
        warn_tight_ram(engine.info.get("arena_mib"))
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    template = template if glm_pack else ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja")
    svc = Service(engine, tok, template,
                  model_name=cfg.get("model_name", "glm-5.3-flash" if glm_pack else "seidan-model"), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
    svc.api_key = effective_api_key
    allowed_hosts = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
    if not is_loopback and allow_unauth_lan:
        allowed_hosts.update(ip.lower() for ip in lan_addresses())
        try:
            hn = socket.gethostname().strip().lower()
            if hn:
                allowed_hosts.add(hn)
        except OSError:
            pass
    for h in (cfg.get("allowed_hosts") or ()):
        if isinstance(h, str) and h.strip():
            allowed_hosts.add(h.strip().lower())
    svc.allowed_hosts = allowed_hosts
    svc.allowed_origins = {o.strip().lower() for o in (cfg.get("allowed_origins") or ()) if isinstance(o, str) and o.strip()}
    max_body_mib = cfg.get("max_body_mib", 512)
    try:
        max_body_mib_i = int(max_body_mib)
        if max_body_mib_i < 1:
            max_body_mib_i = 512
    except (TypeError, ValueError):
        max_body_mib_i = 512
    svc.max_body_bytes = max_body_mib_i * 1024 * 1024
    svc.privacy_strict = metrics_cfg["privacy_strict"]                                # R5.1.1 L1-L9
    svc.status_expose_tail = metrics_cfg["status_expose_tail"]                        # R5.1.1 L5
    import serve.mcp as _mcp_mod
    _mcp_mod.PRIVACY_STRICT = bool(svc.privacy_strict)                                 # R5.1.1 Must-3
    _mcp_mod.UNSAFE_CONTENT_DEBUG_ALLOWED = not svc.privacy_strict                     # R5.1.1 L9
    if metrics_cfg["warning"]:
        print(metrics_cfg["warning"], flush=True)
    if metrics_cfg["path"] is not None:
        try:                                            # fail-open: telemetry never stops the server from starting
            writer = MetricsJsonlWriter(metrics_cfg["path"], max_bytes=metrics_cfg["max_bytes"],
                                        backups=metrics_cfg["backups"])
            svc.attach_metrics_writer(writer)           # L8: prefix_diag stdout off unless STRATA_GLM_PREFIX_DIAG_STDOUT=1
            atexit.register(writer.close, 2.0)
            print(f"metrics JSONL: {metrics_cfg['path']} (max {metrics_cfg['max_bytes']} bytes x "
                  f"{metrics_cfg['backups']} backups)", flush=True)
        except Exception as e:                          # noqa: BLE001
            print(f"metrics JSONL disabled: could not start the writer ({type(e).__name__})", flush=True)
    svc.restart_keepalive_s = limits["engine_restart_keepalive_s"]                    # W134
    engine.restart_ready_timeout_s = limits["engine_restart_ready_timeout_s"]
    engine.progress_timeout_s = limits["engine_progress_timeout_s"]
    engine.restart_on_unusable = cfg.get("engine_restart_on_unusable") is not False       # W206 (d): default on
    keep = cfg.get("fast_prefill_report_keep")                                           # W206 (e): default off
    engine.report_keep = keep if isinstance(keep, int) and not isinstance(keep, bool) and keep >= 2 else None
    cap = cfg.get("engine_unusable_restart_max")                                       # W179: default 3
    if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0:
        engine.unusable_restart_max = cap
    win = cfg.get("engine_unusable_restart_window_s")                                  # W179: default 1800 s
    if isinstance(win, (int, float)) and not isinstance(win, bool) and win > 0:
        engine.unusable_restart_window_s = float(win)
    engine.fast_prefill_safe_mode = sm_cfg["enabled"]                                  # GLMNEXT-83 WP1 (§3.1.1)
    engine.fast_prefill_safe_mode_strikes = sm_cfg["strikes"]
    engine.fast_prefill_safe_mode_window_s = sm_cfg["window_s"]
    engine.fast_prefill_safe_mode_start_retry = sm_cfg["start_retry"]
    if hasattr(engine, "_refresh_safe_mode_state"):
        engine._refresh_safe_mode_state()
    if sm_cfg["enabled"]:
        eff_cap = getattr(engine, "unusable_restart_max", StrataEngine.unusable_restart_max)
        if sm_cfg["strikes"] > eff_cap:
            warn = (f"fast_prefill_safe_mode warning: strikes={sm_cfg['strikes']} > "
                    f"engine_unusable_restart_max={eff_cap} (unusable restart cap may fire before safe mode)")
            print(warn, flush=True)
            if hasattr(engine, "_log_line"):
                engine._log_line(warn)
    if hasattr(engine, "_prune_report_dir"):
        engine._prune_report_dir()                      # W179: the first start's clean-up (off without the key)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    if hub is not None:
        svc.mcp = hub
        print(f"starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = serve(svc, host=a.host, port=a.port)
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       API endpoint: http://{here}:{a.port}/v1 (headless API server; close this window to stop)", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/v1", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/v1", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Seidan " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        httpd.shutdown()
        if svc.metrics_writer is not None:
            svc.metrics_writer.close(timeout=2.0)       # R5.1.1: the queued lines, at most 2 s
        if hasattr(engine, "close"):
            engine.close()
        if vision:
            vision.close()
        if hub is not None:
            hub.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
