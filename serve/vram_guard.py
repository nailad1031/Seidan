"""Shared KDA env constants and low-headroom log parser for serve and launcher."""
from __future__ import annotations

KDA_GRAPH_KEY = "SEIDAN_KDA_GRAPH_KEYED"
KDA_GRAPH_ALIASES = (KDA_GRAPH_KEY, "SPARSION_KDA_GRAPH_KEYED", "STRATA_GLM_KDA_GRAPH_KEYED")
HEADROOM_MIB = 1024


def vram_headroom_low(line: str) -> str | None:
    """Identify a low-headroom diagnostic in a native engine log line."""
    fields = line.split()
    if len(fields) < 3 or fields[0] != "INFO":
        return None
    values = dict(field.split("=", 1) for field in fields[2:] if "=" in field)
    source = fields[1]
    if source == "fast_prefill_request" and values.get("reason") == "free_below_reserve":
        return "free_below_reserve"
    mib_keys = {
        "proc_health": ("free_vram_mib", "vram_min_mib"),
        "decode_summary": ("free_vram_before_mib", "free_vram_after_mib"),
    }.get(source, ())
    byte_keys = {
        "fast_prefill_open": ("free_before", "free_after_open"),
        "fast_prefill_request": ("free_before_call", "free_after_call", "free_after_open"),
    }.get(source, ())
    for key in mib_keys + byte_keys:
        try:
            value = float(values[key])
        except (KeyError, ValueError):
            continue
        # Native CUDA byte counters use zero for unavailable samples. MiB counters use -1.
        if key in byte_keys:
            if value == 0:
                continue
            value /= 1 << 20
        if 0 <= value < HEADROOM_MIB:
            return f"{source}.{key}={value:.6f}MiB"
    return None
