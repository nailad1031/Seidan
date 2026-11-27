"""GLM adapters for the server's existing request normalization and response events."""
from __future__ import annotations

import json
import os
from pathlib import Path

from serve.frontend import Event, OutputParser, ToolCall
from serve.glm_chat import GlmChatTemplate


def configured_pack(cfg: dict, tokenizer=None) -> Path | None:
    """Resolve --pack relative to the engine's cwd; tokenizer can name the pack or its tokenizer directory."""
    args = cfg.get("args") or []
    candidates = [cfg.get("pack")]
    candidates += [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--pack"]
    candidates += [cfg.get("tokenizer"), tokenizer]
    for name in candidates:
        if not name:
            continue
        path = Path(name)
        if not path.is_absolute():
            path = Path(cfg.get("cwd") or ".") / path
        if path.name == "tokenizer":
            path = path.parent
        if (path / "glm_model.json").is_file():
            return path.resolve()
    return None


def engine_executable(cfg: dict) -> str:
    if cfg.get("glm_exe"):
        return str(cfg["glm_exe"])
    suffix = ".exe" if os.name == "nt" else ""
    if cfg.get("exe"):
        exe = Path(cfg["exe"])
        if exe.name.lower() in ("strata" + suffix, "strata"):
            for cand_name in ("seidan-serve" + suffix, "sparsion-serve" + suffix, "strata-glm-serve" + suffix):
                cand = exe.with_name(cand_name)
                if cand.is_file():
                    return str(cand)
        return str(exe)
    root = Path(__file__).resolve().parents[1]
    for rel in (Path("build") / ("seidan-serve" + suffix), Path("build-glm-serve") / ("strata-glm-serve" + suffix)):
        cand = root / rel
        if cand.is_file():
            return str(cand)
    return str(root / "build" / ("seidan-serve" + suffix))


class ServerGlmTemplate:
    """Map normalized Qwen effort names onto the GLM template's switch and levels."""
    def __init__(self, pack):
        self.template = GlmChatTemplate.from_pack(pack)
        self.source = self.template.source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        effort = kwargs.get("reasoning_effort")
        if kwargs.get("enable_thinking") is False:
            effort = "off"
        else:
            effort = {"medium": "high", "xhigh": "max"}.get(effort, effort)
        return self.template.render(messages, tools=tools, reasoning_effort=effort,
                                    add_generation_prompt=add_generation_prompt,
                                    clear_thinking=kwargs.get("clear_thinking", False))


def request_kwargs(req: dict, normalized: dict, *, anthropic=False) -> dict:
    """Keep GLM's native high/max distinction after common API normalization."""
    if normalized.get("enable_thinking") is False:
        return normalized
    if anthropic:
        raw = (req.get("output_config") or {}).get("effort")
    else:
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        raw = req.get("reasoning_effort") or reasoning.get("effort")
        raw = (req.get("chat_template_kwargs") or {}).get("reasoning_effort", raw)
    if raw:
        effort = str(raw).strip().lower()
        effort = {"medium": "high", "xhigh": "max", "maximum": "max"}.get(effort, effort)
        return {**normalized, "reasoning_effort": effort}
    return normalized


def parse_glm_call(body: str, schemas: dict) -> ToolCall:
    name, sep, rest = body.strip().partition("<arg_key>")
    name = name.strip()
    if not name or "<" in name or ">" in name:
        raise ValueError("malformed GLM tool name")
    props = ((schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    while sep:
        key, end, rest = rest.partition("</arg_key>")
        if not end or not key.strip() or not rest.lstrip().startswith("<arg_value>"):
            raise ValueError("malformed GLM argument key")
        value, end, rest = rest.lstrip()[len("<arg_value>"):].partition("</arg_value>")
        if not end:
            raise ValueError("malformed GLM argument value")
        key = key.strip()
        if (props.get(key) or {}).get("type") != "string":
            try:
                value = json.loads(value)
            except ValueError:
                pass
        args[key] = value
        rest = rest.strip()
        if rest and not rest.startswith("<arg_key>"):
            raise ValueError("trailing GLM argument text")
        sep = rest[:len("<arg_key>")]
        rest = rest[len("<arg_key>"):]
    return ToolCall(name=name, arguments=args)


class GlmOutputParser:
    """Incremental think tags and GLM XML calls, using the server's common Event shapes.

    Complete calls emit a single tool_call; incomplete/malformed calls remain literal
    content. Text streams immediately, while a tool's XML body is buffered to its close.
    """
    def __init__(self, thinking=True, tools=None, stream_tools=False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}

    def feed(self, delta):
        self.buf += delta
        out = []
        while self.buf:
            if self.state == "call":
                end = self.buf.find("</tool_call>")
                if end < 0:
                    break
                body, self.buf = self.buf[:end], self.buf[end + len("</tool_call>"):]
                try:
                    out.append(Event("tool_call", call=parse_glm_call(body, self.schemas)))
                except ValueError:
                    out.append(Event("content", "<tool_call>" + body + "</tool_call>"))
                self.state, self.lead = "content", True
                continue
            if self.lead:
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    break
                self.lead = False
            tags = ("<think>", "</think>") if self.state == "reasoning" else ("<think>", "</think>", "<tool_call>")
            found = [(self.buf.find(tag), tag) for tag in tags if tag in self.buf]
            if found:
                end, tag = min(found)
                if end:
                    out.append(Event(self.state, self.buf[:end]))
                self.buf = self.buf[end + len(tag):]
                if tag == "<tool_call>":
                    self.state = "call"
                elif tag == "<think>":
                    self.state = "reasoning"
                else:
                    self.state, self.lead = "content", True
            else:
                keep = OutputParser._hold(self, self.buf, tags)
                end = len(self.buf) - keep
                if end:
                    out.append(Event(self.state, self.buf[:end]))
                    self.buf = self.buf[end:]
                break
        return out

    def finish(self):
        if not self.buf:
            return []
        text = ("<tool_call>" if self.state == "call" else "") + self.buf
        kind = "content" if self.state == "call" else self.state
        self.buf = ""
        return [Event(kind, text)]
