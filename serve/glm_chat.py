"""Render the pack's GGUF Jinja chat template without changing the pack.

None/low/high/max use the original template. 'off' is an explicit extension:
omit the effort header and close the generation prompt's think tag immediately.
It is a prompting convention, not a guarantee about the model's behavior.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

try:
    from jinja2 import ChainableUndefined
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError as exc:
    raise ImportError('glm_chat requires jinja2; no reduced template fallback is safe') from exc


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # Jinja's built-in HTML-safe tojson rejects ensure_ascii and escapes <>&'.
    # HF chat templates need plain json.dumps, preserving argument order.
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                      separators=separators, sort_keys=sort_keys)


def _raise_exception(message):
    raise ValueError(message)


class GlmChatTemplate:
    def __init__(self, source: str):
        self.source = source
        self.environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, autoescape=False,
            undefined=ChainableUndefined, extensions=['jinja2.ext.loopcontrols'])
        self.environment.filters['tojson'] = _tojson
        self.environment.globals['raise_exception'] = _raise_exception
        self._template = self.environment.from_string(source)
        self._off_template = None

    @classmethod
    def from_pack(cls, pack_dir: str | Path) -> 'GlmChatTemplate':
        pack = Path(pack_dir)
        if pack.name == 'tokenizer':
            pack = pack.parent
        return cls(json.loads((pack / 'glm_model.json').read_text(encoding='utf-8'))['chat_template'])

    def render(self, messages: list[dict], *, reasoning_effort: str | None = None,
               add_generation_prompt: bool = True, tools: list[dict] | None = None,
               clear_thinking: bool = False) -> str:
        if reasoning_effort not in (None, 'low', 'high', 'max', 'off'):
            raise ValueError('reasoning_effort must be None, low, high, max, or off')
        messages = deepcopy(messages)
        for message in messages:
            if message.get('role') not in ('system', 'user', 'assistant', 'tool'):
                raise ValueError(f"Unsupported message role: {message.get('role')!r}")
            if message.get('content') is None:
                message['content'] = ''
            for call in message.get('tool_calls') or []:
                function = call.get('function', call)
                arguments = function.get('arguments', {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError('Tool call arguments must be a JSON object')
                function['arguments'] = arguments
        template = self._template
        if reasoning_effort == 'off':
            if self._off_template is None:
                assignment = "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}"
                generation = "{{- '<think>' -}}"
                if self.source.count(assignment) != 1 or self.source.count(generation) != 1:
                    raise ValueError('This template is incompatible with the explicit off extension')
                off = self.source.replace(assignment, '{%- set effective_reasoning_effort = none -%}', 1)
                off = off.replace(generation, "{{- '<think></think>' -}}", 1)
                template = self.environment.from_string(off)
                self._off_template = template
            else:
                template = self._off_template
        return template.render(messages=messages, tools=deepcopy(tools or []),
                               reasoning_effort=reasoning_effort,
                               add_generation_prompt=add_generation_prompt,
                               clear_thinking=clear_thinking)


def render_chat(pack_dir: str | Path, messages: list[dict], **kwargs) -> str:
    """Convenience entry point; servers should cache GlmChatTemplate.from_pack()."""
    return GlmChatTemplate.from_pack(pack_dir).render(messages, **kwargs)
