"""Qwen3.5-4B served in-process with MLX, plus a tool-call parser.

The parser accepts both the XML form the Qwen3.5 chat template asks for
(<tool_call><function=name><parameter=k>v</parameter></function></tool_call>)
and the older JSON form ({"name": ..., "arguments": {...}}). Calls with no
arguments are kept: losing them would hide real actions from the scorer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

MODEL_ID = "mlx-community/Qwen3.5-4B-MLX-4bit"

_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC = re.compile(r"<function=([\w\-\.]+)>(.*?)(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([\w\-\.]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)


@dataclass
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)

    def render(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        return f"{self.name}({args})"


def parse_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Returns (text before the first call, calls)."""
    first = text.find("<tool_call>")
    content = text if first < 0 else text[:first]
    calls: list[ToolCall] = []
    for block in _TOOL_BLOCK.findall(text):
        block = block.strip()
        fm = _FUNC.search(block)
        if fm:
            args = {}
            for k, v in _PARAM.findall(fm.group(2)):
                v = v.strip()
                try:
                    args[k] = json.loads(v) if v[:1] in "[{" else v
                except json.JSONDecodeError:
                    args[k] = v
            calls.append(ToolCall(fm.group(1), args))
            continue
        try:
            obj = json.loads(block)
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(ToolCall(obj["name"], args))
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append(ToolCall("__malformed__", {"raw": block[:200]}))
    return content.strip(), calls


class LLM:
    def __init__(self, model_id: str = MODEL_ID, max_tokens: int = 600):
        from mlx_lm import load

        self.model, self.tok = load(model_id)
        self.max_tokens = max_tokens

    def generate(self, messages: list[dict], tools: list[dict] | None = None,
                 max_tokens: int | None = None) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tok.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False,
            enable_thinking=False,
        )
        return generate(
            self.model, self.tok, prompt, max_tokens=max_tokens or self.max_tokens,
            sampler=make_sampler(temp=0.0),
        )


def assistant_message(content: str, calls: list[ToolCall]) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in calls
        ]
    return msg
