"""
Claude integration layer.

Claude is used where language-level reasoning or open-vocabulary perception is
needed: garment semantic attributes (material, collar, sleeve, silhouette…),
grounded explanation writing, natural-language preference parsing and the
tool-using stylist agent. Deterministic scoring never depends on Claude.

All calls use *forced tool use* with a JSON schema, so outputs are structured
and validated rather than parsed from prose. If no API key is configured the
client reports `available = False` and callers degrade explicitly (asking the
user to confirm attributes) — nothing is fabricated.
"""
from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("aranya.llm")

DEFAULT_REASONING_MODEL = os.getenv("ARANYA_REASONING_MODEL", "claude-opus-5-5")
DEFAULT_VISION_MODEL = os.getenv("ARANYA_VISION_MODEL", "claude-sonnet-5-5")


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class ClaudeClient:
    api_key: str | None = None
    reasoning_model: str = DEFAULT_REASONING_MODEL
    vision_model: str = DEFAULT_VISION_MODEL
    max_tokens: int = 2048
    _client: Any = None

    def __post_init__(self):
        self.api_key = self.api_key or os.getenv("ANTHROPIC_API_KEY")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _sdk(self):
        if not self.available:
            raise LLMUnavailable("ANTHROPIC_API_KEY is not configured.")
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    # ------------------------------------------------------------------ #
    def structured(self, *, system: str, content: list[dict] | str, tool_name: str,
                   schema: dict, model: str | None = None, max_tokens: int | None = None) -> dict:
        """Single forced-tool call returning the tool input as a dict."""
        sdk = self._sdk()
        msg = sdk.messages.create(
            model=model or self.reasoning_model,
            max_tokens=max_tokens or self.max_tokens,
            system=system,
            tools=[{"name": tool_name, "description": f"Return the {tool_name} result.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": content}],
        )
        for block in msg.content:
            if getattr(block, "type", None) == "tool_use":
                return dict(block.input)
        raise LLMUnavailable("Model did not return a structured result.")

    def chat(self, *, system: str, messages: list[dict], tools: list[dict] | None = None,
             model: str | None = None, max_tokens: int | None = None):
        sdk = self._sdk()
        kwargs: dict[str, Any] = dict(model=model or self.reasoning_model,
                                      max_tokens=max_tokens or self.max_tokens,
                                      system=system, messages=messages)
        if tools:
            kwargs["tools"] = tools
        return sdk.messages.create(**kwargs)


def image_block(data: bytes, media_type: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                        "data": base64.b64encode(data).decode()}}


def to_json(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)
