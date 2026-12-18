"""Thin provider wrapper: one method that returns schema-validated JSON via forced tool/function calling."""
from __future__ import annotations

import json
import time

from .config import Config


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, cfg: Config):
        if not cfg.api_key:
            raise SystemExit(
                "No API key found. Create a .env file (copy .env.example) and set "
                "ANTHROPIC_API_KEY or OPENAI_API_KEY. Use --retrieval-only to run without a key."
            )
        self.cfg = cfg
        if cfg.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=cfg.api_key, max_retries=2, timeout=60)
        else:
            import openai
            self.client = openai.OpenAI(api_key=cfg.api_key, max_retries=2, timeout=60)

    def structured(self, system: str, user: str, tool_name: str, description: str, schema: dict, retries: int = 3) -> dict:
        last: Exception | None = None
        for attempt in range(retries):
            try:
                return self._call(system, user, tool_name, description, schema)
            except Exception as e:  # network, rate limit, malformed output ...
                last = e
                time.sleep(1.5 * (2 ** attempt))
        raise LLMError(f"LLM call failed after {retries} attempts: {last}")

    def _call(self, system, user, tool_name, description, schema) -> dict:
        if self.cfg.provider == "anthropic":
            r = self.client.messages.create(
                model=self.cfg.model, max_tokens=1500, system=system,
                messages=[{"role": "user", "content": user}],
                tools=[{"name": tool_name, "description": description, "input_schema": schema}],
                tool_choice={"type": "tool", "name": tool_name},
            )
            for block in r.content:
                if block.type == "tool_use":
                    return dict(block.input)
            raise LLMError("model returned no tool call")
        r = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            tools=[{"type": "function", "function": {"name": tool_name, "description": description, "parameters": schema}}],
            tool_choice={"type": "function", "function": {"name": tool_name}},
        )
        calls = r.choices[0].message.tool_calls
        if not calls:
            raise LLMError("model returned no tool call")
        return json.loads(calls[0].function.arguments)
