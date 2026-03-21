from __future__ import annotations

import asyncio
import json
from typing import Any, Generator

from openai import AsyncOpenAI, OpenAI, APIStatusError, APIConnectionError

from config.settings import Settings


class LLMClient:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._async_client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
        # Sync client for streaming (st.write_stream requires a sync generator)
        self._sync_client = OpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
        self.model = settings.model_name

    # ── Async (used in pipeline steps 1 & 5) ─────────────────────────────────

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        temperature: float = 0.1,
        response_format: dict | None = None,
        model: str | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format:
            kwargs["response_format"] = response_format

        for attempt in range(3):
            try:
                resp = await self._async_client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except (APIStatusError, APIConnectionError):
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)
        return ""

    async def complete_json(self, messages: list[dict], **kwargs) -> Any:
        raw = await self.complete(
            messages, response_format={"type": "json_object"}, **kwargs
        )
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            import re
            m = re.search(r"(\[.*?\]|\{.*?\})", raw, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(1))
                except json.JSONDecodeError:
                    pass
        return {}

    def complete_sync(self, messages: list[dict], **kwargs) -> str:
        return asyncio.run(self.complete(messages, **kwargs))

    def complete_json_sync(self, messages: list[dict], **kwargs) -> Any:
        return asyncio.run(self.complete_json(messages, **kwargs))

    # ── Sync streaming (for st.write_stream) ─────────────────────────────────

    def stream_sync(
        self,
        messages: list[dict],
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        """
        Sync streaming generator. Pass directly to st.write_stream().
        Uses OpenAI sync client with stream=True.
        """
        resp = self._sync_client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        for chunk in resp:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    @staticmethod
    def estimate_chars(text: str) -> int:
        return len(text)
