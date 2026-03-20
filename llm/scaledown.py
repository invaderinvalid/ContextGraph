"""
Optional Scaledown context compression layer.
POST https://api.scaledown.xyz/compress/raw/
Compresses the packed context before sending to the LLM, reducing token cost and latency.
"""
from __future__ import annotations


class ScaledownClient:
    BASE_URL = "https://api.scaledown.xyz/compress/raw/"

    def __init__(self, api_key: str, rate: str = "auto"):
        self.api_key = api_key
        self.rate = rate

    def compress(self, context: str, prompt: str) -> tuple[str, dict]:
        """
        Compress the context string.
        Returns (compressed_text, stats_dict).
        Falls back to original context on any error.
        """
        try:
            import httpx

            resp = httpx.post(
                self.BASE_URL,
                headers={"x-api-key": self.api_key, "Content-Type": "application/json"},
                json={
                    "context": context,
                    "prompt": prompt,
                    "scaledown": {"rate": self.rate},
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("successful"):
                stats = {
                    "original_tokens": data.get("original_prompt_tokens", 0),
                    "compressed_tokens": data.get("compressed_prompt_tokens", 0),
                    "latency_ms": data.get("latency_ms", 0),
                    "reduction_pct": _reduction_pct(
                        data.get("original_prompt_tokens", 0),
                        data.get("compressed_prompt_tokens", 0),
                    ),
                }
                return data["compressed_prompt"], stats

        except Exception as e:
            # Silent fallback — never break the pipeline
            pass

        return context, {}

    @classmethod
    def from_settings(cls, settings) -> "ScaledownClient | None":
        """Return a client if API key is configured, else None."""
        if settings.scaledown_api_key:
            return cls(settings.scaledown_api_key, settings.scaledown_rate)
        return None


def _reduction_pct(original: int, compressed: int) -> float:
    if not original:
        return 0.0
    return round((1 - compressed / original) * 100, 1)
