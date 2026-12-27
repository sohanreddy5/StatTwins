"""Optional commercial API runner (OpenAI / Anthropic / Gemini / OpenRouter).

Never logs or prints API keys. Intended for extending the open-weight MLX runs
with commercial frontier models whenever valid API keys are exported.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.request
from typing import Any, Dict, List


class OpenAICompatRunner:
    """Calls any OpenAI-compatible chat-completions endpoint via stdlib HTTP."""

    def __init__(
        self,
        model_id: str,
        api_model: str,
        base_url: str,
        api_key_env: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
    ) -> None:
        self.model_id = model_id
        self.api_model = api_model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        if not os.environ.get(api_key_env):
            raise RuntimeError(f"Environment variable {api_key_env} is not set.")

    def generate_one(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        api_key = os.environ[self.api_key_env]
        payload = json.dumps({
            "model": self.api_model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.time() - t0
        text = data["choices"][0]["message"]["content"]
        return {
            "raw_text": text,
            "model_id": self.model_id,
            "api_model": self.api_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "elapsed_sec": round(elapsed, 3),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "usage": data.get("usage", {}),
        }
