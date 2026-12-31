from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import requests


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


class OpenAICompatibleClient:
    """Small Chat Completions client; avoids coupling the project to an SDK version."""

    def __init__(self, model: str = "gpt-4.1-mini", temperature: float = 0.2, timeout: int = 90):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        if not self.api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your API key, "
                "or use the offline demo and tests."
            )

    def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 3000) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code >= 400:
                    raise LLMRequestError(f"LLM API returned {response.status_code}: {response.text[:800]}")
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
                return self._parse_json(str(content))
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, LLMRequestError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        raise LLMRequestError(f"Could not obtain valid JSON from the LLM: {last_error}")

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object from the LLM")
        return parsed
