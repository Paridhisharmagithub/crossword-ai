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
    """Small Chat Completions client with provider-aware rate-limit handling."""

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

    @staticmethod
    def _retry_after_seconds(response: requests.Response) -> float:
        """Read Retry-After or the human-readable delay included by Groq."""
        header = response.headers.get("retry-after") or response.headers.get("Retry-After")
        if header:
            try:
                return max(0.0, float(header.strip().rstrip("sS")))
            except ValueError:
                pass

        body = response.text[:4000]
        match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s", body, re.IGNORECASE)
        if match:
            return max(0.0, float(match.group(1)))

        # Some providers expose reset durations such as "1.5s" in headers.
        reset = response.headers.get("x-ratelimit-reset-tokens", "")
        match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*", reset, re.IGNORECASE)
        if match:
            return max(0.0, float(match.group(1)))

        return 30.0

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
        rate_limit_retries = 0

        # Keep transient network/format retries separate from 429 handling.
        for attempt in range(3):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break

            if response.status_code == 429:
                wait_seconds = self._retry_after_seconds(response)
                # Automatically wait for short TPM windows. Do not block a user
                # for hours when a daily quota or billing limit has been reached.
                if rate_limit_retries < 2 and wait_seconds <= 120:
                    rate_limit_retries += 1
                    time.sleep(wait_seconds + 1.0)
                    continue
                raise LLMRequestError(
                    "LLM rate limit (HTTP 429). The provider requested a wait of "
                    f"approximately {wait_seconds:.1f} seconds. The client already "
                    "performed its automatic short waits. Reduce prompt/batch size, "
                    "wait for the quota window to reset, or use another provider/model. "
                    f"Provider response: {response.text[:600]}"
                )

            if response.status_code >= 400:
                last_error = LLMRequestError(
                    f"LLM API returned {response.status_code}: {response.text[:800]}"
                )
                if attempt < 2 and response.status_code >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_error

            try:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
                return self._parse_json(str(content))
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break

        raise LLMRequestError(f"Could not obtain valid JSON from the LLM: {last_error}")

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object from the LLM")
        return parsed
