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
    """Chat Completions client with Groq GPT-OSS JSON-mode fallback and retry handling."""

    def __init__(self, model: str = "gpt-4.1-mini", temperature: float = 0.2, timeout: int = 90):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.is_groq = "api.groq.com" in self.base_url.lower()
        self.is_gpt_oss = self.is_groq and self.model.lower().startswith("openai/gpt-oss-")
        if not self.api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your API key, "
                "or use the offline demo and tests."
            )

    @staticmethod
    def _retry_after_seconds(response: requests.Response) -> float:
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
        reset = response.headers.get("x-ratelimit-reset-tokens", "")
        match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*", reset, re.IGNORECASE)
        if match:
            return max(0.0, float(match.group(1)))
        return 30.0

    def _build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        output_mode: str,
    ) -> dict[str, Any]:
        # Groq's current API prefers max_completion_tokens. Other OpenAI-compatible
        # providers continue to receive max_tokens for broader compatibility.
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt + "\n\nOUTPUT REQUIREMENT: Return exactly one syntactically valid JSON object. Use double quotes for all JSON keys and string values. Do not include markdown fences, comments, or explanatory text. The response must begin with { and end with }."},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.is_groq:
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens

        if output_mode == "json":
            payload["response_format"] = {"type": "json_object"}
        else:
            # Fallback for providers/models which reject JSON Object Mode. The prompt
            # still asks for JSON and the client validates/parses it locally.
            payload["response_format"] = {"type": "text"}

        if self.is_gpt_oss:
            # Groq documents include_reasoning=false for GPT-OSS. The GPT-OSS models
            # do not support reasoning_format; disabling the separate reasoning field
            # leaves only the final JSON answer for the parser.
            payload["include_reasoning"] = False
            payload["reasoning_effort"] = "low"
        return payload

    def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 3000) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        rate_limit_retries = 0

        # Try provider JSON mode first. If Groq responds with json_validate_failed
        # (often an empty failed_generation from GPT-OSS), retry once in text mode
        # while retaining an explicit JSON output contract in the prompt.
        for output_mode in ("json", "text"):
            payload = self._build_payload(system_prompt, user_prompt, max_tokens, output_mode)
            fallback_needed = False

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
                    if rate_limit_retries < 2 and wait_seconds <= 120:
                        rate_limit_retries += 1
                        time.sleep(wait_seconds + 1.0)
                        continue
                    raise LLMRequestError(
                        "LLM rate limit (HTTP 429). The provider requested a wait of "
                        f"approximately {wait_seconds:.1f} seconds. Automatic short waits were exhausted. "
                        "Reduce prompt/batch size, wait for the quota window to reset, or use another model. "
                        f"Provider response: {response.text[:600]}"
                    )

                if response.status_code == 400:
                    try:
                        error_body = response.json()
                    except ValueError:
                        error_body = {}
                    error_info = error_body.get("error", {}) if isinstance(error_body, dict) else {}
                    error_code = str(error_info.get("code", ""))
                    if output_mode == "json" and error_code == "json_validate_failed":
                        last_error = LLMRequestError(
                            "Provider JSON mode rejected the generated response; retrying once in text mode. "
                            f"Provider response: {response.text[:500]}"
                        )
                        fallback_needed = True
                        break
                    raise LLMRequestError(
                        f"LLM API returned 400: {response.text[:1000]}"
                    )

                if response.status_code >= 500:
                    last_error = LLMRequestError(
                        f"LLM API returned {response.status_code}: {response.text[:800]}"
                    )
                    if attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break

                if response.status_code >= 400:
                    raise LLMRequestError(
                        f"LLM API returned {response.status_code}: {response.text[:1000]}"
                    )

                try:
                    data = response.json()
                    choice = data["choices"][0]
                    message = choice["message"]
                    content = message.get("content")
                    if isinstance(content, list):
                        content = "".join(
                            part.get("text", "") for part in content if isinstance(part, dict)
                        )
                    if not content:
                        raise ValueError(
                            "The model returned an empty message content. "
                            f"finish_reason={choice.get('finish_reason')!r}"
                        )
                    return self._parse_json(str(content))
                except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    last_error = exc
                    if output_mode == "json":
                        fallback_needed = True
                        break
                    if attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    break

            if output_mode == "json" and fallback_needed:
                continue

        raise LLMRequestError(
            "Could not obtain valid JSON from the LLM after JSON-mode and text-mode attempts: "
            f"{last_error}"
        )

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Be tolerant of a short preamble/trailing sentence in text-mode fallback,
            # but still accept only a genuine JSON object, never invented field values.
            decoder = json.JSONDecoder()
            parsed = None
            for index, character in enumerate(text):
                if character != "{":
                    continue
                try:
                    parsed, _ = decoder.raw_decode(text[index:])
                    break
                except json.JSONDecodeError:
                    continue
            if parsed is None:
                raise ValueError(f"Model output did not contain a valid JSON object: {text[:400]!r}")
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object from the LLM")
        return parsed
