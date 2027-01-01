from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from datetime import date
from collections import deque
from pathlib import Path
from typing import Any

import requests


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


_STATES: dict[tuple[str, str], dict[str, Any]] = {}
_STATES_LOCK = threading.Lock()


def parse_duration(value: str | None) -> float | None:
    """Parse provider durations such as 34.215s, 2m59.56s, or 1h2m."""
    if not value:
        return None
    value = value.strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    parts = list(re.finditer(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value))
    if not parts or "".join(m.group(0) for m in parts) != value:
        return None
    scale = {"ms": .001, "s": 1, "m": 60, "h": 3600}
    return sum(float(m.group(1)) * scale[m.group(2)] for m in parts)


class _SharedLimiter:
    def __init__(self, budget: int, request_interval: float = 0.0):
        self.lock = threading.RLock()  # held across provider request: serialize aggregate budget use
        self.budget = budget
        self.entries: deque[tuple[float, int]] = deque()
        self.blocked_until = 0.0
        self.request_interval = max(0.0, request_interval)
        self.last_request_at: float | None = None

    def acquire(self, amount: int) -> None:
        if amount > self.budget:
            raise LLMRequestError(
                f"LLM request reservation ({amount} tokens) exceeds safe per-minute budget ({self.budget}); "
                "reduce the prompt or completion limit before submitting it."
            )
        now = time.monotonic()
        while self.entries and now - self.entries[0][0] >= 60:
            self.entries.popleft()
        while True:
            now = time.monotonic()
            while self.entries and now - self.entries[0][0] >= 60:
                self.entries.popleft()
            used = sum(item[1] for item in self.entries)
            wait = max(0.0, self.blocked_until - now)
            if self.last_request_at is not None:
                wait = max(wait, self.request_interval - (now - self.last_request_at))
            if used + amount <= self.budget and wait <= 0:
                self.entries.append((now, amount))
                self.last_request_at = now
                return
            if used + amount > self.budget and self.entries:
                wait = max(wait, 60 - (now - self.entries[0][0]) + .15)
            time.sleep(min(max(wait, .05), 60))

    def update(self, reserved: int, actual: int | None, headers: dict[str, str]) -> None:
        if actual is not None and self.entries:
            stamp, amount = self.entries[-1]
            self.entries[-1] = (stamp, max(0, amount + actual - reserved))
        remaining = headers.get("x-ratelimit-remaining-tokens")
        reset = parse_duration(headers.get("x-ratelimit-reset-tokens"))
        if remaining is not None and reset is not None:
            try:
                if int(remaining) <= 0:
                    self.blocked_until = max(self.blocked_until, time.monotonic() + reset + .5)
            except ValueError:
                pass


def _usage_path() -> Path:
    return Path(os.getenv("LLM_USAGE_PATH", "outputs/llm_usage.json"))


def _record_usage(model: str, *, success: bool, estimated: int, prompt: int = 0, completion: int = 0,
                  retries: int = 0, stage: str = "unspecified", rate_limit: dict | None = None,
                  rate_limit_count: int = 0) -> None:
    path = _usage_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _STATES.setdefault(("usage", str(path.resolve())), {"lock": threading.Lock()})["lock"]
    with lock:
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, ValueError):
            data = {}
        data.setdefault("model", model)
        data.setdefault("successful_requests", 0)
        data.setdefault("failed_requests", 0)
        data.setdefault("retry_attempts", 0)
        data.setdefault("estimated_prompt_tokens", 0)
        data.setdefault("actual_prompt_tokens", 0)
        data.setdefault("actual_completion_tokens", 0)
        data.setdefault("rate_limit_responses", 0)
        data.setdefault("stages", {})
        data.setdefault("last_remaining_quota", {})
        today = date.today().isoformat()
        if data.get("daily_date") != today:
            data["daily_date"], data["daily_requests"] = today, 0
        data["daily_requests"] += 1
        data["successful_requests" if success else "failed_requests"] += 1
        data["retry_attempts"] += retries
        data["estimated_prompt_tokens"] += estimated
        data["actual_prompt_tokens"] += prompt
        data["actual_completion_tokens"] += completion
        if rate_limit_count:
            data["rate_limit_responses"] += rate_limit_count
        if rate_limit:
            data["last_remaining_quota"] = rate_limit
        stage_data = data["stages"].setdefault(stage, {"requests": 0, "estimated_prompt_tokens": 0, "actual_prompt_tokens": 0, "completion_tokens": 0})
        stage_data["requests"] += 1
        stage_data["estimated_prompt_tokens"] += estimated
        stage_data["actual_prompt_tokens"] += prompt
        stage_data["completion_tokens"] += completion
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp.replace(path)


def _enforce_daily_budget(model: str, budget: int) -> None:
    path = _usage_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    if data.get("daily_date") == date.today().isoformat() and int(data.get("daily_requests", 0)) >= budget:
        raise LLMRequestError(f"Configured daily LLM request budget ({budget}) reached for {model}; no request was sent.")


class OpenAICompatibleClient:
    """Gemini OpenAI-compatible chat client with shared scheduling and response cache."""

    def __init__(self, model: str = "gpt-4.1-mini", temperature: float = 0.2, timeout: int = 90,
                 token_budget_per_minute: int | None = None, safety_margin: float | None = None,
                 daily_request_budget: int | None = None, min_request_interval_seconds: float | None = None):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model, self.temperature, self.timeout = model, temperature, timeout
        self.tpm_limit = int(token_budget_per_minute if token_budget_per_minute is not None else os.getenv("LLM_TOKEN_BUDGET_PER_MINUTE", "1000000"))
        self.safety_margin = float(safety_margin if safety_margin is not None else os.getenv("LLM_TOKEN_BUDGET_SAFETY_MARGIN", ".10"))
        self.daily_request_budget = int(daily_request_budget if daily_request_budget is not None else os.getenv("LLM_DAILY_REQUEST_BUDGET", "400"))
        self.min_request_interval_seconds = float(min_request_interval_seconds if min_request_interval_seconds is not None else os.getenv("LLM_MIN_REQUEST_INTERVAL_SECONDS", "0"))
        self.budget = max(1, int(self.tpm_limit * (1 - self.safety_margin)))
        key = (self.base_url, self.model)
        with _STATES_LOCK:
            self.limiter = _STATES.setdefault(key, {"limiter": _SharedLimiter(self.budget, self.min_request_interval_seconds)})["limiter"]
            self.limiter.budget = min(self.limiter.budget, self.budget)
            self.limiter.request_interval = max(self.limiter.request_interval, self.min_request_interval_seconds)
        self.cache_dir = Path(os.getenv("LLM_CACHE_DIR", "outputs/cache/llm"))
        if not self.api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is not set. Use the offline demo and tests, or configure .env.")

    @staticmethod
    def _estimate_tokens(system: str, user: str) -> int:
        return max(1, (len(system) + len(user) + 3) // 3)  # conservative for mixed JSON/news text

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I)
        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            result = None
            for i, ch in enumerate(text):
                if ch == "{":
                    try:
                        result, _ = decoder.raw_decode(text[i:]); break
                    except json.JSONDecodeError:
                        continue
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object from the LLM")
        return result

    def _payload(self, system: str, user: str, maximum: int, mode: str) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "temperature": self.temperature,
            "messages": [{"role": "system", "content": system + "\nReturn exactly one JSON object; no markdown."}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object" if mode == "json" else "text"}}
        payload["max_tokens"] = maximum
        return payload

    @staticmethod
    def _quota(headers: dict[str, str]) -> dict[str, str]:
        headers = {str(key).lower(): str(value) for key, value in headers.items()}
        names = ("x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens",
                 "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests")
        return {name: headers[name] for name in names if name in headers}

    def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 3000) -> dict[str, Any]:
        stage = os.getenv("LLM_STAGE")
        if not stage:
            prompt_context = system_prompt.lower()
            stage = ("candidate_generation" if "extract factual crossword" in prompt_context else
                     "clue_generation" if "write concise, fair crossword clues" in prompt_context else
                     "semantic_verification" if "factuality reviewer" in prompt_context else
                     "player_simulation" if "news-aware crossword player" in prompt_context or "simulating a real crossword player" in prompt_context or "preparing to play" in prompt_context else "other")
        prompt_est = self._estimate_tokens(system_prompt, user_prompt)
        reservation = prompt_est + max_tokens + max(100, int((prompt_est + max_tokens) * .08))
        if reservation > self.budget:
            raise LLMRequestError(f"Request reservation {reservation} exceeds safe TPM budget {self.budget}; shorten prompt or reduce max_tokens.")
        cache_key = hashlib.sha256(json.dumps([self.base_url, self.model, self.temperature, system_prompt, user_prompt, max_tokens], ensure_ascii=False).encode()).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json"
        try:
            if cache_path.exists():
                value = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(value, dict): return value
        except (OSError, ValueError):
            pass
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        retries, rate_retries, fallback, rate_limit_count = 0, 0, False, 0
        attempts = 0
        last_error: Exception | None = None
        self.limiter.lock.acquire()
        try:
            try:
                if cache_path.exists():
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if isinstance(cached, dict): return cached
            except (OSError, ValueError):
                pass
            _enforce_daily_budget(self.model, self.daily_request_budget)
            self.limiter.acquire(reservation)
            mode = "json"
            while True:
                if attempts:
                    self.limiter.acquire(reservation)
                attempts += 1
                payload = self._payload(system_prompt, user_prompt, max_tokens, mode)
                try:
                    response = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout)
                except requests.RequestException as exc:
                    last_error = exc
                    if retries >= 4: break
                    delay = min(30, 1.5 * 2 ** retries) + random.uniform(0, .5)
                    retries += 1; time.sleep(delay); continue
                response_headers = {str(key).lower(): str(value) for key, value in response.headers.items()}
                quota = self._quota(response_headers)
                if response.status_code == 429:
                    rate_limit_count += 1
                    rate_retries += 1
                    body = response.text[:1500].lower()
                    remaining_req = quota.get("x-ratelimit-remaining-requests")
                    minute_limited = any(term in body for term in ("per minute", "requests per minute", "tokens per minute"))
                    daily = any(term in body for term in ("daily", "per day", "requests per day", "tokens per day"))
                    daily = daily or ("quota exceeded" in body and not minute_limited)
                    request_reset = parse_duration(quota.get("x-ratelimit-reset-requests"))
                    token_reset = parse_duration(quota.get("x-ratelimit-reset-tokens"))
                    retry_reset = parse_duration(response_headers.get("retry-after"))
                    if (remaining_req == "0" and (request_reset or 0) > 60) or (token_reset or 0) > 3600 or (retry_reset or 0) > 3600:
                        daily = True
                    if daily:
                        _record_usage(self.model, success=False, estimated=prompt_est, retries=retries, stage=stage, rate_limit=quota, rate_limit_count=rate_limit_count)
                        raise LLMRequestError(f"LLM daily quota exhausted (HTTP 429); not retrying. Provider: {response.text[:500]}")
                    wait = parse_duration(response_headers.get("retry-after")) or parse_duration(response_headers.get("x-ratelimit-reset-tokens"))
                    if wait is None:
                        match = re.search(r"try again in\s*([\d.]+)\s*s", body)
                        wait = float(match.group(1)) if match else min(60, 2 ** rate_retries)
                    self.limiter.blocked_until = max(self.limiter.blocked_until, time.monotonic() + wait + .5)
                    if rate_retries >= 5:
                        last_error = LLMRequestError(f"LLM rate limit retries exhausted after {rate_retries} retries; reset in {wait:.1f}s.")
                        break
                    retries += 1
                    time.sleep(wait + .5 + random.uniform(0, min(1, wait * .05)))
                    continue
                if response.status_code == 400 and mode == "json":
                    try: error = response.json().get("error", {})
                    except ValueError: error = {}
                    if error.get("code") == "json_validate_failed":
                        mode, fallback = "text", True
                        retries += 1
                        continue
                if response.status_code >= 500 and retries < 4:
                    time.sleep(min(30, 1.5 * 2 ** retries) + random.uniform(0, .5)); retries += 1; continue
                if response.status_code >= 400:
                    last_error = LLMRequestError(f"LLM API returned {response.status_code}: {response.text[:1000]}")
                    break
                try:
                    data = response.json(); content = data["choices"][0]["message"].get("content")
                    if isinstance(content, list): content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                    result = self._parse_json(str(content or ""))
                    usage = data.get("usage", {})
                    actual_prompt, completion = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
                    actual = actual_prompt + completion if usage else None
                    self.limiter.update(reservation, actual, quota)
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    temp = cache_path.with_suffix(".tmp")
                    temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8"); temp.replace(cache_path)
                    _record_usage(self.model, success=True, estimated=prompt_est, prompt=actual_prompt, completion=completion, retries=retries, stage=stage, rate_limit=quota, rate_limit_count=rate_limit_count)
                    print(f"LLM {self.model} stage={stage} estimated_prompt={prompt_est} usage={actual_prompt}+{completion} retries={retries} rate={quota}")
                    return result
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    last_error = exc
                    if mode == "json" and not fallback:
                        mode, fallback = "text", True; retries += 1; continue
                    break
            _record_usage(self.model, success=False, estimated=prompt_est, retries=retries, stage=stage, rate_limit_count=rate_limit_count)
            raise LLMRequestError(f"Could not obtain valid JSON from LLM: {last_error}") from last_error
        finally:
            self.limiter.lock.release()
