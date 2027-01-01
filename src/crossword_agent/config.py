from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv  # optional convenience
except ImportError:  # pragma: no cover - environment-dependent
    def load_dotenv(path=None):
        if path and Path(path).exists():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    raw: dict[str, Any]

    @classmethod
    def load(cls, root: Path | None = None) -> "Settings":
        root = root or PROJECT_ROOT
        load_dotenv(root / ".env")
        path = root / "config" / "settings.json"
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        for key, filename in (("training_dates", "training_dates.json"), ("final_dates", "final_dates.json")):
            dates_path = root / "config" / filename
            if dates_path.exists():
                with dates_path.open("r", encoding="utf-8") as date_handle:
                    raw[key] = json.load(date_handle)

        # Gemini is configured through the provider's OpenAI-compatible endpoint.
        raw["llm_model"] = os.getenv("OPENAI_MODEL", raw.get("llm_model", "gpt-4.1-mini"))
        raw["llm_temperature"] = float(os.getenv("LLM_TEMPERATURE", raw.get("llm_temperature", 0.2)))
        raw["llm_daily_request_budget"] = int(os.getenv("LLM_DAILY_REQUEST_BUDGET", raw.get("llm_daily_request_budget", 400)))
        raw["llm_min_request_interval_seconds"] = float(os.getenv("LLM_MIN_REQUEST_INTERVAL_SECONDS", raw.get("llm_min_request_interval_seconds", 0.0)))
        raw["player_model"] = os.getenv("PLAYER_MODEL", os.getenv("OPENAI_MODEL", raw.get("llm_model", "gemini-3.5-flash-lite")))

        # News collection. Keep GDELT optional: the user's observed GDELT 429s
        # should not block the primary GNews + supplementary RSS pipeline.
        raw["news_timeout_seconds"] = int(os.getenv("NEWS_TIMEOUT_SECONDS", os.getenv("GDELT_TIMEOUT_SECONDS", raw.get("news_timeout_seconds", 25))))
        raw["news_max_articles_per_topic"] = int(os.getenv("NEWS_MAX_ARTICLES_PER_TOPIC", raw.get("news_max_articles_per_topic", 150)))
        raw["news_min_articles"] = int(os.getenv("NEWS_MIN_ARTICLES", raw.get("news_min_articles", 5)))
        raw["news_target_articles"] = int(os.getenv("NEWS_TARGET_ARTICLES", raw.get("news_target_articles", 24)))
        raw["news_max_total_articles"] = int(os.getenv("NEWS_MAX_TOTAL_ARTICLES", raw.get("news_max_total_articles", 24)))
        raw["news_cache_enabled"] = _env_bool("NEWS_CACHE_ENABLED", raw.get("news_cache_enabled", True))
        raw["news_cache_dir"] = root / "data" / "cache" / "news"

        raw["gnews_api_key"] = os.getenv("GNEWS_API_KEY", "").strip()
        raw["gnews_timeout_seconds"] = int(os.getenv("GNEWS_TIMEOUT_SECONDS", raw.get("gnews_timeout_seconds", 25)))
        raw["gnews_max_articles_per_request"] = int(os.getenv("GNEWS_MAX_ARTICLES_PER_REQUEST", raw.get("gnews_max_articles_per_request", 10)))
        raw["gnews_pages_per_topic"] = int(os.getenv("GNEWS_PAGES_PER_TOPIC", raw.get("gnews_pages_per_topic", 2)))
        raw["gnews_language"] = os.getenv("GNEWS_LANGUAGE", raw.get("gnews_language", "en"))
        raw["gnews_country"] = os.getenv("GNEWS_COUNTRY", raw.get("gnews_country", ""))
        raw["gnews_free_plan"] = _env_bool("GNEWS_FREE_PLAN", raw.get("gnews_free_plan", True))
        raw["gnews_min_request_interval_seconds"] = float(os.getenv("GNEWS_MIN_REQUEST_INTERVAL_SECONDS", raw.get("gnews_min_request_interval_seconds", 1.2)))
        raw["gnews_require_full_text"] = _env_bool("GNEWS_REQUIRE_FULL_TEXT", raw.get("gnews_require_full_text", True))
        raw["player_mode"] = os.getenv("PLAYER_MODE", raw.get("player_mode", "llm_plan"))
        raw["player_temperature"] = float(os.getenv("PLAYER_TEMPERATURE", raw.get("player_temperature", 0.0)))
        raw["player_max_completion_tokens"] = int(os.getenv("PLAYER_MAX_COMPLETION_TOKENS", raw.get("player_max_completion_tokens", 2200)))
        raw["player_max_news_articles"] = int(os.getenv("PLAYER_MAX_NEWS_ARTICLES", raw.get("player_max_news_articles", 24)))
        raw["gdelt_enabled"] = _env_bool("GDELT_ENABLED", raw.get("gdelt_enabled", False))
        return cls(raw=raw)

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
