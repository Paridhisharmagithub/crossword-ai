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
        raw["llm_model"] = os.getenv("OPENAI_MODEL", raw.get("llm_model", "gpt-4.1-mini"))
        raw["llm_temperature"] = float(os.getenv("LLM_TEMPERATURE", raw.get("llm_temperature", 0.2)))
        raw["news_timeout_seconds"] = int(os.getenv("GDELT_TIMEOUT_SECONDS", raw.get("news_timeout_seconds", 25)))
        raw["news_max_articles_per_topic"] = int(os.getenv("NEWS_MAX_ARTICLES_PER_TOPIC", raw.get("news_max_articles_per_topic", 35)))
        raw["news_min_articles"] = int(os.getenv("NEWS_MIN_ARTICLES", raw.get("news_min_articles", 12)))
        return cls(raw=raw)

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
