from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import DATA_DIR, Settings
from ..models.schemas import NewsArticle
from .gdelt import GDELTProvider
from .gnews import GNewsProvider
from .normalizer import deduplicate_articles, infer_topic
from .rss import RSSProvider


class NewsUnavailableError(RuntimeError):
    pass


class NewsService:
    def __init__(self, settings: Settings):
        timeout = int(settings.get("news_timeout_seconds", 25))
        self.minimum_articles = int(settings.get("news_min_articles", 5))
        self.target_articles = int(settings.get("news_target_articles", 12))
        self.max_total_articles = max(self.minimum_articles, int(settings.get("news_max_total_articles", 16)))
        self.cache_enabled = bool(settings.get("news_cache_enabled", True))
        self.cache_dir = Path(settings.get("news_cache_dir", DATA_DIR / "cache" / "news"))

        self.gnews = GNewsProvider(
            api_key=str(settings.get("gnews_api_key", "")),
            timeout=int(settings.get("gnews_timeout_seconds", timeout)),
            max_articles_per_request=int(settings.get("gnews_max_articles_per_request", 10)),
            pages_per_topic=int(settings.get("gnews_pages_per_topic", 2)),
            language=str(settings.get("gnews_language", "en")),
            country=settings.get("gnews_country") or None,
            free_plan=bool(settings.get("gnews_free_plan", True)),
            require_full_text=bool(settings.get("gnews_require_full_text", False)),
            min_request_interval=float(settings.get("gnews_min_request_interval_seconds", 1.2)),
        )
        self.rss = RSSProvider(settings.get("rss_feeds", []), timeout)
        self.gdelt_enabled = bool(settings.get("gdelt_enabled", False))
        self.gdelt = GDELTProvider(timeout, int(settings.get("news_max_articles_per_topic", 150))) if self.gdelt_enabled else None
        self.last_diagnostics: dict[str, Any] = {}

    def _cache_path(self, news_date: str) -> Path:
        return self.cache_dir / f"{news_date}.json"

    def _read_cache(self, news_date: str) -> list[NewsArticle] | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(news_date)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("news_date") != news_date or not isinstance(payload.get("articles"), list):
                return None
            articles = [NewsArticle(**item) for item in payload["articles"] if isinstance(item, dict)]
            for article in articles:
                article.topic = infer_topic(
                    article.headline or article.title,
                    article.full_text,
                    default="other",
                    source_category=article.topic,
                )
            articles = deduplicate_articles(articles, news_date)
            if len(articles) < self.minimum_articles:
                return None
            self.last_diagnostics = {
                "requested_date": news_date,
                "minimum_required": self.minimum_articles,
                "cache": {"used": True, "path": str(path), "articles": len(articles)},
                "counts": {"after_deduplication": len(articles)},
                "accepted_articles": [self._article_summary(a) for a in articles],
            }
            return articles
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _write_cache(self, news_date: str, articles: list[NewsArticle]) -> None:
        if not self.cache_enabled:
            return
        path = self._cache_path(news_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"news_date": news_date, "articles": [article.to_dict() for article in articles]}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _article_summary(article: NewsArticle) -> dict[str, Any]:
        return {
            "title": article.title,
            "url": article.url,
            "published_date": article.published_date,
            "topic": article.topic,
            "date_source": article.date_source,
            "full_text_available": article.full_text_available,
        }

    def get_news(self, news_date: str, force_refresh: bool = False) -> list[NewsArticle]:
        if not force_refresh:
            cached = self._read_cache(news_date)
            if cached is not None:
                return cached

        # GNews is now the primary historical discovery source. Rolling BBC RSS
        # feeds supplement it. GDELT is disabled by default because the user's
        # diagnostics showed upstream HTTP 429 responses; enable it explicitly
        # only if a later experiment needs another discovery source.
        gnews_articles = self.gnews.fetch(news_date, target_articles=self.target_articles)
        rss_articles = self.rss.fetch(news_date)
        gdelt_articles: list[NewsArticle] = []
        combined = gnews_articles + rss_articles
        preliminary = deduplicate_articles(combined, news_date)

        if len(preliminary) < self.minimum_articles and self.gdelt_enabled and self.gdelt is not None:
            gdelt_articles = self.gdelt.fetch(news_date)
            combined.extend(gdelt_articles)
        articles = deduplicate_articles(combined, news_date)
        accepted_before_cap = len(articles)
        if len(articles) > self.max_total_articles:
            # Round-robin by topic so one high-volume category does not crowd
            # out every other persona's information domain.
            groups: dict[str, list[NewsArticle]] = {
                topic: [a for a in articles if a.topic == topic]
                for topic in ("sports", "entertainment", "current_affairs", "other")
            }
            balanced: list[NewsArticle] = []
            while len(balanced) < self.max_total_articles and any(groups.values()):
                for topic in ("sports", "entertainment", "current_affairs", "other"):
                    if groups[topic] and len(balanced) < self.max_total_articles:
                        balanced.append(groups[topic].pop(0))
            articles = balanced

        topic_counts: dict[str, int] = {}
        full_text_counts: dict[str, int] = {}
        for article in articles:
            topic_counts[article.topic] = topic_counts.get(article.topic, 0) + 1
            if article.full_text_available:
                full_text_counts[article.topic] = full_text_counts.get(article.topic, 0) + 1

        self.last_diagnostics = {
            "requested_date": news_date,
            "minimum_required": self.minimum_articles,
            "target_articles": self.target_articles,
            "cache": {"used": False, "enabled": self.cache_enabled},
            "gnews": self.gnews.last_diagnostics,
            "rss": self.rss.last_diagnostics,
            "gdelt": self.gdelt.last_diagnostics if self.gdelt is not None else {
                "provider": "gdelt", "enabled": False, "note": "Disabled by default; GNews is primary and RSS is supplementary."
            },
            "counts": {
                "gnews_accepted": len(gnews_articles),
                "rss_accepted": len(rss_articles),
                "gdelt_accepted": len(gdelt_articles),
                "combined_before_deduplication": len(combined),
                "after_deduplication_before_cap": accepted_before_cap,
                "after_balanced_cap": len(articles),
            },
            "accepted_by_topic": topic_counts,
            "missing_topics": [topic for topic in ("sports", "entertainment", "current_affairs", "other") if not topic_counts.get(topic)],
            "full_text_available_by_topic": full_text_counts,
            "accepted_articles": [self._article_summary(a) for a in articles],
        }

        if len(articles) < self.minimum_articles:
            counts = self.last_diagnostics["counts"]
            raise NewsUnavailableError(
                f"Only {len(articles)} date-verified articles were collected for {news_date}; "
                f"at least {self.minimum_articles} are configured. "
                f"GNews accepted {counts['gnews_accepted']}; RSS accepted {counts['rss_accepted']}; "
                f"GDELT accepted {counts['gdelt_accepted']}. "
                "See news_diagnostics.json for provider/query/date rejection details. "
                "No synthetic news will be substituted."
            )

        self._write_cache(news_date, articles)
        return articles
