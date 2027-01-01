from __future__ import annotations

from ..config import Settings
from ..models.schemas import NewsArticle
from .gdelt import GDELTProvider
from .normalizer import deduplicate_articles
from .rss import RSSProvider


class NewsUnavailableError(RuntimeError):
    pass


class NewsService:
    def __init__(self, settings: Settings):
        timeout = int(settings.get("news_timeout_seconds", 25))
        max_records = int(settings.get("news_max_articles_per_topic", 150))
        self.gdelt = GDELTProvider(timeout, max_records)
        self.rss = RSSProvider(settings.get("rss_feeds", []), timeout)
        self.minimum_articles = int(settings.get("news_min_articles", 5))
        self.last_diagnostics: dict = {}

    def get_news(self, news_date: str) -> list[NewsArticle]:
        # Query both providers so RSS can supplement GDELT and provide a second
        # explicit publication-date signal where the page metadata is sparse.
        gdelt_articles = self.gdelt.fetch(news_date)
        rss_articles = self.rss.fetch(news_date)
        combined = gdelt_articles + rss_articles
        articles = deduplicate_articles(combined, news_date)

        self.last_diagnostics = {
            "requested_date": news_date,
            "minimum_required": self.minimum_articles,
            "gdelt": self.gdelt.last_diagnostics,
            "rss": self.rss.last_diagnostics,
            "counts": {
                "gdelt_accepted": len(gdelt_articles),
                "rss_accepted": len(rss_articles),
                "combined_before_deduplication": len(combined),
                "after_deduplication": len(articles),
            },
            "accepted_articles": [
                {"title": a.title, "url": a.url, "published_date": a.published_date, "topic": a.topic, "date_source": a.date_source}
                for a in articles
            ],
        }

        if len(articles) < self.minimum_articles:
            counts = self.last_diagnostics["counts"]
            raise NewsUnavailableError(
                f"Only {len(articles)} date-verified articles were collected for {news_date}; "
                f"at least {self.minimum_articles} are configured. "
                f"GDELT accepted {counts['gdelt_accepted']}; RSS accepted {counts['rss_accepted']}; "
                f"{counts['combined_before_deduplication'] - counts['after_deduplication']} were duplicates. "
                "See news_diagnostics.json for provider/query/date rejection details. "
                "No synthetic news will be substituted."
            )
        return articles
