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
        self.gdelt = GDELTProvider(timeout, int(settings.get("news_max_articles_per_topic", 35)))
        self.rss = RSSProvider(settings.get("rss_feeds", []), timeout)
        self.minimum_articles = int(settings.get("news_min_articles", 12))

    def get_news(self, news_date: str) -> list[NewsArticle]:
        # Query both providers so RSS can supplement article discovery or page metadata gaps.
        gdelt_articles = self.gdelt.fetch(news_date)
        rss_articles = self.rss.fetch(news_date)
        articles = deduplicate_articles(gdelt_articles + rss_articles, news_date)
        if len(articles) < self.minimum_articles:
            raise NewsUnavailableError(
                f"Only {len(articles)} date-verified articles were collected for {news_date}; "
                f"at least {self.minimum_articles} are configured. No synthetic news will be substituted. "
                "Check the date, network, RSS feeds, or increase provider coverage."
            )
        return articles
