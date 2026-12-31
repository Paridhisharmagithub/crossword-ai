from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from ..models.schemas import NewsArticle
from .extractor import ArticleExtractor
from .normalizer import article_id_for

IST = ZoneInfo("Asia/Kolkata")
GDELT_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"

TOPIC_QUERIES = {
    "sports": '(cricket OR football OR tennis OR badminton OR sports OR tournament OR athlete)',
    "entertainment": '(film OR movie OR music OR singer OR actor OR celebrity OR entertainment)',
    "current_affairs": '(politics OR business OR technology OR government OR economy OR startup OR AI)',
}


class GDELTProvider:
    def __init__(self, timeout: int = 25, max_per_topic: int = 35):
        self.timeout = timeout
        self.max_per_topic = max_per_topic
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "CrosswordResearchBot/1.0"})
        self.extractor = ArticleExtractor(timeout=timeout)

    @staticmethod
    def _utc_bounds(news_date: str) -> tuple[str, str]:
        local_day = date.fromisoformat(news_date)
        start_local = datetime.combine(local_day, time.min, tzinfo=IST)
        end_local = datetime.combine(local_day + timedelta(days=1), time.min, tzinfo=IST) - timedelta(seconds=1)
        start_utc = start_local.astimezone(timezone.utc)
        end_utc = end_local.astimezone(timezone.utc)
        return start_utc.strftime("%Y%m%d%H%M%S"), end_utc.strftime("%Y%m%d%H%M%S")

    def fetch(self, news_date: str) -> list[NewsArticle]:
        start, end = self._utc_bounds(news_date)
        pending: list[tuple[str, dict]] = []
        for topic, query in TOPIC_QUERIES.items():
            params = {
                "query": f"{query} sourceLang:English",
                "mode": "ArtList",
                "format": "json",
                "maxrecords": str(self.max_per_topic),
                "sort": "HybridRel",
                "startdatetime": start,
                "enddatetime": end,
            }
            try:
                response = self.session.get(GDELT_ENDPOINT, params=params, timeout=self.timeout)
                response.raise_for_status()
                payload = response.json()
            except (requests.RequestException, ValueError):
                continue
            for record in payload.get("articles", []):
                url = record.get("url") or ""
                headline = record.get("title") or ""
                if url.startswith("http") and headline:
                    pending.append((topic, record))

        def extract_record(item: tuple[str, dict]) -> NewsArticle | None:
            topic, record = item
            url = record.get("url") or ""
            headline = record.get("title") or ""
            page = self.extractor.extract(url)
            # GDELT seendate is a discovery timestamp, not proof of publication date.
            if page is None or page.published_date != news_date:
                return None
            return NewsArticle(
                article_id=article_id_for(url),
                title=page.title or headline,
                url=url,
                published_date=page.published_date,
                topic=topic,
                headline=headline,
                full_text=page.text,
                full_text_available=bool(page.text),
                date_verified=True,
                date_source=page.date_source,
            )

        collected: list[NewsArticle] = []
        if pending:
            with ThreadPoolExecutor(max_workers=8) as executor:
                for article in executor.map(extract_record, pending):
                    if article is not None:
                        collected.append(article)
        return collected
