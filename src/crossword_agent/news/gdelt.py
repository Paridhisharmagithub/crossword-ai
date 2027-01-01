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

# Broader, still topical queries improve discovery without using synthetic stories.
TOPIC_QUERIES = {
    "sports": '(cricket OR football OR soccer OR tennis OR badminton OR basketball OR hockey OR rugby OR sport OR sports OR match OR league OR tournament OR athlete OR Olympics OR championship OR Formula One)',
    "entertainment": '(film OR movie OR cinema OR television OR music OR singer OR actor OR actress OR celebrity OR concert OR album OR streaming OR awards OR theatre)',
    "current_affairs": '(politics OR government OR election OR minister OR parliament OR court OR business OR economy OR technology OR tech OR startup OR artificial intelligence OR company OR market OR stock OR policy OR science)',
    "other": '(health OR education OR climate OR environment OR disaster OR weather OR space OR transport OR research)',
}


class GDELTProvider:
    def __init__(self, timeout: int = 25, max_per_topic: int = 150):
        self.timeout = timeout
        self.max_per_topic = min(max(1, int(max_per_topic)), 250)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; CrosswordResearchBot/1.0; educational assignment)"})
        self.extractor = ArticleExtractor(timeout=timeout)
        self.last_diagnostics: dict = {}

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
        query_stats: list[dict] = []

        for topic, query in TOPIC_QUERIES.items():
            params = {
                "query": f"{query} sourcelang:english",
                "mode": "ArtList",
                "format": "json",
                "maxrecords": str(self.max_per_topic),
                "sort": "DateDesc",
                "startdatetime": start,
                "enddatetime": end,
            }
            stat = {"topic": topic, "query": params["query"], "records": 0, "http_status": None, "error": None}
            try:
                response = self.session.get(GDELT_ENDPOINT, params=params, timeout=self.timeout)
                stat["http_status"] = response.status_code
                response.raise_for_status()
                payload = response.json()
                records = payload.get("articles", []) if isinstance(payload, dict) else []
                if not isinstance(records, list):
                    records = []
                stat["records"] = len(records)
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    url = record.get("url") or ""
                    headline = record.get("title") or ""
                    if url.startswith("http") and headline:
                        pending.append((topic, record))
            except (requests.RequestException, ValueError) as exc:
                stat["error"] = f"{type(exc).__name__}: {exc}"
            query_stats.append(stat)

        def extract_record(item: tuple[str, dict]):
            topic, record = item
            url = record.get("url") or ""
            headline = record.get("title") or ""
            page = self.extractor.extract(url)
            if page is None:
                return None, "page_fetch_or_parse_failed"
            if not page.published_date:
                return None, "publication_date_not_found"
            if page.published_date != news_date:
                return None, f"publication_date_mismatch:{page.published_date}"
            article = NewsArticle(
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
            return article, "accepted"

        accepted: list[NewsArticle] = []
        rejection_counts: dict[str, int] = {}
        if pending:
            with ThreadPoolExecutor(max_workers=8) as executor:
                for article, reason in executor.map(extract_record, pending):
                    if article is not None:
                        accepted.append(article)
                    else:
                        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

        self.last_diagnostics = {
            "provider": "gdelt",
            "requested_date": news_date,
            "requested_window_utc": {"start": start, "end": end},
            "maxrecords_per_topic": self.max_per_topic,
            "queries": query_stats,
            "records_queued_for_extraction": len(pending),
            "accepted_date_verified_articles": len(accepted),
            "rejections": rejection_counts,
            "accepted_articles": [
                {"title": a.title, "url": a.url, "published_date": a.published_date, "date_source": a.date_source, "topic": a.topic}
                for a in accepted
            ],
            "note": "GDELT seendate is a discovery timestamp and is deliberately not treated as the publisher's publication date.",
        }
        return accepted
