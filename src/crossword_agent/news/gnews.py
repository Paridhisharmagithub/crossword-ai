from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dt_time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import requests
import time
import random
import threading

from ..models.schemas import NewsArticle
from .extractor import ArticleExtractor
from .normalizer import article_id_for, infer_topic, parse_publication_date

IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")
GNEWS_ENDPOINT = "https://gnews.io/api/v4/search"

# Each query is deliberately below GNews' 200-character q limit. Separate
# topic searches give the creator a more balanced source pool than one broad query.
TOPIC_QUERIES: dict[str, str] = {
    "sports": "(cricket OR football OR tennis OR basketball OR sports OR tournament OR match)",
    "entertainment": "(film OR movie OR music OR actor OR singer OR celebrity OR concert)",
    "current_affairs": "(politics OR government OR business OR economy OR technology OR election)",
    "other": "(science OR health OR climate OR education OR environment OR space)",
}
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_MONOTONIC = 0.0
_REQUEST_BLOCKED_UNTIL = 0.0


class GNewsConfigurationError(RuntimeError):
    pass


class GNewsProvider:
    """GNews historical discovery + publisher-page extraction.

    GNews Free returns at most 10 articles/request and only a short excerpt.
    The original publisher page is fetched separately for full article text.
    GNews publishedAt is retained as provider publication metadata; a conflicting
    publisher-page date causes rejection rather than silently overriding either.
    """

    def __init__(
        self,
        api_key: str,
        timeout: int = 25,
        max_articles_per_request: int = 10,
        pages_per_topic: int = 2,
        language: str = "en",
        country: str | None = None,
        free_plan: bool = True,
        require_full_text: bool = True,
        session: requests.Session | None = None,
        extractor: ArticleExtractor | None = None,
        min_request_interval: float = 1.2,
    ):
        self.api_key = (api_key or "").strip()
        self.timeout = max(5, int(timeout))
        plan_limit = 10 if free_plan else 100
        self.max_articles_per_request = min(max(1, int(max_articles_per_request)), plan_limit)
        self.pages_per_topic = min(max(1, int(pages_per_topic)), 5)
        self.language = (language or "en").strip().lower()
        self.country = (country or "").strip().lower() or None
        self.free_plan = bool(free_plan)
        self.require_full_text = bool(require_full_text)
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": "CrosswordResearchBot/1.0 (educational assignment)",
            "X-Api-Key": self.api_key,
        })
        self.extractor = extractor or ArticleExtractor(timeout=self.timeout)
        self.min_request_interval = max(1.2, float(min_request_interval))
        self.last_diagnostics: dict[str, Any] = {}

    @staticmethod
    def _local_day_bounds(news_date: str) -> tuple[str, str, datetime, datetime]:
        day = date.fromisoformat(news_date)
        start_local = datetime.combine(day, dt_time.min, tzinfo=IST)
        end_local = datetime.combine(day + timedelta(days=1), dt_time.min, tzinfo=IST) - timedelta(seconds=1)
        return (
            start_local.isoformat(timespec="seconds"),
            end_local.isoformat(timespec="seconds"),
            start_local.astimezone(UTC),
            end_local.astimezone(UTC),
        )

    def _freshness_check(self, end_utc: datetime) -> tuple[bool, str | None]:
        if not self.free_plan:
            return True, None
        latest_allowed = datetime.now(UTC) - timedelta(hours=12)
        if end_utc > latest_allowed:
            allowed = latest_allowed.astimezone(IST).isoformat(timespec="minutes")
            return False, (
                "GNews Free has a 12-hour freshness delay. The requested full news day is not yet "
                f"fully available; the API can return data only through approximately {allowed} IST. "
                "Retry after the full requested date is at least 12 hours old."
            )
        earliest_allowed = datetime.now(UTC) - timedelta(days=30)
        return True, None

    def _request_page(self, topic: str, query: str, start: str, end: str, page: int) -> tuple[list[dict], dict]:
        params: dict[str, Any] = {
            "q": query,
            "lang": self.language,
            "max": self.max_articles_per_request,
            "from": start,
            "to": end,
            "sortby": "publishedAt",
            "page": page,
            "in": "title,description,content",
            "nullable": "description,content,image",
        }
        if self.country:
            params["country"] = self.country
        stat: dict[str, Any] = {
            "topic": topic,
            "page": page,
            "query": query,
            "requested_max": self.max_articles_per_request,
            "http_status": None,
            "total_articles": 0,
            "returned_articles": 0,
            "error": None,
        }
        try:
            global _LAST_REQUEST_MONOTONIC, _REQUEST_BLOCKED_UNTIL
            response = None
            for attempt in range(4):
                with _REQUEST_LOCK:
                    now = time.monotonic()
                    delay = max(self.min_request_interval - (now - _LAST_REQUEST_MONOTONIC), _REQUEST_BLOCKED_UNTIL - now)
                    if delay > 0:
                        time.sleep(delay)
                    response = self.session.get(GNEWS_ENDPOINT, params=params, headers={"X-Api-Key": self.api_key}, timeout=self.timeout)
                    _LAST_REQUEST_MONOTONIC = time.monotonic()
                if response.status_code != 429:
                    break
                stat["retry_count"] = attempt + 1
                retry_after = response.headers.get("Retry-After", "")
                try:
                    wait = max(1.2, float(retry_after.rstrip("sS"))) if retry_after else min(30, 1.5 * (2 ** attempt))
                except ValueError:
                    wait = min(30, 1.5 * (2 ** attempt))
                _REQUEST_BLOCKED_UNTIL = time.monotonic() + wait + .4
                if attempt < 3:
                    time.sleep(wait + random.uniform(0, .4))
            assert response is not None
            stat["http_status"] = response.status_code
            if response.status_code >= 400:
                try:
                    body = response.json()
                except ValueError:
                    body = response.text[:500]
                stat["error"] = body
                return [], stat
            payload = response.json()
            if not isinstance(payload, dict):
                stat["error"] = "Unexpected non-object JSON response"
                return [], stat
            articles = payload.get("articles", [])
            if not isinstance(articles, list):
                stat["error"] = "Response field 'articles' was not a list"
                articles = []
            stat["total_articles"] = int(payload.get("totalArticles", len(articles)) or 0)
            stat["returned_articles"] = len(articles)
            notices = payload.get("information") or {}
            removed = payload.get("articlesRemovedFromResponse") or {}
            if notices:
                stat["information"] = notices
            if removed:
                stat["articles_removed_from_response"] = removed
            return [item for item in articles if isinstance(item, dict)], stat
        except (requests.RequestException, ValueError, TypeError) as exc:
            stat["error"] = f"{type(exc).__name__}: {exc}"
            return [], stat

    def fetch(self, news_date: str, target_articles: int = 12) -> list[NewsArticle]:
        if not self.api_key:
            self.last_diagnostics = {
                "provider": "gnews",
                "requested_date": news_date,
                "enabled": False,
                "error": "GNEWS_API_KEY is not configured",
                "accepted_date_verified_articles": 0,
            }
            return []

        start, end, _start_utc, end_utc = self._local_day_bounds(news_date)
        freshness_ok, freshness_error = self._freshness_check(end_utc)
        if not freshness_ok:
            self.last_diagnostics = {
                "provider": "gnews",
                "requested_date": news_date,
                "enabled": True,
                "date_window_ist": {"from": start, "to": end},
                "free_plan": self.free_plan,
                "freshness_window_complete": False,
                "error": freshness_error,
                "queries": [],
                "accepted_date_verified_articles": 0,
            }
            return []

        query_stats: list[dict[str, Any]] = []
        raw_items: list[tuple[str, dict[str, Any]]] = []
        page_totals: dict[str, int] = {}
        seen_urls: set[str] = set()

        # Fetch page 1 for each category. If extraction later leaves the pool too
        # small, fetch additional pages only for queries with more results.
        for topic, query in TOPIC_QUERIES.items():
            if len(query) > 200:
                query_stats.append({"topic": topic, "query": query, "error": "Query exceeds GNews 200-character limit"})
                continue
            records, stat = self._request_page(topic, query, start, end, page=1)
            query_stats.append(stat)
            page_totals[topic] = int(stat.get("total_articles", 0))
            for record in records:
                url = str(record.get("url") or "").strip()
                if url.startswith(("http://", "https://")) and url not in seen_urls:
                    seen_urls.add(url)
                    raw_items.append((topic, record))

        # Extract publisher pages concurrently. GNews Free's `content` is only a
        # 250-character preview; it is not treated as a full article.
        accepted, rejections, extraction_stats = self._extract_records(raw_items, news_date)

        if len(accepted) < max(1, int(target_articles)) and self.pages_per_topic > 1:
            for topic, query in TOPIC_QUERIES.items():
                if page_totals.get(topic, 0) <= self.max_articles_per_request:
                    continue
                for page_number in range(2, self.pages_per_topic + 1):
                    records, stat = self._request_page(topic, query, start, end, page=page_number)
                    query_stats.append(stat)
                    new_items = []
                    for record in records:
                        url = str(record.get("url") or "").strip()
                        if url.startswith(("http://", "https://")) and url not in seen_urls:
                            seen_urls.add(url)
                            new_items.append((topic, record))
                    if new_items:
                        raw_items.extend(new_items)
                        new_accepted, new_rejections, new_stats = self._extract_records(new_items, news_date)
                        accepted.extend(new_accepted)
                        rejections.update(new_rejections)
                        extraction_stats.extend(new_stats)
                    # Continue through other categories as well: the extra
                    # page budget is small, and topic diversity matters more
                    # than stopping as soon as one category fills the target.

        topic_counts: dict[str, int] = {}
        full_text_counts: dict[str, int] = {}
        for article in accepted:
            topic_counts[article.topic] = topic_counts.get(article.topic, 0) + 1
            if article.full_text_available:
                full_text_counts[article.topic] = full_text_counts.get(article.topic, 0) + 1

        self.last_diagnostics = {
            "provider": "gnews",
            "requested_date": news_date,
            "enabled": True,
            "plan_assumption": "free" if self.free_plan else "paid",
            "date_window_ist": {"from": start, "to": end},
            "freshness_window_complete": True,
            "max_articles_per_request": self.max_articles_per_request,
            "pages_per_topic_limit": self.pages_per_topic,
            "requests_made": len(query_stats),
            "queries": query_stats,
            "raw_unique_article_records": len(raw_items),
            "publisher_pages_extracted": len(extraction_stats),
            "accepted_date_verified_articles": len(accepted),
            "accepted_by_topic": topic_counts,
            "full_text_available_by_topic": full_text_counts,
            "rejections": dict(rejections),
            "publisher_extraction": extraction_stats,
            "free_plan_content_note": "The GNews Free API excerpt is not treated as full article text; publisher pages are extracted separately.",
            "accepted_articles": [
                {
                    "title": item.title,
                    "url": item.url,
                    "published_date": item.published_date,
                    "topic": item.topic,
                    "date_source": item.date_source,
                    "full_text_available": item.full_text_available,
                }
                for item in accepted
            ],
        }
        return accepted

    def _extract_records(
        self,
        items: list[tuple[str, dict[str, Any]]],
        news_date: str,
    ) -> tuple[list[NewsArticle], dict[str, int], list[dict[str, Any]]]:
        def extract_one(item: tuple[str, dict[str, Any]]):
            query_topic, record = item
            title = str(record.get("title") or "").strip()
            url = str(record.get("url") or "").strip()
            api_published_at = str(record.get("publishedAt") or "").strip()
            api_date = parse_publication_date(api_published_at)
            if not title or not url:
                return None, "missing_title_or_url", {"url": url, "status": "rejected"}
            if not api_date:
                return None, "gnews_publishedAt_missing_or_unparseable", {"url": url, "title": title, "status": "rejected"}
            if api_date != news_date:
                return None, f"gnews_publication_date_mismatch:{api_date}", {"url": url, "title": title, "status": "rejected"}

            page = self.extractor.extract(url)
            if page is not None and page.published_date and page.published_date != api_date:
                return None, f"publisher_page_gnews_date_conflict:{page.published_date}", {
                    "url": url, "title": title, "status": "rejected", "gnews_date": api_date,
                    "publisher_date": page.published_date,
                }

            full_text = page.text if page is not None and page.text else ""
            has_full_text = len(full_text.strip()) >= 120
            if self.require_full_text and not has_full_text:
                return None, "publisher_full_text_unavailable", {
                    "url": url, "title": title, "status": "rejected", "gnews_date": api_date,
                    "publisher_date": page.published_date if page else None,
                }

            # Search query is discovery only; the actual article determines topic.
            source_meta = record.get("source") if isinstance(record.get("source"), dict) else {}
            category_meta = str(record.get("category") or source_meta.get("category") or "")
            topic = infer_topic(
                title,
                full_text,
                default="other",
                source_category=f"{category_meta} {query_topic}",
            )
            article = NewsArticle(
                article_id=article_id_for(url),
                title=(page.title if page and page.title else title),
                url=url,
                published_date=api_date,
                topic=topic,
                headline=title,
                full_text=full_text,
                full_text_available=has_full_text,
                date_verified=True,
                date_source=(page.date_source if page and page.published_date else "gnews_publishedAt"),
            )
            return article, "accepted", {
                "url": url, "title": title, "status": "accepted",
                "date_source": article.date_source,
                "full_text_available": has_full_text,
                "full_text_characters": len(full_text),
            }

        accepted: list[NewsArticle] = []
        rejections: dict[str, int] = {}
        stats: list[dict[str, Any]] = []
        if not items:
            return accepted, rejections, stats
        with ThreadPoolExecutor(max_workers=4) as executor:
            for article, reason, stat in executor.map(extract_one, items):
                stats.append(stat)
                if article is not None:
                    accepted.append(article)
                else:
                    rejections[reason] = rejections.get(reason, 0) + 1
        return accepted, rejections, stats
