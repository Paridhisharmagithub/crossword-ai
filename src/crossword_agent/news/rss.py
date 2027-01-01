from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET

import requests

from ..models.schemas import NewsArticle
from .extractor import ArticleExtractor
from .normalizer import article_id_for, infer_topic, parse_publication_date


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, names: set[str]) -> str:
    for child in element.iter():
        if _local_name(child.tag) in names and child.text:
            return child.text.strip()
    return ""


def _entry_link(element: ET.Element) -> str:
    for child in element:
        if _local_name(child.tag) == "link":
            href = child.attrib.get("href")
            if href:
                return href
            if child.text:
                return child.text.strip()
    return ""


class RSSProvider:
    def __init__(self, feeds: list[dict[str, str]], timeout: int = 25):
        self.feeds = feeds
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; CrosswordResearchBot/1.0; educational assignment)"})
        self.extractor = ArticleExtractor(timeout=timeout)
        self.last_diagnostics: dict = {}

    def fetch(self, news_date: str) -> list[NewsArticle]:
        pending: list[tuple[str, str, str, str]] = []
        feed_stats: list[dict] = []
        for feed in self.feeds:
            url, topic = feed["url"], feed.get("topic", "other")
            stat = {"url": url, "topic": topic, "entries": 0, "matching_date_entries": 0, "error": None}
            try:
                response = self.session.get(url, timeout=self.timeout)
                response.raise_for_status()
                root = ET.fromstring(response.content)
            except (requests.RequestException, ET.ParseError) as exc:
                stat["error"] = f"{type(exc).__name__}: {exc}"
                feed_stats.append(stat)
                continue
            entries = [element for element in root.iter() if _local_name(element.tag) in {"item", "entry"}]
            stat["entries"] = len(entries)
            for entry in entries:
                article_url = _entry_link(entry)
                headline = _child_text(entry, {"title"})
                date_value = _child_text(entry, {"pubdate", "published", "date", "updated"})
                published_date = parse_publication_date(date_value)
                if article_url.startswith("http") and headline and published_date == news_date:
                    pending.append((topic, article_url, headline, published_date))
                    stat["matching_date_entries"] += 1
            feed_stats.append(stat)

        def extract_entry(item):
            topic, article_url, headline, feed_date = item
            page = self.extractor.extract(article_url)
            if page is None:
                return None, "page_fetch_or_parse_failed"
            # The feed's explicit publication timestamp is primary evidence.
            # If the article page exposes a conflicting date, reject rather than
            # silently choosing whichever date is convenient.
            if page.published_date and page.published_date != feed_date:
                return None, f"page_feed_date_conflict:{page.published_date}"
            date_source = "rss_published_date" if not page.published_date else page.date_source
            return NewsArticle(
                article_id=article_id_for(article_url),
                title=page.title or headline,
                url=article_url,
                published_date=feed_date,
                topic=infer_topic(headline, page.text, default="other", source_category=topic),
                headline=headline,
                full_text=page.text,
                full_text_available=bool(page.text),
                date_verified=True,
                date_source=date_source,
            ), "accepted"

        result: list[NewsArticle] = []
        rejection_counts: dict[str, int] = {}
        if pending:
            with ThreadPoolExecutor(max_workers=8) as executor:
                for article, reason in executor.map(extract_entry, pending):
                    if article is not None:
                        result.append(article)
                    else:
                        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

        self.last_diagnostics = {
            "provider": "rss",
            "requested_date": news_date,
            "feeds": feed_stats,
            "matching_date_entries": len(pending),
            "accepted_date_verified_articles": len(result),
            "rejections": rejection_counts,
        }
        return result
