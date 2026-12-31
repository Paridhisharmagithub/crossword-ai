from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET

import requests

from ..models.schemas import NewsArticle
from .extractor import ArticleExtractor
from .normalizer import article_id_for, parse_publication_date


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
        self.session.headers.update({"User-Agent": "CrosswordResearchBot/1.0"})
        self.extractor = ArticleExtractor(timeout=timeout)

    def fetch(self, news_date: str) -> list[NewsArticle]:
        pending: list[tuple[str, str, str, str]] = []
        for feed in self.feeds:
            url, topic = feed["url"], feed.get("topic", "other")
            try:
                response = self.session.get(url, timeout=self.timeout)
                response.raise_for_status()
                root = ET.fromstring(response.content)
            except (requests.RequestException, ET.ParseError):
                continue
            entries = [element for element in root.iter() if _local_name(element.tag) in {"item", "entry"}]
            for entry in entries:
                article_url = _entry_link(entry)
                headline = _child_text(entry, {"title"})
                date_value = _child_text(entry, {"pubdate", "published", "date"})
                published_date = parse_publication_date(date_value)
                if article_url.startswith("http") and headline and published_date == news_date:
                    pending.append((topic, article_url, headline, published_date))

        def extract_entry(item):
            topic, article_url, headline, published_date = item
            page = self.extractor.extract(article_url)
            if page is None or (page.published_date and page.published_date != news_date):
                return None
            return NewsArticle(
                article_id=article_id_for(article_url),
                title=page.title or headline,
                url=article_url,
                published_date=published_date,
                topic=topic,
                headline=headline,
                full_text=page.text,
                full_text_available=bool(page.text),
                date_verified=True,
                date_source="rss_published_date" if not page.published_date else page.date_source,
            )

        result: list[NewsArticle] = []
        if pending:
            with ThreadPoolExecutor(max_workers=8) as executor:
                for article in executor.map(extract_entry, pending):
                    if article is not None:
                        result.append(article)
        return result
