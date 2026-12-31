from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import re

import requests

try:  # Optional richer extraction; the project also has a stdlib fallback.
    import trafilatura  # type: ignore
except ImportError:  # pragma: no cover - environment-dependent
    trafilatura = None

from .normalizer import parse_publication_date


@dataclass(slots=True)
class ExtractedPage:
    text: str
    title: str
    published_date: str | None
    date_source: str


class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self._in_title = False
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = {key.lower(): value for key, value in attrs if key}
        if tag.lower() == "title":
            self._in_title = True
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        if tag.lower() == "meta":
            key = attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or ""
            content = attrs.get("content") or ""
            if key and content:
                self.meta[key.lower()] = content
        if tag.lower() == "time":
            value = attrs.get("datetime")
            if value:
                self.meta.setdefault("time", value)

    def handle_endtag(self, tag):
        if tag.lower() == "title":
            self._in_title = False
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
        if not self._skip_depth:
            cleaned = re.sub(r"\s+", " ", data).strip()
            if cleaned:
                self.text_parts.append(cleaned)


class ArticleExtractor:
    def __init__(self, timeout: int = 25):
        self.timeout = timeout

    def extract(self, url: str) -> ExtractedPage | None:
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "CrosswordResearchBot/1.0 (educational assignment)"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            html = response.text
            parser = _PageParser()
            parser.feed(html)
            fallback_title = " ".join(parser.title_parts).strip()
            fallback_text = " ".join(parser.text_parts)
            fallback_date = next(
                (parser.meta[key] for key in (
                    "article:published_time", "og:published_time", "datepublished", "date", "pubdate", "time"
                ) if key in parser.meta),
                None,
            )

            title = fallback_title
            text = fallback_text
            date_value = fallback_date
            if trafilatura is not None:
                metadata = trafilatura.extract_metadata(html, default_url=url)
                extracted_text = trafilatura.extract(
                    html,
                    url=url,
                    include_comments=False,
                    include_tables=False,
                    favor_precision=True,
                ) or ""
                extracted_title = (getattr(metadata, "title", "") or "") if metadata else ""
                extracted_date = ((getattr(metadata, "date", None) or getattr(metadata, "known_date", None)) if metadata else None)
                if len(extracted_text.strip()) >= 160:
                    text = extracted_text
                if extracted_title:
                    title = extracted_title
                if extracted_date:
                    date_value = extracted_date

            published_date = parse_publication_date(date_value)
            if len(text.strip()) < 160:
                text = ""
            return ExtractedPage(text, title, published_date, "article_metadata" if published_date else "unknown")
        except (requests.RequestException, ValueError, TypeError):
            return None
