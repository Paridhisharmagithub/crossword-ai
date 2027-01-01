from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import json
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
                self.meta.setdefault("html_time", value)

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


def _jsonld_date_published(html: str) -> str | None:
    """Read schema.org datePublished without treating dateModified as publication."""
    scripts = re.findall(
        r'<script\b[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script\s*>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    def walk(value):
        if isinstance(value, dict):
            published = value.get("datePublished")
            if isinstance(published, str) and published.strip():
                return published.strip()
            # Some publishers wrap article metadata in @graph or mainEntity.
            for child in value.values():
                found = walk(child)
                if found:
                    return found
        elif isinstance(value, list):
            for child in value:
                found = walk(child)
                if found:
                    return found
        return None

    for raw in scripts:
        try:
            value = json.loads(raw.strip())
        except (json.JSONDecodeError, TypeError):
            continue
        found = walk(value)
        if found:
            return found
    return None


class ArticleExtractor:
    def __init__(self, timeout: int = 25):
        self.timeout = timeout

    def extract(self, url: str) -> ExtractedPage | None:
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; CrosswordResearchBot/1.0; educational assignment)"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            html = response.text
            parser = _PageParser()
            parser.feed(html)
            fallback_title = " ".join(parser.title_parts).strip()
            fallback_text = " ".join(parser.text_parts)

            # Prefer explicit publication metadata. Do not use dateModified as
            # a substitute: an updated article is not necessarily newly published.
            date_keys = (
                "article:published_time",
                "og:published_time",
                "datepublished",
                "parsely-pub-date",
                "dc.date.issued",
                "pubdate",
                "date",
            )
            date_value = _jsonld_date_published(html)
            date_source = "jsonld_datePublished" if date_value else "unknown"
            if not date_value:
                for key in date_keys:
                    if parser.meta.get(key):
                        date_value = parser.meta[key]
                        date_source = f"html_meta:{key}"
                        break
            if not date_value and parser.meta.get("html_time"):
                date_value = parser.meta["html_time"]
                date_source = "html_time_datetime"

            title = fallback_title
            text = fallback_text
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
                if len(extracted_text.strip()) >= 120:
                    text = extracted_text
                if extracted_title:
                    title = extracted_title
                if not date_value and extracted_date:
                    date_value = extracted_date
                    date_source = "trafilatura_metadata"

            published_date = parse_publication_date(date_value)
            if len(text.strip()) < 120:
                text = ""
            return ExtractedPage(text, title, published_date, date_source if published_date else "unknown")
        except (requests.RequestException, ValueError, TypeError):
            return None
