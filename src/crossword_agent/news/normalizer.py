from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

from ..models.schemas import NewsArticle

IST = ZoneInfo("Asia/Kolkata")


def parse_publication_date(value: str | None) -> str | None:
    if not value:
        return None
    value = str(value).strip()
    # Parse timestamps before date-only prefixes so UTC timestamps near midnight
    # are converted to the requested Asia/Kolkata calendar day correctly.
    if "T" in value or (" " in value and ":" in value):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=IST)
            return parsed.astimezone(IST).date().isoformat()
        except ValueError:
            pass
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=IST)
        return parsed.astimezone(IST).date().isoformat()
    except (TypeError, ValueError, OverflowError):
        return None


def infer_topic(title: str, text: str = "", default: str = "other") -> str:
    title_sample = title.lower()
    body_sample = text[:1800].lower()
    rules = {
        "sports": ("cricket", "football", "soccer", "tennis", "sports", "match", "wicket", "goal", "tournament", "olympic", "athlete", "coach", "league", "player"),
        "entertainment": ("film", "movie", "cinema", "actor", "actress", "singer", "album", "music", "celebrity", "concert", "streaming", "tv show", "box office"),
        "current_affairs": ("politic", "government", "minister", "election", "business", "company", "technology", "tech", "ai model", "economy", "court", "policy", "stock", "market", "startup"),
    }
    scores = {}
    for topic, terms in rules.items():
        title_hits = sum(1 for term in terms if term in title_sample)
        body_hits = sum(1 for term in terms if term in body_sample)
        # A category cue in the headline is strong; a stray mention in the body isn't.
        scores[topic] = title_hits * 3 + (body_hits if title_hits else max(0, body_hits - 1))
    best = max(scores, key=scores.get)
    return best if scores[best] >= 3 else "other"


def article_id_for(url: str) -> str:
    return "news_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def deduplicate_articles(articles: list[NewsArticle], news_date: str) -> list[NewsArticle]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    output: list[NewsArticle] = []
    for article in articles:
        url = article.url.split("#", 1)[0].rstrip("/").lower()
        title = re.sub(r"\b(?:updated|live|breaking|exclusive)\b", " ", article.title.lower())
        title = re.sub(r"\W+", " ", title).strip()
        canonical = re.sub(r"\?.*$", "", url)
        if not url or canonical in seen_urls or not title or title in seen_titles:
            continue
        if article.published_date != news_date or not article.date_verified:
            continue
        if len(article.title.strip()) < 8:
            continue
        # Syndicated copies often have different publisher URLs and small title suffixes.
        words = set(title.split())
        if any(len(words & set(prior.split())) / max(1, len(words | set(prior.split()))) >= .72 for prior in seen_titles):
            continue
        seen_urls.add(canonical)
        seen_titles.add(title)
        output.append(article)
    return output
