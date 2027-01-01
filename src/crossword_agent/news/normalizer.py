from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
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


def infer_topic(title: str, text: str = "", default: str = "other", source_category: str | None = None) -> str:
    title_sample = title.lower()
    body_sample = text[:1800].lower()
    rules = {
        "sports": ("cricket", "football", "soccer", "basketball", "nba", "nfl", "nhl", "baseball", "f1", "formula 1", "motorsport", "tennis", "sports", "match", "wicket", "goal", "tournament", "olympic", "athlete", "coach", "league", "player", "cardinals", "quarterback", "touchdown", "playoffs"),
        "entertainment": ("film", "movie", "cinema", "film director", "director", "actor", "actress", "singer", "album", "music", "celebrity", "concert", "streaming", "tv series", "television series", "tv show", "box office", "netflix", "series premiere"),
        "current_affairs": ("politic", "government", "minister", "election", "business", "company", "technology", "tech", "artificial intelligence", "ai model", "economy", "court", "policy", "stock", "market", "startup", "smartphone", "mobile phone", "electronics", "earbuds", "device", "software", "consumer technology", "oneplus", "apple", "samsung"),
    }
    scores = {}
    for topic, terms in rules.items():
        title_hits = sum(1 for term in terms if term in title_sample)
        body_hits = sum(1 for term in terms if term in body_sample)
        # A category cue in the headline is strong; a stray mention in the body isn't.
        scores[topic] = title_hits * 3 + (min(body_hits, 4) if title_hits else max(0, min(body_hits, 4) - 1))
    hint = (source_category or "").lower()
    for topic in scores:
        if topic in hint and scores[topic] < 2:
            scores[topic] += 1  # publisher/feed metadata is a weak tiebreaker only
    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    best_topic, best_score = ordered[0]
    if best_score < 3 or best_score - ordered[1][1] < 2:
        return "other"
    return best_topic


def article_id_for(url: str) -> str:
    return "news_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def deduplicate_articles(articles: list[NewsArticle], news_date: str) -> list[NewsArticle]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    output: list[NewsArticle] = []
    for article in articles:
        url = article.url.split("#", 1)[0].rstrip("/").lower()
        title = re.sub(r"\b(?:updated|live|breaking|exclusive|news|sports|sport|report|latest)\b", " ", article.title.lower())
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
        if any(
            SequenceMatcher(None, title, prior).ratio() >= .90
            or (len(words) >= 4 and len(words & set(prior.split())) / max(1, min(len(words), len(set(prior.split())))) >= .95)
            for prior in seen_titles
        ):
            continue
        seen_urls.add(canonical)
        seen_titles.add(title)
        output.append(article)
    return output
