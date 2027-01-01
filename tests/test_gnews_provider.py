from __future__ import annotations

from dataclasses import dataclass

from crossword_agent.models.schemas import NewsArticle
from crossword_agent.news.gnews import GNewsProvider, TOPIC_QUERIES


@dataclass
class FakePage:
    text: str = "This is the full publisher article text. " * 8
    title: str = "Publisher title"
    published_date: str | None = None
    date_source: str = "unknown"


class FakeExtractor:
    def __init__(self, page=None):
        self.page = page
        self.urls = []

    def extract(self, url):
        self.urls.append(url)
        return self.page


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, payload):
        self.payload = payload
        self.headers = {}

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        return self.responses.pop(0)


def _record(url="https://publisher.example/news/1", published_at="2026-12-26T10:00:00Z"):
    return {
        "title": "Example news article headline",
        "description": "A short description",
        "content": "This is a short provider excerpt only.",
        "url": url,
        "publishedAt": published_at,
        "source": {"name": "Publisher", "url": "https://publisher.example"},
    }


def test_gnews_queries_respect_free_article_limit_and_timezone_date():
    payload = {"totalArticles": 1, "articles": [_record()]}
    session = FakeSession([FakeResponse(payload) for _ in range(4)])
    extractor = FakeExtractor(FakePage())
    provider = GNewsProvider(
        api_key="test-key",
        max_articles_per_request=25,  # Free plan must clamp this to 10.
        pages_per_topic=1,
        session=session,
        extractor=extractor,
    )
    articles = provider.fetch("2026-12-26", target_articles=99)

    assert len(articles) == 1
    assert articles[0].published_date == "2026-12-26"
    assert articles[0].date_verified is True
    assert articles[0].full_text_available is True
    assert articles[0].date_source == "gnews_publishedAt"
    assert len(session.calls) == 4
    assert session.calls[0]["params"]["max"] == 10
    assert session.calls[0]["params"]["from"] == "2026-12-26T00:00:00+05:30"
    assert session.calls[0]["params"]["to"] == "2026-12-26T23:59:59+05:30"
    assert session.calls[0]["headers"]["X-Api-Key"] == "test-key"
    assert all(len(query) <= 200 for query in TOPIC_QUERIES.values())


def test_gnews_rejects_provider_date_that_does_not_match_requested_day():
    payload = {"totalArticles": 1, "articles": [_record(published_at="2026-12-25T18:00:00Z")]}
    session = FakeSession([FakeResponse(payload) for _ in range(4)])
    provider = GNewsProvider(api_key="test-key", pages_per_topic=1, session=session, extractor=FakeExtractor(FakePage()))
    articles = provider.fetch("2026-12-26", target_articles=99)
    assert articles == []
    assert provider.last_diagnostics["rejections"]["gnews_publication_date_mismatch:2026-12-25"] == 1


def test_gnews_rejects_conflicting_publisher_page_date():
    payload = {"totalArticles": 1, "articles": [_record()]}
    session = FakeSession([FakeResponse(payload) for _ in range(4)])
    page = FakePage(published_date="2026-12-25", date_source="jsonld_datePublished")
    provider = GNewsProvider(api_key="test-key", pages_per_topic=1, session=session, extractor=FakeExtractor(page))
    articles = provider.fetch("2026-12-26", target_articles=99)
    assert articles == []
    assert provider.last_diagnostics["rejections"]["publisher_page_gnews_date_conflict:2026-12-25"] == 1


def test_gnews_does_not_treat_250_char_provider_excerpt_as_full_text():
    payload = {"totalArticles": 1, "articles": [_record()]}
    session = FakeSession([FakeResponse(payload) for _ in range(4)])
    provider = GNewsProvider(api_key="test-key", pages_per_topic=1, require_full_text=False, session=session, extractor=FakeExtractor(None))
    articles = provider.fetch("2026-12-26", target_articles=99)
    assert len(articles) == 1
    assert articles[0].full_text == ""
    assert articles[0].full_text_available is False
    assert articles[0].date_source == "gnews_publishedAt"


def test_missing_gnews_key_skips_provider_without_network_calls():
    session = FakeSession([])
    provider = GNewsProvider(api_key="", session=session)
    assert provider.fetch("2026-12-26") == []
    assert provider.last_diagnostics["enabled"] is False
    assert provider.last_diagnostics["error"] == "GNEWS_API_KEY is not configured"
    assert session.calls == []


def test_gnews_retries_429_and_spaces_all_requests(monkeypatch):
    import crossword_agent.news.gnews as module

    payload = {"totalArticles": 0, "articles": []}
    first = FakeResponse(payload)
    first.status_code = 429
    first.headers = {"Retry-After": "2"}
    session = FakeSession([first, *[FakeResponse(payload) for _ in range(4)]])
    sleeps = []
    monkeypatch.setattr(module.time, "sleep", lambda delay: sleeps.append(delay))
    provider = GNewsProvider(api_key="test-key", pages_per_topic=1, session=session, min_request_interval=1.2)
    provider.fetch("2026-12-26", target_articles=99)
    assert len(session.calls) == 5
    assert any(delay >= 2 for delay in sleeps)


def test_syndicated_titles_with_different_urls_deduplicate():
    from crossword_agent.news.normalizer import deduplicate_articles

    first = NewsArticle("a", "Wrexham defeat rivals to secure promotion", "https://one.example/story", "2026-12-26", "sports", "Wrexham defeat rivals to secure promotion", "", False, True)
    second = NewsArticle("b", "Wrexham defeat rivals to secure promotion - Sports News", "https://two.example/story", "2026-12-26", "sports", "Wrexham defeat rivals to secure promotion", "", False, True)
    assert len(deduplicate_articles([first, second], "2026-12-26")) == 1
