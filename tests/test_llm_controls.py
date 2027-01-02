from __future__ import annotations

import json

import pytest

from crossword_agent import llm as llm_module
from crossword_agent.llm import LLMRequestError, OpenAICompatibleClient, parse_duration


def _client(monkeypatch, tmp_path, model="shared-test-model"):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_USAGE_PATH", str(tmp_path / "usage.json"))
    return OpenAICompatibleClient(model=model)


def test_parse_provider_reset_duration():
    assert parse_duration("34.215s") == pytest.approx(34.215)
    assert parse_duration("2m59.56s") == pytest.approx(179.56)


def test_shared_limiter_paces_provider_request_rate(monkeypatch):
    now = [0.0]
    waits = []
    monkeypatch.setattr(llm_module.time, "monotonic", lambda: now[0])
    def sleep(delay):
        waits.append(delay)
        now[0] += delay
    monkeypatch.setattr(llm_module.time, "sleep", sleep)
    limiter = llm_module._SharedLimiter(1000, request_interval=4.3)
    limiter.acquire(1)
    limiter.acquire(1)
    assert waits == [pytest.approx(4.3)]


def test_oversized_request_fails_preflight(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(client, "budget", 500)
    with pytest.raises(LLMRequestError, match="safe TPM budget"):
        client.complete_json("system", "x" * 2000, max_tokens=300)


def test_clients_share_serialized_limiter(monkeypatch, tmp_path):
    one = _client(monkeypatch, tmp_path, "same-model")
    two = _client(monkeypatch, tmp_path, "same-model")
    assert one.limiter is two.limiter


def test_successful_response_is_cached(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path, "cache-model")
    monkeypatch.setattr(client.limiter, "acquire", lambda _amount: None)
    calls = []

    class Response:
        status_code = 200
        headers = {"x-ratelimit-remaining-tokens": "7000"}
        def json(self):
            return {"choices": [{"message": {"content": '{"ok":true}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: (calls.append(1) or Response()))
    assert client.complete_json("s", "u", 20) == {"ok": True}
    assert client.complete_json("s", "u", 20) == {"ok": True}
    assert len(calls) == 1
    report = json.loads((tmp_path / "usage.json").read_text())
    assert report["successful_requests"] == 1


def test_daily_quota_error_is_not_retried(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path, "daily-model")
    monkeypatch.setattr(client.limiter, "acquire", lambda _amount: None)
    calls = []

    class Response:
        status_code = 429
        headers = {}
        text = "Daily token quota exceeded"

    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: (calls.append(1) or Response()))
    with pytest.raises(LLMRequestError, match="daily quota exhausted"):
        client.complete_json("s", "u", 20)
    assert len(calls) == 1


@pytest.mark.parametrize("headers", [{"Retry-After": "3"}, {"x-ratelimit-reset-tokens": "34.215s"}])
def test_tpm_429_waits_for_provider_reset_and_retries_same_request(monkeypatch, tmp_path, headers):
    client = _client(monkeypatch, tmp_path, "retry-model-" + str(len(headers)))
    monkeypatch.setattr(client.limiter, "acquire", lambda _amount: None)
    waits, payloads = [], []

    class RateLimited:
        status_code = 429
        text = "tokens per minute limit"
        def __init__(self): self.headers = headers

    class Success:
        status_code = 200
        headers = {}
        def json(self):
            return {"choices": [{"message": {"content": '{"retried":true}'}}], "usage": {}}

    responses = [RateLimited(), Success()]
    def post(_url, **kwargs):
        payloads.append(kwargs["json"])
        return responses.pop(0)
    monkeypatch.setattr(llm_module.requests, "post", post)
    monkeypatch.setattr(llm_module.time, "sleep", lambda delay: waits.append(delay))
    assert client.complete_json("s", "u", 20) == {"retried": True}
    assert len(payloads) == 2
    assert payloads[0]["messages"] == payloads[1]["messages"]
    assert waits and waits[0] >= (3 if "Retry-After" in headers else 34.215)


def test_rule_based_player_is_explicit_for_offline_runner(monkeypatch):
    from crossword_agent.config import Settings
    from crossword_agent.pipeline.puzzle_runner import PuzzleRunner
    from crossword_agent.players.player_agent import RuleBasedPlayer

    class CreatorLLM:
        model = "offline"

    settings = Settings(raw={"player_mode": "rule_based"})
    runner = PuzzleRunner(settings, CreatorLLM())
    assert isinstance(runner.game.player, RuleBasedPlayer)


def test_candidate_generator_uses_configured_batch_and_article_limit():
    from crossword_agent.creator.candidate_generator import CandidateGenerator
    from crossword_agent.models.schemas import NewsArticle

    class CaptureLLM:
        def __init__(self): self.prompts = []
        def complete_json(self, system, user, max_tokens=3000):
            self.prompts.append((user, max_tokens))
            return {"candidates": []}

    llm = CaptureLLM()
    articles = [NewsArticle(str(i), f"Title {i}", f"https://example.com/{i}", "2026-12-26", "other", f"Headline {i}", "x" * 3000, True, True) for i in range(9)]
    generator = CandidateGenerator(llm, batch_size=4, article_text_chars=1000, max_tokens=700)
    generator.generate(articles, "2026-12-26")
    assert len(llm.prompts) == 3
    assert all(tokens == 700 for _prompt, tokens in llm.prompts)
    assert all("Extract up to 4 distinct candidates per article" in prompt for prompt, _tokens in llm.prompts)
    assert all("aim for 2-3" in prompt and "3-7 letter answers" in prompt for prompt, _tokens in llm.prompts)
    assert all(len(__import__("json").loads(prompt.split("Articles:\n", 1)[1])) <= 4 for prompt, _tokens in llm.prompts)
    assert all(all(len(item["article_text"]) <= 1000 for item in __import__("json").loads(prompt.split("Articles:\n", 1)[1])) for prompt, _ in llm.prompts)
    assert generator.last_report["articles_reviewed"] == 9
    assert generator.last_report["unique_source_answer_pairs"] == 0

