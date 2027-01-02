from __future__ import annotations

import json

from crossword_agent.creator.service import CreatorService
from crossword_agent.models.schemas import CreatorPolicy, NewsArticle
from crossword_agent.news.gdelt import GDELTProvider
from crossword_agent.news.normalizer import parse_publication_date
from crossword_agent.news.normalizer import infer_topic
from crossword_agent.news.provider import NewsService
from crossword_agent.config import Settings


class FakeLLM:
    def __init__(self, article_answers):
        self.article_answers = article_answers

    def complete_json(self, system_prompt, user_prompt, max_tokens=1000):
        if "Extract up to 4" in user_prompt:
            payload = json.loads(user_prompt.split("Articles:\n", 1)[1])
            items = []
            for article in payload:
                answer, clue = self.article_answers[article["source_id"]]
                text = article["article_text"]
                evidence = next((sentence.strip() for sentence in text.split(".") if answer.lower() in sentence.lower()), text[:100])
                items.append({
                    "source_id": article["source_id"],
                    "answer": answer,
                    "fact": clue,
                    "evidence_quote": evidence.strip(),
                    "recognizability": 0.9,
                    "headline_supported": answer.lower() in article["headline"].lower(),
                })
            return {"candidates": items}
        if "Candidates:\n" in user_prompt:
            payload = json.loads(user_prompt.split("Candidates:\n", 1)[1])
            return {"clues": [{"candidate_id": item["candidate_id"], "clue": self.article_answers[item["candidate_id"].rsplit("_", 1)[0]][1], "headline_answerable": True} for item in payload]}
        if "Items:\n" in user_prompt:
            payload = json.loads(user_prompt.split("Items:\n", 1)[1])
            return {"verifications": [{"candidate_id": item["candidate_id"], "supported": True, "headline_answerable": True, "reason": "Fixture evidence matches."} for item in payload]}
        if "Records:" in user_prompt:
            payload = json.loads(user_prompt.split("Records:", 1)[1])
            return {"verifications": [{"candidate_id": item["candidate_id"], "supported": True, "headline_answerable": True, "reason": "Fixture evidence matches."} for item in payload]}
        raise AssertionError(f"Unexpected LLM prompt: {user_prompt[:100]}")


def test_date_conversion_uses_india_timezone():
    assert parse_publication_date("2026-12-31T20:00:00Z") == "2027-01-01"
    assert parse_publication_date("2026-12-31") == "2026-12-31"
    assert parse_publication_date("Wed, 31 Dec 2026 18:00:00 GMT") == "2026-12-31"


def test_classifier_covers_consumer_devices_and_north_american_sports():
    assert infer_topic("OnePlus unveils new earbuds", "The company announced its latest device.") == "current_affairs"
    assert infer_topic("Cardinals quarterback out after NFL game", "The team said...") == "sports"
    assert infer_topic("Boxing champion retains world title", "The boxer won the title after a boxing match.") == "sports"
    assert infer_topic("Film director announces streaming series", "A new TV series premieres next month.") == "entertainment"


def test_classifier_reproduces_round_five_entertainment_misclassifications():
    assert infer_topic("Joyce Carol Oates Apologizes to Seth Rogen and His Mom", "The actor and novelist discussed the public apology.") == "entertainment"
    assert infer_topic("Michael Jai White Opened Up About His Grand Theft Auto VI Pay", "The actor discussed the video game production.") == "entertainment"


def test_classifier_reproduces_round_four_nfl_and_collegiate_misclassifications():
    assert infer_topic("Cardinals fire GM Monti Ossenfort after going 19-47 in his four seasons", "The NFL team announced a new general manager.") == "sports"
    assert infer_topic("College football coach returns for another season", "The collegiate athletics program confirmed the team staff.") == "sports"


def test_gnews_query_topic_is_a_weak_classification_prior():
    assert infer_topic("A singer announces an album", "A music release is planned this year.", source_category="current_affairs") == "entertainment"


def test_boxing_day_retail_is_not_misclassified_as_combat_sport():
    sales_text = "Retail destinations saw lower footfall as shoppers reduced spending on the high street."
    assert infer_topic("Boxing Day sales footfall down 11% year on year", sales_text, source_category="sports") == "current_affairs"
    assert infer_topic("Watch: Are Boxing Day sales as popular as they used to be?", "Consumers are shopping online and retailers expect lower spending.", source_category="sports") == "current_affairs"


def test_cached_news_topics_are_reclassified_with_current_rules(tmp_path):
    cache_path = tmp_path / "news" / "2026-12-30.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(json.dumps({
        "news_date": "2026-12-30",
        "articles": [{
            "article_id": "old-topic", "title": "Joyce Carol Oates Apologizes to Seth Rogen",
            "url": "https://example.com/story", "published_date": "2026-12-30", "topic": "other",
            "headline": "Joyce Carol Oates Apologizes to Seth Rogen", "full_text": "An actor and novelist discussed the apology.",
            "full_text_available": True, "date_verified": True,
        }],
    }), encoding="utf-8")
    service = NewsService(Settings(raw={"news_cache_dir": tmp_path / "news", "news_min_articles": 1, "news_cache_enabled": True}))
    articles = service._read_cache("2026-12-30")
    assert articles and articles[0].topic == "entertainment"


def test_gdelt_date_bounds_are_india_local_day():
    start, end = GDELTProvider._utc_bounds("2026-12-31")
    assert start == "20261230183000"
    assert end == "20261231182959"


def test_creator_extracts_and_verifies_fixture_candidates(sample_payload):
    answers = [item["answer"] for item in sample_payload["words"]]
    articles = []
    answer_map = {}
    for index, item in enumerate(sample_payload["words"]):
        source_id = f"fixture_{index}"
        answer = item["answer"]
        clue = f"The reported news fact associated with {answer.lower()} in this example."  # replaced below to avoid answer-in-clue
        clue = item["clue"]
        title = item["source"]["title"]
        text = f"{title}. The article explains {answer} and supports the reported news fact."
        articles.append(
            NewsArticle(
                article_id=source_id,
                title=title,
                url=item["source"]["url"],
                published_date="2026-12-30",
                topic=item["topic"],
                headline=title,
                full_text=text,
                full_text_available=True,
                date_verified=True,
                date_source="test_fixture",
            )
        )
        answer_map[source_id] = (answer, clue)
    llm = FakeLLM(answer_map)
    service = CreatorService(llm, batch_size=5, candidate_pool_size=35)
    policy = CreatorPolicy.from_dict({
        "version": 1,
        "clue_directness": {"sports": 0.68, "entertainment": 0.68, "current_affairs": 0.68, "other": 0.68},
        "category_weights": {"sports": 1.0, "entertainment": 1.0, "current_affairs": 1.0, "other": 0.65},
        "minimum_familiarity": 0.45,
        "headline_support_preference": 0.35,
        "crossing_preference": 0.65,
    })
    candidates = service.create_candidates(articles, "2026-12-30", policy)
    assert len(candidates) == 8
    assert {item.answer for item in candidates} == set(answers)
    assert all(item.verification_passed for item in candidates)
