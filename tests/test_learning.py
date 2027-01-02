from __future__ import annotations

import pytest

from crossword_agent.learning.policy_updater import PolicyUpdater
from crossword_agent.models.schemas import Attempt, CreatorPolicy, PlayResult, PlayerPersona, WordRecord


def test_underperforming_persona_changes_creator_policy():
    policy = CreatorPolicy(
        version=1,
        clue_directness={"sports": 0.6, "entertainment": 0.6, "current_affairs": 0.6, "other": 0.6},
        category_weights={"sports": 1.0, "entertainment": 1.0, "current_affairs": 1.0, "other": 0.65},
        minimum_familiarity=0.45,
        headline_support_preference=0.35,
        crossing_preference=0.65,
    )
    personas = [
        PlayerPersona("sports_fan", "Sports fan", ("sports",), 3, "sports"),
        PlayerPersona("entertainment_fan", "Entertainment fan", ("entertainment",), 4, "entertainment"),
        PlayerPersona("current_affairs_fan", "Current affairs fan", ("current_affairs",), 6, "current_affairs"),
    ]
    words = [
        WordRecord(f"{i+1}A", "across", 1, 1, f"WORD{i}", "A clue", topic, {"title": "T", "url": "https://example.com", "published_date": "2026-12-30"})
        for i, topic in enumerate(["sports", "entertainment", "current_affairs", "sports", "entertainment", "current_affairs", "sports", "current_affairs"])
    ]
    plays = [
        PlayResult("sports_fan", [Attempt(word.id, "", False, word.topic) for word in words[:5]], True, 0),
        PlayResult("entertainment_fan", [Attempt(word.id, word.answer, True, word.topic) for word in words[:6]], False, 6),
        PlayResult("current_affairs_fan", [Attempt(word.id, word.answer, True, word.topic) for word in words], False, 8),
    ]
    updater = PolicyUpdater(learning_rate=0.06)
    updated, report = updater.update(policy, words, plays, personas, 1)
    assert updated.version == 2
    assert updated.category_weights["sports"] > policy.category_weights["sports"]
    assert updated.minimum_familiarity != policy.minimum_familiarity
    assert report["changes"]
    assert report["scores"]["sports_fan"] == 0


def test_headline_support_learning_uses_recorded_word_feature_and_play_outcomes():
    policy = CreatorPolicy(
        version=1,
        clue_directness={"sports": 0.6, "entertainment": 0.6, "current_affairs": 0.6, "other": 0.6},
        category_weights={"sports": 1.0, "entertainment": 1.0, "current_affairs": 1.0, "other": 0.65},
        minimum_familiarity=0.45,
        headline_support_preference=0.35,
        crossing_preference=0.65,
    )
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3, "sports")
    words = [
        WordRecord(f"{i+1}A", "across", 1, 1, f"WORD{i}", "A clue", "entertainment",
                   {"title": "T", "url": "https://example.com", "published_date": "2026-12-30"},
                   headline_supported=(i < 2))
        for i in range(4)
    ]
    attempts = [
        Attempt(words[0].id, words[0].answer, True, "entertainment", True),
        Attempt(words[1].id, words[1].answer, True, "entertainment", True),
        Attempt(words[2].id, "", False, "entertainment", False),
        Attempt(words[3].id, "", False, "entertainment", False),
    ]
    updated, report = PolicyUpdater(learning_rate=0.06).update(
        policy, words, [PlayResult("sports_fan", attempts, False, 2)], [persona], 1
    )
    signals = report["headline_support_signals"]
    assert signals["headline_supported"]["solve_rate"] == 1.0
    assert signals["not_headline_supported"]["solve_rate"] == 0.0
    assert updated.headline_support_preference > policy.headline_support_preference


def test_learning_report_tracks_accessibility_plans_and_guess_failures():
    policy = CreatorPolicy(category_weights={"sports": 1.0, "entertainment": 1.0, "current_affairs": 1.0, "other": .65})
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3, "sports")
    words = [
        WordRecord("1A", "across", 1, 1, "ALPHA", "Public clue", "sports", {"title": "T", "url": "https://example.com", "published_date": "2026-12-30"}, headline_answerable=True, accessibility={"sports_fan": "headline", "entertainment_fan": "headline", "current_affairs_fan": "headline"}),
        WordRecord("2A", "across", 2, 1, "BRAVO", "Body clue", "sports", {"title": "T", "url": "https://example.com", "published_date": "2026-12-30"}, accessibility={"sports_fan": "full_article", "entertainment_fan": "unavailable_full_text", "current_affairs_fan": "unavailable_full_text"}),
    ]
    plays = [PlayResult("sports_fan", [Attempt("1A", "ALPHA", True, "sports"), Attempt("2A", "", False, "sports")], False, 1)]
    diagnostics = [{"persona": "sports_fan", "source_access_errors": [], "plan": {"hypotheses_accepted": 2, "plan": [{"word_id": "1A", "guesses": [{"answer": "ALPHA"}]}, {"word_id": "2A", "guesses": [{"answer": "BRAVO"}]}]}}]
    _updated, report = PolicyUpdater().update(policy, words, plays, [persona], 1, player_diagnostics=diagnostics)
    assert report["per_word_solve_rates"]["1A"]["solve_rate"] == 1.0
    assert report["persona_accessibility_counts"]["sports_fan"] == 2
    assert report["accessibility_outcomes"]["full_article_dependent"]["accessible_observations"] == 1
    assert report["player_plan_coverage"]["sports_fan"]["clues_with_hypotheses"] == 2
    assert report["accepted_hypotheses_per_persona"]["sports_fan"] == 2
    assert report["blank_guesses_per_persona"]["sports_fan"] == 1
    assert report["incorrect_guesses_per_persona"]["sports_fan"] == 0
    assert report["miss_limits_exhausted"]["sports_fan"] is False
    with pytest.raises(ValueError, match="invalid player outcomes"):
        PolicyUpdater().update(policy, words, plays, [persona], 1, protocol_errors=["source was inaccessible"])
