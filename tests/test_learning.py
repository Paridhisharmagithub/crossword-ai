from __future__ import annotations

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
