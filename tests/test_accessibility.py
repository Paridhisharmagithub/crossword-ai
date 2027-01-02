from crossword_agent.creator.accessibility import persona_accessibility
from crossword_agent.creator.candidate_selector import CandidateSelector
from crossword_agent.creator.compatibility import rank_connected_subsets
from crossword_agent.models.schemas import CreatorPolicy, WordCandidate


def _candidate(index, answer, topic, headline_answerable, score=1.0):
    item = WordCandidate(
        f"c{index}", answer, topic, "A grounded clue", f"s{index}", "Source", f"https://example.test/{index}",
        "2026-12-30", "evidence", recognizability=.9, verification_passed=True,
        selection_score=score, headline_answerable=headline_answerable,
    )
    item.accessibility = persona_accessibility(topic, headline_answerable)
    return item


def test_persona_accessibility_matrix_obeys_headline_and_category_permissions():
    assert persona_accessibility("sports", True) == {
        "sports_fan": "headline",
        "entertainment_fan": "headline",
        "current_affairs_fan": "headline",
    }
    assert persona_accessibility("entertainment", False) == {
        "sports_fan": "unavailable_full_text",
        "entertainment_fan": "full_article",
        "current_affairs_fan": "unavailable_full_text",
    }
    assert all(value == "unavailable_full_text" for value in persona_accessibility("other", False).values())


def test_connected_subset_optimizes_accessibility_toward_five_or_six_per_persona():
    answers = ["ALPHA", "APPLE", "PEARL", "PLANE", "LATER", "RATED", "TRADE", "DEALT", "TREAD", "ALERT"]
    candidates = [
        _candidate(i, answer, ("sports", "entertainment", "current_affairs")[i % 3] if i < 8 else "other", i < 8)
        for i, answer in enumerate(answers)
    ]
    subset = rank_connected_subsets(candidates, required=8, limit=1)[0]
    counts = {
        persona_id: sum(item.accessibility[persona_id] in {"headline", "full_article"} for item in subset)
        for persona_id in ("sports_fan", "entertainment_fan", "current_affairs_fan")
    }
    assert counts == {"sports_fan": 6, "entertainment_fan": 6, "current_affairs_fan": 6}


def test_candidate_pool_keeps_represented_topics_and_distinct_sources():
    answers = ["ALPHA", "APPLE", "PEARL", "PLANE", "LATER", "RATED", "TRADE", "DEALT", "TREAD", "ALERT"]
    topics = ["sports", "entertainment", "current_affairs", "other"]
    candidates = [_candidate(i, answer, topics[i % 4], i < 4) for i, answer in enumerate(answers)]
    selector = CandidateSelector()
    policy = CreatorPolicy(minimum_familiarity=.4)
    scored = selector.score(candidates, policy)
    pool = selector.crossword_pool(scored, limit=8)
    assert {candidate.topic for candidate in pool} >= {"sports", "entertainment", "current_affairs"}
    assert len({candidate.source_id for candidate in pool}) == len(pool)
