from __future__ import annotations

from crossword_agent.creator.compatibility import build_compatibility_graph, intersection_weight, rank_connected_subsets
from crossword_agent.creator.candidate_selector import CandidateSelector
from crossword_agent.models.schemas import CreatorPolicy, WordCandidate


def _candidate(index, answer, topic="sports", source=None, score=.8):
    return WordCandidate(f"c{index}", answer, topic, "clue", source or f"source{index}", "source", f"https://example.test/{index}", "2026-12-30", answer, recognizability=.9, headline_supported=index % 2 == 0, verification_passed=True, selection_score=score)


def test_intersection_weight_rewards_multiple_distinct_crossing_letters():
    assert intersection_weight("CROSSWORD", "WORDCROSS") > intersection_weight("AAAA", "ABBB")


def test_compatibility_graph_reports_edges_and_components():
    candidates = [_candidate(0, "ALPHA"), _candidate(1, "APPLE"), _candidate(2, "ZZZZ")]
    graph = build_compatibility_graph(candidates)
    assert graph["edges"]
    assert any(set(component) == {"c2"} for component in graph["components"])


def test_connected_subsets_include_topic_and_source_variety():
    answers = ["ALPHA", "APPLE", "PEARL", "PLANE", "LATER", "RATED", "TRADE", "DEALT", "TREAD"]
    candidates = [_candidate(i, answer, ("sports", "entertainment", "current_affairs")[i % 3]) for i, answer in enumerate(answers)]
    subsets = rank_connected_subsets(candidates, required=8, limit=4)
    assert subsets
    assert len(subsets[0]) == 8
    assert len({candidate.topic for candidate in subsets[0]}) >= 2


def test_crossword_pool_limits_source_repetition_when_alternatives_exist():
    candidates = [_candidate(i, answer, source="shared" if i < 4 else f"source{i}") for i, answer in enumerate(["ALPHA", "APPLE", "PEARL", "PLANE", "LATER", "RATED", "TRADE", "DEALT", "TREAD", "ALERT"])]
    selector = CandidateSelector()
    pool = selector.crossword_pool(candidates, 8)
    counts = {source: sum(candidate.source_id == source for candidate in pool) for source in {candidate.source_id for candidate in pool}}
    assert counts["shared"] <= 2



def test_candidate_selector_prefers_compact_answers_when_quality_is_equal():
    candidates = [
        _candidate(0, "FANO", topic="sports", score=.8),
        _candidate(1, "RONRIVERA", topic="sports", score=.8),
    ]
    scored = CandidateSelector().score(candidates, CreatorPolicy(minimum_familiarity=.4))
    by_answer = {item.answer: item for item in scored}
    assert by_answer["FANO"].selection_score > by_answer["RONRIVERA"].selection_score


def test_candidate_selector_does_not_treat_unverified_headline_access_as_false_or_true():
    candidate = _candidate(99, "FANO", topic="sports", score=.8)
    # The dataclass default is None until the clue verifier returns a verdict.
    assert candidate.headline_answerable is None
    selector = CandidateSelector()
    selector.score([candidate], CreatorPolicy(minimum_familiarity=.4))
    assert candidate.accessibility == {}
    assert selector.last_report["headline_answerability_unknown_count"] == 1
    assert selector.last_report["candidate_accessible_counts"] == {
        "sports_fan": 0, "entertainment_fan": 0, "current_affairs_fan": 0,
    }


def test_candidate_selector_builds_persona_access_after_headline_verdict():
    candidate = _candidate(100, "FANO", topic="sports", score=.8)
    candidate.headline_answerable = False
    selector = CandidateSelector()
    selector.score([candidate], CreatorPolicy(minimum_familiarity=.4))
    assert candidate.accessibility == {
        "sports_fan": "full_article",
        "entertainment_fan": "unavailable_full_text",
        "current_affairs_fan": "unavailable_full_text",
    }
    assert selector.last_report["candidate_accessible_counts"] == {
        "sports_fan": 1, "entertainment_fan": 0, "current_affairs_fan": 0,
    }
