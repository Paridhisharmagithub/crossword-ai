from __future__ import annotations

from crossword_agent.crossword.backtracking import CrosswordBuilder
from crossword_agent.crossword.validator import extract_slots, is_connected, validate_grid
from crossword_agent.models.schemas import WordCandidate


def candidates_from_sample(payload):
    result = []
    for index, word in enumerate(payload["words"]):
        source = word["source"]
        result.append(
            WordCandidate(
                candidate_id=f"news_{index}_{word['answer']}",
                answer=word["answer"],
                topic=word["topic"],
                clue=word["clue"],
                source_id=f"news_{index}",
                source_title=source["title"],
                source_url=source["url"],
                published_date=source["published_date"],
                evidence_quote=word["clue"],
                fact=word["clue"],
                recognizability=0.8,
                headline_supported=True,
                verification_passed=True,
                selection_score=1.0,
            )
        )
    return result


def test_supplied_sample_grid_has_eight_connected_entries(sample_payload):
    grid = sample_payload["grid"]
    expected = {item["answer"] for item in sample_payload["words"]}
    assert len(extract_slots(grid)) == 8
    assert is_connected(grid)
    assert validate_grid(grid, expected) == []


def test_backtracking_builder_can_construct_eight_word_grid(sample_payload):
    candidates = candidates_from_sample(sample_payload)
    builder = CrosswordBuilder(size=9, required_words=8, beam_width=1000, max_nodes=80000)
    grid, placements, selected = builder.build(candidates)
    assert len(grid) == 9
    assert all(len(row) == 9 for row in grid)
    assert len(placements) == 8
    assert len(selected) == 8
    assert validate_grid(grid, {item.answer for item in selected}) == []


def test_grid_validator_rejects_disconnected_cells():
    grid = [
        "ABC######",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "######DEF",
    ]
    errors = validate_grid(grid, {"ABC", "DEF"}, required_words=2)
    assert any("connected" in error.lower() for error in errors)


def test_round_four_candidate_pool_finds_exact_eight_word_crossword():
    answers = ["SHAH", "LINDVIK", "HASINA", "GAMBHIR", "IKKIS", "LINDBLAD", "PREVC", "CARDINALS", "MELBOURNE", "CES", "OSSENFORT"]
    candidates = [
        WordCandidate(f"round4_{answer}", answer, "other", f"A clue about {answer}", f"source_{i}", "Source", f"https://example.test/{i}", "2026-12-29", answer, verification_passed=True, selection_score=1 - i * .02)
        for i, answer in enumerate(answers)
    ]
    builder = CrosswordBuilder(size=9, required_words=8, beam_width=2500, max_nodes=240000)
    grid, placements, selected = builder.build(candidates)
    assert len(grid) == 9 and all(len(row) == 9 for row in grid)
    assert len(placements) == len(selected) == 8
    assert validate_grid(grid, {candidate.answer for candidate in selected}) == []
    assert builder.last_diagnostics["candidate_subsets_tried"]


def test_failed_grid_search_records_compatibility_and_placement_diagnostics():
    candidates = [
        WordCandidate("a", "AAAA", "sports", "A clue", "s1", "S1", "https://x.test/1", "2026-12-29", "AAAA", verification_passed=True, selection_score=.8),
        WordCandidate("b", "BBBB", "entertainment", "A clue", "s2", "S2", "https://x.test/2", "2026-12-29", "BBBB", verification_passed=True, selection_score=.7),
    ]
    builder = CrosswordBuilder(size=9, required_words=2, beam_width=16, max_nodes=100)
    try:
        builder.build(candidates)
    except Exception:
        pass
    else:
        raise AssertionError("Disconnected words should not form a crossword")
    assert "compatibility_graph" in builder.last_diagnostics
    assert builder.last_diagnostics["compatibility_graph"]["connected_components"]
