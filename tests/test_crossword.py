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
