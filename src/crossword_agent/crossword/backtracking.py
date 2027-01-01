from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from typing import Iterable

from ..models.schemas import Placement, WordCandidate
from .validator import extract_slots, validate_grid
from ..creator.compatibility import build_compatibility_graph, rank_connected_subsets


class GridConstructionError(RuntimeError):
    pass


@dataclass(slots=True)
class SearchState:
    board: tuple[tuple[str, ...], ...]
    placements: tuple[Placement, ...]
    used: frozenset[str]
    score: float


class CrosswordBuilder:
    """Beam-assisted backtracking crossword constructor for a fixed 9x9 grid."""

    def __init__(self, size: int = 9, required_words: int = 8, beam_width: int = 2500, max_nodes: int = 240000, crossing_preference: float = 0.65, subset_limit: int = 24):
        self.size = size
        self.required_words = required_words
        self.beam_width = beam_width
        self.max_nodes = max_nodes
        self.crossing_preference = crossing_preference
        self.nodes_visited = 0
        self.subset_limit = max(1, subset_limit)
        self.last_diagnostics: dict = {}
        self.rejection_reasons: Counter[str] = Counter()
        self.current_search_limit = self.max_nodes
        self.anchor_placements: list[dict] = []

    def build(self, candidates: list[WordCandidate]) -> tuple[list[str], list[Placement], list[WordCandidate]]:
        eligible = [c for c in candidates if 3 <= len(c.answer) <= self.size and c.answer.isalpha() and c.answer.isupper()]
        unique: list[WordCandidate] = []
        seen: set[str] = set()
        for candidate in sorted(eligible, key=lambda item: item.selection_score, reverse=True):
            if candidate.answer not in seen:
                seen.add(candidate.answer)
                unique.append(candidate)
        if len(unique) < self.required_words:
            self.last_diagnostics = {
                "candidate_pool": [{"candidate_id": c.candidate_id, "answer": c.answer, "length": len(c.answer), "score": c.selection_score} for c in unique],
                "candidate_subsets_tried": [], "anchor_placements": [], "search_nodes_explored": 0,
                "placement_rejections": {}, "beam_width": self.beam_width, "search_node_limit": self.max_nodes,
                "errors": [f"Need {self.required_words} unique candidates; received {len(unique)}."],
            }
            raise GridConstructionError(f"Need at least {self.required_words} unique candidates; received {len(unique)}.")

        graph = build_compatibility_graph(unique)
        subsets = rank_connected_subsets(unique, self.required_words, self.subset_limit)
        if not subsets:
            subsets = [unique[:self.required_words]]
        self.nodes_visited = 0
        self.rejection_reasons.clear()
        self.anchor_placements = []
        tried_subsets = [[candidate.candidate_id for candidate in unique]]
        anchor_count = 0
        # Search the complete pool first so the builder can select any eight-word
        # combination. Compatibility-ranked subsets then provide a focused fallback.
        full_pool_budget = max(1, int(self.max_nodes * .5))
        self.current_search_limit = full_pool_budget
        anchor_count += 2 * sum((self.size - len(c.answer) + 1) ** 2 for c in unique)
        result = self._search_pool(unique)
        if result:
            grid, placements = result
            errors = validate_grid(grid, {p.answer for p in placements}, self.required_words)
            if not errors:
                selected_map = {c.candidate_id: c for c in unique}
                selected = [selected_map[p.candidate_id] for p in placements]
                self.last_diagnostics = self._diagnostics(unique, graph, tried_subsets, anchor_count, errors=[], include_anchors=False)
                return grid, list(placements), selected
        remaining_budget = self.max_nodes - self.nodes_visited
        subset_budget = max(1000, remaining_budget // max(1, len(subsets)))
        for subset in subsets:
            if self.nodes_visited >= self.max_nodes:
                break
            start_nodes = self.nodes_visited
            self.current_search_limit = min(self.max_nodes, start_nodes + subset_budget)
            anchor_count += 2 * sum((self.size - len(c.answer) + 1) ** 2 for c in subset)
            tried_subsets.append([candidate.candidate_id for candidate in subset])
            result = self._search_pool(subset)
            if result is None and self.nodes_visited < self.current_search_limit:
                result = self._legacy_anchored_search(subset)
            if result:
                grid, placements = result
                errors = validate_grid(grid, {p.answer for p in placements}, self.required_words)
                if not errors:
                    selected_map = {c.candidate_id: c for c in subset}
                    selected = [selected_map[p.candidate_id] for p in placements]
                    self.last_diagnostics = self._diagnostics(unique, graph, tried_subsets, anchor_count, errors=[], include_anchors=False)
                    return grid, list(placements), selected
        self.last_diagnostics = self._diagnostics(unique, graph, tried_subsets, anchor_count, errors=["No searched subset produced a valid exact grid."], include_anchors=True)
        raise GridConstructionError(
            f"Could not place {self.required_words} connected words in a {self.size}x{self.size} grid. "
            f"Tried {len(tried_subsets)} compatibility-ranked subsets, explored {self.nodes_visited} placements, "
            f"and observed rejections {dict(self.rejection_reasons)}. See grid_diagnostics.json."
        )

    def _diagnostics(self, candidates, graph, subsets, anchors, errors, include_anchors):
        return {
            "candidate_pool": [{"candidate_id": c.candidate_id, "answer": c.answer, "length": len(c.answer), "score": c.selection_score, "topic": c.topic, "source_id": c.source_id} for c in candidates],
            "compatibility_graph": {"nodes": graph["nodes"], "edges": graph["edges"], "connected_components": graph["components"]},
            "candidate_subsets_tried": subsets,
            "anchor_placements_considered": anchors,
            "anchor_placements": self.anchor_placements if include_anchors else [],
            "search_nodes_explored": self.nodes_visited,
            "placement_rejections": dict(self.rejection_reasons),
            "beam_width": self.beam_width,
            "search_node_limit": self.max_nodes,
            "errors": errors,
        }

    def _empty_board(self) -> tuple[tuple[str, ...], ...]:
        return tuple(tuple("#" for _ in range(self.size)) for _ in range(self.size))

    def _search_pool(self, candidates: list[WordCandidate]) -> tuple[list[str], tuple[Placement, ...]] | None:
        # Seed both orientations and several edge/centre anchors. Real 9x9 crosswords
        # can legitimately start near an edge; centre-only anchors miss valid layouts.
        anchors = candidates
        beam: list[SearchState] = []
        for candidate in anchors:
            length = len(candidate.answer)
            across_positions = {(row, col) for row in range(self.size) for col in range(self.size - length + 1)}
            down_positions = {(row, col) for row in range(self.size - length + 1) for col in range(self.size)}
            for direction, positions in (("across", across_positions), ("down", down_positions)):
                for row, col in positions:
                    board = self._place_on_empty(candidate.answer, row, col, direction)
                    self.anchor_placements.append({"candidate_id": candidate.candidate_id, "direction": direction, "row": row, "col": col})
                    placement = Placement(candidate.candidate_id, direction, row, col, candidate.answer, 0)
                    beam.append(SearchState(board, (placement,), frozenset({candidate.candidate_id}), self._score(board, (placement,), candidates)))
                    self.nodes_visited += 1
        beam = self._dedupe_and_trim(beam)

        for _depth in range(1, self.required_words):
            expanded: list[SearchState] = []
            for state in beam:
                if self.nodes_visited >= self.current_search_limit:
                    break
                remaining = [c for c in candidates if c.candidate_id not in state.used]
                choices = [(candidate, self._candidate_placements(state, candidate)) for candidate in remaining]
                choices = [choice for choice in choices if choice[1]]
                choices.sort(key=lambda choice: (len(choice[1]), -choice[0].selection_score))
                for candidate, options in choices:
                    for new_board, placement in options:
                        self.nodes_visited += 1
                        new_placements = state.placements + (placement,)
                        new_state = SearchState(
                            board=new_board,
                            placements=new_placements,
                            used=state.used | {candidate.candidate_id},
                            score=self._score(new_board, new_placements, candidates),
                        )
                        if len(new_placements) == self.required_words:
                            grid = ["".join(row) for row in new_board]
                            errors = validate_grid(grid, {p.answer for p in new_placements}, self.required_words)
                            if not errors:
                                return grid, new_placements
                        else:
                            expanded.append(new_state)
                        if self.nodes_visited >= self.current_search_limit:
                            break
                    if self.nodes_visited >= self.current_search_limit:
                        break
            if not expanded:
                break
            beam = self._dedupe_and_trim(expanded)
        return None

    def _legacy_anchored_search(self, candidates: list[WordCandidate]):
        """Diverse fallback using edge, centre and corner anchors plus ranked crossings."""
        beam: list[SearchState] = []
        for candidate in candidates:
            length = len(candidate.answer)
            centered = (self.size - length) // 2
            across_positions = {
                (self.size // 2, centered), (0, 0), (self.size - 1, 0),
                (0, self.size - length), (self.size - 1, self.size - length),
                (self.size // 2, 0), (self.size // 2, self.size - length),
            }
            down_positions = {
                (centered, self.size // 2), (0, 0), (0, self.size - 1),
                (self.size - length, 0), (self.size - length, self.size - 1),
                (0, self.size // 2), (self.size - length, self.size // 2),
            }
            for direction, positions in (("across", across_positions), ("down", down_positions)):
                for row, col in positions:
                    board = self._place_on_empty(candidate.answer, row, col, direction)
                    placement = Placement(candidate.candidate_id, direction, row, col, candidate.answer, 0)
                    beam.append(SearchState(board, (placement,), frozenset({candidate.candidate_id}), self._score(board, (placement,), candidates)))
                    self.nodes_visited += 1
        beam = self._dedupe_and_trim(beam)
        for _depth in range(1, self.required_words):
            expanded = []
            for state in beam:
                if self.nodes_visited >= self.current_search_limit:
                    break
                remaining = [candidate for candidate in candidates if candidate.candidate_id not in state.used]
                for candidate in remaining:
                    for new_board, placement in self._candidate_placements(state, candidate):
                        self.nodes_visited += 1
                        placements = state.placements + (placement,)
                        new_state = SearchState(new_board, placements, state.used | {candidate.candidate_id}, self._score(new_board, placements, candidates))
                        if len(placements) == self.required_words:
                            grid = ["".join(row) for row in new_board]
                            if not validate_grid(grid, {item.answer for item in placements}, self.required_words):
                                return grid, placements
                        else:
                            expanded.append(new_state)
                        if self.nodes_visited >= self.current_search_limit:
                            break
                    if self.nodes_visited >= self.current_search_limit:
                        break
            if not expanded:
                break
            beam = self._dedupe_and_trim(expanded)
        return None

    def _place_on_empty(self, answer: str, row: int, col: int, direction: str) -> tuple[tuple[str, ...], ...]:
        board = [list(line) for line in self._empty_board()]
        for index, letter in enumerate(answer):
            r = row + (index if direction == "down" else 0)
            c = col + (index if direction == "across" else 0)
            board[r][c] = letter
        return tuple(tuple(line) for line in board)

    def _candidate_placements(self, state: SearchState, candidate: WordCandidate) -> list[tuple[tuple[tuple[str, ...], ...], Placement]]:
        options: dict[tuple[str, int, int], tuple[tuple[tuple[str, ...], ...], Placement]] = {}
        for existing in state.placements:
            new_direction = "down" if existing.direction == "across" else "across"
            for old_index, old_letter in enumerate(existing.answer):
                for new_index, new_letter in enumerate(candidate.answer):
                    if old_letter != new_letter:
                        continue
                    if existing.direction == "across":
                        row = existing.row - new_index
                        col = existing.col + old_index
                    else:
                        row = existing.row + old_index
                        col = existing.col - new_index
                    key = (new_direction, row, col)
                    if key in options:
                        continue
                    placement = self._try_place(state.board, state.placements, candidate, new_direction, row, col)
                    if placement is not None:
                        new_board, new_word = placement
                        options[key] = (new_board, new_word)
        ranked = list(options.values())
        ranked.sort(
            key=lambda item: (
                item[1].intersections * (3.0 + self.crossing_preference * 2.0)
                + candidate.selection_score
                - self._bounding_area(item[0]) * 0.012
                - self._center_penalty(item[0]) * 0.08
            ),
            reverse=True,
        )
        return ranked

    def _try_place(
        self,
        board: tuple[tuple[str, ...], ...],
        placements: tuple[Placement, ...],
        candidate: WordCandidate,
        direction: str,
        row: int,
        col: int,
    ) -> tuple[tuple[tuple[str, ...], ...], Placement] | None:
        length = len(candidate.answer)
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        end_row, end_col = row + dr * (length - 1), col + dc * (length - 1)
        if row < 0 or col < 0 or end_row >= self.size or end_col >= self.size:
            self.rejection_reasons["out_of_bounds"] += 1
            return None

        # Do not join a new word to an existing run at either end.
        before = (row - dr, col - dc)
        after = (end_row + dr, end_col + dc)
        if self._at(board, *before) != "#" or self._at(board, *after) != "#":
            self.rejection_reasons["adjacent_word_boundary"] += 1
            return None

        intersections = 0
        new_board = [list(line) for line in board]
        for index, letter in enumerate(candidate.answer):
            r, c = row + dr * index, col + dc * index
            existing_letter = board[r][c]
            if existing_letter != "#":
                if existing_letter != letter:
                    self.rejection_reasons["crossing_letter_conflict"] += 1
                    return None
                # An overlap must cross an existing word, never run alongside it.
                crossing = any(
                    p.direction != direction
                    and self._placement_contains(p, r, c)
                    for p in placements
                )
                if not crossing:
                    self.rejection_reasons["parallel_overlap"] += 1
                    return None
                intersections += 1
            else:
                # Side-adjacency would create an unintended parallel entry.
                if direction == "across":
                    if self._at(board, r - 1, c) != "#" or self._at(board, r + 1, c) != "#":
                        self.rejection_reasons["side_adjacency"] += 1
                        return None
                else:
                    if self._at(board, r, c - 1) != "#" or self._at(board, r, c + 1) != "#":
                        self.rejection_reasons["side_adjacency"] += 1
                        return None
                new_board[r][c] = letter

        if intersections == 0:
            self.rejection_reasons["no_intersection"] += 1
            return None
        placed = tuple(tuple(line) for line in new_board)
        placement = Placement(candidate.candidate_id, direction, row, col, candidate.answer, intersections)
        return placed, placement

    @staticmethod
    def _placement_contains(placement: Placement, row: int, col: int) -> bool:
        if placement.direction == "across":
            return row == placement.row and placement.col <= col < placement.col + len(placement.answer)
        return col == placement.col and placement.row <= row < placement.row + len(placement.answer)

    def _at(self, board: tuple[tuple[str, ...], ...], row: int, col: int) -> str:
        if 0 <= row < self.size and 0 <= col < self.size:
            return board[row][col]
        return "#"

    def _score(self, board: tuple[tuple[str, ...], ...], placements: tuple[Placement, ...], candidates: list[WordCandidate]) -> float:
        intersections = sum(p.intersections for p in placements)
        candidate_scores = {c.candidate_id: c.selection_score for c in candidates}
        quality = sum(candidate_scores.get(p.candidate_id, 0.0) for p in placements)
        return intersections * (3.0 + self.crossing_preference * 2.0) + quality - self._bounding_area(board) * 0.015 - self._center_penalty(board) * 0.1

    def _bounding_area(self, board: tuple[tuple[str, ...], ...]) -> int:
        cells = [(r, c) for r in range(self.size) for c in range(self.size) if board[r][c] != "#"]
        if not cells:
            return 0
        rows, cols = [p[0] for p in cells], [p[1] for p in cells]
        return (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)

    def _center_penalty(self, board: tuple[tuple[str, ...], ...]) -> float:
        cells = [(r, c) for r in range(self.size) for c in range(self.size) if board[r][c] != "#"]
        if not cells:
            return 0.0
        center_r = sum(r for r, _ in cells) / len(cells)
        center_c = sum(c for _, c in cells) / len(cells)
        middle = (self.size - 1) / 2
        return abs(center_r - middle) + abs(center_c - middle)

    def _dedupe_and_trim(self, states: Iterable[SearchState]) -> list[SearchState]:
        best: dict[tuple[tuple[str, ...], tuple[str, ...]], SearchState] = {}
        for state in states:
            board_key = tuple("".join(row) for row in state.board)
            key = (board_key, tuple(sorted(state.used)))
            old = best.get(key)
            if old is None or state.score > old.score:
                best[key] = state
        ranked = sorted(best.values(), key=lambda state: state.score, reverse=True)
        return ranked[: self.beam_width]


def placements_to_records(grid: list[str], candidates: list[WordCandidate]):
    from ..models.schemas import WordRecord

    candidate_by_answer = {candidate.answer: candidate for candidate in candidates}
    records: list[WordRecord] = []
    for slot in extract_slots(grid):
        candidate = candidate_by_answer[slot.answer]
        records.append(
            WordRecord(
                id=slot.word_id,
                direction=slot.direction,
                row=slot.row,
                col=slot.col,
                answer=slot.answer,
                clue=candidate.clue,
                topic=candidate.topic,
                source={
                    "title": candidate.source_title,
                    "url": candidate.source_url,
                    "published_date": candidate.published_date,
                },
                candidate_id=candidate.candidate_id,
                headline_supported=candidate.headline_supported,
            )
        )
    return records
