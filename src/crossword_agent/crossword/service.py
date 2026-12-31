from __future__ import annotations

from ..models.schemas import CreatorPolicy, WordCandidate
from .backtracking import CrosswordBuilder, placements_to_records


class CrosswordService:
    def __init__(self, size: int = 9, required_words: int = 8, beam_width: int = 1000, max_nodes: int = 80000):
        self.builder = CrosswordBuilder(size, required_words, beam_width, max_nodes)

    def construct(self, candidates: list[WordCandidate], policy: CreatorPolicy):
        # The policy influences the search's preference for intersections, not the hard rules.
        self.builder.crossing_preference = policy.crossing_preference
        grid, placements, selected = self.builder.build(candidates)
        records = placements_to_records(grid, selected)
        return grid, records, selected
