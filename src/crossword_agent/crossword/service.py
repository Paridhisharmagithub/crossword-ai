from __future__ import annotations

from ..models.schemas import CreatorPolicy, WordCandidate
from .backtracking import CrosswordBuilder, placements_to_records


class CrosswordService:
    def __init__(self, size: int = 9, required_words: int = 8, beam_width: int = 2500, max_nodes: int = 240000, subset_limit: int = 24):
        self.builder = CrosswordBuilder(size, required_words, beam_width, max_nodes, subset_limit=subset_limit)
        self.last_diagnostics: dict = {}

    def construct(self, candidates: list[WordCandidate], policy: CreatorPolicy):
        # The policy influences the search's preference for intersections, not the hard rules.
        self.builder.crossing_preference = policy.crossing_preference
        try:
            grid, placements, selected = self.builder.build(candidates)
        except Exception:
            self.last_diagnostics = self.builder.last_diagnostics
            raise
        self.last_diagnostics = self.builder.last_diagnostics
        records = placements_to_records(grid, selected)
        by_id = {candidate.candidate_id: candidate for candidate in selected}
        for word in records:
            candidate = by_id[word.candidate_id]
            word.headline_answerable = candidate.headline_answerable
            word.headline_supported = candidate.headline_answerable
            word.accessibility = dict(candidate.accessibility)
        return grid, records, selected
