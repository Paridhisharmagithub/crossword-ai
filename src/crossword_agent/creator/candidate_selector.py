from __future__ import annotations

from ..models.schemas import CreatorPolicy, WordCandidate
from .compatibility import build_compatibility_graph, rank_connected_subsets


class CandidateSelector:
    def __init__(self):
        self.last_report: dict = {}

    def score(self, candidates: list[WordCandidate], policy: CreatorPolicy) -> list[WordCandidate]:
        output: list[WordCandidate] = []
        unverified_rejected = 0
        familiarity_rejected = 0
        for candidate in candidates:
            if not candidate.verification_passed:
                unverified_rejected += 1
                continue
            if candidate.recognizability < policy.minimum_familiarity:
                familiarity_rejected += 1
                continue
            topic_weight = policy.category_weights.get(candidate.topic, 0.65)
            headline_bonus = 0.14 * policy.headline_support_preference if candidate.headline_supported else -0.04
            length_bonus = 0.10 if 4 <= len(candidate.answer) <= 7 else 0.0
            uniqueness_bonus = 0.05 if len(candidate.answer) not in (3, 9) else 0.0
            candidate.selection_score = (
                candidate.recognizability * 0.48
                + topic_weight * 0.25
                + headline_bonus
                + length_bonus
                + uniqueness_bonus
            )
            output.append(candidate)
        output.sort(key=lambda item: item.selection_score, reverse=True)
        # Remove duplicate answers even when they came from different sources.
        unique: list[WordCandidate] = []
        seen: set[str] = set()
        duplicate_rejected = 0
        for candidate in output:
            if candidate.answer in seen:
                duplicate_rejected += 1
                continue
            seen.add(candidate.answer)
            unique.append(candidate)
        graph = build_compatibility_graph(unique)
        degree = {candidate_id: sum(edge["weight"] for edge in graph["edges"] if candidate_id in {edge["left"], edge["right"]}) for candidate_id in graph["nodes"]}
        max_degree = max(degree.values(), default=1.0) or 1.0
        for candidate in unique:
            candidate.selection_score += .12 * degree[candidate.candidate_id] / max_degree
        unique.sort(key=lambda item: item.selection_score, reverse=True)
        self.last_report = {
            "input_candidates": len(candidates),
            "unverified_rejected": unverified_rejected,
            "below_familiarity_threshold": familiarity_rejected,
            "duplicate_answers_rejected": duplicate_rejected,
            "selected_unique_candidates": len(unique),
            "minimum_familiarity_threshold": policy.minimum_familiarity,
            "compatibility_edges": len(graph["edges"]),
            "compatibility_components": graph["components"],
        }
        return unique

    def crossword_pool(self, candidates: list[WordCandidate], limit: int = 30) -> list[WordCandidate]:
        limit = min(limit, len(candidates))
        subsets = rank_connected_subsets(candidates, required=8, limit=max(24, limit * 2))
        frequency: dict[str, int] = {}
        for subset in subsets:
            for candidate in subset:
                frequency[candidate.candidate_id] = frequency.get(candidate.candidate_id, 0) + 1
        ranked = sorted(candidates, key=lambda item: (frequency.get(item.candidate_id, 0), item.selection_score), reverse=True)
        selected: list[WordCandidate] = []
        per_source: dict[str, int] = {}
        deferred = []
        for candidate in ranked:
            if per_source.get(candidate.source_id, 0) >= 2:
                deferred.append(candidate)
                continue
            selected.append(candidate)
            per_source[candidate.source_id] = per_source.get(candidate.source_id, 0) + 1
            if len(selected) >= limit:
                break
        for candidate in deferred:
            if len(selected) >= limit:
                break
            selected.append(candidate)
        self.last_report["crossword_pool"] = {
            "limit": limit,
            "selected": len(selected),
            "connected_subsets_considered": len(subsets),
            "top_subset": [candidate.candidate_id for candidate in subsets[0]] if subsets else [],
            "source_counts": per_source,
        }
        return selected
