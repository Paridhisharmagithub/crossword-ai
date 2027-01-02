from __future__ import annotations

from ..models.schemas import CreatorPolicy, WordCandidate
from .accessibility import accessible_persona_count, persona_accessibility
from .compatibility import build_compatibility_graph, rank_connected_subsets


class CandidateSelector:
    def __init__(self):
        self.last_report: dict = {}

    def score(self, candidates: list[WordCandidate], policy: CreatorPolicy) -> list[WordCandidate]:
        output: list[WordCandidate] = []
        unverified_rejected = 0
        familiarity_rejected = 0
        for candidate in candidates:
            if candidate.headline_answerable is None:
                # Candidate extraction/source verification happens before clue
                # generation. Headline accessibility is unknown at this point,
                # not false; do not bias the candidate pool using a guessed matrix.
                candidate.accessibility = {}
                candidate.headline_supported = False
                access_bonus = 0.0
                headline_bonus = 0.0
            else:
                candidate.accessibility = persona_accessibility(candidate.topic, candidate.headline_answerable)
                candidate.headline_supported = bool(candidate.headline_answerable)
                access_bonus = 0.055 * accessible_persona_count(candidate.accessibility)
                headline_bonus = (
                    0.14 * policy.headline_support_preference
                    if candidate.headline_answerable else -0.04
                )
            if not candidate.verification_passed:
                unverified_rejected += 1
                continue
            if candidate.recognizability < policy.minimum_familiarity:
                familiarity_rejected += 1
                continue
            topic_weight = policy.category_weights.get(candidate.topic, 0.65)
            answer_length = len(candidate.answer)
            if 4 <= answer_length <= 7:
                length_bonus = 0.18
            elif answer_length == 3:
                length_bonus = 0.02
            else:
                # Long 8-9 letter entries are valid, but harder to fit into a
                # compact 9x9 grid. Prefer them only when their evidence/quality
                # is materially stronger than shorter alternatives.
                length_bonus = -0.06
            uniqueness_bonus = 0.05 if answer_length not in (3, 9) else 0.0
            candidate.selection_score = (
                candidate.recognizability * 0.48
                + topic_weight * 0.25
                + headline_bonus
                + access_bonus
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
        from collections import Counter
        answer_length_counts = Counter(str(len(item.answer)) for item in unique)
        headline_known = sum(item.headline_answerable is not None for item in unique)
        self.last_report = {
            "input_candidates": len(candidates),
            "unverified_rejected": unverified_rejected,
            "below_familiarity_threshold": familiarity_rejected,
            "duplicate_answers_rejected": duplicate_rejected,
            "selected_unique_candidates": len(unique),
            "minimum_familiarity_threshold": policy.minimum_familiarity,
            "compatibility_edges": len(graph["edges"]),
            "compatibility_components": graph["components"],
            "candidate_topic_counts": {topic: sum(item.topic == topic for item in unique) for topic in ("sports", "entertainment", "current_affairs", "other")},
            "answer_length_counts": dict(sorted(answer_length_counts.items(), key=lambda item: int(item[0]))),
            "answers_8_to_9_letters": sum(count for length, count in answer_length_counts.items() if int(length) >= 8),
            "headline_answerability_verified_count": headline_known,
            "headline_answerability_unknown_count": len(unique) - headline_known,
            "candidate_accessible_counts": {
                persona_id: sum(
                    item.accessibility.get(persona_id) in {"headline", "full_article"}
                    for item in unique
                )
                for persona_id in ("sports_fan", "entertainment_fan", "current_affairs_fan")
            },
        }
        return unique

    def crossword_pool(self, candidates: list[WordCandidate], limit: int = 30) -> list[WordCandidate]:
        limit = min(limit, len(candidates))
        subsets = rank_connected_subsets(candidates, required=8, limit=max(24, limit * 2))
        frequency: dict[str, int] = {}
        for subset in subsets:
            for candidate in subset:
                frequency[candidate.candidate_id] = frequency.get(candidate.candidate_id, 0) + 1
        selected: list[WordCandidate] = []
        per_source: dict[str, int] = {}
        topic_counts: dict[str, int] = {}
        max_frequency = max(frequency.values(), default=1) or 1
        remaining = list(candidates)
        while remaining and len(selected) < limit:
            diverse_sources = [item for item in remaining if per_source.get(item.source_id, 0) < 2]
            pool = diverse_sources or remaining
            def pool_score(candidate):
                source_repeat = max(0, per_source.get(candidate.source_id, 0) - 1)
                topic_repeat = topic_counts.get(candidate.topic, 0)
                return (
                    candidate.selection_score
                    + .20 * frequency.get(candidate.candidate_id, 0) / max_frequency
                    - .08 * topic_repeat
                    - .16 * source_repeat
                )

            candidate = max(pool, key=pool_score)
            remaining.remove(candidate)
            selected.append(candidate)
            per_source[candidate.source_id] = per_source.get(candidate.source_id, 0) + 1
            topic_counts[candidate.topic] = topic_counts.get(candidate.topic, 0) + 1
        self.last_report["crossword_pool"] = {
            "limit": limit,
            "selected": len(selected),
            "connected_subsets_considered": len(subsets),
            "top_subset": [candidate.candidate_id for candidate in subsets[0]] if subsets else [],
            "source_counts": per_source,
            "topic_counts": topic_counts,
            "answer_length_counts": {
                str(length): sum(len(item.answer) == length for item in selected)
                for length in sorted({len(item.answer) for item in selected})
            },
        }
        return selected
