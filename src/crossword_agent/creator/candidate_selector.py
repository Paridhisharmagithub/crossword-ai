from __future__ import annotations

from ..models.schemas import CreatorPolicy, WordCandidate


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
        self.last_report = {
            "input_candidates": len(candidates),
            "unverified_rejected": unverified_rejected,
            "below_familiarity_threshold": familiarity_rejected,
            "duplicate_answers_rejected": duplicate_rejected,
            "selected_unique_candidates": len(unique),
            "minimum_familiarity_threshold": policy.minimum_familiarity,
        }
        return unique
