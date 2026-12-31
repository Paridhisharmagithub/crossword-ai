from __future__ import annotations

from copy import deepcopy

from ..models.schemas import CreatorPolicy, PlayResult, PlayerPersona, WordRecord
from ..utils import clamp
from .features import build_learning_features


class PolicyUpdater:
    """Deterministic, bounded feedback controller. It does not edit code or player prompts."""

    def __init__(self, learning_rate: float = 0.06, low: float = 0.2, high: float = 1.5):
        self.learning_rate = learning_rate
        self.low = low
        self.high = high

    def update(
        self,
        policy: CreatorPolicy,
        words: list[WordRecord],
        plays: list[PlayResult],
        personas: list[PlayerPersona],
        round_number: int,
    ) -> tuple[CreatorPolicy, dict]:
        before = deepcopy(policy.to_dict())
        updated = deepcopy(policy)
        scores = {play.persona: play.words_solved for play in plays}
        midpoint = 5.5
        preferred_topics = {persona.persona_id: persona.preferred_topic for persona in personas}
        errors = {persona_id: (midpoint - scores.get(persona_id, 0)) / midpoint for persona_id in preferred_topics}

        # A persona below target increases the creator's preference for its strongest news category;
        # a persona above target reduces that category's weight.
        for persona_id, topic in preferred_topics.items():
            current = updated.category_weights.get(topic, 1.0)
            updated.category_weights[topic] = clamp(current + self.learning_rate * errors[persona_id], self.low, self.high)

        # Normalize category weights around 1.0 to prevent the total scale from drifting.
        topic_values = [updated.category_weights.get(topic, 1.0) for topic in preferred_topics.values()]
        mean_weight = sum(topic_values) / len(topic_values)
        if mean_weight > 0:
            for topic in preferred_topics.values():
                updated.category_weights[topic] = clamp(updated.category_weights.get(topic, 1.0) / mean_weight, self.low, self.high)

        # Word-level outcomes show which topic clues were repeatedly missed or universally solved.
        features = build_learning_features(words, plays)
        for topic, topic_signal in features["topic_signals"].items():
            observed_solve_rate = topic_signal["mean_solved_by_personas"]
            # Target roughly 65% persona-level solve rate per word; higher directness helps when missed.
            old = updated.clue_directness.get(topic, 0.68)
            updated.clue_directness[topic] = clamp(old + self.learning_rate * (0.65 - observed_solve_rate), self.low, 1.0)

        average_score = sum(scores.values()) / max(1, len(scores))
        if average_score < 5:
            updated.minimum_familiarity = clamp(updated.minimum_familiarity + self.learning_rate * 0.65, 0.2, 0.9)
            updated.crossing_preference = clamp(updated.crossing_preference + self.learning_rate * 0.5, 0.2, 1.0)
        elif average_score > 6:
            updated.minimum_familiarity = clamp(updated.minimum_familiarity - self.learning_rate * 0.45, 0.2, 0.9)
            updated.crossing_preference = clamp(updated.crossing_preference - self.learning_rate * 0.3, 0.2, 1.0)

        # Measure whether headline-supported facts help non-preferred-topic players.
        # A word they never reached before giving up counts as unsolved, which preserves
        # the actual game outcome rather than dropping difficult late clues from the sample.
        headline_groups = {
            "headline_supported": {"observations": 0, "solved": 0},
            "not_headline_supported": {"observations": 0, "solved": 0},
        }
        for play in plays:
            preferred = preferred_topics.get(play.persona, "other")
            attempts_by_word = {}
            for attempt in play.attempts:
                attempts_by_word.setdefault(attempt.word, []).append(attempt)
            for word in words:
                if word.topic == preferred:
                    continue
                group_name = "headline_supported" if word.headline_supported else "not_headline_supported"
                headline_groups[group_name]["observations"] += 1
                solved = any(item.correct for item in attempts_by_word.get(word.id, []))
                headline_groups[group_name]["solved"] += int(solved)

        for group in headline_groups.values():
            group["solve_rate"] = round(group["solved"] / group["observations"], 3) if group["observations"] else None

        supported = headline_groups["headline_supported"]
        unsupported = headline_groups["not_headline_supported"]
        if supported["observations"] and unsupported["observations"]:
            headline_signal = supported["solve_rate"] - unsupported["solve_rate"]
            updated.headline_support_preference = clamp(
                updated.headline_support_preference + self.learning_rate * headline_signal,
                0.0,
                1.0,
            )
        elif supported["observations"]:
            headline_signal = supported["solve_rate"] - 0.55
            updated.headline_support_preference = clamp(
                updated.headline_support_preference + self.learning_rate * headline_signal * 0.5,
                0.0,
                1.0,
            )
        elif unsupported["observations"]:
            headline_signal = 0.55 - unsupported["solve_rate"]
            updated.headline_support_preference = clamp(
                updated.headline_support_preference + self.learning_rate * headline_signal * 0.5,
                0.0,
                1.0,
            )

        updated.version += 1
        updated.last_updated_round = round_number
        change_summary = self._summarize_changes(before, updated.to_dict())
        report = {
            "round": round_number,
            "scores": scores,
            "average_words_solved": round(average_score, 3),
            "target_range": [5, 6],
            "features": features,
            "headline_support_signals": headline_groups,
            "policy_before": before,
            "policy_after": updated.to_dict(),
            "changes": change_summary,
            "learning_method": "bounded deterministic feedback controller",
        }
        return updated, report

    @staticmethod
    def _summarize_changes(before: dict, after: dict) -> list[str]:
        changes: list[str] = []
        for topic, value in after["category_weights"].items():
            old = before["category_weights"].get(topic, 1.0)
            if abs(value - old) >= 0.005:
                direction = "increased" if value > old else "decreased"
                changes.append(f"{topic} candidate weight {direction} ({old:.3f} -> {value:.3f}).")
        for topic, value in after["clue_directness"].items():
            old = before["clue_directness"].get(topic, 0.68)
            if abs(value - old) >= 0.005:
                direction = "made clues more direct" if value > old else "made clues less direct"
                changes.append(f"{topic}: {direction} ({old:.3f} -> {value:.3f}).")
        for key, label in (("minimum_familiarity", "minimum answer familiarity"), ("headline_support_preference", "headline-support preference"), ("crossing_preference", "crossing preference")):
            old, new = before.get(key, 0), after.get(key, 0)
            if abs(new - old) >= 0.005:
                direction = "increased" if new > old else "decreased"
                changes.append(f"{label} {direction} ({old:.3f} -> {new:.3f}).")
        return changes or ["No policy parameter changed materially; performance was within the controller's stability band."]
