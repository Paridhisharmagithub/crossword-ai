from __future__ import annotations

from copy import deepcopy

from ..models.schemas import CreatorPolicy, PlayResult, PlayerPersona, WordRecord
from ..creator.accessibility import persona_accessibility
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
        player_diagnostics: list[dict] | None = None,
        protocol_errors: list[str] | None = None,
    ) -> tuple[CreatorPolicy, dict]:
        if protocol_errors:
            raise ValueError("Cannot update creator policy from invalid player outcomes: " + "; ".join(protocol_errors))
        player_diagnostics = player_diagnostics or []
        diagnostic_by_persona = {item.get("persona"): item for item in player_diagnostics}
        before = deepcopy(policy.to_dict())
        updated = deepcopy(policy)
        scores = {play.persona: play.words_solved for play in plays}
        midpoint = 5.5
        preferred_topics = {persona.persona_id: persona.preferred_topic for persona in personas}
        errors = {persona_id: (midpoint - scores.get(persona_id, 0)) / midpoint for persona_id in preferred_topics}

        accessibility_counts = {}
        for persona in personas:
            accessibility_counts[persona.persona_id] = sum(
                word.accessibility.get(persona.persona_id,
                    persona_accessibility(word.topic, word.headline_answerable).get(persona.persona_id, "unavailable_full_text"))
                in {"headline", "full_article"}
                for word in words
            )

        # A persona below target increases the creator's preference for its strongest news category;
        # a persona above target reduces that category's weight.
        for persona_id, topic in preferred_topics.items():
            current = updated.category_weights.get(topic, 1.0)
            access_error = (midpoint - accessibility_counts[persona_id]) / midpoint
            combined_error = .65 * errors[persona_id] + .35 * access_error
            updated.category_weights[topic] = clamp(current + self.learning_rate * combined_error, self.low, self.high)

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

        per_word_solve_rates = {}
        for word in words:
            solved = sum(any(attempt.word == word.id and attempt.correct for attempt in play.attempts) for play in plays)
            per_word_solve_rates[word.id] = {
                "answer": word.answer,
                "topic": word.topic,
                "headline_answerable": word.headline_answerable,
                "accessibility": word.accessibility or persona_accessibility(word.topic, word.headline_answerable),
                "solved_by": solved,
                "solve_rate": round(solved / max(1, len(plays)), 3),
            }

        accessibility_outcomes = {
            "headline_answerable": {"observations": 0, "solved": 0},
            "full_article_dependent": {"observations": 0, "accessible_observations": 0, "solved": 0, "solved_when_accessible": 0},
        }
        for play in plays:
            by_word = {word.id: word for word in words}
            solved_ids = {attempt.word for attempt in play.attempts if attempt.correct}
            for word in words:
                if word.headline_answerable:
                    group = accessibility_outcomes["headline_answerable"]
                    group["observations"] += 1
                    group["solved"] += int(word.id in solved_ids)
                else:
                    group = accessibility_outcomes["full_article_dependent"]
                    group["observations"] += 1
                    access_mode = (word.accessibility or persona_accessibility(word.topic, False)).get(play.persona, "unavailable_full_text")
                    accessible = access_mode == "full_article"
                    group["accessible_observations"] += int(accessible)
                    group["solved"] += int(word.id in solved_ids)
                    group["solved_when_accessible"] += int(accessible and word.id in solved_ids)
        for group in accessibility_outcomes.values():
            group["solve_rate"] = round(group["solved"] / group["observations"], 3) if group["observations"] else None
            group["accessible_solve_rate"] = round(group["solved_when_accessible"] / group["accessible_observations"], 3) if group.get("accessible_observations") else None

        plan_coverage = {}
        accepted_hypotheses = {}
        incorrect_guesses = {}
        blank_guesses = {}
        exhausted_misses = {}
        source_access_failures = {}
        for play in plays:
            diag = diagnostic_by_persona.get(play.persona, {})
            nested = diag.get("plan", {}) if isinstance(diag.get("plan"), dict) else {}
            plan_rows = nested.get("plan", []) if isinstance(nested.get("plan", []), list) else []
            plan_coverage[play.persona] = {
                "clues_with_hypotheses": sum(bool(item.get("guesses")) for item in plan_rows if isinstance(item, dict)),
                "clues_returned": len(plan_rows),
            }
            accepted_hypotheses[play.persona] = int(nested.get("hypotheses_accepted", 0))
            incorrect_guesses[play.persona] = sum(bool(attempt.guess) and not attempt.correct for attempt in play.attempts)
            blank_guesses[play.persona] = sum(not attempt.guess for attempt in play.attempts)
            exhausted_misses[play.persona] = bool(play.gave_up)
            source_access_failures[play.persona] = len(diag.get("source_access_errors", []))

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
            "per_word_solve_rates": per_word_solve_rates,
            "persona_accessibility_counts": accessibility_counts,
            "accessibility_outcomes": accessibility_outcomes,
            "player_plan_coverage": plan_coverage,
            "accepted_hypotheses_per_persona": accepted_hypotheses,
            "incorrect_guesses_per_persona": incorrect_guesses,
            "blank_guesses_per_persona": blank_guesses,
            "miss_limits_exhausted": exhausted_misses,
            "source_access_validation_failures": source_access_failures,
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
