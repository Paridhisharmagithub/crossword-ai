from __future__ import annotations

from collections import defaultdict

from ..models.schemas import PlayResult, PlayerPersona, WordRecord

TARGET_LOW = 5
TARGET_HIGH = 6
TARGET_MIDPOINT = 5.5


def calculate_round_metrics(words: list[WordRecord], plays: list[PlayResult], personas: list[PlayerPersona]) -> dict:
    score_by_persona = {play.persona: play.words_solved for play in plays}
    persona_rows = {}
    word_solve_counts: dict[str, int] = defaultdict(int)
    topic_persona: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: {"attempts": 0, "solved": 0}))

    for play in plays:
        for attempt in play.attempts:
            topic_persona[attempt.topic][play.persona]["attempts"] += 1
            if attempt.correct:
                topic_persona[attempt.topic][play.persona]["solved"] += 1
                word_solve_counts[attempt.word] += 1

    for persona in personas:
        score = score_by_persona.get(persona.persona_id, 0)
        persona_rows[persona.persona_id] = {
            "words_solved": score,
            "target_hit": TARGET_LOW <= score <= TARGET_HIGH,
            "distance_from_target": max(TARGET_LOW - score, 0, score - TARGET_HIGH),
            "preferred_topic": persona.preferred_topic,
        }

    word_rows = {}
    for word in words:
        word_rows[word.id] = {
            "answer": word.answer,
            "topic": word.topic,
            "solved_by": word_solve_counts.get(word.id, 0),
            "solved_rate": word_solve_counts.get(word.id, 0) / max(1, len(plays)),
        }

    scores = list(score_by_persona.values())
    average = sum(scores) / max(1, len(scores))
    target_hits = sum(1 for row in persona_rows.values() if row["target_hit"])
    return {
        "persona_results": persona_rows,
        "word_results": word_rows,
        "topic_persona_results": {topic: dict(personas_map) for topic, personas_map in topic_persona.items()},
        "average_words_solved": round(average, 3),
        "target_persona_count": target_hits,
        "target_hit_rate": round(target_hits / max(1, len(personas)), 3),
        "mean_distance_from_target": round(
            sum(row["distance_from_target"] for row in persona_rows.values()) / max(1, len(persona_rows)), 3
        ),
    }
