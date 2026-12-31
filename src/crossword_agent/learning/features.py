from __future__ import annotations

from ..models.schemas import PlayResult, WordRecord


def build_learning_features(words: list[WordRecord], plays: list[PlayResult]) -> dict:
    """Summarize only puzzle metadata and how the fixed players behaved."""
    word_by_id = {word.id: word for word in words}
    by_topic = {}
    for topic in {word.topic for word in words}:
        topic_words = [word for word in words if word.topic == topic]
        solved_counts = {word.id: 0 for word in topic_words}
        attempts_by_persona = {}
        for play in plays:
            attempts_by_persona[play.persona] = 0
            for attempt in play.attempts:
                if attempt.word in solved_counts:
                    attempts_by_persona[play.persona] += 1
                    if attempt.correct:
                        solved_counts[attempt.word] += 1
        by_topic[topic] = {
            "word_count": len(topic_words),
            "mean_solved_by_personas": round(sum(solved_counts.values()) / max(1, len(topic_words) * len(plays)), 3),
            "per_word_solve_counts": solved_counts,
            "attempts_by_persona": attempts_by_persona,
        }
    return {"topic_signals": by_topic, "word_count": len(word_by_id)}
