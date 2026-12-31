from __future__ import annotations

from ..models.schemas import PlayResult, WordRecord


def score_play(attempts: list[dict], words: list[WordRecord], persona: str, miss_limit: int) -> PlayResult:
    """Re-score a serialized attempt list deterministically (used in tests and validation)."""
    word_map = {word.id: word for word in words}
    solved: set[str] = set()
    streak = 0
    result_attempts = []
    for item in attempts:
        word_id = item["word"]
        if word_id not in word_map:
            raise ValueError(f"Unknown word ID: {word_id}")
        if streak >= miss_limit:
            raise ValueError("Player continued after reaching the miss limit")
        guess = (item.get("guess") or "").strip().upper()
        word = word_map[word_id]
        correct = bool(guess) and guess == word.answer
        from ..models.schemas import Attempt
        result_attempts.append(Attempt(word_id, guess, correct, word.topic))
        if correct:
            solved.add(word_id)
            streak = 0
        else:
            streak += 1
    return PlayResult(persona, result_attempts, streak >= miss_limit, len(solved))
