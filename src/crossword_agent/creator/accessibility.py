from __future__ import annotations


PERSONA_FULL_ARTICLE_TOPICS = {
    "sports_fan": {"sports"},
    "entertainment_fan": {"entertainment"},
    "current_affairs_fan": {"current_affairs"},
}


def persona_accessibility(topic: str, headline_answerable: bool) -> dict[str, str]:
    """Describe what each fixed persona can use to solve a clue."""
    if headline_answerable:
        return {persona_id: "headline" for persona_id in PERSONA_FULL_ARTICLE_TOPICS}
    return {
        persona_id: "full_article" if topic in allowed_topics else "unavailable_full_text"
        for persona_id, allowed_topics in PERSONA_FULL_ARTICLE_TOPICS.items()
    }


def accessible_persona_count(accessibility: dict[str, str]) -> int:
    return sum(value in {"headline", "full_article"} for value in accessibility.values())
