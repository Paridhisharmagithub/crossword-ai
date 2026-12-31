from __future__ import annotations

import json
from pathlib import Path

from ..models.schemas import PlayerPersona


def load_personas(path: Path) -> list[PlayerPersona]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    personas = []
    for persona_id, value in raw.items():
        personas.append(
            PlayerPersona(
                persona_id=persona_id,
                label=value["label"],
                allowed_full_article_topics=tuple(value["allowed_full_article_topics"]),
                miss_limit=int(value["miss_limit"]),
                preferred_topic=value.get("preferred_topic", value.get("allowed_full_article_topics", ["other"])[0]),
            )
        )
    return personas
