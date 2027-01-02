from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class NewsArticle:
    article_id: str
    title: str
    url: str
    published_date: str
    topic: str
    headline: str
    full_text: str = ""
    full_text_available: bool = False
    date_verified: bool = False
    date_source: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WordCandidate:
    candidate_id: str
    answer: str
    topic: str
    clue: str
    source_id: str
    source_title: str
    source_url: str
    published_date: str
    evidence_quote: str
    fact: str = ""
    recognizability: float = 0.6
    headline_supported: bool = False
    verification_passed: bool = False
    selection_score: float = 0.0
    # None means the clue has not yet been semantically checked for headline access.
    headline_answerable: bool | None = None
    accessibility: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Placement:
    candidate_id: str
    direction: str
    row: int  # zero-based internally
    col: int  # zero-based internally
    answer: str
    intersections: int = 0


@dataclass(slots=True)
class WordRecord:
    id: str
    direction: str
    row: int  # one-based in the output schema
    col: int  # one-based in the output schema
    answer: str
    clue: str
    topic: str
    source: dict[str, str]
    candidate_id: str = ""
    headline_supported: bool = False  # internal learning feature; deliberately omitted from submission JSON
    headline_answerable: bool = False
    accessibility: dict[str, str] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "direction": self.direction,
            "row": self.row,
            "col": self.col,
            "answer": self.answer,
            "clue": self.clue,
            "topic": self.topic,
            "source": self.source,
        }


@dataclass(slots=True)
class Attempt:
    word: str
    guess: str
    correct: bool = False
    topic: str = "other"
    headline_supported: bool = False

    def to_json_dict(self) -> dict[str, str]:
        return {"word": self.word, "guess": self.guess}


@dataclass(slots=True)
class PlayResult:
    persona: str
    attempts: list[Attempt] = field(default_factory=list)
    gave_up: bool = False
    words_solved: int = 0

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "persona": self.persona,
            "attempts": [attempt.to_json_dict() for attempt in self.attempts],
            "gave_up": self.gave_up,
            "words_solved": self.words_solved,
        }


@dataclass(slots=True)
class Puzzle:
    puzzle_id: str
    news_date: str
    grid: list[str]
    words: list[WordRecord]
    plays: list[PlayResult] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "puzzle_id": self.puzzle_id,
            "news_date": self.news_date,
            "grid": self.grid,
            "words": [word.to_json_dict() for word in self.words],
            "plays": [play.to_json_dict() for play in self.plays],
        }


@dataclass(slots=True)
class PlayerPersona:
    persona_id: str
    label: str
    allowed_full_article_topics: tuple[str, ...]
    miss_limit: int
    preferred_topic: str = "other"


@dataclass(slots=True)
class CreatorPolicy:
    version: int = 1
    clue_directness: dict[str, float] = field(default_factory=dict)
    category_weights: dict[str, float] = field(default_factory=dict)
    minimum_familiarity: float = 0.45
    headline_support_preference: float = 0.35
    crossing_preference: float = 0.65
    last_updated_round: int = 0

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CreatorPolicy":
        return cls(
            version=int(value.get("version", 1)),
            clue_directness={k: float(v) for k, v in value.get("clue_directness", {}).items()},
            category_weights={k: float(v) for k, v in value.get("category_weights", {}).items()},
            minimum_familiarity=float(value.get("minimum_familiarity", 0.45)),
            headline_support_preference=float(value.get("headline_support_preference", 0.35)),
            crossing_preference=float(value.get("crossing_preference", 0.65)),
            last_updated_round=int(value.get("last_updated_round", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
