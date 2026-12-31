from __future__ import annotations

from pathlib import Path

from ..models.schemas import NewsArticle, Puzzle, WordCandidate
from ..utils import write_json


def save_articles(path: Path, articles: list[NewsArticle]) -> None:
    write_json(path, [article.to_dict() for article in articles])


def save_candidates(path: Path, candidates: list[WordCandidate]) -> None:
    write_json(path, [candidate.to_dict() for candidate in candidates])


def save_puzzle(path: Path, puzzle: Puzzle) -> None:
    write_json(path, puzzle.to_json_dict())
