from __future__ import annotations

import json
from pathlib import Path

from ..models.schemas import NewsArticle, Puzzle, WordRecord
from ..players.game_engine import GameEngine
from ..players.persona import load_personas
from ..players.player_agent import RuleBasedPlayer
from ..storage.json_store import save_puzzle
from ..utils import write_json


def run_demo(root: Path) -> Path:
    """Run a local smoke test from the assignment's explicitly fictional sample."""
    sample_path = root / "sample_puzzle.json"
    with sample_path.open("r", encoding="utf-8") as handle:
        sample = json.load(handle)

    words = [
        WordRecord(
            id=item["id"],
            direction=item["direction"],
            row=int(item["row"]),
            col=int(item["col"]),
            answer=item["answer"],
            clue=item["clue"],
            topic=item["topic"],
            source=item["source"],
        )
        for item in sample["words"]
    ]
    articles: list[NewsArticle] = []
    seen: set[str] = set()
    for word in sample["words"]:
        source = word["source"]
        article_id = "demo_" + str(len(articles) + 1)
        if source["url"] in seen:
            continue
        seen.add(source["url"])
        # This sample is fictional by the assignment's own description. It is used only
        # to smoke-test game mechanics; never submit demo outputs as real-news puzzles.
        articles.append(
            NewsArticle(
                article_id=article_id,
                title=source["title"],
                url=source["url"],
                published_date=source["published_date"],
                topic=word["topic"],
                headline=source["title"],
                full_text=source["title"] + " " + word["clue"],
                full_text_available=True,
                date_verified=True,
                date_source="provided_sample_fixture",
            )
        )
    personas = load_personas(root / "config" / "personas.json")
    game = GameEngine(RuleBasedPlayer(), max_turns=24)
    plays = [game.play(sample["grid"], words, articles, persona) for persona in personas]
    puzzle = Puzzle(sample["puzzle_id"] + "-demo", sample["news_date"], sample["grid"], words, plays)
    output = root / "outputs" / "demo" / "demo-puzzle.json"
    save_puzzle(output, puzzle)
    write_json(
        output.parent / "demo-notice.json",
        {
            "notice": "DEMO ONLY: the assignment sample explicitly uses fictional news. This output is not a final submission.",
            "purpose": "Offline smoke test for JSON serialization, persona access, game mechanics and scoring.",
        },
    )
    return output
