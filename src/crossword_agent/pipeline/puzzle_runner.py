from __future__ import annotations

from pathlib import Path

from ..config import Settings, CONFIG_DIR, OUTPUT_DIR
from ..creator.service import CreatorService
from ..crossword.service import CrosswordService
from ..llm import OpenAICompatibleClient
from ..models.schemas import CreatorPolicy, NewsArticle, Puzzle
from ..news.provider import NewsService, NewsUnavailableError
from ..players.game_engine import GameEngine
from ..players.persona import load_personas
from ..players.player_agent import PlayerAgent
from ..players.player_agent import RuleBasedPlayer
from ..players.validation import PlayerProtocolError, validate_play_results
from ..storage.json_store import save_articles, save_candidates, save_puzzle
from ..utils import write_json


class PuzzleRunner:
    def __init__(self, settings: Settings, llm: OpenAICompatibleClient, use_llm_players: bool | None = None):
        self.settings = settings
        self.llm = llm
        self.news_service = NewsService(settings)
        self.creator = CreatorService(
            llm,
            batch_size=int(settings.get("candidate_batch_size", 4)),
            candidate_pool_size=int(settings.get("candidate_pool_size", 30)),
            article_text_chars=int(settings.get("candidate_article_text_chars", 1400)),
            candidate_max_tokens=int(settings.get("candidate_max_completion_tokens", 1400)),
            clue_batch_size=int(settings.get("clue_batch_size", 4)),
            verification_batch_size=int(settings.get("verification_batch_size", 4)),
        )
        self.crossword = CrosswordService(
            size=int(settings.get("grid_size", 9)),
            required_words=int(settings.get("required_words", 8)),
            beam_width=int(settings.get("grid_beam_width", 2500)),
            max_nodes=int(settings.get("max_grid_search_nodes", 240000)),
            subset_limit=int(settings.get("grid_candidate_subsets", 24)),
        )
        player_mode = settings.get("player_mode", "llm_plan")
        if use_llm_players is not None:
            player_mode = "llm_plan" if use_llm_players else "rule_based"
        if player_mode == "llm_plan":
            player_llm = OpenAICompatibleClient(
                model=settings.get("player_model", llm.model),
                temperature=float(settings.get("player_temperature", 0.0)),
                daily_request_budget=int(settings.get("llm_daily_request_budget", 400)),
                min_request_interval_seconds=float(settings.get("llm_min_request_interval_seconds", 0.0)),
            )
            player = PlayerAgent(player_llm, max_completion_tokens=int(settings.get("player_max_completion_tokens", 2200)))
        elif player_mode == "rule_based":
            player = RuleBasedPlayer()
        else:
            raise ValueError(f"Unsupported player_mode: {player_mode!r}; use 'llm_plan' or 'rule_based'.")
        self.player_mode = player_mode
        self.game = GameEngine(
            player,
            max_turns=int(settings.get("max_player_turns", 64)),
            max_news_articles=int(settings.get("player_max_news_articles", 24)),
        )
        self.personas = load_personas(CONFIG_DIR / "personas.json")

    def generate_and_play(
        self,
        news_date: str,
        puzzle_id: str,
        policy: CreatorPolicy,
        output_dir: Path | None = None,
        articles_override: list[NewsArticle] | None = None,
    ) -> tuple[Puzzle, dict, list[NewsArticle]]:
        try:
            articles = articles_override if articles_override is not None else self.news_service.get_news(news_date)
        except NewsUnavailableError:
            if output_dir:
                write_json(output_dir / "news_diagnostics.json", self.news_service.last_diagnostics)
            raise
        if output_dir:
            if articles_override is None:
                write_json(output_dir / "news_diagnostics.json", self.news_service.last_diagnostics)
            save_articles(output_dir / "news_articles.json", articles)
        try:
            candidates = self.creator.create_candidates(articles, news_date, policy)
        except Exception:
            if output_dir:
                write_json(output_dir / "candidate_diagnostics.json", self.creator.last_diagnostics)
            raise
        if output_dir:
            save_candidates(output_dir / "verified_candidates.json", candidates)
            write_json(output_dir / "candidate_diagnostics.json", self.creator.last_diagnostics)
        try:
            grid, words, _selected = self.crossword.construct(candidates, policy)
        except Exception:
            if output_dir:
                write_json(output_dir / "grid_diagnostics.json", self.crossword.last_diagnostics)
            raise
        puzzle = Puzzle(puzzle_id=puzzle_id, news_date=news_date, grid=grid, words=words, plays=[])
        player_diagnostics = []
        for persona in self.personas:
            puzzle.plays.append(self.game.play(grid, words, articles, persona))
            player_diagnostics.append(self.game.last_diagnostics)
        protocol_errors = validate_play_results(puzzle, self.personas, articles, player_diagnostics)
        if output_dir:
            write_json(output_dir / "player_diagnostics.json", {"mode": self.player_mode, "players": player_diagnostics, "protocol_errors": protocol_errors})
        if protocol_errors:
            raise PlayerProtocolError("Player simulation failed protocol validation: " + "; ".join(protocol_errors))
        if output_dir:
            save_puzzle(output_dir / "puzzle.json", puzzle)
        topic_counts = {}
        for article in articles:
            topic_counts[article.topic] = topic_counts.get(article.topic, 0) + 1
        return puzzle, {
            "article_count": len(articles),
            "candidate_count": len(candidates),
            "articles_by_topic": topic_counts,
            "date_verified_article_count": sum(1 for article in articles if article.date_verified),
        }, articles
