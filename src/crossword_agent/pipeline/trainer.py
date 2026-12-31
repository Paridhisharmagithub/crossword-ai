from __future__ import annotations

from pathlib import Path
import shutil

from ..config import CONFIG_DIR, OUTPUT_DIR, Settings, load_json
from ..evaluation.metrics import calculate_round_metrics
from ..learning.improvement_logger import ImprovementLogger
from ..learning.policy_updater import PolicyUpdater
from ..llm import OpenAICompatibleClient
from ..models.schemas import CreatorPolicy
from ..pipeline.puzzle_runner import PuzzleRunner
from ..utils import read_json, write_json


class TrainingPipeline:
    def __init__(self, settings: Settings, root: Path):
        self.settings = settings
        self.root = root
        self.output_dir = root / "outputs"
        self.personas_path = root / "config" / "personas.json"

    def run(self, dates: list[str] | None = None) -> CreatorPolicy:
        from ..players.persona import load_personas
        dates = dates or self.settings.get("training_dates", [])
        if len(dates) != 5 or len(set(dates)) != 5:
            raise ValueError("The training experiment must use exactly five different news dates.")
        final_dates = set(self.settings.get("final_dates", []))
        overlap = final_dates.intersection(dates)
        if overlap:
            raise ValueError(f"Training and final evaluation dates must be disjoint: {sorted(overlap)}")

        llm = OpenAICompatibleClient(
            model=self.settings.get("llm_model"),
            temperature=float(self.settings.get("llm_temperature", 0.2)),
        )
        runner = PuzzleRunner(self.settings, llm, use_llm_players=bool(self.settings.get("llm_enabled_for_player", True)))
        personas = load_personas(self.personas_path)
        policy_data = load_json(self.root / "config" / "initial_policy.json")
        policy = CreatorPolicy.from_dict(policy_data)
        updater = PolicyUpdater(
            learning_rate=float(self.settings.get("learning_rate", 0.06)),
            low=float(self.settings.get("policy_min", 0.2)),
            high=float(self.settings.get("policy_max", 1.5)),
        )
        training_root = self.output_dir / "training"
        training_root.mkdir(parents=True, exist_ok=True)
        # Each invocation starts from the original policy and clean round folders,
        # ensuring a failed rerun cannot accidentally leave a stale learned policy.
        for old_round in training_root.glob("round_*"):
            if old_round.is_dir():
                shutil.rmtree(old_round)
        for stale_name in ("learned_policy.json", "training_dates_used.json"):
            stale_path = self.output_dir / stale_name
            if stale_path.exists():
                stale_path.unlink()
        logger = ImprovementLogger(self.output_dir)
        history_path = self.output_dir / "training_history.json"
        if history_path.exists():
            history_path.unlink()
        improvement_path = self.output_dir / "improvement_log.md"
        if improvement_path.exists():
            improvement_path.unlink()

        for round_number, news_date in enumerate(dates, start=1):
            round_dir = training_root / f"round_{round_number:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            write_json(round_dir / "policy_before.json", policy.to_dict())
            puzzle, source_stats, _articles = runner.generate_and_play(
                news_date=news_date,
                puzzle_id=f"training-{round_number}",
                policy=policy,
                output_dir=round_dir,
            )
            metrics = calculate_round_metrics(puzzle.words, puzzle.plays, personas)
            write_json(round_dir / "metrics.json", metrics)
            # Preserve detailed internal player outcomes for learning/debugging.
            write_json(
                round_dir / "plays_detailed.json",
                {
                    "plays": [
                        {
                            "persona": play.persona,
                            "attempts": [
                                {
                                    "word": attempt.word,
                                    "guess": attempt.guess,
                                    "correct": attempt.correct,
                                    "topic": attempt.topic,
                                    "headline_supported": attempt.headline_supported,
                                }
                                for attempt in play.attempts
                            ],
                            "gave_up": play.gave_up,
                            "words_solved": play.words_solved,
                        }
                        for play in puzzle.plays
                    ]
                },
            )
            updated_policy, report = updater.update(policy, puzzle.words, puzzle.plays, personas, round_number)
            report["news_date"] = news_date
            report["source_stats"] = source_stats
            logger.add(report)
            write_json(round_dir / "learning_report.json", report)
            write_json(round_dir / "policy_after.json", updated_policy.to_dict())
            policy = updated_policy
            print(
                f"Round {round_number}/5 | {news_date} | "
                + " | ".join(f"{persona.persona_id}: {persona.words_solved}/8" for persona in puzzle.plays)
            )

        write_json(self.output_dir / "learned_policy.json", policy.to_dict())
        write_json(self.output_dir / "training_dates_used.json", dates)
        from .report_generator import generate_design_report
        generate_design_report(self.root)
        return policy
