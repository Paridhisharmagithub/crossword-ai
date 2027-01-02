from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import Settings, load_json
from ..evaluation.metrics import calculate_round_metrics
from ..learning.improvement_logger import ImprovementLogger
from ..learning.policy_updater import PolicyUpdater
from ..llm import OpenAICompatibleClient
from ..models.schemas import Attempt, CreatorPolicy, NewsArticle, PlayResult, Puzzle, WordRecord
from ..pipeline.puzzle_runner import PuzzleRunner
from ..players.validation import validate_play_results
from ..utils import normalize_answer, write_json


class TrainingPipeline:
    def __init__(self, settings: Settings, root: Path):
        self.settings, self.root = settings, root
        self.output_dir = root / "outputs"
        self.personas_path = root / "config" / "personas.json"

    def run(self, dates: list[str] | None = None, *, resume: bool = False, reset: bool = False) -> CreatorPolicy:
        from ..players.persona import load_personas
        dates = dates or self.settings.get("training_dates", [])
        if len(dates) != 5 or len(set(dates)) != 5:
            raise ValueError("The training experiment must use exactly five different news dates.")
        overlap = set(self.settings.get("final_dates", [])).intersection(dates)
        if overlap:
            raise ValueError(f"Training and final evaluation dates must be disjoint: {sorted(overlap)}")
        training_root = self.output_dir / "training"
        manifest_path = training_root / "manifest.json"
        if resume and reset:
            raise ValueError("Choose either --resume or --reset.")
        if manifest_path.exists() and not (resume or reset):
            raise ValueError("A training manifest already exists. Use train --resume or train --reset.")
        if resume and not manifest_path.exists():
            raise ValueError("Cannot resume: outputs/training/manifest.json does not exist.")
        training_root.mkdir(parents=True, exist_ok=True)
        if reset:
            for path in training_root.glob("round_*"):
                if path.is_dir(): shutil.rmtree(path)
            for name in ("learned_policy.json", "training_dates_used.json", "training_history.json", "improvement_log.md"):
                (self.output_dir / name).unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)

        initial = CreatorPolicy.from_dict(load_json(self.root / "config" / "initial_policy.json"))
        if resume:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("dates") != dates:
                raise ValueError("Resume dates do not match the training manifest.")
        else:
            manifest = {"dates": dates, "rounds": {str(i): {"status": "pending"} for i in range(1, 6)}}
            write_json(manifest_path, manifest)

        logger = ImprovementLogger(self.output_dir)
        personas = load_personas(self.personas_path)
        history_path = self.output_dir / "training_history.json"
        if resume and history_path.exists():
            logger.entries = json.loads(history_path.read_text(encoding="utf-8"))
        policy = initial
        for index, news_date in enumerate(dates, start=1):
            round_dir = training_root / f"round_{index:02d}"
            artifacts = [round_dir / name for name in (
                "puzzle.json", "metrics.json", "learning_report.json", "policy_before.json",
                "policy_after.json", "news_articles.json", "player_diagnostics.json",
            )]
            valid = all(path.exists() for path in artifacts)
            if valid:
                try:
                    puzzle_data = json.loads(artifacts[0].read_text(encoding="utf-8"))
                    metrics = json.loads(artifacts[1].read_text(encoding="utf-8"))
                    report = json.loads(artifacts[2].read_text(encoding="utf-8"))
                    before = json.loads(artifacts[3].read_text(encoding="utf-8"))
                    after = json.loads(artifacts[4].read_text(encoding="utf-8"))
                    article_data = json.loads(artifacts[5].read_text(encoding="utf-8"))
                    player_data = json.loads(artifacts[6].read_text(encoding="utf-8"))
                    checked = subprocess.run(
                        [sys.executable, str(self.root / "check_puzzle.py"), str(artifacts[0])],
                        cwd=self.root, capture_output=True, text=True, timeout=20,
                    )
                    words = [WordRecord(
                        id=item["id"], direction=item["direction"], row=int(item["row"]), col=int(item["col"]),
                        answer=item["answer"], clue=item["clue"], topic=item.get("topic", "other"),
                        source=item.get("source", {}),
                    ) for item in puzzle_data.get("words", [])]
                    word_lookup = {word.id: word for word in words}

                    def rebuild_attempt(attempt):
                        answer_word = word_lookup.get(attempt["word"])
                        guess = normalize_answer(attempt.get("guess", ""))
                        return Attempt(
                            word=attempt["word"], guess=attempt.get("guess", ""),
                            correct=bool(answer_word and guess and guess == answer_word.answer),
                            topic=answer_word.topic if answer_word else "other",
                        )

                    plays = [PlayResult(
                        persona=item["persona"],
                        attempts=[rebuild_attempt(attempt) for attempt in item.get("attempts", [])],
                        gave_up=bool(item.get("gave_up", False)), words_solved=int(item.get("words_solved", 0)),
                    ) for item in puzzle_data.get("plays", [])]
                    round_puzzle = Puzzle(puzzle_data.get("puzzle_id", ""), puzzle_data.get("news_date", ""), puzzle_data.get("grid", []), words, plays)
                    articles = [NewsArticle(**item) for item in article_data]
                    protocol_errors = validate_play_results(round_puzzle, personas, articles, player_data.get("players", []))
                    expected_metrics = calculate_round_metrics(words, plays, personas)
                    expected_before = policy.to_dict()
                    expected_player_mode = self.settings.get("player_mode", "llm_plan")
                    valid = (
                        checked.returncode == 0
                        and puzzle_data.get("news_date") == news_date
                        and puzzle_data.get("puzzle_id") == f"training-{index}"
                        and len(puzzle_data.get("plays", [])) == len(personas)
                        and not protocol_errors
                        and player_data.get("mode") == expected_player_mode
                        and before == expected_before
                        and isinstance(metrics.get("persona_results"), dict)
                        and set(metrics["persona_results"]) == {persona.persona_id for persona in personas}
                        and metrics == expected_metrics
                        and report.get("news_date") == news_date
                        and report.get("round") == index
                        and report.get("policy_before") == before
                        and report.get("policy_after") == after
                        and isinstance(after.get("version"), int)
                    )
                except (OSError, ValueError, TypeError): valid = False
            if valid:
                policy = CreatorPolicy.from_dict(json.loads(artifacts[4].read_text(encoding="utf-8")))
                manifest["rounds"][str(index)] = {"status": "completed", "news_date": news_date}
                write_json(manifest_path, manifest)
                if not any(item.get("round") == index for item in logger.entries):
                    logger.add(json.loads(artifacts[2].read_text(encoding="utf-8")))
                print(f"Round {index}/5 | {news_date} | already complete; policy remains frozen")
                continue
            if manifest["rounds"].get(str(index), {}).get("status") == "completed":
                # Invalid completed artifacts cannot be silently rerun with a changed policy.
                raise RuntimeError(f"Round {index} is marked complete but its artifacts are invalid; use --reset to restart.")
            manifest["rounds"][str(index)] = {"status": "running", "news_date": news_date}
            write_json(manifest_path, manifest)
            round_dir.mkdir(parents=True, exist_ok=True)
            write_json(round_dir / "policy_before.json", policy.to_dict())
            try:
                llm = OpenAICompatibleClient(
                    model=self.settings.get("llm_model"),
                    temperature=float(self.settings.get("llm_temperature", .2)),
                    daily_request_budget=int(self.settings.get("llm_daily_request_budget", 400)),
                    min_request_interval_seconds=float(self.settings.get("llm_min_request_interval_seconds", 0.0)),
                )
                runner = PuzzleRunner(self.settings, llm)
                puzzle, source_stats, _ = runner.generate_and_play(f"{news_date}", f"training-{index}", policy, round_dir)
                metrics = calculate_round_metrics(puzzle.words, puzzle.plays, personas)
                write_json(round_dir / "metrics.json", metrics)
                updater = PolicyUpdater(float(self.settings.get("learning_rate", .06)), float(self.settings.get("policy_min", .2)), float(self.settings.get("policy_max", 1.5)))
                player_data = json.loads((round_dir / "player_diagnostics.json").read_text(encoding="utf-8"))
                updated, report = updater.update(
                    policy,
                    puzzle.words,
                    puzzle.plays,
                    personas,
                    index,
                    player_diagnostics=player_data.get("players", []),
                    protocol_errors=player_data.get("protocol_errors", []),
                )
                report.update(news_date=news_date, source_stats=source_stats)
                write_json(round_dir / "learning_report.json", report)
                write_json(round_dir / "policy_after.json", updated.to_dict())
                logger.add(report)
                policy = updated
                manifest["rounds"][str(index)] = {"status": "completed", "news_date": news_date}
                write_json(manifest_path, manifest)
                print(
                    f"Round {index}/5 | {news_date} | "
                    + " | ".join(
                        f"{getattr(play, 'persona', None) or getattr(play, 'persona_id', 'unknown')}: "
                        f"{play.words_solved}/8"
                        for play in puzzle.plays
                    )
                )
            except Exception:
                manifest["rounds"][str(index)] = {"status": "failed", "news_date": news_date}
                write_json(manifest_path, manifest)
                raise
        write_json(self.output_dir / "learned_policy.json", policy.to_dict())
        write_json(self.output_dir / "training_dates_used.json", dates)
        from .report_generator import generate_design_report
        generate_design_report(self.root)
        return policy
