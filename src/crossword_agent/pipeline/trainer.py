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
from ..models.schemas import CreatorPolicy
from ..pipeline.puzzle_runner import PuzzleRunner
from ..utils import write_json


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
        history_path = self.output_dir / "training_history.json"
        if resume and history_path.exists():
            logger.entries = json.loads(history_path.read_text(encoding="utf-8"))
        policy = initial
        for index, news_date in enumerate(dates, start=1):
            round_dir = training_root / f"round_{index:02d}"
            artifacts = [round_dir / name for name in ("puzzle.json", "metrics.json", "learning_report.json", "policy_after.json")]
            valid = all(path.exists() for path in artifacts)
            if valid:
                try:
                    puzzle = json.loads(artifacts[0].read_text(encoding="utf-8"))
                    metrics = json.loads(artifacts[1].read_text(encoding="utf-8"))
                    report = json.loads(artifacts[2].read_text(encoding="utf-8"))
                    after = json.loads(artifacts[3].read_text(encoding="utf-8"))
                    checked = subprocess.run(
                        [sys.executable, str(self.root / "check_puzzle.py"), str(artifacts[0])],
                        cwd=self.root, capture_output=True, text=True, timeout=20,
                    )
                    valid = (
                        checked.returncode == 0
                        and puzzle.get("news_date") == news_date
                        and isinstance(metrics.get("persona_results"), dict)
                        and "average_words_solved" in metrics
                        and report.get("news_date") == news_date
                        and report.get("round") == index
                        and isinstance(after.get("version"), int)
                    )
                except (OSError, ValueError, TypeError): valid = False
            if valid:
                policy = CreatorPolicy.from_dict(json.loads(artifacts[3].read_text(encoding="utf-8")))
                print(f"Round {index}/5 | {news_date} | already complete; policy remains frozen")
                continue
            if manifest["rounds"].get(str(index), {}).get("status") == "completed":
                # Invalid completed artifacts cannot be silently rerun with a changed policy.
                raise RuntimeError(f"Round {index} is marked complete but its artifacts are invalid; use --reset to restart.")
            if index > 1:
                previous = training_root / f"round_{index - 1:02d}" / "policy_after.json"
                if previous.exists(): policy = CreatorPolicy.from_dict(json.loads(previous.read_text(encoding="utf-8")))
            manifest["rounds"][str(index)] = {"status": "running", "news_date": news_date}
            write_json(manifest_path, manifest)
            round_dir.mkdir(parents=True, exist_ok=True)
            write_json(round_dir / "policy_before.json", policy.to_dict())
            try:
                llm = OpenAICompatibleClient(
                    model=self.settings.get("llm_model"),
                    temperature=float(self.settings.get("llm_temperature", .2)),
                    tpm_limit=int(self.settings.get("llm_tpm_limit", 8000)),
                    safety_margin=float(self.settings.get("llm_tpm_safety_margin", .2)),
                    daily_request_budget=int(self.settings.get("llm_daily_request_budget", 400)),
                )
                runner = PuzzleRunner(self.settings, llm, use_llm_players=bool(self.settings.get("llm_enabled_for_player", False)))
                personas = load_personas(self.personas_path)
                puzzle, source_stats, _ = runner.generate_and_play(f"{news_date}", f"training-{index}", policy, round_dir)
                metrics = calculate_round_metrics(puzzle.words, puzzle.plays, personas)
                write_json(round_dir / "metrics.json", metrics)
                updater = PolicyUpdater(float(self.settings.get("learning_rate", .06)), float(self.settings.get("policy_min", .2)), float(self.settings.get("policy_max", 1.5)))
                updated, report = updater.update(policy, puzzle.words, puzzle.plays, personas, index)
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
                        f"{play.persona}: {play.words_solved}/8"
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
