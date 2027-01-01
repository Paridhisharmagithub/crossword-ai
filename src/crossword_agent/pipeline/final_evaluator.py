from __future__ import annotations

import subprocess
import sys
import shutil
from pathlib import Path

from ..config import Settings, load_json
from ..evaluation.metrics import calculate_round_metrics
from ..llm import OpenAICompatibleClient
from ..models.schemas import CreatorPolicy
from ..pipeline.puzzle_runner import PuzzleRunner
from ..players.persona import load_personas
from ..storage.json_store import save_puzzle
from ..utils import read_json, write_json


class FinalEvaluationPipeline:
    def __init__(self, settings: Settings, root: Path):
        self.settings = settings
        self.root = root

    def run(self, dates: list[str] | None = None, compare_baseline: bool = False) -> list[Path]:
        dates = dates or self.settings.get("final_dates", [])
        if len(dates) != 3 or len(set(dates)) != 3:
            raise ValueError("Final evaluation must contain exactly three different news dates.")
        training_dates = set(read_json(self.root / "outputs" / "training_dates_used.json", []))
        overlap = training_dates.intersection(dates)
        if overlap:
            raise ValueError(f"Final news dates must be unseen by training: {sorted(overlap)}")
        learned_path = self.root / "outputs" / "learned_policy.json"
        if not learned_path.exists():
            raise FileNotFoundError("No learned policy found. Run the five-round training command first.")
        learned_policy = CreatorPolicy.from_dict(load_json(learned_path))
        llm = OpenAICompatibleClient(
            model=self.settings.get("llm_model"),
            temperature=float(self.settings.get("llm_temperature", 0.2)),
            daily_request_budget=int(self.settings.get("llm_daily_request_budget", 400)),
            min_request_interval_seconds=float(self.settings.get("llm_min_request_interval_seconds", 0.0)),
        )
        runner = PuzzleRunner(self.settings, llm)
        personas = load_personas(self.root / "config" / "personas.json")
        final_dir = self.root / "outputs" / "final"
        if final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)
        baseline_dir = self.root / "outputs" / "baseline"
        if baseline_dir.exists():
            shutil.rmtree(baseline_dir)
        paths: list[Path] = []

        initial_policy = CreatorPolicy.from_dict(load_json(self.root / "config" / "initial_policy.json"))
        baseline_runner = PuzzleRunner(self.settings, llm) if compare_baseline else None

        for index, news_date in enumerate(dates, start=1):
            puzzle_id = f"final-{index}"
            puzzle, stats, _articles = runner.generate_and_play(news_date, puzzle_id, learned_policy, output_dir=final_dir / puzzle_id)
            metrics = calculate_round_metrics(puzzle.words, puzzle.plays, personas)
            write_json(final_dir / f"{puzzle_id}.metrics.json", metrics)
            path = final_dir / f"{puzzle_id}.json"
            save_puzzle(path, puzzle)
            paths.append(path)

            if compare_baseline and baseline_runner:
                base_folder = baseline_dir / puzzle_id
                base_folder.mkdir(parents=True, exist_ok=True)
                baseline_puzzle, base_stats, _ = baseline_runner.generate_and_play(
                    news_date, f"baseline-{index}", initial_policy, output_dir=base_folder, articles_override=_articles
                )
                base_metrics = calculate_round_metrics(baseline_puzzle.words, baseline_puzzle.plays, personas)
                write_json(
                    base_folder / "comparison.json",
                    {
                        "news_date": news_date,
                        "baseline_metrics": base_metrics,
                        "learned_metrics": metrics,
                        "baseline_source_stats": base_stats,
                        "learned_source_stats": stats,
                    },
                )
            print(f"Final puzzle {puzzle_id} generated for {news_date}.")

        validation_result = self.validate(paths)
        if validation_result.returncode != 0:
            raise RuntimeError(f"Final puzzle validation failed:\n{validation_result.stdout}\n{validation_result.stderr}")
        from .report_generator import generate_design_report
        generate_design_report(self.root)
        return paths

    def validate(self, paths: list[Path]) -> subprocess.CompletedProcess:
        checker = self.root / "check_puzzle.py"
        return subprocess.run(
            [sys.executable, str(checker), *[str(path) for path in paths]],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
