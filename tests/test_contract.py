from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_supplied_checker_passes_supplied_sample():
    result = subprocess.run(
        [sys.executable, str(ROOT / "check_puzzle.py"), str(ROOT / "sample_puzzle.json")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_demo_command_creates_validator_compatible_puzzle():
    result = subprocess.run(
        [sys.executable, "-m", "crossword_agent.main", "demo"],
        cwd=ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    puzzle = ROOT / "outputs" / "demo" / "demo-puzzle.json"
    check = subprocess.run([sys.executable, str(ROOT / "check_puzzle.py"), str(puzzle)], cwd=ROOT, capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr


def test_final_pipeline_requires_completed_training_before_api_calls(tmp_path):
    from crossword_agent.config import Settings
    from crossword_agent.pipeline.final_evaluator import FinalEvaluationPipeline

    settings = Settings(raw={"final_dates": ["2026-12-31", "2027-01-01", "2027-01-02"]})
    pipeline = FinalEvaluationPipeline(settings, tmp_path)
    try:
        pipeline.run()
    except FileNotFoundError as exc:
        assert "Run the five-round training command first" in str(exc)
    else:
        raise AssertionError("Final evaluation should require a saved learned policy")
