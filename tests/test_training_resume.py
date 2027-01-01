from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_training_resume_continues_failed_round_without_deleting_prior_rounds(monkeypatch, tmp_path):
    import crossword_agent.pipeline.trainer as trainer_module
    from crossword_agent.config import Settings

    root = tmp_path
    (root / "config").mkdir()
    project = Path(__file__).resolve().parents[1]
    shutil.copy(project / "config" / "initial_policy.json", root / "config" / "initial_policy.json")
    shutil.copy(project / "config" / "personas.json", root / "config" / "personas.json")
    dates = [f"2026-12-{day}" for day in range(26, 31)]
    settings = Settings(raw={"training_dates": dates, "final_dates": [], "llm_model": "test", "llm_enabled_for_player": False})

    class FakeLLM:
        def __init__(self, **_kwargs): pass

    class FirstFailureRunner:
        def __init__(self, *_args, **_kwargs): pass
        def generate_and_play(self, *_args, **_kwargs): raise RuntimeError("simulated round failure")

    monkeypatch.setattr(trainer_module, "OpenAICompatibleClient", FakeLLM)
    monkeypatch.setattr(trainer_module, "PuzzleRunner", FirstFailureRunner)
    pipeline = trainer_module.TrainingPipeline(settings, root)
    with pytest.raises(RuntimeError, match="simulated round failure"):
        pipeline.run()
    manifest_path = root / "outputs" / "training" / "manifest.json"
    assert json.loads(manifest_path.read_text())["rounds"]["1"]["status"] == "failed"

    class FakeRunner:
        def __init__(self, *_args, **_kwargs): pass
        def generate_and_play(self, news_date, puzzle_id, policy, output_dir):
            puzzle = json.loads((project / "sample_puzzle.json").read_text())
            puzzle["news_date"] = news_date
            (Path(output_dir) / "puzzle.json").write_text(json.dumps(puzzle))
            plays = [SimpleNamespace(persona_id=pid, words_solved=0) for pid in ("sports_fan", "entertainment_fan", "current_affairs_fan")]
            return SimpleNamespace(words=[], plays=plays), {"article_count": 8}, []

    class FakeUpdater:
        def __init__(self, *_args, **_kwargs): pass
        def update(self, policy, *_args):
            return policy, {"round": _args[-1], "scores": {}, "average_words_solved": 0, "changes": [], "news_date": ""}

    monkeypatch.setattr(trainer_module, "PuzzleRunner", FakeRunner)
    monkeypatch.setattr(trainer_module, "PolicyUpdater", FakeUpdater)
    monkeypatch.setattr(trainer_module, "calculate_round_metrics", lambda *_args: {"persona_results": {}, "average_words_solved": 0})
    import crossword_agent.pipeline.report_generator as reports
    monkeypatch.setattr(reports, "generate_design_report", lambda *_args: None)
    pipeline.run(resume=True)
    data = json.loads(manifest_path.read_text())
    assert all(data["rounds"][str(i)]["status"] == "completed" for i in range(1, 6))
    assert (root / "outputs" / "training" / "round_01" / "puzzle.json").exists()
