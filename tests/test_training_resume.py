from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_training_resume_continues_failed_round_without_deleting_prior_rounds(monkeypatch, tmp_path):
    import crossword_agent.pipeline.trainer as trainer_module
    from crossword_agent.config import Settings
    from crossword_agent.models.schemas import PlayResult, WordRecord

    root = tmp_path
    (root / "config").mkdir()
    project = Path(__file__).resolve().parents[1]
    shutil.copy(project / "config" / "initial_policy.json", root / "config" / "initial_policy.json")
    shutil.copy(project / "config" / "personas.json", root / "config" / "personas.json")
    shutil.copy(project / "check_puzzle.py", root / "check_puzzle.py")
    dates = [f"2026-12-{day}" for day in range(26, 31)]
    settings = Settings(raw={"training_dates": dates, "final_dates": [], "llm_model": "test", "player_mode": "rule_based"})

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
    manifest = json.loads(manifest_path.read_text())
    assert manifest["rounds"]["1"]["status"] == "failed"
    manifest["rounds"]["1"]["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="artifacts are invalid"):
        pipeline.run(resume=True)
    manifest["rounds"]["1"]["status"] = "failed"
    manifest_path.write_text(json.dumps(manifest))

    runner_calls = []

    class FakeRunner:
        def __init__(self, *_args, **_kwargs): pass
        def generate_and_play(self, news_date, puzzle_id, policy, output_dir):
            runner_calls.append(news_date)
            puzzle = json.loads((project / "sample_puzzle.json").read_text())
            puzzle["news_date"] = news_date
            puzzle["puzzle_id"] = puzzle_id
            for word in puzzle["words"]:
                word["source"]["published_date"] = news_date
            puzzle["plays"] = [
                {"persona": persona, "attempts": [], "gave_up": False, "words_solved": 0}
                for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan")
            ]
            (Path(output_dir) / "puzzle.json").write_text(json.dumps(puzzle))
            (Path(output_dir) / "news_articles.json").write_text("[]")
            diagnostics = {"mode": "rule_based", "players": [
                {"persona": persona, "player_class": "RuleBasedPlayer", "llm_calls": 0, "attempt_evidence": []}
                for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan")
            ]}
            (Path(output_dir) / "player_diagnostics.json").write_text(json.dumps(diagnostics))
            words = [WordRecord(item["id"], item["direction"], int(item["row"]), int(item["col"]), item["answer"], item["clue"], item["topic"], item["source"]) for item in puzzle["words"]]
            plays = [PlayResult(persona=pid, attempts=[], words_solved=0) for pid in ("sports_fan", "entertainment_fan", "current_affairs_fan")]
            return SimpleNamespace(words=words, plays=plays), {"article_count": 8}, []

    class FakeUpdater:
        def __init__(self, *_args, **_kwargs): pass
        def update(self, policy, *_args, **_kwargs):
            return policy, {"round": _args[-1], "scores": {}, "average_words_solved": 0, "changes": [], "news_date": "", "policy_before": policy.to_dict(), "policy_after": policy.to_dict()}

    monkeypatch.setattr(trainer_module, "PuzzleRunner", FakeRunner)
    monkeypatch.setattr(trainer_module, "PolicyUpdater", FakeUpdater)
    real_metrics = trainer_module.calculate_round_metrics
    monkeypatch.setattr(trainer_module, "calculate_round_metrics", lambda *args: real_metrics(*args))
    import crossword_agent.pipeline.report_generator as reports
    monkeypatch.setattr(reports, "generate_design_report", lambda *_args: None)
    pipeline.run(resume=True)
    data = json.loads(manifest_path.read_text())
    assert all(data["rounds"][str(i)]["status"] == "completed" for i in range(1, 6))
    assert (root / "outputs" / "training" / "round_01" / "puzzle.json").exists()
    completed_calls = len(runner_calls)
    pipeline.run(resume=True)
    assert len(runner_calls) == completed_calls

    news_cache = root / "data" / "cache" / "news" / "keep.json"
    llm_cache = root / "outputs" / "cache" / "llm" / "keep.json"
    news_cache.parent.mkdir(parents=True)
    llm_cache.parent.mkdir(parents=True)
    news_cache.write_text("{}")
    llm_cache.write_text("{}")
    pipeline.run(reset=True)
    assert news_cache.exists() and llm_cache.exists()
    assert len(runner_calls) == completed_calls + 5
    initial_policy = json.loads((root / "config" / "initial_policy.json").read_text())
    restarted_before = json.loads((root / "outputs" / "training" / "round_01" / "policy_before.json").read_text())
    assert restarted_before == initial_policy
