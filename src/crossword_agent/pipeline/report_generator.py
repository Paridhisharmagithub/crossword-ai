from __future__ import annotations

from pathlib import Path

from ..utils import read_json


PREFERRED_TOPICS = {
    "sports_fan": "sports",
    "entertainment_fan": "entertainment",
    "current_affairs_fan": "current_affairs",
}


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def generate_design_report(root: Path) -> Path:
    outputs = root / "outputs"
    history = read_json(outputs / "training_history.json", []) or []
    initial_policy = read_json(root / "config" / "initial_policy.json", {}) or {}
    learned_policy = read_json(outputs / "learned_policy.json", {}) or {}
    settings = read_json(root / "config" / "settings.json", {}) or {}
    player_mode = settings.get("player_mode", "llm_plan")
    player_model = settings.get("player_model", settings.get("llm_model", "configured by OPENAI_MODEL"))
    lines = [
        "# Crossword AI Assignment — Design Note",
        "",
        "## Architecture and key choices",
        "",
        f"The system uses Gemini model `{player_model}` through the existing OpenAI-compatible endpoint. GNews supplies date-verified historical discovery and RSS supplements it. The creator's answers and source map stay private. Training and final evaluation use player mode `{player_mode}`.",
        "",
        "- **LLM:** extracts candidate answers, writes and checks clues, then prepares one structured play plan per persona and puzzle. Each plan has up to three hypotheses with a source ID and access scope. Quotes are optional diagnostics; Python validates source access and executes guesses.",
        "- **Player isolation:** all personas see all headlines; only each persona's permitted category receives full extracted article text. Each puzzle creates fresh plans, and persona prompts, model, generation settings and miss limits are never learned or changed.",
        "- **Candidate selection:** strict source/date checks remain deterministic. Clue verification separately records factuality and headline answerability, then builds a three-persona access matrix. Connected eight-answer subsets balance accessibility, familiarity, topic, source, and crossing quality.",
        "- **Backtracking/beam search:** tries every legal anchor, the complete candidate pool, and graph-ranked subsets; it orders constrained crossings first and validates the exact grid independently.",
        "- **Deterministic evaluator:** calculates unique solved words and consecutive misses without asking an LLM to score itself.",
        "- **Bounded feedback controller:** changes category weights, clue directness, answer familiarity, headline support preference, and crossing preference using valid play outcomes plus accessibility counts. Reports include plan coverage, hypotheses, blanks, incorrect guesses, miss-limit exhaustion, and source-access failures. Persona prompts and miss limits remain fixed.",
        "- **JSON persistence:** stores articles, candidate/grid/player diagnostics, policies, play histories, metrics, and round-by-round parameter measurements. Resume validates the puzzle and player protocol before it skips a completed round.",
        "",
        "## Alternatives rejected",
        "",
        "A fully LLM-generated grid was rejected because it cannot reliably guarantee exact geometry and numbering. Self-modifying code/prompts were rejected because they are difficult to audit and reproduce. Full RL/fine-tuning was rejected because five rounds provide too little data for a meaningful model-training setup. A frontend, database, and multi-agent framework were omitted because they do not improve the assignment's core evaluation.",
        "",
        "## What the creator learned",
        "",
    ]
    if history:
        for item in history:
            scores = item.get("scores", {})
            lines.append(
                f"- **Round {item.get('round')} ({item.get('news_date', 'date not recorded')}):** "
                f"sports {scores.get('sports_fan', 'N/A')}/8, entertainment {scores.get('entertainment_fan', 'N/A')}/8, "
                f"current affairs {scores.get('current_affairs_fan', 'N/A')}/8. "
                + " ".join(item.get("changes", []))
            )
    else:
        lines.append("Training has not been run yet; no learning results are available.")

    if initial_policy and learned_policy:
        lines.extend([
            "",
            "Final policy snapshot: "
            f"version {learned_policy.get('version', 'N/A')}; "
            f"minimum familiarity {initial_policy.get('minimum_familiarity', 'N/A')} → {learned_policy.get('minimum_familiarity', 'N/A')}; "
            f"headline-support preference {initial_policy.get('headline_support_preference', 'N/A')} → {learned_policy.get('headline_support_preference', 'N/A')}; "
            f"crossing preference {initial_policy.get('crossing_preference', 'N/A')} → {learned_policy.get('crossing_preference', 'N/A')}."
        ])

    lines.extend(["", "## Did it improve?", ""])
    comparisons = []
    for index in range(1, 4):
        comparison = read_json(outputs / "baseline" / f"final-{index}" / "comparison.json")
        final_puzzle = read_json(outputs / "final" / f"final-{index}.json")
        if comparison and final_puzzle and comparison.get("news_date") == final_puzzle.get("news_date"):
            comparisons.append(comparison)
    if len(comparisons) == 3:
        baseline_hits = []
        learned_hits = []
        baseline_distances = []
        learned_distances = []
        for item in comparisons:
            baseline = item["baseline_metrics"]
            learned = item["learned_metrics"]
            baseline_hits.append(float(baseline["target_hit_rate"]))
            learned_hits.append(float(learned["target_hit_rate"]))
            baseline_distances.append(float(baseline["mean_distance_from_target"]))
            learned_distances.append(float(learned["mean_distance_from_target"]))
        b_hit, l_hit = _mean(baseline_hits), _mean(learned_hits)
        b_dist, l_dist = _mean(baseline_distances), _mean(learned_distances)
        if l_hit >= b_hit and l_dist <= b_dist and (l_hit > b_hit or l_dist < b_dist):
            conclusion = "The learned policy was better calibrated on this three-date paired sample."
        elif l_hit <= b_hit and l_dist >= b_dist and (l_hit < b_hit or l_dist > b_dist):
            conclusion = "The learned policy was not better calibrated on this three-date paired sample."
        else:
            conclusion = "The paired comparison was mixed; some metrics improved while others did not."
        lines.extend([
            f"Paired baseline vs learned-policy comparison across three unseen dates: target hit rate {b_hit:.3f} → {l_hit:.3f}; mean distance from the 5–6 target {b_dist:.3f} → {l_dist:.3f}.",
            conclusion,
            "This is a small sample with LLM-simulated players, so treat it as directional evidence rather than statistical proof.",
        ])
    else:
        lines.append(
            "A paired original-policy versus learned-policy comparison has not been run. "
            "Run `python -m crossword_agent.main final --compare-baseline` to measure both policies on the same three unseen news dates. "
            "Do not claim improvement from different training dates alone."
        )

    lines.extend([
        "",
        "## Where the player differs from a real person",
        "",
        "The player is an LLM simulation with fixed information permissions. It has model-training prior knowledge that prompting cannot completely remove, and it does not fully reproduce a human's personal interests, memory, search behavior, typos, intuition, or frustration. The scores are a controlled proxy for audience fit, not a replacement for human playtesting.",
        "",
        "## Reproducibility and safeguards",
        "",
        "Five training dates are separate from three unseen final dates. A fresh run starts from the initial policy; resume validates puzzle, player history, metrics, and policy snapshots before skipping completed rounds. The final policy is frozen during final evaluation. The supplied `check_puzzle.py` is retained unchanged and is run against every final puzzle.",
        "",
    ])
    content = "\n".join(lines)
    path = outputs / "design_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    # Keep the requested one-page design note in the submission-facing reports folder too.
    report_copy = root / "reports" / "design_decisions.md"
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    report_copy.write_text(content, encoding="utf-8")
    return path
