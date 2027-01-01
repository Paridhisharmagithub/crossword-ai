# Crossword AI Assignment — Design Note

## Architecture and key choices

The system uses Gemini model `gemini-3.5-flash-lite` through the existing OpenAI-compatible endpoint. GNews supplies date-verified historical discovery and RSS supplements it. The creator's answers and source map stay private. Training and final evaluation use player mode `llm_plan`.

- **LLM:** extracts candidate answers, writes clues, checks clue semantics, and prepares one structured play plan per persona and puzzle. Each plan contains up to three ranked hypotheses per clue with quotes from accessible news; Python rejects unsupported quotes and executes the turns.
- **Player isolation:** all personas see all headlines; only each persona's permitted category receives full extracted article text. Each puzzle creates fresh plans, and persona prompts, model, generation settings and miss limits are never learned or changed.
- **Candidate selection:** strict source/date checks remain deterministic. A letter-intersection compatibility graph ranks connected eight-answer subsets while scoring topic and article diversity.
- **Backtracking/beam search:** tries every legal anchor, the complete candidate pool, and graph-ranked subsets; it orders constrained crossings first and validates the exact grid independently.
- **Deterministic evaluator:** calculates unique solved words and consecutive misses without asking an LLM to score itself.
- **Bounded feedback controller:** changes category weights, clue directness, answer familiarity, headline support preference, and crossing preference from player outcomes. Persona prompts and miss limits remain fixed.
- **JSON persistence:** stores articles, candidate/grid/player diagnostics, policies, play histories, metrics, and round-by-round parameter measurements. Resume validates the puzzle and player protocol before it skips a completed round.

## Alternatives rejected

A fully LLM-generated grid was rejected because it cannot reliably guarantee exact geometry and numbering. Self-modifying code/prompts were rejected because they are difficult to audit and reproduce. Full RL/fine-tuning was rejected because five rounds provide too little data for a meaningful model-training setup. A frontend, database, and multi-agent framework were omitted because they do not improve the assignment's core evaluation.

## What the creator learned

- **Round 1 (2026-12-26):** sports 4/8, entertainment 0/8, current affairs 0/8. sports candidate weight decreased (1.000 -> 0.972). entertainment candidate weight increased (1.000 -> 1.014). current_affairs candidate weight increased (1.000 -> 1.014). sports: made clues more direct (0.680 -> 0.709). minimum answer familiarity increased (0.450 -> 0.489). crossing preference increased (0.650 -> 0.680).
- **Round 2 (2026-12-27):** sports 4/8, entertainment 0/8, current affairs 0/8. sports candidate weight decreased (0.972 -> 0.946). entertainment candidate weight increased (1.014 -> 1.027). current_affairs candidate weight increased (1.014 -> 1.027). sports: made clues more direct (0.709 -> 0.728). current_affairs: made clues more direct (0.680 -> 0.719). other: made clues more direct (0.680 -> 0.719). minimum answer familiarity increased (0.489 -> 0.528). crossing preference increased (0.680 -> 0.710).
- **Round 3 (2026-12-28):** sports 0/8, entertainment 1/8, current affairs 3/8. sports candidate weight increased (0.946 -> 0.962). current_affairs candidate weight decreased (1.027 -> 1.009). sports: made clues more direct (0.728 -> 0.767). entertainment: made clues more direct (0.680 -> 0.699). current_affairs: made clues more direct (0.719 -> 0.738). other: made clues more direct (0.719 -> 0.758). minimum answer familiarity increased (0.528 -> 0.567). crossing preference increased (0.710 -> 0.740).
- **Round 4 (2026-12-29):** sports 0/8, entertainment 5/8, current affairs 0/8. sports candidate weight increased (0.962 -> 0.981). entertainment candidate weight decreased (1.030 -> 0.993). current_affairs candidate weight increased (1.009 -> 1.026). sports: made clues more direct (0.767 -> 0.786). entertainment: made clues more direct (0.699 -> 0.718). current_affairs: made clues more direct (0.738 -> 0.777). other: made clues more direct (0.758 -> 0.797). minimum answer familiarity increased (0.567 -> 0.606). headline-support preference increased (0.350 -> 0.365). crossing preference increased (0.740 -> 0.770).
- **Round 5 (2026-12-30):** sports 0/8, entertainment 0/8, current affairs 2/8. sports candidate weight increased (0.981 -> 0.989). entertainment candidate weight increased (0.993 -> 1.001). current_affairs candidate weight decreased (1.026 -> 1.011). current_affairs: made clues more direct (0.777 -> 0.803). other: made clues more direct (0.797 -> 0.836). minimum answer familiarity increased (0.606 -> 0.645). crossing preference increased (0.770 -> 0.800).

Final policy snapshot: version 6; minimum familiarity 0.45 → 0.6450000000000001; headline-support preference 0.35 → 0.365; crossing preference 0.65 → 0.8000000000000002.

## Did it improve?

A paired original-policy versus learned-policy comparison has not been run. Run `python -m crossword_agent.main final --compare-baseline` to measure both policies on the same three unseen news dates. Do not claim improvement from different training dates alone.

## Where the player differs from a real person

The player is an LLM simulation with fixed information permissions. It has model-training prior knowledge that prompting cannot completely remove, and it does not fully reproduce a human's personal interests, memory, search behavior, typos, intuition, or frustration. The scores are a controlled proxy for audience fit, not a replacement for human playtesting.

## Reproducibility and safeguards

Five training dates are separate from three unseen final dates. A fresh run starts from the initial policy; resume validates puzzle, player history, metrics, and policy snapshots before skipping completed rounds. The final policy is frozen during final evaluation. The supplied `check_puzzle.py` is retained unchanged and is run against every final puzzle.
