# Crossword AI Agent — Design Note

## Architecture and key choices

The creator collects date-verified real news, extracts and source-verifies answers, writes and semantically verifies clues, then uses a deterministic crossword search. Training and final evaluation use three fixed Gemini-planned personas. Each sees every headline and full article text only from its permitted topic. The model makes one structured play-planning call per persona and puzzle; Python checks evidence quotes, selects guesses against crossing patterns, enforces miss limits and records the play history without placing answers in the public view.

Candidate selection uses a weighted answer-intersection graph to rank connected eight-word subsets. The builder tries the complete candidate pool and graph-ranked subsets, enumerates anchors in both directions, orders placements by available legal choices and independently checks exact dimensions, eight entries, connectedness and unintended slots. GNews is the primary historical discovery source; RSS supplements it. Topic assignment uses article text, headline signals and weak publisher/feed metadata rather than treating a discovery query as truth.

## Alternatives rejected

- A model-generated grid: Python can enforce placement, numbering, connectivity and no-extra-slot requirements exactly.
- Per-turn player calls: one plan per persona keeps model behavior fixed and bounds player calls at three per puzzle.
- Self-modifying prompts or player definitions: the learner is allowed to change creator-policy parameters only.
- Full reinforcement learning or fine-tuning: five rounds are too few for that setup; a bounded, deterministic feedback controller is inspectable and reproducible.
- Answer-bearing puzzle data in the player view: this would invalidate the simulation.

## Learning and measured results

The controller updates creator category weights, clue directness, answer familiarity, headline-support preference and crossing preference from validated per-persona and per-word outcomes. Every report records measured features, policy snapshots and parameter changes. No corrected five-round experiment has completed yet, so there are no valid new learning results to claim. The earlier rounds were copied to `outputs/training_backup_2027-01-01/` and are excluded from the fresh experiment.

## Player limitations

The Gemini player can use latent knowledge from model training, which a prompt cannot fully remove. Evidence-quote validation ties guesses to accessible news, but it cannot prove the model used only that evidence internally. Three synthetic personas do not represent human search habits, memory or intuition; their scores are a controlled proxy for audience fit.

## Reproducibility and safeguards

The five configured training dates and three disjoint final dates are unchanged. Resume requires valid puzzle JSON, player histories, metrics, diagnostics and policy snapshots. Reset starts from the initial creator policy while preserving news and LLM caches. Final evaluation uses the same player mode and freezes the learned policy. The supplied `check_puzzle.py` and `sample_puzzle.json` remain unchanged.
