# Crossword Assignment — Design Decisions

## Architecture

The application is a modular Python system with six responsibilities: date-specific news collection, creator/content generation, deterministic crossword construction, fixed player simulation, deterministic evaluation, and feedback-based policy learning. The creator's private solution data is kept separate from the public player view. The evaluator is the only component that compares guesses with the answer key.

## Key choices

- **LLM for language tasks:** News candidate extraction, clue writing, and persona reasoning require language understanding.
- **Python for hard constraints:** Evidence/date checks, grid placement validation, numbering, miss limits, scoring, and policy updates are deterministic.
- **Backtracking/beam search for the grid:** Each new word must cross the existing connected crossword. The final grid is independently scanned to ensure exactly eight entries and no accidental slots.
- **Fixed players:** Persona prompts, article permissions, and miss limits remain unchanged across all rounds. Players receive headlines for every topic and full text only for their permitted category.
- **Bounded feedback controller:** The creator adjusts category weights, clue directness, familiarity, headline-support preference, and crossing preference from actual player outcomes. This is an adaptive policy, not model fine-tuning.
- **JSON persistence:** Policies, round artifacts, attempts, metrics, and final puzzles are inspectable and reproducible.

## Alternatives rejected

- Asking an LLM to draw the complete grid: rejected because strict placement, numbering, and connectivity are better guaranteed by code.
- Letting the LLM rewrite Python code/prompts between rounds: rejected because changes would be difficult to audit and reproduce.
- Fine-tuning or full reinforcement learning: rejected because five rounds provide too little data and the added infrastructure is unnecessary for the assignment.
- Giving the player the answer-bearing puzzle JSON: rejected because that would leak the answer key and invalidate the simulation.
- Building a frontend or database: rejected because the assignment evaluates the agent and learning behavior, not UI polish.

## What the creator learned

_To be completed from `outputs/improvement_log.md` after the real five-round experiment. Do not invent results._

## Did it improve?

_To be completed using actual training metrics and, preferably, a paired baseline-versus-learned-policy comparison on the same three unseen news dates. Report the measured numbers and note the small sample size._

## Where the player differs from a real person

The player is an LLM simulation with fixed information permissions and a simplified turn-taking interface. A real person brings personal knowledge, memory of events, different search strategies, typo behavior, preferences, and human intuition. The simulated player can also have latent knowledge from model training that cannot be completely removed by prompting. Therefore player scores are a controlled proxy for audience fit, not a substitute for human playtesting.

## Reproducibility and safeguards

The training dates and final dates are disjoint. The five-round trainer starts from the same initial policy on each fresh invocation, updates the policy only from recorded play results, and saves before/after snapshots. Final evaluation loads and freezes the learned policy. The supplied `check_puzzle.py` remains unchanged and is run on every final JSON file.
