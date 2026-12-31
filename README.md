# Crossword AI Agent

A Python implementation of the dubdub AI Engineer assignment: a news-grounded crossword creator, three fixed player personas, deterministic evaluation, and a creator policy that updates automatically from player outcomes.

> **Important:** `sample_puzzle.json` supplied with the assignment is explicitly described as fictional. The `demo` command uses it only for an offline smoke test. Never submit demo outputs as real-news puzzles.

## What the system does

1. Collects date-specific news using GDELT and configured RSS feeds.
2. Extracts article text and retains only stories with a date verified from article metadata or an explicit RSS publication date.
3. Uses an LLM to extract answer candidates, write clues, and provide verbatim evidence excerpts.
4. Deterministically rejects unsupported answers, invalid dates, unsupported topics, malformed answers, and clues that contain their answer.
5. Uses a Python backtracking/beam-search crossword builder to fit exactly eight connected entries into a 9x9 grid.
6. Runs the same puzzle through three fixed LLM player personas. All see every headline, but each sees full text only for its permitted topic. The player receives a masked board and never receives the answer key.
7. Scores guesses in Python, including consecutive-miss limits and crossing-letter reveals.
8. Updates the creator's persistent policy after each training round. The player personas and prompts remain fixed.
9. Writes the five-round improvement log and three final JSON puzzles in the assignment's format.

## Architecture

```text
GDELT + RSS
    |
    v
Date-verified articles --> article extraction / topic labels
    |
    v
Creator agent
  - answer candidate extraction (LLM)
  - clue generation (LLM)
  - evidence/date/clue verification (Python)
  - candidate ranking (policy)
    |
    v
Crossword engine
  - 9x9 placement search
  - perpendicular intersections
  - standard numbering
  - exact-eight / connectivity / no-extra-slot checks
    |
    v
Same puzzle --> Sports player | Entertainment player | Current affairs player
                  (masked grid; role-limited article view; no answer key)
    |
    v
Deterministic evaluator --> persona scores + word-level outcomes
    |
    v
Learning controller --> creator_policy.json --> next news day
```

The LLM is used for language understanding and solving. Python enforces the structural rules, information boundaries, scoring, date checks, and policy updates. The learning method is a **bounded feedback controller**, not model fine-tuning or a conventional RL training run.

## Requirements

- Python 3.12 recommended (3.12–3.13 supported)
- An OpenAI-compatible Chat Completions API key for live training and final generation
- Internet access for GDELT, RSS feeds, article extraction, and the LLM API

The code uses `requests` directly for the LLM endpoint. By default it uses `https://api.openai.com/v1` and model `gpt-4.1-mini`. `trafilatura` provides cleaner article extraction when installed; a basic Python standard-library fallback is included for testing and sites where that package is unavailable.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Open `.env` and add your API key:

```text
OPENAI_API_KEY=your_real_key_here
OPENAI_MODEL=gpt-4.1-mini
# Optional for an OpenAI-compatible provider:
# OPENAI_BASE_URL=https://api.openai.com/v1
```

Do not commit `.env` or share your API key. `.env` is git-ignored.

On macOS/Linux, create and activate a virtual environment with `python3.12 -m venv .venv` and `source .venv/bin/activate`.

## Commands

### 1. Offline smoke test

```bash
python -m crossword_agent.main demo
```

This exercises the player game engine and output serialization using the assignment's fictional starter sample. It does not call the news provider or LLM and does not count as an assignment training/final run.

### 2. Run the five training rounds

```bash
python -m crossword_agent.main train
```

The default five dates are in `config/training_dates.json` and `config/settings.json` (December 26–30, 2026). One invocation runs all five rounds. Do not edit prompts, code, or policy settings between rounds.

Each round writes:

```text
outputs/training/round_01/
  news_articles.json
  verified_candidates.json
  puzzle.json
  plays_detailed.json
  metrics.json
  policy_before.json
  policy_after.json
  learning_report.json
```

At the end, `outputs/learned_policy.json` contains the updated policy and `outputs/improvement_log.md` contains a program-generated entry for each round.

The training process intentionally fails rather than substituting fake stories if it cannot collect enough date-verified articles or construct a valid crossword. If that happens, inspect the error and source/cache records; do not silently change publication dates. GDELT article discovery plus concurrent article retrieval can take a few minutes depending on source-site response times.

You may override the five dates before starting a new experiment:

```bash
python -m crossword_agent.main train --dates 2026-12-26,2026-12-27,2026-12-28,2026-12-29,2026-12-30
```

Exactly five distinct dates are required, and they must not overlap the configured final dates.

### 3. Generate the three final puzzles

```bash
python -m crossword_agent.main final
```

This requires a completed training run. The default final dates are December 31, 2026, January 1, 2027, and January 2, 2027. The final policy is frozen; final evaluation does not update it. The January 1 and January 2 puzzles can only be generated once that day's news is actually available.

To additionally compare the initial policy and learned policy on the same held-out dates (more API calls):

```bash
python -m crossword_agent.main final --compare-baseline
```

The three submission files are written to `outputs/final/final-1.json`, `final-2.json`, and `final-3.json`. The run also refreshes `reports/design_decisions.md` and `outputs/design_report.md` with the actual training history and any paired comparison results.

### 4. Validate final files with the supplied checker

```bash
python -m crossword_agent.main validate
```

Or call the unchanged starter checker directly:

```bash
python check_puzzle.py outputs/final/final-1.json outputs/final/final-2.json outputs/final/final-3.json
```

A final JSON must pass the supplied checker before submission.

### 5. Run tests

```bash
pytest
```

## How the player simulation works

The creator's internal puzzle contains answers, sources, and candidate metadata. The player is passed a separate allowlisted game view containing:

- the masked grid (`#` for blocks and `.` for unrevealed cells),
- clue IDs, clues, directions and answer lengths,
- all news headlines,
- full article text only for the persona's permitted topic,
- crossing letters revealed by previously solved words.

The player is never passed the solution grid, `answer`, word source mapping, or creator candidate records. It has no cross-puzzle memory. A correct answer reveals letters and resets the consecutive-miss counter; an incorrect or blank answer increments it. The game engine stops at the persona's configured miss limit.

The same fixed player prompt/model settings are used for all rounds. Only the creator policy changes.

## How learning works

The initial policy is `config/initial_policy.json`. The learning controller consumes only recorded player outcomes and puzzle metadata. It updates:

- topic candidate weights based on the matching persona's distance from the 5–6 target,
- clue directness by topic based on word-level solve rates,
- minimum answer familiarity based on average score,
- headline-support preference using non-preferred personas' results,
- crossing preference based on overall difficulty.

All values are bounded. The update is persisted after each round and fed into the next creator run. Grid requirements (9x9, exactly 8 connected entries) and player configurations are never relaxed or learned away.

This is adaptive policy learning, not fine-tuning. The README and report should describe it accurately.

## News provenance and date handling

- The requested news date is interpreted in `Asia/Kolkata`.
- GDELT is used for article discovery; its `seendate` is not treated as proof of publication date.
- Article metadata is used to verify publication date. RSS entries may provide explicit publication-date evidence when page metadata is absent; if page metadata conflicts, the article is rejected.
- The source publication date written to the puzzle must equal `news_date`.
- If too few articles can be verified, the system stops instead of inventing sources or reusing news from another day.

## Submission checklist

- [ ] GitHub repository with setup/run instructions
- [ ] `outputs/final/final-1.json`
- [ ] `outputs/final/final-2.json`
- [ ] `outputs/final/final-3.json`
- [ ] All three final JSON files pass `check_puzzle.py`
- [ ] `outputs/improvement_log.md` has five automatically generated round entries
- [ ] `reports/design_decisions.md` (automatically refreshed after final evaluation with the actual measured results)
- [ ] `.env` and API keys are not committed

Email `supan@godubdub.com` from the address used to apply, with subject:

```text
Crossword Assignment - Your Full Name
```

Attach/include the repository link, three puzzle JSON files, improvement log, and one-page design note.

## Known limitations to discuss honestly

- An LLM-simulated player is not a real person. It has a different prior knowledge base, may interpret clues differently, and does not reproduce human trial-and-error perfectly.
- Headline/article extraction depends on publisher markup, robots rules, and network availability. The program rejects stories whose date cannot be verified instead of guessing.
- The feedback controller is deliberately simple and interpretable. Five rounds provide a small learning sample; measured changes should be reported without claiming statistical certainty.
- The current grid search is bounded. Some sets of eight words may not fit in 9x9; the creator should collect more candidates and retry rather than return an invalid grid.

## Candidate-pipeline diagnostics

If training stops because fewer than eight candidate answers are eligible, the current round folder now contains `candidate_diagnostics.json`. It reports separate counts for:

- candidates returned by the LLM;
- candidates that passed strict source/date/evidence checks;
- candidates removed by the recognizability threshold;
- duplicate answers removed;
- exact reasons why source candidates were rejected.

This distinction matters: the candidate selector applies both the recognizability policy and answer deduplication after source verification. The terminal error reports these stages separately. Do not relax publication-date or evidence checks to make the count reach eight; collect more distinct, date-verified articles or improve candidate extraction instead.
