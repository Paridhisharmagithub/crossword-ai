# Crossword AI Agent

A Python implementation of the dubdub AI Engineer assignment: a news-grounded crossword creator, three fixed player personas, deterministic evaluation, and a creator policy that updates automatically from player outcomes.

> **Important:** `sample_puzzle.json` supplied with the assignment is explicitly described as fictional. The `demo` command uses it only for an offline smoke test. Never submit demo outputs as real-news puzzles.

## What the system does

1. Collects date-specific news using GNews and configured RSS feeds (GDELT is optional).
2. Extracts article text and retains only stories with a date verified from article metadata or an explicit RSS publication date.
3. Uses an LLM to extract answer candidates, write clues, and provide verbatim evidence excerpts.
4. Deterministically rejects unsupported answers, invalid dates, unsupported topics, malformed answers, and clues that contain their answer.
5. Uses a Python backtracking/beam-search crossword builder to fit exactly eight connected entries into a 9x9 grid.
6. Runs the same puzzle through three fixed Gemini-planned player personas. Each gets every headline and full extracted article text only for its permitted topic. A single planning call per persona produces ranked, evidence-quoted guesses; the player receives no answer key.
7. Scores guesses in Python, including consecutive-miss limits and crossing-letter reveals.
8. Updates the creator's persistent policy after each training round. The player personas and prompts remain fixed.
9. Writes the five-round improvement log and three final JSON puzzles in the assignment's format.

## Architecture

```text
GNews + RSS (GDELT optional)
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
- A Gemini API key used through Gemini's OpenAI-compatible Chat Completions endpoint
- A GNews API key for date-filtered historical news discovery
- Internet access for GNews, RSS feeds, publisher-page extraction, and the LLM API

The code uses `requests` with Gemini's OpenAI-compatible endpoint. `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL` remain the established environment variable names. `trafilatura` provides cleaner article extraction when installed; a standard-library fallback is included for testing and sites where that package is unavailable.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Open `.env` and configure both the LLM provider and GNews:

```text
# Gemini through its OpenAI-compatible interface
OPENAI_API_KEY=your_gemini_api_key
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=gemini-3.5-flash-lite
PLAYER_MODE=llm_plan

# GNews for historical news discovery
GNEWS_API_KEY=your_gnews_api_key
GNEWS_FREE_PLAN=true
GNEWS_LANGUAGE=en
GNEWS_COUNTRY=
GNEWS_MAX_ARTICLES_PER_REQUEST=10
GNEWS_PAGES_PER_TOPIC=2
GNEWS_REQUIRE_FULL_TEXT=true

NEWS_MIN_ARTICLES=12
NEWS_TARGET_ARTICLES=24
NEWS_MAX_TOTAL_ARTICLES=24
NEWS_CACHE_ENABLED=true
GDELT_ENABLED=false
LLM_TPM_LIMIT=8000
LLM_TPM_SAFETY_MARGIN=0.20
LLM_DAILY_REQUEST_BUDGET=400
GNEWS_MIN_REQUEST_INTERVAL_SECONDS=1.2
```

Keep your actual `.env` private; it is git-ignored. Never paste either API key into source code or a chat. `GNEWS_COUNTRY` is a source-country filter, not a filter on the story's subject. Leave it blank for wider international coverage; set it to `in` to prefer India-based publishers.

The GNews Free plan currently has a 100-request/day quota, up to 10 articles per request, a 12-hour data delay, a 30-day historical window, and 250-character API content excerpts. The application fetches original publisher pages separately and, by default, admits only stories with extractable full text into the shared player corpus; it does not treat the 250-character API excerpt as a full article. See [GNews Search endpoint](https://gnews.io/docs/search-endpoint), [Article Availability](https://gnews.io/docs/article-availability), and [Pricing](https://gnews.io/pricing).

On macOS/Linux, create and activate a virtual environment with `python3.12 -m venv .venv` and `source .venv/bin/activate`.

## Commands

### 1. Offline smoke test

```bash
python -m crossword_agent.main demo
```

This exercises the player game engine and output serialization using the assignment's fictional starter sample. It does not call the news provider or LLM and does not count as an assignment training/final run.

### 2. Check the news source before spending LLM tokens

```bash
python -m crossword_agent.main news-check --date 2026-12-26
```

This runs GNews/RSS discovery, verifies dates, extracts publisher pages, saves diagnostics, and makes no LLM calls. It also caches a successful date collection. Use `--refresh` to bypass a successful cache:

```bash
python -m crossword_agent.main news-check --date 2026-12-26 --refresh
```

Diagnostics and cached articles are written under `outputs/news_check/` and `data/cache/news/` respectively. A failed/insufficient collection is not cached.

### 3. Run the five training rounds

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

Successful LLM responses and successful date-verified news collections are cached. Training state is recorded in `outputs/training/manifest.json`; resume after an interrupted round with:

```bash
python -m crossword_agent.main train --resume
```

To deliberately discard training rounds and restart from the initial policy:

```bash
python -m crossword_agent.main train --reset
```

The player makes one plan call for each persona per puzzle (three total). Each hypothesis cites a `source_id` and an `evidence_scope` that Python checks against that persona's accessible headlines and full articles. Quotes are optional diagnostics and do not gate guesses. Gemini requests are paced by the configured minimum interval to stay under low-tier request limits.

### 4. Generate the three final puzzles

```bash
python -m crossword_agent.main final
```

This requires a completed training run. The default final dates are December 31, 2026, January 1, 2027, and January 2, 2027. The final policy is frozen; final evaluation does not update it. The January 1 and January 2 puzzles can only be generated once that day's news is actually available.

To additionally compare the initial policy and learned policy on the same held-out dates (more API calls):

```bash
python -m crossword_agent.main final --compare-baseline
```

The three submission files are written to `outputs/final/final-1.json`, `final-2.json`, and `final-3.json`. The run also refreshes `reports/design_decisions.md` and `outputs/design_report.md` with the actual training history and any paired comparison results.

### 5. Validate final files with the supplied checker

```bash
python -m crossword_agent.main validate
```

Or call the unchanged starter checker directly:

```bash
python check_puzzle.py outputs/final/final-1.json outputs/final/final-2.json outputs/final/final-3.json
```

A final JSON must pass the supplied checker before submission.

### 6. Run tests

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

Clue verification separately records whether the answer and clue are supported by the article and whether the clue can be answered from the public headline. Body-dependent clues are accessible only to a persona allowed to read that topic; `other` full text is unavailable to all three. Candidate subset ranking uses these counts as a soft signal alongside factual quality, recognizability, crossings, topic diversity and source diversity.

## How learning works

The initial policy is `config/initial_policy.json`. The learning controller consumes only recorded player outcomes and puzzle metadata. It updates:

- topic candidate weights based on the matching persona's distance from the 5–6 target,
- clue directness by topic based on word-level solve rates,
- minimum answer familiarity based on average score,
- headline-support preference using non-preferred personas' results,
- persona-accessible clue counts and headline-answerable versus body-dependent outcomes,
- crossing preference based on overall difficulty.

Each learning report also records per-word solve rates, player plan coverage, accepted hypotheses, blank and incorrect guesses, exhausted miss limits, and source-access validation failures. Protocol-invalid player simulations are rejected before policy update.

All values are bounded. The update is persisted after each round and fed into the next creator run. Grid requirements (9x9, exactly 8 connected entries) and player configurations are never relaxed or learned away.

This is adaptive policy learning, not fine-tuning. The README and report should describe it accurately.

## News provenance and date handling

- The requested news date is interpreted in `Asia/Kolkata`.
- GNews and configured RSS feeds provide discovery; GNews query categories are weak topic hints, and publication dates are checked against the publisher page when available.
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
