# Crossword candidate/grid diagnosis patch

This patch addresses the Round 1 candidate-pool problems found in the uploaded debug snapshot. It intentionally does **not** modify the grid placement algorithm or weaken the assignment's 9x9 / exactly-8-connected-words requirements.

## Files replaced

- `src/crossword_agent/creator/candidate_generator.py`
- `src/crossword_agent/creator/candidate_selector.py`
- `src/crossword_agent/creator/service.py`
- `src/crossword_agent/models/schemas.py`
- `src/crossword_agent/news/normalizer.py`
- `tests/test_candidate_compatibility.py`
- `tests/test_llm_controls.py`
- `tests/test_news_and_creator.py`

## What changes

1. Candidate extraction asks the model to produce multiple distinct, source-supported options per article when the article genuinely supports them, while preferring compact 3-7 letter answers and using 8-9 letter answers selectively. It does not invent candidates or force a topic quota.
2. Candidate selection now distinguishes `headline_answerable=None` (not checked yet) from `False` (checked and not answerable from the headline). Persona-accessibility bonuses are withheld until the clue verifier has made that determination.
3. Selection diagnostics are recorded both before and after clue verification, including topic counts, answer-length counts, and headline-answerability coverage.
4. Topic classification no longer treats the phrase `Boxing Day` as evidence of the sport of boxing. It uses more specific boxing terms and adds retail/consumer-sales cues for current-affairs classification.
5. Regression tests cover the unknown-vs-false accessibility distinction, compact-answer preference, and Boxing Day / actual boxing classification.

## Apply on Windows

From the project root, first keep a copy of your current source files (or commit your current working tree), then extract this ZIP into the project root and allow it to replace the listed files:

```powershell
Expand-Archive -LiteralPath .\crossword-candidate-grid-fix.zip -DestinationPath . -Force
```

Activate your existing virtual environment and run:

```powershell
pytest -q
```

Then check topic classification/news collection for the cached Round 1 date:

```powershell
python -m crossword_agent.main news-check --date 2026-12-26
```

This command should not call the LLM, but it may consult your configured news providers depending on cache/provider behavior. Confirm the saved diagnostics show Boxing Day retail stories under `current_affairs`, and inspect the topic counts before starting training.

Do **not** delete your prior five-round backup, your news cache, your Gemini response cache, or your `.env` file. Do not run the five-round training again until the tests and news-check pass and you are ready to spend the LLM quota.

## Validation performed for this patch

- 40 focused creator/player/learning/grid tests passed in the isolated snapshot.
- 1 focused candidate-generator prompt/telemetry test passed.
- The supplied fictional sample passed the official `check_puzzle.py` checker.
- No live Gemini call was made for this patch validation.
- The complete test suite was not validated end-to-end in this environment; run `pytest -q` locally.
