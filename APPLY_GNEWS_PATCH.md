# Apply the consolidated GNews integration patch

This is a small source patch, not a replacement project ZIP.

## Files included

- `src/crossword_agent/news/gnews.py` — new GNews Search API adapter.
- `src/crossword_agent/news/provider.py` — GNews-first collection, RSS supplementation, optional GDELT, diagnostics, and successful-date cache.
- `src/crossword_agent/config.py` — reads GNews and news-pipeline settings from `.env`.
- `src/crossword_agent/main.py` — adds `news-check` command; it does not call the LLM.
- `tests/test_gnews_provider.py` — mocked tests for request caps, date handling, source-date conflicts, publisher text, and missing API key.
- `README.md` — refreshed project setup and news-source documentation (optional to replace your current README).
- `GNEWS_ENV_ADDITIONS.txt` — copy these lines into your existing `.env`; do not replace your Groq settings.

## Apply on Windows

1. Back up the existing project folder.
2. Extract this ZIP directly into your existing `crossword-ai` project root, preserving folders. Allow Windows to replace the four matching Python files and add the new files.
3. Keep your existing `.env`, `.venv`, `config/settings.json`, `config/personas.json`, training dates, final dates, and starter checker/sample. This patch does not require replacing those files.
4. Add the contents of `GNEWS_ENV_ADDITIONS.txt` to the bottom of your existing `.env`, then replace the placeholder with your GNews key. Keep the Groq LLM settings already in `.env`.
5. Run tests and then the news-only check shown below.

## Verify without spending Groq tokens

```powershell
pytest -q
python -m crossword_agent.main news-check --date 2026-12-26
```

The news check calls news providers and fetches publisher pages, but it makes no LLM calls. It writes:

- `outputs/news_check/2026-12-26/news_diagnostics.json`
- `outputs/news_check/2026-12-26/news_articles.json` on success
- `data/cache/news/2026-12-26.json` on success

A successful date collection is cached. The training pipeline reuses that cache. If you deliberately want to query providers again, use `--refresh`.

## Then train

```powershell
python -m crossword_agent.main train
```

## Provider behavior and safeguards

- GNews Search is the primary date-filtered discovery source.
- The publisher page is fetched separately. GNews Free's 250-character API excerpt is not called full article text.
- GNews `publishedAt` is interpreted as UTC and converted to the Asia/Kolkata calendar date.
- If the publisher page exposes a conflicting publication date, the article is rejected.
- BBC RSS is supplemental. GDELT is disabled by default because the previous diagnostics showed upstream HTTP 429 responses; it can be enabled explicitly with `GDELT_ENABLED=true` if needed.
- No synthetic stories or guessed publication dates are introduced.
- On GNews Free, a full calendar day is not available until its end is at least 12 hours old. For the January 2, 2027 final puzzle, run final evaluation after approximately 12:05 PM IST on January 3, 2027.
- GNews Free currently allows 100 requests/day, up to 10 articles/request, the last 30 days of historical data, a 12-hour delay, and 250-character API content. The application requests up to two pages for each of four topics (maximum eight GNews requests per date), balances the collected stories across topics, caps the creator input at 16 articles to control LLM usage, then caches successful collections.

Official docs: https://gnews.io/docs/search-endpoint, https://gnews.io/docs/article-availability, https://gnews.io/docs/json-response, https://gnews.io/pricing
