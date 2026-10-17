# live_pipeline: keep collecting news (optional)

> **Disclaimer.** The project itself is finished and does not need this folder.
> The dashboard and the analysis use the data collected from Jan 2 to Oct 5, 2026,
> which is already in `sentiment_stock.db`.
>
> On Oct 5, 2026 Alpha Vantage moved its news endpoint to paid plans, so this code
> **does not work with a free Alpha Vantage key any more**. It is kept for anyone
> who has a key or news API that returns articles. **If you have one, start here.**
> Nothing in this folder is maintained or scheduled.

## What is in here

| File | What it does |
|---|---|
| `automation.py` | The main entry point. `prices`: new closing prices from yfinance (the stocks, sector ETFs XLK/SOXX, SPY). `news`: new Alpha Vantage articles, scored with FinBERT. Every run is logged in the `update_runs` table. |
| `backfill.py` | Fetches news in date windows (one Alpha Vantage call per window) and remembers which windows are done, so every run continues where the last one stopped. Collected Jan to Oct 5, 2026. `automation.py` reuses it. |
| `daily_run.yml` | GitHub Actions workflow that runs `automation.py` and commits the database. A template: not active here. |
| `pipeline_errors.log` | Errors from past runs, including the "premium endpoint" replies from Oct 6. |

## Starting it again

Run every command from the **project folder** (one level up), not from inside `live_pipeline/`.

1. **Install the extra packages** (FinBERT needs torch, which is large):

   ```
   python -m pip install -r live_pipeline/requirements.txt
   ```

2. **Add your key** to a `.env` file in the project folder:

   ```
   API_KEY=your_key_here
   ```

3. **Test one run** with a few calls:

   ```
   NEWS_MAX_CALLS=3 python -m live_pipeline.automation news
   ```

   If it says "premium endpoint", the key has no news access. Look at the last
   rows of `update_runs` or `live_pipeline/pipeline_errors.log`.

4. **Catch up.** The database remembers where news stopped (Oct 5), so repeated
   runs fill the gap one window at a time:

   ```
   python -m live_pipeline.automation          # prices and news
   ```

   Free plans allow 5 calls a minute (the default 15 s pause). Paid plans can go
   faster: `AV_SECONDS_BETWEEN_CALLS=1`.

5. **Turn on live mode.** In `data.py` set `DATA_END = None`. The dashboard then
   shows everything up to the newest data, refreshes prices when it opens, and its
   sidebar gets an **Update now** button that runs the same jobs.

6. **Run it every day (optional).** Copy `daily_run.yml` to
   `.github/workflows/daily_run.yml`, add `API_KEY` as a repository secret
   (Settings > Secrets and variables > Actions), and run it once from the Actions
   tab. To schedule it, uncomment the `schedule:` lines in the file.

## Using a different news API

Only one function talks to Alpha Vantage: `fetch_window()` in `backfill.py`. It
takes a ticker and a time window and returns a list of articles. Rewrite it for
another provider and return each article in Alpha Vantage's shape, which
`save_feed()` stores:

```python
{
    "url": "...", "title": "...", "summary": "...",
    "time_published": "20261006T143000",          # UTC
    "source": "...", "authors": [...], "topics": [...],
    "overall_sentiment_score": 0.12, "overall_sentiment_label": "Neutral",
    "ticker_sentiment": [
        {"ticker": "AAPL", "relevance_score": "0.91", "ticker_sentiment_score": "0.25"},
    ],
}
```

If your API gives no sentiment scores, set them to 0 and pick **FinBERT** under
"Measure news mood with" in the dashboard: FinBERT scores every article itself
after it is saved. If it gives no relevance scores, use 1.0 for articles mainly
about the company and 0.5 for ones that only mention it. The dashboard's article
setting filters on those two levels (0.9 and 0.5).

Raise `QuotaExhausted` when the API says you are out of calls, so the run stops
cleanly and the next run picks up the same window.
