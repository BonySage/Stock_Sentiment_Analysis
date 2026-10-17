'''
Keeps the database current. Two jobs:

    prices  - closing prices from yfinance for the stocks, their sector ETFs and SPY
    news    - new Alpha Vantage articles for each stock, scored with FinBERT

    python -m live_pipeline.automation          # both (what the GitHub Action runs)
    python -m live_pipeline.automation prices   # just prices (fast, no API key needed)
    python -m live_pipeline.automation news     # just news

Run these from the project folder, so data.py can be imported.

In live mode (data.DATA_END = None) the dashboard (app.py) calls the same
functions from its "Update now" button, so a button click and the scheduled
job do exactly the same thing.
Every run is recorded in the `update_runs` table, which the dashboard shows.
'''

import os
import sqlite3
import sys
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

import data
from live_pipeline import backfill

PRICE_START = "2025-12-15"     # a little before the news starts, so the first day has a previous close
PRICE_OVERLAP_DAYS = 7         # re-download the last week, in case yfinance corrected a close
NEWS_MAX_CALLS = int(os.getenv("NEWS_MAX_CALLS", "20"))   # free tier: 25 calls a day


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_tables(conn):
    backfill.create_tables(conn)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS prices (
            date TEXT, symbol TEXT, close REAL,
            PRIMARY KEY (date, symbol)
        );
        CREATE TABLE IF NOT EXISTS update_runs (
            job TEXT,               -- prices or news
            finished_at TEXT,       -- UTC
            status TEXT,            -- ok, partial, failed
            message TEXT
        );
        """
    )


def record_run(conn, job, status, message):
    conn.execute("INSERT INTO update_runs VALUES (?, ?, ?, ?)", (job, now_utc(), status, message))
    conn.commit()


# ---------------- prices ----------------

def last_finished_session():
    '''Today's date in New York if the 4pm close has passed, otherwise yesterday's.

    A close downloaded during trading hours is just the latest price, so it is
    left out until the session is over.
    '''
    ny = pd.Timestamp.now(tz="America/New_York")
    day = ny.normalize().tz_localize(None)
    return day if ny.hour >= 16 else day - pd.Timedelta(days=1)


def update_prices(conn, log=print):
    '''Download any missing closing prices. Returns a one-line summary.'''
    create_tables(conn)
    symbols = sorted(set(data.TICKERS) | set(data.BENCHMARKS.values()) | {data.MARKET})
    cutoff = last_finished_session()
    added, failed = 0, []
    for symbol in symbols:
        last = conn.execute("SELECT MAX(date) FROM prices WHERE symbol = ?", (symbol,)).fetchone()[0]
        start = (pd.Timestamp(last) - pd.Timedelta(days=PRICE_OVERLAP_DAYS)).strftime("%Y-%m-%d") \
            if last else PRICE_START
        try:
            df = yf.download(symbol, start=start, auto_adjust=True, progress=False)
        except Exception as e:
            failed.append(symbol)
            log(f"{symbol}: download failed ({e})")
            continue
        if df.empty:
            failed.append(symbol)
            log(f"{symbol}: no data returned")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        closes = df["Close"].dropna()
        closes = closes[closes.index <= cutoff]
        rows = [(d.strftime("%Y-%m-%d"), symbol, float(c)) for d, c in closes.items()]
        new = sum(1 for r in rows if last is None or r[0] > last)
        conn.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?)", rows)
        conn.commit()
        added += new
        if rows:
            log(f"{symbol}: up to {rows[-1][0]} ({new} new day{'s' if new != 1 else ''})")

    if failed and len(failed) == len(symbols):
        status, message = "failed", "yfinance returned no data (network problem?)"
    elif failed:
        status, message = "partial", f"{added} new closes; no data for {', '.join(failed)}"
    else:
        latest = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
        status, message = "ok", f"{added} new closes; latest close is {pd.Timestamp(latest):%a %b %d}"
    record_run(conn, "prices", status, message)
    return status, message


# ---------------- news ----------------

def update_news(conn, api_key=None, max_calls=NEWS_MAX_CALLS, log=print):
    '''Fetch new Alpha Vantage articles and score them with FinBERT. Returns a one-line summary.

    Uses backfill.py's date windows: each ticker continues from the last day it
    finished, one day-or-month window per API call, up to the start of today (UTC).
    '''
    create_tables(conn)
    load_dotenv()
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        status, message = "failed", "API_KEY is not set (add it to .env or the GitHub secret)"
        record_run(conn, "news", status, message)
        return status, message

    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for ticker in data.TICKERS:
        backfill.plan_windows(conn, ticker, today)
    conn.commit()

    calls, articles, stopped = 0, 0, None
    while calls < max_calls:
        window = backfill.next_window(conn)
        if window is None:
            break
        ticker, time_from, time_to = window
        calls += 1
        try:
            before = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
            backfill.process_window(conn, ticker, time_from, time_to, api_key)
            articles += conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] - before
        except backfill.QuotaExhausted as e:
            stopped = str(e)
            break
        except RuntimeError as e:
            # One bad window: mark it failed so it can't block every ticker behind it
            backfill.log_error(str(e))
            conn.execute(
                """UPDATE backfill_windows SET status = 'failed', fetched_at = ?
                   WHERE ticker = ? AND time_from = ? AND time_to = ?""",
                (now_utc(), ticker, time_from, time_to),
            )
            conn.commit()

    if articles:
        log(f"Scoring {articles} new articles with FinBERT...")
        backfill.score_new_articles(conn)

    pending = conn.execute(
        "SELECT COUNT(*) FROM backfill_windows WHERE status = 'pending' AND ticker IN (%s)"
        % ",".join("?" * len(data.TICKERS)), data.TICKERS,
    ).fetchone()[0]

    if stopped and "premium" in stopped.lower():
        status = "failed"
        message = ("Alpha Vantage now treats news as a premium endpoint for this API key, "
                   "so no articles could be fetched")
    elif stopped:
        status = "partial"
        message = f"{articles} new articles; out of Alpha Vantage calls for today ({pending} windows left)"
    elif pending:
        status = "partial"
        message = f"{articles} new articles in {calls} calls; {pending} windows left for the next run"
    else:
        status = "ok"
        message = f"{articles} new articles; news is up to date"
    if status == "failed":
        backfill.log_error(f"news update: {message}")
    record_run(conn, "news", status, message)
    log(message)
    return status, message


# ---------------- status for the dashboard ----------------

def freshness(conn):
    '''Latest price date and latest article per ticker, plus the last run of each job.'''
    create_tables(conn)
    rows = []
    for ticker in data.TICKERS:
        price = conn.execute("SELECT MAX(date) FROM prices WHERE symbol = ?", (ticker,)).fetchone()[0]
        news = conn.execute(
            """SELECT MAX(a.time_published) FROM articles a
               JOIN article_tickers t ON t.url = a.url WHERE t.ticker = ?""",
            (ticker,),
        ).fetchone()[0]
        rows.append({"ticker": ticker, "latest_price": price, "latest_article": news})
    runs = {}
    for job in ("prices", "news"):
        runs[job] = conn.execute(
            """SELECT finished_at, status, message FROM update_runs
               WHERE job = ? ORDER BY finished_at DESC LIMIT 1""",
            (job,),
        ).fetchone()
    return pd.DataFrame(rows), runs


def main(jobs):
    with sqlite3.connect(data.DB_PATH) as conn:
        results = {}
        if "prices" in jobs:
            print("--- prices ---")
            results["prices"] = update_prices(conn)
        if "news" in jobs:
            print("--- news ---")
            results["news"] = update_news(conn)
    for job, (status, message) in results.items():
        print(f"{job}: {status} - {message}")
    # Only a total price failure fails the job: news being premium-only shouldn't
    # stop the scheduled run from committing fresh prices
    return 1 if results.get("prices", ("ok",))[0] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["prices", "news"]))
