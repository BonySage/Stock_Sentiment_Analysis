''' This python file is created to get the data from the Jan 2026.

    python -m live_pipeline.backfill        (run from the project folder)

Each run makes at most MAX_CALLS Alpha Vantage requests. The database remembers
which date windows are finished, so each run continues where the last one stopped.

Order of work: all of AAPL's history first (newest month first), then MU, and so on.
Once a ticker's history is complete, each later run fetches just the previous
day for it, so the archive keeps growing with complete days.
'''

import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv



TICKERS = ["AAPL", "MU", "NVDA"]   # finished in this order (SNDK and SPCX dropped: too little news)
BACKFILL_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
LIMIT = 1000                   # most articles Alpha Vantage returns per call
RELEVANCE_THRESHOLD = 0.5
MAX_CALLS = int(os.getenv("BACKFILL_MAX_CALLS", "18"))   # free plan: 25 calls a day, so a few stay spare
HERE = Path(__file__).resolve().parent
DB_PATH = os.getenv("DB_PATH", str(HERE.parent / "sentiment_stock.db"))
ERROR_LOG = HERE / "pipeline_errors.log"
# Free plan: 5 calls a minute, so 15 s apart. Paid plans allow more: lower it with the env var.
SECONDS_BETWEEN_CALLS = float(os.getenv("AV_SECONDS_BETWEEN_CALLS", "15"))
AV_TIME = "%Y%m%dT%H%M"        # Alpha Vantage's time_from / time_to format
URL = "https://www.alphavantage.co/query"


class QuotaExhausted(Exception):
    """Alpha Vantage says we're out of calls for now."""


_finbert = None


def finbert():
    # Loaded only when there is something to score
    global _finbert
    if _finbert is None:
        from transformers import pipeline
        _finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    return _finbert


def log_error(message):
    with open(ERROR_LOG, "a") as log:
        log.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} backfill: {message}\n")
    print(f"ERROR: {message}")


# ---------------- database ----------------

def create_tables(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS articles (
            url TEXT PRIMARY KEY,
            title TEXT,
            summary TEXT,
            time_published TEXT,          -- UTC, 'YYYY-MM-DD HH:MM:SS'
            source TEXT,
            authors TEXT,                 -- JSON list
            topics TEXT,                  -- JSON list
            overall_sentiment_score REAL,
            overall_sentiment_label TEXT,
            finbert_label TEXT,
            finbert_score REAL            -- signed: +positive, -negative, 0 neutral
        );
        CREATE TABLE IF NOT EXISTS article_tickers (
            url TEXT,
            ticker TEXT,
            relevance_score REAL,
            ticker_sentiment_score REAL,
            ticker_sentiment_label TEXT,
            PRIMARY KEY (url, ticker)
        );
        CREATE TABLE IF NOT EXISTS backfill_windows (
            ticker TEXT,
            time_from TEXT,
            time_to TEXT,
            status TEXT,                  -- pending, done, split
            articles_returned INTEGER,
            fetched_at TEXT,
            PRIMARY KEY (ticker, time_from, time_to)
        );
        CREATE TABLE IF NOT EXISTS daily_sentiment_price (
            date TEXT,
            ticker TEXT,
            alpha_vantage_avg REAL,
            finbert_avg REAL,
            article_count INTEGER,
            close_price REAL,
            PRIMARY KEY (date, ticker)
        );
        """
    )


def plan_windows(conn, ticker, today):
    """Add month-long windows from where this ticker left off up to the start of today."""
    last = conn.execute(
        "SELECT MAX(time_to) FROM backfill_windows WHERE ticker = ?", (ticker,)
    ).fetchone()[0]
    start = (
        datetime.strptime(last, AV_TIME).replace(tzinfo=timezone.utc) if last else BACKFILL_START
    )
    while start < today:
        next_month = (start.replace(day=1) + timedelta(days=32)).replace(day=1)
        end = min(next_month, today)
        conn.execute(
            "INSERT OR IGNORE INTO backfill_windows VALUES (?, ?, ?, 'pending', NULL, NULL)",
            (ticker, start.strftime(AV_TIME), end.strftime(AV_TIME)),
        )
        start = end


def next_window(conn):
    """The next unfinished window: first ticker in the list first, newest month first."""
    for ticker in TICKERS:
        row = conn.execute(
            """SELECT time_from, time_to FROM backfill_windows
                WHERE ticker = ? AND status = 'pending'
                ORDER BY time_from DESC LIMIT 1""",
            (ticker,),
        ).fetchone()
        if row:
            return ticker, row[0], row[1]
    return None


# ---------------- fetching ----------------

def fetch_window(ticker, time_from, time_to, api_key):
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ticker,
        "time_from": time_from,
        "time_to": time_to,
        "limit": LIMIT,
        "sort": "EARLIEST",
        "apikey": api_key,
    }
    try:
        response = requests.get(URL, params=params, timeout=60)
        data = response.json()
    except (requests.exceptions.RequestException, ValueError):
        # The request URL contains the API key, so don't print the original error
        raise RuntimeError(f"network error fetching {ticker} {time_from}-{time_to}") from None
    finally:
        time.sleep(SECONDS_BETWEEN_CALLS)

    message = data.get("Note") or data.get("Information") or data.get("Error Message")
    if message:
        lower = message.lower()
        # Account-level problems: every other window would fail the same way, so stop the run
        if "rate limit" in lower or "call frequency" in lower or "premium" in lower:
            raise QuotaExhausted(message)
        if "no articles" in lower:
            return []
        raise RuntimeError(f"Alpha Vantage said for {ticker} {time_from}: {message}")
    return data.get("feed", [])


def save_feed(conn, feed):
    for article in feed:
        url = article.get("url")
        if not url:
            continue
        published = datetime.strptime(article["time_published"], "%Y%m%dT%H%M%S")
        # INSERT OR IGNORE keeps any FinBERT score already stored for this article
        conn.execute(
                """INSERT OR IGNORE INTO articles
                (url, title, summary, time_published, source, authors, topics,
                    overall_sentiment_score, overall_sentiment_label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                url,
                article.get("title"),
                article.get("summary"),
                published.strftime("%Y-%m-%d %H:%M:%S"),
                article.get("source"),
                json.dumps(article.get("authors", [])),
                json.dumps(article.get("topics", [])),
                float(article.get("overall_sentiment_score", 0)),
                article.get("overall_sentiment_label"),
            ),
        )
        # Every ticker the article mentions, not just the one we searched for
        for ts in article.get("ticker_sentiment", []):
            conn.execute(
                "INSERT OR REPLACE INTO article_tickers VALUES (?, ?, ?, ?, ?)",
                (
                    url,
                    ts["ticker"],
                    float(ts["relevance_score"]),
                    float(ts["ticker_sentiment_score"]),
                    ts.get("ticker_sentiment_label"),
                ),
            )


def process_window(conn, ticker, time_from, time_to, api_key):
    feed = fetch_window(ticker, time_from, time_to, api_key)
    save_feed(conn, feed)
    count = len(feed)

    start = datetime.strptime(time_from, AV_TIME)
    end = datetime.strptime(time_to, AV_TIME)
    status = "done"

    if count >= LIMIT and end - start > timedelta(days=1):
        # Probably cut off at the limit: split in half and fetch each half later
        middle = start + (end - start) / 2
        middle = middle.replace(second=0, microsecond=0)
        for a, b in ((start, middle), (middle, end)):
            conn.execute(
                "INSERT OR IGNORE INTO backfill_windows VALUES (?, ?, ?, 'pending', NULL, NULL)",
                (ticker, a.strftime(AV_TIME), b.strftime(AV_TIME)),
            )
        status = "split"
    elif count >= LIMIT:
        log_error(f"{ticker} {time_from}: one day has {count}+ articles, some may be missing")
    elif count in (50, 200):
        # Exactly the default page sizes: the free tier may be capping results below LIMIT
        print(f"  WARNING: got exactly {count} articles. If this repeats, the API is "
                f"capping results and some articles are being missed.")

    conn.execute(
        """UPDATE backfill_windows SET status = ?, articles_returned = ?, fetched_at = ?
            WHERE ticker = ? AND time_from = ? AND time_to = ?""",
            (status, count, datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ticker, time_from, time_to),
    )
    conn.commit()
    print(f"{ticker} {time_from[:8]} to {time_to[:8]}: {count} articles ({status})")


# ---------------- scoring and daily table ----------------

def signed(result):
    label = result["label"].lower()
    if label == "positive":
        return result["score"]
    if label == "negative":
        return -result["score"]
    return 0.0


def score_new_articles(conn, batch_size=32):
    rows = conn.execute(
        "SELECT url, COALESCE(summary, title, '') FROM articles WHERE finbert_label IS NULL"
    ).fetchall()
    if not rows:
        return
    print(f"Scoring {len(rows)} new articles with FinBERT...")
    model = finbert()
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        results = model([text for _, text in batch], truncation=True, batch_size=batch_size)
        conn.executemany(
            "UPDATE articles SET finbert_label = ?, finbert_score = ? WHERE url = ?",
            [(r["label"].lower(), signed(r), url) for (url, _), r in zip(batch, results)],
        )
        conn.commit()


def rebuild_daily(conn, ticker, today):
    """Recompute daily averages for this ticker from stored articles, add prices, save."""
    first = BACKFILL_START.date()
    last = (today - timedelta(days=1)).date()   # only complete days: today is fetched on the next run
    daily = pd.read_sql(
            """SELECT date(a.time_published) AS date,
                    AVG(t.ticker_sentiment_score) AS alpha_vantage_avg,
                    AVG(a.finbert_score) AS finbert_avg,
                    COUNT(*) AS article_count
            FROM article_tickers t JOIN articles a ON a.url = t.url
            WHERE t.ticker = ? AND t.relevance_score >= ?
                AND a.finbert_score IS NOT NULL
                AND date(a.time_published) BETWEEN ? AND ?
            GROUP BY date(a.time_published)""",
        conn,
        params=(ticker, RELEVANCE_THRESHOLD, first.isoformat(), last.isoformat()),
    )
    if daily.empty:
        return

    prices = yf.download(ticker, start=first.isoformat(),
                        end=(last + timedelta(days=1)).isoformat(), progress=False)
    if prices.empty:
        log_error(f"{ticker}: no price data returned")
        return
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)
    prices = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in prices.index],
        "close_price": prices["Close"].to_numpy(),
    })

    merged = daily.merge(prices, on="date", how="inner")
    conn.executemany(
        """INSERT OR REPLACE INTO daily_sentiment_price
           (date, ticker, alpha_vantage_avg, finbert_avg, article_count, close_price)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [(r.date, ticker, float(r.alpha_vantage_avg), float(r.finbert_avg),
          int(r.article_count), float(r.close_price)) for r in merged.itertuples()],
    )
    conn.commit()
    print(f"{ticker}: daily table now has {len(merged)} trading days from the archive")


def print_progress(conn):
    for ticker in TICKERS:
        done, total = conn.execute(
            """SELECT SUM(status = 'done'), SUM(status != 'split')
               FROM backfill_windows WHERE ticker = ?""",
            (ticker,),
        ).fetchone()
        articles = conn.execute(
            "SELECT COUNT(*) FROM article_tickers WHERE ticker = ?", (ticker,)
        ).fetchone()[0]
        print(f"  {ticker}: {done or 0}/{total or 0} windows done, {articles} articles stored")


# ---------------- main ----------------

def main():
    load_dotenv()
    api_key = os.getenv("API_KEY")
    if not api_key:
        log_error("API_KEY is not set")
        return

    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    with sqlite3.connect(DB_PATH) as conn:
        create_tables(conn)
        for ticker in TICKERS:
            plan_windows(conn, ticker, today)
        conn.commit()

        calls = 0
        touched = set()
        while calls < MAX_CALLS:
            window = next_window(conn)
            if window is None:
                print("Nothing left to fetch.")
                break
            ticker, time_from, time_to = window
            calls += 1
            try:
                process_window(conn, ticker, time_from, time_to, api_key)
                touched.add(ticker)
            except QuotaExhausted as e:
                log_error(f"stopping this run: {e}")
                break
            except RuntimeError as e:
                # A problem with this one window: mark it failed and move on, so one bad
                # window can't block every ticker behind it forever
                log_error(str(e))
                conn.execute(
                    """UPDATE backfill_windows SET status = 'failed', fetched_at = ?
                       WHERE ticker = ? AND time_from = ? AND time_to = ?""",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     ticker, time_from, time_to),
                )
                conn.commit()

        try:
            score_new_articles(conn)
            for ticker in touched:
                rebuild_daily(conn, ticker, today)
        except Exception as e:
            log_error(f"scoring or daily rebuild failed: {e}")

        print(f"\nUsed {calls} API calls. Progress:")
        print_progress(conn)


if __name__ == "__main__":
    main()