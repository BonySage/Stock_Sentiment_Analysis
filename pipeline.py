import os
import json
import time
import sqlite3

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from transformers import pipeline

load_dotenv()
api_key = os.getenv("API_KEY")

# ---------------- settings ----------------
TICKERS = ("AAPL", "MU", "NVDA", "SNDK", "SPCX")       # start with one. Add more once AAPL works.
RELEVANCE_THRESHOLD = 0.5
DB_PATH = "sentiment_stock.db"
USE_CACHE = False           # True while testing (saves API calls). Set False for the automated job.

# Load the model ONCE, not once per ticker
finbert_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")


def to_signed_score(label, score):
    if label.lower() == "positive":
        return score
    elif label.lower() == "negative":
        return -score
    else:
        return 0.0


def get_news(ticker, use_cache=False):
    cache_file = f"cache_{ticker}.json"

    if use_cache and os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            return json.load(f)

    url = (
        "https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
        f"&tickers={ticker}&limit=200&apikey={api_key}"
    )

    try:
        r = requests.get(url, timeout=30)
    except requests.exceptions.RequestException as e:
        print(f"Network error: {e}")
        return None
    
    time.sleep(15)

    if r.status_code != 200:
        print(f"Bad Status code: {r.status_code}")
        return None

    data = r.json()

    if "Note" in data or "Information" in data or "Error Message" in data:
        error_msg = data.get("Note") or data.get("Information") or data.get("Error Message")
        print(f"API error: {error_msg}")
        return None

    if len(data.get("feed", [])) == 0:
        print(f"No news found for ticker: {ticker}")
        return None

    if use_cache:
        with open(cache_file, "w") as f:
            json.dump(data, f)

    return data


def run_pipeline(ticker, conn, use_cache=False):
    print(f"\n--- {ticker} ---")

    # 1. Get the news
    data = get_news(ticker, use_cache=use_cache)
    if data is None:
        return

    # 2. Pull out this ticker's own sentiment from each article
    articles = []
    for article in data["feed"]:
        for ts in article["ticker_sentiment"]:
            if ts["ticker"] == ticker:
                articles.append({
                    "title": article["title"],
                    "summary": article["summary"],
                    "time_published": article["time_published"],
                    "source": article["source"],
                    "ticker_sentiment_score": ts["ticker_sentiment_score"],
                    "ticker_sentiment_label": ts["ticker_sentiment_label"],
                    "relevance_score": ts["relevance_score"],
                })
                break

    if not articles:
        print(f"{ticker}: no articles mention this ticker")
        return

    # 3. Build the DataFrame, fix the types, filter by relevance
    df = pd.DataFrame(articles)
    df["ticker_sentiment_score"] = df["ticker_sentiment_score"].astype(float)
    df["relevance_score"] = df["relevance_score"].astype(float)
    df["time_published"] = pd.to_datetime(df["time_published"], format="%Y%m%dT%H%M%S")

    df_filtered = df[df["relevance_score"] >= RELEVANCE_THRESHOLD].reset_index(drop=True)
    if df_filtered.empty:
        print(f"{ticker}: nothing left after the relevance filter")
        return

    # 4. FinBERT score for every summary
    finbert_scores = []
    for summary in df_filtered["summary"]:
        finbert_result = finbert_pipeline(summary, truncation=True)[0]
        finbert_scores.append(to_signed_score(finbert_result["label"], finbert_result["score"]))
    df_filtered["finbert_signed_score"] = finbert_scores

    # 5. Daily averages
    df_filtered["date"] = df_filtered["time_published"].dt.date
    daily_sentiment = df_filtered.groupby("date").agg(
        alpha_vantage_avg=("ticker_sentiment_score", "mean"),
        finbert_avg=("finbert_signed_score", "mean"),
        article_count=("title", "count"),
    ).reset_index()

    # The oldest day in a batch is usually cut off partway through the day,
    # so its average would be built from too few articles. Drop it.
    daily_sentiment = daily_sentiment.sort_values("date").iloc[1:]
    if daily_sentiment.empty:
        print(f"{ticker}: not enough days of news to use")
        return

    # 6. Prices for the same date range (yfinance's `end` is exclusive, so add a day)
    start = pd.Timestamp(daily_sentiment["date"].min())
    end = pd.Timestamp(daily_sentiment["date"].max()) + pd.Timedelta(days=1)
    price_df = yf.download(ticker, start=start, end=end, progress=False)
    if price_df.empty:
        print(f"{ticker}: no price data returned")
        return

    price_df.columns = price_df.columns.get_level_values(0)
    price_df = price_df.reset_index()
    price_df["Date"] = price_df["Date"].dt.date

    merged = pd.merge(daily_sentiment, price_df, left_on="date", right_on="Date", how="inner")
    if merged.empty:
        print(f"{ticker}: no days matched between news and prices")
        return

    # 7. Save (INSERT OR REPLACE, so re-runs never create duplicates)
    cursor = conn.cursor()
    for _, row in merged.iterrows():
        cursor.execute(
            """
            INSERT OR REPLACE INTO daily_sentiment_price
            (date, ticker, alpha_vantage_avg, finbert_avg, article_count, close_price)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(row["date"]),
                ticker,
                float(row["alpha_vantage_avg"]),
                float(row["finbert_avg"]),
                int(row["article_count"]),
                float(row["Close"]),
            ),
        )
    conn.commit()
    print(f"{ticker}: saved {len(merged)} rows")


def main():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_sentiment_price (
            date TEXT,
            ticker TEXT,
            alpha_vantage_avg REAL,
            finbert_avg REAL,
            article_count INTEGER,
            close_price REAL,
            PRIMARY KEY (date, ticker)
        )
        """
    )
    conn.commit()

    for i, ticker in enumerate(TICKERS):
        try:
            run_pipeline(ticker, conn, use_cache=USE_CACHE)
        except Exception as e:
            # One bad ticker shouldn't take down the rest of the run.
            # Logged to a file so a failure is visible even in an unattended job.
            with open("pipeline_errors.log", "a") as log:
                log.write(f"{pd.Timestamp.now()} — {ticker} failed: {e}\n")
            print(f"{ticker}: FAILED — {e}")

        

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    print("\n", pd.read_sql("SELECT * FROM daily_sentiment_price", conn))
    conn.close()


if __name__ == "__main__":
    main()