"""Fetch fresh news sentiment and stock prices for each tracked ticker."""

from datetime import datetime, timedelta, timezone
import os
import sqlite3

from dotenv import load_dotenv
import pandas as pd
import requests
from transformers import pipeline
import yfinance as yf


TICKERS = ("AAPL", "MU", "NVDA", "SNDK", "SPCX")
DATABASE_PATH = "sentiment_stock.db"
RELEVANCE_THRESHOLD = 0.5


def get_news(ticker, api_key):
    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "NEWS_SENTIMENT", "tickers": ticker, "apikey": api_key},
            timeout=30,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException:
        # Requests errors may include the full URL, including its API key.
        raise RuntimeError(f"Could not fetch Alpha Vantage news for {ticker}") from None
    data = response.json()
    error = data.get("Note") or data.get("Information") or data.get("Error Message")
    if error:
        raise RuntimeError(f"Alpha Vantage rejected {ticker}: {error}")
    if "feed" not in data:
        raise RuntimeError(f"Alpha Vantage returned no feed for {ticker}")
    return data["feed"]


def relevant_articles(feed, ticker):
    articles = []
    for article in feed:
        for sentiment in article.get("ticker_sentiment", []):
            if sentiment.get("ticker") != ticker:
                continue
            if float(sentiment["relevance_score"]) >= RELEVANCE_THRESHOLD:
                articles.append(
                    {
                        "date": datetime.strptime(
                            article["time_published"], "%Y%m%dT%H%M%S"
                        ).date(),
                        "summary": article.get("summary") or article["title"],
                        "ticker_sentiment_score": float(
                            sentiment["ticker_sentiment_score"]
                        ),
                    }
                )
            break
    return articles


def signed_score(result):
    label = result["label"].lower()
    if label == "positive":
        return result["score"]
    if label == "negative":
        return -result["score"]
    return 0.0


def daily_sentiment(articles, finbert):
    if not articles:
        return pd.DataFrame()
    scores = finbert(
        [article["summary"] for article in articles],
        truncation=True,
        batch_size=8,
    )
    rows = [
        {
            "date": article["date"],
            "alpha_vantage_score": article["ticker_sentiment_score"],
            "finbert_score": signed_score(score),
        }
        for article, score in zip(articles, scores)
    ]
    return pd.DataFrame(rows).groupby("date", as_index=False).agg(
        alpha_vantage_avg=("alpha_vantage_score", "mean"),
        finbert_avg=("finbert_score", "mean"),
        article_count=("date", "size"),
    )


def get_prices(ticker, first_date):
    # yfinance's end date is exclusive; include today's close when available.
    last_date = datetime.now(timezone.utc).date() + timedelta(days=1)
    prices = yf.download(
        ticker,
        start=first_date.isoformat(),
        end=last_date.isoformat(),
        auto_adjust=True,
        progress=False,
    )
    if prices.empty:
        return pd.DataFrame(columns=["date", "close_price"])
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)
    return pd.DataFrame(
        {"date": prices.index.date, "close_price": prices["Close"].to_numpy()}
    )


def create_table(connection):
    connection.execute(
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


def save_rows(connection, ticker, merged):
    new_rows = 0
    for row in merged.itertuples(index=False):
        date = row.date.isoformat()
        exists = connection.execute(
            "SELECT 1 FROM daily_sentiment_price WHERE date = ? AND ticker = ?",
            (date, ticker),
        ).fetchone()
        connection.execute(
            """
            INSERT OR REPLACE INTO daily_sentiment_price
                (date, ticker, alpha_vantage_avg, finbert_avg,
                 article_count, close_price)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                date,
                ticker,
                float(row.alpha_vantage_avg),
                float(row.finbert_avg),
                int(row.article_count),
                float(row.close_price),
            ),
        )
        new_rows += exists is None
    return new_rows


def main():
    load_dotenv()
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError("Set ALPHA_VANTAGE_API_KEY (or API_KEY in local .env)")
    if len(TICKERS) >= 25:
        raise RuntimeError("Keep the ticker list below 25 daily API requests")

    finbert = None
    new_total = 0
    saved_total = 0
    with sqlite3.connect(DATABASE_PATH) as connection:
        create_table(connection)
        for ticker in TICKERS:
            articles = relevant_articles(get_news(ticker, api_key), ticker)
            if not articles:
                print(f"{ticker}: no articles above the relevance threshold")
                continue

            if finbert is None:
                finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")
            sentiment = daily_sentiment(articles, finbert)
            prices = get_prices(ticker, sentiment["date"].min())
            merged = sentiment.merge(prices, on="date", how="inner")
            new_count = save_rows(connection, ticker, merged)
            new_total += new_count
            saved_total += len(merged)
            print(f"{ticker}: saved {len(merged)} trading days ({new_count} new)")

        connection.commit()
        total = connection.execute(
            "SELECT COUNT(*) FROM daily_sentiment_price"
        ).fetchone()[0]
    print(f"Database total: {total} rows; this run: {saved_total} saved, {new_total} new")
    if saved_total == 0:
        raise RuntimeError("No news dates matched available stock price dates")


if __name__ == "__main__":
    main()
