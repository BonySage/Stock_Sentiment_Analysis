"""VADER baseline for the Honors paper (RQ1).

Scores every stored article with VADER, a general-purpose sentiment tool, and
compares it with FinBERT and Alpha Vantage on the same articles, then checks
how each daily score lines up with same-day returns.

    python -m pip install -r requirements.txt
    python vader_baseline.py          (run from the project folder)
"""
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import analysis
import data


def three_way(score, cut):
    return np.where(score >= cut, "positive", np.where(score <= -cut, "negative", "neutral"))


def kappa(a, b):
    observed = (a == b).mean()
    expected = sum((a == l).mean() * (b == l).mean() for l in ("positive", "neutral", "negative"))
    return (observed - expected) / (1 - expected)


def main():
    vader = SentimentIntensityAnalyzer()
    with data.connect() as conn:
        pairs = pd.read_sql(
            """SELECT t.url, t.ticker, t.ticker_sentiment_score AS av, t.ticker_sentiment_label AS av_label,
                      a.finbert_score AS fb, a.finbert_label AS fb_label, a.title, a.summary
               FROM article_tickers t JOIN articles a ON a.url = t.url
               WHERE t.ticker IN ('AAPL', 'MU', 'NVDA') AND t.relevance_score >= 0.5""", conn)
        pairs = pairs[~data.is_filing(pairs["title"])].copy()
        text = pairs["summary"].fillna(pairs["title"]).fillna("")
        pairs["vader"] = text.map(lambda s: vader.polarity_scores(s)["compound"])
        pairs["av_class"] = pairs["av_label"].str.lower().map(
            lambda l: "positive" if "bullish" in l else "negative" if "bearish" in l else "neutral")
        pairs["vader_class"] = three_way(pairs["vader"], 0.05)

        print(f"Article-ticker pairs: {len(pairs)}\n")
        for name, (x, y, lx, ly) in {
            "FinBERT vs Alpha Vantage": ("fb", "av", "fb_label", "av_class"),
            "VADER vs Alpha Vantage": ("vader", "av", "vader_class", "av_class"),
            "FinBERT vs VADER": ("fb", "vader", "fb_label", "vader_class"),
        }.items():
            rho = pairs[x].rank().corr(pairs[y].rank())
            agree = (pairs[lx] == pairs[ly]).mean()
            print(f"{name:26s} rho={rho:.3f}  agree={agree:.1%}  kappa={kappa(pairs[lx], pairs[ly]):.3f}")
        print("\nLabel shares:")
        for name, col in (("FinBERT", "fb_label"), ("Alpha Vantage", "av_class"), ("VADER", "vader_class")):
            print(f"  {name:14s}", pairs[col].value_counts(normalize=True).round(3).to_dict())

        print("\nSame-day rank correlation with the stock's return (all mentions):")
        scores = dict(zip(pairs["url"], pairs["vader"]))
        for ticker in data.TICKERS:
            sessions = analysis.load_sessions(conn, ticker)
            articles = data.load_articles(conn, ticker)
            articles["vader"] = articles["url"].map(scores)
            articles = data.assign_sessions(articles, data.load_prices(conn, ticker).index)
            mood = articles.groupby("session")["vader"].mean().reindex(sessions.index)
            row = {name: analysis.spearman(sessions[col], sessions["return_pct"])[0]
                   for name, col in (("Alpha Vantage", "alpha_vantage"), ("FinBERT", "finbert"))}
            row["VADER"] = analysis.spearman(mood, sessions["return_pct"])[0]
            print(f"  {ticker}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()))


if __name__ == "__main__":
    main()
