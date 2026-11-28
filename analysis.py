import numpy as np
import pandas as pd

import data

MAX_LAG = 3
PERMUTATIONS = 2000
MIN_DAYS = 60                  # fewer trading days than this is too few to trust
MIN_WEEKS = 20


def load_sessions(conn, ticker, min_relevance=0.5, exclude_filings=True, bucket="D"):
    '''One row per trading day (or week) that had news.

    Column names kept from the earlier version: alpha_vantage, finbert,
    articles, before_open, close_price, return_pct (+ excess_return_pct).
    '''
    table = data.get_buckets(conn, ticker, bucket=bucket,
                            min_relevance=min_relevance, exclude_filings=exclude_filings)
    if table.empty:
        return table
    table = table[table["articles"] > 0].rename(columns={
        "av_mood": "alpha_vantage", "fb_mood": "finbert",
        "av_before_open": "before_open", "close": "close_price",
    })
    return table.dropna(subset=["return_pct"])


def spearman(x, y, permutations=PERMUTATIONS, seed=0):
    """Rank correlation and a permutation p-value: how often shuffled data correlates this strongly."""
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 3:
        return np.nan, np.nan, len(pair)
    rx = pair.iloc[:, 0].rank().to_numpy()
    ry = pair.iloc[:, 1].rank().to_numpy()
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    shuffled = np.array([np.corrcoef(rng.permutation(rx), ry)[0, 1] for _ in range(permutations)])
    p_value = (np.sum(np.abs(shuffled) >= abs(rho)) + 1) / (permutations + 1)
    return rho, p_value, len(pair)


def hit_rate(sentiment, returns):
    """Share of days where above-normal sentiment came with an up day, and below-normal with a down day."""
    pair = pd.concat([sentiment, returns], axis=1).dropna()
    pair = pair[pair.iloc[:, 1] != 0]
    above_normal = pair.iloc[:, 0] > pair.iloc[:, 0].median()   # news tone is usually positive, so compare to its median
    up_day = pair.iloc[:, 1] > 0
    return (above_normal == up_day).mean()


def lag_profile(sessions, column="alpha_vantage", return_col="return_pct", max_lag=MAX_LAG):
    """Correlation of sentiment on day t with the return on day t + lag.

    Negative lags: the price moved first and the news followed.
    Lag 0: same session.
    Positive lags: the news came first. Only these would mean sentiment predicts price.
    """
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        rho, p_value, n = spearman(sessions[column], sessions[return_col].shift(-lag))
        rows.append({"lag": lag, "rho": rho, "p_value": p_value, "days": n})
    return pd.DataFrame(rows)


def summarize(sessions, return_col="return_pct"):
    returns = sessions[return_col]
    same_day, same_day_p, days = spearman(sessions["alpha_vantage"], returns)
    finbert, finbert_p, _ = spearman(sessions["finbert"], returns)
    next_day, next_day_p, _ = spearman(sessions["alpha_vantage"], returns.shift(-1))
    before_open, before_open_p, _ = spearman(sessions["before_open"], returns)
    return {
        "days": days,
        "same_day_rho": same_day, "same_day_p": same_day_p,
        "finbert_rho": finbert, "finbert_p": finbert_p,
        "before_open_rho": before_open, "before_open_p": before_open_p,
        "next_day_rho": next_day, "next_day_p": next_day_p,
        "hit_rate": hit_rate(sessions["alpha_vantage"], returns),
    }


def dataset_summary(conn):
    """Table 1 of the paper: how many articles each filter keeps, and the trading days with news."""
    rows = []
    for ticker in data.TICKERS:
        rows.append({
            "ticker": ticker,
            "articles_mentioning": len(data.load_articles(conn, ticker, min_relevance=0.5, exclude_filings=False)),
            "after_removing_filings": len(data.load_articles(conn, ticker, min_relevance=0.5)),
            "mainly_about_it": len(data.load_articles(conn, ticker, min_relevance=0.9)),
            "trading_days_with_news": len(load_sessions(conn, ticker)),
        })
    return pd.DataFrame(rows).set_index("ticker")


def weekly_summary(sessions, return_col="return_pct"):
    """Correlation of a week's mood with the same week's and the next week's return."""
    returns = sessions[return_col]
    same_week, same_week_p, weeks = spearman(sessions["alpha_vantage"], returns)
    next_week, next_week_p, _ = spearman(sessions["alpha_vantage"], returns.shift(-1))
    return {
        "weeks": weeks,
        "same_week_rho": same_week, "same_week_p": same_week_p,
        "next_week_rho": next_week, "next_week_p": next_week_p,
    }


def print_extra_sections(conn):
    """Figure 2 of the paper (lag profile) and the weekly correlations."""
    print(f"\n=== Lag profile, all mentions (relevance >= {data.RELEVANCE['All mentions']}), "
          f"vs. stock's own return ===")
    print("Negative lag: price moved first. Positive lag: news came first.")
    for ticker in data.TICKERS:
        sessions = load_sessions(conn, ticker)
        if len(sessions) < MIN_DAYS:
            print(f"{ticker}: only {len(sessions)} trading days, skipped (need {MIN_DAYS})")
            continue
        print(f"\n{ticker}")
        print(lag_profile(sessions).set_index("lag").round(3))

    print(f"\n=== Weekly, all mentions (relevance >= {data.RELEVANCE['All mentions']}), "
          f"vs. stock's own return ===")
    rows = []
    for ticker in data.TICKERS:
        weeks = load_sessions(conn, ticker, bucket="W")
        if len(weeks) < MIN_WEEKS:
            print(f"{ticker}: only {len(weeks)} weeks, skipped (need {MIN_WEEKS})")
            continue
        rows.append({"ticker": ticker, **weekly_summary(weeks)})
    if rows:
        print(pd.DataFrame(rows).set_index("ticker").round(3))


def main():
    pd.set_option("display.width", None)
    with data.connect() as conn:
        print("=== Dataset summary ===")
        print(dataset_summary(conn))
        sector_available = data.has_prices_table(conn)
        for label, relevance in data.RELEVANCE.items():
            for return_col in (["return_pct", "excess_return_pct"] if sector_available else ["return_pct"]):
                rows = []
                for ticker in data.TICKERS:
                    sessions = load_sessions(conn, ticker, min_relevance=relevance)
                    if return_col not in sessions or len(sessions) < MIN_DAYS:
                        print(f"{ticker}: only {len(sessions)} trading days, skipped (need {MIN_DAYS})")
                        continue
                    rows.append({"ticker": ticker, **summarize(sessions, return_col)})
                what = "stock's own return" if return_col == "return_pct" else "return minus sector ETF"
                print(f"\n=== {label} (relevance >= {relevance}), vs. {what} ===")
                print(pd.DataFrame(rows).set_index("ticker").round(3))
        print_extra_sections(conn)
        if not sector_available:
            print("\nRun `python -m live_pipeline.automation prices` once to add the sector-adjusted comparison.")


if __name__ == "__main__":
    main()
