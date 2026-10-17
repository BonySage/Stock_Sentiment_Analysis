'''
Shared data layer. Both the dashboard (app.py) and the statistics (analysis.py)
get their numbers from here, so the two can never disagree.

The core idea: one "bucket" is one trading day or one trading week. For every
bucket we compute two numbers:
    news mood   = average sentiment of every article in the bucket
    stock move  = % change in the closing price over the bucket

Articles are assigned to trading sessions in New York time. Anything published
after the 4pm close counts toward the next trading day, because that is the
first close it can affect. Weekend news goes to Monday.
'''

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = str(Path(__file__).resolve().parent / "sentiment_stock.db")

TICKERS = ("AAPL", "MU", "NVDA")

# Sector ETF each stock is compared against ("did the stock beat its sector today?")
BENCHMARKS = {"AAPL": "XLK", "MU": "SOXX", "NVDA": "SOXX"}
MARKET = "SPY"

# Last trading day the dashboard and the analysis use. News collection stopped on
# Oct 5, 2026 (Alpha Vantage made news a premium endpoint), so everything stops
# there too and every chart covers the same days as the findings. This is the
# finished project. Set it to None only after live_pipeline/ collects news again
# (see live_pipeline/README.md): the dashboard then shows everything up to today.
DATA_END = "2026-10-05"

# NVDA's backfill only finished from this date. Before it, the database only has
# NVDA articles that also mentioned AAPL or MU, which is a skewed sample.
COMPLETE_FROM = {"NVDA": "2026-06-08"}

# Which articles count as news about the stock?
#   0.5  = every article that mentions it (most are multi-stock market roundups)
#   0.9  = only articles that are really about this company
RELEVANCE = {"All mentions": 0.5, "Only articles about the company": 0.9}

MARKET_OPEN = 9 * 60 + 30      # minutes after midnight, New York time
MARKET_CLOSE = 16 * 60

# MarketBeat-style auto-generated fund filings, e.g.
# "97,992 Apple Inc. $AAPL Shares Sold by BNP Paribas". About 12% of articles.
# They are about the stock but carry no news.
FILING_PATTERN = re.compile(
    r"""
     \b(stake|holdings|position)\b.{0,40}\b(raised|lowered|reduced|trimmed|lifted|boosted|lessened|increased|decreased|cut|grown|sold|bought|acquired|purchased)\ by\b
    |\b(shares|stock)\b.{0,60}\b(sold|bought|acquired|purchased)\ by\b
    |\b(has|holds|takes|makes\ new|invests)\ \$[\d.,]+(\ (thousand|million|billion))?\ (stock|stake|position|holdings|investment|in)\b
    |\b(sells|buys|purchases|acquires)\ [\d,]+\ shares\ of\b
    |\b(raises|lowers|trims|boosts|grows|cuts|reduces|increases|decreases|lifts)\ (stock\ )?(position|stake|holdings)\ in\b
    |\b(makes|acquires|buys|purchases|takes)\ (a\ )?new\ (investment|stake|position)\b
    |\bis\ .{0,80}\b(largest\ position|top\ holding|largest\ holding)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def connect(path=DB_PATH):
    return sqlite3.connect(path)


def is_filing(titles):
    return titles.fillna("").map(lambda t: bool(FILING_PATTERN.search(t)))


# ---------------- prices ----------------

def has_prices_table(conn):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'prices'"
    ).fetchone() is not None


def load_prices(conn, symbol):
    '''Closing price for every trading day, indexed by date.

    Uses the `prices` table (filled by live_pipeline/automation.py). If that hasn't been run
    yet, falls back to the closes stored in daily_sentiment_price, which only
    exist on days that had news (fine for AAPL/MU/NVDA, which had news every day).
    '''
    # Every trading day comes from here, so cutting prices at DATA_END cuts
    # everything: news after it has no session to be assigned to.
    end = DATA_END or "9999-12-31"
    if has_prices_table(conn):
        df = pd.read_sql(
            "SELECT date, close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date",
            conn, params=(symbol, end),
        )
        if not df.empty:
            return pd.Series(df["close"].to_numpy(), index=pd.to_datetime(df["date"]), name=symbol)
    df = pd.read_sql(
        """SELECT date, close_price AS close FROM daily_sentiment_price
        WHERE ticker = ? AND date <= ? ORDER BY date""",
        conn, params=(symbol, end),
    )
    return pd.Series(df["close"].to_numpy(), index=pd.to_datetime(df["date"]), name=symbol)


# ---------------- articles ----------------

def load_articles(conn, ticker, min_relevance=0.5, exclude_filings=True):
    '''One row per article about `ticker`, with both sentiment scores and its trading session.'''
    articles = pd.read_sql(
        """SELECT a.url, a.title, a.source, a.time_published,
                t.relevance_score AS relevance,
                t.ticker_sentiment_score AS av,
                a.finbert_score AS fb
        FROM article_tickers t JOIN articles a ON a.url = t.url
        WHERE t.ticker = ? AND t.relevance_score >= ? AND a.finbert_score IS NOT NULL""",
        conn, params=(ticker, min_relevance),
    )
    if exclude_filings and not articles.empty:
        articles = articles[~is_filing(articles["title"])]
    return articles.reset_index(drop=True)


def assign_sessions(articles, trading_days):
    '''Add `session` (the trading day each article can first affect) and `before_open`.'''
    if articles.empty:
        return articles.assign(session=pd.Series(dtype="datetime64[ns]"), before_open=pd.Series(dtype=bool))
    trading_days = np.asarray(trading_days, dtype="datetime64[ns]")
    published = (pd.to_datetime(articles["time_published"])
                .dt.tz_localize("UTC").dt.tz_convert("America/New_York"))
    minutes = (published.dt.hour * 60 + published.dt.minute).to_numpy()
    day = published.dt.tz_localize(None).dt.normalize().to_numpy()

    # First trading day on or after the article's date; after-close news moves one day later
    index = np.searchsorted(trading_days, day)
    after_close = (minutes >= MARKET_CLOSE) & np.isin(day, trading_days)
    index = index + after_close
    keep = index < len(trading_days)

    out = articles[keep].copy()
    session = trading_days[index[keep]]
    out["session"] = session
    # "Before open" = the article existed before the session's trading began:
    # anything except news published during market hours on the session day itself
    # (so weekend and after-close news count as before Monday's / the next day's open).
    during_session = ((day[keep] == session)
                    & (minutes[keep] >= MARKET_OPEN) & (minutes[keep] < MARKET_CLOSE))
    out["before_open"] = ~during_session
    return out


# ---------------- buckets ----------------

def get_buckets(conn, ticker, bucket="D", start=None, end=None,
                min_relevance=0.5, exclude_filings=True, complete_only=True):
    '''One row per trading day (bucket="D") or trading week (bucket="W").

    Columns:
        av_mood, fb_mood       average Alpha Vantage / FinBERT score of the bucket's articles
        av_vs_normal, fb_vs_normal   the same, minus this stock's usual (median) mood,
                               so a quieter-than-usual day shows up as negative
        av_before_open         Alpha Vantage mood of articles published before the open (daily only)
        articles               number of articles
        close                  closing price at the end of the bucket
        return_pct             % change from the previous bucket's close
        sector_return_pct      the same for the sector ETF (if the prices table has it)
        excess_return_pct      return_pct minus sector_return_pct

    Returns are computed on the full history before `start`/`end` are applied,
    so the first bar in any range still has a proper previous close.
    '''
    prices = load_prices(conn, ticker)
    if len(prices) < 2:
        return pd.DataFrame()

    first_day = COMPLETE_FROM.get(ticker) if complete_only else None
    if first_day:
        prices = prices[prices.index >= pd.Timestamp(first_day) - pd.Timedelta(days=7)]

    articles = assign_sessions(
        load_articles(conn, ticker, min_relevance, exclude_filings), prices.index
    )

    # Daily table: one row per trading day, including days with no news
    daily = pd.DataFrame({"close": prices})
    if not articles.empty:
        grouped = articles.groupby("session")
        daily["av_sum"] = grouped["av"].sum()
        daily["fb_sum"] = grouped["fb"].sum()
        daily["articles"] = grouped.size()
        pre = articles[articles["before_open"]].groupby("session")
        daily["av_pre_sum"] = pre["av"].sum()
        daily["pre_articles"] = pre.size()
    for col in ("av_sum", "fb_sum", "articles", "av_pre_sum", "pre_articles"):
        if col not in daily:
            daily[col] = 0.0
    daily = daily.fillna({"av_sum": 0, "fb_sum": 0, "articles": 0, "av_pre_sum": 0, "pre_articles": 0})

    sector = BENCHMARKS.get(ticker)
    sector_prices = load_prices(conn, sector) if sector else pd.Series(dtype=float)
    if not sector_prices.empty:
        daily["sector_close"] = sector_prices.reindex(daily.index).ffill()

    if bucket == "W":
        # Weeks end on Friday. Close = last close of the week; mood = average of
        # every article in the week (not the average of daily averages, so a
        # day with 80 articles counts more than a day with 5).
        agg = {"close": "last", "av_sum": "sum", "fb_sum": "sum", "articles": "sum",
            "av_pre_sum": "sum", "pre_articles": "sum"}
        if "sector_close" in daily:
            agg["sector_close"] = "last"
        table = daily.resample("W-FRI").agg(agg)
        # Label each week with its last actual trading day, not the calendar Friday
        last_day = daily.index.to_series().resample("W-FRI").max()
        table.index = pd.DatetimeIndex(last_day.reindex(table.index).to_numpy())
        table = table[table.index.notna()]
    else:
        table = daily

    table = table.copy()
    table["articles"] = table["articles"].astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        table["av_mood"] = table["av_sum"] / table["articles"].where(table["articles"] > 0)
        table["fb_mood"] = table["fb_sum"] / table["articles"].where(table["articles"] > 0)
        table["av_before_open"] = table["av_pre_sum"] / table["pre_articles"].where(table["pre_articles"] > 0)
    table["return_pct"] = table["close"].pct_change() * 100
    if "sector_close" in table:
        table["sector_return_pct"] = table["sector_close"].pct_change() * 100
        table["excess_return_pct"] = table["return_pct"] - table["sector_return_pct"]

    if first_day:
        table = table[table.index >= pd.Timestamp(first_day)]

    # "Normal" mood = the median bucket over this stock's whole history
    table["av_vs_normal"] = table["av_mood"] - table["av_mood"].median()
    table["fb_vs_normal"] = table["fb_mood"] - table["fb_mood"].median()

    if start is not None:
        table = table[table.index >= pd.Timestamp(start)]
    if end is not None:
        table = table[table.index <= pd.Timestamp(end)]

    keep = ["av_mood", "fb_mood", "av_vs_normal", "fb_vs_normal", "av_before_open",
            "articles", "close", "return_pct", "sector_return_pct", "excess_return_pct"]
    return table[[c for c in keep if c in table]]


def headlines(conn, ticker, first_session, last_session,
            min_relevance=0.5, exclude_filings=True):
    '''Articles assigned to the trading sessions from first_session to last_session.'''
    prices = load_prices(conn, ticker)
    articles = assign_sessions(
        load_articles(conn, ticker, min_relevance, exclude_filings), prices.index
    )
    mask = (articles["session"] >= pd.Timestamp(first_session)) & \
        (articles["session"] <= pd.Timestamp(last_session))
    out = articles[mask].copy()
    out["published_ny"] = (pd.to_datetime(out["time_published"])
                        .dt.tz_localize("UTC").dt.tz_convert("America/New_York")
                        .dt.strftime("%a %b %d, %I:%M %p"))
    # Articles really about the company first, then newest first
    return out.sort_values(["relevance", "time_published"], ascending=[False, False])


def range_start(index, choice):
    '''First trading day of a range button: 1W, 1M and 3M are the last 5, 21 and 63 trading days.'''
    if len(index) == 0:
        return None
    days = {"1W": 5, "1M": 21, "3M": 63}[choice]
    return index[-days] if len(index) >= days else index[0]
