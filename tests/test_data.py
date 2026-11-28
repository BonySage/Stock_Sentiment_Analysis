"""Tests for the session-alignment rule and the fund-filing filter in data.py.

These use small hand-made inputs only; they never open sentiment_stock.db.
"""
import pandas as pd
import pytest

import data

# Fri Jan 9, Mon Jan 12, Tue Jan 13 2026. New York is on EST (UTC-5) in January.
TRADING_DAYS = pd.to_datetime(["2026-01-09", "2026-01-12", "2026-01-13"])


def session_of(time_published_utc):
    articles = pd.DataFrame({"time_published": [time_published_utc], "av": [0.1]})
    row = data.assign_sessions(articles, TRADING_DAYS).iloc[0]
    return row["session"], row["before_open"]


def test_after_close_goes_to_next_trading_day():
    # Friday 4:30 p.m. New York -> Monday's session (Friday's close is already set)
    session, before_open = session_of("2026-01-09 21:30:00")
    assert session == pd.Timestamp("2026-01-12")
    assert before_open


def test_exactly_at_close_goes_to_next_trading_day():
    session, _ = session_of("2026-01-12 21:00:00")       # Monday 4:00 p.m. New York
    assert session == pd.Timestamp("2026-01-13")


def test_weekend_news_goes_to_monday():
    for utc in ("2026-01-10 20:00:00", "2026-01-11 03:00:00"):   # Saturday afternoon, Saturday night
        session, before_open = session_of(utc)
        assert session == pd.Timestamp("2026-01-12")
        assert before_open


def test_market_hours_stay_on_same_day():
    session, before_open = session_of("2026-01-12 16:00:00")   # Monday 11:00 a.m. New York
    assert session == pd.Timestamp("2026-01-12")
    assert not before_open


def test_before_open_stays_on_same_day():
    session, before_open = session_of("2026-01-12 13:00:00")   # Monday 8:00 a.m. New York
    assert session == pd.Timestamp("2026-01-12")
    assert before_open


def test_utc_is_converted_to_new_york_time():
    # 01:30 UTC on Tuesday is still Monday 8:30 p.m. in New York: after Monday's close
    session, _ = session_of("2026-01-13 01:30:00")
    assert session == pd.Timestamp("2026-01-13")


def test_news_after_last_trading_day_is_dropped():
    articles = pd.DataFrame({"time_published": ["2026-01-13 22:00:00"], "av": [0.1]})
    assert data.assign_sessions(articles, TRADING_DAYS).empty


@pytest.mark.parametrize("title", [
    "97,992 Apple Inc. $AAPL Shares Sold by BNP Paribas",
    "Vanguard Group Inc. Raises Stake in Micron Technology, Inc. (NASDAQ:MU)",
    "XYZ Capital Makes New Investment in NVIDIA Co. (NASDAQ:NVDA)",
])
def test_filing_pattern_matches_fund_filings(title):
    assert data.FILING_PATTERN.search(title)


@pytest.mark.parametrize("title", [
    "Micron Stock Price Falls 4%",
    "Apple unveils new iPhone lineup",
    "NVIDIA beats earnings estimates as data center sales surge",
])
def test_filing_pattern_ignores_normal_headlines(title):
    assert not data.FILING_PATTERN.search(title)


def test_is_filing_handles_missing_titles():
    titles = pd.Series(["97,992 Apple Inc. $AAPL Shares Sold by BNP Paribas", None, "Micron Stock Price Falls 4%"])
    assert data.is_filing(titles).tolist() == [True, False, False]
