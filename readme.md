# News Mood vs. Stock Moves

A data project that checks whether the mood of the news about a company moves with its stock price.

I collected about 27,000 news articles on **Apple, Micron and NVIDIA** (Jan to Oct 2026), scored each one for sentiment, matched it to the trading day it could affect, and compared each day's news mood with that day's price move. Everything is explorable in an interactive Streamlit dashboard.

![Dashboard overview](docs/dashboard-overview.png)

## What I found

**Yes, news mood and price move together, on the same day.** On days when the news is more upbeat than usual, the stock tends to go up, and the other way around.

| Stock | Same-day link (rank correlation) |
|---|---|
| Micron (MU) | +0.55 |
| NVIDIA (NVDA) | +0.50 |
| Apple (AAPL) | +0.20 |

But the news **doesn't predict the next day's move**. It mostly describes what the price already did. And for Apple and NVIDIA, much of the link comes from news about the whole sector, not the company itself.

## Features

- **Interactive dashboard** with a dark theme: pick a stock, view 1 week, 1 month or 3 months, and click any day to see why it moved.
- **Headlines view** showing the actual articles behind each day and their sentiment scores.
- **Evidence tab** with the statistics over the whole history, including a version with the sector's move removed.
- **Two sentiment sources:** Alpha Vantage's scores and FinBERT, an AI model trained on financial text. Switch between them in the settings.
- **Noise filtering:** auto-generated fund-filing posts ("97,992 Apple shares sold by...") are removed, and you can choose between all articles that mention a stock or only those mainly about it.
- **Statistics report** in the terminal with `python analysis.py`.

![Evidence tab](docs/dashboard-evidence.png)

## How it works

1. **Collect:** news articles from the Alpha Vantage API and daily closing prices from yfinance, stored in SQLite.
2. **Score:** every article is scored by FinBERT, alongside Alpha Vantage's own score.
3. **Align:** each article is assigned to the trading day it could first affect (news after the 4 pm close counts toward the next day).
4. **Compare:** each day's average news mood is tested against that day's % change in price.

Data collection ran automatically every day with GitHub Actions until **Oct 5, 2026**, when Alpha Vantage moved news to its paid plans. The question was already answered by then, so the project ends there.

## Tech stack

Python, pandas, NumPy, SQLite, Streamlit, Altair, Hugging Face Transformers (FinBERT), yfinance, Alpha Vantage API, GitHub Actions

## Run it

```bash
git clone https://github.com/BonySage/Project1.git
cd Project1
python -m pip install -r requirements.txt

streamlit run app.py      # the dashboard
python analysis.py        # the statistics report
python vader_baseline.py  # FinBERT vs. Alpha Vantage vs. VADER comparison
```

To run the tests: `python -m pip install -r requirements-dev.txt`, then `pytest`.

No API key needed: all the collected data is included in `sentiment_stock.db`.

## Project structure

```
.
├── app.py               Streamlit dashboard
├── analysis.py          Statistics report
├── data.py              Shared data layer used by both
├── vader_baseline.py    Sentiment scorer comparison (VADER baseline)
├── sentiment_stock.db   The collected data (SQLite)
├── requirements.txt
├── requirements-dev.txt Adds pytest
├── tests/               Unit tests (run in CI on every push)
├── .streamlit/          Dashboard theme
├── docs/                Screenshots
└── live_pipeline/       Optional: the code that collected the data
```

## Want to keep collecting news?

> **Disclaimer:** the project is complete and doesn't need this. If you have an API key or news source that returns articles, start in [`live_pipeline/README.md`](live_pipeline/README.md). It explains how to restart collection and switch the dashboard to live data. It doesn't work with a free Alpha Vantage key.

---

Honors Contract project, Software Engineering, University of North Texas. For learning only, not investment advice.
