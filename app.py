import os
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DB_PATH = "sentiment_stock.db"
LOW_CONFIDENCE = 3          # days with fewer articles than this are shown as hollow points

PRICE_COLOR = "#1F2A44"
AV_COLOR = "#2E7D6B"
FINBERT_COLOR = "#C58B2A"

st.set_page_config(page_title="News Sentiment vs. Price", layout="centered")


@st.cache_data(ttl=3600)    # re-read the database at most once an hour
def load_data():
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM daily_sentiment_price", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"])


def sentiment_label(score):
    # Alpha Vantage's own thresholds
    if score <= -0.35:
        return "bearish"
    if score <= -0.15:
        return "somewhat bearish"
    if score < 0.15:
        return "neutral"
    if score < 0.35:
        return "somewhat bullish"
    return "bullish"


def weighted_avg(values, weights):
    # Days with more articles count for more than days with one article
    return (values * weights).sum() / weights.sum()


def build_chart(data):
    fig, ax_price = plt.subplots(figsize=(9, 4.5))
    ax_sent = ax_price.twinx()

    ax_price.plot(data["date"], data["close_price"], color=PRICE_COLOR, linewidth=2, label="Close price")
    ax_price.set_ylabel("Close price ($)", color=PRICE_COLOR)

    solid = data["article_count"] >= LOW_CONFIDENCE
    for column, color, marker, name in [
        ("alpha_vantage_avg", AV_COLOR, "o", "Alpha Vantage sentiment"),
        ("finbert_avg", FINBERT_COLOR, "s", "FinBERT sentiment"),
    ]:
        ax_sent.plot(data["date"], data[column], color=color, linewidth=1.2, alpha=0.8, label=name)
        ax_sent.scatter(data.loc[solid, "date"], data.loc[solid, column], color=color, marker=marker, zorder=3)
        ax_sent.scatter(data.loc[~solid, "date"], data.loc[~solid, column],
                        facecolors="white", edgecolors=color, marker=marker, zorder=3)

    ax_sent.axhline(0, color="#D0D5DD", linewidth=1)
    ax_sent.set_ylim(-1, 1)
    ax_sent.set_ylabel("Sentiment (-1 to +1)")

    for ax in (ax_price, ax_sent):
        ax.spines["top"].set_visible(False)
    ax_price.tick_params(axis="x", rotation=30)

    handles1, labels1 = ax_price.get_legend_handles_labels()
    handles2, labels2 = ax_sent.get_legend_handles_labels()
    ax_price.legend(handles1 + handles2, labels1 + labels2, loc="upper center",
                    bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


df = load_data()

if df.empty:
    st.error(f"No data found in {DB_PATH}. Run pipeline.py once to fill the database, then reload this page.")
    st.stop()

tickers = sorted(df["ticker"].unique())
ticker = st.selectbox("Stock", tickers, index=tickers.index("AAPL") if "AAPL" in tickers else 0)
data = df[df["ticker"] == ticker]

recent = data.tail(5)
av_recent = weighted_avg(recent["alpha_vantage_avg"], recent["article_count"])
fb_recent = weighted_avg(recent["finbert_avg"], recent["article_count"])

st.title(ticker)
st.subheader(
    f"News about {ticker} has been {sentiment_label(av_recent)} "
    f"over the last {len(recent)} trading days with data."
)

recent_articles = int(recent["article_count"].sum())
if recent_articles < 15:
    st.warning(
        f"This is based on only {recent_articles} articles, so it may change a lot "
        "as more news comes in."
    )

if sentiment_label(av_recent) == sentiment_label(fb_recent):
    st.write("FinBERT reads the same articles the same way.")
else:
    st.write(
        f"FinBERT reads the same articles as {sentiment_label(fb_recent)}. "
        "FinBERT scores each article's overall tone, while Alpha Vantage scores "
        f"only what the article says about {ticker}, so the two can disagree when "
        "an article covers several companies."
    )

col1, col2, col3 = st.columns(3)
col1.metric("Latest close", f"${data['close_price'].iloc[-1]:,.2f}")
col2.metric("Days tracked", len(data))
col3.metric("Articles scored", int(data["article_count"].sum()))

st.pyplot(build_chart(data))
st.caption(
    f"Hollow points are days with fewer than {LOW_CONFIDENCE} articles, so treat them with caution. "
    "This chart shows whether sentiment and price moved together. It does not predict price."
)

with st.expander("Daily numbers"):
    table = data[["date", "article_count", "alpha_vantage_avg", "finbert_avg", "close_price"]].copy()
    table["date"] = table["date"].dt.date
    table.columns = ["Date", "Articles", "Alpha Vantage", "FinBERT", "Close"]
    st.dataframe(table.iloc[::-1], hide_index=True)

st.caption(f"Data updates once a day. Latest day for {ticker}: {data['date'].max().date()}.")