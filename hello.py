import matplotlib.pyplot as plt
import pandas as pd
import requests
import os
from dotenv import load_dotenv
import json
import yfinance as yf
from transformers import pipeline
load_dotenv()
api_key = os.getenv("API_KEY")
def get_news(ticker):
    url = f'https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={ticker}&apikey={api_key}'

    

    try:
        r = requests.get(url)
        
    except requests.exceptions.RequestException as e :
        print(f"Network error: {e}")
        return None
    
    if r.status_code != 200:
        print(f"Bad Status code: {r.status_code}") 
        return None
    data = r.json()

    
    if "Note" in data or "Information" in data or "Error Message" in data:
            error_msg = data.get('Note') or data.get('Information') or data.get('Error Message')
            print(f"API error: {error_msg}")
            return None
    
    if len(data.get("feed", [])) == 0:
        print(f"No news found for ticker: {ticker}")
        return None
    
    
    
    return data

tickers = ["AAPL", "MU", "NVDA","SNDK", "SPCX"]
for target_ticker in tickers:
    

    result = get_news(target_ticker)
    if result is not None:
        articles = []

        for article in result["feed"]:
            
            for ts in article["ticker_sentiment"]:
                if ts["ticker"] == target_ticker:
                    
                    article_data = {
                        "title" : article["title"],
                        "summary": article["summary"],
                        "time_published": article["time_published"],
                        "source": article["source"],
                        "ticker_sentiment_score": ts["ticker_sentiment_score"],
                        "ticker_sentiment_label": ts["ticker_sentiment_label"],
                        "relevance_score":ts["relevance_score"]

                    }
                    articles.append(article_data)
                    break

df = pd.DataFrame(articles)


df["ticker_sentiment_score"] = df["ticker_sentiment_score"].astype(float)
df["relevance_score"] = df["relevance_score"].astype(float)
df["time_published"] = pd.to_datetime(df["time_published"], format="%Y%m%dT%H%M%S")


df_filtered = df[df["relevance_score"] >= 0.5].reset_index(drop=True)
# #pipepline check
# sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
# sentiments = []
# for summary in df_filtered["summary"]:
#     result = sentiment_pipeline(summary)[0]
#     label = result["label"]
#     score = result["score"]
#     signed_score = score if label == "POSITIVE" else -score
#     sentiments.append({"label": label, "signed_score":signed_score})
    
# sentiment_df = pd.DataFrame(sentiments)
# df_filtered["hf_label"] = sentiment_df["label"]
# df_filtered["hf_signed_score"] = sentiment_df["signed_score"]
# pd.set_option('display.max_columns', None)
# pd.set_option('display.width', None)
# # print(df_filtered[["title", "hf_label","hf_signed_score", "ticker_sentiment_score"]])


finbert_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")
# this is was required since the finbert model give the three output the positive, negative and the netural

def to_signed_score(label,score):
    if label.lower() == "positive":
        return score
    elif label.lower() == "negative":
        return -score
    else:
        return 0.0
    
finbert_results =[]

for summary in df_filtered["summary"]:
    result = finbert_pipeline(summary)[0]
    label = result["label"]
    score = result["score"]
    signed_score = to_signed_score(label, score)
    finbert_results.append({"label": label, "signed_score": signed_score})

finbert_df = pd.DataFrame(finbert_results)
df_filtered["finbert_label"] = finbert_df["label"]
df_filtered["finbert_signed_score"] = finbert_df["signed_score"]
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
# print(df_filtered[["title", "ticker_sentiment_score", "hf_label","hf_signed_score", "finbert_label", "finbert_signed_score"]])




#extracting the date only
df_filtered["date"] = df_filtered["time_published"].dt.date
# print(df_filtered[["time_published", "date"]].head())


#Group By

daily_sentiment = df_filtered.groupby("date").agg(
    alpha_vantage_avg = ("ticker_sentiment_score", "mean"),
    finbert_avg = ("finbert_signed_score", "mean"),
    article_count = ("title", "count")
).reset_index()

# print(daily_sentiment)

#Now we're pulling the stock data from the yfinance

#pulling the full price data from the certain data range
price_df = yf.download(target_ticker, start= "2026-08-28", end="2026-09-03")
price_df.columns = price_df.columns.get_level_values(0)
price_df_reset = price_df.reset_index()
price_df_reset["Date"] = price_df_reset["Date"].dt.date

merged = pd.merge(daily_sentiment, price_df_reset, left_on="date", right_on="Date", how="inner")
# print(merged)

#Building the dual axis chart
fig, ax1 = plt.subplots(figsize=(10,6))

#price on the left axis
ax1.plot(merged["date"], merged["Close"], color="tab:blue", marker="o", label="AAPL Close Price")
ax1.set_xlabel("Date")
ax1.set_ylabel("Price($)", color = "tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")

#sentiment on the right axis
ax2 = ax1.twinx()
ax2.plot(merged["date"], merged["alpha_vantage_avg"], color="tab:green", marker="s", label="Alpha Vantage Sentiment")
ax2.plot(merged["date"], merged["finbert_avg"], color = "tab:orange", marker="^", label="FinBERT Sentiment")
ax2.set_ylabel("Sentiment Score", color="tab:red")
ax2.tick_params(axis="y", labelcolor ="tab:red")

plt.title(f"{target_ticker}: Price VS News Sentiment ")
fig.legend(loc="upper left", bbox_to_anchor=(0.1,0.9))
plt.tight_layout()
# plt.show()


import sqlite3

conn = sqlite3.connect("sentiment_stock.db")
cursor = conn.cursor()

cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_sentiment_price (
                date TEXT,
                ticker TEXT,
                alpha_vantage_avg REAL,
                finbert_avg REAL,
                article_count INTEGER,
                close_price REAL,
                PRIMARY KEY(date, ticker)
                )
                """)
conn.commit()

merged["ticker"] = target_ticker
merged_to_save = merged[["date", "ticker", "alpha_vantage_avg", "finbert_avg", "article_count", "Close"]]
merged_to_save = merged_to_save.rename(columns={"Close": "close_price"})

for _, row in merged_to_save.iterrows():
    cursor.execute("""
                INSERT OR REPLACE INTO daily_sentiment_price
                (date, ticker, alpha_vantage_avg, finbert_avg, article_count, close_price)
                VALUES(?, ?,?,?,?,?)
                """, (row["date"], row["ticker"], row["alpha_vantage_avg"], row["finbert_avg"], row["article_count"], row["close_price"]))

conn.commit()

check = pd.read_sql("SELECT * FROM daily_sentiment_price", conn)
print(check)


