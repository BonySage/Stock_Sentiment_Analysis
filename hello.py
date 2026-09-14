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

target_ticker = input("Enter the ticker name: ")
# result = get_news(target_ticker)



if os.path.exists("sample_response.json"):
    with open ("sample_response.json", "r") as f:
        result = json.load(f)

else:
    result = get_news(target_ticker)
    with open ("sample_response.json", "w") as f:
        json.dump(result, f)
        


# if result is not None:
#     print(f"Got {len(result['feed'])} articles for {target_ticker}")
#     print(result["feed"][0]["summary"])
#     print(list(result["feed"]))

        
    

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
#pipepline check
sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
sentiments = []
for summary in df_filtered["summary"]:
    result = sentiment_pipeline(summary)[0]
    label = result["label"]
    score = result["score"]
    signed_score = score if label == "POSITIVE" else -score
    sentiments.append({"label": label, "signed_score":signed_score})
    
sentiment_df = pd.DataFrame(sentiments)
df_filtered["hf_label"] = sentiment_df["label"]
df_filtered["hf_signed_score"] = sentiment_df["signed_score"]

print(df_filtered[["title", "hf_label","hf_signed_score", "ticker_sentiment_score"]])

 
 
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
print(df_filtered[["title", "ticker_sentiment_score", "hf_label","hf_signed_score", "finbert_label", "finbert_signed_score"]])



pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)