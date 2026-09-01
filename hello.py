import matplotlib.pyplot as plt
import pandas as pd
import requests
import os
from dotenv import load_dotenv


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

ticker = input("Enter the ticker name: ")
result = get_news(ticker)
if result is not None:
    # print(f"Got {len(result['feed'])} articles for {ticker}")
    # print(result["feed"]["summary"])
    print(list(result.keys()))
    
   




    