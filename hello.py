import matplotlib.pyplot as plt
import pandas as pd
import requests
import os
from dotenv import load_dotenv


load_dotenv()
api_key = os.getenv("API_KEY")


url = 'https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers=AAPL&apikey=api_key'
r = requests.get(url)
data = r.json()
print(data)