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
# print(data)
# print(data.keys())
print(data["sentiment_score_definition"])  
'''The sentiment score is between the -1 to +1, -1 being the bear called bearish and +1 being the bull called bullish(stockamrket meaning)
and O is being the neutral'''



# print(data["items"])
'''This print the items on the dict '''


# print(data["relevance_score_definition"])
"'This one is about the content, how relevant is it. So it is from 0 to 1'"

# print(data["feed"][0])

'''Note: the time published of the article are all in UTC timezone'''
