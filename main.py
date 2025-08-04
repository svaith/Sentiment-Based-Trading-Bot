import requests
import alpaca_trade_api as tradeapi
from textblob import TextBlob
import time
import json
import csv
import re
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

api = tradeapi.REST(
    ALPACA_API_KEY,
    ALPACA_SECRET_KEY,
    "https://paper-api.alpaca.markets"
)

def get_recent_financial_news():
    base_url = "https://newsapi.org/v2/everything"
    to_date = datetime.now()
    from_date = to_date - timedelta(days=1)
    
    params = {
        'q': 'stock market OR trading OR finance OR investment OR bullish OR bearish',
        'from': from_date.strftime('%Y-%m-%d'),
        'to': to_date.strftime('%Y-%m-%d'),
        'sortBy': 'publishedAt',
        'language': 'en',
        'apiKey': NEWS_API_KEY,
        'pageSize': 100
    }
    
    response = requests.get(base_url, params=params)
    if response.status_code == 200:
        articles = response.json()['articles']
        return [f"{article['title']} {article.get('description', '')}" for article in articles]
    return []

# Load stocks using pandas for better data handling
stocks_df = pd.read_csv("stocks.csv")
STOCK_LIST = set(stocks_df.iloc[:, 0].str.upper())

# Initialize sentiment history DataFrame
sentiment_history = pd.DataFrame(columns=['timestamp', 'ticker', 'sentiment', 'article_count'])

def extract_stock_from_article(article_text):
    return set(re.findall(r"\w+", article_text)).intersection(STOCK_LIST)

def get_ticker_sentiment_mapping():
    global sentiment_history
    
    articles = get_recent_financial_news()
    sentiment_data = []
    
    # Collect all sentiment data
    for article in articles:
        stocks_mentioned = extract_stock_from_article(article)
        sentiment = TextBlob(article).sentiment.polarity
        
        for ticker in stocks_mentioned:
            sentiment_data.append({
                'ticker': ticker,
                'sentiment': sentiment,
                'timestamp': datetime.now()
            })
    
    if not sentiment_data:
        return {}
    
    # Convert to DataFrame for vectorized operations
    df = pd.DataFrame(sentiment_data)
    
    # Calculate average sentiment per ticker using pandas groupby
    sentiment_avg = df.groupby('ticker').agg({
        'sentiment': ['mean', 'std', 'count']
    }).round(4)
    
    # Flatten column names
    sentiment_avg.columns = ['avg_sentiment', 'sentiment_std', 'article_count']
    
    # Store in history for trend analysis
    current_time = datetime.now()
    for ticker in sentiment_avg.index:
        new_row = pd.DataFrame([{
            'timestamp': current_time,
            'ticker': ticker,
            'sentiment': sentiment_avg.loc[ticker, 'avg_sentiment'],
            'article_count': sentiment_avg.loc[ticker, 'article_count']
        }])
        sentiment_history = pd.concat([sentiment_history, new_row], ignore_index=True)
    
    # Keep only last 24 hours of history
    cutoff_time = current_time - timedelta(hours=24)
    sentiment_history = sentiment_history[sentiment_history['timestamp'] > cutoff_time]
    
    return sentiment_avg['avg_sentiment'].to_dict()

def make_trade(ticker, short, qty=1):
    try:
        if short == True:
            api.submit_order(
                symbol=ticker,
                qty=qty,
                type='limit',
                side='sell',
                limit_price='999',
                time_in_force='day',
                extended_hours=True
            )
            print("Shorted {} shares of {}".format(qty, ticker))
        else:
            api.submit_order(
                symbol=ticker,
                qty=qty,
                type='limit',
                side='buy',
                limit_price='999',
                time_in_force='day',
                extended_hours=True
            )
            print("Purchased {} shares of {}".format(qty, ticker))
    except Exception as e:
        print(f"Failed to trade {ticker}: {e}")

traded_today = set()
trade_history = pd.DataFrame(columns=['timestamp', 'ticker', 'action', 'quantity', 'sentiment'])

def run_trading_cycle():
    global traded_today, trade_history
    
    if datetime.now().hour == 0 and datetime.now().minute < 5:
        traded_today.clear()
    
    sentiment_mapping = get_ticker_sentiment_mapping()
    
    # Convert to pandas Series for vectorized operations
    sentiment_series = pd.Series(sentiment_mapping)
    
    # Filter out already traded stocks
    available_stocks = sentiment_series[~sentiment_series.index.isin(traded_today)]
    
    if available_stocks.empty:
        return
    
    
    # Execute trades
    for ticker, sentiment in available_stocks.items():
        action = None
        qty = 0
        
        if sentiment < -0.75:
            action, qty = 'short', 3
        elif sentiment < -0.3:
            action, qty = 'short', 1
        elif sentiment > 0.75:
            action, qty = 'long', 3
        elif sentiment > 0.3:
            action, qty = 'long', 1
        
        if action:
            make_trade(ticker, action == 'short', qty)
            traded_today.add(ticker)
            
            # Log trade in history
            new_trade = pd.DataFrame([{
                'timestamp': datetime.now(),
                'ticker': ticker,
                'action': action,
                'quantity': qty,
                'sentiment': sentiment
            }])
            trade_history = pd.concat([trade_history, new_trade], ignore_index=True)
    
    # Print daily statistics
    if not trade_history.empty:
        today_trades = trade_history[trade_history['timestamp'].dt.date == datetime.now().date()]
        print(f"Today's trades: {len(today_trades)} | Avg sentiment: {today_trades['sentiment'].mean():.3f}")

while True:
    try:
        print(f"Running trading cycle at {datetime.now()}")
        run_trading_cycle()
        
        # Enhanced statistics using pandas
        if not sentiment_history.empty:
            recent_sentiment = sentiment_history.groupby('ticker')['sentiment'].last()
            print(f"Monitoring {len(recent_sentiment)} stocks | Avg market sentiment: {recent_sentiment.mean():.3f}")
        
        time.sleep(1800) 
    except Exception as e:
        print(f"Error: {e}")
        time.sleep(1800)
    
