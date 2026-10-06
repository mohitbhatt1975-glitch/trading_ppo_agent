# ============================================================
# data.py — Downloads stock data, caches locally
# ============================================================

import yfinance as yf
import pandas as pd
import numpy as np
import os

CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def get_stock_data(ticker, period="2y", force_refresh=False):
    cache_file = os.path.join(CACHE_DIR, f"{ticker.replace('.', '_')}.csv")

    # Load from cache if exists
    if os.path.exists(cache_file) and not force_refresh:
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return df

    # Otherwise download
    print(f"Downloading {ticker}...")
    df = yf.download(ticker, period=period, progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["MA20"]  = df["Close"].rolling(window=20).mean()
    df["MA50"]  = df["Close"].rolling(window=50).mean()
    df["MA200"] = df["Close"].rolling(window=200).mean()
    df["RSI"]   = calculate_rsi(df["Close"])
    df.dropna(inplace=True)
    df["Ticker"] = ticker

    # Save to cache
    df.to_csv(cache_file)
    return df

def get_multi_stock_data(stock_list, period="2y", force_refresh=False):
    all_data = []
    failed = []

    for ticker in stock_list:
        try:
            df = get_stock_data(ticker, period, force_refresh)
            if len(df) > 100:
                all_data.append(df)
        except Exception as e:
            print(f"Failed: {ticker} — {e}")
            failed.append(ticker)

    if failed:
        print(f"Failed tickers: {failed}")

    return pd.concat(all_data)