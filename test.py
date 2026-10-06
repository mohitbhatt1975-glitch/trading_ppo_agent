import yfinance as yf
import pandas as pd

print("All libraries working!")
data = yf.download("RELIANCE.NS", period="5d")
print(data)