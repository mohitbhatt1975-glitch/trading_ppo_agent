# clean_cache.py — Remove high price stock cache files
import os

remove_tickers = [
    "MRF.NS", "PAGEIND.NS", "HONAUT.NS", "3MINDIA.NS",
    "ABBOTINDIA.NS", "FORCEMOT.NS", "DIXON.NS", "MARUTI.NS",
    "APARINDS.NS", "BAJAJHLDNG.NS", "PGHH.NS", "ULTRACEMCO.NS",
    "VOLTAMP.NS", "GILLETTE.NS", "BAJAJ-AUTO.NS"
]

print("Cleaning cache files...")
removed = 0
for ticker in remove_tickers:
    cache_file = f"cache/{ticker.replace('.', '_')}.csv"
    if os.path.exists(cache_file):
        os.remove(cache_file)
        print(f"Deleted: {cache_file}")
        removed += 1
    else:
        print(f"Not found: {cache_file}")

print(f"\nDone! Removed {removed} cache files.")
print("Now retrain the universal bot.")