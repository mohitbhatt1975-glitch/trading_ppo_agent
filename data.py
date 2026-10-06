# ============================================================
# data.py — Price download + cache, indicators, model features
# ============================================================

import os
import time

import numpy as np
import pandas as pd
import yfinance as yf

from config import CACHE_MAX_AGE_HOURS, HISTORY_PERIOD, MIN_ROWS, PRICE_CACHE_DIR

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Market-wide series used for the regime filter and as model inputs
MARKET_TICKERS = {
    "nifty":  "^NSEI",       # NIFTY 50
    "vix":    "^INDIAVIX",   # India VIX (fear gauge)
    "brent":  "BZ=F",        # Brent crude, USD
    "usdinr": "INR=X",       # USD/INR
}

# Observation features for the PPO bots. All are scale-free (ratios, returns),
# so a ₹50 stock and a ₹5,000 stock look alike to the model. The multiplier
# brings each to roughly unit size.
FEATURE_SCALE = {
    "f_close_ma20":    10,   # close vs 20-day average
    "f_close_ma50":    5,
    "f_close_ma200":   2,
    "f_rsi":           2,    # RSI(14) centred on 50
    "f_volume_ratio":  1,    # log(volume / 20-day avg volume)
    "f_ret_5d":        10,
    "f_ret_20d":       5,
    "f_volatility":    2,    # 20-day annualised volatility
    "f_atr":           20,   # ATR(14) as % of price
    "f_rel_strength":  3,    # 60-day return minus NIFTY's
    "f_nifty_ma200":   5,    # NIFTY vs its 200-day average
    "f_nifty_ret_20d": 10,
    "f_vix":           1,    # log(VIX / 15)
}
FEATURE_COLUMNS = list(FEATURE_SCALE)


class DataUnavailable(Exception):
    pass


# ------------------------------------------------------------
# Download + cache
# ------------------------------------------------------------
def _cache_file(ticker):
    safe = "".join(c if c.isalnum() else "_" for c in ticker)
    return os.path.join(PRICE_CACHE_DIR, f"{safe}.csv")


def _is_fresh(path, max_age_hours):
    return os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_hours * 3600


def _read_cache(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _clean(df):
    if df is None or len(df) == 0:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in PRICE_COLUMNS if c in df.columns]].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def _save(ticker, df):
    """Write a fresh download. Yahoo occasionally drops the latest bar for a
    while, so recent cached rows the new download lacks are kept."""
    path = _cache_file(ticker)
    old = _read_cache(path)
    if len(old) and old.index[-1] > df.index[-1]:
        df = pd.concat([df, old[old.index > df.index[-1]][df.columns]])
    os.makedirs(PRICE_CACHE_DIR, exist_ok=True)
    df.to_csv(path)
    return df


def load_prices(ticker, force_refresh=False, max_age_hours=CACHE_MAX_AGE_HOURS):
    """OHLCV for one ticker. Uses the cache while it is fresh; an empty or
    failed download never overwrites good cached data."""
    path = _cache_file(ticker)
    if not force_refresh and _is_fresh(path, max_age_hours):
        df = _read_cache(path)
        if len(df):
            return df
    try:
        df = _clean(yf.download(ticker, period=HISTORY_PERIOD, progress=False, auto_adjust=True))
    except Exception:
        df = pd.DataFrame()
    if len(df):
        return _save(ticker, df)
    df = _read_cache(path)          # download failed — fall back to stale cache
    if len(df):
        return df
    raise DataUnavailable(f"No price data for {ticker}")


def load_many(tickers, force_refresh=False, max_age_hours=CACHE_MAX_AGE_HOURS, chunk_size=25):
    """OHLCV for many tickers, downloading stale ones in batches.
    Returns ({ticker: DataFrame}, [failed tickers])."""
    stale = [t for t in tickers if force_refresh or not _is_fresh(_cache_file(t), max_age_hours)]
    for i in range(0, len(stale), chunk_size):
        chunk = stale[i:i + chunk_size]
        try:
            raw = yf.download(chunk, period=HISTORY_PERIOD, progress=False, auto_adjust=True,
                              group_by="ticker", threads=True)
        except Exception:
            continue
        level0 = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
        for t in chunk:
            df = _clean(raw[t].copy()) if t in level0 else pd.DataFrame()
            if len(df):
                _save(t, df)
        if i + chunk_size < len(stale):
            time.sleep(1)           # be gentle with Yahoo's rate limit

    frames, failed = {}, []
    for t in tickers:
        df = _read_cache(_cache_file(t))
        if len(df):
            frames[t] = df
        else:
            failed.append(t)
    return frames, failed


def load_market(force_refresh=False, max_age_hours=CACHE_MAX_AGE_HOURS):
    """Daily closes of NIFTY, India VIX, Brent and USD/INR on NSE trading days,
    plus the NIFTY moving averages the features and regime filter need."""
    frames, _ = load_many(list(MARKET_TICKERS.values()), force_refresh, max_age_hours)
    closes = {name: frames[t]["Close"] for name, t in MARKET_TICKERS.items() if t in frames}
    if "nifty" not in closes:
        raise DataUnavailable("NIFTY 50 data unavailable")
    market = pd.DataFrame(closes).sort_index().ffill().reindex(closes["nifty"].index)
    if "vix" not in market:
        market["vix"] = 15.0
    market["vix"] = market["vix"].ffill().fillna(15.0)
    market["nifty_ma50"] = market["nifty"].rolling(50).mean()
    market["nifty_ma200"] = market["nifty"].rolling(200).mean()
    return market


# ------------------------------------------------------------
# Indicators
# ------------------------------------------------------------
def rsi(close, period=14):
    """RSI with Wilder's smoothing (matches TradingView / broker charts)."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def atr(df, period=14):
    prev_close = df["Close"].shift()
    true_range = pd.concat([df["High"] - df["Low"],
                            (df["High"] - prev_close).abs(),
                            (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def add_indicators(df):
    out = df.copy()
    out["MA20"] = out["Close"].rolling(20).mean()
    out["MA50"] = out["Close"].rolling(50).mean()
    out["MA200"] = out["Close"].rolling(200).mean()
    out["RSI"] = rsi(out["Close"])
    out["ATR"] = atr(out)
    out["VolMA20"] = out["Volume"].rolling(20).mean()
    return out


def build_features(df, market):
    """Indicators + the scaled model features. Drops the warm-up rows."""
    out = add_indicators(df)
    close = out["Close"]
    m = market.reindex(out.index).ffill()
    nifty_60d = market["nifty"].pct_change(60).reindex(out.index).ffill()

    raw = pd.DataFrame(index=out.index)
    raw["f_close_ma20"] = close / out["MA20"] - 1
    raw["f_close_ma50"] = close / out["MA50"] - 1
    raw["f_close_ma200"] = close / out["MA200"] - 1
    raw["f_rsi"] = out["RSI"] / 100 - 0.5
    raw["f_volume_ratio"] = np.log((out["Volume"] + 1) / (out["VolMA20"] + 1))
    raw["f_ret_5d"] = close.pct_change(5)
    raw["f_ret_20d"] = close.pct_change(20)
    raw["f_volatility"] = close.pct_change().rolling(20).std() * np.sqrt(252)
    raw["f_atr"] = out["ATR"] / close
    raw["f_rel_strength"] = close.pct_change(60) - nifty_60d
    raw["f_nifty_ma200"] = m["nifty"] / m["nifty_ma200"] - 1
    raw["f_nifty_ret_20d"] = market["nifty"].pct_change(20).reindex(out.index).ffill()
    raw["f_vix"] = np.log(m["vix"] / 15)

    for col, scale in FEATURE_SCALE.items():
        out[col] = (raw[col] * scale).replace([np.inf, -np.inf], np.nan).clip(-5, 5)
    return out.dropna(subset=FEATURE_COLUMNS + ["Open", "Close"])


def load_universe(tickers, market, force_refresh=False, max_age_hours=CACHE_MAX_AGE_HOURS):
    """Feature frames for a bot's universe. Returns ({ticker: df}, [skipped])."""
    frames, failed = load_many(tickers, force_refresh, max_age_hours)
    out = {}
    for t, df in frames.items():
        feats = build_features(df, market)
        if len(feats) >= MIN_ROWS:
            out[t] = feats
        else:
            failed.append(t)
    return out, failed


def split_by_date(frames, test_start):
    """Train on rows before test_start, test on rows from test_start."""
    test_start = pd.Timestamp(test_start)
    train = {t: df[df.index < test_start] for t, df in frames.items()}
    test = {t: df[df.index >= test_start] for t, df in frames.items()}
    return ({t: df for t, df in train.items() if len(df) >= MIN_ROWS},
            {t: df for t, df in test.items() if len(df) >= 20})
