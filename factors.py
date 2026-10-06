# ============================================================
# factors.py — Volume, money-flow, trend and risk factors for one stock
#
# The kind of checklist an institutional desk runs before acting on a
# signal: is volume confirming the move, is money flowing in or out, is the
# stock leading or lagging the market, and how hard would a crash hit it.
# ============================================================

import numpy as np
import pandas as pd

BULLISH, NEUTRAL, BEARISH = "Bullish", "Neutral", "Bearish"


def chaikin_money_flow(df, period=20):
    span = (df["High"] - df["Low"]).replace(0, np.nan)
    multiplier = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / span).fillna(0)
    return (multiplier * df["Volume"]).rolling(period).sum() / df["Volume"].rolling(period).sum()


def on_balance_volume(df):
    return (np.sign(df["Close"].diff()).fillna(0) * df["Volume"]).cumsum()


def _ret(series, days):
    return series.iloc[-1] / series.iloc[-days - 1] - 1 if len(series) > days else np.nan


def analyze(df, market):
    """df: a feature frame (data.build_features output, needs OHLCV + MAs + RSI)."""
    close, volume = df["Close"], df["Volume"]
    nifty = market["nifty"].reindex(df.index).ffill()
    rows = []

    def add(group, name, value, signal, meaning):
        rows.append({"Group": group, "Factor": name, "Value": value, "Signal": signal, "What it means": meaning})

    # --- Volume & money flow ---------------------------------
    rel_vol = volume.iloc[-1] / volume.iloc[-21:-1].mean()
    day_move = close.iloc[-1] / close.iloc[-2] - 1
    if rel_vol >= 1.5:
        sig = BULLISH if day_move > 0 else BEARISH
        meaning = (f"Heavy volume on an {'up' if day_move > 0 else 'down'} day "
                   f"({'buying' if day_move > 0 else 'selling'} pressure)")
    else:
        sig, meaning = NEUTRAL, "Normal participation"
    add("Volume & flow", "Relative volume (today vs 20-day avg)", f"{rel_vol:.2f}×", sig, meaning)

    last20 = df.iloc[-20:]
    up = last20["Volume"][last20["Close"].diff() > 0].sum()
    down = last20["Volume"][last20["Close"].diff() < 0].sum()
    ud = up / down if down else np.inf
    add("Volume & flow", "Up-volume / down-volume (20 days)", f"{ud:.2f}",
        BULLISH if ud > 1.2 else BEARISH if ud < 0.8 else NEUTRAL,
        "More volume on up days = accumulation" if ud > 1.2 else
        "More volume on down days = distribution" if ud < 0.8 else "Balanced")

    cmf = chaikin_money_flow(df).iloc[-1]
    add("Volume & flow", "Chaikin money flow (20 days)", f"{cmf:+.2f}",
        BULLISH if cmf > 0.05 else BEARISH if cmf < -0.05 else NEUTRAL,
        "Closes near the day's high on volume (inflow)" if cmf > 0.05 else
        "Closes near the day's low on volume (outflow)" if cmf < -0.05 else "No clear flow")

    obv = on_balance_volume(df)
    obv_trend = obv.iloc[-1] - obv.iloc[-21]
    price_trend = close.iloc[-1] - close.iloc[-21]
    if obv_trend > 0 and price_trend > 0:
        sig, meaning = BULLISH, "Volume confirms the uptrend"
    elif obv_trend < 0 and price_trend < 0:
        sig, meaning = BEARISH, "Volume confirms the downtrend"
    elif obv_trend > 0:
        sig, meaning = BULLISH, "Volume rising while price falls (possible accumulation)"
    else:
        sig, meaning = BEARISH, "Price rising on fading volume (weak rally)"
    add("Volume & flow", "On-balance volume (20-day trend)", "rising" if obv_trend > 0 else "falling", sig, meaning)

    # --- Trend & momentum ------------------------------------
    above50, above200 = close.iloc[-1] > df["MA50"].iloc[-1], close.iloc[-1] > df["MA200"].iloc[-1]
    add("Trend & momentum", "Price vs 50-DMA / 200-DMA",
        f"{close.iloc[-1] / df['MA50'].iloc[-1] - 1:+.1%} / {close.iloc[-1] / df['MA200'].iloc[-1] - 1:+.1%}",
        BULLISH if above50 and above200 else BEARISH if not above50 and not above200 else NEUTRAL,
        "Above both averages (uptrend)" if above50 and above200 else
        "Below both averages (downtrend)" if not above50 and not above200 else "Mixed trend")

    r3, r6 = _ret(close, 63), _ret(close, 126)
    mom = (close.iloc[-22] / close.iloc[-253] - 1) if len(close) > 253 else np.nan
    add("Trend & momentum", "Momentum 3m / 6m / 12-1m",
        f"{r3:+.1%} / {r6:+.1%} / {mom:+.1%}" if not np.isnan(mom) else f"{r3:+.1%} / {r6:+.1%} / n/a",
        BULLISH if r6 > 0.05 and r3 > 0 else BEARISH if r6 < -0.05 and r3 < 0 else NEUTRAL,
        "Sustained positive momentum" if r6 > 0.05 and r3 > 0 else
        "Sustained negative momentum" if r6 < -0.05 and r3 < 0 else "No clear momentum")

    rs = r3 - _ret(nifty, 63)
    add("Trend & momentum", "Relative strength vs NIFTY (3m)", f"{rs:+.1%}",
        BULLISH if rs > 0.03 else BEARISH if rs < -0.03 else NEUTRAL,
        "Outperforming the market" if rs > 0.03 else "Lagging the market" if rs < -0.03 else "In line with market")

    rsi = df["RSI"].iloc[-1]
    add("Trend & momentum", "RSI (14)", f"{rsi:.0f}",
        BEARISH if rsi > 70 else BULLISH if rsi < 30 else NEUTRAL,
        "Overbought — pullback risk" if rsi > 70 else "Oversold — bounce possible" if rsi < 30 else "Neutral zone")

    high52 = df["High"].iloc[-252:].max()
    off_high = close.iloc[-1] / high52 - 1
    add("Trend & momentum", "Distance from 52-week high", f"{off_high:+.1%}",
        BULLISH if off_high > -0.05 else BEARISH if off_high < -0.25 else NEUTRAL,
        "Near highs (strength)" if off_high > -0.05 else
        "Deep below highs" if off_high < -0.25 else "Moderately off highs")

    # --- Risk / crash sensitivity ----------------------------
    daily = close.pct_change()
    vol_now = daily.iloc[-60:].std() * np.sqrt(252)
    vol_hist = (daily.rolling(60).std() * np.sqrt(252)).iloc[-756:].median()
    add("Risk", "Volatility 60-day (vs 3-year median)", f"{vol_now:.0%} (median {vol_hist:.0%})",
        BEARISH if vol_now > vol_hist * 1.3 else BULLISH if vol_now < vol_hist * 0.8 else NEUTRAL,
        "Unusually turbulent" if vol_now > vol_hist * 1.3 else
        "Unusually calm" if vol_now < vol_hist * 0.8 else "Normal volatility")

    pair = pd.concat([daily, nifty.pct_change()], axis=1).iloc[-252:].dropna()
    beta = pair.cov().iloc[0, 1] / pair.iloc[:, 1].var() if len(pair) > 60 else np.nan
    add("Risk", "Beta to NIFTY (1 year)", f"{beta:.2f}",
        BEARISH if beta > 1.2 else BULLISH if beta < 0.8 else NEUTRAL,
        f"Moves ~{beta:.1f}× the market — hit harder in a sell-off" if beta > 1.2 else
        f"Moves ~{beta:.1f}× the market — more defensive" if beta < 0.8 else "Moves roughly with the market")

    window = close.iloc[-252:]
    mdd = (window / window.cummax() - 1).min()
    add("Risk", "Max drawdown (1 year)", f"{mdd:.1%}",
        BEARISH if mdd < -0.30 else BULLISH if mdd > -0.15 else NEUTRAL,
        "Has fallen hard this year" if mdd < -0.30 else "Shallow drawdowns" if mdd > -0.15 else "Moderate drawdowns")

    table = pd.DataFrame(rows)
    score = int((table["Signal"] == BULLISH).sum() - (table["Signal"] == BEARISH).sum())
    return table, score, {"beta": beta, "rel_volume": rel_vol, "cmf": cmf}
