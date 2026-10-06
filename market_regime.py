# ============================================================
# market_regime.py — Market-wide risk filter (the "crash guard")
#
# Scores the market every day from a handful of signals institutions watch.
# The score drives a regime:
#   RISK_ON  — normal conditions, bot signals pass through
#   CAUTION  — stress building, new BUYs flagged
#   RISK_OFF — crash-like conditions, new BUYs blocked and open positions exited
# Once RISK_OFF, the filter stays on until the score drops below
# RISK_OFF_SCORE - 1, so a score hovering at 4-5 doesn't flip it daily.
# (A wider buffer — waiting for full calm — sat out too much of the 2020 rebound.)
# ============================================================

import pandas as pd

RISK_ON, CAUTION, RISK_OFF = "RISK_ON", "CAUTION", "RISK_OFF"
CAUTION_SCORE = 3
RISK_OFF_SCORE = 5
MAX_SCORE = 10

COMPONENTS = [
    # (column, label, max points, how it scores)
    ("trend",     "NIFTY trend",          2, "+1 below 200-DMA, +2 if 50-DMA is also below 200-DMA"),
    ("drawdown",  "NIFTY drawdown",       2, "+1 if >10% below 1-year high, +2 if >20%"),
    ("vix",       "India VIX level",      2, "+1 above 20, +2 above 25"),
    ("vix_spike", "VIX spike",            1, "+1 if VIX rose >30% in 5 days"),
    ("crude",     "Crude oil shock",      1, "+1 if Brent rose >15% in 20 days"),
    ("rupee",     "Rupee stress",         1, "+1 if USD/INR rose >2% in 20 days"),
    ("breadth",   "Market breadth",       1, "+1 if <30% of the bot's stocks are above their 50-DMA"),
]


def breadth_series(frames):
    """Share of stocks (0–1) closing above their 50-day average, per day."""
    above = {}
    for t, df in frames.items():
        if "MA50" in df:
            above[t] = (df["Close"] > df["MA50"]).astype(float).where(df["MA50"].notna())
    if not above:
        return None
    wide = pd.DataFrame(above)
    return wide.mean(axis=1).where(wide.notna().sum(axis=1) >= 10)


def regime_history(market, breadth=None):
    """Daily component points, total score and regime state."""
    m = market
    pts = pd.DataFrame(index=m.index)

    below_200 = m["nifty"] < m["nifty_ma200"]
    death_cross = m["nifty_ma50"] < m["nifty_ma200"]
    pts["trend"] = below_200.astype(int) + (below_200 & death_cross).astype(int)

    dd = m["nifty"] / m["nifty"].rolling(252, min_periods=20).max() - 1
    pts["drawdown"] = (dd < -0.10).astype(int) + (dd < -0.20).astype(int)

    pts["vix"] = (m["vix"] > 20).astype(int) + (m["vix"] > 25).astype(int)
    pts["vix_spike"] = (m["vix"] / m["vix"].shift(5) > 1.30).astype(int)

    pts["crude"] = (m["brent"].pct_change(20) > 0.15).astype(int) if "brent" in m else 0
    pts["rupee"] = (m["usdinr"].pct_change(20) > 0.02).astype(int) if "usdinr" in m else 0

    if breadth is not None:
        b = breadth.reindex(m.index).ffill()
        pts["breadth"] = (b < 0.30).astype(int)
    else:
        pts["breadth"] = 0

    out = pts.copy()
    out["score"] = pts.sum(axis=1)
    out["nifty_drawdown"] = dd
    if breadth is not None:
        out["breadth_pct"] = breadth.reindex(m.index).ffill()

    states, state = [], RISK_ON
    for score in out["score"]:
        if score >= RISK_OFF_SCORE or (state == RISK_OFF and score >= RISK_OFF_SCORE - 1):
            state = RISK_OFF
        else:
            state = CAUTION if score >= CAUTION_SCORE else RISK_ON
        states.append(state)
    out["state"] = states
    return out


def current_regime(market, history):
    """Today's regime with a readable breakdown of each component."""
    last = history.iloc[-1]
    m = market.iloc[-1]

    def pct(x):
        return f"{x * 100:+.1f}%"

    values = {
        "trend": f"NIFTY {m['nifty']:,.0f} vs 200-DMA {m['nifty_ma200']:,.0f}",
        "drawdown": f"{pct(last['nifty_drawdown'])} from 1-year high",
        "vix": f"VIX {m['vix']:.1f}",
        "vix_spike": f"5-day change {pct(market['vix'].iloc[-1] / market['vix'].iloc[-6] - 1)}",
        "crude": (f"Brent ${m['brent']:.1f}, 20-day {pct(market['brent'].iloc[-1] / market['brent'].iloc[-21] - 1)}"
                  if "brent" in market else "n/a"),
        "rupee": (f"USD/INR {m['usdinr']:.2f}, 20-day {pct(market['usdinr'].iloc[-1] / market['usdinr'].iloc[-21] - 1)}"
                  if "usdinr" in market else "n/a"),
        "breadth": (f"{last['breadth_pct'] * 100:.0f}% above 50-DMA"
                    if "breadth_pct" in history and pd.notna(last.get("breadth_pct")) else "n/a"),
    }
    rows = [{"Factor": label, "Reading": values[col], "Points": int(last[col]),
             "Max": mx, "Rule": rule} for col, label, mx, rule in COMPONENTS]
    return {"state": last["state"], "score": int(last["score"]), "date": history.index[-1],
            "components": pd.DataFrame(rows)}


def risk_off_mask(history):
    """True on days the filter blocks new buys and exits positions."""
    return history["state"] == RISK_OFF
