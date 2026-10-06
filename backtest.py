# ============================================================
# backtest.py — Walk a trained bot through one stock's history
#
# Every number the dashboard shows comes from here. The books always
# reconcile: final value − capital = realised P&L of closed trades
#                                   + unrealised P&L of the open position.
# ============================================================

import numpy as np
import pandas as pd

from config import INITIAL_CAPITAL, TRANSACTION_COST
from trading_env import BUY, HOLD, SELL, TradingEnv


def action_probabilities(model, obs):
    """The policy's probability for HOLD, BUY, SELL on one observation."""
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    probs = model.policy.get_distribution(obs_tensor).distribution.probs
    return probs.detach().cpu().numpy()[0]


def position_signal(raw_action, holding):
    """Translate a raw action into what it means for someone following the bot."""
    if holding:
        return "SELL" if raw_action == SELL else "HOLD"
    return "BUY" if raw_action == BUY else "WAIT"


def _window(df, start):
    return df[df.index >= pd.Timestamp(start)] if start is not None else df


def run_backtest(model, df, start=None, capital=INITIAL_CAPITAL,
                 cost=TRANSACTION_COST, risk_off=None):
    """Simulate following the bot from `start` (features still use the full
    history before it). `risk_off` is an optional boolean Series by date:
    on those days new buys are blocked and open positions are exited."""
    sim = _window(df, start)
    if risk_off is not None:
        risk_off = risk_off.astype(float).reindex(sim.index).ffill().fillna(0).astype(bool)

    env = TradingEnv(sim, capital, cost)
    obs, info = env.reset()
    records = []
    while True:
        raw = int(model.predict(obs, deterministic=True)[0])
        action, note = raw, None
        if risk_off is not None and risk_off.loc[info["date"]]:
            if raw == BUY and env.shares == 0:
                action, note = HOLD, "BUY blocked — market risk-off"
            elif env.shares > 0 and raw != SELL:
                action, note = SELL, "Exit — market risk-off"
        records.append({
            "date": info["date"], "close": info["close"], "value": info["portfolio_value"],
            "shares": info["shares"], "cash": info["cash"],
            "event": info["event"], "fill_price": info["fill_price"],
            "raw_action": raw, "action": action, "note": note,
        })
        if env.t >= env.end:
            break
        obs, _, _, _, info = env.step(action)

    daily = pd.DataFrame(records).set_index("date")
    trades = pd.DataFrame(env.trades)
    open_pos = env.open_position()
    holding = env.shares > 0
    final_value = env.portfolio_value()
    realised = float(trades["pnl"].sum()) if len(trades) else 0.0
    unrealised = open_pos["unrealised_pnl"] if open_pos else 0.0

    probs = action_probabilities(model, obs) if hasattr(model, "policy") else None
    last = daily.iloc[-1]
    return {
        "daily": daily,
        "trades": trades,
        "open_position": open_pos,
        "capital": capital,
        "final_value": final_value,
        "realised_pnl": realised,
        "unrealised_pnl": unrealised,
        "reconciles": abs((final_value - capital) - (realised + unrealised)) < 0.01,
        "metrics": performance(daily["value"], capital, trades, daily["shares"]),
        "live": {
            "date": daily.index[-1],
            "raw_action": int(last["raw_action"]),
            "action": int(last["action"]),
            "note": last["note"],
            "holding": holding,
            "signal": position_signal(int(last["raw_action"]), holding),
            "probabilities": None if probs is None else {
                "HOLD": float(probs[HOLD]), "BUY": float(probs[BUY]), "SELL": float(probs[SELL])},
        },
    }


def performance(values, capital, trades=None, shares=None):
    final = float(values.iloc[-1])
    years = (values.index[-1] - values.index[0]).days / 365.25
    rets = values.pct_change().dropna()
    closed = trades if trades is not None else pd.DataFrame()
    return {
        "final_value": final,
        "total_return_pct": (final / capital - 1) * 100,
        "cagr_pct": ((final / capital) ** (1 / years) - 1) * 100 if years >= 1 else np.nan,
        "max_drawdown_pct": float((values / values.cummax() - 1).min() * 100),
        "sharpe": float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else np.nan,
        "trades": int(len(closed)),
        "win_rate_pct": float((closed["pnl"] > 0).mean() * 100) if len(closed) else np.nan,
        "exposure_pct": float((shares > 0).mean() * 100) if shares is not None else np.nan,
    }


def buy_and_hold(df, start=None, capital=INITIAL_CAPITAL, cost=TRANSACTION_COST):
    """Buy whole shares at the first day's open, hold, mark at each close."""
    sim = _window(df, start)
    entry = float(sim["Open"].iloc[0])
    shares = int(capital // (entry * (1 + cost)))
    leftover = capital - shares * entry * (1 + cost)
    return leftover + shares * sim["Close"]


def index_growth(market, dates, capital=INITIAL_CAPITAL):
    """₹capital in the NIFTY 50 index (no costs) over the same dates."""
    nifty = market["nifty"].reindex(dates).ffill().bfill()
    return capital * nifty / nifty.iloc[0]


def signal_outcomes(result, df, capital=INITIAL_CAPITAL, cost=TRANSACTION_COST):
    """For every BUY the bot made: what ₹capital put in at that signal became —
    at the bot's SELL (or today, if still open), and if simply held to today."""
    rows = []
    last_close = float(df["Close"].iloc[-1])
    entries = [dict(t) for _, t in result["trades"].iterrows()] if len(result["trades"]) else []
    if result["open_position"]:
        entries.append(dict(result["open_position"], exit_date=None, exit_price=None))
    for t in entries:
        shares = int(capital // (t["entry_price"] * (1 + cost)))
        if shares == 0:
            continue
        leftover = capital - shares * t["entry_price"] * (1 + cost)
        if t["exit_date"] is not None:
            at_exit = leftover + shares * t["exit_price"] * (1 - cost)
            status = "Closed"
        else:
            at_exit = leftover + shares * last_close * (1 - cost)
            status = "Open"
        held_today = leftover + shares * last_close * (1 - cost)
        rows.append({
            "Buy date": t["entry_date"], "Buy price": t["entry_price"], "Shares": shares,
            "Sell date": t["exit_date"], "Sell price": t["exit_price"], "Status": status,
            "Following bot": at_exit, "Bot return %": (at_exit / capital - 1) * 100,
            "Held to today": held_today, "Hold return %": (held_today / capital - 1) * 100,
        })
    return pd.DataFrame(rows)


def evaluate_universe(model, frames, start=None, capital=INITIAL_CAPITAL,
                      cost=TRANSACTION_COST, risk_off=None):
    """Bot vs buy-and-hold for every stock in `frames`."""
    rows = []
    for ticker, df in frames.items():
        sim = _window(df, start)
        if len(sim) < 20:
            continue
        r = run_backtest(model, df, start, capital, cost, risk_off)
        bh = buy_and_hold(df, start, capital, cost)
        rows.append({
            "ticker": ticker,
            "bot_return_pct": r["metrics"]["total_return_pct"],
            "bh_return_pct": (bh.iloc[-1] / capital - 1) * 100,
            "bot_max_dd_pct": r["metrics"]["max_drawdown_pct"],
            "bh_max_dd_pct": float((bh / bh.cummax() - 1).min() * 100),
            "trades": r["metrics"]["trades"],
            "win_rate_pct": r["metrics"]["win_rate_pct"],
            "exposure_pct": r["metrics"]["exposure_pct"],
            "signal": r["live"]["signal"],
        })
    return pd.DataFrame(rows)


def summarize_evaluation(table):
    if table.empty:
        return {}
    return {
        "stocks": int(len(table)),
        "bot_avg_return_pct": float(table["bot_return_pct"].mean()),
        "bh_avg_return_pct": float(table["bh_return_pct"].mean()),
        "bot_beats_bh_pct": float((table["bot_return_pct"] > table["bh_return_pct"]).mean() * 100),
        "bot_avg_max_dd_pct": float(table["bot_max_dd_pct"].mean()),
        "bh_avg_max_dd_pct": float(table["bh_max_dd_pct"].mean()),
        "avg_trades": float(table["trades"].mean()),
        "avg_exposure_pct": float(table["exposure_pct"].mean()),
    }
