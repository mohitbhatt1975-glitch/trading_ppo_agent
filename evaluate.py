# ============================================================
# evaluate.py — Out-of-sample report card for the bots
#
#   python evaluate.py               all trained bots
#   python evaluate.py --bot v40     one bot
#
# Runs each bot over the held-out test period (data it never trained on)
# for every stock in its universe, with and without the market-risk filter,
# and compares against simply buying and holding.
# Writes models/<bot>.json (summary) and models/<bot>_eval.csv (per stock).
# ============================================================

import argparse
import json
import os

import pandas as pd
from stable_baselines3 import PPO

from backtest import evaluate_universe, summarize_evaluation
from config import BOTS
from data import load_market, load_universe
from market_regime import breadth_series, regime_history, risk_off_mask


def read_metadata(bot):
    path = bot.model_path + ".json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def write_metadata(bot, meta):
    with open(bot.model_path + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)


def evaluate_bot(bot, model=None, market=None, frames=None, test_start=None):
    market = market if market is not None else load_market()
    if frames is None:
        frames, _ = load_universe(bot.universe, market)
    model = model or PPO.load(bot.model_path, device="cpu")
    meta = read_metadata(bot)
    test_start = pd.Timestamp(test_start or meta.get("test_start") or market.index[-252])

    risk_off = risk_off_mask(regime_history(market, breadth_series(frames)))
    plain = evaluate_universe(model, frames, test_start)
    guarded = evaluate_universe(model, frames, test_start, risk_off=risk_off)

    table = plain.merge(
        guarded[["ticker", "bot_return_pct", "bot_max_dd_pct"]].rename(columns={
            "bot_return_pct": "bot_filtered_return_pct", "bot_max_dd_pct": "bot_filtered_max_dd_pct"}),
        on="ticker")
    table.to_csv(bot.model_path + "_eval.csv", index=False)

    meta["evaluation"] = {
        "test_start": str(test_start.date()),
        "test_end": str(market.index[-1].date()),
        "bot": summarize_evaluation(plain),
        "bot_with_risk_filter": summarize_evaluation(guarded),
    }
    write_metadata(bot, meta)
    return meta["evaluation"], table


def print_report(bot, ev):
    b, g = ev["bot"], ev["bot_with_risk_filter"]
    print(f"\n  {bot.name.replace('—', '-')}  |  out-of-sample {ev['test_start']} to {ev['test_end']}"
          f"  |  {b['stocks']} stocks")
    print(f"  {'':24s}{'Avg return':>12s}{'Avg max DD':>12s}{'Beats B&H':>11s}")
    print(f"  {'Buy & hold':24s}{b['bh_avg_return_pct']:11.1f}%{b['bh_avg_max_dd_pct']:11.1f}%{'':>11s}")
    print(f"  {'Bot':24s}{b['bot_avg_return_pct']:11.1f}%{b['bot_avg_max_dd_pct']:11.1f}%"
          f"{b['bot_beats_bh_pct']:10.0f}%")
    print(f"  {'Bot + risk filter':24s}{g['bot_avg_return_pct']:11.1f}%{g['bot_avg_max_dd_pct']:11.1f}%"
          f"{g['bot_beats_bh_pct']:10.0f}%")
    print(f"  Avg trades per stock: {b['avg_trades']:.1f}   Avg time invested: {b['avg_exposure_pct']:.0f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", choices=list(BOTS), help="evaluate one bot (default: all trained)")
    args = parser.parse_args()

    market = load_market()
    for key in [args.bot] if args.bot else BOTS:
        bot = BOTS[key]
        if not os.path.exists(bot.model_path + ".zip"):
            print(f"\n  {key}: no trained model at {bot.model_path}.zip - run train.py --bot {key}")
            continue
        ev, _ = evaluate_bot(bot, market=market)
        print_report(bot, ev)
