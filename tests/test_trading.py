# ============================================================
# tests/test_trading.py — Accounting checks for the env and backtester
# Run:  python -m unittest discover tests
# ============================================================

import math
import unittest

import numpy as np
import pandas as pd

from backtest import buy_and_hold, run_backtest, signal_outcomes
from data import FEATURE_COLUMNS
from trading_env import BUY, HOLD, SELL, TradingEnv

COST = 0.001


def make_frame(opens, closes):
    dates = pd.bdate_range("2024-01-01", periods=len(closes))
    df = pd.DataFrame({"Open": opens, "Close": closes}, index=dates)
    for col in FEATURE_COLUMNS:
        df[col] = 0.0
    return df


class ScriptedModel:
    """Stands in for a PPO model: returns a fixed action per step."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.i = 0

    def predict(self, obs, deterministic=True):
        a = self.actions[self.i] if self.i < len(self.actions) else HOLD
        self.i += 1
        return np.array(a), None


class EnvAccountingTest(unittest.TestCase):
    def test_round_trip_matches_hand_calculation(self):
        df = make_frame(opens=[100, 101, 110, 120, 130], closes=[100, 105, 115, 125, 128])
        env = TradingEnv(df, 100_000, COST)
        env.reset()
        env.step(BUY)                       # decided day 0, filled day 1 open = 101
        shares = math.floor(100_000 / (101 * 1.001))
        self.assertEqual(env.shares, shares)
        env.step(HOLD)
        env.step(SELL)                      # filled day 3 open = 120
        expected_cash = 100_000 - shares * 101 * 1.001 + shares * 120 * 0.999
        self.assertAlmostEqual(env.cash, expected_cash, places=6)
        self.assertEqual(len(env.trades), 1)
        self.assertAlmostEqual(env.trades[0]["pnl"], expected_cash - 100_000, places=6)

    def test_meaningless_actions_do_nothing(self):
        df = make_frame(opens=[100] * 5, closes=[100] * 5)
        env = TradingEnv(df, 100_000, COST)
        env.reset()
        env.step(SELL)                      # nothing to sell
        self.assertEqual((env.shares, env.cash), (0, 100_000))
        env.step(BUY)
        held = env.shares
        env.step(BUY)                       # already holding
        self.assertEqual(env.shares, held)
        self.assertEqual(env.trade_count, 1)

    def test_fill_uses_next_open_not_signal_close(self):
        df = make_frame(opens=[100, 200], closes=[100, 200])
        env = TradingEnv(df, 100_000, COST)
        env.reset()
        _, _, _, _, info = env.step(BUY)
        self.assertEqual(info["fill_price"], 200)

    def test_reward_is_risk_adjusted_log_change(self):
        df = make_frame(opens=[100, 100, 100], closes=[100, 100, 110])
        env = TradingEnv(df, 100_000, COST, risk_aversion=0.5)
        env.reset()
        v0 = env.portfolio_value()
        env.step(BUY)
        v1 = env.portfolio_value()
        _, reward, _, _, _ = env.step(HOLD)
        v2 = env.portfolio_value()
        r = math.log(v2 / v1)
        self.assertAlmostEqual(reward, (r - 0.5 * r * r) * 100, places=9)
        self.assertLess(v1, v0)             # brokerage paid on entry


class BacktestTest(unittest.TestCase):
    def test_books_reconcile_for_random_trading(self):
        rng = np.random.default_rng(7)
        for _ in range(25):
            n = 120
            closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
            opens = closes * np.exp(rng.normal(0, 0.005, n))
            df = make_frame(opens, closes)
            model = ScriptedModel(rng.integers(0, 3, n))
            r = run_backtest(model, df, capital=100_000, cost=COST)
            self.assertTrue(r["reconciles"])
            lhs = r["final_value"] - 100_000
            self.assertAlmostEqual(lhs, r["realised_pnl"] + r["unrealised_pnl"], places=4)
            self.assertAlmostEqual(r["daily"]["value"].iloc[-1], r["final_value"], places=6)

    def test_open_position_is_marked_not_force_sold(self):
        df = make_frame(opens=[100, 100, 100, 100], closes=[100, 100, 100, 150])
        r = run_backtest(ScriptedModel([BUY]), df, capital=100_000, cost=COST)
        self.assertTrue(r["live"]["holding"])
        self.assertEqual(len(r["trades"]), 0)
        shares = r["open_position"]["shares"]
        self.assertAlmostEqual(r["unrealised_pnl"], shares * 150 - shares * 100 * 1.001, places=6)
        self.assertEqual(r["live"]["signal"], "HOLD")

    def test_risk_off_blocks_buys_and_exits(self):
        df = make_frame(opens=[100] * 6, closes=[100] * 6)
        risk_off = pd.Series([True, True, False, False, True, True], index=df.index)
        r = run_backtest(ScriptedModel([BUY, BUY, BUY, HOLD, HOLD, HOLD]), df,
                         capital=100_000, cost=COST, risk_off=risk_off)
        events = r["daily"]["event"].tolist()
        self.assertEqual(events[1], None)    # day-0 BUY blocked
        self.assertEqual(events[3], "BUY")   # day-2 BUY allowed, filled day 3
        self.assertEqual(events[5], "SELL")  # day-4 forced exit, filled day 5

    def test_buy_and_hold(self):
        df = make_frame(opens=[100, 100, 100], closes=[100, 120, 90])
        bh = buy_and_hold(df, capital=100_000, cost=COST)
        shares = math.floor(100_000 / (100 * 1.001))
        leftover = 100_000 - shares * 100 * 1.001
        self.assertAlmostEqual(bh.iloc[1], leftover + shares * 120, places=6)
        self.assertAlmostEqual(bh.iloc[2], leftover + shares * 90, places=6)

    def test_signal_outcomes_scale_to_capital(self):
        df = make_frame(opens=[100, 100, 100, 200, 200], closes=[100, 100, 100, 200, 250])
        r = run_backtest(ScriptedModel([BUY, HOLD, SELL]), df, capital=100_000, cost=COST)
        out = signal_outcomes(r, df, capital=50_000, cost=COST)
        row = out.iloc[0]
        shares = math.floor(50_000 / (100 * 1.001))
        leftover = 50_000 - shares * 100 * 1.001
        self.assertEqual(row["Shares"], shares)
        self.assertAlmostEqual(row["Following bot"], leftover + shares * 200 * 0.999, places=6)
        self.assertAlmostEqual(row["Held to today"], leftover + shares * 250 * 0.999, places=6)


class CacheTest(unittest.TestCase):
    def test_save_keeps_recent_rows_missing_from_new_download(self):
        import tempfile
        import data
        with tempfile.TemporaryDirectory() as tmp:
            original_dir, data.PRICE_CACHE_DIR = data.PRICE_CACHE_DIR, tmp
            try:
                cols = ["Open", "High", "Low", "Close", "Volume"]
                old = pd.DataFrame(1.0, index=pd.bdate_range("2026-10-01", periods=4), columns=cols)
                old.index.name = "Date"
                data._save("^TEST", old)
                new = pd.DataFrame(2.0, index=pd.bdate_range("2026-09-30", periods=3), columns=cols)
                saved = data._save("^TEST", new)
                self.assertEqual(saved.index[-1], old.index[-1])          # dropped bar kept
                self.assertEqual(saved.loc["2026-10-01", "Close"], 2.0)   # overlap uses new data
                self.assertEqual(len(data._read_cache(data._cache_file("^TEST"))), 5)
            finally:
                data.PRICE_CACHE_DIR = original_dir


if __name__ == "__main__":
    unittest.main()
