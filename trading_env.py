# ============================================================
# trading_env.py — Gymnasium environment for the PPO bots
#
# One episode = one stock over a window of trading days (training picks a
# random stock and a random 1-year window each episode; a backtest walks one
# stock's full history).
#
#   Actions : 0 = HOLD / WAIT, 1 = BUY (all-in), 2 = SELL (all-out)
#   Timing  : decision on day t's close, filled at day t+1's open
#   Money   : whole shares only, TRANSACTION_COST charged on buy and sell
#   Reward  : 100 × (r − RISK_AVERSION × r²), r = daily log change in portfolio
#             value (cash + shares × close). The r² term penalises volatility,
#             so the bot learns to sit out turbulent stretches.
# ============================================================

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config import INITIAL_CAPITAL, RISK_AVERSION, TRANSACTION_COST
from data import FEATURE_COLUMNS

HOLD, BUY, SELL = 0, 1, 2
ACTION_NAMES = {HOLD: "HOLD", BUY: "BUY", SELL: "SELL"}
POSITION_FEATURES = 3   # holding flag, unrealised return, days held


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data, initial_balance=INITIAL_CAPITAL,
                 transaction_cost=TRANSACTION_COST, episode_length=None,
                 risk_aversion=RISK_AVERSION):
        """data: one feature DataFrame (from data.build_features) or a dict
        {ticker: DataFrame}. episode_length=None runs the whole series."""
        super().__init__()
        frames = data if isinstance(data, dict) else {"": data}
        self.series = [
            {
                "ticker": ticker,
                "dates": df.index,
                "features": df[FEATURE_COLUMNS].to_numpy(np.float32),
                "open": df["Open"].to_numpy(np.float64),
                "close": df["Close"].to_numpy(np.float64),
            }
            for ticker, df in frames.items() if len(df) >= 2
        ]
        if not self.series:
            raise ValueError("TradingEnv needs at least one price series with 2+ rows")

        self.initial_balance = float(initial_balance)
        self.transaction_cost = transaction_cost
        self.episode_length = episode_length
        self.risk_aversion = risk_aversion

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-10, high=10, shape=(len(FEATURE_COLUMNS) + POSITION_FEATURES,), dtype=np.float32
        )

    # --------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if len(self.series) == 1:
            self.s = self.series[0]
        else:
            self.s = self.series[int(self.np_random.integers(len(self.series)))]

        n = len(self.s["close"])
        if self.episode_length and n > self.episode_length + 1:
            self.start = int(self.np_random.integers(0, n - self.episode_length - 1))
            self.end = self.start + self.episode_length
        else:
            self.start, self.end = 0, n - 1

        self.t = self.start
        self.cash = self.initial_balance
        self.shares = 0
        self.cost_basis = 0.0      # ₹ paid for the open position, brokerage included
        self.entry_price = 0.0
        self.entry_index = None
        self.trades = []           # closed trades only
        self.trade_count = 0       # number of buys
        return self._obs(), self._info()

    # --------------------------------------------------------
    def step(self, action):
        action = int(action)
        prev_value = self.portfolio_value()
        nxt = self.t + 1
        fill = self.s["open"][nxt]
        event = None

        if action == BUY and self.shares == 0:
            qty = int(self.cash // (fill * (1 + self.transaction_cost)))
            if qty > 0:
                cost = qty * fill * (1 + self.transaction_cost)
                self.cash -= cost
                self.shares = qty
                self.cost_basis = cost
                self.entry_price = fill
                self.entry_index = nxt
                self.trade_count += 1
                event = "BUY"

        elif action == SELL and self.shares > 0:
            proceeds = self.shares * fill * (1 - self.transaction_cost)
            pnl = proceeds - self.cost_basis
            entry_date, exit_date = self.s["dates"][self.entry_index], self.s["dates"][nxt]
            self.trades.append({
                "entry_date": entry_date,
                "entry_price": self.entry_price,
                "exit_date": exit_date,
                "exit_price": fill,
                "shares": self.shares,
                "invested": self.cost_basis,
                "proceeds": proceeds,
                "pnl": pnl,
                "return_pct": pnl / self.cost_basis * 100,
                "days_held": (exit_date - entry_date).days,
            })
            self.cash += proceeds
            self.shares = 0
            self.cost_basis = 0.0
            self.entry_price = 0.0
            self.entry_index = None
            event = "SELL"

        self.t = nxt
        value = self.portfolio_value()
        log_return = np.log(value / prev_value)
        reward = float((log_return - self.risk_aversion * log_return ** 2) * 100)
        truncated = self.t >= self.end          # end of window, not a true terminal state
        return self._obs(), reward, False, truncated, self._info(event, fill if event else None)

    # --------------------------------------------------------
    def portfolio_value(self):
        return self.cash + self.shares * self.s["close"][self.t]

    def open_position(self):
        """Mark-to-market details of the open position, or None."""
        if not self.shares:
            return None
        price = self.s["close"][self.t]
        return {
            "entry_date": self.s["dates"][self.entry_index],
            "entry_price": self.entry_price,
            "shares": self.shares,
            "invested": self.cost_basis,
            "market_value": self.shares * price,
            "unrealised_pnl": self.shares * price - self.cost_basis,
        }

    def _obs(self):
        if self.shares:
            unrealised = self.shares * self.s["close"][self.t] / self.cost_basis - 1
            days_held = (self.t - self.entry_index) / 50
        else:
            unrealised, days_held = 0.0, 0.0
        position = np.array([1.0 if self.shares else 0.0,
                             np.clip(unrealised * 5, -5, 5),
                             min(days_held, 2.0)], dtype=np.float32)
        return np.concatenate([self.s["features"][self.t], position])

    def _info(self, event=None, fill_price=None):
        return {
            "date": self.s["dates"][self.t],
            "close": self.s["close"][self.t],
            "event": event,
            "fill_price": fill_price,
            "shares": self.shares,
            "cash": self.cash,
            "portfolio_value": self.portfolio_value(),
            "trade_count": self.trade_count,
        }
