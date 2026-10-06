# ============================================================
# trading_env.py — FINAL VERSION (never change again)
# ============================================================

import numpy as np
import gymnasium as gym
from gymnasium import spaces

class TradingEnv(gym.Env):

    def __init__(self, df, initial_balance=100000):
        super(TradingEnv, self).__init__()

        self.df              = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = 0.001  # 0.1% brokerage

        self.action_space      = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        self.balance         = self.initial_balance
        self.position_value  = 0.0
        self.entry_price     = 0.0
        self.current_step    = 0
        self.total_profit    = 0.0
        self.trade_history   = []
        self.holding         = False
        self.hold_days       = 0
        self.trade_count     = 0

        return self._get_observation(), {}

    def _get_observation(self):
        row = self.df.iloc[self.current_step]
        obs = np.array([
            float(row["Close"])  / 10000,
            float(row["MA20"])   / 10000,
            float(row["MA50"])   / 10000,
            float(row["MA200"])  / 10000,
            float(row["RSI"])    / 100,
            float(row["Volume"]) / 1e8,
            self.balance         / self.initial_balance,
            float(self.holding)
        ], dtype=np.float32)
        return obs

    def step(self, action):
        row           = self.df.iloc[self.current_step]
        current_price = float(row["Close"])
        reward        = 0.0
        done          = False

        # --- BUY ---
        if action == 1 and not self.holding and self.balance > 0:
            invest_amount        = self.balance * 0.95
            brokerage            = invest_amount * self.transaction_cost
            self.position_value  = invest_amount - brokerage
            self.balance        -= invest_amount
            self.entry_price     = current_price
            self.holding         = True
            self.hold_days       = 0
            self.trade_count    += 1
            reward               = 0.0  # neutral on entry

        # --- SELL ---
        elif action == 2 and self.holding:
            pct_change   = (current_price - self.entry_price) / self.entry_price
            gross_value  = self.position_value * (1 + pct_change)
            brokerage    = gross_value * self.transaction_cost
            sell_value   = gross_value - brokerage
            profit       = sell_value - self.position_value

            # Reward shaping — asymmetric
            # Rewards small gains too, not just big ones
            if pct_change >= 0.05:       # 5%+ gain
                reward = pct_change * 100
            elif pct_change >= 0.02:     # 2-5% gain
                reward = pct_change * 60
            elif pct_change >= 0.005:    # 0.5-2% gain
                reward = pct_change * 30
            elif pct_change >= 0:        # tiny gain
                reward = pct_change * 10
            elif pct_change >= -0.02:    # small loss
                reward = pct_change * 50
            elif pct_change >= -0.05:    # medium loss
                reward = pct_change * 100
            else:                        # big loss
                reward = pct_change * 150

            self.balance      += sell_value
            self.total_profit += profit
            self.holding       = False
            self.hold_days     = 0

            self.trade_history.append({
                "entry_price" : round(self.entry_price, 2),
                "exit_price"  : round(current_price, 2),
                "profit"      : round(profit, 2),
                "pct_return"  : round(pct_change * 100, 2)
            })

            self.position_value = 0.0
            self.entry_price    = 0.0

        # --- HOLD ---
        elif action == 0:
            if self.holding:
                self.hold_days += 1
                if self.current_step > 0:
                    prev_price = float(self.df.iloc[self.current_step - 1]["Close"])
                    pct_move   = (current_price - prev_price) / prev_price
                    # Reward holding in uptrend, punish in downtrend
                    reward     = pct_move * 10
                # Punish holding too long without selling
                if self.hold_days > 30:
                    reward -= 0.05
            else:
                # CRITICAL FIX — punish not trading
                # Bot must learn that opportunity cost is real
                reward = -0.02

        # Next day
        self.current_step += 1

        # End of data — force sell
        if self.current_step >= len(self.df) - 1:
            done = True
            if self.holding:
                final_price     = float(self.df.iloc[-1]["Close"])
                pct_change      = (final_price - self.entry_price) / self.entry_price
                gross_value     = self.position_value * (1 + pct_change)
                brokerage       = gross_value * self.transaction_cost
                sell_value      = gross_value - brokerage
                profit          = sell_value - self.position_value
                self.balance   += sell_value
                self.total_profit += profit
                self.holding    = False

        # Portfolio value
        if self.holding:
            cp   = float(self.df.iloc[min(self.current_step, len(self.df)-1)]["Close"])
            pct  = (cp - self.entry_price) / self.entry_price
            pval = self.position_value * (1 + pct)
            portfolio_value = self.balance + pval
        else:
            portfolio_value = self.balance

        obs  = self._get_observation()
        info = {
            "total_profit"    : self.total_profit,
            "balance"         : self.balance,
            "portfolio_value" : portfolio_value,
            "step"            : self.current_step,
            "trade_count"     : self.trade_count
        }

        return obs, reward, done, False, info