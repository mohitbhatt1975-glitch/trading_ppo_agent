# ============================================================
# config.py — The three bots and shared settings
# ============================================================

from dataclasses import dataclass
from stocks import V40_STOCKS, V40NEXT_STOCKS, V200_STOCKS


@dataclass(frozen=True)
class BotConfig:
    key: str              # short name used on the command line
    name: str             # display name
    universe: tuple       # tickers this bot is trained on and trades
    model_path: str       # stable-baselines3 path (without .zip)
    default_steps: int    # PPO timesteps for a fresh training run
    risk_aversion: float  # volatility penalty in the reward (see trading_env.py)


BOTS = {
    "v40": BotConfig("v40", "Bot 1 — V40", tuple(V40_STOCKS),
                     "models/bot1_v40", 750_000, 2.0),
    "v40next": BotConfig("v40next", "Bot 2 — V40 Next", tuple(V40NEXT_STOCKS),
                         "models/bot2_v40next", 750_000, 2.0),
    "v200": BotConfig("v200", "Bot 3 — V200", tuple(V200_STOCKS),
                      "models/bot3_v200", 1_500_000, 1.0),   # small/mid caps swing ~2.5x more,
                                                          # so a lighter penalty keeps it trading
}

# --- Money ---------------------------------------------------
INITIAL_CAPITAL  = 100_000   # ₹1 lakh
TRANSACTION_COST = 0.001     # 0.1% per side (brokerage + STT approx.)

# --- Data ----------------------------------------------------
HISTORY_PERIOD      = "10y"            # yfinance period downloaded per stock
PRICE_CACHE_DIR     = "cache/prices"
CACHE_MAX_AGE_HOURS = 6                # re-download after this many hours
MIN_ROWS            = 150              # skip stocks with less usable history

# --- Training ------------------------------------------------
TEST_MONTHS    = 12     # last N months held out for out-of-sample testing
EPISODE_LENGTH = 252    # one trading year per training episode
RISK_AVERSION  = 2.0    # default reward = log return − RISK_AVERSION × log return²
                        # (0 = pure growth; higher = bot sits out volatile periods).
                        # Each bot sets its own value above; 2.0 tested best for
                        # V40 on held-out data vs 1.0 and 4.0.

# --- News sentiment (Claude) ---------------------------------
SENTIMENT_MODEL     = "claude-opus-5-5"
SENTIMENT_EFFORT    = "low"          # low | medium | high — higher is slower and costlier
NEWS_CACHE_DIR      = "cache/news"
NEWS_CACHE_HOURS    = 3
NEWS_LOOKBACK_DAYS  = 10
NEWS_MAX_HEADLINES  = 20
