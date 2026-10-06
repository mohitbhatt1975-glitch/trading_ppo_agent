# test_bots.py — Properly test all 3 bots on full data
from stable_baselines3 import PPO
from data import get_multi_stock_data
from stocks import V40_STOCKS, V40NEXT_STOCKS, V200_STOCKS
from trading_env import TradingEnv

def test_bot(name, model_path, stocks):
    print(f"\nTesting {name}...")
    df    = get_multi_stock_data(stocks, period="2y")
    env   = TradingEnv(df)
    model = PPO.load(model_path)
    obs, _ = env.reset()

    # Run FULL dataset not just 500 steps
    while True:
        action, _ = model.predict(obs)
        obs, reward, done, _, info = env.step(action)
        if done:
            break

    total_trades = len(env.trade_history)
    wins         = [t for t in env.trade_history if t["profit"] > 0]
    win_rate     = (len(wins) / total_trades * 100) if total_trades > 0 else 0

    print(f"Profit:      Rs {info['total_profit']:,.2f}")
    print(f"Balance:     Rs {info['balance']:,.2f}")
    print(f"Total Trades:{total_trades}")
    print(f"Win Rate:    {win_rate:.1f}%")

print("=" * 50)
print("  ALL 3 BOTS — FULL TEST RESULTS")
print("=" * 50)

test_bot("Bot 1 - V40",      "models/bot1_v40",     V40_STOCKS)
test_bot("Bot 2 - V40 Next", "models/bot2_v40next", V40NEXT_STOCKS)
test_bot("Bot 3 - V200",     "models/bot3_v200",    V200_STOCKS)

print("\nDone!")