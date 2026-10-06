# test_universal.py — Test the universal bot
from stable_baselines3 import PPO
from data import get_multi_stock_data
from stocks import ALL_STOCKS
from trading_env import TradingEnv

print("="*50)
print("  UNIVERSAL BOT — FULL TEST RESULTS")
print("="*50)

print(f"\nTotal stocks: {len(ALL_STOCKS)}")
print("Loading data...")
df = get_multi_stock_data(ALL_STOCKS, period="2y")

env   = TradingEnv(df)
model = PPO.load("models/universal_bot")

print("Running full test...")
obs, _ = env.reset()
while True:
    action, _ = model.predict(obs)
    obs, _, done, _, info = env.step(action)
    if done:
        break

trades   = env.trade_history
wins     = [t for t in trades if t["profit"] > 0]
win_rate = (len(wins) / len(trades) * 100) if trades else 0

print(f"\nProfit:       Rs {info['total_profit']:,.2f}")
print(f"Balance:      Rs {info['balance']:,.2f}")
print(f"Total Trades: {len(trades)}")
print(f"Win Rate:     {win_rate:.1f}%")
print("\nDone!")