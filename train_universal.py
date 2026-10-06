# train_universal.py — Train one universal bot on all 240 stocks
from stable_baselines3 import PPO
from data import get_multi_stock_data
from stocks import ALL_STOCKS
from trading_env import TradingEnv
import os

print("=" * 50)
print("  UNIVERSAL BOT — ALL STOCKS TRAINING")
print("=" * 50)

print(f"\nTotal stocks: {len(ALL_STOCKS)}")
print("Loading data...")
df = get_multi_stock_data(ALL_STOCKS, period="2y")
print(f"Total training rows: {len(df)}")

env = TradingEnv(df)

model = PPO(
    "MlpPolicy", env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
)

print("\nTraining for 3,000,000 steps...")
model.learn(total_timesteps=3000000)

os.makedirs("models", exist_ok=True)
model.save("models/universal_bot")
print("\nUniversal bot saved to models/universal_bot.zip")

# Test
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
print("\nUniversal Bot Training Complete!")