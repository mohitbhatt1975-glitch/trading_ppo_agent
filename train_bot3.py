# ============================================================
# train_bot3.py — Train PPO Agent on V200 Stocks (Bot 3)
# ============================================================

from stable_baselines3 import PPO
from data import get_multi_stock_data
from stocks import V200_STOCKS
from trading_env import TradingEnv
import os

print("=" * 50)
print("  BOT 3 — V200 PPO AGENT TRAINING")
print("=" * 50)

print("\nStep 1: Downloading V200 stock data...")
df = get_multi_stock_data(V200_STOCKS, period="2y")
print(f"Total training rows: {len(df)}")

print("\nStep 2: Creating environment...")
env = TradingEnv(df)

print("\nStep 3: Creating PPO agent...")
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
)

print("\nStep 4: Training started...")
print("This may take longer — 160 stocks worth of data!\n")
model.learn(total_timesteps=200000)

os.makedirs("models", exist_ok=True)
model.save("models/bot3_v200")
print("\nBot 3 saved to models/bot3_v200.zip")

print("\nStep 5: Testing...")
obs, _ = env.reset()
for _ in range(500):
    action, _ = model.predict(obs)
    obs, reward, done, _, info = env.step(action)
    if done:
        break

print(f"Total profit: ₹{info['total_profit']:.2f}")
print(f"Final balance: ₹{info['balance']:.2f}")
print("\nBot 3 Training Complete!")