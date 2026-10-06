# ============================================================
# retrain.py — Continue training all 3 bots for better accuracy
# ============================================================

from stable_baselines3 import PPO
from data import get_multi_stock_data
from stocks import V40_STOCKS, V40NEXT_STOCKS, V200_STOCKS
from trading_env import TradingEnv

TIMESTEPS = 500000  # change this to 1000000 for even better accuracy

# ============================================================
# RETRAIN BOT 1 — V40
# ============================================================
print("=" * 50)
print("  RETRAINING BOT 1 — V40")
print("=" * 50)

print("\nLoading V40 data...")
df1 = get_multi_stock_data(V40_STOCKS, period="2y")
env1 = TradingEnv(df1)

print("Loading existing Bot 1...")
model1 = PPO.load("models/bot1_v40", env=env1)

print(f"Continuing training for {TIMESTEPS} timesteps...")
model1.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False)
model1.save("models/bot1_v40")
print("Bot 1 saved!")

# Quick test
obs, _ = env1.reset()
for _ in range(500):
    action, _ = model1.predict(obs)
    obs, reward, done, _, info = env1.step(action)
    if done:
        break
print(f"Bot 1 Result → Profit: ₹{info['total_profit']:.2f} | Balance: ₹{info['balance']:.2f}")

# ============================================================
# RETRAIN BOT 2 — V40 Next
# ============================================================
print("\n" + "=" * 50)
print("  RETRAINING BOT 2 — V40 NEXT")
print("=" * 50)

print("\nLoading V40 Next data...")
df2 = get_multi_stock_data(V40NEXT_STOCKS, period="2y")
env2 = TradingEnv(df2)

print("Loading existing Bot 2...")
model2 = PPO.load("models/bot2_v40next", env=env2)

print(f"Continuing training for {TIMESTEPS} timesteps...")
model2.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False)
model2.save("models/bot2_v40next")
print("Bot 2 saved!")

obs, _ = env2.reset()
for _ in range(500):
    action, _ = model2.predict(obs)
    obs, reward, done, _, info = env2.step(action)
    if done:
        break
print(f"Bot 2 Result → Profit: ₹{info['total_profit']:.2f} | Balance: ₹{info['balance']:.2f}")

# ============================================================
# RETRAIN BOT 3 — V200
# ============================================================
print("\n" + "=" * 50)
print("  RETRAINING BOT 3 — V200")
print("=" * 50)

print("\nLoading V200 data...")
df3 = get_multi_stock_data(V200_STOCKS, period="2y")
env3 = TradingEnv(df3)

print("Loading existing Bot 3...")
model3 = PPO.load("models/bot3_v200", env=env3)

print(f"Continuing training for {TIMESTEPS} timesteps...")
model3.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False)
model3.save("models/bot3_v200")
print("Bot 3 saved!")

obs, _ = env3.reset()
for _ in range(500):
    action, _ = model3.predict(obs)
    obs, reward, done, _, info = env3.step(action)
    if done:
        break
print(f"Bot 3 Result → Profit: ₹{info['total_profit']:.2f} | Balance: ₹{info['balance']:.2f}")

# ============================================================
# Final Summary
# ============================================================
print("\n" + "=" * 50)
print("  ALL 3 BOTS RETRAINED SUCCESSFULLY")
print("=" * 50)
print("Models saved in models/ folder.")
print("Run dashboard.py to see improved signals!")