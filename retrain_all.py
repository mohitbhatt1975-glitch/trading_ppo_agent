# retrain_all.py — Retrain ALL 3 bots fresh on fixed environment
from stable_baselines3 import PPO
from data import get_multi_stock_data
from stocks import V40_STOCKS, V40NEXT_STOCKS, V200_STOCKS
from trading_env import TradingEnv

def train_bot(name, model_path, stocks, timesteps):
    print(f"\n{'='*50}")
    print(f"  TRAINING {name}")
    print(f"{'='*50}")

    print("Loading data...")
    df  = get_multi_stock_data(stocks, period="2y")
    env = TradingEnv(df)

    print("Creating fresh PPO agent...")
    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
    )

    print(f"Training for {timesteps:,} steps...")
    model.learn(total_timesteps=timesteps)
    model.save(model_path)
    print(f"{name} saved!")

    # Test result
    obs, _ = env.reset()
    for _ in range(500):
        action, _ = model.predict(obs)
        obs, reward, done, _, info = env.step(action)
        if done:
            break

    print(f"Profit:  Rs {info['total_profit']:.2f}")
    print(f"Balance: Rs {info['balance']:.2f}")

train_bot("BOT 1 - V40",      "models/bot1_v40",     V40_STOCKS,     2000000)
train_bot("BOT 2 - V40 NEXT", "models/bot2_v40next", V40NEXT_STOCKS, 2000000)
train_bot("BOT 3 - V200",     "models/bot3_v200",    V200_STOCKS,    2000000)
print("\n" + "="*50)
print("  ALL 3 BOTS RETRAINED SUCCESSFULLY")
print("="*50)