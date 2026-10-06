# ============================================================
# train.py — Train the three PPO bots (one per stock universe)
#
#   python train.py --bot v40                    fresh run, default steps
#   python train.py --bot v200 --steps 2000000   custom length
#   python train.py --bot v40next --resume --steps 300000
#   python train.py --all                        all three, one after another
#
# The last TEST_MONTHS months are held out — the bot never trains on them and
# its report card (evaluate.py) is measured there. --full-history trains on
# everything instead (use it once you're happy with the out-of-sample results).
# ============================================================

import argparse
import os
import time
from datetime import datetime

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from config import BOTS, EPISODE_LENGTH, TEST_MONTHS
from data import FEATURE_COLUMNS, load_market, load_universe, split_by_date
from evaluate import evaluate_bot, print_report, read_metadata, write_metadata
from trading_env import TradingEnv

N_ENVS = 8


class Progress(BaseCallback):
    """Prints steps, speed and the average episode reward (risk-adjusted log return)."""

    def __init__(self, total, every=50_000):
        super().__init__()
        self.total, self.every = total, every

    def _on_training_start(self):
        self.start_steps = self.num_timesteps
        self.next_print = self.start_steps + self.every
        self.t0 = time.time()

    def _on_step(self):
        if self.num_timesteps >= self.next_print:
            self.next_print += self.every
            done = self.num_timesteps - self.start_steps
            fps = done / (time.time() - self.t0)
            eps = [e["r"] for e in self.model.ep_info_buffer]
            ep_ret = (pd.Series(eps).mean() / 100) if eps else float("nan")
            eta = (self.total - done) / fps / 60
            print(f"  {done:>9,} / {self.total:,} steps | {fps:5.0f} steps/s | "
                  f"avg risk-adjusted episode return {ep_ret:+.3f} | ETA {eta:4.1f} min", flush=True)
        return True


def train_bot(bot, steps, resume=False, full_history=False, seed=0):
    print("=" * 60)
    print(f"  TRAINING {bot.name.replace('—', '-')}  ({len(bot.universe)} stocks, {steps:,} steps)")
    print("=" * 60)

    market = load_market()
    frames, skipped = load_universe(bot.universe, market)
    if skipped:
        print(f"  Skipped (no/short data): {skipped}")
    test_start = market.index[-1] - pd.DateOffset(months=TEST_MONTHS)
    train_frames = frames if full_history else split_by_date(frames, test_start)[0]
    rows = sum(len(df) for df in train_frames.values())
    first = min(df.index[0] for df in train_frames.values()).date()
    last = max(df.index[-1] for df in train_frames.values()).date()
    print(f"  Training data: {len(train_frames)} stocks, {rows:,} rows, {first} to {last}")

    env = make_vec_env(lambda: Monitor(TradingEnv(train_frames, episode_length=EPISODE_LENGTH,
                                                  risk_aversion=bot.risk_aversion)),
                       n_envs=N_ENVS, seed=seed)

    if resume and os.path.exists(bot.model_path + ".zip"):
        print(f"  Resuming from {bot.model_path}.zip")
        model = PPO.load(bot.model_path, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", env,
            learning_rate=3e-4,
            n_steps=512,            # x 8 envs = 4,096 steps per update
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,          # keeps exploring instead of collapsing to one action
            policy_kwargs=dict(net_arch=[128, 128]),
            seed=seed,
            device="cpu",
            verbose=0,
        )

    os.makedirs("models", exist_ok=True)
    checkpoints = CheckpointCallback(save_freq=max(100_000 // N_ENVS, 1),
                                     save_path=f"models/checkpoints/{bot.key}", name_prefix=bot.key)
    t0 = time.time()
    model.learn(total_timesteps=steps, reset_num_timesteps=not resume,
                callback=CallbackList([Progress(steps), checkpoints]))
    model.save(bot.model_path)
    minutes = (time.time() - t0) / 60
    print(f"\n  Saved {bot.model_path}.zip after {minutes:.1f} min "
          f"({model.num_timesteps:,} total timesteps)")

    meta = read_metadata(bot) if resume else {}
    meta.update({
        "bot": bot.key,
        "name": bot.name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "total_timesteps": int(model.num_timesteps),
        "risk_aversion": bot.risk_aversion,
        "train_rows": rows,
        "train_start": str(first),
        "train_end": str(last),
        "test_start": None if full_history else str(test_start.date()),
        "full_history": full_history,
        "stocks_trained": sorted(train_frames),
        "stocks_skipped": skipped,
        "features": FEATURE_COLUMNS,
    })
    write_metadata(bot, meta)

    if not full_history:
        print("  Evaluating on held-out data...")
        ev, _ = evaluate_bot(bot, model, market, frames, test_start)
        print_report(bot, ev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the PPO trading bots")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bot", choices=list(BOTS))
    group.add_argument("--all", action="store_true", help="train all three bots")
    parser.add_argument("--steps", type=int, help="timesteps (default: per-bot setting in config.py)")
    parser.add_argument("--resume", action="store_true", help="continue training the saved model")
    parser.add_argument("--full-history", action="store_true", help="train on all data, no hold-out")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    for key in BOTS if args.all else [args.bot]:
        bot = BOTS[key]
        train_bot(bot, args.steps or bot.default_steps, args.resume, args.full_history, args.seed)
