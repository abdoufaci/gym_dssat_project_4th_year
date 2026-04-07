"""
train_ppo.py
============
Train a PPO agent on gym-DSSAT fertilization task.

Paper settings (Section 4.2):
  - Library: Stable-Baselines3 1.6.0
  - Hyperparameters: DEFAULT (no tuning, as in paper)
  - Discount factor γ = 1.0
  - Total timesteps: 1_000_000
  - Validation every 1_000 steps
  - Action selection at eval: stochastic (deterministic=False)

Run:
    python train_ppo.py
"""

import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

from env_wrapper import make_fertilization_env

# ── Paths ──────────────────────────────────────────────────────────────────
LOG_DIR   = "./logs/ppo"
MODEL_DIR = "./models"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Hyperparameters from paper ─────────────────────────────────────────────
TOTAL_TIMESTEPS  = 1_000_000   # 10^6 as stated in paper
GAMMA            = 1.0         # paper sets γ = 1.0 for gym-DSSAT
EVAL_FREQ        = 1_000       # validate every 1 000 steps
N_EVAL_EPISODES  = 20          # episodes per validation check
SEED             = 42


# ── Progress callback ──────────────────────────────────────────────────────
class ProgressCallback(BaseCallback):
    """Print mean reward every PRINT_FREQ timesteps."""

    PRINT_FREQ = 50_000

    def __init__(self):
        super().__init__()
        self._last_print = 0

    def _on_step(self) -> bool:
        if self.n_calls - self._last_print >= self.PRINT_FREQ:
            self._last_print = self.n_calls
            # SB3 stores episode rewards in the Monitor wrapper
            if len(self.model.ep_info_buffer) > 0:
                rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                print(
                    f"  Step {self.n_calls:>8,} | "
                    f"mean ep reward (last {len(rewards)} eps): "
                    f"{np.mean(rewards):.2f} ± {np.std(rewards):.2f}"
                )
        return True


# ── Environment factories ──────────────────────────────────────────────────

def make_train_env():
    env = make_fertilization_env(seed=SEED)
    env = Monitor(env)   # wraps to record episode stats
    return env


def make_eval_env():
    # Different seed so eval weather ≠ train weather
    env = make_fertilization_env(seed=SEED + 999)
    env = Monitor(env)
    return env


# ── Training ───────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("PPO Training — gym-DSSAT Fertilization")
    print("=" * 60)
    print(f"  Total timesteps : {TOTAL_TIMESTEPS:,}")
    print(f"  Discount γ      : {GAMMA}")
    print(f"  Eval freq       : every {EVAL_FREQ:,} steps")
    print()

    train_env = make_train_env()
    eval_env  = make_eval_env()

    # PPO with SB3 default hyperparameters, only γ overridden (paper §4.2)
    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        gamma           = GAMMA,
        seed            = SEED,
        tensorboard_log = LOG_DIR,
        verbose         = 0,   # suppress SB3 spam; we use our own callback
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = MODEL_DIR,
        log_path             = LOG_DIR,
        eval_freq            = EVAL_FREQ,
        n_eval_episodes      = N_EVAL_EPISODES,
        deterministic        = False,   # paper uses stochastic for fertilization
        render               = False,
        verbose              = 0,
    )

    print("Training started …")
    model.learn(
        total_timesteps = TOTAL_TIMESTEPS,
        callback        = [eval_callback, ProgressCallback()],
        progress_bar    = False,
    )

    # Save final model alongside best model
    final_path = os.path.join(MODEL_DIR, "ppo_fertilization_final")
    model.save(final_path)
    print(f"\nTraining complete.")
    print(f"  Final model → {final_path}.zip")
    print(f"  Best model  → {MODEL_DIR}/best_model.zip")

    train_env.close()
    eval_env.close()
    return model


# ── Quick sanity check (1 episode) ────────────────────────────────────────

def sanity_check(model=None):
    """Run one episode and print the cumulative reward."""
    env = make_fertilization_env(seed=0)
    obs, _ = env.reset()
    done = False
    total_reward = 0.0
    step = 0

    if model is None:
        # Load best model if available
        model_path = os.path.join(MODEL_DIR, "best_model")
        if os.path.exists(model_path + ".zip"):
            model = PPO.load(model_path, env=env)
            print(f"Loaded best model from {model_path}.zip")
        else:
            print("No saved model found – running random policy for sanity check.")

    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=False)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        done = terminated or truncated

    env.close()
    print(f"Sanity check: {step} steps, cumulative reward = {total_reward:.2f}")
    return total_reward


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = train()
    print("\nRunning sanity-check episode with trained model …")
    sanity_check(model)
