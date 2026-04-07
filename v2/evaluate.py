"""
evaluate.py
===========
Evaluate all four policies (Null, Expert, PPO, DQN) over 1 000 episodes
and reproduce Table 1 from the paper.

Paper Table 1 — Fertilization results:
  Null   :  42.52 ± 5.87
  Expert :  55.24 ± 30.12
  PPO    :  57.0  ± 20.6
  DQN    :  21.23 ± 45.81

Run:
    python evaluate.py
"""

import os
import numpy as np
import torch
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from env_wrapper import (
    make_fertilization_env,
    make_discrete_env,
    DISCRETE_ACTIONS,
    NullPolicy,
    ExpertPolicy,
)
from train_dqn import QNetwork, N_ACTIONS

# ── Config ─────────────────────────────────────────────────────────────────
N_EVAL_EPISODES = 1_000
MODEL_DIR       = "./models"
RESULTS_DIR     = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Helpers ────────────────────────────────────────────────────────────────

def run_episodes(make_env_fn, policy_fn, n_episodes=N_EVAL_EPISODES,
                 on_reset_fn=None, desc=""):
    """
    Run `n_episodes` full episodes with `policy_fn(obs) → action`.
    Returns array of cumulative rewards.
    """
    rewards = []
    env = make_env_fn()

    for ep in range(n_episodes):
        obs, _ = env.reset()
        if on_reset_fn is not None:
            on_reset_fn()

        done = False
        ep_reward = 0.0
        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)

        if (ep + 1) % 200 == 0:
            print(
                f"    [{desc}] {ep+1}/{n_episodes} | "
                f"mean so far: {np.mean(rewards):.2f}"
            )

    env.close()
    return np.array(rewards)


def summarise(name, rewards):
    mean = np.mean(rewards)
    std  = np.std(rewards)
    print(f"  {name:<10} {mean:+8.2f} ± {std:.2f}")
    return mean, std


# ── Policy wrappers ────────────────────────────────────────────────────────

def null_policy(obs):
    """Always apply 0 kg/ha."""
    return np.array([0.0], dtype=np.float32)


def make_ppo_policy(model_path):
    """Return a callable that uses the loaded PPO model."""
    env = make_fertilization_env(seed=0)
    model = PPO.load(model_path, env=env)
    env.close()

    def policy(obs):
        action, _ = model.predict(obs, deterministic=False)
        return action

    return policy


def make_dqn_policy(model_path, obs_dim):
    """Return a callable that uses the loaded DQN Q-network (greedy)."""
    q_net = QNetwork(obs_dim, N_ACTIONS).to(DEVICE)
    q_net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    q_net.eval()

    def policy(obs):
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            idx = int(q_net(t).argmax(dim=1).item())
        return int(idx)   # discrete index; DiscreteActionWrapper converts

    return policy


# ── Main evaluation ────────────────────────────────────────────────────────

def evaluate():
    print("=" * 60)
    print("Evaluation — gym-DSSAT Fertilization (1 000 episodes)")
    print("=" * 60)

    # Infer obs_dim from a fresh env
    tmp_env = make_fertilization_env(seed=0)
    obs, _ = tmp_env.reset()
    obs_dim = obs.shape[0]
    tmp_env.close()
    print(f"  Observation dim : {obs_dim}\n")

    all_rewards = {}

    # ── 1. Null policy ────────────────────────────────────────────────────
    print("Evaluating Null policy …")
    null_rewards = run_episodes(
        make_env_fn  = lambda: make_fertilization_env(seed=1),
        policy_fn    = null_policy,
        desc         = "Null",
    )
    all_rewards["Null"] = null_rewards

    # ── 2. Expert policy ──────────────────────────────────────────────────
    print("\nEvaluating Expert policy …")
    expert = ExpertPolicy()
    expert_rewards = run_episodes(
        make_env_fn  = lambda: make_fertilization_env(seed=2),
        policy_fn    = expert.predict,
        on_reset_fn  = expert.reset,
        desc         = "Expert",
    )
    all_rewards["Expert"] = expert_rewards

    # ── 3. PPO policy ─────────────────────────────────────────────────────
    ppo_best = os.path.join(MODEL_DIR, "best_model.zip")
    ppo_final = os.path.join(MODEL_DIR, "ppo_fertilization_final.zip")

    if os.path.exists(ppo_best):
        ppo_model_path = ppo_best[:-4]  # SB3 .load() strips .zip
        print(f"\nEvaluating PPO (best model: {ppo_best}) …")
    elif os.path.exists(ppo_final):
        ppo_model_path = ppo_final[:-4]
        print(f"\nEvaluating PPO (final model: {ppo_final}) …")
    else:
        ppo_model_path = None
        print("\n⚠  No PPO model found. Skipping PPO evaluation.")
        print("   Run `python train_ppo.py` first.")

    if ppo_model_path:
        ppo_policy = make_ppo_policy(ppo_model_path)
        ppo_rewards = run_episodes(
            make_env_fn = lambda: make_fertilization_env(seed=3),
            policy_fn   = ppo_policy,
            desc        = "PPO",
        )
        all_rewards["PPO"] = ppo_rewards

    # ── 4. DQN policy ─────────────────────────────────────────────────────
    dqn_best  = os.path.join(MODEL_DIR, "dqn_fertilization_best.pt")
    dqn_final = os.path.join(MODEL_DIR, "dqn_fertilization_final.pt")

    if os.path.exists(dqn_best):
        dqn_model_path = dqn_best
        print(f"\nEvaluating DQN (best model: {dqn_best}) …")
    elif os.path.exists(dqn_final):
        dqn_model_path = dqn_final
        print(f"\nEvaluating DQN (final model: {dqn_final}) …")
    else:
        dqn_model_path = None
        print("\n⚠  No DQN model found. Skipping DQN evaluation.")
        print("   Run `python train_dqn.py` first.")

    if dqn_model_path:
        dqn_policy = make_dqn_policy(dqn_model_path, obs_dim)
        dqn_rewards = run_episodes(
            make_env_fn = lambda: make_discrete_env(seed=4),
            policy_fn   = dqn_policy,
            desc        = "DQN",
        )
        all_rewards["DQN"] = dqn_rewards

    # ── Results table ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS — Average cumulative reward ± std (1 000 episodes)")
    print("=" * 60)
    print(f"  {'Policy':<10} {'Mean':>10}   {'Std':>8}   {'Min':>8}   {'Max':>8}")
    print("  " + "-" * 50)

    results = {}
    for name, rews in all_rewards.items():
        mean = np.mean(rews)
        std  = np.std(rews)
        mn   = np.min(rews)
        mx   = np.max(rews)
        results[name] = (mean, std)
        print(f"  {name:<10} {mean:>+10.2f}   {std:>8.2f}   {mn:>8.2f}   {mx:>8.2f}")

    print()
    print("Paper Table 1 reference (fertilization):")
    paper = {"Null": (42.52, 5.87), "Expert": (55.24, 30.12),
             "PPO":  (57.00, 20.60), "DQN":   (21.23, 45.81)}
    for name, (m, s) in paper.items():
        print(f"  {name:<10} {m:>+10.2f} ± {s:.2f}   (paper)")

    # ── Save results ───────────────────────────────────────────────────────
    np.save(os.path.join(RESULTS_DIR, "all_rewards.npy"), all_rewards)
    print(f"\nRaw rewards saved → {RESULTS_DIR}/all_rewards.npy")

    return all_rewards


if __name__ == "__main__":
    evaluate()
