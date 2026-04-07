"""
plot_results.py
===============
Reproduce the figures from the paper:
  - Fig. 3: PPO and DQN training curves (fertilization)
  - Fig. 6: Box plots of evaluation performance
  - Fig. 7: 2D histograms of nitrogen application patterns

Run after evaluate.py:
    python plot_results.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

LOG_DIR     = "./logs"
RESULTS_DIR = "./results"
FIGURES_DIR = "./figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── Utility ────────────────────────────────────────────────────────────────

def smooth(arr, window=50):
    """Simple moving average."""
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


# ── Fig 3: Training curves ─────────────────────────────────────────────────

def plot_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training Curves — Fertilization Problem", fontsize=13)

    # PPO: SB3 saves evaluations to logs/ppo/evaluations.npz
    ppo_log = os.path.join(LOG_DIR, "ppo", "evaluations.npz")
    if os.path.exists(ppo_log):
        data = np.load(ppo_log)
        timesteps = data["timesteps"]
        results   = data["results"]   # shape (n_evals, n_eval_episodes)
        means     = results.mean(axis=1)
        stds      = results.std(axis=1)

        ax = axes[0]
        ax.set_title("PPO Training Curve (mode=fertilization)")
        ax.plot(timesteps, means, color="steelblue", lw=1.5, label="mean eval reward")
        ax.fill_between(timesteps, means - stds, means + stds,
                        alpha=0.2, color="steelblue")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Cumulative Reward")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "No PPO log found.\nRun train_ppo.py first.",
                     ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("PPO (no data)")

    # DQN: we saved episode rewards to logs/dqn/episode_rewards.npy
    dqn_log = os.path.join(LOG_DIR, "dqn", "episode_rewards.npy")
    if os.path.exists(dqn_log):
        episode_rewards = np.load(dqn_log)
        episodes        = np.arange(1, len(episode_rewards) + 1)
        smoothed        = smooth(episode_rewards, window=50)

        ax = axes[1]
        ax.set_title("DQN Training Curve (mode=fertilization)")
        ax.plot(episodes, episode_rewards, color="lightcoral", alpha=0.4,
                lw=0.8, label="raw")
        ax.plot(episodes[:len(smoothed)], smoothed, color="firebrick",
                lw=1.5, label="smoothed (w=50)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Cumulative Reward")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "No DQN log found.\nRun train_dqn.py first.",
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("DQN (no data)")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig3_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved → {path}")
    plt.close()


# ── Fig 6: Box plots ───────────────────────────────────────────────────────

def plot_boxplots():
    rewards_path = os.path.join(RESULTS_DIR, "all_rewards.npy")
    if not os.path.exists(rewards_path):
        print("No evaluation results found.  Run evaluate.py first.")
        return

    all_rewards = np.load(rewards_path, allow_pickle=True).item()

    # Paper colour scheme (approximately)
    colours = {
        "Null":   "#4c72b0",
        "Expert": "#dd8452",
        "PPO":    "#55a868",
        "DQN":    "#c44e52",
    }

    labels = [k for k in ["Null", "Expert", "PPO", "DQN"] if k in all_rewards]
    data   = [all_rewards[k] for k in labels]
    cols   = [colours[k] for k in labels]

    fig, ax = plt.subplots(figsize=(7, 5))
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color="black", lw=2))

    for patch, color in zip(bp["boxes"], cols):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlabel("Policy", fontsize=12)
    ax.set_ylabel("Cumulative Reward", fontsize=12)
    ax.set_title("Evaluation Performance (mode=fertilization)", fontsize=13)
    ax.grid(axis="y", alpha=0.3)

    # Add paper reference values as horizontal dashed lines
    paper_means = {"Null": 42.52, "Expert": 55.24, "PPO": 57.0, "DQN": 21.23}
    for i, label in enumerate(labels, start=1):
        if label in paper_means:
            ax.plot([i - 0.4, i + 0.4], [paper_means[label]] * 2,
                    "k--", lw=1, alpha=0.5)

    # Legend for paper reference lines
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color="k", ls="--", lw=1,
                               alpha=0.5, label="Paper reported mean")]
    ax.legend(handles=legend_elements, fontsize=9)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig6_boxplots.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved → {path}")
    plt.close()


# ── Fig 7: Nitrogen application histogram ─────────────────────────────────

def record_application_history(make_env_fn, policy_fn, n_episodes=100,
                                on_reset_fn=None):
    """
    Re-run episodes and record (day, amount) for every non-zero action.
    Returns two arrays: days, amounts.
    """
    days    = []
    amounts = []

    env = make_env_fn()

    for ep in range(n_episodes):
        obs, _ = env.reset()
        if on_reset_fn is not None:
            on_reset_fn()

        done = False
        step = 0
        while not done:
            action = policy_fn(obs)
            obs, _, terminated, truncated, info = env.step(action)
            step += 1
            done = terminated or truncated

            # Recover the amount applied from the action
            if isinstance(action, np.ndarray):
                amount = float(action[0])
            elif isinstance(action, int):
                from env_wrapper import DISCRETE_ACTIONS
                amount = float(DISCRETE_ACTIONS[action])
            else:
                amount = float(action)

            if amount > 0:
                days.append(step)
                amounts.append(amount)

    env.close()
    return np.array(days), np.array(amounts)


def plot_application_histograms():
    """Requires trained models to be available."""
    import torch
    from env_wrapper import make_fertilization_env, make_discrete_env, DISCRETE_ACTIONS
    from train_dqn import QNetwork, N_ACTIONS
    MODEL_DIR = "./models"

    policies = {}

    # PPO
    ppo_path = os.path.join(MODEL_DIR, "best_model.zip")
    if os.path.exists(ppo_path):
        from stable_baselines3 import PPO
        env_tmp = make_fertilization_env(seed=0)
        ppo_model = PPO.load(ppo_path[:-4], env=env_tmp)
        env_tmp.close()

        def ppo_fn(obs):
            a, _ = ppo_model.predict(obs, deterministic=False)
            return a

        policies["PPO"] = (lambda: make_fertilization_env(seed=5), ppo_fn, None)

    # DQN
    dqn_path = os.path.join(MODEL_DIR, "dqn_fertilization_best.pt")
    if os.path.exists(dqn_path):
        env_tmp = make_discrete_env(seed=0)
        obs_tmp, _ = env_tmp.reset(); obs_dim = obs_tmp.shape[0]; env_tmp.close()

        device = torch.device("cpu")
        q_net  = QNetwork(obs_dim, N_ACTIONS).to(device)
        q_net.load_state_dict(torch.load(dqn_path, map_location=device))
        q_net.eval()

        def dqn_fn(obs):
            with torch.no_grad():
                t = torch.FloatTensor(obs).unsqueeze(0)
                return int(q_net(t).argmax(dim=1).item())

        policies["DQN"] = (lambda: make_discrete_env(seed=6), dqn_fn, None)

    if not policies:
        print("No models found for application histograms.  Skipping Fig 7.")
        return

    n_cols = len(policies)
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    for ax, (name, (make_fn, fn, reset_fn)) in zip(axes, policies.items()):
        days, amounts = record_application_history(make_fn, fn,
                                                   n_episodes=200,
                                                   on_reset_fn=reset_fn)
        if len(days) == 0:
            ax.text(0.5, 0.5, f"{name}: no non-zero applications",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{name} N Usage")
            continue

        h = ax.hist2d(days, amounts,
                      bins=[np.arange(0, 170, 10), np.arange(0, 210, 20)],
                      cmap="Greys", norm=plt.matplotlib.colors.LogNorm())
        fig.colorbar(h[3], ax=ax)
        ax.set_xlabel("Day of Simulation")
        ax.set_ylabel("Fertilizer Amount (kg/ha)")
        ax.set_title(f"{name} N Usage (mode=fertilization)")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig7_application_histograms.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved → {path}")
    plt.close()


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating figures …\n")
    plot_training_curves()
    plot_boxplots()
    plot_application_histograms()
    print(f"\nAll figures saved to ./{FIGURES_DIR}/")
