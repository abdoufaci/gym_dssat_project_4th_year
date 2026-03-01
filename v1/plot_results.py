"""
Plot training curves and comparison table.
Run AFTER dqn_nitrogen.py and sac_nitrogen.py have produced their log files.

Usage:
    python plot_results.py

Outputs:
    training_curves.png   — reward vs episodes for DQN and SAC
    results_summary.txt   — table comparing to paper benchmarks
"""

import json
import os
import numpy as np

# ── Try to import matplotlib ──────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend (works in Docker)
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not found — skipping plots. Install with: pip install matplotlib")


def smooth(vals, window=50):
    """Rolling mean."""
    out = []
    for i in range(len(vals)):
        start = max(0, i - window + 1)
        out.append(np.mean(vals[start: i + 1]))
    return out


def load_log(path):
    if not os.path.exists(path):
        print(f"  [!] {path} not found — run the training script first.")
        return None
    with open(path) as f:
        return json.load(f)


def plot_curves(dqn_log, sac_log):
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Nitrogen Management — Training Curves\n(Wu et al., CVPRW 2022 replication)",
                 fontsize=13)

    for ax, log, name, color in [
        (axes[0], dqn_log, "DQN", "steelblue"),
        (axes[1], sac_log, "SAC", "darkorange"),
    ]:
        if log is None:
            ax.set_title(f"{name} — no log found")
            continue

        raw  = log.get("episode_shaped_rewards", log.get("episode_rewards", []))
        eps  = list(range(1, len(raw) + 1))
        sm   = smooth(raw, window=50)

        ax.plot(eps, raw,  alpha=0.25, color=color, label="per-episode")
        ax.plot(eps, sm,   color=color, linewidth=2, label="smoothed (50-ep)")
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Cumulative Shaped Reward")
        ax.set_title(f"{name} — Iowa Maize")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = "training_curves.png"
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")
    plt.close()


def print_summary(dqn_log, sac_log):
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY vs. PAPER TABLE 1 & 2")
    print("=" * 70)

    # Paper's reported numbers for Iowa
    paper = {
        "Baseline-160":  {"n": 160, "yield": 21133.3, "reward": 2097.3},
        "Baseline-240":  {"n": 240, "yield": 21502.9, "reward": 2126.3},
        "Baseline-280":  {"n": 280, "yield": 21709.5, "reward": 2142.9},
        "Paper DQN":     {"n": 240, "yield": 21711.8, "reward": 2147.1},
        "Paper SAC":     {"n": 200, "yield": 21503.3, "reward": 2144.2},
    }

    print(f"\n{'Method':<20} | {'N input (kg/ha)':>16} | {'Yield (kg/ha)':>14} | {'Cum. Reward':>12}")
    print("-" * 70)
    for name, vals in paper.items():
        print(f"{name:<20} | {vals['n']:>16} | {vals['yield']:>14.1f} | {vals['reward']:>12.1f}")
    print("-" * 70)

    your_baseline = -263
    print(f"\n{'Your naive baseline':20} | {'(5 kg/ha/day)':>16} | {'(unknown)':>14} | {your_baseline:>12.1f}")

    # Summarise your runs from logs
    for log, name in [(dqn_log, "Your DQN"), (sac_log, "Your SAC")]:
        if log is None:
            continue
        shaped = log.get("episode_shaped_rewards", [])
        yields = log.get("episode_yield", [])
        n_vals = log.get("episode_total_n", [])
        if not shaped:
            continue
        # last 100 episodes = converged performance
        last = shaped[-100:]
        last_y = yields[-100:] if yields else []
        last_n = n_vals[-100:] if n_vals else []
        print(
            f"\n{name:<20} | {np.mean(last_n):>16.0f} | "
            f"{np.mean(last_y):>14.0f} | {np.mean(last):>12.1f}  (last 100 eps avg)"
        )

    print("\n" + "=" * 70)
    print("Note: Shaped reward ≠ raw env reward; paper uses DSSAT's own")
    print("      yield metric. Compare shaped reward trends, not absolute values.")
    print("=" * 70)


# ── Convergence episode ───────────────────────────────────────────────────────
def find_convergence(rewards, threshold_pct=0.95, window=50):
    """Return episode where smoothed reward first reaches threshold_pct of final value."""
    sm = smooth(rewards, window)
    final = sm[-1]
    target = threshold_pct * final
    for i, v in enumerate(sm):
        if v >= target:
            return i + 1
    return len(sm)


def print_convergence(dqn_log, sac_log):
    print("\nConvergence analysis (episode where reward reaches 95% of final):")
    for log, name in [(dqn_log, "DQN"), (sac_log, "SAC")]:
        if log is None:
            continue
        r = log.get("episode_shaped_rewards", [])
        if not r:
            continue
        conv = find_convergence(r)
        print(f"  {name}: converged around episode {conv}  "
              f"(paper: DQN~1000, SAC~700)")


if __name__ == "__main__":
    print("Loading training logs …")
    dqn_log = load_log("dqn_training_log.json")
    sac_log = load_log("sac_training_log.json")

    plot_curves(dqn_log, sac_log)
    print_summary(dqn_log, sac_log)
    print_convergence(dqn_log, sac_log)
