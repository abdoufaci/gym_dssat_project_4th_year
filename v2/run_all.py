"""
run_all.py
==========
One-shot runner:  install deps → train PPO → train DQN → evaluate → plot.

Run inside your Docker container:
    cd /home/gymusr/workspace
    python run_all.py

Or run steps individually (see README.md).
"""

import subprocess
import sys


def run(cmd, desc):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\n⚠  Step failed with code {result.returncode}.  Continuing…")


if __name__ == "__main__":
    # 1. Install dependencies (stable-baselines3 if not already installed)
    run(
        f"{sys.executable} -m pip install stable-baselines3 matplotlib --quiet",
        "Step 0: Install dependencies"
    )

    # 2. Train PPO  (~10-20 min on CPU)
    run(f"{sys.executable} train_ppo.py", "Step 1: Train PPO (1M timesteps)")

    # 3. Train DQN  (~20-40 min on CPU)
    run(f"{sys.executable} train_dqn.py", "Step 2: Train DQN (4 000 episodes)")

    # 4. Evaluate all four policies over 1 000 episodes
    run(f"{sys.executable} evaluate.py", "Step 3: Evaluate all policies")

    # 5. Generate figures
    run(f"{sys.executable} plot_results.py", "Step 4: Plot results")

    print("\n✅  All done!  Check ./figures/ for plots and ./results/ for raw data.")
