# Nitrogen Management with Deep RL
### Replication of Wu et al., CVPRW 2022

---

## Setup
---

## Step 1 — Smoke Test

Verify the environment is working before any training.

```bash
python quick_test.py
```

**Expected output:**
```
Observation keys : ['cumsumfert', 'dap', 'dtt', ...]
Flattened obs dim: 11
Action space     : [0, 40, 80, 120, 160]
Episode 1: steps=158, raw_reward=..., total_N=... kg/ha, yield=... kg/ha
Episode 2: ...
Episode 3: ...
✓ Smoke test passed — environment is working correctly.
```

If this crashes, stop here and fix the environment before proceeding.

---

## Step 2 — Train DQN

```bash
python dqn_nitrogen.py
```

- **Duration:** ~30–60 minutes (1200 episodes)
- **Progress** is printed every 50 episodes showing shaped reward, raw reward, total nitrogen used, and yield
- **Outputs produced:**
  - `dqn_model.pth` — saved model weights
  - `dqn_training_log.json` — full training history

The script also runs the paper-style baselines first (nitrogen applied at vegetative stage 5) so you have a reference point before training begins.

**What to expect:** The agent over-fertilizes heavily in the first ~200 episodes (large exploration), then reward climbs steadily and converges around episode 800–1000.

---

## Step 3 — Train SAC

```bash
python sac_nitrogen.py
```

- **Duration:** ~20–40 minutes (1200 episodes, converges faster than DQN)
- **Outputs produced:**
  - `sac_model.pth` — saved model weights
  - `sac_training_log.json` — full training history

SAC uses entropy regularisation to favour exploration without a decaying epsilon, so it tends to converge ~300 episodes earlier than DQN while using slightly less nitrogen.

---

## Step 4 — Plot Results

Run this **after both training scripts have finished** (both log files must exist).

```bash
pip install matplotlib # only needed once
python plot_results.py
```

**Outputs produced:**
- `training_curves.png` — smoothed reward vs episodes for DQN and SAC side by side
- A summary table printed to the terminal comparing your results against the paper's reported numbers and your naive baseline (~-263)

---

## File Overview

| File | Purpose |
|------|---------|
| `quick_test.py` | Sanity check — 3 random episodes |
| `dqn_nitrogen.py` | Full DQN training + evaluation |
| `sac_nitrogen.py` | Full SAC training + evaluation |
| `plot_results.py` | Training curves + results table |
| `dqn_training_log.json` | Created after DQN training |
| `sac_training_log.json` | Created after SAC training |
| `dqn_model.pth` | Saved DQN weights |
| `sac_model.pth` | Saved SAC weights |

---

## Key Hyperparameters (from paper §4.2)

| Parameter | DQN | SAC |
|-----------|-----|-----|
| Learning rate | 0.00005 | 0.00005 |
| Batch size | 64 | 64 |
| Discount factor γ | 0.99 | 0.98 |
| Episodes | 1200 | 1200 |
| ε decay (Iowa) | 0.992 | — |
| Soft update τ | — | 0.001 |
| Action space | {0, 40, 80, 120, 160} kg/ha | same |
| Reward weights | w1=w2=w3=0.1, w4=1.0 | same |

---

## Paper Reference

> Jing Wu, Ran Tao, Pan Zhao, Nicolas F. Martin, Naira Hovakimyan.
> **Optimizing Nitrogen Management with Deep Reinforcement Learning and Crop Simulations.**
> CVPR Workshops, 2022.
