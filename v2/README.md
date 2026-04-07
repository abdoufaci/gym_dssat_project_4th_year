# gym-DSSAT: PPO & DQN Fertilization — Paper Replication

Replicates **Table 1 (Fertilization column)** from:
> Balderas et al. (2025). *A comparative study of deep reinforcement learning
> for crop production management.* Smart Agricultural Technology 10, 100853.

---

## File structure

```
gym_dssat_project/
├── env_wrapper.py      # Environment wrappers + baseline policies
├── train_ppo.py        # PPO training (Stable-Baselines3)
├── train_dqn.py        # DQN training (custom PyTorch)
├── evaluate.py         # 1 000-episode evaluation of all 4 policies
├── plot_results.py     # Reproduce paper figures
└── run_all.py          # One-shot runner
```

After running, the following directories are created:

```
models/    ← saved model weights
logs/      ← TensorBoard / reward history
results/   ← numpy arrays of per-episode rewards
figures/   ← PNG plots
```

---

## How to run (inside your Docker container)

```bash
# Enter container
docker start -i gym-dssat-project

# Navigate to workspace
cd /home/gymusr/workspace

# Copy these files there first (from your Windows host):
# C:\Users\abdou\gym_dssat_project\  →  /home/gymusr/workspace/

# Install Stable-Baselines3 (once)
pip install stable-baselines3 matplotlib

# Option A: run everything at once (~30–60 min on CPU)
python run_all.py

# Option B: step by step
python train_ppo.py    # ~10–20 min
python train_dqn.py    # ~20–40 min
python evaluate.py     # ~5–10 min
python plot_results.py # instant
```

---

## Paper → Code mapping

### Environment (Section 3.1 & 3.2)

| Paper detail | Code |
|---|---|
| gym-DSSAT fertilization mode | `gym.make("gym_dssat_pdi:GymDssatPdi-v0", mode="fertilization")` |
| Stochastic weather each episode | `random_weather=True` |
| 160-day growing season | handled internally by gym-DSSAT |
| Partial observability (11-dim obs) | default gym-DSSAT obs space |
| Action space: [0, 200] kg/ha | `Box([0], [200])` in `FertilizationWrapper` |

### Reward (Eq. 11 in paper)

```
r_F(t) = trnu(t, t+1) − 0.5 × N_t
```

This is gym-DSSAT's **default** reward for fertilization mode, so no
custom reward shaping is needed. The wrapper just converts `None → 0.0`
on days where DSSAT returns no reward.

### PPO hyperparameters (Section 4.2)

| Paper | Code |
|---|---|
| Stable-Baselines3 1.6.0 | `from stable_baselines3 import PPO` |
| Default hyperparameters | `PPO("MlpPolicy", env, ...)` with no overrides |
| γ = 1.0 | `gamma=1.0` |
| 10⁶ timesteps | `total_timesteps=1_000_000` |
| Validate every 1 000 steps | `EvalCallback(eval_freq=1_000)` |
| Stochastic action selection | `model.predict(obs, deterministic=False)` |

### DQN hyperparameters (Section 4.2)

| Paper | Code |
|---|---|
| Discrete actions {40i} i=0..4 | `DISCRETE_ACTIONS = [0,40,80,120,160]` |
| 4 000 training episodes | `NUM_EPISODES = 4_000` |
| γ = 0.99 | `GAMMA = 0.99` |
| ε-greedy exploration | linear decay 1.0 → 0.05 over 2 000 episodes |
| 3 × 256 hidden layers, ReLU | `QNetwork` in `train_dqn.py` |
| Learning rate = 1e-5 | `LEARNING_RATE = 1e-5` |
| Batch size = 1 024 | `BATCH_SIZE = 1_024` |
| Experience replay | `ReplayBuffer` class |
| Target network, update every C steps | `TARGET_UPDATE_FREQ = 10` episodes |

### Baselines (Section 4.1)

| Policy | Description |
|---|---|
| **Null** | 0 kg/ha every day |
| **Expert** | Replicates 1982 UF experiment schedule |

---

## Expected results vs. your current baseline

Your current naive agent (5 kg/ha every day) scores **~−263**.
That uses a **different reward** (grain yield based).

The paper uses `trnu − 0.5×N_t`, which gives **positive** rewards
when nitrogen uptake exceeds the fertilization cost.  So the numbers
will look different from your −263.

### Paper Table 1 — Fertilization

| Policy | Mean ± Std |
|---|---|
| Null   | 42.52 ± 5.87 |
| Expert | 55.24 ± 30.12 |
| **PPO**    | **57.0 ± 20.6** |
| DQN    | 21.23 ± 45.81 |

PPO beats the Expert; DQN underperforms in this task.

---

## Troubleshooting

**`ModuleNotFoundError: stable_baselines3`**
```bash
pip install stable-baselines3
```

**`gym_dssat_pdi not found`**
Make sure you activate the right conda env:
```bash
conda activate gym-dssat-pdi
```

**Reward is always None**
The wrapper converts `None → 0.0` automatically.  This is expected
on DSSAT "setup" days before planting begins.

**DQN trains very slowly**
That's normal on CPU.  You can reduce `NUM_EPISODES` to 1000 for
a quick test — performance will be lower but you'll see convergence.

**PPO collapses in mixed task**
This is the main finding of the paper! PPO stops irrigating entirely
in the mixed task.  The authors attribute it to suboptimal default
hyperparameters for multi-task settings.
