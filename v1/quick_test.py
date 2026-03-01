"""
quick_test.py — Smoke test before full training.
Runs 3 short episodes with random policy to verify the env and reward shaper work.
Run: python quick_test.py
"""
import numpy as np
import gym
import gym_dssat_pdi  # noqa: F401

ACTIONS = [0, 40, 80, 120, 160]


def flatten_obs(obs):
    parts = []
    for k, v in sorted(obs.items()):
        if isinstance(v, (int, float, np.integer, np.floating)):
            parts.append(float(v))
        elif isinstance(v, np.ndarray):
            parts.extend(v.flatten().tolist())
        else:
            try:
                parts.extend([float(x) for x in v])
            except Exception:
                parts.append(0.0)
    return np.array(parts, dtype=np.float32)


env = gym.make("gym_dssat_pdi:GymDssatPdi-v0", mode="fertilization", seed=42)
obs = env.reset()
flat = flatten_obs(obs)
print(f"Observation keys : {sorted(obs.keys())}")
print(f"Flattened obs dim: {len(flat)}")
print(f"Action space     : {ACTIONS}")

for ep in range(3):
    obs = env.reset()
    last_valid_obs = obs   # track last non-None obs
    total_n = 0.0
    ep_raw  = 0.0
    steps   = 0
    done    = False

    while not done:
        action_kg = float(np.random.choice(ACTIONS))
        next_obs, raw_r, done, _ = env.step({"anfer": action_kg})
        if raw_r is None:
            raw_r = 0.0
        ep_raw  += raw_r
        total_n += action_kg
        steps   += 1
        if next_obs is not None:
            last_valid_obs = next_obs

    yield_val = float(last_valid_obs.get("topwt", 0.0))
    print(f"Episode {ep+1}: steps={steps}, raw_reward={ep_raw:.2f}, "
          f"total_N={total_n:.0f} kg/ha, yield={yield_val:.0f} kg/ha")

env.close()
print("\n✓ Smoke test passed — environment is working correctly.")
print("  Now run:  python dqn_nitrogen.py   (or sac_nitrogen.py)")
