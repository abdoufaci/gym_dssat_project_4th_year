"""
env_wrapper.py
==============
Wrappers for gym-DSSAT fertilization environment to match the paper:
  "A comparative study of deep reinforcement learning for crop production management"
  Balderas et al. (2025)

Key choices from the paper:
  - Reward: trnu(t,t+1) - 0.5 * N_t   (Eq. 11 in paper)
  - Episode length: ~160 days (one growing season)
  - Weather randomized each episode
  - Observation: default gym-DSSAT fertilization obs space (11-dim per paper Fig. 2)
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# ---------------------------------------------------------------------------
# 1.  Reward-correcting wrapper
#     gym-DSSAT already returns the paper's reward for fertilization mode,
#     but it sometimes yields None on non-action days.  This wrapper
#     converts None → 0 and makes the interface fully Gymnasium-compatible.
# ---------------------------------------------------------------------------

class FertilizationWrapper(gym.Wrapper):
    """
    Thin wrapper around GymDssatPdi-v0 (fertilization mode) that:
      - Converts None rewards to 0.0
      - Ensures obs / reward are float32 numpy arrays
      - Exposes the continuous Box action space [0, 200] kg/ha
    """

    def __init__(self, env):
        super().__init__(env)
        # Ensure action space is Box(0, 200) – gym-DSSAT uses a Dict action
        # with key 'anfer'.  We flatten it to a 1-D Box so SB3 works cleanly.
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([200.0], dtype=np.float32),
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._flatten_obs(obs), info

    def step(self, action):
        # action comes in as a 1-D array from SB3; convert to dict for gym-DSSAT
        if isinstance(action, np.ndarray):
            action_dict = {"anfer": float(np.clip(action[0], 0, 200))}
        elif isinstance(action, dict):
            action_dict = action
        else:
            action_dict = {"anfer": float(action)}

        obs, reward, terminated, truncated, info = self.env.step(action_dict)
        reward = float(reward) if reward is not None else 0.0
        return self._flatten_obs(obs), reward, terminated, truncated, info

    def _flatten_obs(self, obs):
        """Flatten the Dict observation into a 1-D float32 array."""
        if isinstance(obs, dict):
            parts = []
            for v in obs.values():
                arr = np.atleast_1d(np.array(v, dtype=np.float32))
                parts.append(arr)
            return np.concatenate(parts).astype(np.float32)
        return np.array(obs, dtype=np.float32).flatten()


# ---------------------------------------------------------------------------
# 2.  Discrete-action wrapper for DQN
#     Paper discretises: A = {40i kg/ha | i=0,1,2,3,4} = {0,40,80,120,160}
# ---------------------------------------------------------------------------

DISCRETE_ACTIONS = np.array([0.0, 40.0, 80.0, 120.0, 160.0], dtype=np.float32)


class DiscreteActionWrapper(gym.Wrapper):
    """
    Wraps FertilizationWrapper to expose a Discrete(5) action space
    for DQN.  Maps integer index → kg/ha from DISCRETE_ACTIONS.
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Discrete(len(DISCRETE_ACTIONS))

    def step(self, action_idx):
        kg_ha = float(DISCRETE_ACTIONS[int(action_idx)])
        return self.env.step(np.array([kg_ha], dtype=np.float32))


# ---------------------------------------------------------------------------
# 3.  Factory helpers
# ---------------------------------------------------------------------------

def make_fertilization_env(seed=None):
    """
    Create a FertilizationWrapper around gym-DSSAT.
    Use this for PPO (continuous actions).
    """
    raw = gym.make(
        "gym_dssat_pdi:GymDssatPdi-v0",
        mode="fertilization",
        seed=seed if seed is not None else 0,
        random_weather=True,       # paper trains with random weather
    )
    env = FertilizationWrapper(raw)
    return env


def make_discrete_env(seed=None):
    """
    Create a DiscreteActionWrapper around gym-DSSAT.
    Use this for DQN.
    """
    env = make_fertilization_env(seed=seed)
    env = DiscreteActionWrapper(env)
    return env


# ---------------------------------------------------------------------------
# 4.  Baseline policies (for evaluation comparison)
# ---------------------------------------------------------------------------

class NullPolicy:
    """Baseline: apply 0 kg/ha every day."""
    def predict(self, obs):
        return np.array([0.0], dtype=np.float32)


class ExpertPolicy:
    """
    Baseline: replicate the 1982 University of Florida fertilization schedule.
    From Gautron et al. [4]: fixed amounts applied at specific DAP thresholds.
    DAP = days after planting = obs['dap'] (index varies; we track via step counter).
    """

    # Fertilization schedule: {DAP: kg/ha}  (approximated from paper)
    SCHEDULE = {
        1:  0.0,
        30: 40.0,   # early growth push
        45: 40.0,   # mid-season
        70: 40.0,   # late vegetative
    }

    def __init__(self):
        self._dap = 0

    def reset(self):
        self._dap = 0

    def predict(self, obs):
        self._dap += 1
        amount = self.SCHEDULE.get(self._dap, 0.0)
        return np.array([amount], dtype=np.float32)
