"""
SAC-based Nitrogen Management
Based on: "Optimizing Nitrogen Management with Deep Reinforcement Learning and Crop Simulations"
Wu et al., CVPRW 2022

SAC with discrete action space (same 5 actions as DQN).
Run inside the container: python sac_nitrogen.py
"""

import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import gym
import gym_dssat_pdi  # noqa: F401
import json

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Hyperparameters (paper §4.2) ─────────────────────────────────────────────
LR             = 5e-5
BATCH_SIZE     = 64
GAMMA          = 0.98        # paper: 0.98 for SAC
TAU            = 0.001       # soft update smoothing (paper: 0.001)
ALPHA          = 0.2         # entropy temperature
N_EPISODES     = 1200
BUFFER_SIZE    = 50_000
HIDDEN_SIZE    = 256
EPS_DECAY      = 0.992       # Iowa; change to 0.994 for Florida

# Reward weights
W1, W2, W3, W4 = 0.1, 0.1, 0.1, 1.0
N_THRESHOLD    = 300.0

# Discrete actions (same as DQN)
ACTIONS    = [0, 40, 80, 120, 160]
N_ACTIONS  = len(ACTIONS)

LOG_FILE   = "sac_training_log.json"
MODEL_FILE = "sac_model.pth"


# ── Observation flattener ────────────────────────────────────────────────────
def flatten_obs(obs: dict) -> np.ndarray:
    parts = []
    for k, v in sorted(obs.items()):
        if isinstance(v, (int, float, np.integer, np.floating)):
            parts.append(float(v))
        elif isinstance(v, np.ndarray):
            parts.extend(v.flatten().tolist())
        elif isinstance(v, (list, tuple)):
            parts.extend([float(x) for x in v])
        else:
            parts.append(float(v))
    return np.array(parts, dtype=np.float32)


def get_obs_dim(env) -> int:
    obs = env.reset()
    return len(flatten_obs(obs))


# ── Reward shaper ─────────────────────────────────────────────────────────────
class RewardShaper:
    def reset(self):
        self.total_n = 0.0

    def __init__(self):
        self.reset()

    def shape(self, raw_reward, obs: dict, action_kg: float, done: bool) -> float:
        if raw_reward is None:
            raw_reward = 0.0
        self.total_n += action_kg
        nl = float(obs.get("tleachd", 0.0)) if "tleachd" in obs else 0.0
        pt = (self.total_n - N_THRESHOLD) if (action_kg > 0 and self.total_n > N_THRESHOLD) else 0.0
        step_r = -W2 * action_kg - W3 * nl - W4 * pt
        if done:
            yield_val = float(obs.get("topwt", 0.0))
            return W1 * yield_val + step_r
        return step_r


# ── Networks ──────────────────────────────────────────────────────────────────
class PolicyNet(nn.Module):
    """Outputs logits over discrete actions."""
    def __init__(self, obs_dim, n_actions, hidden=HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        logits = self.net(x)
        probs  = F.softmax(logits, dim=-1)
        # add tiny epsilon to avoid log(0)
        log_probs = torch.log(probs + 1e-8)
        return probs, log_probs


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# ── Replay Buffer ─────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s_, done):
        self.buf.append((s, a, r, s_, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s_, d = zip(*batch)
        return (
            torch.FloatTensor(np.array(s)),
            torch.LongTensor(a),
            torch.FloatTensor(r),
            torch.FloatTensor(np.array(s_)),
            torch.FloatTensor(d),
        )

    def __len__(self):
        return len(self.buf)


# ── SAC Agent (Discrete) ──────────────────────────────────────────────────────
class SACAgent:
    """
    Discrete SAC following Christodoulou (2019) — adapted from paper §3.2.2.
    The paper discretises the SAC output via argmin|a_sac - a|.
    Here we implement full discrete SAC with entropy regularisation.
    """

    def __init__(self, obs_dim):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.policy   = PolicyNet(obs_dim, N_ACTIONS).to(self.device)
        self.q1       = QNet(obs_dim, N_ACTIONS).to(self.device)
        self.q2       = QNet(obs_dim, N_ACTIONS).to(self.device)
        self.q1_tgt   = QNet(obs_dim, N_ACTIONS).to(self.device)
        self.q2_tgt   = QNet(obs_dim, N_ACTIONS).to(self.device)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())

        self.pol_opt  = optim.Adam(self.policy.parameters(), lr=LR)
        self.q1_opt   = optim.Adam(self.q1.parameters(), lr=LR)
        self.q2_opt   = optim.Adam(self.q2.parameters(), lr=LR)

        self.buffer   = ReplayBuffer(BUFFER_SIZE)
        self.alpha    = ALPHA

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            probs, _ = self.policy(s)
            if greedy:
                return probs.argmax(dim=1).item()
            # sample from distribution
            return torch.multinomial(probs, 1).item()

    def _soft_update(self, net, tgt):
        for p, tp in zip(net.parameters(), tgt.parameters()):
            tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

    def update(self):
        if len(self.buffer) < BATCH_SIZE:
            return

        s, a, r, s_, d = self.buffer.sample(BATCH_SIZE)
        s, a, r, s_, d = (t.to(self.device) for t in (s, a, r, s_, d))

        # ── Critic update ────────────────────────────────────────────────────
        with torch.no_grad():
            next_probs, next_log_probs = self.policy(s_)
            q1_next = self.q1_tgt(s_)
            q2_next = self.q2_tgt(s_)
            min_q_next = torch.min(q1_next, q2_next)
            # expected value under policy (discrete SAC)
            v_next = (next_probs * (min_q_next - self.alpha * next_log_probs)).sum(dim=1)
            target_q = r + GAMMA * (1 - d) * v_next

        q1_pred = self.q1(s).gather(1, a.unsqueeze(1)).squeeze(1)
        q2_pred = self.q2(s).gather(1, a.unsqueeze(1)).squeeze(1)

        q1_loss = F.mse_loss(q1_pred, target_q)
        q2_loss = F.mse_loss(q2_pred, target_q)

        self.q1_opt.zero_grad(); q1_loss.backward(); self.q1_opt.step()
        self.q2_opt.zero_grad(); q2_loss.backward(); self.q2_opt.step()

        # ── Policy update ────────────────────────────────────────────────────
        probs, log_probs = self.policy(s)
        with torch.no_grad():
            q1_pi = self.q1(s)
            q2_pi = self.q2(s)
            min_q_pi = torch.min(q1_pi, q2_pi)

        pol_loss = (probs * (self.alpha * log_probs - min_q_pi)).sum(dim=1).mean()
        self.pol_opt.zero_grad(); pol_loss.backward(); self.pol_opt.step()

        # ── Soft target update ───────────────────────────────────────────────
        self._soft_update(self.q1, self.q1_tgt)
        self._soft_update(self.q2, self.q2_tgt)


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    env = gym.make("gym_dssat_pdi:GymDssatPdi-v0", mode="fertilization", seed=SEED)
    obs_dim = get_obs_dim(env)
    print(f"Observation dim: {obs_dim}  |  Actions: {ACTIONS}")

    agent  = SACAgent(obs_dim)
    shaper = RewardShaper()

    log = {
        "episode_rewards": [],
        "episode_shaped_rewards": [],
        "episode_total_n": [],
        "episode_yield": [],
    }

    for ep in range(1, N_EPISODES + 1):
        obs = env.reset()
        last_valid_obs = obs
        state  = flatten_obs(obs)
        shaper.reset()

        ep_raw_r = ep_shaped_r = ep_yield = 0.0
        done = False

        while not done:
            action_idx  = agent.select_action(state)
            action_kg   = float(ACTIONS[action_idx])

            next_obs, raw_r, done, _ = env.step({"anfer": action_kg})
            if next_obs is not None:
                last_valid_obs = next_obs
            next_state  = flatten_obs(last_valid_obs)
            shaped_r    = shaper.shape(raw_r, last_valid_obs, action_kg, done)

            if raw_r is None:
                raw_r = 0.0

            agent.buffer.push(state, action_idx, shaped_r, next_state, float(done))
            agent.update()

            ep_raw_r    += raw_r
            ep_shaped_r += shaped_r
            state        = next_state

            if done:
                ep_yield = float(last_valid_obs.get("topwt", 0.0))

        log["episode_rewards"].append(ep_raw_r)
        log["episode_shaped_rewards"].append(ep_shaped_r)
        log["episode_total_n"].append(shaper.total_n)
        log["episode_yield"].append(ep_yield)

        if ep % 50 == 0 or ep == 1:
            recent = log["episode_shaped_rewards"][-50:]
            print(
                f"Ep {ep:4d}/{N_EPISODES} | "
                f"ShapedR(last50)={np.mean(recent):8.1f} | "
                f"RawR={ep_raw_r:8.1f} | "
                f"TotalN={shaper.total_n:.0f} kg/ha | "
                f"Yield={ep_yield:.0f} kg/ha"
            )

    env.close()
    torch.save({
        "policy": agent.policy.state_dict(),
        "q1": agent.q1.state_dict(),
        "q2": agent.q2.state_dict(),
    }, MODEL_FILE)
    with open(LOG_FILE, "w") as f:
        json.dump(log, f)
    print(f"\nModel saved → {MODEL_FILE}")
    print(f"Log saved   → {LOG_FILE}")
    return agent, log


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(agent: SACAgent, n_eval: int = 5):
    env = gym.make("gym_dssat_pdi:GymDssatPdi-v0", mode="fertilization", seed=SEED + 100)
    shaper = RewardShaper()
    results = []

    for ep in range(n_eval):
        obs = env.reset()
        last_valid_obs = obs
        state  = flatten_obs(obs)
        shaper.reset()
        done = False
        ep_raw_r = 0.0

        while not done:
            action_idx = agent.select_action(state, greedy=True)
            action_kg  = float(ACTIONS[action_idx])
            next_obs, raw_r, done, _ = env.step({"anfer": action_kg})
            if next_obs is not None:          # FIX: next_obs is None on final step
                last_valid_obs = next_obs
            if raw_r is None:
                raw_r = 0.0
            ep_raw_r += raw_r
            state = flatten_obs(last_valid_obs)

        yield_val = float(last_valid_obs.get("topwt", 0.0))  # FIX: use last_valid_obs
        results.append({"ep": ep + 1, "raw_reward": ep_raw_r,
                        "total_n": shaper.total_n, "yield_kgha": yield_val})

    env.close()

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS (greedy SAC policy)")
    print("=" * 60)
    print(f"{'Ep':>4} | {'RawReward':>10} | {'TotalN(kg/ha)':>14} | {'Yield(kg/ha)':>12}")
    print("-" * 60)
    for r in results:
        print(f"{r['ep']:>4} | {r['raw_reward']:>10.1f} | "
              f"{r['total_n']:>14.1f} | {r['yield_kgha']:>12.1f}")
    avg_r = np.mean([r["raw_reward"] for r in results])
    avg_n = np.mean([r["total_n"]    for r in results])
    avg_y = np.mean([r["yield_kgha"] for r in results])
    print("-" * 60)
    print(f"{'AVG':>4} | {avg_r:>10.1f} | {avg_n:>14.1f} | {avg_y:>12.1f}")
    print("=" * 60)
    print(f"Baseline (naive 5 kg/ha every day): ~-263")
    print(f"SAC average raw reward:              {avg_r:.1f}")
    print(f"Improvement over baseline:           {avg_r - (-263):+.1f}")
    return results


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SAC Nitrogen Management (Wu et al., CVPRW 2022)")
    print("=" * 60)

    import os
    # ── LOAD FROM SAVED MODEL (skip retraining if model exists) ──────────────
    # To force retrain: delete sac_model.pth and rerun
    # if os.path.exists(MODEL_FILE):
    #     print(f"\nFound saved model '{MODEL_FILE}' — loading instead of retraining.")
    #     env_tmp = gym.make("gym_dssat_pdi:GymDssatPdi-v0", mode="fertilization", seed=SEED)
    #     obs_dim = get_obs_dim(env_tmp)
    #     env_tmp.close()
    #     agent = SACAgent(obs_dim)
    #     ckpt = torch.load(MODEL_FILE, map_location="cpu")
    #     agent.policy.load_state_dict(ckpt["policy"])
    #     agent.q1.load_state_dict(ckpt["q1"])
    #     agent.q2.load_state_dict(ckpt["q2"])
    #     print("Model loaded successfully.")
    # else:
        print("\n--- Training SAC ---")
        agent, log = train()
    # ── END LOAD BLOCK ────────────────────────────────────────────────────────

    print("\n--- Evaluating trained SAC policy ---")
    evaluate(agent, n_eval=5)
