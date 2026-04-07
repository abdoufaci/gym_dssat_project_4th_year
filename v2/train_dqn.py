"""
train_dqn.py
============
Train a DQN agent on gym-DSSAT fertilization task.

Paper settings (Section 4.2):
  - Discrete action space: {40i kg/ha | i=0,1,2,3,4} = {0,40,80,120,160}
  - Training episodes: 4 000
  - Discount factor γ = 0.99
  - Exploration: ε-greedy
  - Architecture: 3 hidden layers × 256 units, ReLU activations
  - Learning rate: 1e-5
  - Batch size: 1 024
  - Experience replay buffer
  - Target network with periodic updates

Run:
    python train_dqn.py
"""

import os
import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env_wrapper import make_discrete_env, DISCRETE_ACTIONS

# ── Reproducibility ────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Hyperparameters from paper (Section 4.2) ───────────────────────────────
NUM_EPISODES      = 4_000
GAMMA             = 0.99
LEARNING_RATE     = 1e-5
BATCH_SIZE        = 1_024
REPLAY_BUFFER_SIZE = 100_000
TARGET_UPDATE_FREQ = 10          # update target net every N episodes
EPS_START         = 1.0
EPS_END           = 0.05
EPS_DECAY_EPISODES = 2_000       # linear decay over first 2 000 episodes
HIDDEN_UNITS      = 256
N_HIDDEN_LAYERS   = 3
N_ACTIONS         = len(DISCRETE_ACTIONS)   # 5

# ── Paths ──────────────────────────────────────────────────────────────────
MODEL_DIR = "./models"
LOG_DIR   = "./logs/dqn"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ── Q-Network (Fig. 2 in paper) ────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    3 hidden layers × 256 units, ReLU activations.
    Input:  flattened observation vector
    Output: Q-value for each of the 5 discrete actions
    """

    def __init__(self, obs_dim: int, n_actions: int = N_ACTIONS):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(N_HIDDEN_LAYERS):
            layers += [nn.Linear(in_dim, HIDDEN_UNITS), nn.ReLU()]
            in_dim = HIDDEN_UNITS
        layers.append(nn.Linear(HIDDEN_UNITS, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Replay Buffer ──────────────────────────────────────────────────────────

Transition = collections.namedtuple(
    "Transition", ["obs", "action", "reward", "next_obs", "done"]
)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = collections.deque(maxlen=capacity)

    def push(self, *args):
        self.buf.append(Transition(*args))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buf)


# ── DQN Agent ─────────────────────────────────────────────────────────────

class DQNAgent:
    def __init__(self, obs_dim: int):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Using device: {self.device}")

        self.q_net     = QNetwork(obs_dim).to(self.device)
        self.target_net = QNetwork(obs_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LEARNING_RATE)
        self.loss_fn   = nn.MSELoss()
        self.buffer    = ReplayBuffer(REPLAY_BUFFER_SIZE)
        self.epsilon   = EPS_START

    def select_action(self, obs: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(N_ACTIONS)
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            return int(self.q_net(t).argmax(dim=1).item())

    def update_epsilon(self, episode: int):
        """Linear decay of ε from EPS_START to EPS_END."""
        frac = min(episode / EPS_DECAY_EPISODES, 1.0)
        self.epsilon = EPS_START + frac * (EPS_END - EPS_START)

    def update_target_network(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def learn(self):
        """One gradient step on a random mini-batch."""
        if len(self.buffer) < BATCH_SIZE:
            return None

        batch = self.buffer.sample(BATCH_SIZE)

        obs      = torch.FloatTensor(np.array(batch.obs)).to(self.device)
        actions  = torch.LongTensor(batch.action).unsqueeze(1).to(self.device)
        rewards  = torch.FloatTensor(batch.reward).unsqueeze(1).to(self.device)
        next_obs = torch.FloatTensor(np.array(batch.next_obs)).to(self.device)
        dones    = torch.FloatTensor(batch.done).unsqueeze(1).to(self.device)

        # Current Q-values
        q_values = self.q_net(obs).gather(1, actions)

        # Target Q-values (Bellman equation)
        with torch.no_grad():
            max_next_q = self.target_net(next_obs).max(dim=1, keepdim=True).values
            target_q   = rewards + GAMMA * max_next_q * (1 - dones)

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def save(self, path: str):
        torch.save(self.q_net.state_dict(), path)
        print(f"  DQN model saved → {path}")

    def load(self, path: str):
        self.q_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.q_net.state_dict())
        print(f"  DQN model loaded from {path}")


# ── Training Loop ──────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("DQN Training — gym-DSSAT Fertilization")
    print("=" * 60)
    print(f"  Episodes        : {NUM_EPISODES:,}")
    print(f"  Discount γ      : {GAMMA}")
    print(f"  Learning rate   : {LEARNING_RATE}")
    print(f"  Batch size      : {BATCH_SIZE}")
    print(f"  Actions         : {DISCRETE_ACTIONS} kg/ha")
    print()

    env = make_discrete_env(seed=SEED)
    obs, _ = env.reset()
    obs_dim = obs.shape[0]
    print(f"  Observation dim : {obs_dim}")

    agent = DQNAgent(obs_dim)

    episode_rewards   = []
    best_mean_reward  = -np.inf
    best_model_path   = os.path.join(MODEL_DIR, "dqn_fertilization_best.pt")
    final_model_path  = os.path.join(MODEL_DIR, "dqn_fertilization_final.pt")

    PRINT_EVERY  = 200   # print progress every N episodes
    BEST_WINDOW  = 100   # evaluate best model on rolling 100-episode mean

    for episode in range(1, NUM_EPISODES + 1):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.buffer.push(
                obs.copy(), action, reward, next_obs.copy(), float(done)
            )
            agent.learn()

            obs        = next_obs
            ep_reward += reward

        agent.update_epsilon(episode)
        episode_rewards.append(ep_reward)

        # Update target network periodically
        if episode % TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()

        # Track best model
        if len(episode_rewards) >= BEST_WINDOW:
            mean_reward = np.mean(episode_rewards[-BEST_WINDOW:])
            if mean_reward > best_mean_reward:
                best_mean_reward = mean_reward
                agent.save(best_model_path)

        # Print progress
        if episode % PRINT_EVERY == 0:
            window = episode_rewards[-PRINT_EVERY:]
            print(
                f"  Episode {episode:>5,}/{NUM_EPISODES:,} | "
                f"ε={agent.epsilon:.3f} | "
                f"mean reward (last {PRINT_EVERY}): "
                f"{np.mean(window):.2f} ± {np.std(window):.2f} | "
                f"best mean: {best_mean_reward:.2f}"
            )

    agent.save(final_model_path)
    print(f"\nTraining complete.")
    print(f"  Final model → {final_model_path}")
    print(f"  Best model  → {best_model_path}")
    env.close()

    # Save reward history for plotting
    np.save(os.path.join(LOG_DIR, "episode_rewards.npy"), np.array(episode_rewards))
    print(f"  Reward history → {LOG_DIR}/episode_rewards.npy")

    return agent, episode_rewards


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    agent, rewards = train()

    # Quick sanity check
    env = make_discrete_env(seed=0)
    obs, _ = env.reset()
    done = False
    total = 0.0
    while not done:
        action = agent.select_action(obs)
        obs, r, terminated, truncated, _ = env.step(action)
        total += r
        done = terminated or truncated
    env.close()
    print(f"\nSanity-check episode cumulative reward: {total:.2f}")
