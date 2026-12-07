"""Deep Q-Network, written from the papers rather than taken from a library.

Ingredients, each with its source:
* Experience replay and a separate target network (Mnih et al., 2015).
* Double DQN targets: the online net picks the next action, the target net scores it,
  which reduces the over-estimation of Q-values (van Hasselt et al., 2016).
* Huber loss and gradient-norm clipping for stable updates.
* Linear epsilon-greedy exploration.

One detail that is easy to get wrong: an episode that ends because the time limit was
reached is *truncated*, not *terminated*. The next state still has value, so the target
bootstraps from it. Only true terminal states drop the bootstrap term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from inventory_rl.env import InventoryEnv


@dataclass(frozen=True)
class DQNConfig:
    total_steps: int = 120_000
    buffer_size: int = 50_000
    batch_size: int = 128
    gamma: float = 0.99
    lr: float = 5e-4
    learning_starts: int = 2_000
    train_every: int = 1
    target_update_every: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 60_000
    hidden: int = 128
    reward_scale: float = 20.0
    grad_clip: float = 10.0
    seed: int = 0


class QNetwork(nn.Module):
    def __init__(self, n_obs: int, n_actions: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', terminal)."""

    def __init__(self, capacity: int, n_obs: int, rng: np.random.Generator) -> None:
        self.obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminal = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.size, self.pos, self.rng = capacity, 0, 0, rng

    def add(self, o, a, r, o2, terminal: bool) -> None:
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = o, a, r
        self.next_obs[i], self.terminal[i] = o2, float(terminal)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int) -> tuple[torch.Tensor, ...]:
        idx = self.rng.integers(0, self.size, size=n)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.terminal[idx]),
        )


def epsilon_at(step: int, cfg: DQNConfig) -> float:
    frac = min(1.0, step / cfg.eps_decay_steps)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def double_dqn_target(
    online: QNetwork,
    target: QNetwork,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    terminal: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    with torch.no_grad():
        best_next = online(next_obs).argmax(dim=1, keepdim=True)
        next_q = target(next_obs).gather(1, best_next).squeeze(1)
        return rewards + gamma * (1.0 - terminal) * next_q


class DQNAgent:
    def __init__(self, env: InventoryEnv, cfg: DQNConfig) -> None:
        self.env, self.cfg = env, cfg
        torch.manual_seed(cfg.seed)
        n_obs = env.observation_space.shape[0]
        n_act = env.action_space.n
        self.online = QNetwork(n_obs, n_act, cfg.hidden)
        self.target = QNetwork(n_obs, n_act, cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.rng = np.random.default_rng(cfg.seed)
        self.buffer = ReplayBuffer(cfg.buffer_size, n_obs, self.rng)
        self.history: list[dict[str, float]] = []

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.env.action_space.n))
        with torch.no_grad():
            q = self.online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def policy(self, env: InventoryEnv, obs: np.ndarray) -> int:
        """Greedy policy with the (env, obs) signature used by the evaluators."""
        return self.act(obs, 0.0)

    def _update(self) -> float:
        o, a, r, o2, term = self.buffer.sample(self.cfg.batch_size)
        y = double_dqn_target(self.online, self.target, r, o2, term, self.cfg.gamma)
        q = self.online(o).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return float(loss.item())

    def train(self, train_seeds: list[int], log_every: int = 10_000) -> list[dict[str, float]]:
        cfg = self.cfg
        episode = 0
        obs, _ = self.env.reset(seed=train_seeds[episode % len(train_seeds)])
        ep_cost, losses = 0.0, []
        ep_costs: list[float] = []
        for step in range(1, cfg.total_steps + 1):
            eps = epsilon_at(step, cfg)
            action = self.act(obs, eps)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            # Truncation (time limit) is not a terminal state: keep bootstrapping.
            self.buffer.add(obs, action, reward / cfg.reward_scale, next_obs, terminated)
            ep_cost += info["cost"]
            obs = next_obs

            if step > cfg.learning_starts and step % cfg.train_every == 0:
                losses.append(self._update())
            if step % cfg.target_update_every == 0:
                self.target.load_state_dict(self.online.state_dict())

            if terminated or truncated:
                ep_costs.append(ep_cost)
                episode += 1
                obs, _ = self.env.reset(seed=train_seeds[episode % len(train_seeds)])
                ep_cost = 0.0

            if step % log_every == 0:
                self.history.append(
                    {
                        "step": step,
                        "epsilon": eps,
                        "train_episode_cost": float(np.mean(ep_costs[-20:])) if ep_costs else 0,
                        "loss": float(np.mean(losses[-1000:])) if losses else 0.0,
                    }
                )
        return self.history

    def save(self, path: str) -> None:
        torch.save(self.online.state_dict(), path)
