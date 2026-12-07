import numpy as np
import pytest
import torch

from inventory_rl.baselines import SsPolicy, evaluate, menu_action, tune_ss
from inventory_rl.dqn import (
    DQNAgent,
    DQNConfig,
    QNetwork,
    ReplayBuffer,
    double_dqn_target,
    epsilon_at,
)
from inventory_rl.env import InventoryConfig, InventoryEnv


def test_double_dqn_target_uses_online_argmax_and_target_value():
    torch.manual_seed(0)
    online, target = QNetwork(3, 2, 8), QNetwork(3, 2, 8)
    next_obs = torch.randn(5, 3)
    rewards = torch.ones(5)
    terminal = torch.tensor([0, 0, 1, 0, 1], dtype=torch.float32)
    y = double_dqn_target(online, target, rewards, next_obs, terminal, gamma=0.9)

    a_star = online(next_obs).argmax(1)
    expected = 1 + 0.9 * (1 - terminal) * target(next_obs)[torch.arange(5), a_star]
    assert torch.allclose(y, expected.detach())
    assert torch.allclose(y[terminal == 1], torch.ones(2))


def test_epsilon_schedule():
    cfg = DQNConfig(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
    assert epsilon_at(0, cfg) == 1.0
    assert epsilon_at(50, cfg) == pytest.approx(0.55)
    assert epsilon_at(10_000, cfg) == pytest.approx(0.1)


def test_replay_buffer_wraps_and_samples():
    buf = ReplayBuffer(4, 2, np.random.default_rng(0))
    for i in range(6):
        buf.add(np.full(2, i), i % 2, float(i), np.full(2, i + 1), False)
    assert buf.size == 4
    o, a, r, o2, t = buf.sample(16)
    assert set(r.tolist()) <= {2.0, 3.0, 4.0, 5.0}
    assert o.shape == (16, 2)


def test_dqn_short_training_runs_and_acts_greedily():
    env = InventoryEnv(InventoryConfig(horizon=20))
    agent = DQNAgent(
        env,
        DQNConfig(
            total_steps=600,
            learning_starts=100,
            batch_size=32,
            target_update_every=100,
            eps_decay_steps=300,
        ),
    )
    history = agent.train(list(range(10)), log_every=200)
    assert len(history) == 3
    obs, _ = env.reset(seed=0)
    assert 0 <= agent.policy(env, obs) < env.action_space.n


def test_ss_orders_only_at_or_below_s():
    env = InventoryEnv(InventoryConfig(initial_stock=50, demand_prob=0.0))
    env.reset(seed=0)
    pol = SsPolicy(s=20, S=40)
    assert pol(env, None) == 0
    env.on_hand = 15
    action = pol(env, None)
    assert env.cfg.order_menu[action] == 25


def test_menu_rounding():
    env = InventoryEnv()
    assert env.cfg.order_menu[menu_action(env, 12)] == 10
    assert env.cfg.order_menu[menu_action(env, 33)] == 30


def test_tuning_beats_never_ordering():
    env = InventoryEnv(InventoryConfig(horizon=30))
    best, cost = tune_ss(env, range(5), s_grid=[5, 15], S_gap=[10, 20])
    never = evaluate(env, lambda e, o: 0, range(5))["mean_cost"]
    assert cost < never
    assert best.s < best.S
