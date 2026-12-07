import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from inventory_rl.env import InventoryConfig, InventoryEnv


def test_passes_gymnasium_checker():
    check_env(InventoryEnv(), skip_render_check=True)


def test_order_arrives_after_exactly_lead_time():
    cfg = InventoryConfig(lead_time=3, demand_prob=0.0, initial_stock=0, order_cost=0.0)
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    ten = cfg.order_menu.index(10)
    _, _, _, _, info = env.step(ten)  # order 10 at week 0
    assert info["ordered"] == 10
    on_hand = []
    for _ in range(4):
        env.step(0)
        on_hand.append(env.on_hand)
    assert on_hand == [0.0, 0.0, 10.0, 10.0]


def test_unmet_demand_is_lost_not_backordered():
    cfg = InventoryConfig(
        demand_prob=1.0, demand_cv=1e-3, demand_mean_size=10, initial_stock=4, lead_time=1
    )
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    _, _, _, _, info = env.step(0)
    assert info["sold"] == 4
    assert info["lost"] == pytest.approx(info["demand"] - 4)
    assert env.on_hand == 0  # never negative


def test_reward_is_minus_cost_and_components_add_up():
    env = InventoryEnv()
    env.reset(seed=3)
    for a in [0, 3, 5, 0, 7, 1]:
        _, reward, _, _, info = env.step(a)
        parts = info["holding_cost"] + info["lost_cost"] + info["order_cost"]
        assert reward == pytest.approx(-info["cost"])
        assert info["cost"] == pytest.approx(parts)


def test_position_capped_at_max_stock():
    cfg = InventoryConfig(max_stock=30, demand_prob=0.0, initial_stock=25)
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    _, _, _, _, info = env.step(len(cfg.order_menu) - 1)  # try to order 40
    assert info["ordered"] == 5
    assert env.inventory_position <= 30


def test_episode_is_truncated_not_terminated():
    cfg = InventoryConfig(horizon=5)
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    flags = [env.step(0)[2:4] for _ in range(5)]
    assert flags[-1] == (False, True)
    assert all(t is False for t, _ in flags)


def test_same_seed_same_demand_path():
    def path(seed):
        env = InventoryEnv()
        env.reset(seed=seed)
        return [env.step(0)[4]["demand"] for _ in range(30)]

    assert path(5) == path(5)
    assert path(5) != path(6)
    assert np.mean(path(5) + path(7) + path(9)) > 0
