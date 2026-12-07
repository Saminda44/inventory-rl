"""Rule-based policies and a fair way to tune them.

(s, S): when the inventory position (on hand + in transit) falls to s or below, order up
to S. The order is rounded to the nearest quantity on the same menu the RL agent uses,
so the comparison is like for like.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from inventory_rl.env import InventoryEnv

Policy = Callable[[InventoryEnv, np.ndarray], int]


def menu_action(env: InventoryEnv, qty: float) -> int:
    menu = np.array(env.cfg.order_menu)
    return int(np.argmin(np.abs(menu - qty)))


@dataclass(frozen=True)
class SsPolicy:
    s: float
    S: float

    def __call__(self, env: InventoryEnv, obs: np.ndarray) -> int:
        position = env.inventory_position
        if position > self.s:
            return 0
        return menu_action(env, self.S - position)


def run_episode(env: InventoryEnv, policy: Policy, seed: int) -> dict[str, float]:
    obs, _ = env.reset(seed=seed)
    totals = {"cost": 0.0, "demand": 0.0, "sold": 0.0, "lost": 0.0, "orders": 0.0}
    done = False
    while not done:
        action = policy(env, obs)
        obs, _, terminated, truncated, info = env.step(action)
        totals["cost"] += info["cost"]
        totals["demand"] += info["demand"]
        totals["sold"] += info["sold"]
        totals["lost"] += info["lost"]
        totals["orders"] += 1.0 if info["ordered"] > 0 else 0.0
        done = terminated or truncated
    totals["fill_rate"] = totals["sold"] / totals["demand"] if totals["demand"] else 1.0
    return totals


def evaluate(env: InventoryEnv, policy: Policy, seeds: Iterable[int]) -> dict[str, float]:
    """Mean episode cost with a 95% normal confidence interval, plus fill rate."""
    episodes = [run_episode(env, policy, s) for s in seeds]
    costs = np.array([e["cost"] for e in episodes])
    half = 1.96 * costs.std(ddof=1) / np.sqrt(len(costs))
    return {
        "mean_cost": float(costs.mean()),
        "ci95": float(half),
        "fill_rate": float(np.mean([e["fill_rate"] for e in episodes])),
        "orders_per_episode": float(np.mean([e["orders"] for e in episodes])),
        "costs": costs,
    }


def tune_ss(
    env: InventoryEnv, seeds: Iterable[int], s_grid: Iterable[float], S_gap: Iterable[float]
) -> tuple[SsPolicy, float]:
    """Grid-search (s, S) on training seeds only. Returns the best policy and its cost."""
    seeds = list(seeds)
    best, best_cost = None, np.inf
    for s in s_grid:
        for gap in S_gap:
            policy = SsPolicy(s=s, S=s + gap)
            cost = np.mean([run_episode(env, policy, sd)["cost"] for sd in seeds])
            if cost < best_cost:
                best, best_cost = policy, float(cost)
    assert best is not None
    return best, best_cost
