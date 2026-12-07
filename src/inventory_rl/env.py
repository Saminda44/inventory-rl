"""A periodic-review inventory environment with lead time and lost sales.

Each step is one week:
1. The order placed ``lead_time`` weeks ago arrives.
2. Demand is drawn; whatever cannot be met from stock is lost (no backorders).
3. The agent places an order, chosen from a discrete menu of quantities.

Reward is minus the week's cost:

    holding_cost * stock left at the end of the week
  + lost_sale_cost * units of demand not met
  + order_cost (fixed) if any order is placed
  + unit_cost * units ordered

Demand is intermittent by default (a week has demand with probability ``demand_prob``,
size drawn from a gamma), which is what makes the problem hard: the agent has to learn
how much stock to carry through the gaps.

Lost sales with a lead time has no simple optimal policy (unlike the backorder case,
where base-stock is optimal), which is why it is a reasonable test for RL.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class InventoryConfig:
    lead_time: int = 3
    horizon: int = 104
    demand_prob: float = 0.55
    demand_mean_size: float = 6.0
    demand_cv: float = 0.6
    holding_cost: float = 1.0
    lost_sale_cost: float = 12.0
    order_cost: float = 15.0
    unit_cost: float = 0.0
    max_stock: int = 120
    order_menu: tuple[int, ...] = field(default=(0, 5, 10, 15, 20, 25, 30, 40))
    initial_stock: int = 15

    @property
    def mean_weekly_demand(self) -> float:
        return self.demand_prob * self.demand_mean_size


class InventoryEnv(gym.Env):
    """Observation: [inventory position, on hand, orders in transit (one slot per week of
    lead time), demand in each of the last 4 weeks], all scaled by mean weekly demand.

    Inventory position (on hand + in transit) is redundant, since it is a sum of other
    inputs, but it is the quantity classical policies act on. Giving it explicitly is cheap
    feature engineering that makes the value function easier to learn."""

    metadata = {"render_modes": []}

    def __init__(self, config: InventoryConfig | None = None) -> None:
        self.cfg = config or InventoryConfig()
        n_obs = 2 + self.cfg.lead_time + 4
        self.observation_space = spaces.Box(0.0, np.inf, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.cfg.order_menu))
        self._scale = max(self.cfg.mean_weekly_demand, 1e-6)

    # -- state ---------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.t = 0
        self.on_hand = float(self.cfg.initial_stock)
        self.pipeline = np.zeros(self.cfg.lead_time)
        self.recent = np.zeros(4)
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        position = self.on_hand + self.pipeline.sum()
        raw = np.concatenate([[position, self.on_hand], self.pipeline, self.recent])
        return (raw / self._scale).astype(np.float32)

    def _demand(self) -> float:
        if self.np_random.random() >= self.cfg.demand_prob:
            return 0.0
        shape = 1.0 / self.cfg.demand_cv**2
        return float(np.round(self.np_random.gamma(shape, self.cfg.demand_mean_size / shape)))

    # -- dynamics ------------------------------------------------------------
    def step(self, action: int):
        cfg = self.cfg
        qty = float(cfg.order_menu[int(action)])

        # 1. receive the oldest order in the pipeline
        if cfg.lead_time > 0:
            self.on_hand += self.pipeline[0]
            self.pipeline = np.roll(self.pipeline, -1)
            self.pipeline[-1] = 0.0

        # 2. serve demand, lose what we cannot serve
        demand = self._demand()
        sold = min(self.on_hand, demand)
        lost = demand - sold
        self.on_hand -= sold

        # 3. place the new order (capped so the position never exceeds max_stock)
        position = self.on_hand + self.pipeline.sum()
        qty = min(qty, max(0.0, cfg.max_stock - position))
        if cfg.lead_time > 0:
            self.pipeline[-1] += qty
        else:
            self.on_hand += qty

        holding = cfg.holding_cost * self.on_hand
        lost_cost = cfg.lost_sale_cost * lost
        ordering = (cfg.order_cost if qty > 0 else 0.0) + cfg.unit_cost * qty
        cost = holding + lost_cost + ordering

        self.recent = np.roll(self.recent, 1)
        self.recent[0] = demand
        self.t += 1
        info = {
            "demand": demand,
            "sold": sold,
            "lost": lost,
            "ordered": qty,
            "holding_cost": holding,
            "lost_cost": lost_cost,
            "order_cost": ordering,
            "cost": cost,
        }
        truncated = self.t >= cfg.horizon
        return self._obs(), -cost, False, truncated, info

    # -- helpers for rule-based policies --------------------------------------
    @property
    def inventory_position(self) -> float:
        return float(self.on_hand + self.pipeline.sum())
