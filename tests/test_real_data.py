import numpy as np
import pandas as pd
import pytest

from inventory_rl.env import InventoryConfig, InventoryEnv
from inventory_rl.real_data import busiest_part, fit_config, read_orders, weekly_demand


def _orders(tmp_path, weeks=104, p=0.5, size=40, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-06")
    rows = []
    for w in range(weeks):
        if rng.random() < p:
            q = max(1, int(rng.gamma(4, size / 4)))
            rows.append(
                {
                    "Material": "AB12-11111-00",
                    "Order_Quantity_Item": f"{q:,}",
                    "Sales_Type": "Sale",
                    "Document_Date": start + pd.Timedelta(weeks=w, days=1),
                }
            )
        rows.append(
            {
                "Material": "ZZ99-00000-00",
                "Order_Quantity_Item": "1",
                "Sales_Type": "Sale",
                "Document_Date": start + pd.Timedelta(weeks=w, days=2),
            }
            if w % 9 == 0
            else None
        )
    rows.append(
        {
            "Material": "AB12-11111-00",
            "Order_Quantity_Item": "500",
            "Sales_Type": "Returned",
            "Document_Date": start + pd.Timedelta(days=3),
        }
    )
    df = pd.DataFrame([r for r in rows if r])
    df.to_csv(tmp_path / "gld_mc_spareparts_orders.csv", index=False)
    return df


def test_fit_recovers_demand_settings_and_scales_the_menu(tmp_path):
    _orders(tmp_path)
    orders = read_orders(tmp_path)
    assert (orders["Sales_Type"] != "Returned").all()  # returns are not demand
    assert busiest_part(orders) == "AB12-11111-00"
    cfg, report = fit_config(weekly_demand(orders, "AB12-11111-00"))
    assert 0.35 < cfg.demand_prob < 0.65
    assert 30 < cfg.demand_mean_size < 50
    assert max(cfg.order_menu) > max(InventoryConfig().order_menu)  # bigger part, bigger orders
    assert report["weeks_with_demand"] >= 5


def test_fitted_environment_runs(tmp_path):
    _orders(tmp_path)
    cfg, _ = fit_config(weekly_demand(read_orders(tmp_path), "AB12-11111-00"))
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    for _ in range(10):
        env.step(env.action_space.sample())


def test_too_little_history_is_refused(tmp_path):
    _orders(tmp_path, weeks=6, p=0.2)
    with pytest.raises(ValueError):
        fit_config(weekly_demand(read_orders(tmp_path), "ZZ99-00000-00"))
