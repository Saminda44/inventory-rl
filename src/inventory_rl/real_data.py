"""Fit the environment's demand settings to one real part from the gold order lines.

Reads ``gld_mc_spareparts_orders`` (Parquet or CSV) exported from Databricks, keeps
demand lines (returned lines are not demand), totals them by week for one part, and
estimates:

* ``demand_prob``: share of weeks with any demand,
* ``demand_mean_size`` and ``demand_cv``: mean and coefficient of variation of the
  non-zero weekly quantities.

The order menu is scaled to the part's typical order size, so the agent's choices stay
meaningful for a part that sells 2 a week or 200. Costs and lead time keep their defaults
unless given: they are business settings, not something to estimate from orders.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_rl.env import InventoryConfig

DEMAND_TYPES = {"Sale", "Credit", "Cash"}
REQUIRED = ["Material", "Order_Quantity_Item", "Sales_Type", "Document_Date"]


def read_orders(folder: Path) -> pd.DataFrame:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = folder / f"gld_mc_spareparts_orders{ext}"
        if path.exists():
            df = reader(path)
            break
    else:
        raise FileNotFoundError(f"no gld_mc_spareparts_orders file in {folder}")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"gld_mc_spareparts_orders: missing columns {missing}")
    df = df.copy()
    df["Order_Quantity_Item"] = pd.to_numeric(
        df["Order_Quantity_Item"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    df["Document_Date"] = pd.to_datetime(df["Document_Date"], errors="coerce")
    df["Material"] = df["Material"].astype(str).str.strip()
    return df[df["Sales_Type"].isin(DEMAND_TYPES)].dropna(
        subset=["Order_Quantity_Item", "Document_Date"]
    )


def weekly_demand(orders: pd.DataFrame, material: str) -> pd.Series:
    part = orders[orders["Material"] == material]
    if part.empty:
        raise ValueError(f"no demand lines for material {material!r}")
    weekly = part.set_index("Document_Date")["Order_Quantity_Item"].resample("W").sum()
    full = pd.date_range(orders["Document_Date"].min(), orders["Document_Date"].max(), freq="W")
    return weekly.reindex(full, fill_value=0.0)


def busiest_part(orders: pd.DataFrame) -> str:
    """Default part: the one with the most demand weeks (a part worth managing)."""
    weeks = orders.assign(week=orders["Document_Date"].dt.to_period("W"))
    return str(weeks.groupby("Material")["week"].nunique().idxmax())


def fit_config(
    weekly: pd.Series, base: InventoryConfig | None = None
) -> tuple[InventoryConfig, dict]:
    base = base or InventoryConfig()
    nonzero = weekly[weekly > 0].to_numpy()
    if len(nonzero) < 5:
        raise ValueError("fewer than 5 weeks with demand: too little history to fit")
    prob = float((weekly > 0).mean())
    mean = float(nonzero.mean())
    cv = float(max(nonzero.std(ddof=1) / mean, 0.05))
    # Scale the default menu (built for a mean size of 6) to this part's size.
    scale = max(mean / base.demand_mean_size, 0.2)
    menu = tuple(sorted({0, *(max(1, int(round(q * scale))) for q in base.order_menu if q > 0)}))
    cfg = replace(
        base,
        demand_prob=prob,
        demand_mean_size=mean,
        demand_cv=cv,
        order_menu=menu,
        max_stock=int(round(base.max_stock * scale)),
        initial_stock=int(round(base.initial_stock * scale)),
    )
    report = {
        "weeks": len(weekly),
        "weeks_with_demand": int((weekly > 0).sum()),
        "demand_prob": round(prob, 3),
        "mean_size": round(mean, 2),
        "cv": round(cv, 3),
        "order_menu": list(menu),
        "mean_weekly_demand": round(prob * mean, 2),
        "observed_mean_weekly_demand": round(float(np.mean(weekly)), 2),
    }
    return cfg, report
