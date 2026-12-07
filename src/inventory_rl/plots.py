"""Figures for the README: DQN learning curve and test-cost distribution per policy."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main(results: Path = Path("results")) -> None:
    curve = pd.read_csv(results / "dqn_training_curve.csv")
    costs = np.load(results / "test_costs.npz")
    comparison = pd.read_csv(results / "comparison.csv")
    tuned = comparison.loc[comparison["policy"].str.startswith("(s, S) tuned"), "mean_cost"].item()

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    a.plot(
        curve["step"] / 1000,
        curve["train_episode_cost"],
        color="#1F5FA8",
        lw=1.8,
        label="DQN, training episodes (with exploration)",
    )
    a.axhline(tuned, color="#D9822B", ls="--", lw=1.2, label="tuned (s, S), test seeds")
    a.set_xlabel("Environment steps (thousands)")
    a.set_ylabel("Cost per 104-week episode")
    a.set_ylim(0, None)
    a.legend(frameon=False, fontsize=8)
    a.spines[["top", "right"]].set_visible(False)

    names = [n for n in costs.files if n != "Order nothing"]
    short = [
        n.split(":")[0]
        .replace(" (from scratch, Double DQN)", "")
        .replace(" (Stable-Baselines3)", "")
        for n in names
    ]
    b.boxplot(
        [costs[n] for n in names],
        tick_labels=short,
        showfliers=False,
        medianprops={"color": "#1F5FA8"},
    )
    b.set_ylabel("Cost per episode, 300 unseen seeds")
    b.tick_params(axis="x", labelsize=8)
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(results / "rl_results.png")


if __name__ == "__main__":
    main()
