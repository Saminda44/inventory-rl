"""Train DQN (from scratch) and PPO (Stable-Baselines3), tune (s, S), compare on unseen seeds.

    python -m inventory_rl.run                 # full run (about 10-15 minutes on a laptop CPU)
    python -m inventory_rl.run --quick         # smoke run (about 1 minute)

Seeds are split three ways so no method is scored on the demand paths it was tuned on:
training seeds (RL training and (s, S) grid search), and test seeds for the final table.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_rl.baselines import SsPolicy, evaluate, tune_ss
from inventory_rl.dqn import DQNAgent, DQNConfig
from inventory_rl.env import InventoryConfig, InventoryEnv

TRAIN_SEEDS = list(range(0, 500))
TEST_SEEDS = list(range(10_000, 10_300))


def train_ppo(env_cfg: InventoryConfig, steps: int, seed: int):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    vec = make_vec_env(lambda: InventoryEnv(env_cfg), n_envs=4, seed=seed)
    model = PPO(
        "MlpPolicy",
        vec,
        seed=seed,
        verbose=0,
        n_steps=512,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
    )
    model.learn(total_timesteps=steps)

    def policy(env: InventoryEnv, obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return policy


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--data", type=Path, help="folder with real gold order lines (real mode)")
    parser.add_argument(
        "--material", help="part number to model (real mode; default: busiest part)"
    )
    args = parser.parse_args(argv)

    env_cfg = InventoryConfig()
    fit_report = None
    if args.data:
        from inventory_rl.real_data import busiest_part, fit_config, read_orders, weekly_demand

        orders = read_orders(args.data)
        material = args.material or busiest_part(orders)
        env_cfg, fit_report = fit_config(weekly_demand(orders, material))
        fit_report["material"] = material
        print("Fitted to real demand:", fit_report)
    if args.out is None:
        args.out = Path("real_results" if args.data else "results")
    env = InventoryEnv(env_cfg)
    test_seeds = TEST_SEEDS[:50] if args.quick else TEST_SEEDS
    dqn_steps = 15_000 if args.quick else 250_000
    ppo_steps = 20_000 if args.quick else 500_000
    args.out.mkdir(parents=True, exist_ok=True)
    rows, timings = [], {}

    # 1. Rule-based baseline, tuned on training seeds only.
    t0 = time.time()
    tune_seeds = TRAIN_SEEDS[:40] if args.quick else TRAIN_SEEDS[:150]
    # Grid in units of mean weekly demand, so it fits any part (defaults: s 4-40, gap 5-60).
    unit = env_cfg.mean_weekly_demand / InventoryConfig().mean_weekly_demand
    s_grid = sorted({round(v * unit, 1) for v in range(4, 41, 2)})
    gap_grid = sorted({max(1.0, round(v * unit, 1)) for v in range(5, 61, 5)})
    best_ss, _ = tune_ss(env, tune_seeds, s_grid=s_grid, S_gap=gap_grid)
    timings["ss_tuning_s"] = time.time() - t0
    for name, pol in [
        ("Order nothing", lambda e, o: 0),
        (f"(s, S) tuned: s={best_ss.s:.0f}, S={best_ss.S:.0f}", best_ss),
        (
            "(s, S) rule of thumb: s=lead-time demand",
            SsPolicy(
                s=env_cfg.mean_weekly_demand * (env_cfg.lead_time + 1),
                S=env_cfg.mean_weekly_demand * (env_cfg.lead_time + 3),
            ),
        ),
    ]:
        rows.append({"policy": name, **evaluate(env, pol, test_seeds)})

    # 2. DQN written from scratch.
    t0 = time.time()
    agent = DQNAgent(
        InventoryEnv(env_cfg),
        DQNConfig(
            total_steps=dqn_steps,
            seed=args.seed,
            eps_decay_steps=dqn_steps // 2,
            reward_scale=20.0 * unit,
        ),
    )
    history = agent.train(TRAIN_SEEDS, log_every=max(1000, dqn_steps // 30))
    timings["dqn_train_s"] = time.time() - t0
    rows.append(
        {"policy": "DQN (from scratch, Double DQN)", **evaluate(env, agent.policy, test_seeds)}
    )
    pd.DataFrame(history).to_csv(args.out / "dqn_training_curve.csv", index=False)
    agent.save(str(args.out / "dqn_policy.pt"))

    # 3. PPO from Stable-Baselines3, same environment and seeds.
    t0 = time.time()
    ppo_policy = train_ppo(env_cfg, ppo_steps, args.seed)
    timings["ppo_train_s"] = time.time() - t0
    rows.append({"policy": "PPO (Stable-Baselines3)", **evaluate(env, ppo_policy, test_seeds)})

    table = pd.DataFrame(rows)
    ref = table.loc[table["policy"].str.startswith("(s, S) tuned"), "mean_cost"].item()
    table["vs_tuned_sS"] = table["mean_cost"] / ref - 1
    costs = {r["policy"]: r["costs"] for r in rows}
    np.savez(args.out / "test_costs.npz", **{k: v for k, v in costs.items()})
    out = table.drop(columns="costs")
    out.to_csv(args.out / "comparison.csv", index=False)

    dqn_c, ss_c = costs["DQN (from scratch, Double DQN)"], costs[out.policy[1]]
    diff = dqn_c - ss_c  # paired: same demand path for both
    paired = {
        "dqn_minus_ss_mean": float(diff.mean()),
        "ci95": float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
        "dqn_better_share": float((diff < 0).mean()),
    }
    meta = {
        "env": env_cfg.__dict__,
        "dqn_steps": dqn_steps,
        "ppo_steps": ppo_steps,
        "test_episodes": len(test_seeds),
        "timings_s": timings,
        "paired_dqn_vs_ss": paired,
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=2, default=str))

    print(out.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(json.dumps(paired, indent=2))
    print(json.dumps(timings, indent=2))
    return out


if __name__ == "__main__":
    main()
