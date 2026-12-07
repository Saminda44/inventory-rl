# Inventory RL: DQN from Scratch vs PPO vs (s, S)

[![CI](https://github.com/Saminda44/inventory-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Saminda44/inventory-rl/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Part of Spare Parts AI](https://img.shields.io/badge/portfolio-Spare%20Parts%20AI-17314f)](https://github.com/Saminda44/spare-parts-ai)

Can a reinforcement learning agent learn when and how much spare-parts stock to order,
and how does it compare with the rule planners actually use?

This repo has four parts:
- **The environment:** a Gymnasium environment with a 3-week lead time, lost sales and
  intermittent demand.
- **DQN:** written from the papers in PyTorch, with a replay buffer, target network,
  Double DQN targets and epsilon-greedy exploration.
- **PPO:** from Stable-Baselines3, as a policy-gradient (actor-critic) comparison.
- **(s, S):** the classical rule, grid-tuned on training seeds.

Every method is scored on the same 300 demand paths it never saw during training or tuning.

Part of the [Spare Parts AI portfolio](https://github.com/Saminda44/spare-parts-ai). Its classical counterpart is [inventory-simulation-optimisation](https://github.com/Saminda44/inventory-simulation-optimisation); this project asks whether a learned policy can match it.

![DQN learning curve and test costs](results/rl_results.png)

## Results (300 unseen 104-week episodes)

| Policy | Mean cost ± 95% CI | Fill rate | Orders / episode | vs tuned (s, S) |
|---|---:|---:|---:|---:|
| (s, S) tuned on training seeds: s=14, S=24 | **1,986 ± 29** | 83.4% | 21.1 | – |
| **DQN, from scratch** | 2,013 ± 30 | 82.6% | 27.1 | +1.4% |
| (s, S) rule of thumb: s = lead-time demand | 2,036 ± 30 | 80.3% | 26.9 | +2.5% |
| PPO, Stable-Baselines3 | 2,158 ± 35 | 70.5% | 16.0 | +8.7% |
| Order nothing | 3,974 ± 54 | 4.4% | 0 | +100% |

The comparisons are paired: every policy faces the same demand path, so each difference
is measured on matched episodes.

| Comparison | Mean cost difference ± 95% CI | Episodes where the first is cheaper |
|---|---:|---:|
| DQN − rule of thumb | **−22.6 ± 14.1** | 56% |
| DQN − tuned (s, S) | +27.2 ± 14.3 | 44% |
| PPO − tuned (s, S) | +171.8 ± 21.2 | 19% |

### What the results show

- **DQN learned a policy without being told the rule.** It started from random actions
  (about 11,500 per episode) and reached a cost significantly below the textbook (s, S)
  rule (the confidence interval excludes zero).
- **It did not beat the tuned (s, S) policy**, which stays about 1.4% cheaper. That is
  expected. For one item with a fixed order cost, (s, S)-type policies are close to
  optimal, and here the rule had its two parameters searched directly on cost. RL earns
  its place when a simple rule stops fitting: many parts sharing a budget or a
  container, or lead times that change.
- **Where the gap comes from.** DQN carries less stock, but orders more often and runs
  out slightly more. The saving on holding cost is more than eaten by fixed order costs:

  | Per episode | Holding | Lost sales | Ordering | Total |
  |---|---:|---:|---:|---:|
  | Tuned (s, S) | 970 | 700 | 316 | 1,986 |
  | DQN | 872 | 735 | 406 | 2,013 |

### What went wrong first, and the fix

The first full run is kept in `results/first_run_comparison.csv`:

| | First run | After the fixes |
|---|---:|---:|
| PPO mean cost | 3,974: collapsed to *never ordering* | 2,158 |
| DQN mean cost | 2,148 (+8.2% vs tuned) | 2,013 (+1.4%) |

- **PPO collapsed** because the rewards were unscaled, at −20 to −200 per step. The value
  loss swamped the policy update, and the policy settled on doing nothing.
  `VecNormalize(norm_reward=True)` fixed it.
- **DQN improved** after two changes:
  - inventory position (on hand + in transit) was added as an explicit input, since it is
    the quantity the (s, S) rule acts on;
  - training ran for 250k steps instead of 150k.

  I changed both at once, so the run does not show which one mattered more.

## Environment

Each step is one week:
1. The order placed 3 weeks ago arrives.
2. Demand occurs with probability 0.55, and its size is gamma-distributed (mean 6, CV 0.6).
3. Unmet demand is lost.
4. The agent orders from the menu {0, 5, 10, 15, 20, 25, 30, 40}.

Reward is minus that week's cost:

```
cost = 1 × units held + 12 × units of lost demand + 15 if an order is placed
```

Lost sales with a lead time has no simple optimal policy. With backorders, base-stock
would be optimal and RL would have little to find. An episode is 104 weeks. The time
limit is a *truncation*, not a termination, so DQN keeps bootstrapping from the last state.

## DQN implementation (`dqn.py`)

| Piece | Choice | Why |
|---|---|---|
| Replay buffer | 50k transitions, uniform sampling | breaks correlation between consecutive weeks |
| Target network | hard copy every 1,000 steps | stable regression targets (Mnih et al., 2015) |
| Targets | Double DQN | online net picks the action, target net scores it, which reduces over-estimation (van Hasselt et al., 2016) |
| Loss | Huber, gradient norm clipped at 10 | robust to the large errors of early training |
| Exploration | ε from 1.0 to 0.02 over the first half of training | the agent needs to see stock-outs and overstock early |
| Reward | cost ÷ 20 | keeps Q-values in a range the network learns well |

## Tests (`pytest`, 17 tests)

- **Environment:** passes Gymnasium's `check_env`; orders arrive after exactly the lead
  time; unmet demand is lost, not backordered; the cost components add up to the reward;
  the episode ends by truncation.
- **DQN:** the Double DQN target matches a hand calculation (online argmax, target value,
  no bootstrap on terminal states); epsilon schedule; replay buffer wrap-around; a short
  training run.
- **(s, S):** orders only at or below s, and tuning beats never ordering.
- **Real mode:** fitting recovers known demand settings from order lines (SAP-style "1,000" quantities, returned lines excluded), scales the order menu, and refuses parts with too little history.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m inventory_rl.run --quick    # about 1 minute; checks it runs, agents are undertrained
python -m inventory_rl.run            # full run, about 12 minutes on a 2-core CPU
python -m inventory_rl.plots          # redraws results/rl_results.png
python -m inventory_rl.run --data D:/gold --material AB12-34567-00
                                      # real mode: fit demand to one part's real orders
pytest                                # 17 tests
```

## Real mode

`--data <folder>` reads `gld_mc_spareparts_orders` exported from the [data pipeline](https://github.com/Saminda44/spare-parts-ml-data-pipeline). It:
- keeps demand lines (returned lines are not demand) and totals them by week for one part (`--material`, or by default the part with the most demand weeks);
- fits how often the part is ordered, the typical size and the variability;
- scales the order menu, the (s, S) search grid and DQN's reward scaling to that part's size, so the same code works for a part selling 2 a week or 200.

Costs and lead time stay as settings: they are business decisions, not something to estimate from orders. Output goes to `real_results/`, which is git-ignored.

## Next steps

- **Multi-item:** many parts sharing a monthly budget and container capacity. This is
  where a single learned policy should beat per-item rules.
- **Demand from a forecast:** feed a forecast (for example, from an intermittent-demand
  model) into the state, instead of only the last 4 weeks of demand.
- **Stochastic lead times,** and a reward that prices service level directly.
- **More seeds:** report the spread across training seeds as well as test seeds.

## References

- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.
- Schulman, J. et al. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.
- Gijsbrechts, J., Boute, R., Van Mieghem, J., & Zhang, D. (2022). Can deep reinforcement learning improve inventory management? *M&SOM*.
