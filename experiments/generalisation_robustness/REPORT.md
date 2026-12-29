# Study 1: audit, framework and execution readiness

Updated 29 December 2026. Based on SimulatedData `fc786f1` and mainPipeline.ipynb from main `b15ca1e`.

**Status.** Everything needed to run the 18 experiments is built and tested. **No real-market result exists yet, and +13 has not been reproduced**, for two reasons:
Yahoo Finance is blocked where this was built (`CONNECT tunnel failed, response 403`, retried on 29 December), and gamma is unconfirmed.
All runs so far used *surrogate* prices to test the code.

## 1. Findings that affect the research

**F1. +13 cannot be judged without a static benchmark.** On the team's permuted *training* paths, a constant equal-weight
portfolio already earns 13.6 reward/year (SD 0.4 over 20 draws), and equal weight bought once and held earns 16.8. The +13 is a *validation* figure,
so this comparison does not settle it. The missing number is the equal-weight reward for 2022-2023, which `smoke` prints once real prices are available.

**F2. The synthetic paths reorder real history.** For each of the ten assets, all 100 paths contain the same overnight moves
and the same intraday moves in a different order. Every path therefore ends at the same price. Two consequences:
- Each asset's total 2016-2021 growth is identical in every path (AMD 0.66 log growth/year, MMM 0.03). An agent can score well by preferring
  past winners, without learning any timing. Log volume differs by company and could let the network recognise them.
- `permuted` draws a separate path per asset, which removes the correlation between assets. `joint` keeps it (mean 0.37 between daily returns).

This was inferred from the files. Chris should confirm the generator. The `agent_static_mean` benchmark tests the first point: it holds the agent's
average training allocation constant. If the agent does not beat it, there is no evidence of useful market timing (section 5).

**F3. Reward is not return.** The reward is log return divided by a volatility scale, then clipped to [-2, 2]. In Chris's saved Main.ipynb output,
epoch 19 shows training reward -3.6/year with a total return of **+384%**. The scale is also recomputed for each environment,
including from validation prices, so training and validation rewards are in different units. This framework measures the generalisation gap
in annualised net log growth and reports reward separately.

**F4. An exact reproduction of +13 is not possible.** Both notebooks leave the path-sampling generator unseeded, so "seed 0" fixes the networks and
exploration but not the training paths. Random streams also differ between CPU and GPU. The realistic target is a *similar* result.

**F5. The notebooks do not define the +13 run.** mainPipeline.ipynb defaults to real data, 96 epochs, batch 128, annealing 0.95 and 2 attention layers.
Its gamma is 0.95, while Main.ipynb passes 0.99 (and also defines an unused 0.9). Main.ipynb's saved output is a *real-data* run with a larger network, ending at -44 validation reward/year.

## 2. How the pipeline works

1. **Environment.** `Enviroment` downloads daily prices for ten stocks and the ^IRX rate, then splits them by date. Prices become daily percentage changes and
   volume becomes log volume. Both are standardised with training statistics. `TradingEnvXY` simulates the broker: $1m start, 1% quoted spread,
   0.02% commission, no trade when the change is below 2% of wealth, and orders executed one day after the decision.
2. **Training modes.** Each epoch builds one environment. `real` uses the historical path. `permuted` samples one of 100 paths independently for each asset.
   `joint` samples one file covering all assets. It is **not** a mixture of real and synthetic data. Validation always uses real prices.
3. **State, action, reward.** The state is the previous target weights and a 28-day window of 5 features for 10 assets. The action is ten non-negative
   weights that sum to one. The reward is described in F3.
4. **Learning loop.** At every step the agent acts, the transition enters a 10,000-item replay buffer (about 7 epochs), and one update runs on 64 samples.
   DDPG and TD3 explore by replacing the action, with probability epsilon, by a uniform random portfolio (Dirichlet with alpha 1). Epsilon starts at 1 and is
   multiplied by 0.9 after each epoch, down to 0.01. The end of the data is treated as truncation, so bootstrapping continues.
   Chris also added a term to the DDPG/TD3 actor loss (weight 0.1) that rewards different portfolios in different states.
5. **Validation.** One greedy episode after every epoch, with no exploration or learning. The windows use up the first days, so scoring runs from late March 2022.
6. **Existing checkpoints and metrics.** `experiments/checkpoints.py` saves and resumes agents, and `experiments/financial.py` with `execution.py` does broker accounting.
   They were written for Ablaye's Env2 setup and the earlier exploration method.

## 3. What was reused

| Component | Decision |
|---|---|
| `Enviroment`, `build_agent`, `build_sac_agent`, networks, replay buffer | used unchanged |
| `run_episode` | rewritten to record broker data; a test shows identical actions, rewards and weights for DDPG and SAC |
| `checkpoints.py` | module list and Git helper reused; save and resume replaced, see problem 2 below |
| `execution.py`, `financial.py` | not used: their sell-first funding rule changes broker behaviour relative to the notebook |
| EXP-009B CSV files | used to validate the gap and seed calculations |

## 4. Problems and solutions

| # | Problem | Solution |
|---|---|---|
| 1 | The notebook passes `exploration_eps`, which `AgentConfig` lacks: `TypeError` | Build the config without it, then set `agent.exploration_eps`, as Main.ipynb does. Never applied to SAC |
| 2 | The old `resume` does not restore epsilon and would silently reset it to 0.1 | New checkpoint format, including SAC and the path sampler. Resuming is exact |
| 3 | The notebook builds the 2024-2025 environment every epoch | A subclass builds only training and validation, and rejects any snapshot with rows from 2024 on |
| 4 | Assets are filtered on coverage over 2016-2025, which is look-ahead | Frozen ten-ticker universe, matching the synthetic data. **Needs team agreement** |
| 5 | The ticker list is today's S&P 500 from a changing web file: survivorship bias | List recorded in `config.py`. State this as a limitation |
| 6 | The notebook gives SAC gamma 0.99 and DDPG/TD3 0.95 | Two separate settings, `gamma` and `sac_gamma`, both UNRESOLVED. If they differ, the analysis warns that algorithm and gamma are confounded |
| 7 | First version of this framework: a crash between two file writes could leave the log and checkpoint out of step, a damaged save blocked resumption, and seed comparison checked only the number of epochs | Fixed: the log is stored inside the checkpoint, the previous save is kept as a fallback, and comparisons check everything in section 6 |
| 8 | The broker can briefly run slightly negative cash after costs | Not changed. The minimum cash weight is reported |
| 9 | 11 existing team tests fail on SimulatedData | The same test files pass on main, so the cause is Chris's changes to `TD3.py` and `ModelsAttention.py`. Team owners should update them. Not edited |

## 5. Design decisions to be able to defend

- **Generalisation gap.** Raw gap = training growth - validation growth. This mixes overfitting with a different market.
  The *excess* gap subtracts equal weight in each period first, so a fall shared by the whole market does not count as overfitting.
  Both periods use real prices and the greedy policy.
- **Turnover and cost** come from executed trades. Turnover is the notional bought plus sold, divided by wealth. Cost is the wealth lost at execution, and it is tested
  to equal commission plus spread. Proposed weights are saved separately, because the delay and the 2% rule make them differ from holdings.
- **Seeds.** Every seed is shown, with mean, SD, range and a 95% t-interval. With three seeds the interval is very wide. Seeds measure training
  variability, not uncertainty about future markets.
- **Market conditions.** Days are labelled by trailing 63-day trend and trailing 21-day volatility against the training median. Labels use only past data
  and were fixed before seeing any real result.
- **Transaction costs.** The frozen policy is replayed at spreads of 0, 0.1, 0.5, 1 and 2%. This measures sensitivity without retraining.
- **Execution frequency.** The frozen policy decides every day, but only every 5th or 21st order is executed, starting with the first. Decisions are identical at every
  frequency, because the policy sees its own previous decision and not its holdings. Only execution differs, at the same costs. Monthly execution has only about 21
  trading dates in validation, so its result depends partly on which days they are.
- **Asset selection or timing?** The advantage over equal weight splits exactly into two parts:
  *selection* = static mean allocation - equal weight, and *adaptation* = agent - static mean allocation. Adaptation is also shown before the extra trading cost, to separate
  "no timing skill" from "some skill that costs more than it earns". The static mean is the average of the frozen agent's daily decisions on the real **training** period only,
  and then stays fixed in validation.
- **Validation readings.** The final epoch is the main result, fixed in advance. The last-five mean and best epoch are diagnostics. The best epoch is optimistic, because it is a maximum of noisy values.

## 6. Protection against invalid comparisons

- A real study **refuses** surrogate prices, a snapshot changed since download, and prices that do not match the synthetic data.
- Training is **refused** while a setting it needs is UNRESOLVED. Settings are locked once a run exists.
- The other 17 runs start only after a person accepts the reference run and writes a reason.
- The combined analysis requires all 18 runs. It rejects differences in price data, synthetic data, number of interactions, epochs, configuration, training code or evaluation settings;
  unfinished or duplicate runs; a policy file that is not the trained one; and anything that reaches 2024.
- There is no command that evaluates 2024-2025.

## 7. Tests completed

- **40 automated tests** pass on pandas 3.1 and on pandas 2.2. They cover hand-calculated metrics, agreement with EXP-009B's published numbers, parity with the team's loop, repeatability and
  resumption for all three algorithms, damaged saves, cost reconciliation, execution frequency, the static mean, and every refusal in section 6.
- **Forced stop:** a DDPG training process was killed in the middle of epoch 2 and restarted. Its log and final weights were identical to an uninterrupted run.
- **Full rehearsal:** all 18 runs, one epoch each, went through the runner on surrogate data. The runner was killed during run 14 and restarted; it skipped the finished runs and completed the rest,
  and the combined analysis passed. The analysis was correctly refused while runs were missing. `evidence/` holds the logs.
- The download command was tested only with a simulated response, **not** with Yahoo itself. The Colab notebook has not been run in Colab.

## 8. Estimated runtime

Measured on one thread of a 2-core CPU, without a GPU. One 48-epoch run has 69,840 training interactions.

| | DDPG | TD3 | SAC |
|---|---|---|---|
| Training step | 28 ms | 34 ms | 43 ms |
| One 48-epoch run | 35-45 min | 43-50 min | 53-65 min |
| Six runs | 3.5-4.5 h | 4.3-5 h | 5.3-6.5 h |

**All 18 runs: about 13-16 hours in sequence**, plus about half an hour for evaluation. The reference run is one of the 18 and takes about 35-45 minutes.
The lower values come from the timing command, the higher ones from full epochs while the machine was also busy with other tests.

A GPU is unlikely to help much, because each step is a tiny network update plus a broker simulation. Use one device for the whole study. Run `timing` on your machine for its own estimate.

## 9. Outstanding questions

| # | Question | For | Blocks |
|---|---|---|---|
| 1 | Was gamma 0.95 or 0.99? | Chris | reference run |
| 2 | Should SAC use the same gamma? | team | SAC runs, and therefore `run-all` |
| 3 | Is +13 the final epoch, the best epoch or an average? | Chris | judging the reference run |
| 4 | CPU or GPU, and which commit? Is a log or validation curve available? | Chris | explaining a difference |
| 5 | Were learning rates 1e-4 / 1e-3, starting epsilon 1.0, window 28 and spread 1% used? | Chris | nothing: marked "assumed" |
| 6 | Is the frozen ten-ticker universe agreed? | team | nothing: marked "assumed" |
| 7 | How were the synthetic paths generated? | Chris | wording of F2 |

If the reference result differs from +13, check in this order: which reading of the curve is compared; gamma; path sampling; device. Decide in advance how many extra runs to allow, and report all of them.
