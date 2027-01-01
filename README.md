# Learning to manage a stock portfolio with reinforcement learning

Group project for CM52074 Reinforcement Learning, University of Bath.
Deadline: Thursday 7 January 2027, 20:00.

## In one minute

We train agents to share money between ten stocks, once per trading day, while paying
realistic trading costs.

- **Question:** can an agent learn to do better than simply holding all ten stocks equally?
- **Answer so far:** not on real prices. No agent has shown useful trading skill once costs are paid.
- **Why we trust that answer:** the same kind of agents do learn on simple, made-up markets
  with a clear signal. So the code can learn. Real prices are much harder.

## The problem

Every day the agent sees recent prices and chooses how much of its money to put in each stock.
Three things make this hard:

1. **Trading costs money.** An agent that changes its mind every day loses almost everything.
2. **Orders are delayed.** A choice made today is carried out at the next market close, so it
   is hard to tell which choice caused which result.
3. **Prices are noisy.** There may be little that can be predicted from past prices alone.

## How it works

| Part | What we use |
|---|---|
| What the agent sees | The last 7 days of prices and volume, its planned portfolio and, in some versions, what it really holds |
| What it decides | The share of its money in each of 10 stocks (no borrowing, no betting on falls) |
| Its reward | The daily change in wealth after costs |
| Costs | 1% gap between buying and selling price, plus a 0.02% fee |
| Small trades | Skipped if below 2% of total wealth |
| Training period | 2016 to 2021 |
| Validation period | 2022 to 2023 |
| Test period | 2024 to 2025, kept unused in the Area 3 study |

These are the settings of the Area 3 study. The group notebooks use other stocks, a 28-day
window and slightly different broker rules, so **their numbers must not be compared directly
with the ones below**.

### The agents

| Agent | Idea in one line |
|---|---|
| **DDPG** | One network picks the portfolio, another (the *critic*) scores it |
| **TD3** | DDPG with two critics and slower, smoother updates, to avoid over-optimistic scores |
| **SAC** | Picks portfolios with some randomness, and is rewarded for staying open to options |
| **PPO** | Learns from what actually happened, in small careful steps |

## Main results (Area 3)

Results on the 2022 to 2023 validation period, averaged over three runs. *Log wealth* is the
score used in the reports: 0 means no gain or loss, and higher is better.

| Strategy | Log wealth | Roughly |
|---|---:|---:|
| **Equal shares, rebalanced** | **+0.088** | **+9%** |
| Equal shares, never touched | +0.079 | +8% |
| Random portfolios | -2.35 | -90% |
| DDPG, 5,000 steps | -2.48 | -92% |
| TD3 (logit version), 5,000 steps | -2.61 | -93% |
| SAC, 5,000 steps | -2.61 | -93% |
| DDPG, 20,000 steps | -1.63 | -80% |
| SAC, 20,000 steps | -2.50 | -92% |
| TD3 (logit version), 20,000 steps | +0.12 | +13% (see note) |

**Note:** TD3's gain is not skill. Each run put nearly all its money in one stock and kept it
there, and the stock was different each time.

PPO was not run on real prices, because it did not learn even the easiest made-up market.

### What we learned

1. **Agents trade far too much.** Costs are the main way they lose money.
2. **Punishing trading is not a cure.** The agents stop trading, but they freeze on one stock or
   stay at equal shares. They do not learn *when* to trade.
3. **The critic is the weak point.** On real prices it does not reliably tell good portfolios
   from bad ones, so the agent gets poor guidance.
4. **The agents can learn when there is a clear signal.** With 20,000 steps, SAC solved three
   levels of made-up markets in all three runs.

The full story, one experiment at a time, is in [experiments/AREA3.md](experiments/AREA3.md).

## Limits

- All results come from one market history, and the validation period was used many times.
- Each setting was run three times at most, which is few.
- The ten stocks were chosen looking back, so failed companies are missing.
- We never tested whether these prices can be predicted at all. If they cannot, no agent would
  succeed.
- There is no final test result yet. The group still has to agree on how to run it.

## Who worked on what

| Person | Area | Branch |
|---|---|---|
| Chris Pitcher | Market environment, neural networks, first agents, made-up price paths, main notebook | `main`, `SimulatedData` |
| Ablaye Dia | Area 3: DDPG, TD3, SAC and PPO experiments (EXP-001 to EXP-011) | `ablaye/rl-investigation`, `ablaye/exp011` |
| Arvin | Checks of the environment, costs and missing prices | `arvin/area1-diagnostics` |
| Aya | Tests of how well agents cope with new data | `aya/generalisation-robustness` |
| vkumarma | EXP-012: limiting portfolio risk | `exp-012-volatility-overlay` |

## Find your way around

| Folder | What is inside |
|---|---|
| [`scripts/`](scripts) | The agents, neural networks and market environment |
| [`experiments/`](experiments) | Code that runs each experiment |
| [`experiments/results/`](experiments/results) | One folder per experiment, with its report, tables and figures |
| [`tests/`](tests) | Automatic checks of the code |
| [`docs/`](docs) | The draft project specification |
| [`DDPG/`](DDPG), [`TD3/`](TD3) | The first notebooks, kept for reference |

**Where to start reading:**
1. [AREA3.md](experiments/AREA3.md): the short, simple summary.
2. The README in any [results folder](experiments/results): the full report of one experiment.
3. [EXPERIMENTS.md](experiments/EXPERIMENTS.md): the detailed plans and records.

## Run it

You need Python 3.12. From the main folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac or Linux

pip install -r tests/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q tests
```

The full test suite has 268 tests and can take about 17 minutes. To skip the slow ones:

```bash
python -m pytest -q -m "not slow" tests
```

To repeat an experiment, follow the `REPRODUCE.md` or `METHODS.md` file in its results folder.
The price data and trained agents are not stored in this repository.

## Simple glossary

| Word | Meaning |
|---|---|
| **Actor** | The network that chooses the portfolio |
| **Critic** | The network that predicts how good a choice is |
| **Step** | One decision, which is one trading day |
| **Seed** | The starting number for randomness. Several seeds show whether a result is luck |
| **Turnover** | How much is bought and sold. 1 means trading the whole portfolio's value once |
| **Equal shares** | The same amount of money in each stock. Our main benchmark |
| **Validation** | A later period used to check agents on days they did not train on |
