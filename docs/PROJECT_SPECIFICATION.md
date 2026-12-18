# CM52074 — Shared project specification

**Risk-aware dynamic portfolio optimisation using deep reinforcement learning**

Draft for group review · 14 December 2026 · Submission: 7 January 2027, 20:00 UK time

This document proposes a common problem and experimental protocol. Values marked proposed and the decisions below require group agreement; they are not an approved configuration. Preserve existing teammate implementations. Financial outcomes are simulations, not evidence of live profitability.

## Provisional individual branch protocol for EXP-003

These pilot choices apply only to the individual RL investigation. Group approval remains open.
Use the ten tickers beginning I through N in the [2015 Dow table](https://www.fool.com/investing/general/2015/05/18/the-30-dow-jones-stocks.aspx)
(IBM, INTC, JNJ, JPM, KO, MCD, MMM, MRK, MSFT, NKE). This retrospective rule
does not certify a survivorship-free universe. Use daily adjusted OHLC and vendor
volume from 2016-01-01 through 2025-12-31, chronological 60/20/20, causal
forward filling and training-only feature statistics and log reward scale.
Reserve the last split for future work. Keep the seven-day shared attention
input, previous pending target and unscaled softmax with inverse temperature 1.
Pending targets can differ from actual positions because of delay, drift,
thresholds and affordability. Hidden holdings may make the state partially
observable. Defer strategic cash and observation changes until after the pilot.

Use long-only fractional shares, no borrowing, one-step delay, 2% order threshold,
sales before proportional funding of eligible purchases including fees, no reserve,
commission 0.0002, quoted spread 0.01, zero fixed fees and zero cash interest.
Apply identical rules to comparators. See [EXP-003](../experiments/EXPERIMENTS.md)
for the individual pilot schedule. The earlier discussion below remains for group review.

### Provisional individual EXP-005 state variant (18 December 2026)

An optional holdings-aware state (`--state holdings`, `scripts/holdings.py`)
adds the broker's actual pre-decision risky weights to the window and pending
target. Cash is derived as one minus their sum and checked against the broker.
Both actor and critic receive each asset's actual weight and the broadcast
cash weight. The encoder, attention, pooling, action transformation, learning
equations and all EXP-003 settings are unchanged, and the original state
remains the default. This answers the proposed observation above ("actual
risky-asset and cash weights, and pending action") for the individual branch
only. It is not a group decision. Chris's shared model and buffer files are
subclassed, not modified. Original checkpoints load unchanged. EXP-005 runs
use CPU, because the CUDA exploration stream differs from the CPU stream for
the same seed.

**Outcome (accepted 18 December 2026).** Holdings gave no consistent
improvement in critic discrimination, turnover or net validation wealth over
three seeds ([EXP-005](../experiments/results/EXP-005/README.md)). The variant
stays optional; the reference configuration keeps the original state. The
EXP-003 CUDA seed-0 runs are a cross-device reference, not seed-equivalent
baselines; EXP-005 runs A and C are the CPU references. Next priorities and
the preserved reference configuration are in the
[continuation section](../experiments/EXPERIMENTS.md#continuation--starting-point-for-19-december-2026).

## Research objective

Investigate whether continuous-control reinforcement learning can learn useful portfolio allocations after trading costs, whether TD3's mechanisms improve learning stability and sample efficiency relative to DDPG, and how performance changes out of sample. An explicit risk-sensitive objective or constraint is needed to assess risk-aware learning; log returns or generalisation alone do not establish it.

## Proposed decision process

The historical simulator may be modelled as an MDP, although real markets and the agent's restricted observations are partially observable.

- **State:** market time and relevant history, broker holdings, cash, wealth, pending actions and other information affecting transitions. Future prices are not policy inputs. Add a running wealth peak or other statistic if required by the risk objective.
- **Observation:** a causal window of OHLC changes and transformed volume, actual risky-asset and cash weights, and pending action when delayed execution is retained. Seven trading observations are proposed. Specify ordering and shapes; do not substitute a fictitious previous target for holdings.
- **Action:** proposed long-only, unleveraged risky targets `a_i >= 0`, `sum(a_i) <= 1`, with residual cash `1 - sum(a_i)`. An actor could output N risky weights plus cash via softmax and pass only risky weights to the environment. A fully invested alternative requires `sum(a_i) = 1`. **Cash availability remains open.** Actual holdings can differ from targets due to price changes, delayed or skipped trades and costs.
- **Transition:** observe only available information, submit targets, process queued orders, trade at bid/ask with costs, accrue financing, process market events and value the portfolio. Historical prices are exogenous under a price-taker assumption. Verify observation, execution and valuation timestamps using synthetic prices.
- **Reward:** proposed raw net log return `log(V_next / V_now)` for positive broker net liquidation value `V`, including spread, commission and financing once. Define failure behaviour for nonpositive wealth. If learning rewards are scaled or clipped, fit scaling on training data only, freeze it across splits and retain raw financial returns for evaluation.
- **Initial state:** Chris proposed randomised feasible *actual* training portfolios, supported by Ablaye. Seeded Dirichlet draws are a candidate if cash is allowed, with initial trade costs specified. An all-cash fixed evaluation start is proposed. Both remain open; broker holdings, observation and action queue must agree. Randomising initial dates is a separate option.
- **Objective and horizon:** maximise expected discounted reward; `gamma=0.99` is a candidate, while the existing agents use `1`. Insolvency is a candidate terminal condition; data exhaustion or an imposed limit may be truncation under a continuing objective. Bootstrap on truncation only with a valid continuation observation inside the permitted split. Otherwise omit unsupported targets or explicitly define a finite-horizon task, potentially with time remaining in the observation. Never bootstrap through a reset or into held-out data.

## Data and preprocessing

Freeze a daily OHLCV snapshot and rate series, recording source, acquisition date, asset order, calendar, timezone, adjustment/dividend/split treatment and data hash. Ten fixed assets selected using information available at the training start are proposed; tickers and selection date are open. If point-in-time membership cannot be established, document selection and survivorship limitations.

Candidate chronological periods are **not yet agreed or confirmed untouched**:

| Split | Proposed dates | Purpose |
|---|---|---|
| Training | 2016-01-01–2021-12-31 | Fit models and preprocessing |
| Validation | 2022-01-01–2023-12-31 | Select settings and checkpoints |
| Final test | 2024-01-01–2024-12-31 | Frozen evaluation only if prior exposure is ruled out; otherwise choose another untouched period |

Select assets and assess coverage without future information. Define missing, stale and zero-volume handling; do not backward-fill from future values. Compute OHLC changes causally. Chris suggested shared feature-wise statistics rather than per-column normalisation; `log1p(volume)` and pooled per-feature training-only statistics are candidates, while unstandardised price changes are another option. Freeze transformations for later splits. Earlier observations may warm up a later window, but optimisation, scored returns and delayed targets must not cross split boundaries. Pin Python, `tradingenv`, provider settings and dependencies, and respect data-provider terms.

## Environment and verified findings

Chris's shared module is `enviroment/enviroment.py` (existing spelling). At fetched `origin/main` commit `5bec30d`, it provides `Enviroment.build(raw=...)`, `train_env`, `test_env` and `get_envs()`. A validation environment and common holdings/order/termination adapter are proposed, not currently supplied. The original notebooks remain historical references.

| Setting | Current module | Proposed primary configuration |
|---|---|---|
| Data / split | Current S&P 500 list; rolling year; last two completed months as test | Fixed snapshot and training/validation/test periods |
| Starting wealth | $1,000,000 | Same; initial portfolio and trade costs open |
| Window / calendar | 7 observations / NYSE | Same initially, subject to validation |
| Long / short bounds | 1 / 0 per asset | Long-only, aggregate risky target at most 1 if cash is allowed |
| Spread / proportional fee | 0.01 / 0.0002 | Initial cost scenario; also test cost sensitivity |
| Fixed fee / markup / margin | 0 / 0.005 / 0.02 | Same initially; verify financing and trade threshold |
| Execution | `latency=0`, `steps_delay=1` | Retain provisionally; test timing |
| Feature clipping | 5 | Agree after checking transforms |
| Reward | `logret` with library scaling and clipping | Raw net log return preferred; training-only fixed scale if needed |

**Verified by static source inspection, not a runtime test:** feature statistics use all input rows before the split; backward filling and full-period coverage selection can use future information. Volume is logged and infinities later replaced with zero. `^IRX` is downloaded, but `self.rate` remains `None` when passed to the simulator. Feature `.xs` statistics are computed before flattening: the earlier warning about flattening first is outdated. Only train/test splits exist; requirements are unpinned. The usage notebook samples the raw box, which need not satisfy the proposed aggregate budget.

The checksum-verified `tradingenv 0.1.3` wheel specifies per-asset box bounds without a sum constraint; risky-asset targets leave residual cash. Reset starts the broker with cash; one-step delay queues a zero action initially. Its `logret` divides net log return by a price-derived scale and clips by default; separately constructed environments calculate separate scales. It returns one `done` flag for multiple end conditions. Synthetic execution and accounting traces are still needed. Do not reconstruct wealth from cumulative scaled/clipped reward; use broker values.

## Research questions and hypotheses

1. **DDPG baseline:** can a corrected agent outperform a feasible untrained or random policy out of sample? Simple financial baselines may still do better.
2. **TD3:** do twin critics, delayed updates and target smoothing improve learning stability compared with corrected DDPG? Better financial performance is not guaranteed.
3. **Ablations:** what are the conditional contributions of delay and smoothing with twin critics, and do they interact?
4. **Risk:** does a separately specified risk-sensitive method reduce drawdown or downside risk, and what return or turnover trade-off follows? Method and owner remain open.
5. **Generalisation:** how do frozen policies perform in later periods and different cost scenarios?
6. **Exploration and sample efficiency:** do exploration schedules or update-to-data ratios improve validation performance per interaction after accounting for computation and costs?

These are proposed questions, not results. Fix hypotheses and selection criteria before the relevant main comparisons.

## Algorithms and TD3 preparation

DDPG uses a deterministic actor and one critic. `TD3/TD3_1.ipynb` (zero-based cells 6, 9 and 13) adds two critics and takes their minimum, but updates the actor and targets every critic step and has no target smoothing. Its `scores.std()` spans the batch, and stored `done` flags are not used in its target.

For an agreed bootstrap mask `m`, TD3's target is `y = r + gamma * m * min(Q1_target(s_next, a_next), Q2_target(s_next, a_next))`. Both critics regress against the same detached target; the actor maximises critic 1. Every `d` critic updates, update the actor and all targets using `target = (1 - tau) * target + tau * source`. Smoothing perturbs the target action; behaviour exploration is separate. Clipped noise in logits followed by the agreed softmax is a candidate that preserves simplex constraints. Weight-space noise followed by simplex projection is an alternative; compare induced weight changes and boundary behaviour. With an explicit cash coordinate, include it in the simplex and pass only risky weights to the broker.

Before implementation, agree action geometry, per-state score transformation, holdings and pending-action representation, replay snapshot contents, valid continuation masks, update cadence and noise. Tests should cover feasible actions and cash, batch independence, replay consistency, twin-critic targets, terminal transitions and valid truncations, actor frequency and exact target updates. Separately trace execution and accounting with synthetic prices. Mathematical review and synthetic test design can proceed before group decisions; integration and definitive training depend on them. Discuss the mathematics and design with Ablaye before implementing the complete assessed algorithm.

## Experimental methodology and evaluation

The proposed controlled TD3 comparison is:

| Variant | Critics | Delayed actor and targets | Target smoothing |
|---|---:|---:|---:|
| Corrected DDPG | 1 | No | No |
| Twin-critic baseline | 2 | No | No |
| Twin + delay | 2 | Yes | No |
| Twin + smoothing | 2 | No | Yes |
| Full adapted TD3 | 2 | Yes | Yes |

Hold data, feasible actions, architecture per critic, reward, exploration, replay, seeds, interaction and tuning budgets constant. Report critic and actor updates, runtime and hardware because twin critics cost more. Proposed seeds are 11, 22 and 33, with 44 and 55 if feasible; seed Python, NumPy, PyTorch and the environment, and record nondeterminism. A 1,000-interaction smoke test and 20,000-interaction pilot are candidates only. Fix final budgets after timing the pilot and before main comparisons. Record hyperparameters, including gamma, tau, learning rates, batch size, replay capacity, warm-up and noise. Compare constant and decaying exploration noise at matched budgets; treat update-to-data ratio as a separate compute-sensitive study. Replayed historical paths and multiple seeds do not create independent market histories.

Evaluate against feasible random, equal-weight buy-and-hold, periodic equal-weight rebalancing and, if permitted, all-cash baselines. Use the same initial conditions, timing and costs; buy-and-hold trades once and periodic rebalancing follows a declared schedule. Historical mean-variance or minimum-variance portfolios are optional, using training-only or causal estimates. Report actual net wealth and cumulative return, annualised return and volatility under a stated convention, Sharpe and Sortino with defined risk-free and zero-denominator handling, maximum drawdown, realised turnover, spread/commission/financing costs, and learning curves against interactions and updates. Show per-seed outcomes and variability; avoid unsupported significance claims. A validation-only checkpoint criterion such as net Sharpe is proposed but not agreed. Freeze decisions before final testing; later changes are exploratory. Record unsuccessful as well as favourable runs in `experiments/EXPERIMENTS.md`.

For consistent comparisons, the evaluation team has requested common outputs. The proposed shared record includes decision and execution times, target and actual weights, pending orders, cash, net liquidation value, raw return, learning reward, turnover, costs and end reason, together with asset order, run configuration and data/code versions. Agree the exact format and provide a synthetic example before full training.

For robustness, distinguish evaluation of frozen policies under altered costs from retraining. Proposed spread sensitivities are 0.001, 0.005, 0.01 and 0.02; agree feasible scenarios and market regimes before inspecting results.

## Responsibilities and decisions for group agreement

Chris maintains the shared modular environment and DDPG work; Ablaye owns Area 3 TD3 investigation. The draft discussions associate Aya with robustness/generalisation and multi-seed, ablation and predeclared-hypothesis proposals; confirm this and owners of the environment interface, explicit risk method and evaluation. A group member volunteered for benchmark evaluation, but their name is unconfirmed. Coordinate changes and preserve teammate contributions. Optional SAC, PPO, CrossQ/REDQ-inspired methods and Chris's VAE augmentation idea depend on time and group agreement. If synthetic trajectories are explored, fit the generator on training data only, check temporal and cross-asset plausibility, and evaluate on unchanged real validation/test data.

The proposed schedule is to agree the interface and run environment checks first, complete core training and validation next, then freeze selections for robustness and final evaluation, leaving time for the report, presentation, demonstration and reproducibility checks. The official deadline is 7 January; the earlier draft proposed an internal deadline of 6 January. Verify the precise submission requirements against the official coursework specification.

1. Continuing versus finite-horizon objective, gamma, data-end handling and valid bootstrap observations.
2. Cash availability, aggregate constraints, training/evaluation initial portfolios and initial trade costs.
3. Asset universe and selection date, snapshot, adjustment policy, splits and final-test exposure.
4. Feature processing, missing data, rate, reward scaling, trading costs, delayed execution and synthetic verification ownership.
5. Shared observation/action/output interface, metrics, seeds, budgets and checkpoint selection.
6. Explicit risk-sensitive method, owners, minimum ablations and optional work.

## References

- Fujimoto, van Hoof and Meger (2018), [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html).
- [OpenAI Spinning Up: DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html).
- Wang and Carreira-Perpiñán (2013), [Projection onto the probability simplex](https://arxiv.org/abs/1309.1541).
- [tradingenv 0.1.3](https://pypi.org/project/tradingenv/0.1.3/); wheel SHA-256 `c8a5d4ede0686039026233b7e8af2570de605f83875a93ee8693580b329f6df8`.
