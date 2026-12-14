# CM52074 — Shared MDP and Experimental Protocol

**Risk-Aware Dynamic Portfolio Optimisation Using Deep Reinforcement Learning**  
Version 0.1 | 14 December 2026 | Status: **DRAFT FOR GROUP REVIEW — not an approved experimental configuration**  
Submission: 7 January 2027, 20:00 UK time.  
Suggested repository location: `docs/PROJECT_SPECIFICATION.md`.

## 1. Purpose, scope and decision status

Investigate whether function-approximated continuous-control RL can learn useful, stable portfolio allocation policies under realistic trading costs and whether algorithmic refinements and risk-sensitive objectives improve out-of-sample performance. Financial outcomes are simulated, not evidence of live profitability. The group should prioritise a valid environment, self-implemented DDPG and full adapted TD3, meaningful financial baselines, controlled experiments and critical analysis. SAC, PPO, CrossQ/REDQ-inspired variants and VAE augmentation are optional investigations, not required deliverables. Preserve the core environment for main comparisons; vary conditions only in labelled sensitivity experiments. Do not rewrite the research history to imply hypotheses were specified before results when they were not.

Status vocabulary: **Observed** = present in code or supplied audit; **Supported** = expressed support in group discussions, not necessarily unanimous approval; **Proposed** = recommendation requiring group review; **Open** = unresolved; **Verified** = evidence from a specified source or test (distinguish static/source verification from runtime verification). No configuration is frozen until owners approve it and record a version.

## 2. Formal problem definition

Model the historical simulator as an MDP `(S,A,P,R,h)` with a continuing-task interpretation for learning, subject to the bootstrap caveat below. Real markets and the policy's restricted observations may be partially observable.

- **S — underlying state:** historical index and event time, market data/history required by the simulator, broker positions, cash, wealth, pending order/action queue, and other internal variables affecting execution (e.g. interest accrual). Add a running wealth peak or other sufficient risk statistic only if the chosen risk objective requires it. The full market path is simulator information, not a permitted policy input.
- **O — policy observation:** causal W-day OHLC fractional changes and transformed volume, realised risky-asset weights and cash weight, plus pending target action if the execution delay is retained. Include other portfolio information only as justified (wealth for absolute costs/constraints, risk state for path-dependent reward). Specify feature/asset order and shapes. Never replace actual holdings with a fictitious previous target at reset. A seven-day observation window is a starting proposal, not proof of Markov sufficiency.
- **A(s) — target allocation:** proposed long-only and unleveraged risky targets `a_i >= 0`, `sum_i a_i <= 1`, with residual cash `a_cash = 1 - sum_i a_i`. Policy may output N+1 simplex weights (including cash); the adapter passes only N risky weights to TradingEnvXY. If the group chooses fully invested targets instead, require `sum_i a_i = 1` and revise all agents and baselines consistently. Broker-realised weights can depart from target constraints because of fees, delayed execution and skipped trades; define monitoring and treatment of violations. The library's box bounds alone do not enforce the aggregate budget. Random policies must sample the same feasible set, not raw independent box coordinates.
- **P — transition:** at decision time observe only available information, submit targets, process pending orders in simulator order, execute at available bid/ask with fees and thresholds, accrue interest as configured, process market events, mark portfolio to market and advance the observation. Historical market events are exogenous under the price-taker assumption; actions affect positions, wealth, costs and pending orders. Conditional on fixed data and full simulator state, transitions may be deterministic. Validate exact time ordering with synthetic accounting traces; do not assume a one-step delay proves causality.
- **R — baseline reward:** proposed raw net log return `r_t = ln(V_next/V_now)` with positive net wealth V from broker valuations, including actual spread, commission and financing once. Explicitly define failure reward if wealth becomes nonpositive; no logarithm of nonpositive wealth. If scaled/clipped learning rewards are retained, declare scale and clipping, estimate scale from training only and freeze it across splits/agents. Record both raw financial returns and learning rewards. Do not reconstruct wealth from scaled/clipped cumulative reward. Log returns already penalise some risk through compounding but do not explicitly enforce drawdown or tail-risk constraints.
- **h — initial distribution:** Chris proposed randomised *actual* feasible portfolios for training, supported by Ablaye; use seeded draws, e.g. uniform Dirichlet over risky assets plus cash if allowed, with starting wealth $1m and a declared initialisation cost rule. Execute/initialise holdings in the broker consistently; ensure first observation and pending queue match. For evaluation use one fixed initial portfolio (proposed all cash), starting date, wealth and order state across policies. A fixed-versus-random training-start ablation is optional. Randomised initial dates are a separate optional refinement, not the same as randomising holdings.
- **Horizon:** insolvency or a genuine absorbing condition is termination; dataset exhaustion or an imposed training limit is truncation under the proposed continuing objective. Use `terminated` and `truncated` separately in a common adapter. Bootstrap on truncation only if a valid continuation observation/target can be constructed without crossing held-out boundaries; otherwise exclude the unsupported target or define a finite-horizon task explicitly. Never bootstrap through an artificial reset or into validation/test during training. A finite-horizon alternative would require explicit end semantics and potentially time-to-go as an observation. Test the adapter against the package's single `done` flag.
- **Objective:** proposed maximise `E[sum_t gamma^t r_t]` for baseline learning, gamma=0.99 as a starting hypothesis (existing notebooks use 1). Agree gamma for all comparable variants. Evaluate undiscounted financial performance separately. A risk-aware extension must specify its risk criterion, e.g. downside penalty, drawdown constraint or risk-sensitive critic objective; choose one with Area 4. Generalisation alone does not establish risk awareness.

## 3. Data and primary environment configuration

The values below distinguish existing defaults from a candidate experiment protocol. **All proposed dates and hyperparameters require group approval.**

| Item | Current modular defaults / source evidence | Proposed primary protocol |
|---|---|---|
| Data | Yahoo Finance OHLCV and ^IRX; rolling `1y` | Daily, fixed start/end and immutable snapshot, no dynamic dates |
| Universe | First 10 rows of current S&P 500 constituents CSV | 10 fixed assets selected using information available at training start; exact ordered tickers and selection rationale to be approved |
| Training | Earlier part of rolling year | 2016-01-01 to 2021-12-31 inclusive |
| Validation | No separate split | 2022-01-01 to 2023-12-31 inclusive |
| Final test | Previous 2 completed months | 2024-01-01 to 2024-12-31 inclusive, only if not previously used for tuning; otherwise identify and lock an untouched chronological block |
| Price adjustment | yfinance defaults not pinned | Explicit adjustment/dividend/split policy; same prices and interpretation for every baseline |
| Window | 7 | 7 trading days initially |
| Starting wealth | $1,000,000 | Same |
| Long/short | 1.0 / -0.0 per coordinate | Long-only, aggregate risky target <=1 if cash allowed |
| Spread | 0.01 | Retain 0.01 as a proposed primary scenario (stressful, not claimed realistic for every stock); optional lower-cost sensitivity |
| Proportional fee | 0.0002 | Same proposed |
| Fixed commission | 0 | Same proposed |
| Markup | 0.005 | Same proposed; verify rate and units |
| Trade threshold/margin | 0.02 | Same proposed; verify exact broker meaning |
| Execution | latency=0, steps_delay=1, NYSE | Retain pending runtime validation |
| Feature clipping | 5 | Agree after feature transform checks |
| Reward | `logret`, package default scaling/clipping | Raw net log return preferred; fixed training-only scale if needed |
| Discount | Previous agents gamma=1 | 0.99 proposed for continuing task |

The candidate dates intentionally avoid the most recent rolling-year experiments as far as can be inferred; nobody has confirmed that 2024 is untouched. If adequate historical universe data cannot be obtained, use a fixed explicitly documented universe and acknowledge survivorship/selection limitations; do not claim a point-in-time S&P 500 backtest. Check history availability and runtime with a short development subset. Obtain group approval before freezing dates, tickers or data licence/sharing approach. Keep the final test inaccessible to hyperparameter selection. Existing repeatedly viewed test data is development/validation evidence, not a fresh holdout.

### Causal preprocessing and data provenance

1. Freeze asset identifiers, source versions, date boundaries, calendar, frequency, timezone, corporate-action treatment and download options. Validate all required fields, asset order, timestamps, duplicates and missing observations; record acquisition time and hashes. Respect data-provider terms; do not commit restricted raw data or secrets.
2. Select/assess coverage using training information only or a predeclared investability rule. No backward fill. Define causal handling of missing/stale data, nontradable assets and zero-volume observations. Avoid silently converting invalid prices to zero. Document rate alignment and as-of availability.
3. Compute OHLC fractional changes causally; use `log1p(volume)` for nonnegative volume or a justified log alternative. Chris suggested feature-wide constants rather than column-wise normalisation. Proposed: fit pooled per-feature mean/std on training only if needed; fractional price changes may be used without standardisation. Freeze feature statistics and apply identical transforms to validation/test. Alternative features are optional controlled comparisons.
4. Maintain observation lookback across split boundaries only using earlier available data. Earlier context may initialise validation/test observations, but scored returns and policy updates must remain in their respective split. Verify that delayed executions/reward targets do not cross split boundaries.
5. Use `build(raw=...)` or an agreed snapshot loader; fixed explicit split parameters replace `Timestamp.today()`. Add validation environment. Pin dependencies (including tradingenv 0.1.3 if retained), Python version and package settings. Validate and record the actual installed versions.

## 4. Shared interface and verification gates

Use Chris's `enviroment/enviroment.py` module (existing spelling) and `Enviroment` import. Preserve teammate notebooks as historical references. Coordinate changes to the common module with Chris and the environment owner rather than copying it into each agent. `build()` / `train_env` / `test_env` are the current interface; proposed extension includes `validation_env`, explicit data config, and an adapter returning consistent observation, holdings, pending action, reward and termination metadata. Names and signatures must be agreed, not presumed to exist.

Before definitive training, require: (a) import/synthetic smoke test and feature order; (b) no future-dependent preprocessing or reward scaling; (c) same-state action independent of replay batch neighbours; (d) feasible action dimensions, cash and budget; (e) synthetic no-trade and delayed trade traces with timestamps, actual holdings, cash, fees and NLV; (f) correct reset/seed/initial portfolio; (g) genuine termination vs data exhaustion; (h) pinned dependencies and fixed snapshot; (i) matching baseline outputs. The current source flattens feature columns before a level-based `.xs()` call; test/fix as needed. Do not describe any gate as passed until demonstrated. The attached wheel audit is source verification, not runtime proof.

## 5. Research questions and hypotheses (proposed, before main experiments)

| ID | Question | Testable hypothesis / caveat |
|---|---|---|
| RQ1 | Does DDPG learn a useful policy? | Improves validation performance over untrained/random feasible agent; financial benchmarks may still outperform it. |
| RQ2 | Does full TD3 improve on corrected DDPG? | Twin critics, delayed updates and smoothing reduce instability and critic errors; improved financial performance is not guaranteed. |
| RQ3 | Which mechanisms matter? | Controlled ablations reveal conditional contributions; interactions may exist. |
| RQ4 | Does the selected explicit risk mechanism improve risk outcomes? | Lower drawdown/downside exposure, possibly lower net returns. Area 4 to specify method and hypothesis. |
| RQ5 | How robust are policies? | Unseen periods and higher costs may degrade performance; lower-turnover strategies may be less sensitive. |
| RQ6 | Does additional exploration or sample-efficient learning help? | A justified refinement may improve validation performance per interaction; repeated historical replay is not new independent data. Optional: actual random initial portfolios, learned exploration, high update-to-data ratios, synthetic data augmentation. |

## 6. Experimental contract

- Core: corrected DDPG, full adapted TD3 and financial baselines. Preserve existing twin-critic DDPG variant as an intermediate baseline. Compare shared architecture capacity per critic, data, feasible action set, reward, exploration schedule, replay settings, seeds and interaction budgets. Algorithm-specific changes must be recorded; do not force stochastic policies into a deterministic architecture. Optional SAC/PPO/CrossQ/REDQ require an agreed scope and valid action-distribution treatment. VAE-generated trajectories, if pursued by Chris, must be fitted on training data only, validated for plausible temporal/cross-asset structure and compared on unchanged real validation/test data (simple bootstrap comparator if feasible).
- **TD3 variants:** corrected DDPG (one critic); twin critics only; twin + delay; twin + smoothing; full TD3 (twin + delay + smoothing). Optional full TD3 without twin critics if budget permits. Compare full TD3 against the twin-based ablations to isolate delay/smoothing conditional on twin critics. Use actor update against critic 1, target min of two critics, target update cadence tied to delayed actor updates (initial d=2), and feasible target perturbations. Logit-space clipped Gaussian noise is a proposed adaptation; compare projection if justified. Test noise feasibility and weight-space magnitudes. Separate target smoothing from action exploration.
- **Training:** proposed seed list [11, 22, 33], extend to [44, 55] if feasible; seed Python/NumPy/PyTorch/environment and log nondeterminism. Proposed smoke budget 1,000 interactions, main pilot 20,000 interactions per seed/config, final common budget after timing pilot and before main comparisons. Match environment steps and report actual gradient/actor updates, compute time, hardware and unique historical dates. Use comparable tuning budgets; log hyperparameters (gamma, tau, learning rates, batch size, replay capacity, warmup, exploration schedule, noise, update-to-data ratio). Use validation-only checkpoint selection by predeclared criterion (proposed net Sharpe with return/drawdown secondary). No final test feedback into tuning.
- **Benchmarks:** feasible seeded random allocation, equal-weight buy-and-hold, periodic equal-weight rebalancing, and all-cash if cash is allowed. Optional historical mean-variance/minimum-variance with training-only or causal estimates. Same initial wealth, price events, cost assumptions, horizon and execution rules. Equal-weight buy-and-hold trades once; rebalancing trades on predeclared schedule. Clearly label any infeasible comparison.
- **Risk experiments:** Area 4 chooses an explicit risk-sensitive mechanism; compare against its unmodified base algorithm under otherwise equal conditions. Evaluate all agents using common unmodified financial metrics even if learning rewards differ. Do not equate higher reward or generalisation with risk sensitivity.
- **Robustness:** Area 6 evaluates frozen agents on unseen periods/regimes and separate cost scenarios. Proposed spread grid 0.001, 0.005, 0.01, 0.02 (values subject to feasibility); distinguish frozen-policy sensitivity from retraining under altered costs. Define market regimes before results. Larger universe and retraining are optional and require matching architecture/action dimensions or a documented transfer design. Use multiple seeds to quantify training variability, not independent market samples.
- **Metrics:** actual net wealth and cumulative simple return, annualised return/volatility using a declared daily convention (252 trading days), Sharpe/Sortino using consistent excess-return/risk-free conventions and undefined-denominator handling, maximum drawdown, realised turnover (define numerator/denominator and cash treatment), spread/commission/financing costs separately, learning curves versus interactions, gradient updates and wall time. For primary results report per-seed values and mean/sample SD across at least 3 runs if feasible. Do not treat overlapping episodes or seeds as independent market observations. No unsupported statistical significance claims.
- **Final test:** run predeclared selected models/configurations after validation and implementation freeze. Document any post-test changes as exploratory and do not claim an untouched confirmation after tuning on results. Record failures, not only favourable outcomes.

## 7. Output and logging contract

Proposed shared CSV/Parquet per-step fields: `run_id, algorithm, variant, seed, split, episode, step, decision_timestamp, execution_timestamp, valuation_timestamp, asset_order_id, target_weights, executed_weights_or_trades, actual_weights, pending_weights, cash_weight, net_liquidation_value, raw_log_return, learning_reward, spread_cost, commission, financing_cost, turnover, terminated, truncated, termination_reason`. Vectors may be separate long-format tables keyed by run/step/asset; define units, missing values and sign convention. Use actual broker records, not inferred wealth. Provide a synthetic sample before full training for Area 5 and Area 6. Include config/data/code identifiers in per-run metadata. Log checkpoint and evaluation dates; distinguish exploratory results from final results.

Suggested repository paths (proposed; preserve existing layout and coordinate additions):

```text
docs/PROJECT_SPECIFICATION.md
research/DECISION_LOG.md
research/individual/<member>.md
experiments/README.md
experiments/manifests/<run_id>.json
results/                  # small summaries only; larger outputs via agreed storage
```

Every meaningful decision: date, owner, question, alternatives, evidence/reference, decision/status, justification, implications, reviewers. Every experiment: run ID, hypothesis, author, commit SHA, environment/config version, dataset snapshot hash, split dates, seeds, budget, commands, metrics, plots/artifact paths, failures, interpretation, next decision. Individual logs: learning and implementation contributions, review/help from teammates, literature, AI assistance (what tool did, what human checked/changed), and report-relevant limitations. Log during work rather than reconstructing at the end. Use dated amendments and avoid committing private/restricted data. Keep a clear attribution boundary between existing teammate code and new work.

## 8. Work allocation and handoffs

| Area | Owner/status based on discussions | Main handoff |
|---|---|---|
| 1 Environment and data | Formal owner unconfirmed; Chris maintaining shared module | Frozen config, dataset, adapter, accounting tests |
| 2 DDPG | Chris | Corrected baseline, methods documentation; optional VAE/exploration research separately |
| 3 TD3 | Ablaye | Full adapted TD3, correctness tests, ablations and one optional sample-efficiency refinement |
| 4 Risk-aware RL | Owner not confirmed | Explicit risk objective, implementation and controlled experiment |
| 5 Benchmarks/evaluation | Volunteer confirmed in chat; name not established here | Financial baselines, output schema, common metrics, example results |
| 6 Robustness/generalisation | Aya | Sensitivity tests, held-out performance analysis, visualisation; optional SAC if feasible |

Everyone contributes to the report, code reproducibility, reviews and videos. Do not assign unconfirmed tasks by assumption. Clarify overlaps (Area 3 ablations vs Area 6 robustness; Area 1/Chris environment) and agree contributions. Work on separate branches and reviewed changes. No duplicate shared environment forks; do not overwrite existing teammate code.

## 9. Execution plan from 14 December (proposed)

| Target | Outcome |
|---|---|
| 14–15 Dec | Group reviews this draft, assigns open roles, freezes critical interface decisions; development in parallel |
| 15–18 Dec | Environment validation and corrected DDPG/TD3 smoke tests; benchmark output sample; record hypotheses |
| 18–23 Dec | Core training, targeted ablations, multi-seed validation; start figures and methods notes |
| 24–29 Dec | Selected robustness/risk experiments and locked final evaluation; cut optional scope if core incomplete |
| 30 Dec–3 Jan | Consolidate results, report sections, agent demonstration and presentation |
| 4–6 Jan | Reproduce core results, review report/AI declaration/contributions, finalise videos and ZIP; internal deadline 6 Jan |
| 7 Jan | Official submission by 20:00; reserve as contingency |

Ablaye's 40 active-hour budget: 5h theory/code map; 6h interface/accounting coordination; 5h protocol and tests design; 8h full TD3 and correctness checks; 7h ablations/exploration; 5h evaluation; 4h interpretation and documentation. Parallel compute may add elapsed time. If blocked, prioritise full valid TD3 and the key ablations rather than advanced variants. Do not wait for all hyperparameters to be frozen before testing isolated algorithm mechanics using synthetic inputs.

Coursework deliverables based on the previously reviewed specification: seven-page main-body report in prescribed LaTeX template, four-minute presentation with all members speaking, two-minute before/after learning demonstration, reproducible code ZIP/README and contribution form. Include required GenAI declaration; verify exact submission rules with official specification before finalisation. This is an internal research protocol, not assessed report prose.

## 10. Decisions for immediate group review

- D01: approve MDP vs observation/POMDP distinction and continuing objective; gamma and unsupported end-of-data bootstrap handling.
- D02: cash allowed or fully invested? Aggregate budget, portfolio initialisation and evaluation reset; randomisation distribution and seed.
- D03: exact stock identifiers and selection date, dataset source/adjustments, frozen date splits and holdout exposure check.
- D04: feature processing, missing data, reward definition/scaling, execution timing, cost and margin semantics; nominate runtime verification owner.
- D05: common output schema, evaluation metrics/definitions, seeds, budgets, checkpoint criterion and config ownership.
- D06: risk-aware mechanism and Area 4 owner; minimum algorithm/ablation/robustness scope and stretch goals.
- D07: confirm responsibilities, documentation paths, individual experiment/AI logs and internal dates.

Record each decision with owner, date, status and rationale. Freeze v1.0 only after review; later changes require a dated amendment and identification of affected experiments. Unresolved decisions block definitive comparisons, not read-only review or isolated tests.

## 11. Evidence and references

- Group GitHub repository: https://github.com/Al0Of/CM52074-RL-project ; modular environment source inspected 14 Dec 2026, blob `6c5e769c19a6e09b39ce32e6a5258076956ea2ba`; `enviroment/usage.ipynb` blob `089aadc8243241532323459efc4bee07d41e2071`; requirements blob `5dae2ced85843dcd56d8dcca6b75562d3c74c079`.
- Supplied Codex read-only audit and Phase 1 verification (14 Dec attachments). The latter reports source inspection of checksum-matched tradingenv 0.1.3 wheel, SHA-256 `c8a5d4ede0686039026233b7e8af2570de605f83875a93ee8693580b329f6df8`; https://pypi.org/project/tradingenv/0.1.3/ . No independent runtime verification performed in preparing this draft.
- Fujimoto, van Hoof & Meger (2018), Addressing Function Approximation Error in Actor-Critic Methods: https://proceedings.mlr.press/v80/fujimoto18a.html .
- DDPG technical reference: https://spinningup.openai.com/en/latest/algorithms/ddpg.html .
- Wang & Carreira-Perpiñán (2013), Projection onto the probability simplex: https://arxiv.org/abs/1309.1541 .
- Group discussions: Ablaye's MDP and organisation proposals; Chris's modularisation, feature transforms, continuing-task interpretation, random initial portfolios, sample efficiency/VAE ideas; Aya's multi-seed, ablation, generalisation and predeclared-hypotheses proposals; evaluation member's request for common outputs. Dates and exact experimental choices in this document remain proposed unless confirmed by the group.
