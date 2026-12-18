# EXP-003 | Individual pilot methods and audit

This provisional protocol belongs to the individual investigation branch.
It does not represent a group decision. [Run instructions](../../FINANCIAL.md)
and the [specification](../../../docs/PROJECT_SPECIFICATION.md) describe the controls.

## Prices and splits

Before inspecting coverage we chose the symbols beginning I through N in
[a May 2015 Dow table](https://www.fool.com/investing/general/2015/05/18/the-30-dow-jones-stocks.aspx).
Its page was updated in 2017. The ten names are IBM, INTC, JNJ, JPM, KO,
MCD, MMM, MRK, MSFT and NKE in tensor and execution order. No substitutions
were made. The rule is retrospective, the vendor archive covers later
constituents, and back-adjustments can be revised. This is not a
survivorship-free or point-in-time data product.

The private source is [Sadiqguru's Kaggle archive, version 28](https://www.kaggle.com/datasets/sadiqguru/s-and-p-500-stock-data-along-with-financials-and-news/versions/28),
downloaded 2026-12-18 17:05:34 UTC. Its SHA-256 is
`fc6a54ffdb15ebd850e5ebe62ad13368011a2d2f16ff9e26b72aca0aa0e9806a`.
The [snapshot builder](../../history.py) produced CSV SHA-256
`5a38da515270d5fb7a0cc8710768fa745ef21fa5fc8cf7aba776f34d693c8162`.
No raw price series are included here.

All ten series matched 2,514 ordered, unique NYSE dates in [2016-01-01,
2026-01-01). OHLCV was positive and finite with no missing or repeated
complete bars. Unchanged closes alone were retained. The source OHLC
levels were already adjusted. As a check, compare each to raw OHLC times
adjusted close divided by close, allowing a constant per-symbol factor
for archive dates. The maximum relative deviation from the median ratio
was below 0.000001 using [Parsa Latifi v3](https://www.kaggle.com/datasets/parsalatifi/s-and-p-500-us-stock-market-data/versions/3)
for nine names and [Andrew v850](https://www.kaggle.com/datasets/andrewmvd/sp-500-stocks/versions/850)
for MMM through 2019-12-17 followed by [AmirTrader](https://huggingface.co/datasets/AmirTrader/YahooFinance/tree/5ea2057ac7382186ad3828232598d69445094508).
An overlapping last-day low in the older MMM archive differed by 0.005%.
No source quotes were changed. Vendors may share upstream data. This is a
consistency check, not an independent audit of each corporate event.
Volume was used as supplied. No dividends were added again.

The first 1,508 rows train, the next 503 validate and the remaining 503
are reserved. Only ingestion integrity checks and hashing cover the entire
file. No final-split features, environment, performance or policy selection.
Env2 sees only development rows. It forward fills causally, computes OHLC
percentage changes and log volume, replaces the undefined first change
with zero, then standardises by pooled training means and sample deviations
plus 1e-8. The excluded constant ^IRX placeholder supplies no signal.
The actual per-asset order is Close, High, Low, Open, Volume. TradingEnvXY
clips at ±5. After seven-day window construction and calendar warm-up, each
training episode has 1,494 interactions (2016-01-22 to 2021-12-28) and
validation has 489 (2022-01-18 to 2023-12-28). Each reset starts in cash.

## Learning and execution

The training host used a GeForce RTX 3050 Ti Laptop GPU, Python 3.12.10,
PyTorch 2.10.0+cu128, CUDA 12.8, NumPy 2.5.5, pandas 3.1.2, tradingenv
0.1.3 and pandas_market_calendars 5.7.2. The working tree included the
individual pilot changes on top of `f02b7422306dd68748df753ba6fcca1a82cd21c9`.
Full final snapshots include replay but lack the in-flight broker state
needed to resume the fourth episode exactly.

Seed 0, shared two-layer attention models, softmax inverse temperature 1,
Adam rates 0.0001/0.001 for actor/critics, batch 64, replay 10,000,
discount 0.99, Polyak 0.005 and Gaussian exploration standard deviation
0.1 on scores. TD3 delays actor and target updates by two critic steps.
Logit smoothing uses standard deviation 0.2 and bound 0.5. Projection uses
0.025 and 0.0625 in weight units. All configurations share the training-only
mean per-stock log-return standard deviation 0.01570270184966107. The broker
divides log wealth changes by it and clips at ±2. Data exhaustion and budget
cutoffs bootstrap without crossing a reset in replay. Frozen CPU actors were
loaded every 1,000 GPU interactions, with optimisation and replay writes
blocked. No checkpoint selection or tuning. The untrained actor uses seed 0.
Random draws use a private seed-0 uniform Dirichlet. Buy-and-hold buys equal
targets once, then suppresses all further orders and checks units and costs.

Every broker starts at 1,000,000, with a one-step delay, 1% quoted spread,
0.02% commission, zero fixed fees, zero interest and no strategic cash.
The native 2% order threshold precedes sales and proportional funding of
purchases. The action in the next state is pending, so executed holdings and
available cash remain partially hidden. The last submission never executes.
Cash is checked after every fill and rebalance to 1e-7 currency units, with
1e-12 exposure tolerance. Quantities cannot be negative. No wealth adjustment.

The [execution tests](../../../tests/test_execution.py) replay both rules
against all eight frozen comparisons, including the optional 0.1% reserve.
The historical smoke test produced one update of each network at interaction
64 and ended at 1,087,539.44. Separate validation reloaded the checkpoint,
traded after the initial delay and finished two steps at 977,947.56 without
learning. Both runs started with 1,000,000. These short checks assess mechanics.

Two preliminary DDPG runs
stopped on accounting checks. The first exposed a 0.00000635 wealth difference
from tradingenv clearing sub-1e-7 share residues. The second exposed float32
ledger arithmetic on a large sale. The final runner accounts for residual
value at bid and converts the original weights to double precision for
execution. The smoke test and the four runs were restarted with the same
settings. Interrupted outputs were excluded. [Focused regression results](checks.txt).

## Measurements

All financial series use broker net liquidation value, including initial
cash. Daily simple returns are successive wealth ratios minus one. Annual
return is the final to initial ratio raised to 252 divided by the step count,
minus one. Volatility uses sample standard deviation times sqrt(252). Sharpe
and Sortino divide mean daily return times sqrt(252) by the sample standard
deviation and the root mean square of min(return, 0), respectively, using zero
cash rate. Drawdown is the lowest wealth to running peak ratio minus one.

Turnover sums absolute traded notional divided by pre-trade wealth, both
sides including entry. A near replacement (`replacements_90`) moves at least
90% of portfolio weight measured by half the L1 distance across risky assets
and cash from the preceding step's closing holdings to post-trade weights.
This excludes the initial delay and entry. Execution loss is the sum of pre- minus post-trade
wealth at unchanged quotes. It includes commissions and broker rounding.
Spread reported by the broker is full spread times absolute volume, not an
additional wealth deduction. Execution log contribution sums log(post/pre)
at fills. Market log contribution is the residual log change, conditional on
the actual holdings. These are additive accounting terms, not a frictionless
counterfactual. Mean allocation error is half the absolute-weight difference
summed across assets and cash immediately after execution against the delayed
target, excluding the first cash step. For hold only entry has a target.
Concentration sums squared end-of-step risky weights and entropy is minus
sum of w log w for positive risky weights. Their financial averages and mean
cash weight exclude initial cash.

Diagnostic CSVs summarise 500-step windows. Gradients are median global L2
norms on applicable updates. Below 1e-8 is a descriptive flag. Critic means,
absolute disagreement, loss and actual target smoothing L1 distance use sampled
batches. Score gaps and saturation use clean logits. Exploration is the L1
change in the submitted action relative to the same actor's noise-free
allocation. Figures also show 250-step blocks. Training throughput includes
environment stepping, updates, logging and intermediate checkpoint writes.
