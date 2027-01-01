# EXP-003 | High turnover erased validation wealth

> **In simple words**
>
> - **Question:** Can DDPG or TD3 make money on real prices after costs?
> - **What we found:** No. The four agents lost between 93% and 99%. The untrained agent gained about 9%.
> - **What it means:** The agents trade far too often, and costs eat the money. This used one seed only.

18 December 2026 · Provisional individual study · Seed 0 · Validation only

**None of the 20 trained checkpoints improved on the untrained actor.**
All four final policies lost more than 93% after costs. The untrained actor
gained 9.06%. Each trained policy also lost wealth more rapidly in its third
complete training episode than in its first. The evidence points to a
failure to learn economical trading even on the repeated training history.

## Frozen validation results

Each policy started with 1,000,000 in cash and faced the same 489 steps
from January 2022 to December 2023. Turnover counts purchases and sales.
Execution loss sums changes in liquidation value at unchanged quotes.

| Policy | Final wealth | Return | Sharpe | Max drawdown | Turnover | Execution loss |
|---|---:|---:|---:|---:|---:|---:|
| Corrected DDPG | 13,809 | −98.62% | −9.71 | −98.65% | 824.95× | 1,079,215 |
| Twin DDPG | 41,224 | −95.88% | −6.46 | −95.88% | 661.44× | 1,054,394 |
| TD3-logit | 20,273 | −97.97% | −8.89 | −98.02% | 746.77× | 935,513 |
| TD3-projection | 64,864 | −93.51% | −7.46 | −93.51% | 563.72× | 923,610 |
| Equal rebalance | 1,091,810 | +9.18% | 0.36 | −20.78% | 1.33× | 11,516 |
| Equal buy-and-hold | 1,082,298 | +8.23% | 0.34 | −20.07% | 1.00× | 10,148 |
| Seeded random | 92,725 | −90.73% | −6.84 | −90.75% | 458.06× | 818,415 |
| Untrained actor | 1,090,614 | +9.06% | 0.36 | −20.78% | 1.33× | 11,525 |

![Validation wealth from broker liquidation values](wealth.png)

The equal-weight and untrained curves nearly coincide. The 2% threshold
limited equal rebalancing to 26 fills. Buy-and-hold executed ten entry
orders and kept the same units for the remaining 487 steps.

### Where wealth went

| Final actor | Near replacements out of 487 | Mean concentration | Execution log return | Market log return |
|---|---:|---:|---:|---:|
| DDPG | 368 | 0.878 | −4.295 | +0.012 |
| Twin DDPG | 287 | 0.904 | −3.444 | +0.255 |
| TD3-logit | 235 | 0.653 | −3.886 | −0.012 |
| TD3-projection | 66 | 0.448 | −2.932 | +0.197 |

Execution dominated the sum of these two log contributions. With the 1%
quoted spread, repeatedly replacing at least 90% of actual weight was
expensive. Commissions alone ranged from 35,509 to 41,524 for the four
actors. Dollar costs can exceed starting wealth as market gains replenish
the account. Market contributions describe the realised holdings path.
A different spread could change that path.

TD3-projection retained the most wealth among final actors despite more
fills than either DDPG variant. Its trades moved less capital in total.
TD3-logit trailed twin DDPG at the end. Even the least negative scheduled
result, TD3-logit at 2,000 steps, lost 79.39%. No model was selected.

![Checkpoint validation curves and training behaviour across resets](learning.png)

## Learning diagnostics

Step zero above is the common untrained actor. Each run completed three
1,494-step episodes and 518 steps of a fourth. Each had 4,937 critic updates.
Actor and target updates each totalled 4,937 for DDPG variants and 2,468
for TD3. Throughput was 21.66, 16.22, 18.63 and 18.62 steps/s respectively
in table order.

| Actor | Mean exploration L1, first → last 500 | Last 500 top-two gap | Last 500 at ≥99% weight | Median actor gradient, first → last 500 |
|---|---:|---:|---:|---:|
| DDPG | 0.0583 → 0.0167 | 5.61 | 44.2% | 0.000193 → 0.0893 |
| Twin DDPG | 0.0556 → 0.0095 | 13.45 | 67.6% | 0.000204 → 0.0793 |
| TD3-logit | 0.0733 → 0.0582 | 1.21 | 3.4% | 0.000017 → 0.0708 |
| TD3-projection | 0.0733 → 0.0696 | 0.43 | 0.4% | 0.000017 → 0.0445 |

Fixed score noise moved allocations less as both DDPG actors concentrated.
TD3 retained more action variation. This measures sensitivity to noise,
without establishing useful exploration after thresholding. Mean target
smoothing L1 fell from 0.150 to 0.102 for logit and 0.189 to 0.131 for
projection. No observed actor gradient norm fell below 1e−8. Rising batch
norms give little support to global gradient collapse, although individual
saturated states could still be insensitive. Mean absolute critic disagreement
rose from 0.18 to 0.53 for twin DDPG and from 0.15 to about 0.35 for both TD3
variants. Disagreement alone cannot establish critic bias.

![Score separation, saturation, exploration, gradients and turnover](behaviour.png)

## Conclusions and next hypotheses

This seed shows a common high-turnover failure under the provisional cost
model. The runs share one validation history and cannot establish algorithm
superiority. The retrospective ten-stock rule and revised adjusted prices
limit generalisation. The test split remains reserved.

1. **Cost sensitivity.** Replay frozen submissions across a predeclared
   spread range to isolate how much the quoted spread amplifies switching.
   First confirm the intended spread units with the group.
2. **Delayed credit assignment.** Check whether critic predictions distinguish
   holding from replacing a portfolio at the next execution. The pending
   target can hide changes in actual holdings and cash. Compare a holdings
   observation only after agreement on the shared state.
3. **Repeatability.** Repeat the unchanged protocol across prespecified seeds
   before interpreting differences in turnover or saturation as systematic.

## Audit and supporting results

All 31,736 pilot and validation steps passed the broker constraints.
Minimum fill cash was −3.49e−10 and peak risky exposure was
1.0000000000000007, within tolerance. Validation used frozen actors with
learning blocked. Checkpoint hashes and preprocessing matched. The [methods
and audit](METHODS.md) cover the data, metric definitions, two interrupted
accounting checks, corrections and historical smoke test.

Downloadable tables cover [all validation measurements](validation.csv),
[training episodes](training.csv), [500-step diagnostics](diagnostics.csv)
and [throughput](throughput.csv). See [regression output](checks.txt) and
[reproduction commands](../../FINANCIAL.md). Prices, checkpoints and detailed
logs remain in the private workspace.
