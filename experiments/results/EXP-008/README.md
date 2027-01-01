# EXP-008 | Actor turnover regularisation

> **In simple words**
>
> - **Question:** Does punishing trading stop the agents from trading too much?
> - **What we found:** Trading fell by 99.5% and losses became small. But five of six runs put almost everything in one stock and stayed there.
> - **What it means:** The penalty froze the agents. It did not teach them when to trade.

Area 3 individual research, 19 December 2026. Development validation only.
[Predefined protocol](../../EXPERIMENTS.md#exp-008--phase-9-protocol-fixed-before-training-4b7bec7)
and [literature, methods and reproduction](METHODS.md).

**Retain the original algorithms and close development.** The penalty cut
mean gross turnover by about 99.5% and improved final net log wealth in every
matched run. Both algorithms failed the predefined saturation and concentration
safeguards. Five of six regularised policies spent 336 to 408 consecutive
validation closes with the same asset dominant and at most 1.25 effective
risky assets. The remaining run stayed close to equal weight.

## Decision by algorithm

A and C are corrected DDPG and TD3-logit from EXP-007 A and D respectively.
B and D add the actor penalty. All four keep the existing broker costs in
the reward. We tested only lambda = .005 / training scale = .31841654.
The term discourages changes from the queued submission. It never enters
financial accounting or critic targets.

| Gate at 5,000 interactions | B vs A, DDPG | D vs C, TD3-logit |
|---|---:|---:|
| Higher log wealth, at least two seeds and positive mean | 3/3, +2.366 | 3/3, +2.589 |
| Lower turnover, at least two seeds and 25% lower mean | 3/3, 99.51% lower | 3/3, 99.50% lower |
| Fewer near-complete replacements | 3/3 | 3/3 |
| Financial constraint violations | 0 | 0 |
| Mean training saturation change | +29.21 pp | +27.19 pp |
| Mean validation saturation change | -2.59 pp | +15.81 pp |
| Largest seed increase, training / validation | +61.74 / +13.70 pp | +34.62 / +62.78 pp |
| Regularised seeds failing concentration safeguard | 2/3 | 3/3 |
| Qualifies as promising | **No** | **No** |

Saturation means a maximum clean target weight of at least 99%. The allowed
increase was 5 percentage points on average and 15 for any seed, separately
for training and final validation. Concentration failed on any seed with
at least 80% of invested closes or 60 consecutive closes at or below 1.25
effective assets, or 60 consecutive closes with at least 95% cash. No cash
streak triggered. A baseline can itself be highly concentrated. The absolute
safeguard rules out adopting a persistently concentrated policy even where
average diversification improves. [Machine-readable decisions](decisions.csv).

## What changed in the portfolios?

![Concentration by algorithm and seed](concentration.png)

Each regularised actor initially produced diversified allocations on the
validation path. In five cases the portfolio then concentrated and stayed
that way. The plot samples every tenth close. The table uses every close.
The same asset remained dominant throughout each reported concentrated
streak. This extra identity check explains what the predefined streak metric
captured. The longest corresponding same-asset streak in the six controls
was 27 closes.

| Arm | Seed | Net return | Log wealth | Submitted turnover | Executed turnover | Mean effective assets | Final effective assets | Longest concentrated streak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | -98.49% | -4.195 | 420.72 | 832.27 | 1.62 | 2.12 | 6 |
| B | 0 | +9.27% | .089 | .39 | 1.38 | 9.93 | 9.96 | 0 |
| A | 1 | -90.12% | -2.315 | 197.13 | 391.92 | 1.13 | 1.00 | 49 |
| B | 1 | -21.90% | -.247 | 1.00 | 2.78 | 3.49 | 1.13 | 355 |
| A | 2 | -60.47% | -.928 | 92.66 | 177.20 | 1.22 | 1.02 | 38 |
| B | 2 | -16.57% | -.181 | 1.00 | 2.73 | 3.17 | 1.04 | 369 |
| C | 0 | -90.18% | -2.321 | 253.54 | 506.38 | 1.08 | 1.00 | 56 |
| D | 0 | -21.82% | -.246 | .98 | 2.85 | 3.80 | 1.07 | 336 |
| C | 1 | -93.57% | -2.744 | 301.81 | 589.57 | 1.80 | 1.25 | 8 |
| D | 1 | +11.69% | .110 | .97 | 2.80 | 2.45 | 1.02 | 408 |
| C | 2 | -93.70% | -2.765 | 289.44 | 577.64 | 1.11 | 1.00 | 47 |
| D | 2 | +7.47% | .072 | .98 | 2.80 | 3.53 | 1.02 | 348 |

B and D had one-way changes below .01 on 98.9% and 98.5% of successive
submissions, respectively. Their leading target asset persisted across
95.4% and 98.3% of transitions. Small successive changes can accumulate into
a large position without a single 90% replacement. The zero replacement
counts alone would miss this behaviour. B seed 0 is the exception, with
a final effective count of 9.96 out of ten. D seed 1 earned the highest
regularised return despite the longest concentrated streak. Its performance
does not meet the adoption criteria.

## Financial results and sample efficiency

| Arm or benchmark | Log wealth | Mean return | Sharpe | Drawdown | Gross turnover | Execution loss | HHI | Allocation error | Area / 5000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | -2.479 | -83.03% | -5.58 | -86.33% | 467.13 | 713469 | .834 | .0124 | -2.358 |
| B | -.113 | -9.73% | -.16 | -27.79% | 2.30 | 16214 | .506 | .0384 | .040 |
| C | -2.610 | -92.48% | -4.83 | -92.70% | 557.86 | 940498 | .850 | .0088 | -2.310 |
| D | -.021 | -.89% | .09 | -34.63% | 2.82 | 18694 | .737 | .0261 | .054 |
| Untrained, matched mean | .089 | +9.34% | .37 | -20.84% | 1.35 | 11654 | .097 | .0419 | n/a |
| Equal rebalance | .088 | +9.18% | .36 | -20.78% | 1.33 | 11516 | .098 | .0415 | n/a |
| Equal buy-hold | .079 | +8.23% | .34 | -20.07% | 1.00 | 10148 | .104 | n/a | n/a |

All figures are seed means except the two deterministic benchmarks.
Execution loss is in account units on 1 million initial capital.
Mean simple return is averaged independently of log wealth. Only B seed 0
and D seed 1 exceeded both equal rebalance and their matched untrained actor.
Neither arm beat the benchmarks on average. The mean number of near-complete
fills fell from 176 to zero and 214 to zero. Mean allocation error rose
in both pairs. A submitted change need not clear the execution threshold.

![Validation wealth and diversification](wealth.png)

The log-accounting decomposition attributes +2.416 units of the DDPG
change to reduced execution drag and -.051 to the market residual.
For TD3-logit the components were +2.885 and -.297. Lower costs account
for the positive changes even as the market component deteriorated on
average. This is an accounting decomposition of different funded paths,
not a counterfactual frictionless backtest.

| Paired change | Seed 0 | Seed 1 | Seed 2 | Mean | Median | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| B-A log wealth | +4.283 | +2.067 | +.747 | +2.366 | +2.067 | 1.787 |
| D-C log wealth | +2.075 | +2.854 | +2.837 | +2.589 | +2.837 | .445 |
| Difference of gains, D-C minus B-A | -2.209 | +.787 | +2.090 | +.223 | +.787 | 2.204 |
| B-A turnover | -830.89 | -389.14 | -174.47 | -464.84 | -389.14 | 334.69 |
| D-C turnover | -503.53 | -586.77 | -574.84 | -555.05 | -574.84 | 45.01 |
| B-A area / 5000 | +3.127 | +1.454 | +2.613 | +2.398 | +2.613 | .857 |
| D-C area / 5000 | +1.985 | +2.635 | +2.473 | +2.364 | +2.473 | .338 |

![Paired outcomes](paired.png)

Both regularised arms improved the area under the log-wealth curve in
every seed. The common initialisation averaged .089 log wealth and about
9.93 effective assets. At 1000 interactions B and D averaged .089 and
.085 log wealth. Concentration later varied sharply across checkpoints.
The final comparison stays at 5000 steps. No earlier actor was selected.

![Learning curves](learning.png)

## What did the actor and critic learn?

| Arm | Actor Q loss | Weighted penalty | Total actor loss | Train saturation | Validation saturation | Exploration L1 | Online order | Fixed order | Q1 range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1.93675 | 0 | 1.93675 | 44.0% | 51.9% | .0246 | 53.3% | 39.2% | .0574 |
| B | -.49828 | .00266 | -.49562 | 73.2% | 49.4% | .0203 | 33.3% | 32.5% | .0106 |
| C | 1.33204 | 0 | 1.33204 | 24.8% | 58.7% | .0358 | 42.5% | 54.2% | .0205 |
| D | .25707 | .00455 | .26163 | 52.0% | 74.5% | .0363 | 53.3% | 49.2% | .0073 |

Q loss is the actor's negative Q1 term. Means cover actual actor updates,
4937 per DDPG run and 2468 per TD3 run. The turnover term looks small in
loss units, yet its parameter gradient was much larger on the specified
common replay sample. At 5000 steps the ratios of mean gradient norms were
about 97 for B and 78 for D. This supports a strong incentive to repeat
pending targets. The sample comes from unregularised trajectories and
does not estimate the relative Adam updates on regularised replay.

| Step | B Q norm | B penalty norm | D Q norm | D penalty norm |
|---|---:|---:|---:|---:|
| 1000 | .000147 | .07385 | .000067 | .02797 |
| 3000 | .000264 | .04392 | .000365 | .03946 |
| 5000 | .000450 | .04343 | .000514 | .03990 |

![Loss terms and common-state gradients](actor.png)

Online ordering fell in DDPG and rose in TD3-logit. Fixed-continuation
ordering and Q ranges fell in both pairs. The four common histories and
20-step realised references do not establish better expected-value
estimation. Lower per-critic training losses in B and D did not rescue
either safeguard.

## Interpretation and closing decision

H1 and H2 held for both algorithms in all seeds. H3 failed as a joint
claim because fewer replacements coincided with persistent concentration.
For H4 both algorithms showed the same economic direction. The difference
between their gains varied in sign, with a spread large relative to its
mean. Three seeds on one reused market path cannot establish a systematic
algorithm interaction or generalisation.

Keep the coefficient at its default zero for subsequent evaluation. Retain
the optional implementation and negative adoption decision as research
evidence. No search, second intervention, test evaluation or change to shared
execution code was made.

## Audit and tables

The reviewed EXP-007 archive and all 360 private hashes matched. All 145
regression tests passed. The six new runs completed and 30 frozen evaluations
were added. The six control histories and 30 control checkpoints were reused
after verification. Initial actor and critic parameters matched within pairs,
as did the first 64 replay transitions, final Python sampling state and
exploration and target-noise generator states. Trajectories may diverge
after updates. An initial reporting pass assigned AUC by row position across
different sort orders. The final code aligns by arm and seed and independently
checks all 12 areas by summing adjacent trapezoids. The gate does not use AUC.

* [Final per seed](final.csv), [paired effects](paired.csv), [arm summaries](summary.csv), [paired summaries](paired_summary.csv)
* [Frozen evaluations](validation.csv), [benchmarks](benchmarks.csv), [sampled paths](trajectories.csv)
* [Training windows and overall](training.csv), [gradient contributions](gradients.csv), [compute](compute.csv)
* [Candidate values](probe.csv), [within-history agreement](rankings.csv), [checks](checks.txt)
* [Methods, references, limitations and reproduction commands](METHODS.md)
