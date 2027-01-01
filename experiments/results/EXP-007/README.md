# EXP-007 | Which TD3 mechanisms helped portfolio learning?

> **In simple words**
>
> - **Question:** Which of TD3's three added ideas help, compared with DDPG?
> - **What we found:** None of the seven versions reached equal shares. DDPG averaged -2.48 in log wealth, TD3 with logit noise -2.61 and TD3 with projection noise -3.79 (0 means break-even).
> - **What it means:** TD3's ideas made training steadier but did not create trading skill. This is the main comparison of the study.

Area 3 individual study, 19 December 2026. Development validation only.
[Predefined protocol](../../EXPERIMENTS.md#exp-007--phase-8-protocol-frozen-before-new-outcomes-base-1aa2c29)
and [audit and reproduction](REPRODUCE.md).

**Neither complete TD3 variant improved mean final net log wealth over
corrected DDPG.** Both reduced training saturation and between-seed spread.
Both traded more on average. No trained checkpoint reached the equal-rebalance
benchmark. The clearest distinction was between two ways of smoothing.
Logit TD3 beat projection TD3 in each seed, while still losing 92.5% on
average. These comparisons apply to the tested settings on one market path.

## Final economics

Each seed column is log(final / initial validation wealth) at 5,000
interactions. SD is the sample standard deviation across three seeds.
Return is the arithmetic mean of the three net simple returns. Exponentiating
mean log wealth instead gives a geometric comparison.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | Median | SD | Return | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A corrected DDPG | -4.195 | -2.315 | -.928 | -2.479 | -2.315 | 1.639 | -83.0% | -5.58 | -86.3% |
| B twin | -3.202 | -4.294 | -3.759 | -3.752 | -3.759 | .546 | -97.4% | -7.53 | -97.5% |
| C twin delayed | -3.010 | -2.776 | -4.484 | -3.423 | -3.010 | .926 | -95.9% | -7.42 | -96.1% |
| D TD3 logit | -2.321 | -2.744 | -2.765 | -2.610 | -2.744 | .250 | -92.5% | -4.83 | -92.7% |
| E TD3 projection | -3.834 | -4.031 | -3.492 | -3.786 | -3.834 | .273 | -97.7% | -7.44 | -97.7% |
| F single delayed projection | -1.721 | -1.796 | -3.083 | -2.200 | -1.796 | .766 | -87.0% | -4.53 | -87.8% |
| G twin projection, period 1 | -3.697 | -2.603 | -2.820 | -3.040 | -2.820 | .580 | -94.7% | -7.52 | -94.7% |

F had the highest mean log wealth. A had the highest mean simple return,
influenced by seed 2. Neither is economically competitive. Equal rebalancing
returned +9.18%, equal buy-and-hold +8.23%, and seed-0 Dirichlet random
-90.73%. Matched untrained log wealth was .08674, .09198 and .08907.
All 105 trained checkpoint observations were below all three untrained
values. No short, funding or exposure violations occurred under the recorded
tolerances. [Per-seed results](final.csv) and [benchmarks](benchmarks.csv).

### Execution explains most of the loss

| Arm | Gross turnover | Replacements >=90% | Risky HHI | Allocation error | Execution loss / 1m initial, in thousands | Execution log | Market log |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 467 | 176 | .834 | .0124 | 713 | -2.433 | -.046 |
| B | 733 | 283 | .779 | .0086 | 913 | -3.817 | .066 |
| C | 666 | 208 | .653 | .0131 | 841 | -3.464 | .041 |
| D | 558 | 214 | .850 | .0088 | 940 | -2.905 | .295 |
| E | 773 | 320 | .798 | .0084 | 890 | -4.025 | .239 |
| F | 452 | 129 | .676 | .0182 | 834 | -2.353 | .153 |
| G | 615 | 160 | .586 | .0141 | 941 | -3.202 | .162 |

Execution log sums log(post-fill NLV / pre-fill NLV). Market log is the
residual on the actual funded trajectory. It does not simulate trading at
zero cost. Absolute currency losses depend on capital remaining. E incurred
1.120 more log units of execution drag than D with slightly lower market
gains. Equal rebalancing turned over just 1.33 times. These large reallocations
failed to earn back aggregate costs. No individual trade is labelled wasteful
from hindsight alone.

## Primary paired comparisons

Left minus right within seed. First six numeric columns show final log-wealth
differences. The last three give mean differences in normalised learning area,
gross turnover and training saturation in percentage points.

| Pair | Seed 0 | Seed 1 | Seed 2 | Mean | Median | SD | Area / 5000 | Turnover | Sat. pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B-A | .992 | -1.979 | -2.831 | -1.272 | -1.979 | 2.007 | -.575 | +266 | -22.0 |
| C-B | .193 | 1.517 | -.725 | .328 | .193 | 1.127 | .496 | -68 | -10.0 |
| E-C | -.824 | -1.255 | .992 | -.363 | -.824 | 1.192 | -.218 | +108 | +2.4 |
| D-C | .689 | .033 | 1.719 | .814 | .689 | .850 | .127 | -108 | +12.8 |
| E-F | -2.114 | -2.236 | -.409 | -1.586 | -2.114 | 1.021 | -.239 | +321 | -8.7 |
| E-G | -.137 | -1.429 | -.672 | -.746 | -.672 | .649 | .115 | +158 | -7.6 |
| E-D | -1.513 | -1.288 | -.727 | -1.176 | -1.288 | .405 | -.345 | +215 | -10.4 |
| E-A | .360 | -1.717 | -2.564 | -1.307 | -1.717 | 1.505 | -.298 | +306 | -29.6 |
| D-A | 1.874 | -.429 | -1.836 | -.131 | -.429 | 1.873 | .048 | +91 | -19.2 |

![Matched mechanism effects](ablation.png)

* **Twin minimum targets.** B-A and E-F reduced saturation but increased
  turnover and lowered mean final log wealth. E lost to F in every seed.
  Each comparison includes training an additional critic and taking the
  minimum, so it cannot separate those contributions.
* **Delayed updates.** C improved over B on average and E lost to G in
  every seed. Both delays reduced per-critic losses, gradient magnitudes,
  saturation and disagreement. Delay changes actor optimisation frequency
  and the pace of target tracking together.
* **Smoothing.** Logit smoothing improved final wealth over C in all seeds.
  Projection smoothing worsened it on average. E achieved .1267 mean weight
  L1 displacement against .0851 for D. Noise units, achieved strengths and
  visited states differ. E-D cannot identify a pure effect of geometry.
* **Complete algorithms.** D and E beat A only in seed 0. Both had much
  smaller between-seed SD than A, partly reflecting consistently poor
  outcomes. The seven arms do not form a full factorial design.

[All paired observations](paired.csv), [paired summaries](paired_summary.csv)
and [arm summaries](summary.csv) include the other metrics and nonmissing counts.

## Learning, stability and compute

![Frozen checkpoint performance](learning.png)

| Arm | Area / 5000 | Final change from initial | Saturated | Explore L1 | Smooth L1 | Loss / critic | Mean absolute batch Q1 mean | Twin gap | Actor / critic gradient | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | -2.358 | -2.568 | 44.0% | .0246 | 0 | .346 | 1.97 | n/a | .0174 / 7.78 | 412 |
| B | -2.933 | -3.841 | 22.0% | .0410 | 0 | .321 | 3.86 | .443 | .0105 / 11.17 | 908 |
| C | -2.437 | -3.513 | 12.0% | .0459 | 0 | .232 | 1.40 | .318 | .0066 / 5.48 | 810 |
| D | -2.310 | -2.699 | 24.8% | .0358 | .0851 | .236 | 1.34 | .324 | .0066 / 5.72 | 705 |
| E | -2.655 | -3.875 | 14.4% | .0435 | .1267 | .225 | 1.29 | .317 | .0071 / 5.44 | 358 |
| F | -2.416 | -2.289 | 23.1% | .0350 | .1196 | .251 | .77 | n/a | .0078 / 3.87 | 347 |
| G | -2.770 | -3.129 | 22.0% | .0400 | .1165 | .331 | 3.71 | .438 | .0136 / 10.84 | 551 |

D had the best mean learning area, only .048 above A. The curves measure
how much performance was lost during training. Seeds 1 and 2 started above
equal rebalancing (.08784 log wealth), seed 0 below. **No arm reached or
recovered that level at any trained evaluation.** Missing times in the
tables denote unreached events. Crossing between evaluations is unknown.

All 21 runs completed 4,937 joint critic updates. A, B and G made 4,937
actor and target updates each. C, D, E and F made 2,468 each. All remained
finite. Gradients are seed means of within-run median parameter L2 norms,
joint across critics. Batch Q summaries can obscure within-batch dispersion.
By the last thousand interactions D and E were saturated on 45.6% and 31.1%
of decisions, respectively. Lower training saturation can coexist with
concentrated validation holdings and frequent switches. Wall times include
instrumentation and contention. A and E came from an earlier CPU session.
Do not rank computational efficiency from these timings alone.

![Training stability and action diagnostics](stability.png)

[Validation curves](validation.csv), [training windows](training.csv),
[update counts and throughput](compute.csv).

## Did the critic learn which action to prefer?

Final Q1 was tested at four common development histories with five candidate
orders. The table averages seed results. Online denotes 20 rewards with frozen
online actions after the candidate. Fixed repeats the candidate. The target
column uses an additional paired smoothed target-policy rollout. Direction
compares the local Q gradient toward a candidate with its online endpoint
return difference. Signed error compares Q1 minus online return contrasts
against repeat. Positive means too favourable to switching on average.

| Arm | Online order | Fixed order | Target order | Direction | Q span / online span | Signed error | Prefer costlier | Target G20 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 53.3% | 39.2% | 50.8% | 52.9% | .057 / 2.25 | +.142 | 50.0% | 4.68 |
| B | 49.2% | 43.3% | 48.3% | 49.2% | .016 / 1.22 | +.469 | 47.9% | 3.25 |
| C | 44.2% | 47.5% | 45.8% | 44.6% | .017 / 1.26 | +.480 | 47.9% | 6.51 |
| D | 42.5% | 54.2% | 41.7% | 40.4% | .021 / 1.03 | +.510 | 56.3% | 5.98 |
| E | 50.0% | 46.7% | 48.3% | 50.4% | .018 / 1.36 | +.535 | 56.3% | 8.34 |
| F | 55.8% | 41.7% | 52.5% | 55.8% | .020 / 1.44 | +.446 | 39.6% | 5.75 |
| G | 53.3% | 45.0% | 50.0% | 51.3% | .056 / 1.40 | +.472 | 58.3% | 4.08 |

There is no consistent gain in discrimination. E had the lowest mean
per-critic loss but its online ordering was 50%. D improved economically
over C despite lower online ranking agreement. Each online and target
continuation depends on the arm. Fixed actions improve comparability but
are off policy. The historical rewards are single-path references with no
critic tail. For clipped rewards and gamma .99 the maximum omitted absolute
tail is 2 x .99^20 / .01 = 163.6. Target RMSE therefore measures discrepancy
against a truncated reference only. Neither this nor twin disagreement
identifies overestimation bias.

[Probe values](probe.csv), [histories](histories.csv), [signed contrasts](contrasts.csv)
and [per-seed critic metrics](critic.csv).

## Interpretation for Area 3

[Fujimoto, van Hoof and Meger](https://proceedings.mlr.press/v80/fujimoto18a.html)
motivate approximation-error controls and demonstrate benefits in continuous
control benchmarks. Here the reduced loss and saturation did not establish
better economic decisions. Following the concern about few-run uncertainty
raised by [Agarwal et al.](https://arxiv.org/abs/2108.13264), retain individual
paired outcomes. Three seeds, dependent comparisons and one common market
history cannot establish general superiority or quantify market uncertainty.
Validation has been used in earlier research. No test result is implied.

**Close the core ablation with the negative result.** Report both complete
variants against corrected DDPG. If one later intervention is authorised,
test a single prespecified turnover penalty in a separate matched experiment,
retaining actual costs and evaluating the original net wealth objective.
This changes the training objective and may suppress useful trades. No such
intervention or search was run.
