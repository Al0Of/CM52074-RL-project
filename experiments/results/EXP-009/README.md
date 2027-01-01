# EXP-009: Simplex SAC and progressive learning benchmarks

> **In simple words**
>
> - **Question:** Can a new agent, SAC, learn on made-up markets and on real prices?
> - **What we found:** With 20,000 steps, SAC solved the first three made-up levels in all three runs. On real prices with 5,000 steps, it lost about as much as TD3.
> - **What it means:** The code can learn when the signal is clear and training is long enough. Real prices are harder.

Status: complete, uncommitted and awaiting independent review. Base is 78138d9 (EXP-008B,
committed after verification). Development data and generated data only. The test split
was never constructed. Turnover and concentration coefficients stayed at zero.

## Post-review qualifications (20 December 2026)

EXP-009 was independently reviewed and accepted. The archive SHA-256 (10db2143...) matched,
ZIP integrity passed and all 46 internal checksums matched. The reviewer did not re-execute
the tests or the private training runs. The following qualifications were added after
acceptance. They supersede the wording noted below. No number, gate or decision changed,
and the text below this section is the reviewed text, unchanged.

1. **The 5000-interaction historical budget is potentially insufficient, not proven
   insufficient.** The generated levels needed 20,000 interactions, but the historical task
   differs in assets, noise, broker and data. This supersedes "the generated levels show
   5000 interactions are below what both critics need" (Recommendation), "at a budget the
   generated tasks show to be insufficient" (Historical pilot) and the matching sentence in
   `checks.txt`. EXP-009B tests the budget directly.
2. **Critic discrimination and adaptive policy learning coincide, but causation is
   unproven.** Both rose between 5000 and 20,000 interactions, along with many other
   quantities (replay content, temperature, kappa). This supersedes "Learning failed at the
   critic first" and "Critic learning is the bottleneck" as causal claims. They are
   observations of co-occurrence.
3. **A small entropy-loss magnitude does not establish a negligible entropy gradient.** At
   5000 interactions the entropy term was about 1/400 of the Q term as a loss value. On the
   historical task, though, its actor gradient was about 80 times the Q gradient at 1000
   interactions, and still .4-.7 of it at 3000-5000 (`financial_gradients.csv`). Gradients
   were not measured on the levels. "Entropy was not the bottleneck" is therefore withdrawn
   as a conclusion.
4. **Entropy contributions over future trajectories may differ across candidate actions.**
   A candidate action changes the next holdings, and so later states and the policy's
   entropy there. METHODS.md's statement that the entropy bonus "is the same for every
   candidate at a state" holds only for the immediate term. The historical ranking
   diagnostic is an economic-return ranking diagnostic, not an estimate of soft-Q error.
5. **The L1 and L2 no-signal controls retain predictive information in returns.** The
   opportunity drift is .83 of daily volatility. Such controls should not be called
   information-free.
6. **L3 changes several task properties relative to L2**, not only costs: the spread,
   commission and threshold, a weaker opportunity (boost .006 against .010), different
   regime-switching rates and different evaluation paths. Differences between L2 and L3
   cannot be attributed to costs alone.
7. **The L4 broker permits negative cash** (down to -3.0% under equal rebalancing) and so
   differs from the self-financing financial broker. EXP-009B adds a separately named
   self-financing L4 variant and keeps the original L4 unchanged.
8. **Internal PyTorch Dirichlet APIs create a pinned-version dependency.**
   `scripts/dirichlet.py` calls `torch._sample_dirichlet` (for a seeded generator) and
   relies on PyTorch's private `_Dirichlet_backward` gradient. These are not public APIs.
   Results are verified only for torch 2.10.0+cpu (`tests/requirements-lock.txt`). Another
   version may change, break or silently alter sampling.

## Summary

1. **SAC with a Dirichlet policy learns signal-dependent allocations, but only with more data
   than the historical protocol provides.** At the 5000-interaction screening budget, SAC
   failed every level, including the two mandatory gates (L1 and L2). At the predefined
   20,000-interaction budget it passed L1, L2 and L3 in all three seeds and in both
   evaluation modes, and it captured 91%, 92% and 77% of the reference policy's advantage
   over the best static benchmark.
2. **SAC first beats TD3-logit where costs and delay matter.** On L3 (1% spread, 2%
   threshold, one-step queue) at 20,000 interactions, SAC passed 3/3 seeds with mean log
   wealth 1.56 and turnover 27. TD3-logit passed 2/3 with mean log wealth .79 (one seed fell
   to -.44) and turnover 113. On the cost-free L1 and L2 the two algorithms were equivalent.
3. **Learning failed at the critic first.** At 5000 interactions SAC's critic preferred the
   opportunity asset over every other single asset in 21-30% of opportunity states (chance
   is 25-33%), and the policy did not respond to the signal. At 20,000 this rose to 70%,
   86% and 99% on L1, L2 and L3, and the policy followed. Entropy was not the bottleneck: at
   5000 the temperature had fallen to about 3e-4, and the actor's entropy term was about
   1/400 of its Q term.
4. **Historical SAC (a bounded pilot at 5000 interactions) reproduced the failure seen on the
   generated tasks at that budget.** Mean final validation log wealth was -2.61, against
   -2.61 for TD3-logit, -2.48 for DDPG, +.089 for the untrained actor and +.088 for equal
   rebalancing. The paired SAC minus TD3-logit differences by seed were +.10, -.56 and
   +.46. Turnover was 505 (TD3-logit 558), and held-out critic ranking agreement was .42
   online and .36 fixed (TD3-logit .43 and .54, chance .50).
5. **What SAC changed historically was the portfolio shape, not the economics.** SAC
   averaged 4.6 effective assets (TD3-logit 1.3), with no saturated targets (TD3-logit
   59%) and no long concentrated-holding streaks (longest 2.3 closes, against 37). Its policy
   did not collapse to equal weights either: the distance of the mean from 1/N grew steadily
   to .45. The André and Coqueret pattern (H4) did not appear, and the extra diversification
   did not offset execution costs.

Recommendation: keep SAC as the stochastic-policy baseline and reuse the Dirichlet actor
for PPO. Do not present any 5000-interaction historical result as a financial learner. The
generated levels show 5000 interactions are below what both critics need. A separately
authorised, protocol-first experiment could test longer historical budgets. Its comparison
would be at an equal budget for SAC and TD3-logit, on the same development split, with
new seeds for confirmation.

## Hypotheses

| | Prediction (fixed before training) | Outcome |
|---|---|---|
| H1 | SAC passes L1 and L2 | **Not at 5000; supported at 20,000** (3/3 seeds, both modes) |
| H2 | TD3-logit passes L1 and L2 | Partly at 5000 (L2 3/3, L1 1/3). Supported at 20,000 |
| H3 | Both degrade from L2 to L4, and neither passes L4 | Supported at 5000 (no L3 or L4 pass). At 20,000 both pass L3, SAC more robustly. L4 was not extended (protocol) |
| H4 | Historical SAC stays near 1/N | **Rejected**: 4.6 effective assets, mean 0.45 from 1/N, no near-equal flags |
| H5 | Stochastic evaluation earns less than the mean | Weakly supported: -.037 log wealth (3/3 seeds negative). Small, because the mean itself trades heavily. On L3 at 20,000 it was -.20 |
| H6 | SAC does not improve critic discrimination over TD3-logit | Supported historically (rankings at or below chance for both) |

## Progressive benchmark

Each level was evaluated on 10 independent generated paths of 500 closes. The best static
benchmark was buy-and-hold on every signal task: .665, .663, .728 and .295 for L1-L4. The
known reference policies scored 1.917, 1.857, 1.808 and .754. Values are means over seeds
on signal tasks, deterministic evaluation. The "seeds pass" column counts seeds meeting the
predefined criteria.

| Level | Algorithm | Budget | Log wealth | U (vs untrained) | Response R | Control Rc | Capture | Turnover | Seeds pass |
|---|---|---|---|---|---|---|---|---|---|
| L1 | SAC | 5000 | .46 | -.13 | -.06 | .02 | -.16 | 384 | 0 |
| L1 | SAC | 20000 | 1.80 | 1.20 | .68 | .23 | .91 | 213 | **3** |
| L1 | TD3 | 5000 | .69 | .10 | .06 | .19 | .02 | 712 | 1 |
| L1 | TD3 | 20000 | 1.77 | 1.17 | .66 | .40 | .88 | 399 | **3** |
| L2 | SAC | 5000 | .62 | .02 | .00 | .02 | -.04 | 393 | 0 |
| L2 | SAC | 20000 | 1.77 | 1.17 | .67 | .21 | .92 | 148 | **3** |
| L2 | TD3 | 5000 | 1.35 | .76 | .40 | .15 | .58 | 524 | **3** |
| L2 | TD3 | 20000 | 1.83 | 1.24 | .68 | .34 | .98 | 336 | **3** |
| L3 | SAC | 5000 | -1.27 | -1.83 | .04 | .01 | -1.85 | 370 | 0 |
| L3 | SAC | 20000 | 1.56 | 1.00 | .55 | .01 | .77 | 27 | **3** |
| L3 | TD3 | 5000 | -1.08 | -1.64 | .18 | .03 | -1.68 | 369 | 0 |
| L3 | TD3 | 20000 | .79 | .23 | .45 | .00 | .06 | 113 | 2 |
| L4 | SAC | 5000 | -1.71 | -2.00 | .00 | -.01 | -4.36 | 389 | 0 |
| L4 | TD3* | 5000 | -1.37 | -1.66 | -.04 | .02 | -3.62 | 320 | 0 |

\* L4 TD3 reuses EXP-008B configuration A, re-evaluated here.

Learning by level (passes in either evaluation mode):

| | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| SAC, 5000 | no | no | no | no |
| SAC, 20,000 | **yes** | **yes** | **yes** | not run |
| TD3-logit, 5000 | no | **yes** | no | no |
| TD3-logit, 20,000 | **yes** | **yes** | **yes** (2/3 seeds) | not run |

- **Where learning starts and fails.**
  - At 5000 interactions neither algorithm learned with costs. Both lost about 1.7-2.0 log
    wealth against their untrained actors on L3 and L4, mostly through turnover of 320-390
    per 500 closes.
  - TD3's only early success was the delayed, cost-free L2. Its L1 failure at 5000 is
    unexplained, and the inconsistency between seeds is large.
  - At 20,000 the order reverses on L3. SAC kept calm-period turnover at 17 against TD3's
    52, held no saturated targets (TD3 34%) and passed every seed.
- **Adaptive behaviour, not static copying.** At 20,000, SAC's executed weight on the new
  opportunity asset rose from .26-.33 one close after onset to .63-.90 five closes after
  (reference: one close of delay, then 1.0), with response R = .55. Responses on the
  no-signal controls were near zero on L3 (Rc .01). They were higher on L1 and L2 (.21-.23
  for SAC, .34-.40 for TD3), because there the opportunity drift is strong enough to be read
  from returns. This is a weakness of the L1 and L2 controls, recorded in `checks.txt`.
- **Entropy dynamics.** The temperature first fell, from 7.3e-3 to between 5e-5 and 5e-4 by
  about 10,000 interactions. It then rose to 3e-3 to 2e-2 once the mean concentrated (largest
  mean weight .72-.86), because tilting the mean lowers Dirichlet entropy. kappa fell from
  399 to about 45 to keep entropy at the target, so samples move about .10-.12 in L1 from the
  mean. That is the cost of the entropy constraint. Stochastic evaluation earned about the
  same as the mean on L1 and L2, but .20 less on L3, where the extra noise pays the spread.
- **Deterministic and stochastic evaluation.** TD3's stochastic evaluation matched its
  deterministic one to three decimals on L1 and L2. Its softmax was saturated (up to 90% of
  targets at a 0.99 maximum weight), so the score noise at SD .1 had no effect. Its
  exploration therefore did nothing late in training.

## Historical pilot (5000 interactions, the unchanged EXP-007/008 protocol)

Authorised by the L1 and L2 passes, but at a budget the generated tasks show to be
insufficient. Values are final validation means over seeds 0-2 (489 actionable closes).

| Policy | Log wealth | Turnover | Effective assets | Saturated targets | Longest single-asset streak |
|---|---|---|---|---|---|
| Equal rebalance (benchmark) | .088 | 1.3 | 10 | - | - |
| Untrained actor (SAC mean = TD3 clean) | .089 | 1.4 | 9.9 | 0% | 0 |
| 008B-E, concentration penalty | .084 | 1.5 | 9.9 | 0% | 0 |
| DDPG | -2.48 | 467 | 1.3 | 52% | 17 |
| **SAC (Dirichlet mean)** | **-2.61** | **505** | **4.6** | **0%** | **1.7** |
| TD3-logit | -2.61 | 558 | 1.3 | 59% | 11 |
| SAC (stochastic) | -2.65 | 510 | 4.6 | 0% | 1.3 |
| TD3-projection | -3.79 | 773 | - | - | - |

- Learning curve: SAC's validation log wealth fell at every checkpoint (+.09, -.18, -.83,
  -1.67, -2.27, -2.61). The fall was more gradual than TD3-logit's, which reached -2.0 by
  1000 interactions. SAC is not better by 5000.
- Attribution:
  - Signal exploitation: none found. Held-out rankings were at or below chance.
  - Execution costs: they dominate. Execution loss was 835k currency units, against
    940k for TD3-logit.
  - Diversification: present but unprofitable.
  - Static copying: not present. There were no near-equal or single-asset flags, and
    executed weights changed by less than 1% at only 0.2% of closes.
  - Stochastic against mean: a small cost of .037.
- Actor gradients on fixed replay states:
  - At 1000 interactions the entropy term's gradient was about 80 times the Q term's, even
    though alpha was only 4e-4 (with kappa around 840, the Q surface was nearly flat).
  - By 3000 and 5000 the ratio was .68 and .42.
  - The cosine between the two gradients was negative (-.08 to -.47), so entropy opposed the
    Q direction throughout.
- The temperature fell from 1.0e-3 to 1e-4. kappa fell from 999 to 544-589, and the share
  of samples crossing the 2% threshold rose from .35 to .57. Exploration grew while
  learning degraded.

EXP-008 safeguards, applied descriptively (this was not an adoption test). SAC would pass
the concentration and saturation safeguards against TD3-logit: it had no collapsed seeds
and saturation was lower. It meets the log-wealth requirement only nominally (gains in 2/3
seeds, mean +.001). It fails the turnover requirement: the ratio of arm means fell by 9.5%,
against the 25% required.

## Limitations

- Three seeds per configuration. One historical market path, repeatedly used for
  development. Generated tasks with four assets.
- The longer budget was used only on L1 to L3, as predefined. Whether either algorithm would
  learn L4, or the historical task, at 20,000 interactions is untested.
- TD3 level runs saved actors only, so critic discrimination on the levels is SAC-only.
- The L1 and L2 no-signal controls leak regime information through returns, and the L4
  broker lets cash go negative by up to 3%.
- The calibrated initial temperature and target entropy are principled but not unique.
  Learning was robust to alpha falling about 25-fold, but other entropy targets were not
  tested, by design.
- Two memory-related interruptions were recovered with byte-identical reruns (`checks.txt`).

## Files

- `LITERATURE.md`, `METHODS.md`, `REPRODUCE.md`, `checks.txt`, `protocol.sha256`.
- Calibration: `calibration.csv`, `calibration_alpha.csv`, `calibration_temperature.csv`.
- Levels:
  - `levels_benchmarks.csv`, `levels_evaluation.csv` and `levels_td3_L4_reused.csv`;
  - `levels_gates.csv` (per seed), `levels_decisions.csv` and `levels_learns.csv`;
  - `levels_training.csv` and `levels_critic.csv`;
  - figures `levels_5000.png`, `levels_20000.png` and `levels_training.png`.
- Historical:
  - `financial_validation.csv`, `financial_final.csv`, `financial_summary.csv` and
    `financial_paired.csv`;
  - `financial_training.csv`, `financial_gradients.csv`, `financial_probe.csv` and
    `financial_rankings.csv`;
  - figures `financial_learning.png` and `financial_entropy.png`.
- Regression: full suite, 228 passed (`checks.txt`).
