# Study 2 protocol

Version 2.1, 30 December 2026. **No real evaluation has been run.** Section 10 lists the changes.

**Approval status: provisional.** Aya agreed the proposed values in section 6 on 30 December 2026, including the 20-day minimum, with Vivek's comparator disabled. They become approved only when recorded with the `approve` command in the study folder.

## 1. Question and hypotheses

Can model disagreement and current portfolio risk improve risk-adjusted performance while reducing unnecessary trading?

- **H1** Combining independently trained agents improves stability relative to single agents.
- **H2** Disagreement-aware rebalancing reduces turnover and cost while preserving useful performance.
- **H3** Adding current portfolio risk improves the risk-return trade-off relative to disagreement alone. *(main hypothesis)*
- **H4** Homogeneous and heterogeneous ensembles respond differently. *(secondary, descriptive)*

These are hypotheses. Mixed or negative results will be reported.

## 2. Conditions

| Condition | Rule |
|---|---|
| 1a Individual agents, original | each member alone, exactly as in Study 1; kept for reproducibility |
| 1b Individual agents, matched | the same proposals under the ensembles' borrowing limit; **used for the ensembling comparison** |
| 2 Ensemble | move fully to the mean of the three proposals |
| 3 + disagreement | as 2, but only a partial step when disagreement is high |
| Ablation: risk only | Condition 4 with the disagreement component switched off, everything else identical |
| 4 + disagreement + risk | as 3, but a different decision when current risk is high |
| Control: weekly, monthly | the ensemble target on every 5th or 21st day |
| Control: constant step | the same partial step every day |
| Control: matched constant step | a constant step equal to Condition 3's *average* step in training |
| Control: random days | partial steps on random days; 20 draws, primary ensemble only |
| Diagnostic: shuffled days | Condition 3's own validation days in random order; off by default, **not a strategy** |
| Optional external comparator | Vivek's volatility-budget overlay (EXP-012), off by default; see section 5 of INTEGRATION.md |

For 1a and 1b, the mean is a mean of three separate *results*, not the result of an averaged portfolio.

**The four ensemble rules form a 2 x 2 design:**

| | No risk information | With risk information |
|---|---|---|
| **No disagreement information** | 2 Ensemble | Risk only |
| **With disagreement information** | 3 + disagreement | 4 Full method |

- 4 - 3 = what risk adds. *(primary comparison)*
- 4 - risk only = what disagreement adds when risk is already used.
- (4 - 3) - (risk only - 2) = interaction: do the two components help or hinder each other? Descriptive only.

**Random days.** Each validation day is drawn independently, with the high-disagreement frequency of the *training* period and seeds 20260000 to 20260019. This could be run in real time.
The shuffled-days diagnostic could not, because it needs the number of high-disagreement days in the whole validation period. It can only help to explain a result afterwards.
Two limits: random days do not cluster in time as disagreement does, and with 20 draws the finest possible statement is "higher than all 20".

**Ensembles**, all in one training mode: one homogeneous (three seeds of the primary algorithm), and three heterogeneous (DDPG + TD3 + SAC at seeds 0, 1, 2).

## 3. Mathematics

For member proposals w1, w2, w3 (long-only, summing to one):

- **Ensemble target** E = (w1 + w2 + w3) / 3
- **Disagreement** D = mean over pairs of 0.5 * sum|wi - wj|. D is the average share of the portfolio on which two agents differ: 0 = identical, 1 = no asset in common.
  It is a proxy for uncertainty, not a probability of being wrong.
- **Risk** R(w) = sqrt(252 * w' S w), where S is the sample covariance of the last 63 daily returns dated *strictly before* the decision day. Cash adds no risk.
- **Partial step** P(X) = (1 - a) * c' + a * X, where c' is the current risky portfolio rescaled to sum to one.

*Example.* If two agents hold only AMD and the third only MMM, the pair distances are 0, 1, 1 and D = 0.67. If 0.67 is above the threshold and a = 0.25, the portfolio moves a quarter of the way to E.

## 4. Decision rule of Condition 4

```
if first decision (or less than half invested):  buy E                      # the same entry in every ensemble condition
if R(c) is not high:                             use Condition 3
        D not high -> E        D high -> P(E)
else (current risk is high):
    if D not high and R(E) < R(c):               E
    best = lower-risk of P(E) and P(S)           # S = equal weight
    if R(best) < R(c):                           best
    else:                                        hold, and record "no candidate reduces risk"
```

```mermaid
flowchart TD
    A[Three frozen agents propose weights] --> B[Ensemble mean E, disagreement D]
    H[Actual holdings after the pending order: c] --> C{Is estimated risk of c high?}
    B --> C
    C -- No --> D{Is D high?}
    D -- No --> E1[Move fully to E]
    D -- Yes --> E2[Partial step to E]
    C -- Yes --> F{D low and E less risky than c?}
    F -- Yes --> E1
    F -- No --> G{Does a partial step to E or to S reduce risk?}
    G -- Yes --> E3[Take the lower-risk partial step]
    G -- No --> E4[Hold and record the reason]
```

**Why this shape**
- The risk-only ablation is literally the same function with a disagreement threshold that can never be exceeded.
- Conditions 3 and 4 are identical unless risk is high, and use the same step size. Their difference is therefore the effect of the risk information alone.
- With high risk, no order is placed that is *estimated* to raise risk. Holding is chosen only after comparison with two alternatives.
- R of a candidate is computed on what the broker would really hold afterwards, including the 2% no-trade threshold, not on the target on paper.
- "Estimated" matters: past covariance does not guarantee lower future risk.

## 5. Execution details that were verified

1. **Delay.** The order decided on day t executes at the close of day t+1. When the agent decides on day t, the broker does not yet show yesterday's order.
   Using those holdings would undo or repeat it. The rule therefore uses holdings *after* the pending order. This is computed exactly; tests match the broker to 2 parts in a million.
2. **Skipping.** A skip suppresses the broker's trades. Resubmitting the old weights would trade, because prices drift. A test shows both behaviours.
3. **Shadow proposals.** Study 1 agents see market data and *their own previous proposal*, never their holdings. Each member therefore keeps its own proposal history,
   identical in all conditions. Only execution differs. *Limitation:* the agents do not know that their advice was only partly followed.
4. **Borrowing.** The broker applies the 2% threshold to each asset separately. A purchase can execute while several small sales are skipped, so cash turns negative.
   In a rehearsal, small constant steps borrowed up to 14% of wealth, which is hidden leverage. A safeguard therefore cuts purchases when an order is *estimated* to borrow more than 2%.

   | Quantity | Meaning |
   |---|---|
   | Estimated order-time borrowing | what the rule expects of its own order, at the prices of the decision day |
   | Realised borrowing | the broker's negative cash after execution, one day later |

   **2% is not a cap on realised borrowing.** Prices move before execution, so planned sales can fall below the threshold. The safeguard also stops purchases without selling to repay existing borrowing.
   In the surrogate rehearsal, realised borrowing reached 6.1% and was above 2% on up to 164 of 445 days, depending on the condition. Both quantities are reported for every condition.
   The safeguard applies equally to all ensemble conditions and to the matched individual agents (1b). Only the original individual results (1a) and the static benchmarks run without it.
5. **Little history.** Only the first few training days lack 63 earlier returns. Condition 4 then behaves as Condition 3 and records it. Validation is not affected.

## 6. Parameters

**Fixed by Aya's specification:** three members, equal-weight mean, mean pairwise total variation, final-epoch policies, greedy actions, calibration on 2016-2021, validation on 2022-2023, four main conditions.

**Provisional, to approve or change:**

| Setting | Proposal | Reason |
|---|---|---|
| `primary_algorithm`, `primary_mode` | DDPG, permuted | Study 1's original reference experiment, chosen for that role and not for its performance |
| `disagreement_quantile` | 0.75 | the rule acts on about a quarter of training days |
| `risk_quantile` | 0.75 | same logic, on the unmodified ensemble's own holdings |
| `adjustment_step` | 0.25 | clearly smaller than a full move; much smaller steps are mostly blocked by the 2% threshold |
| `risk_window` | 63 | about three months: a compromise between noise and speed |
| `safer_reference` | equal_weight | simple; alternative: inverse_vol |
| `min_risk_reduction` | 0 | any estimated reduction counts |
| `order_borrowing_limit` | 0.02 | on the *estimated* borrowing of an order; equal to the environment's trade threshold; 1 = off |
| `random_days_draws` | 20 | primary ensemble only |
| `retrospective_permutations` | 0 | diagnostic only |
| `min_active_days` | 20 | fewer days of changed trades = inconclusive (section 7) |
| `vivek_overlay`, `overlay_volatility` | off, 0.18 | optional comparator; 0.18 is the example in Vivek's note |
| `primary_metric` | sharpe | Study 1's definition, risk-free rate 0 |
| `growth_tolerance` | 0.01 | acceptable loss of net growth per year |
| `bootstrap_block`, `bootstrap_draws` | 21, 2000 | one month blocks keep short-term dependence |

Thresholds are calibrated separately for each ensemble, because different ensembles have different normal levels of disagreement.

## 7. Proposed primary metric and success criteria

**Primary comparison:** Sharpe ratio of Condition 4 minus Condition 3, on the primary homogeneous ensemble, on the same days.

**Step 1: was the method really tested?** A high-risk day does not matter if both rules place the same order. On every day, the full method is therefore compared, from the same holdings, with what it would do without risk information. We report:
- days on which the *decision* changed;
- days on which the *executed trades* changed, measured at the actual execution prices and after the 2% threshold;
- the number of separate episodes, because ten days in one market fall are not ten independent pieces of evidence.

If executed trades changed on fewer than `min_active_days` days, the verdict is **inconclusive**, whatever the Sharpe ratio. This is not evidence of no effect. The same count is reported for the disagreement component.
The value 20 (about 4.5% of 444 days) is a judgement, not a statistical result, and must be fixed before validation.

**Step 2: verdict**

| Verdict | Requirement |
|---|---|
| Inconclusive | the risk branch changed too few executed trades, **or** the Sharpe difference or its interval is undefined, **or** Sharpe is higher but a supporting criterion is undefined and none failed |
| Supported | higher Sharpe, interval above zero, and all supporting criteria |
| Suggestive | higher Sharpe and all supporting criteria, but the interval includes zero |
| Mixed | higher Sharpe, but a supporting criterion failed |
| Not supported | Sharpe not higher |
| Contradicted | Sharpe lower, with the whole interval below zero |

**Supporting criteria:** net log growth at most 0.01 per year lower; maximum drawdown not deeper; Sharpe higher than the matched constant step.
**Always reported, without pass or fail:** change in cost and turnover, and the interval for net log growth. Costs are already inside Sharpe and growth, so a separate cost test would count them twice.

Intervals are 95% paired circular block bootstrap intervals over days. Every verdict is printed by the code, including negative ones, and all conditions are reported.

**Undefined values.** As in Study 1, Sharpe is undefined unless annualised volatility exceeds 0.1%. The bootstrap uses the same rule. If the Sharpe ratio is undefined in any bootstrap draw, the interval is undefined, because dropping those draws would bias it; their number is reported.
A mean that includes an undefined run is also undefined. An undefined number is never counted as a failed criterion. Fully invested portfolios should not normally reach this case.

## 8. What the evidence can and cannot show

- The homogeneous ensemble is **one** portfolio on **one** two-year history, not three replicates. Its comparisons are descriptive, with intervals for daily sampling noise only.
- The three heterogeneous ensembles are repeated *training* outcomes on the same history. Differences from the homogeneous one mix diversity with algorithm quality.
- In permuted training, a seed changes both the network and the synthetic paths.

## 9. Limitations to discuss

1. **The primary configuration is not completely free of selection.** It is fixed by its role as the reference, not by Study 1's results. However, it became the reference because Chris saw promising *validation* rewards with it, on the same 2022-2023 period. Only the final test is fully independent.
2. **Disagreement can saturate.** If agents each hold one stock, D is often exactly 1 or 0, and a quantile threshold cannot separate days. In the rehearsal the homogeneous threshold was 0.998. Calibration warns about this.
3. **Limited power to reduce risk.** The agents must stay fully invested, so the rule can diversify but cannot leave the market. In a general fall, all candidates are risky.
4. **The absolute risk threshold partly measures the market.** High-risk days in 2016-2021 will concentrate in 2020. If 2022-2023 is calmer or rougher, the branch may act rarely or often.
5. **Calibration on the training period.** The agents may agree more, or less, on data they learned from. This matters most for historical training.
6. **Noisy covariance.** 63 days for ten assets is a rough estimate.
7. **The 2% threshold makes small steps uneven.** Some partial orders trade nothing. Their share is reported.
8. **Repeated comparisons.** The study reports many contrasts. Only one is primary. The others are exploratory and should not be searched for the best result.

## 10. Changes (all before any real evaluation)

**Version 2.1.** The bootstrap Sharpe now uses Study 1's minimum volatility. Undefined or non-finite primary metrics give an inconclusive verdict instead of "not supported". Regression tests added. No setting changed.

**Version 2, compared with version 1**

1. Risk-only ablation added, giving a 2 x 2 design.
2. Individual agents also run under the borrowing limit; the ensembling comparison now uses these. Study 1's originals are kept.
3. Estimated and realised borrowing separated; 2% is no longer described as a cap.
4. Random days now use the training-period frequency and fixed seeds. The old version, which used the validation frequency, is a diagnostic and off by default.
5. Component activity measured on real executions; an "inconclusive" verdict added, together with "mixed" and "contradicted".
6. DDPG with permuted data proposed as primary, with the reason recorded. Still provisional.
7. Bootstrap intervals added for net log growth and for comparisons with a mean of several runs.
8. Vivek's overlay supported as an optional, credited comparator.
