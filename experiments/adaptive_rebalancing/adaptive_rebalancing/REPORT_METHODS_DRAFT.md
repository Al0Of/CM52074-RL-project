# Report material

Draft for Aya to check, rewrite in her own words and shorten. It contains no results.

## Methodology (draft, about 300 words)

We investigated whether disagreement between independently trained agents, together with the risk of the current holdings, can guide how far a portfolio should be rebalanced.
The method is a post-training execution rule: it uses the final policies of Study 1 without further learning.

Each ensemble contained three agents. The primary, homogeneous ensemble used one algorithm with three training seeds. Three heterogeneous ensembles combined DDPG, TD3 and SAC at matched seeds.
The target was the mean of the three proposed allocations. Disagreement was the mean pairwise total-variation distance between proposals. Portfolio risk was the annualised volatility implied by
the covariance of the preceding 63 daily returns, evaluated at the holdings after any pending order.

We compared single agents, the unmodified ensemble, and three adaptive rules: disagreement-aware, risk-aware, and both combined. These form a two-by-two ablation. The disagreement-aware rule took a partial step towards the target when disagreement was high.
The full rule differed only when current risk was high. In that case it accepted a move only if the move was estimated to reduce risk, choosing between the ensemble target and an equal-weight reference;
otherwise it held the portfolio and recorded this. High disagreement therefore did not imply inaction.

Thresholds were training-period quantiles, fixed before validation on 2022-2023. All ensemble rules shared the same proposals, first investment, execution delay, costs and limit on estimated borrowing; single agents were also re-run under that limit.
Fixed-frequency execution, a constant step of the same average size and random partial days controlled for the effect of simply trading less. We counted the days on which each component changed executed trades, and treated rarely active components as inconclusive. Sharpe ratio was the primary metric, reported with net growth, drawdown and turnover.
Paired differences were summarised with a block bootstrap over trading days.

*Update the numbers if a parameter changes. If you cite the idea of ensembles as an uncertainty estimate, Lakshminarayanan et al. (2017) on deep ensembles is a natural starting point: read and verify it before citing.
Do not claim that the method is new in the literature. If the team report also covers Vivek's volatility overlay, cite EXP-012 here and state the difference in one sentence.*

## What to include in a seven-page report

1. **Figure 4 (increments)**: the best single figure, because it shows what each component adds.
2. **Figure 3 (decisions)**: only if the risk branch acts often enough to be interesting.
3. **One table**: the primary ensemble's conditions with Sharpe, net growth, drawdown, turnover and cost.

Keep Figures 1 and 2 for the appendix or presentation.

## About 40 seconds, for the presentation (no performance claim)

> "Our agents can disagree, even when they are trained in the same way. I asked whether that disagreement can tell us how much to trade. When the three agents agree, the portfolio follows them.
> When they disagree, it moves only a small step. But not trading is also a decision, and it can be risky. So my method checks the risk of what we already hold.
> If that risk is high, it looks for a move that is estimated to reduce it, instead of simply waiting. I compare this with trading less at a constant rate, to see whether the method really recognises uncertainty."

## Questions you may be asked

- *Why not just trade less?* That is the matched constant control: same average step, no information about disagreement.
- *Is disagreement the same as uncertainty?* No. Agents can agree and all be wrong. It is a proxy.
- *Why is equal weight "safer"?* It is not assumed to be. Its estimated risk is calculated each time and compared.
- *Why three agents?* Those are the available trained seeds. Three gives only a coarse estimate of disagreement.
- *How is this different from Vivek's overlay?* His rule limits the volatility of the *proposed* portfolio with a fixed budget. Mine decides *how far to move*, using disagreement and the risk of what we *already hold*. The risk-only version is a control in my study.
- *What if the risk rule almost never acts?* Then the comparison is inconclusive, and I say so.
- *Did you retrain anything?* No. Only the execution of existing proposals changes.
