# EXP-012 — Covariance-aware volatility-budget overlay

## Why this is a separate contribution

The existing TD3 agent already has turnover and concentration actor regularisation. A second reward-penalty implementation would overlap with that work and require editing shared learning code. This experiment instead builds **on top of an unchanged policy**: it post-processes the action returned by any existing long-only, fully-invested agent.

## Method

At decision time, estimate a shrunk covariance matrix from the previous `lookback` rows of asset simple returns:

`Sigma = (1-a) S + a diag(S) + ridge I`

Compute the long-only global minimum-variance portfolio `w_min`. Given the agent's proposed action `w_agent`, search the line segment

`w(alpha) = (1-alpha) w_min + alpha w_agent`, `alpha in [0,1]`

for the largest alpha satisfying the annualised ex-ante volatility budget:

`sqrt(252 * w(alpha)' Sigma w(alpha)) <= target_volatility`.

If the original policy already satisfies the budget, it is unchanged. If the minimum-variance portfolio cannot meet the budget, return that portfolio and explicitly flag the budget as infeasible. During warm-up, pass the original action through unchanged.

## Integration without changing existing files

```python
from experiments.risk_overlay import VolatilityBudgetOverlay, RiskAwarePolicyAdapter

overlay = VolatilityBudgetOverlay(
    target_annual_volatility=0.18,
    lookback=60,
    min_observations=40,
)
policy = RiskAwarePolicyAdapter(agent, overlay, initial_past_asset_returns)

# Before env.step(): only past returns are in the covariance estimate.
result = policy.select_action(state, noise=False)
action_to_env = result.weights

# After env.step(): append the just-realised per-asset simple returns.
policy.observe_asset_returns(realised_asset_returns)
```

After the environment transition, append the newly observed asset returns to the history. Never include the current period's future return in the covariance estimate.

## Research question and hypotheses

**RQ:** Can a causal covariance-aware volatility budget reduce realised portfolio volatility and drawdown relative to the same frozen TD3 policy, and what return/turnover cost does it impose?

- H1: the overlay reduces estimated ex-ante volatility by construction whenever the budget is feasible.
- H2: realised volatility and drawdown may fall, but are not guaranteed to because covariance estimates are noisy and markets change.
- H3: the overlay may increase turnover and reduce returns; report both.

## Experimental arms

1. Frozen TD3 policy without overlay.
2. The same frozen TD3 policy with the volatility-budget overlay.
3. Optional sensitivity: annual volatility budgets 12%, 18%, 24%; use validation only to choose a setting.

Keep the checkpoint, data, dates, initial portfolio, execution mechanics, costs and seeds identical. Compare net wealth, annualised return/volatility, Sharpe, Sortino, maximum drawdown, turnover, commissions and spread. The final test must remain untouched until choices are frozen.

## Important limitations

- This is an ex-ante covariance control, not a guarantee of realised volatility or a formal CVaR/drawdown constraint.
- It assumes the caller supplies correctly aligned, causal asset returns.
- The base TD3 policy remains fully invested; this overlay does not add strategic cash.
- The current project's observation tensor contains normalised OHLCV features, not a clean return history. Supply a separate causal return buffer from the environment's price data; do not reinterpret normalised features as returns.
- The minimum-variance solver uses projected gradient descent and should be checked against a trusted convex solver for final reporting.
