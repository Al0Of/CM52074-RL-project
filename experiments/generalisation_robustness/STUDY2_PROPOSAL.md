# Study 2 (proposal only): risk- and uncertainty-aware adaptive rebalancing

**Status: not implemented. No code, no training and no results.** The risk measure and protocol will be fixed after Study 1 validation results.

## Question
Can disagreement between independently trained agents, alone or combined with current portfolio risk, decide *how much* to rebalance?

## Configurations (one algorithm, selected from Study 1)
1. Original trained agent.
2. Rebalancing size adapted to disagreement between the independently trained agents.
3. Rebalancing size adapted to disagreement **and** current portfolio risk.

No new training is needed: the three seeds of the selected Study 1 cell are the agents.

## Principle
High disagreement does **not** automatically mean keeping the current portfolio, because that portfolio may itself be risky.

| | Low current risk | High current risk |
|---|---|---|
| **Low disagreement** | follow the agents | follow the agents |
| **High disagreement** | move less | do not simply hold: move towards a safer reference |

## Decisions to make after Study 1
- **Algorithm:** the selection rule, written down before looking at Study 2 results.
- **Disagreement:** for example, mean pairwise distance between the agents' proposed weights. With three agents this is a coarse estimate.
- **Risk:** for example, trailing volatility of the held portfolio, or drawdown from its peak. Past data only.
- **Safer reference:** equal weight, inverse volatility or part cash.
- **Thresholds:** set on training data, not on validation results.

## Design issue to settle first
Configuration 1 is one agent, while 2 and 3 use several. A gain in 2 could come from *averaging* the agents rather than from *adapting* to disagreement.
Options: apply all three configurations to the same averaged target, or adapt each agent's own target and use the others only to measure disagreement.
Both keep three configurations.

## Link to Study 1
The execution-frequency test shows what *fixed* slower rebalancing achieves. If weekly or monthly execution already gives the same improvement as an adaptive rule,
the benefit comes from trading less, not from recognising uncertainty. Adaptive rules should therefore be compared with the best fixed frequency.
