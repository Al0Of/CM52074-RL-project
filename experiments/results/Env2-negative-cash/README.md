# Env2 negative cash and execution costs

> **In simple words**
>
> - **Question:** Does the simulator let the agent spend money it does not have?
> - **What we found:** Yes. In one test the agent held 104.6% of its wealth in stocks and cash fell to about -45,000. Some sales were skipped for being too small, while purchases still went through.
> - **What it means:** Our runs now sell first, then shrink purchases to fit the cash available. The shared simulator was not changed.

Decision pending group agreement. This is an isolated execution comparison using generated prices. No model was trained. The shared environment and broker source were left unchanged.

## Original finding

The accepted broker run reached 104.5953% risky exposure at step 53. The broker skipped 69,877.98 of sales and 15,517.75 of purchases under its 2% per-order threshold. Cash reached -45,146.82. A 1% reserve with that threshold still allowed 104.3078% exposure. See [original report](original/README.md), [original script and configurations](original/replay.py) and [raw output](original/output.txt). Those three files are preserved from Env2-cash-audit-e110ac5.zip. Its final paragraph describes the state before the follow-up.

## Follow-up

Both rules use 1,000,000 initial cash, a 1% bid-ask spread, 0.02% proportional commission, zero fixed fees, 0.5% annual markup, fractional shares and a one-step delay. Every request was checked against the preceding submission. The initial request was cash, leaving 63 executions of delayed targets over 64 steps. The last submission stayed pending.

- **Reserve** disables the threshold, scales the incoming risky allocation by 0.999 and executes sales first. Results matched the original audit for all four sequences.
- **Threshold** retains the native 2% eligibility filter and no fixed reserve. The broker builds its order list up front. The experiment projects available cash after all eligible sales, including their fees, and verifies that amount against live cash before the first purchase. It executes sales first. If eligible purchases exceed available cash, all buy quantities are multiplied by the same fraction, available cash divided by total ask cost including commissions. Trade objects and fees are recomputed. No second threshold is applied to the resized orders. No purchase is made if available cash is within the absolute tolerance of zero and insufficient. This calculation assumes zero fixed fees and the current proportional fee model.

Both rules passed every post-fill, post-rebalance and step-end cash check at an absolute tolerance of 1e-7 account units. No recorded cash or wealth was clipped. The lowest threshold-rule balance was -7.28e-11. Across the recorded, equal, random and untrained paths the threshold rule constrained buys on 13, 1, 18 and 1 steps respectively. The lowest reserve-rule fill balance was 800.20.

| Frozen path | Rule | Peak % | Turnover x | Fills | Commission | Spread reported | Execution loss | Error % | Final wealth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| recorded | reserve | 99.9194 | 7.517 | 630 | 1478.22 | 73863.27 | 43167.31 | 1.025 | 974272.24 |
| recorded | threshold | 100.0000 | 2.889 | 89 | 574.29 | 28666.29 | 19730.99 | 4.577 | 994582.82 |
| equal_rebalance | reserve | 99.9195 | 1.575 | 630 | 314.57 | 15679.39 | 13059.05 | 1.073 | 1002825.02 |
| equal_rebalance | threshold | 100.0000 | 1.041 | 12 | 208.27 | 10365.67 | 10156.53 | 3.205 | 1008314.43 |
| random_0 | reserve | 99.9188 | 59.343 | 630 | 10168.91 | 508409.10 | 268022.55 | 0.602 | 737186.73 |
| random_0 | threshold | 100.0000 | 58.155 | 526 | 9979.25 | 498926.01 | 263101.94 | 1.509 | 739954.27 |
| untrained_0 | reserve | 99.9194 | 1.587 | 630 | 316.84 | 15792.72 | 13117.68 | 1.073 | 1002607.26 |
| untrained_0 | threshold | 100.0000 | 1.040 | 12 | 208.11 | 10357.92 | 10156.37 | 3.224 | 1007953.15 |

Peak is maximum step-end gross risky weight. Turnover sums absolute buy and sell notionals divided by each rebalance's pre-trade wealth, including entry. Error is mean half-L1 distance in percentage points between the original delayed target and immediate post-trade weights, including residual cash and excluding the initial cash step. The same unscaled target is used for both rules.

Execution loss sums broker net liquidation value immediately before minus immediately after each rebalance, before the next price move. It includes commissions. The separate spread figure is the broker's full quoted spread times absolute traded units. It is not an additional debit from wealth. Existing long positions are already marked at bid. Do not add these columns together.

The threshold saved costs and increased target error on every path. Its higher final wealth on this one generated path does not establish superior expected performance. If the group keeps the 2% filter, the proportional rule resolves the tested borrowing problem. If allocation fidelity takes priority, the reserve tracked targets more closely. Neither is active in shared code.

## Reproduce

From the repository root with the project environment and tradingenv 0.1.3, run

```powershell
.venv/Scripts/python.exe -B experiments/results/Env2-negative-cash/compare.py
```

[Full-precision comparison](comparison.jsonl) was produced at local commit 220dd30853e191c54345a8b08b58667a8985e270, upstream f296f36. The comparison reads only local files. It checks the archived reserve results, one-step queue, sale ordering, affordability and cash throughout execution. No test environment is built.

The [generated CSV](generated.csv) is the accepted seed-2026 snapshot from Env2-smoke-e110ac5.zip. [Frozen actions](actions.json) store original dtypes and all four 64-by-10 paths. Recorded targets came from smoke/train/steps.jsonl. The other sequences use equal rebalancing, NumPy seed-0 Dirichlet draws and the seed-0 untrained actor with the original preprocessing and previous actions. Equal rebalancing is not buy-and-hold. The original audit script separately requires the accepted smoke ZIP beside the repository to verify its checksum and reconstruct its inputs.
