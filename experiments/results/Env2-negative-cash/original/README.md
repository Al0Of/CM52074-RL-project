# Negative cash in the accepted Env2 smoke run

Decision pending group review. No execution change is included in the staged smoke infrastructure. The recorded checkpoint, actions and wealth remain unchanged.

The replay used the generated training portion of Env2-smoke-e110ac5.zip at local base e110ac5, upstream f296f36 and tradingenv 0.1.3. It checked the archive and internal checksums, then reproduced all 64 current broker closing wealth values and trade counts exactly. No test broker or learning was needed. From the repo root with the review ZIP in its parent, run the following in PowerShell with the extracted replay script path:

    Get-Content -Raw path/to/replay.py | .venv/Scripts/python.exe -B -

Every run starts with 1,000,000 cash. The exact original float32 target arrays went to env.step. The queue was checked on every step against the previous submission, starting with zero. In reserve cases the audit scaled the queued risky allocation only when it reached the execution request. The last submission never executed. No cash or wealth was edited. Peak exposure is the sum of absolute risky broker weights. Post is immediately after rebalancing. End is after price drift. Negative counts include every negative closing balance without rounding. Min fill is the lowest cash immediately after any individual trade.

| Sequence | Case | End peak % | Post peak % | Negative /64 | Min end cash | Min fill cash | Trades |
|---|---|---:|---:|---:|---:|---:|---:|
| recorded | free | 100.000013 | 100.000013 | 34 | -0.1270 | -54288.8140 | 630 |
| recorded | commission | 100.019936 | 100.020003 | 63 | -199.9851 | -54268.3174 | 630 |
| recorded | spread | 99.999998 | 99.999998 | 0 | 0.0149 | -43410.4989 | 630 |
| recorded | threshold | 107.685633 | 107.691599 | 33 | -76830.8085 | -76830.8085 | 107 |
| recorded | current | 104.595326 | 104.566176 | 21 | -45146.8183 | -51813.2017 | 104 |
| recorded | current_1pct | 104.307755 | 104.311861 | 12 | -42597.0091 | -43984.4882 | 104 |
| recorded | no_threshold | 100.020136 | 100.020204 | 1 | -199.9851 | -43397.2144 | 630 |
| recorded | buffer_only_order | 99.919427 | 99.919159 | 0 | 800.2149 | -42366.8883 | 630 |
| recorded | proposed | 99.919427 | 99.919159 | 0 | 800.2149 | 800.2149 | 630 |
| equal_rebalance | current | 100.020268 | 100.020269 | 34 | -200.1312 | -200.0000 | 12 |
| equal_rebalance | proposed | 99.919457 | 99.919160 | 0 | 800.2000 | 800.2000 | 630 |
| random_0 | current | 103.053771 | 103.052778 | 18 | -29067.7442 | -492480.2409 | 526 |
| random_0 | proposed | 99.918804 | 99.919160 | 0 | 800.2000 | 800.2000 | 630 |
| untrained_0 | current | 100.020258 | 100.020258 | 33 | -200.0261 | -199.9031 | 12 |
| untrained_0 | proposed | 99.919446 | 99.919151 | 0 | 800.2968 | 800.2968 | 630 |

Free disables fees, spread, threshold and financing markup. The next three cases each enable just the named setting. Current uses a 0.02% proportional commission, 1% quoted spread, 2% order threshold and 0.5% annual funding markup. Fixed fees are zero. Current_1pct scales risky weights by 0.99. No_threshold removes just the cutoff from current. Buffer_only_order additionally reserves 0.1% with the original fill order. Proposed also sells first. Benchmark sequences are equal rebalancing, seed-0 Dirichlet random and the initial seed-0 actor. Each was frozen across current and proposed conditions. Equal rebalancing is not buy-and-hold.

## Why it happens

At step 53, two trades executed. The omitted sales would have raised 69,877.98 and omitted purchases would have cost 15,517.75. Starting with the same pre-trade holdings and quotes, executing the full basket would have left 9,222.77 before fees. The actual cash identity was 9,222.77 - 69,877.98 + 15,517.75 - 9.36 = -45,146.82. The threshold leaves purchases unfunded. Commissions are a separate source of small deficits. The original float32 weights and arithmetic leave small residuals even without costs. Spread alone did not produce closing debt. The current run paid 7.69 in financing.

## Installed source trace

- tradingenv/env.py lines 251-272, 307-319 and 742-757 initialise the queue and rate, pop the delayed action, rebalance before the next market events and pass the fee schedule. Env2 leaves rate unset. The default rate quote is zero.
- spaces.py lines 153-173 and 264-267 pass absolute fractional weights. broker/allocation.py Weights._to_nr_contracts uses pre-cost NLV times target weight divided by acquisition price and multiplier. exchange.py lines 79-86 selects ask for buys and bid for sales. transmitter.py lines 359-364 builds quotes around the midpoint.
- broker/rebalancing.py lines 65-85 and 101-123 subtract existing units, then skip individual nonzero targets when the absolute imbalance valued at its trade-side quote is below margin times NLV. An exit to zero is exempt. Margin here is a trade threshold. The simulated assets have zero collateral margin and unit cash requirement.
- broker/broker.py lines 114-119, 143-175, 239-255 and 284-293 accrue interest, form the order list, process it sequentially, deduct commissions and signed trade cash and mark longs to bid. There is no available-cash rejection or automatic purchase resizing. Insolvency checks NLV. broker/trade.py lines 80-89 and broker/fees.py BrokerFees.commissions use execution notional. The reported spread is absolute quantity times multiplier times the full bid-ask difference. Do not subtract it again.
- broker/broker.py lines 319-335 compound interest on prior cash over elapsed years. With zero rate, positive cash earns zero and negative balances incur the markup. Temporary intra-basket deficits are distinct from carried debt.

## Recommendation

For this fractional long-only contract, use zero threshold, a 0.1% execution reserve and sell-before-buy ordering for every policy. The 1% reserve alone fails. With no skipped orders, nonnegative starting cash and positive prices, full target cost at asks is at most 0.999 times pre-trade NLV up to rounding. Retained units are marked at bid, so they cannot increase this bound. Sales are bounded by starting NLV and purchases by the ask budget. Fees therefore cost at most 0.0002 times 1.999 times NLV, less than the reserve. Selling first avoids interim overdrafts. Recheck the bound if fixed fees, costs, lot constraints or shorting change.

This alters turnover substantially. Recorded trades rose from 104 to 630, commissions from 686.68 to 1,478.22. If the group retains the threshold, the reliable alternative is to execute eligible sales first and size the remaining purchases to actual available cash including fees. That alternative was not tested. Do not treat either rule as approved.
