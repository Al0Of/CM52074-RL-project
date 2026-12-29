# Reference run on Linux CPU

Base b15ca1e plus ed2d4ee Area 1 files. Python 3.12, torch 2.10.0+cpu, TradingEnv 0.1.3, pandas 3.1.2, NumPy 2.6.0, pandas_market_calendars 5.7.3. Mac requirements target the repository versions of NumPy and pandas_market_calendars instead. Compare outcomes and inspect discrepancies. The reference run passed seven original tests, thirteen existing integration tests and eight diagnostic cases. Existing integration tests emitted 145 pandas deprecation warnings.

| Probe | Observation |
|---|---|
| Normalisation | Maximum absolute discrepancy 4.44e-16 |
| Future prices and volume | No change in training or the first ten validation rows. Both shocks changed subsequent inputs |
| Missing asset | Default coverage removed SIM00 from training. Pilot coverage kept training identical but carried the last price through 40 missing rows |
| Reversed columns | Adapter rejected an order mismatch |
| Cash | No trades. Final value 1,000,000 |
| Flat quotes | Entry loss 7,612.686567. Final value 992,387.313433. Raw rewards nonfinite on 31 of 32 steps |
| Repeated synthetic path | Identical 32 steps, ending at 1,002,841.189398 |
| Financial runner | Positive synthetic scale 0.01205255 on varying prices. Zero scale rejected on flat prices |

The coverage issue arises when applying selection across the entire input period. Use a fixed eligible universe for historical comparisons and report missing bars before filling. Verify positive reward scale before direct Env2 use. The historical runner already guards the scale. No evidence here requires discarding historical results.
