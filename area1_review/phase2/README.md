# Area 1 | Environment checks

From the repository root run python3 -B area1_review/phase2/run.py with Python 3.12 and the dependencies in requirements.txt. This is a subset of the project pins with the platform build suffix removed from torch for Mac. The results ZIP contains dependency versions, file hashes, logs, synthetic replay and JSON metrics. An exit code of zero still requires checking the pytest summary for skips and the stress observations in checks.json.

## Scope

The first 160 synthetic observations supply 120 training and 40 validation rows. This preserves the development-only split ratio of the synthetic fixture. A separate check passes all 200 synthetic rows through financial.prepare to exercise the reserved split guard. No historical CSV is parsed. The runner checks local archive and snapshot hashes against EXP-003/METHODS.md if those files exist in the documented sibling directory.

- Independently compute pooled sample standard deviations, means and transformed features. Compare both splits to NumPy. Multiply prices and volume separately by eight beginning ten rows into validation. Require an observable change at or after the shock and identical earlier features.
- Remove all fields of SIM00 during validation. Compare the pilot coverage threshold of zero to the default 95% rule. Record any assets removed. Forward filling may preserve ordering while producing stale prices. Reverse the input columns and verify that misalignment is rejected or the data correctly aligned.
- Use the actual Env2 broker with experiments.execution.install in hold mode. Keep cash untouched or submit ten 7.5% weights on flat quotes. Require one delayed entry. Expected entry loss equals 750000 times (0.01/1.005 + 0.0002) under ask purchases, bid marking and proportional fees. Reconcile to 1e-6 account units. Separately compare two 32-step runs on variable prices.
- Flat prices intentionally exercise zero volatility. Accounting can pass while the raw reward is nonfinite. Count these observations and verify the financial pipeline rejects zero scale. Never fit or evaluate an agent on these inputs.

## Interpretation

PASS means the assertions for that case held. Coverage dependence and the count of nonfinite raw rewards are observations, not assertions of safety. The synthetic fixture is deliberately stressed. These experiments cannot establish historical leakage, reproduce market returns, or establish predictability. Changing future validation observations also does not test all forms of within-training look-ahead.
