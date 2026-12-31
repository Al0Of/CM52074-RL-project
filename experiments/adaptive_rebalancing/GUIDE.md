# Execution guide

The notebook `study2_colab.ipynb` contains these steps. Run its cells one at a time.

> **Protect Study 1.** Do not unzip this package into the Colab session that is training, and do not run Study 2 there. A second Colab session
> may count against your account's limits, so the safest choice is to wait until Study 1 finishes, or to run part 1 on your own computer.

## Part 1. Any time (no Study 1 result needed)
1. Put `adaptive_rebalancing.zip` in `MyDrive/rl_study2/` and run the setup cell. It makes a separate clone at commit `688cc1b`.
2. Run the tests. 48 should pass and 1 should be skipped (it needs Vivek's optional file).
3. Run `verify-study1`. It should print `"ok": true`.
4. Run `rehearse`. It uses fake policies and fake prices, so ignore the size of the numbers. Look at the tables and figures to learn how to read them.

## Part 2. After Study 1 finishes
5. `checkpoints` lists the 18 runs. Study 2 needs the **nine runs of one training mode** in state `ok` (three algorithms x three seeds).
6. Confirm the proposed primary configuration (DDPG, permuted) with the team, **before** any Study 2 validation result exists.
7. `init`, then `approve` each setting. Without `--value` you accept the proposed value. With `--value` you change it.
8. `calibrate`. It uses 2016-2021 only. Read two things:
   - on how many days did the risk branch change the **executed trades**? If this is rare in training, expect an inconclusive result.
   - any `WARNING` about saturated disagreement.
   You may still change settings at this point and calibrate again, because no validation result has been seen.
9. `freeze`. After this, nothing can be changed in this folder.
10. `validate`, then `analyse`.
11. Stop and review with the team. The final test is a separate, later decision.

## How to read the results
- **Risk awareness** (Condition 4 - Condition 3) is your main contribution.
- **Full method vs matched constant step** shows whether the method does more than trade less.
- **Disagreement given risk** (Condition 4 - risk only) shows what disagreement adds when risk is already used.
- Read the `activity` table **before** the Sharpe ratios. If a component changed few executed trades, its comparison is *inconclusive*, not evidence of no effect.
- In the `borrowing` table, *estimated* is the rule's expectation when it sent the order, and *realised* is what happened. 2% limits only the first.
- Use `individual_funded_mean`, not `individual_mean`, when comparing single agents with ensembles.

## Messages

| Message | Meaning |
|---|---|
| `required Study 1 checkpoints are not ready` | the message lists each run and its state; wait for it, or let Study 1 resume it |
| `Study 1 source differs from commit` | a Study 1 file changed or a file was added to its folder; use a clean clone |
| `saved evaluation is not reproduced` | the loaded policy does not give Study 1's result; stop and investigate |
| `not approved yet` | approve the listed settings |
| `settings changed after calibration` | run `calibrate` again |
| `inputs differ from the frozen protocol` | checkpoints, prices or code changed after freezing |
| `inconclusive: ... undefined` | a Sharpe ratio could not be calculated, usually because volatility was almost zero. Inspect that condition; it is not a negative result |
| Interrupted | run the same command again; finished conditions are skipped |
