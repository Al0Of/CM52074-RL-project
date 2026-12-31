# Integration with Study 1 and the team's work

## 1. Exact dependencies

| Item | Value |
|---|---|
| Repository state | commit `688cc1b` (branch `aya/generalisation-robustness`), which contains SimulatedData `fc786f1` |
| Training-code hash | `929dc220e576fc8f7ed3fdd41fc40d8912b2e30086ddd78e7d87fd156b76abfd`; every run's `run.json` must contain the same value |
| Imported from Study 1 | `agents.load_policy`, `episode.run` and `evaluate`, `metrics`, `benchmarks`, `data`, `config`, `study.check_runs`, `study.check_snapshot` |
| Imported from the library | `tradingenv` broker, through Study 1's environment |

Study 2 adds one folder, `experiments/adaptive_rebalancing/`. Study 1's hashes cover only named files outside it, so a running study can still resume.
`verify-study1` compares 36 files with commit `688cc1b`, and also reports files *added* to Study 1's folder.

## 2. Files needed from Study 1 (read only)

    /content/drive/MyDrive/rl_study1/dev_2016_2023.csv and .manifest.json
    /content/drive/MyDrive/rl_study1/study/protocol.json
    /content/drive/MyDrive/rl_study1/study/runs/<run_id>/
        run.json, complete.json
        policies/epoch_048.pt
        evaluation/epoch_048/settings.json, summary.csv, weights.csv

**Nine runs of the chosen training mode** are needed: DDPG, TD3 and SAC at seeds 0, 1, 2. Runs are found by their metadata, not by folder name.

## 3. Checks before a checkpoint is used

Complete; SHA-256 equal to the recorded one; policy and `run.json` describe the same run; same training code; settings equal to Study 1's protocol file **and** to the agreed list
(gamma 0.99, 48 epochs, batch 64 and so on, in `study1.py`); genuine prices; evaluated by Study 1; one run per cell. Study 1's own `check_runs` is then applied to the group.
Finally, each member must reproduce Study 1's saved metrics and daily weights within 1e-5.

If a real run is refused because a setting differs from the agreed list, do not edit the list to make it pass. Find out which record is right.

## 4. Main and Arvin updates reviewed on 29 December 2026

**main (`d9d79b1`)** adds only a `videos` folder. No implication.

**Arvin's `area1-diagnostics` (`d06c7b8`)** adds only `environment_validation/`. It validates `scripts/Env2.py`, while Studies 1 and 2 use the notebook's `Enviroment` class.
Its results support the shared accounting ideas but are not a direct validation of our environment.

| Arvin's finding or check | Use in Study 2 |
|---|---|
| Missing quotes filled forward hide losses and can lower or raise measured volatility | **Most relevant.** Stale prices would mislead the risk estimate. `calibrate` and `validate` report missing values and the longest run of unchanged closes. Report the finding as Arvin's |
| Future price shocks must not change earlier features | same idea applied to our covariance and daily decisions |
| Reordered assets must be rejected | same idea applied to member proposals |
| Flat prices give a zero reward scale | our risk estimate returns zero without failing |
| Accounting under constant prices | not repeated: Study 1 already tests the same entry cost |
| Cost and benchmark comparison on EXP-009B | not used: it belongs to Arvin's and Zongyang's areas |

No code was copied from that branch. The controls that overlap with Zongyang's work (equal weight, holding) are reference lines here, not contributions.

## 5. Vivek's EXP-012 (branch `exp-012-volatility-overlay`, `e738ff0`)

The branch adds three files: `experiments/EXP-012_covariance_risk_overlay.md`, `experiments/risk_overlay.py` and `tests/test_risk_overlay.py`. It contains a method and tests, but no results yet.

**His method.** Take the action of one frozen policy. Estimate a shrunk covariance from the last 60 returns. If the *proposed* portfolio exceeds an annual volatility budget, blend it towards the long-only minimum-variance portfolio, just enough to meet the budget.

| | Vivek, EXP-012 | Aya, Study 2 |
|---|---|---|
| Question | can a volatility budget reduce realised volatility and drawdown? | can disagreement and current risk decide how much to rebalance? |
| Risk is measured on | the proposed action | the current holdings, after the pending order |
| Trigger | a fixed budget, such as 18% | a quantile calibrated on the training period |
| Response | continuous blend, as small as needed | one fixed partial step, or hold |
| Lower-risk reference | minimum-variance portfolio | equal weight, chosen only if estimated to reduce risk |
| Model disagreement | not used | central |
| Policies | one frozen TD3 | three-member ensembles |

**Shared ground, to state openly in the report.** Both are post-training rules that use a trailing covariance. The *risk-only ablation* is the part of Study 2 closest to his work. It is a control for isolating disagreement, not a competing
risk-overlay contribution. Covariance-based risk control should be presented as Vivek's area. The minimum-variance reference is his, and Study 2 does not use it.

**Optional comparator.** `overlay.py` loads his file unmodified, after checking its hash, and applies it to our ensemble target. His file is **not** in our package. To use it, in the Study 2 clone only:

    git show origin/exp-012-volatility-overlay:experiments/risk_overlay.py > experiments/risk_overlay.py

Then approve `vivek_overlay` = on. Ask Vivek first, and agree the budget with him: 0.18 is only the example in his note. Report it as "Vivek's overlay applied to the Study 2 ensemble", because it is not his EXP-012 experiment.
It runs with our entry, delay, costs and borrowing limit, and with his lookback of 60 and minimum of 40 observations.

**Checks made on his code (information for him, nothing changed).** His 8 tests pass. His note recommends checking the minimum-variance solver against a trusted one: on 58 covariance matrices from the surrogate prices, it agreed with SciPy's SLSQP to
within 0.000001 in every weight.

## 6. Contract for a future final evaluation (NOT ACTIVE)

There is no command for 2024-2025, and the data loader refuses any snapshot that reaches 2024. If the team approves a final test, it should be a separate, reviewed addition that:

1. records written team approval and the SHA-256 of `frozen.json` before downloading anything;
2. uses the same policies, thresholds, code and ten tickers, with nothing recalibrated;
3. keeps the training-period normalisation, and fails if a ticker is missing instead of dropping it;
4. appends 2024-2025 prices to the frozen snapshot, and checks that the 2016-2023 part is unchanged, so that windows and covariances have history;
5. decides in advance which conditions are run, and runs them once;
6. reports every condition, whatever the result.
