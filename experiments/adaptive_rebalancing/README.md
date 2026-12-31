# Study 2: uncertainty- and risk-aware adaptive rebalancing

A **post-training execution rule**. It combines three frozen Study 1 agents and decides each day how far to move the portfolio, using
their disagreement and the estimated risk of the current holdings. No agent is trained or changed, and no Study 1 or team file is edited.

**Status:** framework built and tested on surrogate prices. No real result exists. 2024-2025 data are not accessed, and no command for them exists.

| Read | For |
|---|---|
| [GUIDE.md](GUIDE.md) | step-by-step execution |
| [STUDY2_PROTOCOL.md](STUDY2_PROTOCOL.md) | hypotheses, conditions, mathematics, pseudocode, flowchart, parameters, success criteria, limitations |
| [INTEGRATION.md](INTEGRATION.md) | dependencies on Study 1, checkpoint paths, team updates reviewed, contract for the final test |
| [REPORT_METHODS_DRAFT.md](REPORT_METHODS_DRAFT.md) | methodology draft, figure advice, 40-second explanation |
| [AI_USE_LOG.md](AI_USE_LOG.md) | AI assistance, with sections for Aya to complete |

## Commands

Run from the repository root (Study 1 commit `688cc1b`) with this folder unzipped into it. `AR` means `python -m experiments.adaptive_rebalancing`.

    python -m pytest -q -p no:warnings experiments/adaptive_rebalancing/tests   # 49 tests, about 4-8 minutes
    AR verify-study1                                                             # Study 1 files unchanged?
    AR rehearse --out runs/s2_rehearsal                                          # whole pipeline, fake policies and prices

    AR checkpoints --study1 S1                                                   # which Study 1 runs are ready?
    AR init --study2 S2
    AR approve --study2 S2 --setting NAME [--value VALUE] --by "NAME, DATE"      # once per setting
    AR calibrate --study2 S2 --study1 S1 --snapshot PRICES                       # 2016-2021 only
    AR freeze --study2 S2 --by "NAME"
    AR validate --study2 S2 --study1 S1 --snapshot PRICES                        # 2022-2023
    AR analyse --study2 S2

## Files

| File | Role |
|---|---|
| `study1.py`, `study1_lock.json` | read-only checkpoint adapter; hashes of 36 Study 1 and team files |
| `portfolio.py` | disagreement, covariance, risk, exact prediction of what the broker will do |
| `rules.py` | the decision rules, as pure functions |
| `simulate.py` | connects a rule to Study 1's episode loop; decision log; which component changed each trade |
| `overlay.py` | optional loader for **Vivek's** unmodified EXP-012 file, which is not included |
| `protocol.py`, `experiment.py` | settings and approvals; calibration, freezing, validation |
| `analysis.py`, `plots.py` | tables, paired contrasts, criteria, four figures |
| `fixtures.py`, `tests/`, `evidence/` | test-only policies, tests, logs |

## Output (`S2/`)

`protocol.json`, `calibration.json`, `frozen.json`, `validation.json`; `results/<ensemble>/<condition>/` with `summary.json`, `steps.csv`,
`decisions.csv` (member proposals, ensemble target, current weights, disagreement, risks, step, reason), `submitted_targets.csv`, `executed_weights.csv`;
and `analysis/` with nine tables (`conditions`, `contrasts`, `activity`, `borrowing`, `individuals`, `random_draws`, `behaviour`, `reasons`, `criteria`) and the figures.
Individual agents appear twice: `results/individual` (as in Study 1) and `results/individual_funded` (same borrowing limit as the ensembles).
