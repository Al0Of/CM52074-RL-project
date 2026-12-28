# Area 1 — Data Validation and Execution Cost Analysis

## Overview

This directory contains independent diagnostic tools for reviewing
the portfolio optimisation experiments in EXP-009B.

The analysis investigates three questions.

- Whether the recorded evaluation results are internally consistent.
- How execution costs contribute to differences in portfolio performance.
- Whether the input data satisfies the expected structural and
  chronological requirements.

The implementation uses the Python standard library and does not
modify the shared environment, training pipeline or experiment files.

## Requirements

- Python 3.12
- Existing EXP-009B evaluation and benchmark results
- Existing synthetic dataset from Env2-negative-cash

No additional Python packages are required.

## Running the diagnostics

Run the following commands from the repository root.

```bash
python3 area1_review/test_review.py
python3 area1_review/review.py
```

The script creates a new output directory alongside the repository.

| File | Contents |
| --- | --- |
| summary.json | Validation results, benchmark comparisons and input hashes |
| gaps.csv | Performance decomposition for each evaluation and benchmark |

## Execution cost analysis

The analysis uses the validation records from EXP-009B and compares
each evaluation against two benchmark policies.

- Equal-weight rebalancing
- Buy and hold

Performance differences are expressed in log wealth units.

The observed performance gap is decomposed into the market component
and the execution component.

```text
Market gap = Agent market log return - Benchmark market log return

Execution gap = Agent execution log return - Benchmark execution log return

Observed gap = Market gap + Execution gap
```

A sensitivity analysis applies a common multiplier to the recorded
execution components of both portfolios.

```text
Adjusted gap = Market gap + k * Execution gap
```

| Multiplier | Interpretation |
| --- | --- |
| 0 | Recorded execution effects removed |
| 0.5 | Half of the recorded execution effects retained |
| 1 | Original recorded performance |

The break-even multiplier identifies the point at which the agent
and benchmark have equal adjusted performance.

The calculation holds recorded portfolio paths fixed. Changes to
actual spreads or commissions may affect trading decisions, fills
and subsequent portfolio states.

## Data validation

The default audit uses the existing synthetic dataset.

The following properties are checked.

- Chronological ordering and duplicate dates
- Required OHLCV fields
- Duplicate field and ticker combinations
- Finite and positive asset prices and volume
- Consistency between open, high, low and close prices
- Asset ordering
- Training and validation boundaries
- Presence of the expected risk-free rate column

The audit reports inconsistencies without modifying the source data.

## Exploratory momentum analysis

A 20-trading-interval historical return is calculated for each asset.
The cross-sectional ranking is compared with the subsequent return
ranking using Spearman correlation.

The holding interval is measured from t+1 to t+2. This timing is an
explicit diagnostic assumption.

Training and validation results are reported separately. Constant
rankings are excluded from the correlation calculation.

## Historical development data

An approved training and validation export can be supplied separately.

```bash
python3 area1_review/review.py \
    --dev-only "../development.csv" \
    --train-last YYYY-MM-DD \
    --validation-last YYYY-MM-DD
```

Replace the dates with the inclusive boundaries used by the shared
experiment configuration.

The input must contain only development data and must exclude the
held-out test period.

## EXP-009B findings

The validation review covers 144 evaluation records across four
evaluation configurations, three seeds and twelve checkpoints.

At the preselected 20,000-interaction checkpoint, the following
numbers of seeds outperform each benchmark.

| Configuration | Equal rebalance | Buy and hold |
| --- | ---: | ---: |
| DDPG | 0/3 | 0/3 |
| SAC | 0/3 | 0/3 |
| SAC-stochastic | 0/3 | 0/3 |
| TD3-logit | 2/3 | 2/3 |

DDPG outperforms each benchmark in two seeds when the recorded
execution components are removed. Under the original execution
effects, it underperforms both benchmarks in all three seeds.

TD3-logit retains two benchmark wins across the three execution
multipliers considered.

## Limitations

- The analysis uses existing evaluation records.
- Checkpoints from the same training run are correlated.
- SAC-stochastic is an alternative evaluation of SAC.
- Three seeds provide limited evidence of generalisation.
- Execution sensitivity calculations do not rerun the trading environment.
- Synthetic data checks cannot establish historical market predictability.
- The held-out test period is excluded from this investigation.

## References

The diagnostics build on the shared project implementation and results.

- experiments/results/EXP-009B/
- experiments/results/Env2-negative-cash/
- experiments/pilot_report.py
