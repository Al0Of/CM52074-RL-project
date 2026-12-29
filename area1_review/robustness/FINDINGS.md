# Area 1 | Financial data and environment validation

## What changes when price updates stop?

In a controlled decline, carrying forward 40 stale quotes for eight of ten assets reduced visible drawdown from 18.17% to 3.63% through the final missing day. The first fresh quote then produced a 15.51% portfolio loss, versus 0.50% with complete prices. Both valuations agreed again that day. Missing quotes changed when losses appeared.

![Portfolio value and peak error in a falling market](reference/valuation.png)

### Controlled comparison

Each pair uses the same synthetic path, with observations removed from one copy. Ten initially equal positions are held at fixed units, with portfolio value indexed to 100. Valuation uses the shared Env2 execution-price output directly. There is no trading, retraining, broker spread or commission in this comparison. The first 120 rows of the existing generated fixture supply training data. The last 80 are a synthetic evaluation segment. Using a single evaluation segment allows 40 missing rows plus a recovery period. No historical holdout data enter this study.

All ten prices start at 100 and remain there for 20 evaluation rows. From the first missing row, t starts at 1. Prices follow one of four paths, flat, 100 × 1.005^t, 100 × 0.995^t, or 100 × (1 − 0.12 sin²(πt/10)). All four OHLC fields are set to the same price for each bar. The mask removes all five fields from the first 1, 3 or 8 assets for 1, 3, 5, 10, 20 or 40 rows. Env2 uses coverage zero and forward filling. The study checks unchanged training inputs, the unmasked reference, the independently calculated stale valuation, and convergence on recovery.

| Path with 8 assets missing for 40 days | Peak absolute valuation error | Drawdown through gap, complete → filled | First fresh return, complete → filled |
|---|---:|---:|---:|
| Flat | 0% | 0% → 0% | 0% → 0% |
| Rising | 14.47% | 0% → 0% | +0.50% → +17.50% |
| Falling | 17.76% | 18.17% → 3.63% | −0.50% → −15.51% |
| Cyclical | 10.91% | 12.00% → 2.40% | −1.15% → −1.15% |

The cyclical path ends the gap back at 100. An endpoint-only check would miss the distortion entirely. Over the full 80 rows the decline eventually reaches the same maximum drawdown in both series. The dispersion of daily log returns rises from 0.216% to 1.887% in that case, while it falls from 2.450% to 1.465% in the cyclical case. Forward filling can exaggerate or suppress measured volatility.

### Asset selection

A separate 64-case experiment masks SIM00 on the unmodified generated fixture. It crosses eight durations (including 9, 10 and 11), four coverage thresholds (0%, 90%, 95%, 100%) and two mask types. The current implementation retains a ticker when any one field meets the threshold. With all fields missing, 10 of 200 rows missing qualifies at 95%, while 11 removes the asset from training despite unchanged training prices. With only Close missing, the remaining complete fields keep the asset even at 100% coverage. Coverage alone cannot certify usable closing prices.

### Implications and limits

For future datasets, record per-field missing counts and the longest stale run before filling. Establish eligibility using information available at the decision date. Compare drawdown within gaps and returns on recovery. Flag prolonged missing prices for review before treating them as executable quotes. No shared settings were changed. The 72 pairs are deterministic stress cases with synchronised prices, not independent market samples. EXP-003 reports complete bars. These results do not show that any reported historical loss arose from missing data.

## Earlier evidence

The original EXP-009B analysis used recorded validation results. At 20,000 interactions DDPG beats both benchmarks on the market component in two seeds, but in none after half or all recorded execution effects. These are fixed-path calculations. TD3-logit's two wins coincide with near-static single-stock holdings in the team's report, so the wins alone do not establish adaptive allocation.

The Phase 2 Mac and Linux runs returned byte-identical checks and 32-step replay files. Future price and volume shocks left earlier features unchanged. Flat-price accounting reconciled, while 31 of 32 raw rewards were nonfinite. The financial runner rejected zero scale. See ../phase2/REFERENCE.md. No raw historical snapshot was recovered.

## Reproduction

Use Python 3.12 with ../phase2/requirements.txt. From the repository root run:

    python3 -B area1_review/robustness/verify.py

This reruns the existing tests, eight diagnostics and the paired and selection grids, then checks the three CSVs against reference tables. Results are written outside the repository. The reference PNG is included. To rebuild it separately with matplotlib installed, run plot.py with the generated results directory as its argument. CSV error is 100 × (filled / complete − 1). Drawdowns are positive peak declines. SD uses sample daily log returns across 79 evaluation intervals. Offset zero is the first missing row.

The shared Env2, financial runner, synthetic fixture, integration tests and historical evaluations are team work.
