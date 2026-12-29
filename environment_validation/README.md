# Portfolio environment validation

Run commands from the repository root with Python 3.12. The scripts read the existing experiment files and write each run to a separate directory beside the repository.

## Setup and regression checks

Use an active virtual environment.

```sh
python -m pip install -r environment_validation/requirements.txt
python -m environment_validation.verify
```

The verifier runs the cost-analysis tests, the shared execution and adapter tests, eight Env2 diagnostics and the missing-price study. It compares the diagnostics and three generated tables with the files in `reference/`. A skipped test or a reference mismatch fails the run. Keep Python assertions enabled.

The command prints the location of a results ZIP. Check `status.txt` first. The directory also contains the test log, software versions, input hashes and per-step replay. If the original EXP-003 files exist in the sibling directory `CM52074-EXP003`, the verifier checks their hashes without parsing prices. Missing historical files do not block the synthetic tests.

## Trading costs

```sh
python -m environment_validation.cost_analysis
```

The default checks the original EXP-009B grid and compares each validation record with equal rebalancing and buy-and-hold. It also audits the synthetic price fixture. This command only needs the standard library.

To process another experiment, supply the directory containing both CSV files. This example includes all five benchmark policies recorded in EXP-009B.

```sh
python -m environment_validation.cost_analysis --results experiments/results/EXP-009B
```

| Input | Required columns |
| --- | --- |
| Both CSVs | period, steps, market_log, execution_log, log_wealth, cumulative |
| evaluations.csv | algorithm, seed, step |
| benchmarks.csv | policy |

Only rows with `period=validation` are used. Supply one evaluation per algorithm, integer seed and training checkpoint (`step`), and one row per benchmark policy. Use the same validation dates, costs, starting capital and return conventions throughout. The script checks the evaluation length (`steps`) and return identities. It cannot infer calendar alignment from the length alone.

Use `--baseline buy-hold` to select one policy. Repeat the flag for more. Use `--step 20000` to request a common checkpoint. Otherwise the summary uses the latest checkpoint present for every algorithm. With no shared checkpoint, the summary selection is empty and the per-step tables remain available. Check the seed lists before comparing unequal runs. A complete observed grid cannot detect an entirely absent algorithm or seed.

- `gaps.csv` gives agent minus benchmark log wealth, split into market and execution components. A positive gap favours the agent.
- `wins.csv` counts positive gaps and reports the number of seeds for each algorithm, checkpoint and benchmark.
- `summary.json` records input hashes, checkpoint coverage, seed lists and the selected comparison.

The adjusted gap equals market gap plus the execution gap multiplied by a common factor. A factor of 0.5 halves the recorded execution effects for both portfolios. A blank tie multiplier means no unique crossing in [0, 1]. This calculation keeps the recorded decisions fixed.

## Development prices

Optionally append `--dev-only PATH --train-last YYYY-MM-DD --validation-last YYYY-MM-DD` to the cost command. Use an approved training and validation export only. Both dates are inclusive. The CSV must have two header rows (field and ticker), chronological dates, ten equities with OHLCV and a Close column for ^IRX. The audit rejects incomplete bars. Its exploratory rank correlation compares the trailing 20-interval return at t with the return from t+1 to t+2. It excludes constant rankings.

## Missing prices

```sh
python -m environment_validation.missing_data --gaps 2 12 --assets 2 5 --coverage 0 0.8 0.95
```

Omit the flags to run the reference grid. Gaps can span 1–59 observations, leaving at least one recovery day. Choose 1–10 affected assets and coverage fractions from 0 to 1. The selection test always includes 9, 10 and 11 missing rows to check the 95% boundary. The valuation test fixes coverage at zero. Both use the bundled 200-row synthetic fixture.

The command writes `sensitivity.csv`, `selection.csv` and `paths.csv`. The trajectory file uses the largest gap and asset count requested. To draw the falling-market chart, replace OUTPUT_DIRECTORY with the printed directory.

```sh
python -m environment_validation.plot_results OUTPUT_DIRECTORY
```

See [findings.md](findings.md) for results, assumptions and limitations.
