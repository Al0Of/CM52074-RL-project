# Execution guide

**Colab:** open `study1_colab.ipynb` in Colab and run its cells one at a time. It contains every step below.
**Local:** follow the steps here, from the root of a SimulatedData clone at commit `fc786f1`.

In the commands, `GR` stands for `python -m experiments.generalisation_robustness`.

## Prepare
1. Unzip `generalisation_robustness.zip` at the repository root.
2. `pip install tradingenv==0.1.3 torch yfinance scipy scikit-learn matplotlib pandas_market_calendars pytest`
3. `python -m pytest -q -p no:warnings experiments/generalisation_robustness/tests` (about 6 minutes; 40 tests should pass)
4. Download 2016-2023 prices once: `python -m experiments.generalisation_robustness.snapshot --out snapshots/dev_2016_2023.csv`
   - `match` must be `True` for all ten tickers. Keep the `.manifest.json` file beside the CSV.
5. `GR timing --snapshot snapshots/dev_2016_2023.csv` measures your machine.
6. `GR smoke --snapshot snapshots/dev_2016_2023.csv --out runs/smoke`
   - Read the `ew_rebalance` reward. It is the number +13 must be compared with.

## Run the study
7. `GR init --study runs/study1`
8. After the team confirms the values:
   - `GR confirm --study runs/study1 --setting gamma --value VALUE --by "Chris, DATE"`
   - `GR confirm --study runs/study1 --setting sac_gamma --value VALUE --by "team, DATE"`
9. `GR reference --study runs/study1 --snapshot snapshots/dev_2016_2023.csv`
10. Discuss the result, then `GR accept-reference --study runs/study1 --by "NAME" --note "REASON, including any difference from +13"`
11. `GR run-all --study runs/study1 --snapshot snapshots/dev_2016_2023.csv`
12. `GR status --study runs/study1` shows progress.
13. `GR analyse --study runs/study1` creates the combined tables and figures.

## If something goes wrong

| Situation | What to do |
|---|---|
| Interrupted, disconnected, computer restarted | Run the same command again. Finished runs are skipped and an unfinished run continues with identical results |
| One run fails | The others continue. Read `error.txt` in its folder, then run `run-all` again |
| `REFUSED: ... changed since this run started` | The code or the price file changed during the study. Restore the original; do not mix versions |
| `REFUSED: unresolved settings` | Step 8 is missing |
| `runs cannot be compared` | The message lists each problem. Do not bypass it: rerun the affected experiment |
| Yahoo returns no data | Wait and retry, or let a teammate create the snapshot and share both files |

- **Do not** run `run-all` twice at the same time on one study folder.
- `--resume-every 4` saves the full state every 4 epochs instead of every epoch. This suits Google Drive. At most 4 epochs are repeated after an interruption.
- Storage: up to about 230 MB temporarily for the active run, then about 10 MB per finished run.
- To test the whole chain without real prices, use `GR init --rehearsal` with a file from `surrogate.py`. Its figures are stamped and its results are refused in a real study.
