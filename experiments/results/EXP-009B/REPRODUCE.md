# EXP-009B reproduction

Pinned environment: `tests/requirements-lock.txt`, Python 3.12.10, torch 2.10.0+cpu, one
thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`). The private snapshot is
`../CM52074-EXP003/ohlcv.csv`. The 5000-interaction references are in `../CM52074-EXP005`,
`../CM52074-EXP007` and `../CM52074-EXP009`. On a 16 GB machine, use at most three
concurrent workers.

```bash
python -m experiments.levels009b verify     # L4SF checks and recomputed benchmarks (before training)
python -m experiments.exp009b verify        # pins, frozen shared code, reference protocols

python -m experiments.exp009b run 3         # 9 historical runs, evaluations, benchmarks
python -m experiments.exp009b replicate     # first 5000 interactions against the references
python -m experiments.levels009b run 3      # 12 L4SF runs at 20,000 interactions

python -m experiments.probe009b             # critic diagnostics at 5000, 10000, 20000
python -m experiments.report009b            # tables, hypotheses, figures

python -m pytest -q -p no:cacheprovider tests/test_exp009b.py tests/test_exp009.py
python -m experiments.review009b
```

Private outputs (not in Git) are in `../CM52074-EXP009B/`:
- `train/{A,B,C}-{seed}` (logs and snapshots every 500 interactions);
- `validation/` (frozen evaluations and benchmarks);
- `training/` (training-period evaluations and benchmarks);
- `levels/` (L4SF runs);
- the batch logs.
