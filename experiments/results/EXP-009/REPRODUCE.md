# EXP-009 reproduction

Pinned environment: `tests/requirements-lock.txt`, Python 3.12.10, torch 2.10.0+cpu,
one thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`). The private snapshot is
`../CM52074-EXP003/ohlcv.csv`. Generated data needs no files. On a 16 GB machine, use no
more than five concurrent workers, and three for the 20,000-interaction runs.

```bash
# calibration, benchmark checks, tests
python -m experiments.calib009
python -m experiments.levels009 verify
python -m pytest -q -p no:cacheprovider tests            # full suite: 228 passed

# progressive benchmark (screening, then the predefined longer budget at L1-L3)
python -m experiments.levels009 run 5
python -m experiments.levels009 long 3 1,2,3
python -m experiments.critic009
python -m experiments.report009 levels

# historical SAC (authorised because SAC passed L1 and L2)
python -m experiments.sac009 verify
python -m experiments.sac009 run 1
python -m experiments.probe009
python -m experiments.report009 financial

python -m experiments.review009
```

Private outputs (not in Git): `../CM52074-EXP009/{levels,train,validation}`. Interrupted
partial folders, moved unread, are in `../CM52074-EXP009-interrupted`.

Level 4 TD3 reuses `../CM52074-EXP008B/synthetic/{task}-A-{seed}`. Historical comparisons
read `experiments/results/EXP-007/validation.csv`, `EXP-008/validation.csv`,
`EXP-008B/{validation,benchmarks,rankings}.csv` and `EXP-008B/training.csv`.
