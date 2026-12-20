# EXP-010B reproduction

**Environment.**
- Pinned packages: `tests/requirements-lock.txt` (Python 3.12.10, torch 2.10.0+cpu).
- One thread: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- At most two workers.
- The EXP-010 Level 1 runs in `../CM52074-EXP010/levels` are needed for the reuse check.

```bash
python -m pytest -q -p no:cacheprovider tests/test_exp010b.py   # convention, configs, non-interfering instrumentation
python -m experiments.exp010b run 1 2       # 24 Level 1 runs (A-D x signal/control x seeds 0-2)
python -m experiments.exp010b reuse         # A must equal EXP-010 exactly
python -m experiments.report010b            # gates, l1_learns.csv, contrasts, mechanics, hypotheses, figure
# python -m experiments.exp010b run 2 2     # Levels 2-3, only for configurations in l1_learns.csv (none: not run)
python -m experiments.review010b
```

**Private outputs** (not in Git), in `../CM52074-EXP010B/levels/ppo{A-D}-L1-{task}-{seed}-20000`:
- run settings and actors (untrained, 5000, 20000);
- final networks and optimiser state;
- step log with advantages;
- per-update diagnostics, learning curve and evaluation.

Also there: the batch log and the focused regression output.
