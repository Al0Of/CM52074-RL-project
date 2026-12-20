# EXP-010 reproduction

**Environment.**
- Pinned packages: `tests/requirements-lock.txt` (Python 3.12.10, torch 2.10.0+cpu).
- One thread: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- At most two concurrent training workers on a 16 GB machine.

**Data reused for comparisons** (read, never modified): TD3-logit and SAC generated results in
`experiments/results/EXP-009/levels_*.csv` and `experiments/results/EXP-009B/l4sf_*.csv`.

```bash
python -m pytest -q -p no:cacheprovider tests/test_exp010.py     # PPO equations and timing
python -m experiments.exp010 verify          # pins, unchanged shared code, PPO/SAC initial alignment

python -m experiments.levels010 run 2        # 24 generated runs (L1, L2, L3, L4SF x signal/control x 3 seeds)
python -m experiments.report010 levels       # gates, hypotheses H1, H2, H3a, H6, figures

python -m experiments.check010 2             # known-answer diagnostic (9 runs), added after the gates
python -m experiments.check010 figure

python -m pytest -q -p no:cacheprovider tests
python -m experiments.review010 --levels-only
```

**Historical stage (not executed).** PPO learned neither L1 nor L2, so `exp010 run` refuses to
start (it reads `levels_learns.csv`), and `probe010` and the historical half of `report010` were
not run. Their code is kept as written.

**Private outputs** (not in Git), in `../CM52074-EXP010/`:
- `levels/ppo-{level}-{task}-{seed}-20000`: run settings, untrained/5000/20000 actors, final
  networks and optimiser state, step log with advantages, update diagnostics, evaluation;
- the batch logs, `check010.log` and `regression.txt`.
