# Review the closed investigation

For closure review, inspect the archived logs only. Run python -m experiments.figure011 to regenerate the report figure from counts.csv without sampling or training. The commands below document prior execution and are outside the closure review.

Run from the isolated worktree root on Windows using the existing Area 3 virtual environment. Requires fetched fc786f1 for source checks and the prior EXP-003 development snapshot two directories up. No notebook execution, market downloads or synthetic fitting.

    $py='../.venv/Scripts/python.exe'
    $env:OMP_NUM_THREADS=1
    $env:OPENBLAS_NUM_THREADS=1
    & $py -m experiments.audit011
    & $py -m pytest tests/test_exp011.py -q
    & $py -m experiments.smoke011
    & $py -m experiments.fixed011
    & $py -m pytest -q

Use a fresh copy to regenerate fixed.csv, counts.csv and mechanism.png. The diagnostic draws 20000 samples per seed and arm at identical zero logits. It uses Chris's PCA-initialised batch SOM with 10000 independent uniform reference points, 30 passes, 10 by 10 cells frozen for all comparisons. counts.csv rows are seed, arm, then row-major occupancy counts. Paired TV averages disjoint adjacent pairs. HHI is sum of squared submitted weights. No wealth, replay, trained actions or market variation enter this diagnostic. D and C are identical by construction. These are sampling checks only. The protocol describes future work, no full-grid runner is included.
