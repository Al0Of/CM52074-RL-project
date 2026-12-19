# Reproducing EXP-007

Use the local ablaye/rl-investigation checkout at 1aa2c29 with the EXP-007
overlay. The ZIP includes the complete edited files and a diff for the two
tracked edits. Apply the overlay once. The earlier EXP-006 ZIP remains a
separate local review artifact. No raw prices, checkpoints or full step logs
are in this overlay.

## Inputs and commands

Run from repository root in PowerShell with the existing EXP-005 Python
3.12.10 CPU environment, [lockfile](../../../tests/requirements-lock.txt)
and matplotlib 3.11.2. The same private ../CM52074-EXP003 and
../CM52074-EXP005 directories and independent review ZIPs are required.
Use an empty ../CM52074-EXP007 directory for a fresh run. The runner skips
completed folders on restart. An incomplete output folder raises an error
to protect previous evidence. The report can be regenerated from completed
private runs without retraining.

```powershell
$p = ".venv/Scripts/python.exe"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $p -B -m experiments.verify006
& $p -B -W ignore -m experiments.exp007 check
& $p -B -W ignore -m pytest -q -p no:cacheprovider tests/test_exp007.py tests/test_execution.py tests/test_holdings.py tests/test_td3_mechanisms.py tests/test_tradingenv_semantics.py tests/test_financial.py --tb=short
& $p -B -W ignore -m experiments.exp007 run
& $p -B -W ignore -m experiments.critic007
& $p -B -W ignore -m experiments.report007
& $p -B -m experiments.review007
```

## Verification and scope

* Fetched origin/main at f296f36. Recent Env2 preprocessing and action fixes
  were already present. No teammate files changed. EXP-006 was committed
  locally before the EXP-007 protocol. [Checks](checks.txt) record the
  pre-training results. The protocol and earlier results are in the base
  plus the accompanying experiment register.
* EXP-007 injects a prepared development broker and existing AgentConfig
  values into the individual financial runner. The default command-line
  path is unchanged. Use the EXP-007 entry point above to ensure the prefix
  reader is used. It reads two headers and 2011 sessions only. The original
  file digest is inherited from the verified metadata, never recalculated
  over reserved rows. Development preprocessing, reward scale, asset order
  and validation split match the prior metadata. New data are not fetched.
* The archived EXP-005 holdings, TD3, checkpoint and adapter sources match
  the current versions after line-ending normalisation. The six matching
  CPU training configurations, replay capacity, checkpoint-to-validation
  hashes, metadata, pins and initial actors passed checks. EXP-005 B maps
  to A and EXP-005 D maps to E. No EXP-003 CUDA trajectories enter the
  comparison. EXP-003 supplies the development reader's snapshot metadata.
* Initial actor and first critic parameters match exactly across all arms
  per seed. The Python replay RNG and independent exploration and smoothing
  streams start aligned. The second critic consumes extra model RNG draws.
  All arms agree exactly on the first 64 submissions per seed. Final replay
  RNG and exploration states agree. Final smoothing states match within
  active and inactive groups. Smoothing uses independent draws from
  exploration. Equal replay indices can represent different experiences.
* Initialisation uses one independent EXP-005 untrained holdings validation
  per seed, shared across identical initial actors. These three trajectories
  appear as 21 baseline entries. The 105 trained checkpoints comprise 30
  verified reuses and 75 new validations. The three benchmark paths are
  reused. All validations contain 489 ordered, distinct actionable steps,
  finish at data exhaustion and perform no updates. Checkpoints reconstruct
  independent frozen actors. Every training log was checked against replay,
  its update schedule and the configured one-step inputs. The broker checks
  pending order identity, funded fills and cash accounting at each step.
* The analysis uses the first four common EXP-005 random validation prefixes.
  Q1 is differentiated with respect to the submitted portfolio. Each ordered
  direction is the alternative minus the current action, so the segment
  remains on the simplex. This checks alignment with a finite contrast.
  Every candidate is re-executed from the prefix under fixed and online
  continuation. The supplementary target continuation uses the target actor
  with configured smoothing and one paired noise stream per date (seed
  10000 + 10 times the index). Online and fixed probes are the predefined
  comparisons. The target rollout is a supplementary check requested for
  policy compatibility. All three were cross-checked against EXP-005 for
  A and E. A costly alternative exceeds the repeat fill loss fraction by
  more than 1e-10. Prefer means strictly higher Q1. All four alternatives
  qualified in every history.
* The first contrast summary attempted subtraction on the arm label.
  Excluding identifier fields fixed the reporting error. A complete rerun
  reproduced the candidate CSV hash. No training or outcome selection
  changed. A console preview also ended early when its output pipe closed.
  The final complete report ran successfully. No failed financial run
  was replaced. The requested archive contains the new private hashes,
  prior manifest, Git base, edited files and public output checksums.
* Raw AUC uses the trapezoidal rule on six points at 1000-step intervals.
  Means, medians, sample SD and counts in the summary tables exclude missing
  quantities. An empty time is an unreached target. Time contrasts are
  undefined when either event is missing. Single-critic gaps are undefined.
  Numerical columns in the paired table are signed left minus right, including
  drawdown (positive means shallower). Concentration uses marked risky
  weights. Allocation error includes cash. Gross turnover sums absolute
  traded notional divided by each pretrade NLV. A replacement is half the
  L1 change in filled weights including cash of at least .90 after entry.
  The passive hold policy uses a no-trade sentinel after entry, so its
  allocation error is not a tracking metric.
