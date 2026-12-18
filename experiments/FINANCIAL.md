# Env2 development runs

EXP-003 is a provisional individual study. Run from the repository root.
The entry point reads a local CSV only. It has no download or test mode.

## Minimal smoke test

Use one approved raw snapshot with ten assets and ^IRX. Use the two-level
CSV header (field, ticker) and chronological date index produced by
`raw.to_csv(...)` on the unprocessed Env2 input. Keep all five OHLCV
fields. Supply the agreed time range in the file since Env2's download
dates do not filter supplied frames. The runner does not reorder columns,
resample dates, fill gaps or fit a second scaler.

From the repository root with the review archive extracted, use fresh output directories.

```powershell
$p = ".venv/Scripts/python.exe"
$raw = "smoke\generated.csv"
$out = "..\env2-smoke"
& $p -m experiments.financial train --data $raw --out "$out/train" --variant ddpg --steps 64 --seed 0
& $p -m experiments.financial validate --data $raw --out "$out/validation" --policy trained --checkpoint "$out/train/actor.pt" --steps 2
```

Corrected DDPG on CPU with batch 64 and seed 0 is the smallest run that
exercises one critic, actor and target update with the current batch size.
Two validation steps exercise one delayed execution after the initial cash
step. This checks mechanics only. No performance comparison is meaningful.

Check that the training split supports 64 consecutive steps, that the
interaction log ends with one update of each kind, and that both snapshots
exist. Check identical dataset hashes and preprocessing, distinct split
dates, finite wealth, no trades on the initial cash step, and actual
execution on the next step. Inspect the broker-reported spread, commissions,
cash and holdings. Stop on unexpected results. Do not use test performance.

## Controls and records

- Training accepts `--variant ddpg|twin|logit|projection`, `--device cpu|cuda`,
  `--seed`, `--steps`, `--batch-size` and `--log-every` for sampled diagnostics.
  All broker records are written. Training resets at data exhaustion until
  the budget is reached. Data exhaustion and the final budget cutoff are
  truncations. The episode counter counts completed episodes only.
- EXP-005 adds `--state original|holdings` (default original) and
  `--network-snapshots` to training. Holdings-aware runs read the broker's
  actual risky weights after reset (all zero) and after every step. Those
  weights become the third state component for the next decision, in the
  actor input, replay and target networks. `--network-snapshots` stores critics
  and target networks in every `actor-N.pt` and `actor.pt` (kind `networks`)
  for offline critic diagnostics. Validation rebuilds the recorded
  architecture from the checkpoint and supplies holdings only to
  holdings-aware actors. Step logs add `exploration_max` and
  `exploration_threshold_assets` (assets whose noisy target moved at least 2%).
- Validation accepts `--policy trained|untrained|equal-rebalance|random|buy-hold`.
  Both actor options require a checkpoint. The untrained actor uses its
  original seed. Random uses a private generator seeded by `--seed`.
  Equal rebalancing resubmits equal weights each step. Buy-and-hold submits
  equal weights once and suppresses further orders after entry. Its complete
  trace must pass the constant-quantity and zero-further-trades audit. Use the same
  snapshot and budget for comparisons. Validation stops at data exhaustion.
- Each directory records `run.json`, `steps.jsonl` and, on successful
  completion, `completed.json`. Training always adds `actor.pt` for inference.
  Both full snapshot types include model, optimiser, RNG and replay state.
  A budget cutoff inside an episode produces `mid_episode.pt` (kind
  `mid_episode`). The live broker and delayed action queue are absent.
  The loader rejects exact resumption, including legacy budget cutoffs.
  At data exhaustion, `training.pt` (kind `resume`) can restore the agent
  before a deterministic reset under identical conditions. Bitwise continuation
  has been tested on the seeded synthetic runner only. This financial CLI
  does not implement a resume command.
  Compare the recorded raw-file SHA-256, exact column order, training
  statistics, effective divisors, window and split dates before comparing
  runs. Checkpoint validation rejects mismatches. Broker wealth already
  includes execution costs. Never subtract them a second time.

## Provisional individual execution and data decisions

The runner cuts off the reserved last 20% before Env2 sees any rows and
passes the adjusted fractions that preserve the original 60/20/20 boundaries.
Only the requested broker is built. The asset list is fixed and coverage
filtering disabled. Env2 applies causal forward fill, OHLC percentage changes
and log volume. Its ^IRX input is an excluded constant placeholder. Cash earns zero.

Env2 owns normalisation. The adapter checks recomputed training statistics
against the checkpoint and sends already transformed observations directly
to the actor. The existing pending-action state and softmax policy are unchanged.
The runner sets both brokers' scale to the training mean of per-asset
sample standard deviations of daily log price changes. Reward clipping
and risk aversion are inherited. Use broker net liquidation value for wealth.
All paths sell first and charge commissions. Eligible purchases are resized
proportionally against live cash. The optional `--reserve` flag on both
commands selects the zero-threshold 0.1% reserve sensitivity rule.

## Reproduce EXP-003

Keep the approved archive outside Git. Use the versioned download and timestamp
in the private manifest. Name the archive prices.zip. Run in a CUDA-enabled
Python environment with tradingenv 0.1.3, the test dependencies and matplotlib.
The pilot used one CPU thread. Use a fresh run directory.

The CUDA PyTorch build used for EXP-003 is no longer installed in the local
environment (PyTorch 2.10.0+cpu). For the same seed the CUDA and CPU
exploration streams differ from the first action, so CPU reruns of these
commands do not reproduce EXP-003. New comparisons use `--device cpu` with one
thread; see the [EXP-005 reproduction](results/EXP-005/README.md#reproduction).
The reference configuration is `--state original` (the default).

```powershell
$d = "../CM52074-EXP003"
$r = "$d/reproduction"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m experiments.history $d "2026-12-18T17:05:34.167413Z"
foreach ($v in "ddpg","twin","logit","projection") {
    python -m experiments.financial train --data "$d/ohlcv.csv" --out "$r/pilot/$v" --variant $v --device cuda --steps 5000 --seed 0
    foreach ($n in 1000,2000,3000,4000,5000) {
        $file = if ($n -eq 5000) { "actor.pt" } else { "actor-$n.pt" }
        python -m experiments.financial validate --data "$d/ohlcv.csv" --out "$r/validation/$v-$n" --policy trained --checkpoint "$r/pilot/$v/$file" --steps 503
    }
}
foreach ($b in "equal-rebalance","buy-hold","random") {
    python -m experiments.financial validate --data "$d/ohlcv.csv" --out "$r/validation/$b" --policy $b --steps 503
}
python -m experiments.financial validate --data "$d/ohlcv.csv" --out "$r/validation/untrained" --policy untrained --checkpoint "$r/pilot/ddpg/actor.pt" --steps 503
python -m experiments.pilot_report $r "$r/summary"
```

## Historical record of the generated OHLCV smoke result before EXP-003

Seed 2026 generated 200 business days for ten simulated assets and a
simulated ^IRX series. Training used seed 0. The runner built only the
selected broker and checked its inputs against the original split. Separate
processes completed 64 training and two validation steps. All 66 acting
windows matched the broker windows before model inference. The 64th step
produced one update each for the critic, actor and targets. The saved
mid-episode state failed the exact-resume guard as intended.

Broker cash was negative on 21 training steps. At step 53, risky holdings
totalled 104.5953% of wealth and cash was -4.5953%. The target still summed
to one within floating-point tolerance. Check the shared rebalancing margin
and funding rules before assuming unlevered execution. Neither was changed.
