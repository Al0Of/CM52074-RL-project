# Env2 development runs

Only the generated OHLCV smoke test has been authorised.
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
- Validation accepts `--policy trained|untrained|equal-rebalance|random`.
  Both actor options require a checkpoint. The untrained actor uses its
  original seed. Random uses a private generator seeded by `--seed`.
  Equal rebalancing resubmits equal weights each step. No buy-and-hold
  policy is offered pending a verified no-trade instruction. Use the same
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

## Boundaries requiring group agreement

Env2 prepares the full snapshot with the notebook's 60/20/20 fractions
and training split zero. Only the selected development broker is built.
Full-period coverage filtering still affects asset selection. This does
not establish a point-in-time universe. Verify the approved universe and
leading missing prices before substantive runs.

Env2 owns normalisation. The adapter checks recomputed training statistics
against the checkpoint and sends already transformed observations directly
to the actor. The existing pending-action state and softmax policy are unchanged.
The runner records each broker's actual log-return scale, clipping and risk
aversion without overriding them. The scales can differ between splits.
Use broker net liquidation value for wealth. Reward totals need not be
comparable across splits.

## Generated OHLCV smoke result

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
