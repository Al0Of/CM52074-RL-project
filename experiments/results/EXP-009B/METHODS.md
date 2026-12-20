# EXP-009B methods

The protocol, hypotheses and decision rules were fixed in `experiments/EXPERIMENTS.md`
("EXP-009B | Phase 11 protocol fixed before training") at 2026-12-20T08:49:54Z, before any
EXP-009B training. The protocol hash and the hashes of the runner, probe, literature and
L4SF benchmark files are in `protocol.sha256`.

## Historical runs (`experiments/exp009b.py`)

- **Training.**
  - DDPG (A) and TD3-logit (B) are trained by the unchanged `financial.run`, with
    `--steps 20000 --save-every 500 --state holdings --network-snapshots`, using
    `AgentConfig.ddpg` and `AgentConfig.td3("logit")`.
  - SAC (C) is trained by the unchanged `sac009.train(seed, steps_budget=20000,
    save_every=500)`. Its output folder is redirected in-process; the module file is
    unchanged.
  - Training cycles through the 1,494-decision training history (about 13.4 passes).
    Replay keeps the most recent 10,000 transitions.
- **Snapshots.** Every 500 interactions, which only writes files. Evaluated checkpoints: 0,
  1000-5000 by 1000, then 7500 to 20,000 by 2500.
- **Untrained actors.**
  - DDPG and TD3-logit (step 0): `Policy(actor.pt, untrained=True)`, which rebuilds the
    seeded initial actor (identical for both algorithms).
  - SAC (step 0): its saved `actor-0.pt`.
- **Validation evaluation.** Calls `financial.run` in validate mode on the validation
  split, with the frozen policy bound through `bind_policy(selected=(1, env))`. SAC is
  evaluated deterministically (Dirichlet mean) and with seeded samples (one per close,
  seed 8,000,000 + 1000·seed + step).
- **Training-period evaluation.** The same frozen pass on the training split
  (`selected=(0, env)`), deterministic only, at 0, 5000, 10000 and 20,000. Its
  preprocessing statistics are the training statistics the agents were built with.
- **Benchmarks** on each period: equal rebalancing, genuine equal buy-and-hold
  (`financial.run --policy buy-hold`, verified to trade once) and seeded random
  Dirichlet(1) allocation (seeds 0, 1 and 2).
- **Replication.** The first 5000 logged rows of each 20,000 run are compared field by field
  with the 5000-interaction reference: step, episode, date, reward, target, value, critic
  and actor losses, update counts and, where present, temperature, kappa and exploration.
  The snapshots at 1000-5000 are compared parameter by parameter: actor and critics, using
  the critic network states where the reference saved them.

## Metrics (`experiments/report009b.py`)

- **Financial metrics** from each frozen pass (`pilot_report.financial`): log wealth,
  cumulative return, Sharpe ratio, drawdown, turnover, execution loss.
- **Submitted-target metrics** (`report008.submissions`).
- **Holding metrics:**
  - effective assets (1/HHI of risky holdings);
  - maximum weight;
  - concentrated share (effective assets 1.25 or fewer);
  - longest concentrated streak and longest same-asset streak;
  - distance of targets from 1/N;
  - share of closes with executed change below 1%.
- **SAC policy metrics:** kappa, entropy, the distance of the mean from 1/N and the
  sample-mean L1.
- **Learning-curve area:** the trapezoid of validation log wealth over the checkpoints,
  divided by the budget (0-5000 and 0-20,000).
- **First improvement:** the first checkpoint whose validation log wealth exceeds the
  matched untrained actor, and the first exceeding the better of equal rebalancing and
  buy-and-hold.
- **Training-log windows** of 2500 interactions: reward, training turnover, critic loss,
  exploration threshold crossings, saturation, and SAC temperature, kappa, entropy and actor
  terms.
- **Compute:** wall-clock seconds (three concurrent workers) and update counts.

## Critic diagnostics (`experiments/probe009b.py`)

See the module docstring. In summary:
- held-out rankings at 16 predetermined dates on the common path, with five candidates and
  fixed and online 20-close continuations;
- ranking agreement, Q range, contrast error;
- the projected action-gradient cosine to the best realised candidate;
- actor gradient norms on the EXP-008 common replay batch (with SAC's entropy and Q split);
- replay-window coverage and exploration from the logs.

For SAC, Q1 is a soft value, so every comparison with realised net returns is an
economic-return ranking diagnostic.

## L4SF (`experiments/levels009b.py`)

- **Market:** Level 4's market unchanged. The broker is `levels009.Broker` with L4's costs,
  queue and threshold; only the self-financing buy scaling differs from Level 4's broker.
- **Pre-training checks** (`verify`, recorded before training):
  - identical market arrays;
  - identical execution whenever targets are affordable;
  - non-negative cash;
  - buy-and-hold trades once;
  - the reference beats every static benchmark.
- **Training:** `levels009.train` logic with the L4SF broker. Matched seeds, training paths,
  evaluation paths and 20,000 interactions for SAC and TD3-logit.
- **Gates:** `report009.gates`, unchanged.
