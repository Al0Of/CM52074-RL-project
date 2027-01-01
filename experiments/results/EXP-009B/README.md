# EXP-009B: Training budget, critic learning and financial performance

> **In simple words**
>
> - **Question:** Does training four times longer fix the results on real prices?
> - **What we found:** No. SAC averaged -2.50 and DDPG -1.63 in log wealth. TD3 gained (+0.12), but only by holding one stock, a different one in each run.
> - **What it means:** Longer training alone did not create skill.

Status: complete, uncommitted and awaiting independent review. Base is 167d87b (EXP-009,
reviewed and committed). Development and generated data only. The test split was never
constructed. The protocol was fixed and hashed before training (`protocol.sha256`).

## Problem

Every historical agent so far (DDPG, TD3, SAC) lost heavily against a passive equal-weight
portfolio after 5000 training interactions. On generated tasks, SAC needed about 20,000
interactions before it learned anything.

## Motivation

If 5000 interactions were simply too few, a longer budget should improve the critic's
ability to tell good actions from bad ones, and with it the policies.

## Intervention

DDPG, TD3-logit and Dirichlet SAC were retrained on the unchanged historical protocol for
20,000 interactions (three seeds each). Twelve checkpoints were evaluated on validation
and four on the training period. Critic diagnostics were added, and SAC and TD3-logit
were tested on a self-financing version of the hardest generated task (L4SF).

## Main results

- No algorithm learned adaptive behaviour. Critic ranking accuracy stayed at chance.
- Mean validation log wealth: SAC -2.50, DDPG -1.63, TD3-logit +.12, against +.09 for
  the untrained actor and equal weights.
- TD3-logit's positive result came from holding one arbitrary asset per seed: static
  single-asset buy-and-hold, not learning.
- Nothing learned L4SF.

## What we learned

More interactions on the same 1,494-decision history did not fix the critics. Extra
training led either to more trading (SAC, DDPG) or to a static lock-in (TD3-logit).

## Next decision

Do not confirm TD3-logit (see the closure section below). Proceed to PPO (EXP-010), which
learns from trajectory returns rather than action-value gradients.

## Closure after independent review (20 December 2026)

- **Review.** EXP-009B was independently reviewed and accepted. The archive SHA-256
  edd497fde4388ae14accfe089398f6520c0792b915c2a26bbcad8c9102a1a978 matched, as did all 43
  internal checksums. The numerical results and replication records were inspected, and the
  full suite records 239 passes with none deselected.
- **Pre-commit check.** The working tree, the tracked patch, the 1,130 private hashes and the
  36 interrupted-run hashes matched the archive exactly.
- **Decision: the 20,000-interaction TD3-logit configuration will not be confirmed.** The
  predefined candidate rule was satisfied. The policy failed the EXP-008 concentration and
  saturation safeguards, however, and reproduced static single-asset buy-and-hold. The
  candidate rule is not changed retrospectively; it stands as written in the protocol.
- **Qualification 1.** The predefined overfitting hypothesis (H5) was not supported. That
  does not prove overfitting is absent. The test shows only that frozen policies did not
  improve on the training period while failing on validation; it cannot rule out other
  forms of overfitting.
- **Qualification 2.** The uniformly averaged single-asset benchmark (.054) is not
  necessarily the expected return of TD3's asset-selection process. The asset a seed locks
  onto is not uniformly random, and its distribution is unknown. The average is a reference
  point, not an estimate of what further seeds would earn.

The reviewed report follows, unchanged.

## Summary

1. **Four times the training budget did not produce adaptive financial learning for any
   algorithm.** At 20,000 interactions, mean validation log wealth was:
   - SAC -2.50 (per seed -2.93, -2.40, -2.19);
   - DDPG -1.63 (-3.06, -1.47, -.35);
   - TD3-logit +.12 (-.02, +.22, +.17).

   The matched untrained actor scored +.089, equal rebalancing +.088 and buy-and-hold
   +.079.
2. **TD3-logit formally meets the predefined candidate rule, but only by copying a static
   single-asset portfolio.**
   - The rule: in 2 of 3 seeds, final validation log wealth above the untrained actor, equal
     rebalancing and buy-and-hold; mean .123 against .089.
   - At 20,000, every seed holds one asset for 487-488 of 489 validation closes. Targets are
     99.7% saturated and turnover is 1.1-2.2, the cost of entry alone.
   - The asset differs by seed (assets 2, 8 and 3), and its log wealth equals that asset's
     fixed buy-and-hold to within .007 (-.020 against -.016, .218 against .221, .171 against
     .178).
   - The locked asset also changes between checkpoints: seed 0 held asset 8 at 10,000 and
     asset 2 at 20,000.
   - Averaged over all ten assets, single-asset buy-and-hold earns .054, below equal
     rebalancing. Two seeds happened to lock onto assets with positive returns over the
     validation period.
   - The policy fails both EXP-008 safeguards: 100% concentrated closes against a limit of
     80%, a 487-close streak against a limit of 60, and saturation up 41 percentage points.
   - This is the static-copy failure mode, not adaptive learning (see "Decision").
3. **Critic action discrimination did not improve (H1 rejected for all three).** Mean
   held-out ranking agreement over 16 dates, at 5000 and then 20,000:
   - DDPG: .520 to .545;
   - TD3-logit: .515 to .500;
   - SAC: .481 to .436.

   Chance is .50. Q ranges widened (TD3-logit .015 to .501), so the critics became more
   decisive without becoming more accurate. Contrast errors grew (TD3-logit .68 to 2.46),
   and projected action gradients pointed away from the best realised candidate more often
   than towards it at 20,000 (positive cosine in 23-46% of states).
4. **No overfitting signature (H5 rejected), because the policies did not fit the training
   period either.** Run once through the training history, the frozen policies earned less
   than the untrained actor (+.91 to +.92) at every budget for DDPG and SAC: SAC's training
   log wealth at 20,000 was -8.30, -6.19 and -5.01. Only the static TD3-logit portfolios
   approached it, and only seed 1 exceeded it, by +.02. Repeated passes over the same
   history did not translate into better decisions on that history.
5. **SAC kept its diversification advantage (H3 supported) but not a cost advantage (H4
   rejected).** At 20,000, SAC held 4.0 effective assets, against 1.01 for TD3-logit and
   1.08 for DDPG, with no saturated targets and concentration streaks of 1-2 closes. It
   traded the most (validation turnover 495; training turnover rose from 398 to 2,775 per
   2,500 interactions), and was cheaper or richer than both baselines in no seed.
6. **SAC did not learn the self-financing L4 task (H6 rejected), nor did TD3-logit.** At
   20,000 interactions, no seed passed in either mode. SAC's mean U was -1.52 and its
   response R -.065. TD3-logit's mean U was -.83 and R .067; its best seed (log wealth .160)
   was again a saturated single-asset hold. The corrected broker removed the negative-cash
   artefact (minimum cash 0 throughout) but did not make L4 learnable at this budget.
7. **Replication.** All nine 20,000-interaction runs reproduce their 5000-interaction
   references exactly: every logged field for 5000 rows, and the snapshots at 1000-5000.
   The interrupted TD3-logit runs also match their reruns line for line.

## Decision

- **Predefined rule.** TD3-logit at 20,000 is a formal "candidate for confirmation". DDPG
  and SAC qualify in no seed. The rule was fixed before training and is reported as it
  stands.
- **Evidence against confirmation.** The protocol requires the EXP-008 safeguards to be
  reported, and requires us to distinguish financial improvement from adaptive learning. The
  TD3-logit result fails both safeguards. Its gain is fully accounted for by fixed
  single-asset buy-and-hold of an asset chosen differently in each seed, with no evidence of
  a signal (held-out rankings at chance).
- **What a confirmation would measure.** A run on new seeds would mostly measure which asset
  each seed locks onto. Its expected value, by the ten single-asset references, is below
  equal rebalancing.
- **Recommendation.** Do not run that confirmation as evidence of learning. Record EXP-009B
  as a negative result for longer training, and proceed to PPO as planned. Whether to run
  the confirmation anyway is the project's decision. The rule technically allows it.
- **Generated versus historical.** SAC improved with budget on the clean generated tasks
  L1-L3 (EXP-009), but not on L4SF and not historically. The 5000-interaction historical
  budget was therefore not the binding constraint. On this data, extra interactions led
  either to more trading (SAC, DDPG) or to a static lock-in (TD3-logit).

## Hypotheses (fixed before training)

| | Rule | Outcome |
|---|---|---|
| H1 | Online ranking +.05 from 5000 to 20,000, up in at least 2 seeds | **Rejected** for all: DDPG +.025 (2 seeds up), TD3-logit -.015 (1), SAC -.045 (1) |
| H2 | H1, and validation log wealth up in at least 2 seeds and in the mean | **Rejected** (H1 fails). Wealth did rise from the 5000 level for DDPG (+.85, 3/3) and TD3-logit (+2.73, 3/3), and for SAC +.10 (2/3), without better rankings |
| H3 | SAC more effective assets and less saturation than TD3-logit, 3/3 seeds | **Supported** (3/3 and 3/3) |
| H4 | SAC cheaper than both (turnover and execution loss) and richer than both, in at least 2 seeds and the mean | **Rejected** (0 seeds cheaper, 0 richer) |
| H5 | Training-period wealth up from 5000 to 20,000 in at least 2 seeds, while mean validation wealth does not rise | **Rejected** for all: validation also rose for DDPG and TD3-logit, and SAC's training-period wealth fell (mean -.86) |
| H6 | SAC learns L4SF under the EXP-009 gates | **Rejected** (0 seeds pass in either mode). TD3-logit: 0 |

## Historical results (validation, 489 closes)

| Policy | Log wealth (min, max) | Sharpe | Max drawdown | Turnover | Effective assets | Saturated targets | Longest same-asset streak |
|---|---|---|---|---|---|---|---|
| Equal rebalancing | .088 | .36 | -.21 | 1.3 | 10 | - | - |
| Buy-and-hold (equal) | .079 | .34 | -.20 | 1.0 | - | - | - |
| Untrained actor | .089 | | | 1.4 | 9.9 | 0% | 0 |
| Random allocation (3 seeds) | -2.35 | -6.9 | -.90 | 453 | | | |
| **TD3-logit, 20,000** | **.123 (-.020, .218)** | .34 | -.28 | 1.7 | 1.01 | 99.7% | 487 |
| DDPG, 20,000 | -1.63 (-3.06, -.35) | -2.85 | -.75 | 358 | 1.08 | 85% | 44 |
| SAC (mean), 20,000 | -2.50 (-2.93, -2.19) | -6.58 | -.92 | 495 | 4.00 | 0% | 1.3 |
| SAC (sampled), 20,000 | -2.57 (-2.98, -2.26) | -6.72 | -.92 | 511 | 3.90 | 0% | 1.3 |

Per seed, final against 5000 and the learning-curve area (AUC, 0-20,000):

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| DDPG | -4.19 → -3.06 (AUC -3.65) | -2.31 → -1.47 (-1.75) | -.93 → -.35 (-.69) |
| TD3-logit | -2.32 → -.02 (-.60) | -2.74 → .22 (-1.30) | -2.76 → .17 (-1.53) |
| SAC | -2.22 → -2.93 (-2.31) | -3.30 → -2.40 (-2.59) | -2.30 → -2.19 (-2.42) |

- **Paired SAC minus TD3-logit at 20,000:** -2.91, -2.61, -2.36.
- **Paired SAC minus DDPG:** +.13, -.92, -1.83.
- **Sampled minus mean SAC:** -.05, -.06, -.08.
- **Learning curves** (`learning_curves.png`):
  - TD3-logit's recovery coincides with turnover collapsing from about 500 to about 2 as its
    softmax saturates (training-log saturation .99 from 15,000 interactions, exploration
    crossings .001).
  - The first checkpoint beating the untrained actor was 10,000, 20,000 and 15,000 for
    TD3-logit. For DDPG, only seed 2 at 12,500 beat it, transiently. For SAC, none.

## Training-validation gap (frozen deterministic policies, `train_validation_gap.csv`)

On the training period (1,494 decisions), equal rebalancing scores +.916 and buy-and-hold
+.980. Mean training-period log wealth minus the untrained actor, at 5000 and then 20,000:
- DDPG: -6.48 and -5.14;
- TD3-logit: -7.97 and -.30;
- SAC: -6.56 and -7.42.

At the same checkpoints, validation is -2.57 and -1.72 (DDPG), -2.70 and +.03 (TD3-logit),
and -2.70 and -2.59 (SAC). The training period amplifies the losses, because it has three
times as many decisions. No algorithm turned 13 passes over the training history into a
policy that beats a passive portfolio on that same history.

## Critic and exploration diagnostics (`critic_*.csv`, `critic_diagnostics.png`)

- **Rankings** (16 dates, 10 pairs each): near chance at every budget, as above. On the
  first four dates (the EXP-008/009 subset), DDPG reached .64 at 20,000. With 40 pairs per
  seed, that is within noise of the 16-date figure.
- **Actor gradients** on the common replay batch:
  - The Q-gradient norm grew from 5000 to 20,000 for every algorithm: 2.4× for DDPG, 7.5× for SAC
    and 15× for TD3-logit.
  - SAC's entropy-to-Q gradient ratio fell from .42 to .08, with negative or near-zero
    cosine. At 20,000, SAC's actor update is driven almost entirely by a critic that does
    not rank held-out actions better than chance.
- **SAC entropy and exploration:**
  - Temperature fell from 1.0e-3 to about 3e-5, and kappa from 999 to 133. Entropy stayed at
    its target (-29.85).
  - The share of samples crossing the 2% threshold rose from .57 (5000) to .89 (20,000), so
    exploration turned into executed trades more often over time.
  - Soft Q estimates drifted to about -28 (critic loss 19.5), tracking the realised negative
    training rewards (-.32 per interaction).
- **Replay coverage:**
  - SAC's replay window stayed diverse: saturated actions .4%, leader entropy .96, pairwise
    spread rising from .30 to .66.
  - TD3-logit's collapsed to saturated actions (96.9% saturated, leader entropy .47).
  - DDPG's became 86% saturated.

## L4SF (self-financing Level 4, 20,000 interactions; `l4sf_*.csv`, `l4sf.png`)

| | Log wealth (det.) | U | S | R | Rc | Capture | Turnover | Seeds passing |
|---|---|---|---|---|---|---|---|---|
| Reference / best static | .748 / .293 | | | .627 | | 1 | 16.7 | |
| SAC | -1.24 | -1.52 | -1.53 | -.065 | -.037 | -3.37 | 275 | 0 |
| TD3-logit | -.54 | -.83 | -.84 | .067 | -.022 | -1.84 | 153 | 0 |

- **Comparison with the original L4.** At 5000 interactions with the negative-cash broker,
  SAC scored -1.71 and TD3-logit -1.37. Neither the broker correction nor four times the
  budget made L4 learnable.
- **Training behaviour.** SAC trained with high turnover (11,600-18,100 per 20,000
  interactions). One TD3-logit seed saturated onto a single asset.
- **Cash.** Minimum cash was 0.0 in every run, which confirms the corrected affordability
  rule.

## Compute

Wall-clock seconds per 1000 interactions, with two or three concurrent single-thread
workers, were DDPG 48, TD3-logit 57 and SAC 79. Updates over 20,000 interactions:
- DDPG and SAC: 19,937 critic, actor and target updates (updates start once a batch of 64
  is available);
- TD3-logit: 19,937 critic updates and 9,968 actor and target updates (policy delay 2).

20,000 interactions are about 13.4 passes over the same 1,494-decision training history,
not new market observations.

## Limitations

- **Sample.** Three seeds and one market history, with a validation period used repeatedly
  across experiments. No significance claims are made.
- **Critic probe.** Realised returns are 20-close truncations along single paths. For SAC,
  the rankings compare soft Q with net returns.
- **Fixed settings.** Exploration, learning rates and the replay capacity (10,000) were kept
  fixed, as required. Their interaction with the longer budget is not separated from the
  budget itself. That includes TD3's saturation-driven collapse of exploration.
- **Generated task.** L4SF keeps Level 4's weak, noisy opportunity. The ablated control
  retains return information.
- **Literature.** Kruthof and Müller (2025) was read from the abstract only.
- **Interruption.** One memory-related interruption was recovered with identical reruns
  (`checks.txt`).

## Files

- Documentation: `LITERATURE.md`, `METHODS.md`, `REPRODUCE.md`, `checks.txt`,
  `protocol.sha256`.
- Historical results:
  - `evaluations.csv` (every frozen evaluation) and `benchmarks.csv`;
  - `per_seed.csv`, `summary.csv`, `paired.csv`, `train_validation_gap.csv`;
  - `training.csv`, `compute.csv`, `replication.csv`;
  - `hypotheses.csv`, `candidates.csv`.
- Critic diagnostics: `critic_probe.csv`, `critic_rankings.csv`, `critic_directions.csv`,
  `critic_gradients.csv`, `critic_coverage.csv`.
- L4SF: `l4sf_benchmarks.csv`, `l4sf_evaluation.csv`, `l4sf_training.csv`, `l4sf_gates.csv`,
  `l4sf_decisions.csv`.
- Figures: `learning_curves.png`, `train_validation_gap.png`, `critic_diagnostics.png`,
  `l4sf.png`.
