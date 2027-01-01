# EXP-010 | Dirichlet PPO on the generated learning levels

> **In simple words**
>
> - **Question:** Does PPO, which uses the critic differently, learn better?
> - **What we found:** No. It solved none of the made-up levels, so by the rules set in advance it was not run on real prices.
> - **What it means:** PPO learned in the right direction, but far too slowly with these settings.

20 December 2026 · Area 3, individual research · Generated data only · Uncommitted pending
independent review

## Problem

Every earlier agent (DDPG, TD3, SAC) improved its policy by following the action gradient of
a learned critic Q(s, a). On historical data that critic never ranked held-out actions better
than chance (EXP-004 to EXP-009B), so the actor had no reliable direction to follow.

## Motivation

PPO uses no action gradient. It raises the probability of sampled allocations that turned out
better than expected (positive advantage) and lowers the rest, with only a state-value
baseline V(s). If the critic's action ranking was the bottleneck, an on-policy method should
behave differently. It might also be more robust to the one-step execution delay, because
advantages are built from realised multi-step returns.

## Intervention

- **Agent.** PPO implemented from Schulman et al. (2017, 2016), with partial-episode
  bootstrapping at time limits (Pardo et al. 2018).
  - Policy: the EXP-009 Dirichlet actor; with the same seed its initial weights equal SAC's.
  - Value function: a separate network, V(s).
  - Settings: the proposed defaults, frozen before training (γ .99, GAE λ .95, clip ε .2,
    rollouts of 500, 4 epochs of 50-sample minibatches, actor lr 3e-4, value lr 1e-3,
    gradient-norm limit .5, no entropy bonus, initial κ 399).
- **Runs.** The four generated levels L1 (signal, immediate execution), L2 (one-step delay),
  L3 (delay and costs) and L4SF (noisy, self-financing). Signal and indicator-ablated tasks,
  seeds 0–2, 20,000 interactions each: 24 runs. The 5,000 checkpoint is the same run after
  10 updates.
- **Gates.** The EXP-009 gates. L1 and L2 were the mandatory implementation gates for the
  historical runs.

## Main results

**PPO learned no level at either budget**, so under the protocol no historical run was made.

| Level, 20,000, deterministic | PPO gain over untrained | PPO vs best static | Signal response R (gate ≥ .15) | TD3-logit R | SAC R |
|---|---|---|---|---|---|
| L1 | +.004 | −.066 | .004 | .656 | .680 |
| L2 | +.008 | −.062 | .005 | .677 | .670 |
| L3 | −.105 | −.273 | .004 | .449 | .549 |
| L4SF | −.104 | −.114 | .001 | .067 | −.065 |

Means of three seeds. Every seed and both evaluation modes are in `levels_gates.csv` and
`levels_decisions.csv`. TD3-logit and SAC learned L1–L3 at 20,000 (EXP-009); neither learned
L4SF (EXP-009B).

- **The policy barely moved.** Effective asset count stayed at 3.98 of 4, and the largest mean
  weight rose only from .25 to about .27.
- **Turnover rose.** PPO's turnover grew to 36–39 on L1/L2, from 13–16 at 5,000, as the mean
  allocation began to react to noise features. On L3 and L4SF this extra trading paid costs
  and left PPO below its untrained start.
- **Updates were heavily constrained.** The actor's gradient norm grew from about .4 to about
  4.6. It was clipped at .5 in every minibatch after the fifth update. The ratio clip fraction
  rose to about 23%, and κ drifted upward from 399 to about 430, shrinking exploration
  ([diagnostics figure](levels_ppo_diagnostics.png)).
- **Known-answer check** (added after the gates failed; [`check010.py`](../../check010.py),
  [`known_answer.csv`](known_answer.csv)). The unchanged agent acted on L1's states, with the
  market reward replaced by a noise-free reward of c × (extra weight on the opportunity asset).
  Over three seeds, the mean deterministic extra weight on the opportunity asset reached .038
  (seeds .031–.046) at c = .62, the size of the real L1 signal, and .035 (.028–.044) at
  c = 10. With no reward (c = 0) it drifted by .002. So the update moves the right way in every
  seed, but at this rate learning cannot reach the R ≥ .15 gate within 20,000 interactions.
  A 16× larger reward did not help, which advantage normalisation alone would explain
  ([figure](known_answer.png)).

**Hypotheses** ([`hypotheses_levels.csv`](hypotheses_levels.csv)):
- **H1** (adaptive learning) not supported.
- **H2** (useful advantages under delay) not supported. The advantage was positively
  correlated with extra weight on the opportunity asset in 0 of 3 L2 signal seeds (mean −.025).
- **H3a** (more cost-aware on generated tasks) not supported.
- **H6** (needs more interactions than off-policy methods) supported against both TD3-logit
  and SAC under the predefined rule, but this says little. PPO learned nothing, so the data
  cannot tell "needs more than 20,000" from "does not learn at these settings". The rule also
  compares interactions, not optimisation: PPO took 1,600 actor gradient steps in 20,000
  interactions, against about 20,000 for TD3 and SAC.
- **H3b, H4, H5** were historical hypotheses and were not tested.

## What we learned

- Removing the critic's action gradient did not help. With these frozen settings, PPO's update
  moved the mean allocation in the right direction but far too slowly to learn even the
  strongest, noise-free signal in 20,000 interactions.
- The known-answer check points to the optimisation, not the reward signal. It does not
  establish the cause. Candidate explanations:
  - the small exploration at κ ≈ 400;
  - the gradient-norm limit;
  - the ratio objective at high concentration.
- **Caveats on that reading:**
  - PPO's ratio clipping is not a hard limit on how far allocations can move.
  - Gradient clipping does not shrink Adam's parameter steps in proportion, because Adam
    rescales by its own gradient history.
  - Advantage normalisation would by itself make a 16× larger reward give the same updates.
  - Equal interaction budgets are not equal optimisation budgets.
- These points framed EXP-010B, which measures the actual update sizes.

## Next decision

- **EXP-010's decision stands.** PPO at the frozen settings failed the implementation gates,
  so no historical PPO run was made.
- **Follow-up.** One bounded follow-up, EXP-010B, varies only the initial Dirichlet
  concentration (399, 40) and the gradient-norm limit (.5, 5) on L1. It is a separate
  experiment and does not revise this one.

---

## Details

- **Methods and equations:** [METHODS.md](METHODS.md).
- **Literature synthesis:** [LITERATURE.md](LITERATURE.md). PPO, GAE, Pardo et al. and the
  "37 implementation details" were all read in full.
- **Reproduction:** [REPRODUCE.md](REPRODUCE.md).
- **Checks, deviations and test results:** [checks.txt](checks.txt).
- **Protocol:** EXPERIMENTS.md, "EXP-010", hashed in [protocol.sha256](protocol.sha256) before
  training.

**Files**

| File | Contents |
|---|---|
| `levels_evaluation.csv` | Every PPO evaluation (untrained, 5,000, 20,000; both modes; 10 paths) |
| `levels_gates.csv`, `levels_decisions.csv`, `levels_learns.csv` | Gates per seed, per level and budget, learned or not (PPO, TD3-logit, SAC) |
| `levels_updates.csv`, `levels_ppo_diagnostics.csv` | Per-update PPO diagnostics, and their means per run |
| `advantage_usefulness.csv` | Advantage against extra weight on the opportunity asset |
| `hypotheses_levels.csv` | H1, H2, H3a, H6 |
| `known_answer.csv` | Known-answer diagnostic |
| `levels.png`, `levels_ppo_diagnostics.png`, `known_answer.png` | Figures |

![Generated levels](levels.png)

![PPO update diagnostics](levels_ppo_diagnostics.png)

![Known-answer diagnostic](known_answer.png)

**Limitations**
- Generated tasks only. The L1/L2 controls still reveal the regime through returns.
- Three seeds.
- The settings were proposed defaults, frozen without search. The result is specific to them.
- The historical hypotheses were not tested. The probe and historical runner (`probe010.py`,
  `exp010.py run`) were written and smoke-tested but not run, as the protocol requires.
