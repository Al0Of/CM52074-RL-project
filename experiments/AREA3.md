# Area 3 research summary: reinforcement learning for portfolio allocation

Individual research by Ablaye Dia, branch `ablaye/rl-investigation`, development data only.
This page is the short version. Each experiment below follows the same six headings and
links to its full report, figures and commit. The full reports are unchanged and remain
the record. Formal protocols are in [EXPERIMENTS.md](EXPERIMENTS.md). Last updated
20 December 2026.

**Status: algorithm development closed (20 December 2026).** Every experiment is committed
locally as a separate research record (commit under each entry); from EXP-006 onwards each was
checked against an independent review archive before commit. No final evaluation protocol has
been agreed, and the test split remains untouched.

## The setting

**Task.** An agent allocates wealth across ten stocks and cash once per trading day. The
broker is realistic:
- 1% quoted spread (half paid per trade) and 2 bp commission;
- trades below 2% of wealth are skipped;
- orders execute at the next close (one-step delay);
- no borrowing (self-financing).

**Reward.** The daily log return after costs, scaled by .0157 and clipped to ±2.

**Benchmarks.** Learned policies are judged against:
- their own untrained actor (+.089 validation log wealth, effectively near-equal weights);
- equal-weight rebalancing (+.088);
- equal-weight buy-and-hold (+.079).

**Data.**
- One frozen historical snapshot (SHA-256 `5a38da51…8c162`) with a chronological 60/20/20
  split: 1,494 training decisions and 489 validation decisions.
- Generated markets with known opportunities (EXP-008B onwards).
- The test split has never been built.

**Fixed settings from EXP-005 onwards.**
- Holdings-aware state.
- γ .99, batch 64, replay 10,000.
- Seeds 0–2 on one CPU thread.
- Turnover and concentration penalties at zero.

## Overall picture

1. **No agent has learned a useful historical policy.**
   - Every gradient-based agent lost heavily through over-trading.
   - The only positive results came from copying a static portfolio: a single locked asset
     (TD3-logit, EXP-009B), or equal weights held in place by a penalty (EXP-008B).
2. **The action-value critic is the recurring weak link.** On held-out historical states,
   Q(s, a) never ranked actions better than chance (EXP-004 to EXP-009B), although the same
   architecture can represent execution costs when trained supervised (EXP-005A).
3. **Learning is possible on clean generated markets.** SAC and TD3 learned to follow a
   strong, observable signal after about 20,000 interactions (EXP-009), but not on the noisy
   generated task.
   PPO did not learn even the easiest level (EXP-010). Wider initial exploration helped, but
   not enough (EXP-010B).
4. **A longer historical budget did not resolve learning (EXP-009B).** Twenty thousand
   interactions are 13 passes over the same 1,494 days, not new market information. Other
   budgets or protocols were not tested and could still help.

---

## EXP-001: Actor score transformation

**Problem.** The shared actor turned scores into weights by dividing by the standard
deviation of the *whole batch*. That made a state's action depend on other states in the
same minibatch, and made acting differ from learning.

**Motivation.** A policy must give the same action for the same state, or the critic and
actor train on actions the agent never takes.

**Intervention.** Code diagnostic comparing three transformations (batch-scaled,
per-state-scaled and plain softmax) on synthetic scores.

**Main results.** Batch scaling couples states (a defect). Per-state scaling removes the
coupling but caps how concentrated a portfolio can be. Plain softmax allows any allocation
but can saturate.

**What we learned.** Plain per-state softmax is the right default. Saturation must be
watched, and it later proved important (EXP-005, EXP-008, EXP-009B).

**Next decision.** All later agents use per-state softmax. The shared notebook code change
was left for group approval.

Links: [record](EXPERIMENTS.md#exp-001--actor-score-transformation-and-batch-independence) ·
[results](results/EXP-001/results.json) · commit `c1f5ba5`

## EXP-002: Target smoothing on the simplex

**Problem.** TD3 adds noise to target actions, but noisy portfolio weights are no longer a
valid portfolio.

**Motivation.** TD3 needs a smoothing method that respects long-only, fully invested
weights.

**Intervention.** A synthetic comparison of noise on the scores before softmax (logit, L)
with noise on the weights followed by projection onto the simplex (P).

**Main results.** L stops smoothing once the policy saturates. P keeps smoothing but is
biased at the edge of the simplex. Neither was better overall.

**What we learned.** The two methods fail in different regions. Their economic effect could
only be settled in training.

**Next decision.** Keep both as TD3 variants, compared later in EXP-007.

Links: [record](EXPERIMENTS.md#exp-002--target-policy-smoothing-on-the-simplex) ·
[results](results/EXP-002/results.json) · commit `88ff537`

## EXP-003: First historical pilot

**Problem.** Does any of the four agents (DDPG and three TD3 variants) learn a profitable
allocation after costs?

**Motivation.** Establish a reproducible financial baseline before any refinement.

**Intervention.** Seed 0, 5,000 interactions each, frozen checkpoints evaluated on the
whole validation period.

**Main results.** All 20 checkpoints trailed the untrained actor (+9.1%). Final returns were
−98.6%, −95.9%, −98.0% and −93.5%. Turnover and the 1% spread dominated.

**What we learned.** The agents trade far too much. Costs turn that into near-total losses.

**Next decision.** Separate the cost effect from the learning failure (EXP-004).

Links: [report](results/EXP-003/README.md) · figures: [wealth](results/EXP-003/wealth.png),
[learning](results/EXP-003/learning.png), [behaviour](results/EXP-003/behaviour.png) ·
commit `5b80c3f`

## EXP-004: Costs and critic discrimination

**Problem.** How much of EXP-003's collapse do costs explain, and can the critic tell good
actions from bad?

**Motivation.** Over-trading could be cost-blindness, or a sign that the critic gives the
actor no useful direction.

**Intervention.** Offline replay of the frozen EXP-003 runs across seven spreads, with
critic probes on candidate allocations. No retraining.

**Main results.**
- The actors still turned over 564–825 times their wealth at zero spread.
- The critic's value range across candidates was 21–72 times too narrow.
- Identical observed states carried different execution costs.

**What we learned.**
- Costs amplify the losses but do not cause them.
- The critic barely distinguishes actions.
- The state hides the agent's actual holdings.

**Next decision.** Add actual holdings to the state (EXP-005).

Links: [report](results/EXP-004/README.md) · figure: [diagnostics](results/EXP-004/diagnostics.png) ·
commit `21afb31`

## EXP-005: Holdings-aware state (with EXP-005A)

**Problem.** Does seeing its real holdings let the agent learn cost-aware trading?

**Motivation.** EXP-004 showed that the state was ambiguous about execution costs.

**Intervention.** A holdings-aware state for actor and critic (EXP-005), three seeds. A
supervised test of whether the critic architecture can represent costs at all (EXP-005A).

**Main results.**
- Holdings resolved the state ambiguity but gave no consistent gain in wealth, turnover or
  critic ranking.
- Low turnover came from the policy saturating on one asset, not from cost awareness.
- Trained supervised, the same critic ranked candidates by cost correctly in 94–96% of
  pairs.

**What we learned.** The architecture can represent costs. The failure lies in learning
them through reinforcement learning.

**Next decision.** Keep holdings in the state and study credit assignment under the delay
(EXP-006).

Links: [EXP-005 report](results/EXP-005/README.md), [EXP-005A report](results/EXP-005A/README.md) ·
figures: [financial](results/EXP-005/financial.png), [critic](results/EXP-005/critic.png),
[capacity](results/EXP-005A/capacity.png) · commit `71b2c5e`

## EXP-006: Delayed credit assignment

**Problem.** With one-step execution, an action changes the *second* reward, not the first.
Does one-step temporal-difference learning miss it?

**Motivation.** A missing action effect in the first reward could explain the flat critic.

**Intervention.** Paired counterfactual histories. Retrained critics with one-step,
observed two-step and corrected two-step targets on fixed replay.

**Main results.**
- The first reward carried no action contrast; two-step targets restored it.
- Held-out ranking agreement did not improve: 44.4% (one step), 43.9% and 41.9%.

**What we learned.** The delay is real but not the bottleneck. Better targets alone did
not make the critic rank held-out actions.

**Next decision.** Keep standard one-step TD and run the formal TD3 mechanism study
(EXP-007).

Links: [report](results/EXP-006/README.md) · figures: [targets](results/EXP-006/targets.png),
[coverage](results/EXP-006/coverage.png) · commit `1aa2c29`

## EXP-007: TD3 mechanism study (principal comparison)

**Problem.** Which TD3 ingredients (twin critics, delayed updates, target smoothing) help
in this setting?

**Motivation.** These mechanisms are meant to correct critic approximation error, the
suspected cause.

**Intervention.** Seven arms from corrected DDPG to full TD3, three seeds: 21 runs and 105
evaluated checkpoints.

**Main results.**
- No checkpoint reached equal rebalancing.
- Mean final validation log wealth: DDPG −2.48, TD3-logit −2.61, TD3-projection −3.79.
- Logit smoothing beat projection in every seed.

**What we learned.** The mechanisms changed stability and saturation but did not create
economic learning. Critic rankings stayed unreliable.

**Next decision.** Close the ablation without tuning. Try one bounded refinement
(EXP-008).

Links: [report](results/EXP-007/README.md) · figures: [learning](results/EXP-007/learning.png),
[ablation](results/EXP-007/ablation.png), [stability](results/EXP-007/stability.png) ·
commit `4b7bec7`

## EXP-008: Turnover penalty

**Problem.** Can a penalty on turnover in the actor's objective stop the over-trading?

**Motivation.** Turnover was the direct cause of the losses.

**Intervention.** One fixed penalty coefficient for DDPG and TD3-logit, three seeds. Costs
stay in the reward.

**Main results.**
- All six runs improved wealth, and turnover fell by 99.5%.
- Five runs locked onto one asset for 336–408 consecutive closes.
- Both algorithms failed the concentration and saturation safeguards.

**What we learned.** The penalty cut trading by freezing the policy, not by teaching it
when to trade.

**Next decision.** Keep the implementation with the coefficient at zero. Test weaker and
diversifying penalties (EXP-008B).

Links: [report](results/EXP-008/README.md) · figures: [wealth](results/EXP-008/wealth.png),
[concentration](results/EXP-008/concentration.png), [paired](results/EXP-008/paired.png) ·
commit `e2607e2`

## EXP-008B: Turnover and concentration trade-off

**Problem.** Can weaker turnover penalties, or an added concentration penalty, keep the
savings without collapse?

**Motivation.** EXP-008 traded over-trading for concentration lock-in.

**Intervention.** Six TD3-logit configurations, three seeds, plus a generated market with
known opportunities.

**Main results.**
- Concentration penalties passed every EXP-008 gate only by staying at near-equal weights.
- Weaker turnover penalties either over-traded or concentrated.
- Nothing learned to respond on the generated market.

**What we learned.** Regularisation moves the policy between failure modes. The gate did
not detect static copying.

**Next decision.** Both coefficients stay at zero; no confirmation run. Move to stochastic
policies (EXP-009).

Links: [report](results/EXP-008B/README.md) · figures: [trade-off](results/EXP-008B/tradeoff.png),
[concentration](results/EXP-008B/concentration.png), [generated task](results/EXP-008B/synthetic.png) ·
commit `78138d9`

## EXP-009: Dirichlet SAC and progressive generated levels

**Problem.** Does a stochastic policy defined on the portfolio simplex learn where
deterministic actors failed?

**Motivation.** A Dirichlet policy explores without leaving the simplex, and SAC's entropy
term resists saturation.

**Intervention.** SAC with a Dirichlet actor. Four generated levels of increasing
difficulty with known reference policies. A 5,000-interaction historical pilot.

**Main results.**
- At 5,000 interactions SAC learned no level.
- At 20,000 it learned L1–L3, with critic discrimination rising to 70–99%.
- Historically at 5,000 it lost like TD3 (−2.61) while staying diversified.

**What we learned.** The implementation can learn, but it needs far more interactions than
the historical protocol allowed. Diversification did not prevent cost losses.

**Next decision.** Keep SAC and the Dirichlet actor as the stochastic baseline. Test a
longer historical budget (EXP-009B).

Links: [report](results/EXP-009/README.md) · figures: [levels at 5,000](results/EXP-009/levels_5000.png),
[levels at 20,000](results/EXP-009/levels_20000.png), [financial learning](results/EXP-009/financial_learning.png) ·
commit `167d87b`

## EXP-009B: Longer historical training

**Problem.** Does training DDPG, TD3-logit and SAC for 20,000 interactions fix historical
learning?

**Motivation.** SAC needed 20,000 interactions on generated tasks, so 5,000 might simply
have been too few.

**Intervention.** Nine 20,000-interaction runs with 12 validation checkpoints,
training-period evaluation, critic probes, and a self-financing version of the hardest
generated task (L4SF).

**Main results.**
- Critic ranking stayed at chance for all three algorithms.
- Mean validation log wealth: SAC −2.50, DDPG −1.63, TD3-logit +.12.
- TD3-logit's gain was a different single asset held in each seed, matching that asset's
  buy-and-hold.
- Nothing learned L4SF.

**What we learned.** The budget was not the binding constraint. Extra passes over one
history gave either more trading or a static lock-in.

**Next decision.** No confirmation of TD3-logit. Test an on-policy method that does not use
critic action gradients (EXP-010).

Links: [report](results/EXP-009B/README.md) · figures: [learning curves](results/EXP-009B/learning_curves.png),
[training–validation gap](results/EXP-009B/train_validation_gap.png),
[critic diagnostics](results/EXP-009B/critic_diagnostics.png), [L4SF](results/EXP-009B/l4sf.png) ·
commit `f95afa0`

## EXP-010: Dirichlet PPO

**Problem.** Does on-policy learning from realised trajectory advantages, with no action
gradient from a critic, avoid the critic bottleneck?

**Motivation.** Every earlier actor followed ∂Q/∂a from a critic that could not rank
actions. PPO only needs a state-value baseline and realised returns.

**Intervention.** PPO with the EXP-009 Dirichlet actor and a separate value network. The
generated levels at 5,000 and 20,000 interactions. Historical runs at 20,000 if the
L1/L2 gates allow.

**Main results.**
- PPO learned no level, at 5,000 or 20,000 interactions.
- Its signal response stayed at about .004 against .45–.68 for TD3 and SAC.
- On the costly levels, extra trading left it below its untrained start (−.10).
- Under the protocol, no historical run was made.
- A known-answer check with noise-free rewards showed the update moving the right way in every
  seed, but only to +.04 extra weight in 20,000 interactions, whatever the reward scale.

**What we learned.** Dropping the critic's action gradient did not help at these frozen
settings. The optimisation moved the policy too slowly. Possible reasons:
- small exploration at κ ≈ 400;
- gradient clipping on every minibatch;
- the ratio objective.

These are hypotheses: ratio clipping is not a hard bound, Adam partly offsets gradient
clipping, and PPO takes far fewer actor updates per interaction. At 20,000 interactions PPO made
1,600 actor updates, TD3 about 10,000 (9,968, with policy delay 2) and SAC about 20,000 (19,937).

**Next decision.** The decision stands: no historical PPO. One bounded follow-up, EXP-010B, tests
the initial concentration and the gradient limit on L1.

Links: [report](results/EXP-010/README.md) · figures: [levels](results/EXP-010/levels.png),
[PPO diagnostics](results/EXP-010/levels_ppo_diagnostics.png), [known answer](results/EXP-010/known_answer.png) ·
commit `a479b81`

## EXP-010B: Bounded PPO follow-up (final PPO investigation)

**Problem.** Was PPO's slow learning in EXP-010 caused by its small initial exploration, by
gradient clipping, or by neither?

**Motivation.** Before abandoning PPO, check whether its failure depends on two settings, and
measure the actual optimisation rather than assume it.

**Intervention.**
- A 2×2 on Level 1: initial Dirichlet concentration κ 399 or 40, crossed with gradient-norm
  limit .5 or 5. Everything else as EXP-010.
- Three seeds, with signal and control tasks.
- Configuration A reproduced EXP-010 exactly.

**Main results.**
- No configuration learned Level 1, so Levels 2 and 3 were not run.
- Lowering κ to 40 helped in every paired seed. With limit .5 (B), the gain over untrained was
  +.106 and B beat the best static benchmark in 2/3 seeds. But its signal response was only
  .05 against the .15 gate, and it captured at most 6% of the reference increment.
- A tenfold gradient limit cut clipping from 97% to 11% of minibatches, yet Adam's actual
  parameter steps grew only 1.2–1.3 times, and learning did not improve.

**What we learned.** Exploration, not gradient clipping, was PPO's main limit at these
settings. Even with three times wider sampling, the advantage signal per sample stayed weak
and 40 updates were far from enough. TD3 and SAC passed the same level at the same budget.

**Next decision.** PPO is closed without further tuning. EXP-010's decision is unchanged. The
Area 3 priority is now completing the coursework.

Links: [report](results/EXP-010B/README.md) ·
figure: [learning and mechanics](results/EXP-010B/l1_learning_and_mechanics.png) ·
commit `3f7b43c`

---

## Qualifications and open limitations

What the experiments do **not** show:
- **PPO exploration (EXP-010B).** Wider initial exploration improved PPO. Lowering κ also
  changes the policy's entropy and how strongly the probability ratio reacts to a change in the
  mean, so the effect of exploration is not fully isolated from these.
- **PPO gradient limit (EXP-010B).** The gradient-norm limit applied to the value network as
  well as the actor, so its effect is not purely on the policy update.
- **Optimisation budgets.** Equal interaction budgets are not equal optimisation budgets. At
  20,000 interactions TD3 made about 10,000 actor updates, SAC about 20,000 and PPO 1,600. The
  EXP-010 and EXP-010B reports say "about 20,000 for TD3 and SAC"; for TD3's actor the
  correct figure is 9,968.
- **Holdings and TD targets (EXP-005, EXP-006).** A holdings-aware state and stronger
  (two-step) TD targets did not resolve learning under the conditions tested. That does not
  prove these factors are irrelevant.
- **Training budget (EXP-009B).** The 20,000-interaction historical budget did not resolve
  learning. Benefits from other budgets or protocols cannot be excluded.
- **Market predictability.** Whether the historical market holds exploitable, predictable
  structure at all, after costs, was never tested. It remains a hypothesis, and could explain
  the historical failures as much as any algorithmic cause.

Other limitations:
- **One market history.** The validation period has been used many times. Three seeds give
  repeatability evidence, not generality.
- **No final evaluation.** No test-set protocol has been agreed, and no test data have been
  accessed.
- **Generated-task controls.** The L1/L2 indicator-ablated controls still reveal the regime
  through returns.
- **Comparisons across algorithm families** (for example PPO against SAC) change several
  things at once. They do not isolate one mechanism.

## EXP-011 | 28 December 2026 | bounded follow-up

[Exploration verification](results/EXP-011/README.md). The shared-map sampler check found wider coverage and larger moves from equal logits. The budget stop preceded primary training. No change to the EXP-010B selection decision.

**Closed after implementation audit and fixed-logit sampling checks.** [Report figure](results/EXP-011/report.png) uses Chris Pitcher’s exploration and SOM approach. All cells visited does not imply complete simplex coverage. No trained-policy comparison or final selection. TD3-logit remains a reference only.

**Review qualification (29 December 2026).** "Wider coverage" refers to SOM-cell occupancy on a map fitted to the same uniform Dirichlet distribution that the replacement arm samples, so full occupancy was practically certain by construction. The Gaussian–replacement contrast also changes magnitude and replacement behaviour, not only geometry. The report figure is a seed average (see [README §7](results/EXP-011/README.md)).

## Post-audit qualifications | 29–30 December 2026

These qualifications refine the wording of earlier summaries in this file. They change no number,
gate, decision or accepted result, and the experiment reports above are kept as written. Each item
was recomputed from the committed files cited.

1. **Random-agent comparison.**
   - Without penalties, historical policies at 5,000 interactions were, on average, at or near the
     random agents (EXP-007 arm means −2.20 to −3.79 against a random mean of −2.35); 3 of 21
     EXP-007 runs exceeded every random seed (`results/EXP-007/final.csv`,
     `results/EXP-009B/benchmarks.csv`).
   - At 20,000 interactions, DDPG exceeded every random seed in 2 of 3 seeds and SAC in 1, narrowly
     (`results/EXP-009B/evaluations.csv`).
   - TD3-logit's positive validation wealth at 20,000 is a static single-asset hold.
   - "No historical agent beat random" should therefore not be used.
2. **Critic ranking.** EXP-004 single-seed Q1 concordance reached .61–.66 for DDPG and TD3-logit
   (`results/EXP-004/rankings.csv`; TD3-logit .660–.662). EXP-009B three-seed means at 20,000
   were .44–.55 (`results/EXP-009B/critic_rankings.csv`). Read "never ranked actions better than
   chance" (Overall picture, item 2) as "no consistent or reliable ranking".
3. **Costs.** EXP-004's constant turnover across spreads is a property of the frozen replay. At
   zero spread, two of four frozen policies roughly matched equal weighting and two still lost
   (`results/EXP-004/spread.csv`). Costs were the main loss channel but not shown to be the sole
   cause.
4. **Interventions.** Holdings state, two-step targets, the TD3 mechanisms, turnover and
   concentration penalties, a four-fold budget and PPO were each individually insufficient to
   resolve the historical learning problem. None is thereby ruled out as a contributing factor.
5. **Generated Level 3.** L3 shares the cost and delay assumptions of the historical broker in a
   separate NumPy implementation; it is not the same broker. The L3 reference rule acts on the
   observed indicator and holds its current weights when no signal is present; it has no access
   to the true regime (`experiments/levels009.py`).
6. **Five thousand interactions.** On the generated levels SAC passed no level at 5,000, but
   TD3-logit passed L2 in 3 of 3 seeds (`results/EXP-009/levels_gates.csv`).
