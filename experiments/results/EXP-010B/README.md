# EXP-010B | Bounded PPO follow-up: initial concentration and gradient-norm limit

> **In simple words**
>
> - **Question:** Was PPO slow because it explored too little, or because its updates were limited?
> - **What we found:** More exploration helped in all six comparisons, but not enough to pass. Allowing larger updates did not help.
> - **What it means:** Too little exploration was the bigger problem, but not the whole answer. PPO work stopped here.

20 December 2026 · Area 3, individual research · Generated data only (Level 1) · Uncommitted
pending independent review · Final bounded PPO investigation

## Problem

In EXP-010, Dirichlet PPO learned no generated level. A known-answer check showed its updates
moving the policy the right way, but very slowly. Three explanations were open:
- the small exploration at the initial Dirichlet concentration κ ≈ 400;
- the gradient-norm limit of .5, which clipped almost every minibatch;
- the probability-ratio objective.

## Motivation

Before abandoning PPO, test whether its failure depends on these two settings. Measure the
actual optimisation, not only the outcome.

## Intervention

- **Design.** A 2×2 comparison on Level 1 (strong observable signal, immediate execution, no
  costs).
  - Initial total concentration κ: 399 (EXP-010's "400") or 40.
  - Gradient-norm limit: .5 or 5.
  - Everything else is EXP-010 exactly.
- **Runs.** Signal and indicator-ablated tasks, seeds 0–2, 20,000 interactions: 24 runs.
- **Reuse of A.** Configuration A is EXP-010. It was rerun with the new instrumentation and
  reproduced the EXP-010 runs exactly: every logged step, every evaluation and every final
  actor (`reuse_A.csv`).
- **Gates.** The original EXP-009 gates. Levels 2 and 3 were to run only for a configuration
  that learned Level 1.
- **Protocol.** Hashed before any run (`protocol.sha256`), with the runner, analysis and
  tests.

## Main results

**No configuration learned Level 1. Under the predefined rule, PPO is closed and Levels 2
and 3 were not run.**

| Config (κ, limit) | Gain over untrained | vs best static | Signal response R (gate ≥ .15) | Capture (gate ≥ .25) | Seeds passing |
|---|---|---|---|---|---|
| A (399, .5) | +.004 | −.066 | .004 | −.052 | 0 |
| B (40, .5) | **+.106** | **+.036** | .049 | .029 | 0 |
| C (399, 5) | +.011 | −.059 | .007 | −.047 | 0 |
| D (40, 5) | +.061 | −.009 | .033 | −.007 | 0 |

Deterministic evaluation at 20,000, means of three seeds. Every seed and both modes are in
`gates.csv` and `decisions.csv`. For scale, TD3-logit and SAC reached R ≈ .66–.68 and capture
≈ .9 on this level (EXP-009).

- **Lower concentration helped (H1 supported).** B beat A, and D beat C, in R in all 6 paired
  seeds.
  - B raised the opportunity weight to .27–.34 (from .25), improved on its untrained actor in
    every seed, and beat the best static benchmark in 2 of 3.
  - It still captured at most 6% of the reference increment, against the 25% gate. Its R of at
    most .08 is half the gate.
  - B's turnover rose to 109–127 (A: 37–40). That is free at Level 1, but it would be costly
    on L3 and on historical data.
- **A higher gradient limit did not help (H2 mixed).** C was marginally above A (R higher in
  2/3 seeds, mean +.004). D was below B (higher in 1/3 seeds, mean −.016).
- **Clipping hardly changed the actual step size (H3: less than proportional).**
  - Raising the limit tenfold cut the share of clipped minibatches from 97% to 11%, and the
    gradient passed to Adam rose from .49 to 2.6.
  - But the actor's actual parameter change per Adam step grew only 1.20–1.29 times.
  - Adam divides each step by its running gradient magnitude, so most of the rescaling
    cancels.
  - The larger steps mostly raised the ratio clip fraction (to about .30 against .25) and the
    KL, not the signal response.
- **Exploration and advantage quality (H4, descriptive).**
  - At κ = 40, sampled weights varied 3.1 times as much around the mean (SD .066 against
    .021), matching the analytic value.
  - The correlation between the advantage and the sampled deviation on the opportunity asset
    rose from +.006 (A) to +.037 (B). It is still weak.
  - Over 40 updates the mean opportunity weight moved by +.054 in B against +.002 in A.

![Level 1 learning curves and optimisation mechanics](l1_learning_and_mechanics.png)

## What we learned

- **Exploration matters most.** PPO's slow learning in EXP-010 depended mainly on the initial
  concentration. With 3× wider sampling, each sample told the update more about which
  direction helps, and the policy moved about 20 times further towards the opportunity (sum of per-update changes, .054 against .0023).
  Even so, the per-sample signal remained weak (advantage–deviation correlation about .04),
  and 40 updates were far from enough.
- **Gradient clipping was not the binding constraint**, although it clipped almost every
  minibatch. Adam's normalisation absorbed it: a tenfold limit gave only about 25% larger
  parameter steps, and no better learning.
- **This changes the EXP-010 interpretation, not its decision.** PPO at the frozen settings
  was held back mainly by exploration, not by gradient clipping. No setting tried here came
  near the learning gate, while TD3 and SAC passed it at the same interaction budget.
- **Caveats.** These are sensitivity results from one generated task, three seeds and two
  values per factor. They do not identify a single causal mechanism.
  - The gradient limit also applies to the value network.
  - Lower κ also changes entropy and the size of the ratio's response to a mean change.
  - Interaction budgets are equal across algorithms; optimisation budgets are not (PPO takes
    1,600 actor steps here, TD3 and SAC about 20,000).

## Next decision

- **Close PPO without further tuning, as the protocol requires.** No configuration learned
  Level 1, so no L2, L3 or historical PPO run is justified, and none was made.
- **EXP-010's decision is unchanged.** EXP-010B is a separate follow-up.
- **What remains open.** A lower κ or more updates per interaction might eventually reach the
  gate. Testing that would be further tuning, which is outside this bounded investigation.
- **Next.** The Area 3 priority now moves to completing the coursework.

---

## Details

- **Protocol and hypotheses.** EXPERIMENTS.md, "EXP-010B", hashed in
  [protocol.sha256](protocol.sha256) at 20:32:58Z, before any run.
- **Methods.**
  - Settings are in `experiments/exp010b.py`.
  - The instrumentation reads the actor before and after each update and wraps Adam's step.
    It draws no random numbers; the tests check that training is bit-identical with and
    without it.
  - Gates are the unchanged `report009.gates`. Curves are deterministic evaluations every
    2,500 interactions on the EXP-009 L1 paths.
- **Checks and deviations.** [checks.txt](checks.txt).
- **Reproduction.** [REPRODUCE.md](REPRODUCE.md).

**Files**

| File | Contents |
|---|---|
| `reuse_A.csv` | A against EXP-010: steps, evaluations, final actors identical |
| `gates.csv`, `decisions.csv`, `learns.csv`, `l1_learns.csv` | Gates per seed, per config/budget/mode; learned or not |
| `paired.csv` | Paired differences per seed (B−A, D−C, C−A, D−B) |
| `mechanics.csv`, `mechanics_per_seed.csv` | Per-update optimisation measurements, averaged |
| `curves.csv` | Learning curves (R, capture, opportunity weight, turnover) |
| `hypotheses.csv` | H1–H4 |
| `l1_learning_and_mechanics.png` | Figure |
