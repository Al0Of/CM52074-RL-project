# EXP-005 | Holdings-aware portfolio learning

> **In simple words**
>
> - **Question:** Does the agent trade better if it can see what it really holds?
> - **What we found:** Not consistently. All 60 trained versions still lost 60% to 98%.
> - **What it means:** Missing information about holdings was not enough to explain the failure.

18 December 2026 · Provisional individual study · Seeds 0–2 · Validation only

**Adding actual holdings to the state did not produce a consistent improvement
in critic discrimination, turnover or net wealth.** In the supervised
diagnostic (EXP-005A), the existing attention critic ranked candidate
allocations by execution cost correctly 94–96% of the time with either
state. Inside RL, the same critics ordered the same kind of candidates at
about chance level (43–64% agreement). They agreed no better than chance even
with the direct execution cost. This held with and without holdings, for
corrected DDPG and TD3-projection, at 1,000, 3,000 and 5,000 interactions.
Every one of the 60 trained checkpoints lost 60–98% of validation wealth
while the untrained actor gained 9.1–9.6%.

Missing portfolio information was therefore not the binding constraint in
these runs. The supervised result shows that the critic architecture can
represent execution-cost differences under controlled conditions. It does
not entirely rule out architectural limits in learning long-horizon expected
returns. The evidence is most consistent with a weak learning signal: what TD
learning from noisy, clipped rewards with a one-step delay extracts about
the consequences of an action within 5,000 interactions. This is a working
explanation, not an established sole cause. Three seeds give preliminary
repeatability evidence, not statistical proof.

![Validation learning curves](learning.png)

## Hypotheses and verdicts

Pre-registered in [EXPERIMENTS.md](../../EXPERIMENTS.md) before results.

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H5 | The existing critic can represent execution-cost differences given sufficient information | **Supported** | Supervised held-out ranking 94–96%, contrast slope ≈ 1, both states ([EXP-005A](../EXP-005A/README.md)) |
| H1 | Holdings improve critic action discrimination | **Not supported** | Paired agreement gains inconsistent across stages, histories and algorithms; final DDPG 1/3 and 0/3 seeds |
| H2 | Holdings reduce preference for costly reallocations | **Not supported** | At 5,000: DDPG 1/3 and 0/3 seeds, TD3 0/3 and 2/3 |
| H3 | Holdings reduce turnover and costs | **DDPG 2/3 seeds, TD3 1/3** | Turnover change B−A −82× on average, D−C +54× |
| H4 | TD3 benefits more than DDPG | **Not supported** | Paired log-wealth change D−C −0.35, B−A +0.28 |

Net financial improvement was not consistent: B−A improved log wealth in 2
of 3 seeds, D−C in 1 of 3. Across all 15 seed-checkpoint pairs, holdings
gave higher wealth in 7 of 15 for DDPG and 5 of 15 for TD3.

## Protocol

| Setting | Value |
|---|---|
| Configurations | A DDPG original, B DDPG holdings, C TD3-projection original, D TD3-projection holdings |
| Seeds, budget | 0, 1, 2; 5,000 interactions (3 full episodes plus 518 steps); validation at 1,000–5,000 |
| Unchanged from EXP-003 | Snapshot SHA-256 `5a38da51…8c162`, chronological 60/20/20 split, asset order, Env2 preprocessing, 1% spread, 2 bp commission, 2% threshold, one-step delay, sales first with proportional funding, reward scale 0.01570 with ±2 clip, γ 0.99, τ 0.005, Adam 1e-4/1e-3, batch 64, replay 10,000, score noise 0.1, policy delay 2, projection smoothing 0.025/0.0625, benchmarks |
| State variant | `--state holdings`: broker's actual pre-decision risky weights plus derived cash appended per asset to actor and critic inputs; zero-initialised new columns |
| Parameters | Actor 24,929 → 24,993; critic 26,017 → 26,081 (+64 each) |
| Environment | CPU, one thread, Python 3.12.10, PyTorch 2.10.0+cpu, NumPy 2.5.5, tradingenv 0.1.3; HEAD `f02b742` plus the uncommitted EXP-003/004/005 changes |

**Protocol equality.** All twelve `run.json` files agree on data,
preprocessing, reward, architecture settings and every non-algorithm
hyperparameter ([protocol.csv](protocol.csv)). The first 600 interactions of
seed 0 of every configuration reproduced bit for bit in an isolated rerun.
Complete 5,000-interaction runs and seeds 1–2 were not rerun, so full-run
reproducibility is expected from the deterministic CPU setup but not
demonstrated.

**Why the EXP-003 seed-0 runs were not reused.** They match on data,
preprocessing, reward and configuration except `device`. The CUDA
exploration generator produces a different noise stream, so CPU and CUDA
seed 0 diverge from the first submitted action (maximum weight difference
0.022 at step 1). They also lack the intermediate critics needed below. As a
cross-device reference: EXP-003 CUDA DDPG and TD3-projection seed 0 ended at
−98.62% and −93.51%; their CPU reruns (A-0, C-0) ended at −92.14% and
−97.20%. Seed-level outcomes are this sensitive to the noise stream.

**Initialisation control.** With the same seed, untrained holdings-aware
networks compute exactly the original functions. The untrained A and B
actors produced identical validation logs for every seed (+9.06%, +9.63%,
+9.32%), so every paired difference arises during learning.

## Financial results at 5,000 interactions

Frozen actors, 489 validation steps from 1,000,000 cash. Log wealth is
log(V_end / V_0). Execution and market terms are the additive log
contributions defined in [EXP-003 methods](../EXP-003/METHODS.md).

| Run | Return | Log wealth | Sharpe | Max DD | Turnover | Execution log | Market log | Near replacements | HHI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-0 DDPG orig | −92.14% | −2.54 | −5.71 | −92.1% | 564× | −2.94 | +0.39 | 236 | 0.90 |
| A-1 | −96.77% | −3.43 | −6.49 | −96.8% | 692× | −3.61 | +0.17 | 303 | 0.90 |
| A-2 | −89.94% | −2.30 | −4.63 | −89.9% | 392× | −2.05 | −0.25 | 180 | 0.98 |
| B-0 DDPG hold | −98.49% | −4.20 | −10.29 | −98.5% | 832× | −4.33 | +0.14 | 329 | 0.71 |
| B-1 | −90.12% | −2.32 | −4.98 | −90.3% | 392× | −2.04 | −0.27 | 163 | 0.92 |
| B-2 | −60.47% | −0.93 | −1.46 | −70.2% | 177× | −0.93 | −0.00 | 36 | 0.87 |
| C-0 TD3-P orig | −97.20% | −3.58 | −7.37 | −97.2% | 778× | −4.05 | +0.47 | 309 | 0.79 |
| C-1 | −92.90% | −2.65 | −5.46 | −93.1% | 535× | −2.78 | +0.14 | 126 | 0.67 |
| C-2 | −98.31% | −4.08 | −8.39 | −98.3% | 844× | −4.39 | +0.31 | 362 | 0.76 |
| D-0 TD3-P hold | −97.84% | −3.83 | −7.66 | −97.9% | 781× | −4.07 | +0.23 | 367 | 0.91 |
| D-1 | −98.22% | −4.03 | −7.29 | −98.3% | 798× | −4.16 | +0.13 | 342 | 0.78 |
| D-2 | −96.96% | −3.49 | −7.37 | −97.0% | 741× | −3.85 | +0.36 | 252 | 0.70 |
| Untrained (seeds 0/1/2) | +9.06 / +9.63 / +9.32% | 0.09 | 0.36–0.38 | −20.8% | 1.33–1.37× | −0.01 | +0.10 | 0 | 0.10 |
| Equal rebalance | +9.18% | 0.09 | 0.36 | −20.8% | 1.33× | −0.01 | +0.10 | 0 | 0.10 |
| Buy and hold | +8.23% | 0.08 | 0.34 | −20.1% | 1.00× | −0.01 | +0.09 | 0 | 0.10 |
| Random (seed 0) | −90.73% | −2.38 | −6.84 | −90.7% | 458× | −2.38 | +0.00 | 0 | 0.18 |

No constraint violations occurred in any of the 69 validation runs.

**Paired differences, holdings minus original, by seed (0 / 1 / 2) and mean.**

| Pair | Log wealth | Sharpe | Turnover | Execution log | Near replacements | HHI |
|---|---|---|---|---|---|---|
| B − A (DDPG) | −1.65 / +1.12 / +1.37, **+0.28** | −4.58 / +1.50 / +3.17 | +268 / −300 / −215, **−82** | −1.40 / +1.56 / +1.12 | +93 / −140 / −144 | −0.18 / +0.02 / −0.11 |
| D − C (TD3-P) | −0.26 / −1.39 / +0.59, **−0.35** | −0.29 / −1.83 / +1.01 | +3 / +263 / −103, **+54** | −0.02 / −1.37 / +0.54 | +58 / +216 / −110 | +0.12 / +0.11 / −0.06 |

Seed-to-seed differences within one configuration (DDPG original: −2.30 to
−3.43 log wealth) were as large as the paired effects. Execution remained the
dominant loss: the execution log term exceeded the market term in magnitude
in all 12 runs.

![Final outcomes by seed](financial.png)

**Learning curves.** Mean validation log wealth fell from +0.09 (untrained)
to about −2.7 for both DDPG variants at 1,000 interactions and then drifted
(final means −2.76 original, −2.48 holdings). TD3-projection fell steadily
through 5,000 (final means −3.43 original, −3.79 holdings). No trained
checkpoint came close to the untrained actor. The best three were B-2 at
5,000 (−60.5%), D-0 at 1,000 (−69.9%) and B-1 at 2,000 (−75.9%). Raw [validation table](validation.csv) and
[paired table](paired.csv) cover every checkpoint.

## Training behaviour

Means over seeds of 500-step windows ([diagnostics.csv](diagnostics.csv)).

| Config | Exploration L1, first → last 500 | Assets moved ≥ 2% by noise, last 500 | Steps at ≥ 99% weight, last 500 | Critic grad, last 500 | Actor grad, last 500 | TD3 critic disagreement |
|---|---|---:|---:|---:|---:|---:|
| A | 0.050 → 0.014 | 0.24 | 60% | 10.2 | 0.043 | — |
| B | 0.050 → 0.017 | 0.28 | 61% | 11.5 | 0.073 | — |
| C | 0.074 → 0.042 | 0.65 | 10% | 7.7 | 0.031 | 0.36 |
| D | 0.074 → 0.036 | 0.57 | 22% | 7.9 | 0.039 | 0.36 |

The lowest-turnover runs were saturated, not economical. B-1, B-2 and A-2
spent 85–95% of their last 500 training steps with at least 99% in one
asset. Their exploration noise moved allocations by only 0.001–0.004 in L1.
In the final partial training episode, B-1 and B-2 executed 214 and 260
fills and kept wealth within ±0.35%; A-0 executed 1,763 fills and lost 94%.
Reduced turnover in those seeds therefore coincided with the
policy collapsing onto a near-fixed concentrated portfolio where noise no
longer reaches the order threshold. It was not learned cost-awareness. No
gradient norm vanished. Critic and actor gradient norms grew throughout.

![Training behaviour](behaviour.png)

**Computation.** Isolated single-thread throughput over 600 steps: A 25.7,
B 25.5, C 21.8, D 21.5 interactions per second (holdings +1%). The parallel
production runs took 355–470 s each under contention ([compute.csv](compute.csv)).
DDPG made 4,937 critic, actor and target updates; TD3 4,937 critic and 2,468
actor and target updates.

## Critic diagnostics at 1,000, 3,000 and 5,000 interactions

Design as EXP-004: validation indices 12, 41, …, 447, five candidates (repeat,
equal, concentrated, replacement, actor), branches reconstructed exactly from
cash with all broker checks. **Common history:** the seed-0 Dirichlet
benchmark submissions, verified identical to the EXP-003 random run and
shared by all twelve runs. **Own history:** the snapshot's own frozen
validation submissions; the actor branch reproduced all 20 logged outcomes.
Continuations: frozen online policy (realised G_h), submissions held at the
candidate (realised S_h), target policy with matched smoothing draws (Y_h,
with a bootstrapped tail). E2 is the execution diagnostic from EXP-005A
evaluated on the real broker. **Y_h and E2 are references, not true expected
Q-values.** 72 snapshot-history combinations, 23,040 20-step paths.

**Means over seeds at 5,000 interactions** (common / own history).

| Config | Q1 range | Y20 range ÷ Q1 range | Agreement with G20 | with S5 | with E2 | Prefers costlier and worse than repeat | Holdings sensitivity |
|---|---|---|---|---|---|---|---|
| A | 0.041 / 0.040 | 66 / 71 | 0.51 / 0.61 | 0.52 / 0.56 | 0.49 / 0.59 | 39% / 22% | — |
| B | 0.048 / 0.052 | 67 / 61 | 0.52 / 0.55 | 0.49 / 0.54 | 0.51 / 0.59 | 31% / 32% | 0.030 / 0.021 |
| C | 0.015 / 0.016 | 108 / 87 | 0.52 / 0.47 | 0.51 / 0.54 | 0.53 / 0.47 | 40% / 42% | — |
| D | 0.016 / 0.016 | 99 / 83 | 0.43 / 0.52 | 0.49 / 0.55 | 0.44 / 0.55 | 46% / 32% | 0.014 / 0.014 |

Agreement is the share of untied candidate pairs ordered the same way as the
reference, over 16 dates × 10 pairs. At 1,000 interactions every Q1 range
was 0.001–0.003, 650–1,470 times smaller than the Y20 range. Ranges grew
with training but stayed 60–108 times smaller, wider than the 21–72 seen in
EXP-004's endpoint snapshots. Seed-mean agreement with G20, S5, E2 and Y20
stayed within 0.43–0.64 for every configuration, stage and history; single
seeds ranged 0.35–0.73 ([summary.csv](critic/summary.csv)).

**Paired holdings effects** ([paired.csv](critic/paired.csv)). The
pre-registered H1 criterion required higher agreement with both G20 and S5
in at least two of three seeds. DDPG met it at 1,000 and 3,000 on its own
history (3/3) and failed at 5,000 on both histories (1/3, 0/3). TD3 met it
only at 5,000 on its own history (2/3). Twelve cells were tested, so a few
passes are expected by chance, and the direction was not stable across
stages.

![Critic diagnostics](critic.png)

**Holdings sensitivity.** Holdings-aware critics did use holdings.
Replacing actual holdings with the pending vector changed Q1 by 0.0003–0.065
on training replay states. That is 11–93% (median per run) of each critic's
own within-state action range ([replay_sensitivity.csv](critic/replay_sensitivity.csv)),
growing with training. On EXP-004's constructed real-broker alias pairs
(identical window and pending vector, IBM 3% vs 1.9% cash), original critics
returned exactly equal Q1, as required. Holdings critics separated the pair
by 0.01–0.045 on average at 3,000 and 5,000 interactions, but there they
ordered it against the execution-cost difference in all 27 rows per
configuration and stage with a nonzero cost gap ([alias.csv](critic/alias.csv)). That gap is small (0.015
reward units), and Q also prices the different IBM and cash exposures, so
this shows a holdings response not explained by execution cost. It does not
by itself show a sign error.

**Twin-critic disagreement** on candidate actions rose from about 0.5 at
1,000 to 1.35–1.37 at 5,000 for both TD3 variants, 85 times their Q1 action
range. Holdings did not reduce it.

## Interpretation

1. **Not a capacity limit for execution-cost contrasts.** The same
   per-stock-plus-mean-pooling critic reproduced execution-cost contrasts at
   the right scale under supervision, so pooling and action conditioning
   can represent those differences. Whether the architecture can learn
   long-horizon expected returns, with market noise and bootstrapping, was
   not tested and remains open.
2. **Holdings remove aliasing that matters little for action ranking.**
   Actual holdings mostly determine the cost of the already-pending order,
   which is identical across candidates. EXP-005A predicted this before
   EXP-005C was inspected, and the RL results matched it.
3. **The learning signal is the most consistent explanation, not a proven
   sole cause.** Within-state Q1 ranges stayed
   one to three orders of magnitude below realised and bootstrapped
   contrasts, and rankings sat near chance even against the direct cost.
   Candidate-dependent reward first appears one step after the decision,
   while the clipped market component varies by up to ±2 reward units every
   step. Within 5,000 interactions, TD regression on these targets fitted
   state levels and barely moved action contrasts. Exploration was small
   (score noise 0.1 moved allocations by 0.01–0.07 L1) and collapsed when
   DDPG saturated, so the critic saw few deliberately different actions in
   the same state.
4. **Turnover reductions were not reliable evidence of learning.** Where
   holdings agents turned over less, they had saturated onto a concentrated
   portfolio.

## Decision and next steps

Per the pre-registered rule: critic discrimination did not improve, so the
next step is the critic's action conditioning and learning signal, not
larger training runs. EXP-005A shows that pooling can represent
execution-cost contrasts under supervision, which makes a pure
representational limit for those contrasts unlikely; it does not exclude
architectural limits for long-horizon returns. The next experiment should
target how action information reaches the critic during TD learning, while
keeping the architecture question open.

1. **Credit assignment under delay.** On frozen snapshots, compare TD targets
   with n-step or delay-aware targets (the candidate's own fill enters at
   t+1) using the existing replay. This is an offline measurement of signal
   strength per action, not a new algorithm.
2. **Action coverage.** Measure how often replay contains materially
   different actions near the same state. Test whether exploration that
   crosses the 2% threshold (EXP-007) is a prerequisite.
3. **Actor saturation.** Track how often the softmax policy reaches ≥ 99%
   concentration and its gradient there (EXP-001's saturation warning),
   since the lowest-turnover runs were saturated.
4. **Holdings variant.** Keep it as an optional state. It is cheap (+1%
   compute, +64 parameters per network), correctly aligned and removes a
   demonstrated aliasing, but it is not the binding constraint.

## Limitations

Three seeds on one validation history; seed variance is as large as the
effects. 5,000 interactions is short; later learning could differ. The
critic diagnostics use 16 dates and constructed candidates. Realised
outcomes share dates and are noisy. Y_h uses the same target networks it
evaluates. The holdings variant changes inputs only; a different
architecture or initialisation for the new columns could behave
differently. Validation was evaluated at every checkpoint but no checkpoint
was selected. Only the first 600 interactions of seed 0 were re-executed to
confirm determinism. The CPU runs are not seed-equivalent to the EXP-003 CUDA
runs. The test split remains untouched.

## Files

[validation.csv](validation.csv) all 69 validation runs ·
[paired.csv](paired.csv) / [paired_summary.csv](paired_summary.csv) ·
[training.csv](training.csv) per-episode training ·
[diagnostics.csv](diagnostics.csv) 500-step windows ·
[compute.csv](compute.csv) · [protocol.csv](protocol.csv) ·
[critic/](critic/) paths (gzip CSV), summaries, contrasts, replay and alias probes.
Private runs, checkpoints and step logs are in `../CM52074-EXP005/runs`
(hashes in the review archive).

## Reproduction

From the repository root with the EXP-003 private snapshot in
`../CM52074-EXP003` (see [FINANCIAL.md](../../FINANCIAL.md)) and the
pinned CPU environment plus matplotlib 3.11.2.

```powershell
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
$p = ".venv/Scripts/python.exe"
& $p -B -m pytest -p no:cacheprovider -q -m "not slow" -k "not test_critic_learns_the_correct_value_for_truncated_and_terminal_transitions and not test_run_episode_bootstraps_through_truncation_in_value_learning"   # 138 passed, as in EXP-003 checks
& $p -B -m experiments.capacity generate; & $p -B -m experiments.capacity directions; & $p -B -m experiments.capacity evaluate   # EXP-005A
$env:EXP005_WORKERS = "8"
& $p -B -m experiments.exp005 train       # 12 runs, ~8 min each under contention
& $p -B -m experiments.exp005 validate    # 69 frozen validations
& $p -B -m experiments.exp005 protocol    # protocol equality
& $p -B -W ignore -m experiments.critic005 collect 9   # ~25 min
& $p -B -W ignore -m experiments.exp005 report
& $p -B -m experiments.exp005 review      # independent review archive
```

A single run, for example B with seed 1:

```powershell
& $p -m experiments.financial train --data ../CM52074-EXP003/ohlcv.csv --out runs/train/B-1 --variant ddpg --state holdings --steps 5000 --seed 1 --device cpu --network-snapshots
& $p -m experiments.financial validate --data ../CM52074-EXP003/ohlcv.csv --out runs/validation/B-1-5000 --policy trained --checkpoint runs/train/B-1/actor.pt --steps 503
```
