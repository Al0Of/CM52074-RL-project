# Experiments

**Short version:** [Area 3 research summary](AREA3.md) gives each experiment's objective, finding, decision and limitations on one page.

Record experiments when they are conducted, including unsuccessful runs where informative. Use the structure below consistently. Store actual results and figures in `experiments/results/` when available, and link to them from the corresponding entry. Keep final-test evaluation separate from development and validation.

## EXP-003 — Provisional individual financial pilot

Protocol fixed before inspecting financial returns. See the [branch specification](../docs/PROJECT_SPECIFICATION.md)
and [execution comparison](results/Env2-negative-cash/README.md). No group approval implied.
Does the learned policy improve validation wealth relative to its
initialisation and equal rebalancing after costs? Compare corrected DDPG,
twin DDPG, TD3-logit and TD3-projection with the existing model and agent
presets, seed 0, 5,000 interactions each. Keep batch 64, gamma 0.99, tau
0.005, actor/critic rates 0.0001/0.001, replay capacity 10,000, constant
Gaussian score noise 0.1 and TD3 delay 2 with the existing smoothing settings.
Evaluate frozen actors at 1,000, 2,000, 3,000, 4,000 and 5,000 steps over
the entire actionable validation period. Compare seed-0 untrained, equal
rebalance, seed-0 Dirichlet random and equal buy-and-hold if verified.
No tuning or test evaluation. One seed cannot establish superiority.

**Completed 18 December 2026.** All 20 frozen checkpoints trailed the
untrained actor (+9.06%). Final returns in protocol order were −98.62%,
−95.88%, −97.97% and −93.51%. High turnover and the 1% quoted spread
dominated realised wealth changes. The broker verified buy-and-hold after
entry. No material constraint violations occurred. See the [report and
curves](results/EXP-003/README.md), [methods, interrupted attempts and
corrections](results/EXP-003/METHODS.md) and [all validation
results](results/EXP-003/validation.csv).

*Record.* Hypothesis (learning improves validation wealth over the
initialisation and equal rebalancing after costs): not supported for any
variant. Literature: DDPG [L16], TD3 [F18], portfolio RL with transaction
costs [J17]. Deviations: two preliminary DDPG runs stopped on accounting
checks, were corrected and excluded, and all runs restarted with the same
settings ([METHODS](results/EXP-003/METHODS.md)); training ran on CUDA.
Limitations: one seed, one validation history, retrospective ten-stock
universe, unverified quote units. Reproduction: [FINANCIAL.md](FINANCIAL.md#reproduce-exp-003);
the CUDA build used is no longer installed, so exact reruns need it. Source
revision: commit `5b80c3f` (files as in `EXP-003-independent-review.zip`,
SHA-256 `d9727e36…1371`; base `f02b742`). Implication: separate cost
amplification from learning failure (EXP-004).

## EXP-004 — Provisional cost sensitivity and critic diagnostics

**Completed 18 December 2026** on the frozen EXP-003 seed-0 runs. Offline
replay only; no retraining. Frozen submissions replayed across seven quoted
spreads: the actors still turned over 564–825 times wealth at zero spread.
Critic 1's mean range over five candidate allocations was 21–72 times
smaller than the range of 20-step bootstrapped references (not true Q). Paired
broker histories with bit-identical observations and pending vectors carried
different execution costs, demonstrating that the state omits actual
holdings. All 20,000 replay transitions were aligned. See the
[report](results/EXP-004/README.md); archive `EXP-004-diagnostics.zip`
(SHA-256 `4904f5b1…09fd`) matches the repository files.

*Record.* Questions: how much of the EXP-003 collapse the spread explains,
whether the critics discriminate economically different actions, and
whether the state hides relevant broker information. Findings: costs amplify
losses (demonstrated); excessive turnover persists at zero spread
(demonstrated); weak critic action discrimination (strong evidence, one
seed); state ambiguity (demonstrated); replay alignment (verified); delay
contributes (plausible); reward clipping as cause (weak evidence); TD3 over
DDPG (not established). Literature: [J17] for previous-weight inputs, [F18]
for critic error exploited by the actor, [D21] for execution delays and
augmented states. Deviations: offline replay of frozen EXP-003 seed-0 runs
only; final critics only, since EXP-003 kept no intermediate critics.
References are realised or bootstrapped estimates, never true expected
Q-values. Limitations: one seed, 16 dates, five constructed candidates.
Reproduction: [report](results/EXP-004/README.md#reproduction). Source
revision: commit `21afb31`. Implication: test holdings information and critic
capacity under matched seeds (EXP-005).

## EXP-005 — Holdings-aware portfolio learning (pre-registered protocol)

Provisional individual research decisions, recorded 18 December 2026 before
any EXP-005 result was inspected. No group approval implied. No new
algorithm, reward, cost or hyperparameter change. Test split untouched.

**Question.** Does adding actual pre-decision holdings to the state improve
critic action discrimination and financial learning, with everything else
unchanged?

**Hypotheses.** H1 actual holdings improve critic action discrimination.
H2 holdings-aware agents prefer expensive reallocations less often. H3 they
turn over less and pay less execution cost. H4 TD3-projection benefits more
than corrected DDPG. H5 the existing critic architecture can represent
execution-cost differences between candidate allocations when given
sufficient information.

**State variant (EXP-005B).** `scripts/holdings.py`, selected by
`--state holdings`. State `(pending, window, held)`: `held` is the broker's
actual risky weights read before the decision (all zero after reset); cash
is derived as `1 - sum(held)` and checked against the broker's cash weight.
Each asset's per-stock input gains `[held_i, cash]` in both actor and critic.
Only the first layer of the actor head and of the critic's `phi` widen
(+64 parameters each). New columns start at zero and original columns keep
the original seeded initialisation, so untrained holdings-aware networks
compute exactly the original functions. Chris's model and buffer files are
subclassed, not modified. Original-state runs keep the previous code path
and metadata.

**EXP-005A, supervised representational capacity.** Generated OHLCV (ten
assets), Env2 preprocessing and the EXP-003 broker rules (1% spread, 2 bp
commission, 2% threshold, one-step delay, sales first, proportional
funding). Training histories use the generated training split. Held-out
histories use later dates and independent submission streams. Candidate
families include repeat, equal, concentrated, near-complete replacement,
sub-threshold, around-threshold and medium reallocations and Dirichlet
draws. Held-out candidates use fresh draws and three unseen families. Alias
pairs share date, window and pending vector but differ in actual holdings.
Target: the two-fill execution diagnostic
`E2 = -[log(post_t/pre_t) + 0.99 log(post_t+1/pre_t+1)] / scale`, where
the first fill executes the pending target and the second executes the
candidate one step later. Subsequent submissions are held at the candidate.
Market returns are excluded. E2 is not a Q-value. Chris's `Critic` and
`HoldingsCritic` use identical settings, seeds 0–2, Adam 1e-3, batch 64 and
6,000 MSE updates. Measures: held-out RMSE and R², within-state pairwise
ranking accuracy, predicted vs true contrasts, finite-difference agreement
along simplex directions, autograd directional sensitivity and alias-pair
error.
*Decision rule:* holdings improve representational capacity if held-out
within-state ranking accuracy rises by at least 5 points in all three seeds
or alias-pair difference RMSE falls by at least 50%. If both representations
fall below 75% ranking accuracy or below 0.5 contrast R², investigate the
architecture before RL runs.

**EXP-005C, controlled financial comparison.** A DDPG original, B DDPG
holdings, C TD3-projection original, D TD3-projection holdings. Seeds 0, 1
and 2, 5,000 interactions, validation over the full actionable validation
period at 1,000–5,000. EXP-003 protocol otherwise unchanged. All 12 runs use
one pinned CPU environment, one thread. **The EXP-003 seed-0 CUDA runs are
not reused.** Their configuration, data and preprocessing match, but the
CUDA exploration noise stream differs from the CPU stream from the first
action (maximum weight difference 0.022 at step 1). They also lack
intermediate critics. They remain a cross-device reference.

**Critic diagnostics.** At 1,000, 3,000 and 5,000 interactions, reuse the
EXP-004 design: validation indices 12, 41, …, 447, candidates repeat, equal,
concentrated, replacement and actor, matched smoothing draws. Two histories:
the common seed-0 Dirichlet history (identical for all twelve runs) and each
checkpoint's own validation history. Continuations: frozen online policy
(realised G_h), target policy with bootstrap tail (Y_h, a reference, not
true Q), and held-fixed submissions (short-horizon execution diagnostic).
Also replay-state action sensitivity and holdings sensitivity.

**Decision criteria.** H1: Q1 pairwise agreement with realised G20 and with
the held-fixed diagnostic improves for holdings agents, paired by seed, in
at least two of three seeds per algorithm. H2: fewer cases where Q1 prefers
a candidate that costs more and earns less than repeat. H3: lower final
turnover in at least two of three paired seeds. H4: the paired holdings
effect is larger for TD3-projection than for DDPG. Net financial
improvement is assessed on final validation log wealth, paired by seed.
Profitability is not required. Three seeds give preliminary repeatability
evidence only.

**EXP-005A outcome (recorded before any EXP-005C result was inspected).**
Both representations ranked held-out candidates by execution cost in 94–96%
of untied pairs, with contrast slope near 1. H5 supported. Holdings did not
raise ranking accuracy (ranking rule not met) but cut alias-pair difference
error by 76–85% and raised level R² from about 0.35 to 0.96–0.98 (alias rule
met). The escalation condition was not triggered, so the RL runs proceeded.
Prediction stated now: holdings mainly inform the action-independent
pending-fill cost, so RL action discrimination may change little. See the
[EXP-005A report](results/EXP-005A/README.md).

**EXP-005C completed 18 December 2026.** All 60 trained checkpoints lost
60–98% of validation wealth; the untrained actor gained 9.1–9.6%. Paired
holdings effects on final log wealth: DDPG −1.65 / +1.12 / +1.37 (seeds 0/1/2),
TD3-projection −0.26 / −1.39 / +0.59. Turnover fell in 2/3 DDPG seeds and
1/3 TD3 seeds; the lowest-turnover runs had saturated onto one asset. RL
critics ordered candidates at near-chance agreement (seed means 0.43–0.64)
even against the direct execution cost, with Q1 ranges 60–1,470 times smaller
than bootstrapped references. H1, H2 and H4 not supported; H3 partial for
DDPG only; H5 supported. Per the decision rule, investigate action
conditioning and the learning signal (delayed credit, action coverage,
saturation) before larger runs. CPU reruns replaced the EXP-003 CUDA seed-0
runs (different noise stream). See the [EXP-005 report](results/EXP-005/README.md).

*Record and review qualifications (accepted 18 December 2026).*
- **Capacity (H5).** EXP-005A establishes that the existing critic can
  represent execution-cost differences under controlled supervised
  conditions. It does not entirely rule out architectural limits in learning
  long-horizon expected returns.
- **Protocol deviation, CPU instead of CUDA.** All twelve runs used one CPU
  thread. The planned reuse of the EXP-003 seed-0 baselines was dropped: the
  CUDA and CPU exploration streams differ for the same seed (actions diverge
  from step 1), and those runs lacked intermediate critics. EXP-003 CUDA
  results are a cross-device reference only, not seed-equivalent baselines.
- **Reproduction scope.** The first 600 interactions of seed 0 of each
  configuration reproduced bit for bit in an isolated rerun. Complete
  5,000-interaction runs and seeds 1–2 were not rerun.
- **Seed variability.** Within one configuration, final log wealth spread
  across seeds (DDPG original −2.30 to −3.43) was as large as the paired
  holdings effects (mean +0.28 DDPG, −0.35 TD3-projection). Three seeds give
  preliminary repeatability evidence only.
- **No consistent holdings improvement** in critic agreement, preference for
  costly reallocations, turnover or net wealth across seeds and algorithms.
- **Turnover: saturation, not cost-awareness.** The lowest-turnover runs
  (B-1, B-2, A-2) held at least 99% in one asset in 85–95% of their last 500
  training steps, and exploration moved allocations by only 0.001–0.004 L1.
  Turnover fell because the policy collapsed onto a near-fixed portfolio
  that noise could not push past the 2% order threshold, not because the
  critic learned to price execution costs.
- **Cause.** Weak learning signal under delay is the most consistent
  explanation; the sole cause of the learning failure is not established.
- **Holdings option.** `--state holdings` stays an optional configuration.
  The reference configuration remains `--state original`.

Literature: [J17] motivates previous-weight inputs; [D21] studies delayed
execution and augmented states; [L16] and [F18] for the actor's reliance on
critic action gradients and its exploitation of critic error. Reproduction:
[report](results/EXP-005/README.md#reproduction). Source revision: commit
`71b2c5e` (files as in `EXP-005-independent-review.zip`, SHA-256
`a7859e63…23b7`). Private runs, checkpoints and logs remain in
`../CM52074-EXP005` (402 hashes in that archive).

## Continuation — starting point for 19 December 2026

**State.** Branch `ablaye/rl-investigation`, local commits only (not pushed).
EXP-003, EXP-004 and EXP-005 are committed separately; this section is in the
documentation commit that follows them. Private artifacts: `../CM52074-EXP003`
(snapshot `ohlcv.csv`, EXP-003 runs, the EXP-003 and EXP-004 archives) and
`../CM52074-EXP005` (EXP-005 runs with network snapshots, capacity datasets,
the EXP-005 archive; `MANIFEST.sha256` hashes all 411 files). The test split
has never been constructed. Closure checks: focused suite 138 passed, 13
deselected (same selection as earlier records); EXP-003 DDPG and
TD3-projection checkpoints re-validated with the current code reproduced
their stored validation logs exactly; EXP-003 and EXP-004 results matched
their archives byte for byte.

**Reference configuration (preserve unchanged).** EXP-003 protocol: snapshot
SHA-256 `5a38da51…8c162`, chronological 60/20/20 split, Env2 training-only
preprocessing, 1% quoted spread, 2 bp commission, 2% threshold, one-step
delay, reward scale 0.01570 clipped to ±2, γ 0.99, τ 0.005, Adam 1e-4/1e-3,
batch 64, replay 10,000, score noise 0.1, TD3 delay 2 with projection
smoothing 0.025/0.0625, `--state original`, CPU, one thread, seeds 0–2,
5,000 interactions. EXP-005 runs A (DDPG) and C (TD3-projection) are the
CPU reference baselines for future paired comparisons. Change one factor at
a time against them.

**Current priorities after EXP-006.** Delayed credit and replay coverage
diagnostics are complete. Keep standard one-step TD. Defer replay augmentation
and new algorithms. EXP-007 is the formal TD3 mechanism study with holdings
visible in all arms. Use EXP-005 B and D for matched CPU baselines only after
compatibility checks. A and C remain original-state references. Include
feasible critic gradients, saturation and effective exploration in EXP-007.
Risk-aware work and final generalisation remain separate future decisions.
Keep the test split sealed.

**Supporting literature.**
[L16] Lillicrap et al. (2016), [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971).
[F18] Fujimoto, van Hoof and Meger (2018), [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html).
[J17] Jiang, Xu and Liang (2017), [A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem](https://arxiv.org/abs/1706.10059).
[D21] Derman, Dalal and Mannor (2021), [Acting in Delayed Environments with Non-Stationary Markov Policies](https://arxiv.org/abs/2101.11992).

## Planned experiments

The following is an example of the proposed format, not an experiment that has been run or a finalised plan.

### Experiment 01 — Effect of delayed policy updates

**Research question:** Does delaying actor updates improve TD3's learning stability?

**Hypothesis:** Updating the actor less frequently allows the critic to develop more reliable value estimates.

**Method:** Compare the twin-critic baseline against a variant with delayed policy updates, keeping other parameters constant.

**Configuration:** Record dataset version, split, random seeds, learning rates, training steps, policy update frequency, code version and other settings needed to reproduce the comparison.

**Results:** Pending.

**Comparison:** Pending.

**Interpretation:** Pending.

**Limitations and unexpected behaviour:** Pending.

**Conclusion and next steps:** Pending.

## Completed experiments

Historical notebook outputs require provenance and controlled evaluation before they can support a comparison.

### EXP-001 — Actor score transformation and batch independence

**Status:** Diagnostic complete (17 December 2026). Proposed shared implementation change **pending group coordination and explicit approval**. DDPG, TD3 and the shared environment are unchanged.

**Research motivation:** Both agents convert actor scores to weights with `get_action`, which divides by `scores.std()` over the whole tensor. `select_action` passes one state (`[O]`); the critic target and actor loss pass a minibatch (`[B, O]`). An action may therefore depend on the other sampled states and differ between acting and learning.

**Mathematical formulation:** Scores `s_b` of state `b` in batch `S`, `ε = 1e-8`, PyTorch default `std` (`correction=1`). Long-only, fully invested (`max_long = 1`, `max_short = -0.0`), temperature 1, no exploration noise; under these settings production `get_action` equals A exactly.

| | Transformation |
|---|---|
| A (current) | `w_b = softmax(s_b / (std(S) + ε))`, std over all `B·O` entries |
| B | `w_b = softmax(s_b / (std(s_b) + ε))` |
| C | `w_b = softmax(s_b / T)`, `T = 1` |

Properties that follow from the formulas (demonstrated, not empirical):

- B and C give each state's weights from its own scores only; A does not.
- B and C are invariant to adding a constant to a state's scores. A is invariant only for a single state, because in a batch the shift changes the global std.
- B is only approximately scale-invariant: `w(k·s) = softmax(s / (std(s) + ε/k))`. Its effective temperature `std/(std + ε) < 1` approaches 1 only when `std ≫ ε`.
- C responds to proportional changes in score magnitude. Its gradient vanishes as weights approach one-hot (saturation).

**Hypotheses (pre-registered):** H1 global scaling violates batch independence for some inputs. H2 per-state scaling restores it but approximately removes sensitivity to proportional score changes. H3 no scaling restores it and preserves that sensitivity. H4 no scaling may saturate softmax; std scaling may amplify small score differences and gradients.

**Methodology:** `research/individual/investigation_01_score_transformation.py` executes the notebook's own model and method cells. It compares outputs against production (shape, NaN/±inf positions, finite values). It tests:

- batch independence: individually, in mixed batches, across batch positions and with duplicates;
- feasibility: shape, finiteness, non-negativity, sum to one;
- proportional score changes, and an epsilon sweep;
- numerical edge cases, plus `std` values inspected directly;
- gradients, using the diagnostic objective `-(w·u).mean()` with `u = [0.1, 0.2, 0.3]`. This is not the critic loss.

It also uses the real `StateToAction` (O=10, F=5, W=7, 16/32 hidden) on synthetic observations, and records the agent's three `get_action` call sites during one synthetic update. Equality tolerances are 1e-6 (float32) and 1e-12 (float64).

**Reproducibility:** `python research/individual/investigation_01_score_transformation.py --json experiments/results/EXP-001/results.json`

- Python 3.14.2, PyTorch 2.10.0+cpu, NumPy 2.4.2, Windows 11.
- CPU enforced: GPUs hidden and the notebook device overridden. One thread, deterministic algorithms, fixed seeds.
- Repository `ae1542c`, with the script uncommitted (SHA-256 prefix `14d9dd01083872ed`). TD3 cell hashes are in the output.
- Two runs gave identical output and JSON. Output: [`run_output.txt`](results/EXP-001/run_output.txt) and [`results.json`](results/EXP-001/results.json). The JSON is strict, with non-finite values written as `"NaN"`/`"Infinity"`.

**Results** (all six invariant checks passed):

| Measure | A | B | C |
|---|---|---|---|
| Max change in `s1 = [0.2, 0.5, 0.3]` weights across batch contexts | **0.374** | 0 | 0 |
| Same, `s1` duplicated ×2 / ×64 (batch-size effect of `correction=1`) | 0.036 / 0.064 | 0 | 0 |
| Real actor, batch of 64 vs one state at a time | **0.014** | 6e-8 | 1.5e-8 |
| `∂w(s1)/∂s(other states)`, max | 5.6e-4 to 0.21 | 0 | 0 |
| Weight spread across scores ×0.001 to ×10 | 2.8e-6 | 2.8e-6 | **0.666** |
| Max weight on `[10, 20, 30]` | 0.665 | 0.665 | **0.99995** |
| Gradient norm, `[0.001…0.003]` / `[1, 2, 3]` / `[10, 20, 30]` | 17.2 / 0.017 / 1.7e-3 | same as A | 0.047 / 0.035 / **6.4e-6** |
| Constant scores: gradient norm | **4.7e6** | **4.7e6** | 0.047 |
| Single asset (O=1) | NaN | NaN | 1 |

- In the production agent, the same scores give weights differing by up to 0.014 between `update()` and `select_action()`.
- B deviates from exact scale invariance by 2.8e-6, 2.8e-3 and 0.159 at `ε/std` = 1e-5, 1e-2 and 1.
- Under B with O=10, the largest weight found was 0.7241. This equals the analytic one-high-score value; it is a search result, not a proof, and `ε` can only lower it.
- Numerical observation, restricted to scores with `std > 1e-4`: B's normalised entropy stayed within [0.519, 0.963].
- Near-uniform weights are reachable from non-constant scores once `std ≲ ε`: at `σ = 1e-10`, the max deviation from 1/O is 1.6e-3. The gradient norm there is about 2e6.
- C saturates on `±1e3`: weights are exactly zero and the gradient is exactly zero.
- Direct `std` inspection: exact for float32 up to `±3e38`. It returned `inf` in three non-constant cases:
  - float32 `[3e38, 3e38, -3e38]`, where the true std exceeds the float32 range;
  - float64 `±1e200` and `±1.7e308`, where the true std is representable (spurious overflow).

  In these cases A/B silently return uniform weights, without NaN. Infinite scores give NaN under all three.

**Hypotheses:** H1–H4 supported for the tested inputs.

**Interpretation:** A couples states within a minibatch and makes learning-time actions differ from acting-time actions, a defect. B removes the coupling but also removes score magnitude as a policy degree of freedom. It limits concentration, and reaches near-equal weights only where gradients are of order 1e6. C removes the coupling and can produce any strictly positive allocation; its cost is saturation when score gaps grow large.

**Proposed decision:** C, unscaled softmax, using the existing `temperature` parameter, initially `T = 1`, applied identically in DDPG and TD3.

**Potential disadvantage:** softmax saturation. Score gaps of 10 already give a weight of 0.99995 and a gradient about 5,000× smaller than gaps of 1. Exploration noise would also be added in raw score units rather than standardised units, so its effect would depend on the actor's score scale.

**Not demonstrated:** effects on training stability, learning speed, returns, risk or turnover; the actor's actual score scale during training, which decides whether saturation occurs; behaviour on CUDA; interaction with TD3 target smoothing.

**Limitations:** synthetic inputs and an untrained actor; a diagnostic objective rather than the critic loss; mostly O=3; numerical search for the entropy range and maximum weight; CPU only.

**Next steps:** On approval, change `get_action` in coordination with the DDPG owner. Then log score scale, maximum weight, entropy and saturation during a short instrumented run, before the TD3 ablations.

### EXP-002 — Target-policy smoothing on the simplex

**Status:** Complete (synthetic diagnostic). Neither method has been shown to be better. The choice is pending group discussion and real score-scale measurements.

**Research motivation:** TD3 smooths the critic target by adding clipped Gaussian noise to the target action. Our actions are long-only, fully invested portfolio weights, so adding noise and clipping each weight separately does not give a valid portfolio. This experiment compares two ways of smoothing that always produce a valid portfolio.

**Formulation:** let *w = softmax(β·s)* be the target action, with *ε ~ N(0, σ²)* drawn independently for each asset and each state, and *c = 2.5σ* (TD3's ratio 0.5/0.2).

| Method | Smoothed target action |
|---|---|
| L, noise on the scores | *a′ = softmax(β·(s + clip(ε, −c, c)))* |
| P, noise on the weights then projection | *a′ = Π(softmax(β·s) + clip(ε, −c, c))*, where Π is the Euclidean projection onto the probability simplex (sort-based algorithm) |

**Original hypotheses** (each with a threshold fixed before the first run):
- **H1:** both methods always return finite, non-negative weights summing to 1 (float32, |sum − 1| ≤ 1e-5).
- **H2:** L stops smoothing when the policy saturates: at score spread 20 its perturbation is below 1 % of its spread-0 value, while P keeps at least 50 %.
- **H3:** P is biased at the edge of the simplex: at spread 20, bias is at least 25 % of the perturbation.
- **H4:** for a critic with a narrow false peak at the target action, *Q(a) = exp(−‖a − a\*‖² / (2·0.05²))*, P removes at least 25 % of the peak at every spread, while L removes less than 1 % at spread 20.
- **H5:** both methods are bitwise independent of the rest of the batch, given each state's noise, and reproducible from a seeded generator.

**Method and reproducibility:** `research/individual/investigation_02_target_smoothing.py`, run on CPU with one thread, float32 and deterministic seeds. Settings:
- 10 assets, β = 1, 20,000 noise draws per setting.
- Score profiles: `one_high` (one asset at the spread, the rest at 0) and `ranked` (evenly spaced from the spread down to 0), with spreads 0, 1, 3, 10 and 20.
- Noise σ: 0.2, 0.5 and 1 for L (score units); 0.025, 0.05 and 0.1 for P (weight units).

The projection is checked against an independent bisection solver in float64, with a largest difference of 1.8e-15. Two runs gave identical output.

Environment: Python 3.12.10, PyTorch 2.10.0+cpu, NumPy 2.5.5 (`tests/requirements-lock.txt`), commit `3bd2383`, script hash `541cf0700dcd015c`. Results: [`results/EXP-002/run_output.txt`](results/EXP-002/run_output.txt), [`results/EXP-002/results.json`](results/EXP-002/results.json).

```
python research/individual/investigation_02_target_smoothing.py --json experiments/results/EXP-002/results.json
```

**Measures:**
- **Perturbation:** E‖a′ − a‖₁, the average L1 distance between each smoothed action and the target action.
- **Bias:** ‖Ē[a′] − a‖₁, the L1 distance between the sample mean of the 20,000 smoothed actions and the target action. This includes Monte Carlo error. At spread 0 the measured bias of 0.001–0.005 is close to that sampling floor.
- **Peak removed:** 1 − E[Q(a′)], using the artificial peaked critic above.

**Calibration:** the noise levels were **not** calibrated to give comparable allocation changes; their units differ. On the uniform portfolio (spread 0) they happen to be similar: L σ 0.2 / 0.5 / 1 perturbs the allocation by 0.150 / 0.368 / 0.693, and P σ 0.025 / 0.05 / 0.1 by 0.188 / 0.374 / 0.665. Comparisons between L and P are therefore approximate even there, and do not carry over to concentrated portfolios.

**Results** (`one_high` profile, columns ordered by σ, lowest first):

| Spread (largest weight) | L perturbation | P perturbation | P bias ÷ perturbation | Peak removed, L | Peak removed, P |
|---|---|---|---|---|---|
| 0 (0.10) | 0.150 / 0.368 / 0.693 | 0.188 / 0.374 / 0.665 | ≈0.01 | 0.48 / 0.95 / 1.00 | 0.63 / 0.96 / 1.00 |
| 3 (0.69) | 0.095 / 0.241 / 0.499 | 0.180 / 0.300 / 0.450 | 0.01–0.16 | 0.33 / 0.75 / 0.95 | 0.59 / 0.89 / 0.98 |
| 10 (0.9996) | 0.0002 / 0.0005 / 0.0016 | 0.046 / 0.091 / 0.181 | 0.98–1.00 | 0.000 / 0.000 / 0.001 | 0.19 / 0.45 / 0.69 |
| 20 (1.0000) | ≈3e-8 of the spread-0 value | 0.045 / 0.090 / 0.180 | 1.00 | 0 / 0 / 0 | 0.19 / 0.45 / 0.69 |

With the `ranked` profile at spread 20 the largest weight is only 0.89, and L still removes 19–73 % of the peak. Saturation depends on the gaps between scores, not on the overall spread.

| Hypothesis | Result |
|---|---|
| H1 | Supported in all 60 settings |
| H2 | **Not supported.** The L half held strongly: perturbation fell to about 3e-8 of its spread-0 value. P kept only 24–27 %, below the 50 % threshold. |
| H3 | Supported: at spread 20, all of P's perturbation is bias (ratio 1.00) |
| H4 | **Not supported.** L removed 0 at spread 20, as predicted. P removed at least 18.7 % (σ 0.025), below the 25 % threshold; with σ 0.05 and 0.1 it removed 45–69 %. |
| H5 | Supported (bitwise) |

**Demonstrated properties:**
- A one-hot portfolio is a corner of the simplex. Any random valid portfolio whose average equals that corner must always equal it, so smoothing a fully concentrated target without bias is impossible.
- At saturation, L does not smooth at all. P always smooths, but always moves the target away from concentration in the same direction.
- P puts exact zeros in its outputs: in up to 100 % of draws near saturation, and 16–87 % on the uniform portfolio with σ ≥ 0.05.
- Softmax can also produce exact zeros in finite precision. In float32, a weight underflows to exactly 0 once its score is about 104 below the largest score (103 still gives 1.4e-45). No tested setting reached this: the smallest weight was 1.4e-11.

**Not demonstrated:**
- The artificial critic shows how much each method flattens a narrow peak. It does not show better RL learning, more accurate values or better portfolios.
- Neither method has been shown to be better.

**Limitations:**
- Results apply only to the synthetic portfolios tested.
- Only 10 assets were tested; the original design also proposed 3 and 50.
- The critic was artificial, nothing was trained, and only float32 was used.
- Thresholds were fixed before the run, but the evidence for H2 and H4 is mixed: each holds for one method and not the other.

**Next steps:**
- Implement both methods as switchable TD3 options and compare them in learning runs.
- Measure real score gaps, which decide whether L's loss of smoothing matters.
- If L is preferred, consider bounding the scores or using the inverse temperature. This is untested.

## Validation records

### VAL-001 — Corrected single-critic DDPG foundation (synthetic)

**Status:** Passed locally and in an independent review. Synthetic data only: this says nothing about financial performance.

**Code:** `scripts/TD3.py` (single critic, no delay, no smoothing); tests in `tests/`. Pinned local environment: `tests/requirements-lock.txt` (Python 3.12.10, PyTorch 2.10.0+cpu, tradingenv 0.1.3).

**Learning task** (`tests/test_td3_learning.py`): three assets, one signalled winner per step (+1 %, others −0.5 %); optimum 0.995 reward per step, equal weights 0. Default agent settings (γ 0.99, τ 0.005, learning rates 1e-4/1e-3, batch 64, inverse temperature 1), exploration noise 0.5 on the scores, seed 0, deterministic evaluation on three held-out episodes. Control: the same task with the signal hidden.

| Run | Environment | Result |
|---|---|---|
| Local | Python 3.12.10, PyTorch 2.10.0+cpu, Windows 11 | Reward per step 0.000 → 0.863 after 10 episodes → 0.995 after 15 and 20. Control stays at 0.000 (winner weight 0.333). |
| Independent review | Python 3.13.5, PyTorch 2.10.0 CPU | All 20 agent and learning tests passed. Reached the 0.995 optimum, but converged more slowly than the local run (episode-level figures not reported). Control passed. The 9 tradingenv tests were not run (dependency not installed). |

**Difference in convergence speed:** The same seed reached the optimum at different speeds in the two environments, so a single seed's learning speed is not reproducible across platforms. The cause has not been isolated. A plausible but untested explanation is floating-point differences between library builds and CPUs, compounded over training. The test therefore checks only the outcome after 20 episodes. Comparisons of learning speed between variants should use several seeds in a single pinned environment.

**Value check** (`tests/test_td3_agent.py`; 5-step episodes, reward 1 per step, γ 0.9, measured on the final code): bootstrapping through truncation learns 9.91 (expected 10), and all-terminal transitions learn 1.000 (expected 1). Treating data-end as terminal learns 3.38, well outside the test's ±10 % tolerance. This mutation is the naive correction the test guards against, not the original notebook's behaviour: `DDPG/DDPG.ipynb` stores `done` but ignores it in the target (`y = rewards + gamma * target_q`), so it bootstraps from every transition. That happens to be right for truncation, but it would also bootstrap through genuine terminal states such as bankruptcy.

**Corrections after review:** bankruptcy now raises `UnexpectedBankruptcyError` instead of ending the episode quietly. Stored experience is copied and read-only. Non-finite scores, rewards, targets and losses raise `NonFiniteValueError`. Each correction has a regression test that fails when the correction is reverted. The independent review covered the earlier 20-test version; the suite now has 38 tests, and the local learning curve is unchanged.

### VAL-002 — Configurable TD3: twin critics, delayed updates, target smoothing (synthetic)

**Status:** Core mechanisms accepted in an independent review against Fujimoto et al. (2018); the reviewer also reproduced all 60 EXP-002 configurations and the five verdicts (largest discrepancy about 6e-8). Final corrections below were made after that review. Synthetic data only: this says nothing about financial performance.

**Code:** `scripts/TD3.py`. Switches: `num_critics` (1 or 2), `policy_delay` (counted in completed critic updates), `target_smoothing` (`none`, `logit`, `projection`) with clipped Gaussian noise from its own seeded generator. Tests: `tests/test_td3_mechanisms.py`, `tests/test_td3_learning.py`, plus the VAL-001 tests. Same pinned environment as VAL-001. Full suite: 117 tests passed locally (855 s, warnings as errors).

**What the tests establish:** independent critic initialisation; the target is the minimum of the target critics, both evaluated on one shared (smoothed) action, and both critics regress on that same detached target; the actor gradient flows through critic 1 only; actor and target updates happen every `policy_delay` completed critic updates, with exact Polyak updates; smoothed actions are feasible, noise is clipped, and smoothing is used only for Bellman targets; exploration noise is unaffected by smoothing; runs are reproducible. Single-critic DDPG with every switch off is bitwise identical to commit `3bd2383` (parameter fingerprint over three training episodes).

**Corrections after review:** a zero smoothing std or clip bound now bypasses smoothing entirely (bitwise the unsmoothed target, no noise drawn; previously projection differed by rounding, up to 1e-5); each target critic's estimates are checked before the minimum, which could hide +inf in one critic; non-finite hyperparameters and exploration-noise settings are rejected; generated actions and evaluation rewards are checked. Reverting any one correction makes at least one regression test fail.

**Learning results** (seed 0, exploration noise 0.5, deterministic evaluation on three held-out episodes; reward per step):

| Task | Variant | Curve | Result |
|---|---|---|---|
| Bandit (optimum 0.995), every 10 episodes | twin DDPG | 0.860, 0.995, 0.995 | passed |
| | TD3-logit | 0.001, 0.994, 0.995 | passed |
| | TD3-projection | 0.002, 0.994, 0.995 | passed |
| Delayed execution (optimum 0.975), every 10 episodes | DDPG, twin DDPG | 0.975 from episode 20 | passed |
| | TD3-logit | −0.001, −0.013, −0.077, −0.475, −0.490, −0.036, +0.325, +0.973 | passed at episode 80 |
| | TD3-projection | 0.975 from episode 50 | passed |
| Delayed execution, γ = 0 control | DDPG | about 0 | passed (no learning signal) |

The delayed-execution task is the multi-step check: an action affects only the next step's reward, so a myopic agent cannot learn it. A first multi-step design, in which the γ = 0 control also learned, was rejected.

**Exploratory development probes** (`experiments/results/TD3-development-probes/`, not pre-registered): episodes to reach 90 % of the delayed-task optimum on seeds 0/1/2 were DDPG 20/20/20, twin DDPG 20/50/20, TD3-logit 80/30/50, TD3-projection 50/60/30. TD3-logit sat at −0.48 to −0.49 for 10–20 episodes in seeds 0 and 2 before recovering; the cause has not been investigated. The bandit was probed on seed 0 only.

**Limitations:** three seeds on easy synthetic tasks cannot rank the variants; TD3's slower learning here may come from the halved actor-update rate or the more cautious twin-critic target, neither tested. Smoothing settings are provisional and untuned. Nothing has run on CUDA or real data.

## EXP-006 | Phase 7 pre-experiment protocol (base a4014b2)

Area 3, development only. Inputs frozen at EXP-005. No search or exploration changes.

* H1. Delayed execution removes all first-reward contrast. On common validation
  histories at final D snapshots, expect nonzero second-reward range on most
  dates and median one-step target range below half the two-reward range.
  Compare five EXP-005 actions with paired smoothing, fixed intermediate behaviour,
  discounted realised paths and bootstraps separately. Report within-state variance,
  ranges, paired differences and pair order (ignore reference ties, score forecast ties half).
* H2. Concentration reduces local coverage. Compare first and last 1000 steps,
  all A-D seeds, submitted and filled risky weights. Near duplicates have L1
  below .02. Compare same dates conditional on both pending and held L1 at most
  .10. Check candidate support and ranking association descriptively.
* H3. Intermediate submissions affect only the queue through the second reward.
  Require exact equality of physical records and observations on paired histories,
  including generated constraint cases, before using pending replacement.
* H4. Compare one, observed two and (if H3 passes) corrected two with fresh
  matched twin critics on fixed D training replay, 2000 updates per arm and seed,
  common frozen final target actor per seed, projection smoothing. Evaluate Q1
  on distinct validation histories against long discounted smoothed-policy
  rollouts (no critic tail), paired across arms. Supplement with an exact toy.
  Primary endpoint is mean within-history pair agreement. Require at least
  +5 percentage points over one, positive in at least two of three seeds,
  lower mean absolute pair contrast error and no worse mean return RMSE,
  with finite stable learning. Select highest qualifying agreement. Residual
  loss alone cannot qualify. Only then implement and pilot the selected arm
  against D (0-2, 5000 steps, 1000-step evaluations). Otherwise stop.
  Treat seed and date dependence as limiting inference throughout.

### EXP-006 closure after independent review

[Report](results/EXP-006/README.md) and [methods](results/EXP-006/METHODS.md).
The reviewed archive passed integrity and 80 checksum checks. Across 480
paired paths the intermediate decision changed only the pending order.
Two-step targets restored action contrast, but held-out critic agreement
was 44.4% for one step, 43.9% for observed two and 41.9% for corrected
two. Neither improved contrast error. Only 64 of 18,090 same-date pairs
qualified as local in holdings-aware TD3. Sparse coverage was not established
as causal. Close this investigation without a pilot or agent changes.
Economic effects of the alternatives remain untested.

## EXP-007 | Phase 8 protocol frozen before new outcomes (base 1aa2c29)

Area 3, development only. [Fujimoto et al.](https://proceedings.mlr.press/v80/fujimoto18a.html)
motivate twin minimum targets, less frequent policy/target updates and target
smoothing as approximation-error controls. Test whether each improves final net
log wealth, reduces instability, saturation and costly turnover and improves
sample efficiency and critic ordering here. No directional preference between
smoothing geometries. [Agarwal et al.](https://arxiv.org/abs/2108.13264)
motivate exposing few-run uncertainty. Report all matched seeds and differences,
mean, median and sample SD, no significance claims or task-level extrapolation.

| Arm | Critics | Actor and target period | Target perturbation (SD, clip) |
|---|---:|---:|---|
| A corrected DDPG | 1 | 1 | none |
| B twin DDPG | 2 | 1 | none |
| C twin delayed | 2 | 2 | none |
| D TD3 logit | 2 | 2 | scores (.2, .5) |
| E TD3 projection | 2 | 2 | weights (.025, .0625) then simplex projection |
| F single delayed | 1 | 2 | as E |
| G twin immediate | 2 | 1 | as E |

One-step TD with the clipped minimum for twins. Paired left minus right
contrasts B-A, C-B, E-C, D-C, E-F, E-G, E-D, E-A, D-A. Conditional
comparisons only. Delay jointly changes update counts for actor and targets.
Noise units differ. Measure actual weight L1 versus unsmoothed target.
Use the same EXP-005 holdings-aware attention architecture, initial actor and
first critic per seed, replay sampling and independent exploration/target
noise streams. Check streams and parameters, allow different trajectories.

Use EXP-005 snapshot and chronology (1508 train, 503 validation, no reserved
rows read), training preprocessing, 1% spread, 2 bp fees, .02 threshold,
one-step queue and funded fractional broker. Scaled log return using training
scale .01570270184966107 clipped to +/-2. Unscaled softmax, Gaussian score
exploration SD .1, gamma .99, tau .005, Adam actor .0001 / critics .001,
batch 64, capacity 10000. Pinned CPU environment, one thread, seeds 0/1/2,
5000 steps. Reuse only verified EXP-005 B as A and D as E, common untrained
holdings actors and equal rebalance, equal buy-hold and seed-0 random benchmarks.
No CUDA baselines. Stop on errors, nonfinite outputs or constraint failure,
never on losses. No tuning. Validate independent frozen actors over all 489
actionable validation steps at 0 and every 1000 steps through 5000.

Primary outcome log(final NLV / initial NLV) at 5000. Also net simple
return, zero-rate daily Sharpe (sample SD, sqrt 252), worst peak drawdown
(signed), summed gross traded notional / pretrade NLV, total execution loss
and log drag, mean risky HHI and half-L1 allocation error including cash
after first submission, count reallocations >=90% including cash (skip entry),
cash below -1e-7, short holdings or risky exposure >1+1e-12. Use EXP-003
financial definitions. Summarise validation checkpoint changes and sample SD,
final change from initialisation, trapezoidal log-wealth area over interactions
and area / 5000. Target is equal-rebalance validation log wealth. Report first
checkpoint meeting it including zero, first post-training hit, and first return
after a miss, leaving unreached events missing. Report wall time separately.

Training diagnostics per 1000 steps and overall include logged critic loss
(sum across critics and per critic), absolute batch mean Q, twin absolute gap
where applicable, parameter gradient norms on updates, clean max weight >=.99,
exploration and smoothing weight L1, update counts. Disagreement is not bias.
Final Q1 probes for all seven arms on the first four EXP-005 common validation
indices (12,41,70,99). Repeat, equal, concentrate on pending maximum, replace
toward minimum and actor. Compare to discounted 20-step broker rewards under
fixed candidate repetition and frozen online continuation. No critic tail.
Average non-tied pair order within histories (reference tolerance 1e-8,
prediction ties half), Q range, signed predicted minus realised differences
against repeat, absolute contrast errors, preference over repeat when actual
second-fill cost rises, and sign agreement of feasible directional derivatives
toward candidates with endpoint differences. These pathwise diagnostics omit
the tail and do not estimate true expected values. No retrospective selection.

### EXP-007 findings

[Formal report](results/EXP-007/README.md) and [reproduction](results/EXP-007/REPRODUCE.md).
All 21 runs completed. No trained checkpoint met equal rebalancing.
Mean final validation log wealth was -2.479 for A, -2.610 for D and
-3.786 for E. D beat E in every seed. Both full variants reduced training
saturation versus A while increasing turnover on average. Delayed updates
reduced critic loss in both contexts but economic effects differed.
Critic rankings remained unreliable. Close the ablation without tuning.

## EXP-008 | Phase 9 protocol fixed before training (4b7bec7)

Final bounded Area 3 intervention. A and C reuse verified EXP-007 A (corrected
DDPG) and D (TD3-logit). B and D respectively add one actor penalty. Same
holdings, training-only preprocessing, data, chronological splits, broker,
costs, one-step targets, architecture, replay, exploration, schedules, smoothing,
optimizer settings, pinned single-thread CPU and seeds 0/1/2 as EXP-007.
5000 interactions per run. Independent full validation at zero and every
1000 steps. Primary endpoint is final log wealth. No checkpoint selection.

Minimise batch mean of -Q1(s,pi(s)) + lambda I(p) ||pi(s)-p||_1 / 2.
Use deterministic clean weights and detached submitted pending weights p.
I is zero without a previous fully invested target, including cash reset.
Average over the whole batch. Lambda = .005 / training reward scale
(.01570270184966107). This heuristic 50 bp preference per full reallocation
changes optimisation only. Retain all broker costs and unmodified TD rewards.
A pending order can differ from holdings and the penalty is not a cash flow.
No coefficient search or additional intervention.

H1 executed validation turnover falls. H2 final log wealth rises. H3 >=90%
filled replacements fall without concentration collapse. H4 compare effects
across algorithms by seed, including (D-C)-(B-A), without significance claims.
Report paired B-A and D-C separately, means, medians and sample SD. Promising
requires strict log-wealth gains in >=2 seeds and positive mean gain, strict
turnover falls in >=2 seeds and >=25% drop in arithmetic mean gross turnover,
no material constraint violations and both safeguards below. H3 replacement
counts are diagnostic, not another gate. No profitability requirement.

* Saturation is max clean target >=.99. Fail if the arm mean increases by
  more than 5 percentage points versus baseline in training or final validation,
  or any seed increases by more than 15 points in either. These are absolute
  tolerances chosen to catch broad increases and isolated large changes.
* Fail for any regularised seed with >=80% of invested validation closes at
  effective risky asset count <=1.25, or >=60 consecutive invested closes
  at that concentration. Also fail for >=60 consecutive closes at >=95%
  cash. These screen sustained near-single-asset or cash lock-in.
  Effective count = squared sum of risky weights divided by risky HHI,
  excluding all-cash marks. Also report maximum asset share, dominant asset
  persistence and dispersion of submitted targets across time.

Keep EXP-007 economic, constraint and trapezoidal area definitions. Submitted
turnover sums half L1 between consecutive submissions within episodes (exclude
entry, include last order). Report training exploration, saturation, separate
actor Q and weighted penalty losses per update. At 1000, 3000 and 5000 measure
parameter gradient L2 norms and cosine on the same 64 training states per
pair, zero-based matched baseline replay indices 10,20,...,640. These are
snapshot diagnostics, not optimizer steps. Compare final Q1 pair rankings
on the same four common EXP-007 histories and five candidates under frozen
online and fixed 20-step continuation. Reference tolerance 1e-8, tied
predictions half. Compare equal rebalance, buy-hold and matched untrained.
Any passing result remains exploratory pending confirmation. Retain the
original comparator for any failure and close development in either case.

### EXP-008 findings and implementation freeze

[Report](results/EXP-008/README.md), [methods](results/EXP-008/METHODS.md)
and [decision criteria applied](results/EXP-008/decisions.csv).
Every regularised run improved final validation log wealth and reduced
executed turnover. Mean turnover fell by about 99.5% in both algorithms.
Training saturation rose by 29.2 and 27.2 percentage points. Two DDPG
and three TD3-logit seeds had same-asset concentration streaks of 336 to
408 closes. Neither intervention passed. Keep turnover_lambda at zero
and close algorithm development. Reserve final evaluation for a separate
frozen protocol. No test data were accessed.

### EXP-008 review outcome (19 December 2026)

Accepted after independent review. Before this commit the archive
EXP-008-independent-review.zip matched SHA-256
054c781777c58038f58547b752be62153576be54dca9c4032ccc7861992f1e57. The ZIP
was intact and all 34 entries matched. The 29 overlay files and the tracked
patch were identical to the working tree, and all 144 private hashes matched
../CM52074-EXP008. Paired gains, the turnover reduction as a ratio of arm
means (99.51% and 99.50%), the saturation and concentration safeguards and
all 12 AUC values were recomputed from final.csv and validation.csv. They
matched decisions.csv. The adoption decision is unchanged. origin/main was
still f296f36 at fetch time, and its scripts/Env2.py matches this checkout.
The handover note and review ZIPs stay out of Git.

## EXP-008B | Phase 10A protocol fixed before training (base e2607e2)

Follow-up to EXP-008, not a revision. EXP-008's hypotheses, criteria and closing decision
stand. Question: can weaker turnover regularisation, or joint turnover and concentration
regularisation, keep the economic benefit while preserving diversified, responsive
learning? [Literature and hypotheses H1 to H6](results/EXP-008B/LITERATURE.md),
[pre-training gradient diagnostics](results/EXP-008B/gradients_pre.csv).

Objective (actor only): mean[-Q1(s,pi(s)) + lambda_T P_T + lambda_C P_C]. P_T is the
EXP-008 term with its validity mask. P_C = (sum pi(s)^2 - 1/N)/(1 - 1/N), N = 10, is
applied to every clean submitted allocation, including reset-state decisions. Both
coefficients default to zero. With lambda_C = 0 the code path and the logged metrics equal
EXP-008: this was checked bit for bit on the first 600 interactions of A and B (seed 0)
and by unit tests. Critic targets, rewards, scaling, broker and evaluation are unchanged.

TD3-logit throughout, with K = .005/.01570270184966107 = .31841654: A (0, 0), B (K, 0),
C (.01K, 0), D (.1K, 0), E (0, K), F (K, K) as (lambda_T, lambda_C). A and B reuse EXP-008
C and D after verification. C to F are 12 new runs: seeds 0/1/2, 5000 interactions,
EXP-008 financial protocol unchanged in every other respect (holdings-aware state,
snapshot, splits, single-thread CPU, 1% quoted spread, 2 bp commission, one-step queue,
2% threshold, self-financing, exploration, architecture, hyperparameters). Frozen
validation at 0 and every 1000 steps. Final endpoint at 5000, no checkpoint selection, no
coefficient search, no test split. A, B, E, F form the 2x2. C and D give turnover
sensitivity.

**Gates versus A, unchanged from EXP-008, applied to each of B to F.** Strict log-wealth
gain in >=2 seeds and a positive mean gain. Strict executed-turnover fall in >=2 seeds and
a >=25% drop in the ratio of arm means. Zero constraint violations. Saturation (clean max
weight >=.99) increase <=5 pp on average and <=15 pp for any seed, in training and in
final validation. No seed with >=80% of invested closes, or >=60 consecutive closes, at
<=1.25 effective risky assets, and no 60-close streak at >=95% cash. Promising requires
all of them. These gates will not be relaxed.

**Reported alongside, not gates.**
* Financial: matched untrained actor, equal rebalance, equal buy-hold and all ten fixed
  single-asset buy-and-hold references (no asset singled out after the fact). Sharpe,
  drawdown, submitted and executed turnover, execution loss, HHI, effective assets, mean
  and peak maximum weight, streaks, saturation, exploration L1, AUC, mean half-L1 distance
  from equal weight, Q1 ranking agreement on the four EXP-008 histories, and separate Q,
  P_T and P_C actor loss terms and snapshot gradients (1000/3000/5000, fixed batches).
* Static-copy screen per seed: "near-equal static" if mean distance from equal weight
  <.05 and >=95% of successive submissions move <.01; "single-asset static" if the same
  asset dominates a >=60-close streak at <=1.25 effective assets.
* Valuable adaptive learning (per configuration) requires all of the following: beating
  the matched untrained actor and equal rebalance in >=2 seeds, no static-copy flag in >=2
  seeds, and success on the generated task. Financial improvement and adaptive learning
  are reported separately.

**Generated task** (experiments/synth008b.py, synthetic only). Four assets and cash with
hidden calm and opportunity regimes (calm to opportunity 1/30, back 1/25 per close).
Opportunity drift is +.4% a day, calm drift .02%, volatility 1.2%. Feature 0 is a noisy
indicator (SD .3). The no-signal control draws it from an independent regime path. Same
queue, spread, commission, 2% threshold and reward scale as the financial broker. The task
parameters were fixed after checking only fixed policies (equal, hold, single assets and a
known feasible rule: concentrate when the last three indicators exceed .5, else hold) and
before any agent training. On ten evaluation paths of 500 closes (seeds 10000 to 10009)
the rule earned .754 log wealth against .295 for buy-hold, and .100 in the control.
Budget: configurations A to F, seeds 0/1/2, both tasks, 5000 interactions over five
generated 1000-close episodes (path seeds 1000*seed + episode), final actor only, 36 runs,
no reruns or tuning. Metrics: log wealth, capture = (policy - buy-hold)/(rule - buy-hold),
executed weight on the opportunity asset from the second close of an opportunity,
turnover in the first five closes after a regime change (useful) and in calm closes >=5
after a change (unnecessary), effective assets, saturation and concentration. Responds
successfully: mean opportunity weight >=.5 and capture >0 in >=2 seeds. Useful trading
suppressed versus A: lower opportunity weight and lower capture in >=2 seeds. Synthetic
results do not tune or select historical configurations.

If a configuration is promising, recommend only a separate confirmation on new seeds. The
validation period has been reused repeatedly, so there is no claim of generalisation. If
none qualifies, keep the negative findings, keep both coefficients at zero and proceed to
SAC and PPO. EXP-008B stays uncommitted for independent review.

### EXP-008B findings (pending independent review)

[Report](results/EXP-008B/README.md), [decisions](results/EXP-008B/decisions.csv),
[generated task](results/EXP-008B/synthetic_decisions.csv). E (0, K) and F (K, K) passed
every original EXP-008 gate against A by keeping the actor at its near-equal
initialisation: 9.94 and 9.96 effective assets, log wealth .084 and .088 against .088
for equal rebalancing and .089 for the matched untrained actor. Neither beat its untrained
actor in more than one seed. F was flagged near-equal static in 3/3 seeds. E passed the
predefined screen because its submissions jitter below the 2% execution threshold, but
it holds the same allocation. D (.1K) matched B's concentration (three same-asset seeds).
C (.01K) kept 211 units of turnover and failed saturation and one concentration seed. On
the generated task unregularised A did not learn to respond. B, D, E and F copied
buy-and-hold and C over-traded, so no configuration responded successfully and none
showed valuable adaptive learning. Keep both coefficients at zero. E and F are eligible
only for a separate confirmation on new seeds, which would test a return to 1/N. Proceed
to SAC and PPO.

### EXP-008B closure (19 December 2026)

Accepted for the record after verification. EXP-008B-independent-review.zip matched
SHA-256 ee750ffb5d3bb220c9eed68f1e53bf28c53a58fa55a225b249bb606e7e4dc148. The ZIP was
intact, all 44 internal checksums matched, and the 40 overlay files and tracked patch were
identical to the working tree. All 510 private hashes matched ../CM52074-EXP008B. The
B to F gates and the 18 AUC values were recomputed from final.csv and validation.csv and
matched decisions.csv. The 165-test regression selection passed again (122 s). origin/main
was still f296f36, and the teammate files are identical to it.

* **Decision: confirmation of E and F is deferred.** Both qualified under the unchanged
  EXP-008 gates, but their behaviour largely reproduces an existing non-learning benchmark
  (equal weights and the matched untrained actor). A confirmation would test that
  reproduction, not adaptive learning. Both coefficients stay at zero by default.
* **Static-copy screen limitation.** The predefined near-equal flag (>=95% of successive
  submissions moving <.01) missed E. E's targets jitter within .0065 to .0083 of 1/N
  and the 2% execution threshold absorbs most of the movement. The flag and the gates
  are kept as predefined. Future screens should also use distance from the benchmark
  and executed (not only submitted) changes.
* **Interrupted runs and memory.** Running 11 single-thread workers on this 16 GB machine
  exhausted memory and Claude Code stopped the batch. Partial folders were moved unread
  to ../CM52074-EXP008B-interrupted. Their reruns with 5 workers reproduced every logged
  step and snapshot byte for byte. From now on, at most five concurrent workers.
* **Reproducibility scope.** Results are bit-reproducible on this machine with the pinned
  CPU build (torch 2.10.0+cpu, one thread) for the checked prefixes and the reruns. They
  were not re-checked on another machine or build. Historical source-hash checks hold on
  their recorded base revisions, not on later checkouts.

## EXP-009 | Phase 10B protocol fixed before training (base 78138d9)

Question: does a from-scratch Soft Actor-Critic with a Dirichlet simplex policy learn
signal-dependent allocations on progressively harder generated tasks, and where does it
stop learning compared with TD3-logit? Historical runs are conditional on Levels 1 and 2.
Turnover and concentration coefficients stay at zero. PPO, TQC and further regularisation
searches are out of scope.

**Implementation** (scripts/dirichlet.py, scripts/SAC.py). The policy is Dirichlet(kappa m),
with m = (1 - .001) softmax(scores) + .001/N and scores from the unchanged holdings-aware
attention actor. With the same seed, that actor is built from the same draws as TD3's, so
the initial mean equals TD3's initial clean action to within the floor. kappa is one
learnable scalar per actor, bounded smoothly in log space between kappa_min = N and
kappa_max = 1e5. Samples, log densities and entropies are those of the Dirichlet on the
simplex. Reparameterised samples use PyTorch's implicit Dirichlet gradient with dedicated
generators: interaction, update and target streams, plus per-path evaluation streams. SAC
follows Haarnoja et al. (2018b, Algorithm 1):
- two independently initialised soft Q critics with Polyak targets (tau .005), and no value
  network or target actor;
- y = r + gamma (1 - terminal) [min Qbar(s', a') - alpha log pi(a'|s')] with a' ~ pi;
- actor loss mean[alpha log pi(a~|s) - min Q(s, a~)];
- J(alpha) = mean[-log alpha (log pi + H_target)].

There is one critic, actor and temperature update per interaction once the batch is
available, and no smoothing, external noise or actor penalties. Episode ends are time-limit
truncations stored with terminal = 0, as in every earlier run. Soft Q-values include future
entropy bonuses and are not expected net returns.

**Settings fixed before training.** The entropy calibration (experiments/calib009.py,
results/EXP-009/calibration*.csv) uses no returns or market data.
- **kappa_init = N/.1^2 - 1** (999 for N = 10, 399 for N = 4). This matches TD3's Gaussian
  score noise (SD .1, unscaled softmax) at the uniform mean: L1 displacement .0758 vs .0756
  and P(any asset crosses the 2% threshold) .298 vs .300 for N = 10; .069 vs .069 for N = 4.
- **Target entropy = entropy of the symmetric Dirichlet at kappa_init** (-29.85 for N = 10,
  -7.51 for N = 4). The Gaussian -dim(A) heuristic was designed for a different
  distribution family and is not used. At this target, a single-asset mean weight of up to
  .88 (N = 10) or .91 (N = 4) is feasible in every state, with displacement at most about
  1.15x the reference. Because the constraint applies to the batch average, stronger tilts
  are feasible in some states. Temperature direction was verified: alpha rises when
  entropy is below target and falls when it is above.
- **Initial temperature = marginal execution cost of exploration per nat**, around the
  uniform mean, between kappa_init and 10 kappa_init: 1.007e-3 for N = 10 and 7.27e-3 for
  N = 4. It is computed with the broker's spread, commission, threshold and reward scale.
  The same value is used on every generated level, including those without costs.
- **Optimisers.** Adam with actor 1e-4 and critics 1e-3 (the repository's TD3 values, for a
  matched comparison), temperature 1e-3, batch 64, replay 10000, gamma .99, tau .005. The
  temperature rate is above the paper's 3e-4 because 5000 Adam steps at 3e-4 bound log alpha
  to about +/-1.5. 1e-3 lets it move about 1 per 1000 updates.

**Progressive benchmark** (experiments/levels009.py). Four assets, the EXP-008B regime
design, and 10 independent evaluation paths of 500 closes per level. Training paths use
seeds 1000 seed + episode and evaluation paths use disjoint seeds.
- L1: boost .010, indicator noise .1, switching 1/30 and 1/25, immediate execution, no costs
  or threshold.
- L2: L1 with the one-step queue, on the same evaluation paths as L1.
- L3: boost .006, noise .1, switching 1/40 and 1/60, 1% spread, 2 bp commission, 2%
  threshold, one-step queue.
- L4: the unchanged EXP-008B task and broker.

Each level has a no-signal control, where the indicator comes from an independent regime
path. L1 to L3 use a self-financing broker that shrinks buys to keep cash non-negative and
enforces buy-and-hold by refusing trades after the first purchase. The L4 broker lets cash
go negative (to -3.0% under equal rebalancing), which is documented, not changed. The
pre-training checks passed: timing, no future information, asset-major indexing through
the encoder, cash, buy-and-hold, disjoint paths, and references beating every static
benchmark on each signal task.

Levels mean log wealth (signal / nosignal, 10 paths):

| Level | Reference | Best static | Static policy |
|---|---|---|---|
| L1 | 1.917 / .670 | .665 | buy-hold |
| L2 | 1.857 / .665 | .664 | buy-hold |
| L3 | 1.808 / .656 | .728 | buy-hold |
| L4 | .754 / .100 | .295 | buy-hold |

**Runs.** SAC and TD3-logit (AgentConfig.td3("logit"), lambda = 0), seeds 0 to 2, signal
and no-signal, 5000 interactions in episodes of 1000. The L4 TD3 runs reuse EXP-008B
configuration A. Their untrained actors are checked against this build, and they are
re-evaluated with this module in both modes. That is 42 new runs at no more than five
workers.

**Learning criteria per level, algorithm and evaluation mode** (deterministic: Dirichlet
mean or clean softmax; stochastic: one seeded draw per close). Per seed, on the signal task:
- U = trained minus matched untrained log wealth;
- S = trained minus the best static benchmark (equal rebalance, buy-and-hold, random);
- R = response, the weight on an asset while it is the established opportunity minus its
  weight in calm periods;
- Rc = the same on that seed's no-signal control;
- capture = S / (reference - best static).

A level passes if all of these hold in at least two seeds: U > 0, S > 0, R >= .15,
R - Rc >= .10 and capture >= .25. Also, the seed means of U and S must be positive. An
algorithm learns a level if either evaluation mode passes. Deterministic is primary for
TD3, and SAC is not required to reach a deterministic optimum. **L1 and L2 are the mandatory
SAC implementation-learning gates.**

**Single longer budget.** At L1, L2 or L3, if SAC or TD3 fails at 5000 interactions, both run
20000 interactions on the same seeds. The purpose is to separate slow learning from failure.
Algorithms are compared only at equal budgets. L4 is not extended.

**Historical runs (only if SAC passes L1 and L2).** The EXP-007/008 development protocol is
unchanged: the frozen snapshot, holdings-aware state, 7-close window, ten assets, 1% quoted
spread, 2 bp commission, 2% threshold, one-step queue, self-financing broker, training-only
preprocessing and reward scale .01570270184966107. Pinned CPU, one thread, seeds 0 to 2,
5000 interactions, actor snapshots every 1000 and frozen 503-session validations at 0 and
1000 to 5000. Primary evaluation is the deterministic mean, and secondary is seeded
sampling (one stream per seed). Comparisons, paired by seed:
- EXP-007 DDPG (A), TD3-logit (D) and TD3-projection (E);
- EXP-008 regularised DDPG and TD3-logit, and EXP-008B C to F (as recorded);
- untrained actors, equal rebalance, buy-and-hold, random and the ten single-asset
  references.

No test split, lower-cost scenario or coefficient search. If L3 or L4 fails, any historical
run is reported as a bounded pilot, not as evidence of a financial learner.

**Hypotheses** (stated before any SAC outcome).
- H1: SAC passes L1 and L2.
- H2: TD3-logit passes L1 and L2.
- H3: Both degrade from L2 to L4. Neither passes L4 (TD3 failed it in EXP-008B).
- H4 (Andre and Coqueret): SAC's historical mean policy stays near 1/N (mean effective
  assets > 8, near-equal flags in at least two seeds).
- H5: SAC's stochastic evaluation earns less than its mean, by roughly the execution cost of
  the noise.
- H6: SAC does not improve critic action discrimination relative to TD3-logit.

**Diagnostics.** Entropy (sampled and analytic), temperature, kappa, sampled-minus-mean
displacement, exploration surviving the threshold, replay action coverage, concentration
and effective assets, streaks, actor entropy and Q terms, critic disagreement, critic
action discrimination (for historical runs, the EXP-008 probe on the common TD3-logit
path), and signal responses.
- Soft return references (net discounted return plus discounted policy entropy bonuses)
  are reported separately from net returns.
- Financial gains are attributed using signal response, execution cost, effective assets,
  static-copy flags and the gap between stochastic and mean evaluation.

### EXP-009 findings (pending independent review)

Full report: `experiments/results/EXP-009/README.md`. Incidents and deviations:
`checks.txt`. No criterion changed after outcomes were seen.

* **Screening (5000 interactions).** SAC failed every level, including the mandatory L1 and
  L2. TD3-logit passed only L2. With costs (L3 and L4) both lost 1.6-2.0 log wealth against
  their untrained actors. SAC's critic preferred the opportunity over every other asset in
  21-30% of opportunity states, which is chance level.
* **Predefined longer budget (20,000 interactions, L1-L3).** SAC passed L1, L2 and L3 in 3/3
  seeds and both modes, capturing 91%, 92% and 77% of the reference increment. Its critic
  discrimination reached 70%, 86% and 99%. TD3-logit passed L1 and L2 (3/3) and L3 (2/3,
  mean capture .06, one seed at -.44 log wealth). On L3, SAC's turnover was 27 against
  TD3's 113.
* **Historical pilot (5000 interactions, authorised by the L1 and L2 passes, but at a budget
  the levels show to be insufficient).** SAC's mean final log wealth was -2.61 (TD3-logit
  -2.61, DDPG -2.48, untrained +.089, equal +.088), and its turnover was 505. Held-out
  critic ranking was .42 online and .36 fixed. SAC held 4.6 effective assets with no
  saturation, and showed no static copying and no pull to 1/N (H4 rejected). It is not a
  financial learner.
* **Decision.** Keep SAC (scripts/SAC.py) and the Dirichlet actor (scripts/dirichlet.py) as
  the stochastic-policy baseline, with the actor reused for PPO. Defaults are unchanged
  (turnover_lambda = concentration_lambda = 0). No 5000-interaction historical result is to
  be presented as adaptive financial learning. Longer historical budgets need a separate,
  protocol-first authorisation, at equal budgets across algorithms.
* The protocol hash (8de64d18...) covers the text from "## EXP-009" up to this findings
  heading.

### EXP-009 review outcome (20 December 2026)

* **Review.** EXP-009 was independently reviewed and accepted. The archive SHA-256
  10db2143a1548a4349115ca7f08118ba2c3eb174ed2af762a88f5730c3fafcc5 matched, and all 46
  internal checksums matched. The reviewer did not re-execute the tests or the private runs.
* **Pre-commit check.** The working tree, the tracked patch and all 613 private hashes
  matched the archive exactly.
* **Qualifications.** These were added as a dated section at the top of
  `results/EXP-009/README.md`, with no numerical, gate or decision change:
  * the 5000-interaction historical budget is potentially, not provably, insufficient;
  * critic discrimination and adaptive learning coincide, but causation is unproven;
  * a small entropy-loss magnitude is not a small entropy gradient;
  * entropy contributions along future trajectories can differ between candidate actions;
  * the L1 and L2 no-signal controls retain return information;
  * L3 changes several properties relative to L2;
  * the L4 broker permits negative cash;
  * internal PyTorch Dirichlet APIs pin the torch version.
* **Next.** Longer historical training is authorised as EXP-009B, before PPO.

## EXP-009B | Phase 11 protocol fixed before training (base 167d87b)

**Question.** Does a longer historical training budget (20,000 interactions, against 5000)
improve critic action discrimination and economic performance, for corrected DDPG,
TD3-logit and Dirichlet SAC? Does SAC learn the noisy generated task (L4) under a
self-financing broker?

**Configurations (historical).** Seeds 0, 1 and 2, exactly 20,000 interactions each, started
from initialisation:
* A: corrected DDPG (`AgentConfig.ddpg`, as EXP-007 A);
* B: TD3-logit (`AgentConfig.td3("logit")`, as EXP-007 D);
* C: SAC with the validated Dirichlet actor (`sac009.config`).

Everything else is the EXP-007/008/009 protocol:
* the same snapshot, chronological splits, holdings-aware state and encoder;
* 1% quoted spread, 2 bp commission, 2% threshold, one-step queue, self-financing broker;
* reward scale .01570270184966107 and clip 2;
* exploration, learning rates, update schedules, replay 10,000, batch 64, gamma .99 and tau
  .005;
* the SAC calibration;
* turnover_lambda = concentration_lambda = 0;
* pinned CPU dependencies and one thread.

Snapshots are saved every 500 interactions, which changes no learning computation. Runners:
`experiments/exp009b.py` (training through `financial.run` and `sac009.train`, unchanged)
and `experiments/levels009b.py`.

**Replication before interpretation.** The first 5000 logged interactions of each 20,000 run
must equal the corresponding 5000-interaction reference (EXP-005 B, EXP-007 D, EXP-009 S),
as must the snapshots at 1000-5000. Any mismatch is investigated and documented before
budget effects are interpreted.

**Evaluation checkpoints.** Each frozen policy is evaluated on the full development
validation period (489 actionable closes) at 0, 1000, 2000, 3000, 4000, 5000, 7500, 10000,
12500, 15000, 17500 and 20000 interactions. For SAC, the primary evaluation is the
deterministic Dirichlet mean, and the secondary one is a reproducibly sampled policy (seed
8,000,000 + 1000·seed + step). Frozen deterministic policies at 0, 5000, 10000 and 20000 are
also run once through the training period (1,494 decisions), separately from the
exploratory training returns. Benchmarks on both periods are the matched untrained actor,
equal rebalancing, genuine equal buy-and-hold, and seeded random allocation (seeds 0, 1
and 2). The decision checkpoint is 20,000, fixed. Intermediate checkpoints are learning
curves, not candidates for selection. The test split is never constructed.

**Generated extension (L4SF).** This is Level 4's unchanged market (synth008b generator,
opportunity process, volatility, indicator noise, one-step queue, spread, threshold,
training and evaluation path seeds), with only the affordability mechanism replaced by the
self-financing generated broker of Levels 1-3. The original L4 and its results are
unchanged. Benchmarks recomputed before training (`l4sf_benchmarks.csv`): reference .748,
buy-and-hold .293, equal rebalancing .285, random -1.942 (signal task, 10 paths). Runs:
SAC and TD3-logit, seeds 0, 1 and 2, signal and indicator-ablated tasks, 20,000
interactions (12 runs). The ablated control keeps return information and is not called
information-free. Evaluation and learning gates are unchanged from EXP-009: a seed passes
when U > 0, S > 0, R >= .15, R - Rc >= .10 and capture >= .25; a level is learned when at
least 2 seeds pass and mean U > 0 and mean S > 0, in either mode.

**Critic diagnostics** (`experiments/probe009b.py`, at 5000, 10000 and 20000):
* held-out candidate ranking on the common path at the 16 predetermined dates (the first
  four reproduce EXP-008/009), with fixed and online continuations;
* Q range and contrast error;
* projected action-gradient cosine to the best realised candidate;
* actor gradient contributions on the EXP-008 common replay batch (SAC entropy and Q
  terms; Q only for DDPG and TD3);
* replay coverage, exploration, saturation, and SAC temperature, kappa and entropy, from
  the logs.

For SAC these are economic-return ranking diagnostics, not soft-Q errors.

**Hypotheses and decision rules** (per algorithm, deterministic evaluation unless stated):
* H1, critic discrimination improves. The mean online ranking agreement over 16 dates at
  20,000 exceeds that at 5000 by at least .05, and is higher in at least 2 of 3 seeds.
* H2, coincident economic improvement. H1 holds, and validation log wealth at 20,000
  exceeds that at 5000 in at least 2 seeds and in the mean. This is reported as
  co-occurrence only.
* H3, SAC keeps its diversification advantage. At 20,000, SAC's mean effective assets
  exceed TD3-logit's in all 3 paired seeds, and its target saturation is lower in all 3.
* H4, SAC is more cost-aware. At 20,000, SAC has lower turnover and lower execution loss
  than both DDPG and TD3-logit in at least 2 paired seeds, and higher net log wealth than
  both in at least 2 paired seeds and in the mean.
* H5, possible overfitting. The training-period log wealth of the frozen policy rises from
  5000 to 20,000 in at least 2 seeds, while validation log wealth does not rise in the mean.
* H6, SAC learns L4SF at 20,000 under the EXP-009 gates. TD3-logit is reported alongside at
  the same budget.

**Candidate for confirmation (meaningful historical improvement).** A configuration
qualifies only if, at 20,000 in deterministic evaluation, its validation log wealth exceeds
its matched untrained actor and both equal rebalancing and buy-and-hold, in at least 2
seeds and in the mean. Improvement over the 5000-interaction results alone is not
sufficient. The EXP-008 concentration and saturation safeguards are reported as diagnostics.
A qualifying configuration is recommended for a separate confirmation on additional seeds.
No result is a generalisation claim: the validation period has been used repeatedly.

**Further metrics.**
* cumulative return, Sharpe ratio and maximum drawdown;
* learning-curve area over 0-5000 and 0-20,000 (trapezoid over checkpoints, divided by
  the budget);
* the first checkpoint beating the untrained actor and the best static benchmark;
* turnover and execution loss;
* effective assets, maximum weight and concentration streaks;
* exploration and saturation;
* responsiveness;
* wall-clock seconds and update counts.

Reporting covers per-seed values, paired differences, means, and minimum and maximum, with
no significance claims (three seeds, one market history). Repeated passes over the
1,494-decision training history are not new market observations.

**Budget and limits.**
* At most 3 concurrent workers.
* No budget beyond 20,000, even if performance is still improving.
* No hyperparameter tuning.
* No new data, algorithms or test-set access, and no pushes.
* After EXP-009B, PPO comes next, with no further SAC or TD3 tuning.

**Literature.** `results/EXP-009B/LITERATURE.md`. Kruthof and Müller (2025) were read from
the abstract only, because the full text was inaccessible.

### EXP-009B findings (pending independent review)

Full report: `experiments/results/EXP-009B/README.md`. Incidents and deviations:
`checks.txt`. No criterion changed after outcomes were seen. All nine runs reproduce their
5000-interaction references exactly.

* **Historical, 20,000 interactions.** Mean final validation log wealth was SAC -2.50,
  DDPG -1.63 and TD3-logit +.12. The untrained actor scored +.089, equal rebalancing +.088
  and buy-and-hold +.079.
* **Hypotheses.** H1 rejected for all three: held-out ranking agreement stayed at chance
  (.44-.55) while Q ranges widened. H2 rejected. H3 supported: SAC held 4.0 effective
  assets with no saturation. H4 rejected: SAC traded the most. H5 rejected: the frozen
  policies also lost against the untrained actor on the training period. H6 rejected: no
  seed of SAC or TD3-logit learned the self-financing L4 variant.
* **Predefined candidate rule.** TD3-logit formally qualifies (2/3 seeds above the
  untrained actor, equal rebalancing and buy-and-hold; mean .123). Every seed, however,
  holds one asset for 487-488 of 489 closes (99.7% saturated), and its wealth equals that
  asset's fixed buy-and-hold within .007. The asset differs by seed (2, 8 and 3). The
  policy fails both EXP-008 safeguards. This is static copying, not adaptive learning.
* **Recommendation.** Do not run a confirmation as evidence of learning. Proceed to PPO,
  with no further SAC or TD3 tuning. Running the confirmation the rule permits is left to
  the project.
* The protocol hash (de79c684...) covers the text from "## EXP-009B" up to this findings
  heading.

### EXP-009B review outcome and closure (20 December 2026)

* **Review.** EXP-009B was independently reviewed and accepted (archive SHA-256
  edd497fde4388ae14accfe089398f6520c0792b915c2a26bbcad8c9102a1a978, with 43/43 internal
  checksums). Before the commit, the working tree, the tracked patch and all private and
  interrupted-run hashes matched the archive exactly.
* **Decision: no confirmation of the 20,000-interaction TD3-logit configuration.** The
  predefined candidate rule was satisfied. The policy failed the concentration and
  saturation safeguards, however, and reproduced static single-asset buy-and-hold. The rule
  is not changed retrospectively.
* **Qualifications** (added to the EXP-009B README):
  * H5 not being supported does not prove overfitting is absent.
  * The uniformly averaged single-asset benchmark is not necessarily the expected return
    of TD3's asset-selection process.
* **Next.** EXP-010: simplex PPO.

## EXP-010 | Phase 12 protocol fixed before training (base f95afa0)

**Question.** Can an on-policy method that learns from realised trajectory advantages,
rather than from a critic's action gradient, learn adaptive portfolio behaviour where DDPG,
TD3 and SAC did not? Literature: `results/EXP-010/LITERATURE.md`.

**Algorithm.** Dirichlet PPO (`scripts/PPO.py`), implemented from Schulman et al. (2017,
2016) with partial-episode bootstrapping (Pardo et al. 2018).
- **Actor.** The EXP-009 Dirichlet actor. With the same seed, its initial weights and κ equal
  SAC's.
- **Value network.** V(s) is the holdings-aware critic with its action input at zero. Its
  initial weights equal SAC's first critic.
- **Rollouts.** On-policy rollouts with exact log densities of the submitted targets.
- **Updates.** Truncated GAE, the clipped surrogate, minibatch advantage normalisation and
  squared-error value regression. Separate Adam optimisers and gradient-norm limits. No
  replay buffer, value clipping or learning-rate annealing.
- **Episode ends.** Every data end is a time limit: bootstrap, never propagate advantages
  across a reset.

**Settings, frozen now (no search):**

| Setting | Value |
|---|---|
| γ | .99 |
| GAE λ | .95 |
| Clip ε | .2 |
| Rollout | 500 interactions |
| Epochs | 4 |
| Minibatch | 50 (10 per epoch, 40 gradient steps per update) |
| Actor learning rate | 3e-4 |
| Value learning rate | 1e-3 |
| Gradient-norm limit | .5 for each network |
| Entropy coefficient | 0 |
| Initial κ | 999 for N = 10 and 399 for N = 4 (EXP-009 calibration) |
| κ bounds | [N, 1e5] |
| Mean floor | 1e-3 |
| Adam ε | PyTorch default |

Justifications are in the literature synthesis, §5. Over 20,000 interactions this gives 40
policy updates and 1,600 minibatch steps for each network.

**Generated levels.**
- **Tasks.** PPO on L1, L2, L3 (`levels009`) and L4SF (`levels009b`). Each has signal and
  indicator-ablated tasks, with seeds 0-2: 24 runs.
- **Budget.** Each run trains continuously to 20,000 interactions. The 5,000 checkpoint is
  the same run after its tenth update.
- **Evaluation.** Untrained, 5,000 and 20,000 actors, evaluated deterministically (Dirichlet
  mean) and stochastically (seeded draws, the EXP-009 streams). Paths, benchmarks, metrics
  and the EXP-009 gates are unchanged.
- **Gates.** A seed passes when U > 0, S > 0, R >= .15, R - Rc >= .10 and capture >= .25. A
  level is learned when at least 2 seeds pass and the mean U and S are both positive, in
  either evaluation mode.
- **Comparisons.** TD3-logit and SAC from EXP-009, at 5,000 and 20,000 for L1-L3, and from
  EXP-009B at 20,000 for L4SF. No off-policy L4SF run exists at 5,000.
- **Caveat.** The ablated controls still carry regime information through returns.

**Implementation gate.** L1 and L2 are the mandatory implementation-learning gates.
- **Both fail at 20,000.** The historical runs do not start. The implementation is
  investigated and the failure reported first.
- **Exactly one passes.** The historical runs proceed, and the failed gate is reported.
- **No tuning** after outcomes in any case.

**Historical runs.** The EXP-009B protocol with PPO:
- Unchanged data, splits, holdings-aware state, encoder, broker (1% spread, 2 bp commission,
  2% threshold, one-step queue, self-financing), reward scale and clipping, and CPU pins.
- No penalties.
- Seeds 0-2, 20,000 interactions each.
- **Validation** at 0, 1000, 2000, 3000, 4000, 5000, 7500, 10000, 12500, 15000, 17500 and
  20000. The deterministic mean is primary. The sampled policy (seed 8,000,000 + 1000 seed +
  step) is secondary.
- **Training period** at 0, 5000, 10000 and 20000.
- **Benchmarks** are recomputed and checked against EXP-009B.
- **Comparisons.** DDPG, TD3-logit and SAC from EXP-009B at matched budgets.
- **Probe.** On the 16 common held-out dates: PPO policy preferences against realised
  fixed-candidate returns (also for the EXP-009B algorithms), and the value association.
- At most two concurrent training workers. No test data.

**Hypotheses and decision rules.** None is assumed true. "Learns" means the gate above.

* **H1 (adaptive learning on generated tasks).** Supported if PPO learns L1 and L2 at 20,000.
  Partly supported if it learns exactly one. Results for L3 and L4SF at both budgets are
  reported regardless.
* **H2 (useful advantages under delayed execution).** Supported if PPO learns L2 at 20,000
  and, on the L2 signal runs, the Pearson correlation is positive in at least 2 seeds.
  - The correlation is between each step's GAE advantage and the excess weight (w_k - 1/N)
    that the target puts on the asset that is the opportunity when the target executes (the
    next step's regime).
  - It is computed over all 20,000 interactions, on steps in an opportunity regime.
  - The same statistic is reported for L1 (executing step = current step), L3, L4SF and the
    controls. The correlation is partly mechanical (the advantage includes the reward the
    target earns), so it is read as evidence that advantages credit useful actions, not that
    they cause learning.
  - The L1-to-L2 change in mean U is compared descriptively with TD3-logit's and SAC's.
* **H3 (more cost-aware than TD3 and SAC).**
  - *Generated (H3a).* Supported if, at 20,000, either:
    - PPO learns L4SF (neither TD3-logit nor SAC did); or
    - PPO learns L3 with a mean deterministic S above both TD3-logit (.061) and SAC (.831),
      and a mean calm turnover below both.
  - *Historical (H3b).* Supported if, at 20,000 in deterministic evaluation, PPO's validation
    log wealth exceeds both TD3-logit's and SAC's in at least 2 seeds and in the mean, while
    passing both EXP-008 safeguards in every seed.
* **H4 (no persistent concentration or excessive turnover).** Supported if every historical
  seed at 20,000 (deterministic) meets all of the following:
  - concentration safeguard: under 80% of invested closes at effective count <= 1.25, and no
    run of 60 or more such closes;
  - saturated targets (largest weight >= .99) on under 5% of closes;
  - validation turnover below 45.3, one tenth of the mean turnover of seeded random
    allocation (453).
* **H5 (historical economic performance and sample efficiency).**
  - *Economic (H5a).* Supported if PPO meets the EXP-009B candidate rule at 20,000
    (deterministic): it beats its untrained actor, equal rebalancing and buy-and-hold in at
    least 2 seeds and in the mean.
  - *Sample efficiency (H5b).* Supported if PPO's mean learning-curve area over 0-20,000
    exceeds DDPG's, TD3-logit's and SAC's, and its mean log wealth at 5,000 exceeds theirs.
* **H6 (needs more interactions than off-policy methods).** Judged separately against
  TD3-logit and against SAC on L1-L3 (L4SF lacks a 5,000 off-policy comparison).
  - *Supported against X* if, at 5,000 or 20,000, X learns a level that PPO does not learn
    at that budget, and PPO learns no level at either budget that X does not.
  - *Rejected against X* in the reverse case. *Mixed* otherwise.
  - This compares interactions, not gradient steps or computation: PPO takes about 0.08
    gradient steps per interaction, against about 1 for the off-policy methods.

**Confirmation candidate (new for EXP-010, fixed now).** A historical configuration becomes a
candidate for a separate confirmation experiment on additional seeds only if, at 20,000
(deterministic), all of the following hold:
- it meets the EXP-009B rule (beats its untrained actor, equal rebalancing and buy-and-hold in
  at least 2 seeds and in the mean);
- it passes both EXP-008 safeguards in every seed (concentration as in H4; mean target
  saturation no more than 5 points above its untrained actor, and no seed more than 15);
- it is not a static copy. In each seed, the mean half-L1 distance of executed weights from
  equal weights is at least .05 (not a near-equal copy), and the dominant asset is held in
  under 95% of closes (not a single-asset copy).

This adds requirements for EXP-010 only. The EXP-009B rule and its decision stand unchanged.

**Reporting.**
- Every seed, paired differences and learning curves are reported.
- PPO diagnostics: ratio distribution, approximate KL, clip fraction, entropy, κ, advantage
  distribution, value error and explained variance, and gradient norms per update.
- Deterministic and stochastic results are kept separate.
- Repeated passes over one history are not new data. Three seeds and one market path support
  no claims of generality.
- Cross-family comparisons do not isolate a mechanism.
- After EXP-010: no TQC, no change to the cost regime, no other algorithms in this task.

### EXP-010 findings (pending independent review)

Full report: `experiments/results/EXP-010/README.md`; deviations and tests: `checks.txt`. No
criterion or setting changed after outcomes were seen.

* **Generated levels.** PPO learned no level at 5,000 or 20,000 (0 of 3 seeds passing
  anywhere). At 20,000 (deterministic):
  - mean signal response R was .004 (L1), .005 (L2), .004 (L3) and .001 (L4SF), against TD3-logit's
    and SAC's .45–.68 on L1–L3;
  - the gain over the untrained actor was +.004 and +.008 on L1/L2, and −.105 and −.104 on L3/L4SF,
    where extra turnover paid costs.
* **Implementation gate.** L1 and L2 both failed, so no historical run, probe or historical
  hypothesis was executed. H1, H2 and H3a are not supported. H6 is formally supported against
  TD3-logit and SAC, but PPO learned nothing, so the data cannot separate "needs more
  interactions" from "does not learn at these settings". PPO also took 1,600 actor gradient
  steps against about 20,000.
* **Implementation check.**
  - The 21 unit tests pass, and rewards and advantages align with submitted actions in the run
    logs.
  - A known-answer diagnostic (`experiments/check010.py`, added after the gates) used L1 states
    with noise-free reward c·(w_k − 1/4). The extra opportunity weight reached .038 at c = .62
    and .035 at c = 10, against .002 with no reward: the right direction in every seed, at a
    rate far below the gate.
  - The actor gradient was clipped at .5 in every minibatch after the fifth update (raw norm
    about 4.6), the ratio clip fraction rose to about 23%, and κ drifted from 399 to about 430.
  - These are candidate explanations, not established causes:
    - ratio clipping is not a hard bound on allocation change;
    - gradient clipping does not shrink Adam's steps in proportion;
    - advantage normalisation alone explains why a 16× larger reward gave the same progress;
    - equal interaction budgets are not equal optimisation budgets.
* **Decision.** EXP-010's adoption decision stands: PPO at the frozen settings failed the
  implementation gates and gets no historical runs. A bounded, separately pre-registered
  follow-up (EXP-010B) varies only the initial concentration and the gradient-norm limit.
* **Protocol hash.** e922b020... covers the text from "## EXP-010" up to this findings heading.

## EXP-010B | Bounded PPO follow-up, protocol fixed before training (base f95afa0 + EXP-010 overlay, archive 693b6ba6...)

A separate follow-up, not a revision. EXP-010's hypotheses, gates and decision (PPO learned no
generated level; no historical runs) stand unchanged. This is the final bounded PPO
investigation. The protocol, runner (`experiments/exp010b.py`), analysis
(`experiments/report010b.py`) and tests (`tests/test_exp010b.py`) are hashed in
`results/EXP-010B/protocol.sha256` before any EXP-010B run.

**Question.** EXP-010's known-answer check showed PPO moving the policy in the right direction,
but slowly. Three explanations are open hypotheses, not established causes:
- **Initial Dirichlet concentration.** At κ = 399, sampled weights sit within about .02 of the
  mean, so each sample carries little information about which direction improves reward.
- **Gradient-norm clipping.** The .5 limit clipped nearly every actor minibatch after the fifth
  update.
- **The probability-ratio objective.** At high κ, a small change in the mean produces a large
  probability ratio, so samples leave the ratio clip range quickly.

**Clarifications that frame the design.**
- PPO's ratio clipping is not a hard constraint on allocation change. The clipped surrogate
  removes the incentive to push a sample's ratio further outside [1 − ε, 1 + ε]. It bounds no
  parameter step, and the policy can move further than the clip range implies, through
  several epochs, minibatches and samples whose ratios are still inside.
- Gradient clipping does not reduce Adam's parameter updates in proportion. Clipping rescales
  the whole gradient before the step. Adam divides by a running root-mean-square of past
  gradients, so a consistent rescaling largely cancels; what changes is the relative weight
  of minibatches and the moment estimates. The actual parameter-update norms are therefore
  measured directly.
- Advantage normalisation may explain why a 16× larger reward did not speed learning in the
  known-answer check. Advantages are standardised within each minibatch, so a constant reward
  scale cancels in the policy loss.
- Equal interaction budgets do not imply equal optimisation budgets. PPO takes 1,600 actor
  minibatch steps in 20,000 interactions (0.08 per interaction); TD3 and SAC take about one
  per interaction.

**Concentration convention (verified).** `scripts/dirichlet.py` parameterises α = κ·m(s), where κ
is the total concentration Σα and m is the mean allocation. EXP-010 used κ = 100N − 1 = 399
for N = 4, the "400" below. κ is one learnable parameter; changing its initial value draws no
random numbers, so for a given seed every configuration starts from identical actor and value
networks and the same initial mean allocation. At equal weights the per-asset sampled SD is
√(m(1 − m)/(κ + 1)): .022 at κ = 399 and .068 at κ = 40.

**Configurations** (everything else is EXP-010 exactly: γ .99, λ .95, ε .2, rollout 500, 4 epochs,
minibatch 50, actor lr 3e-4, value lr 1e-3, entropy coefficient 0, κ bounds [4, 1e5], mean
floor 1e-3, advantage normalisation; the gradient limit applies to both networks, as in
EXP-010):

| Config | Initial κ | Gradient-norm limit |
|---|---|---|
| A | 399 (EXP-010) | .5 |
| B | 40 | .5 |
| C | 399 | 5 |
| D | 40 | 5 |

**Stage 1 (Level 1).**
- Signal and indicator-ablated tasks, seeds 0-2, 20,000 interactions: 24 runs, at most two
  workers.
- A is rerun with the EXP-010B instrumentation, and its training log, evaluations and final
  actor must equal the EXP-010 Level 1 runs exactly (`reuse_A.csv`). This is the reuse
  check: if A differs, the cause is investigated before any comparison.
- Evaluation as EXP-010: untrained, 5,000 and 20,000 actors, deterministic and stochastic, on
  the EXP-009 paths and benchmarks. Learning curve: deterministic evaluation every 2,500
  interactions.

**Gates (unchanged, EXP-009).** A seed passes when U > 0, S > 0, R >= .15, R − Rc >= .10 and
capture >= .25. A configuration learns a level when at least 2 seeds pass and the mean U and
S are positive, in either evaluation mode. Stage 1 uses the 20,000 budget.

**Decision rules.**
- No configuration learns Level 1: close PPO without further tuning.
- One or more configurations learn Level 1: each of them is run on Level 2 and Level 3
  (signal and control, seeds 0-2, 20,000) under the same gates (stage 2).
- No historical training in this task, whatever the outcome. The report states whether
  EXP-010's implementation gate (learning L1 or L2) would now be met; historical training
  would need separate authorisation.
- A is EXP-010's configuration, so its stage-1 result is EXP-010's. Reaching the gates with
  B, C or D shows sensitivity to these settings; it does not revise EXP-010.

**Hypotheses** (Level 1 signal, deterministic, 20,000, paired by seed; none assumed true):
- **H1 (concentration).** Lowering the initial κ raises the signal response R: B > A and D > C
  in at least 2 of 3 seeds each. Rejected if lower in at least 2 of 3 seeds in both pairs;
  mixed otherwise.
- **H2 (gradient limit).** Raising the limit raises R: C > A and D > B, with the same rule.
- **H3 (does clipping reduce actual updates?).** The mean per-step actor parameter-update norm
  under limit 5, divided by its value under limit .5 (C/A, D/B, per seed), is called
  *proportional* if the mean ratio is at least 5 (half the 10× limit ratio), *less than
  proportional* if between 1 and 5, and *none* if at most 1.
- **H4 (exploration and advantage quality).** Descriptive: sampled weight SD around the mean,
  and the correlation between the GAE advantage and the sampled deviation of the opportunity
  asset's weight from its mean (the component the policy gradient uses), by configuration.

**Recorded per update** (`updates.csv`):
- opportunity-asset mean weight and its change;
- mean allocation change (half-L1, same rollout states, before and after the update);
- sampled allocation SD, empirical and analytic;
- entropy and κ;
- ratio clip fraction, approximate KL (during and after);
- raw gradient norm before clipping, the clipped norm passed to Adam, and the share clipped;
- actual actor parameter-update norm per Adam step, total actor displacement per update and
  the κ parameter's movement;
- advantage statistics, advantage–deviation and advantage–excess correlations, and value
  explained variance.

Learning curves of R and capture every 2,500 interactions.

**Reporting.** All seeds, paired contrasts and curves. Three seeds and one generated task do not
establish general claims. Cross-configuration differences identify sensitivity, not a single
causal mechanism.

### EXP-010B findings (pending independent review)

Full report: `experiments/results/EXP-010B/README.md`; deviations and tests: `checks.txt`.

* **Reuse.** Configuration A, rerun with the instrumentation, equals the EXP-010 Level 1 runs
  exactly (steps, evaluations, final actors).
* **Level 1 (20,000, deterministic).** No configuration learned Level 1 (0 of 3 seeds passing in
  every configuration and mode), so Levels 2 and 3 were not run.

  | Config | κ | Limit | Gain over untrained (U) | vs best static (S) | Signal response (R) | Capture |
  |---|---|---|---|---|---|---|
  | A | 399 | .5 | +.004 | −.066 | .004 | −.052 |
  | B | 40 | .5 | +.106 | +.036 | .049 | .029 |
  | C | 399 | 5 | +.011 | −.059 | .007 | −.047 |
  | D | 40 | 5 | +.061 | −.009 | .033 | −.007 |

  The gates are R >= .15 and capture >= .25.
* **H1 supported.** A lower initial κ raised R in 6 of 6 paired seeds (B−A mean +.046, D−C
  +.026).
* **H2 mixed.** Raising the limit: C−A +.004 (2/3 seeds), D−B −.016 (1/3).
* **H3 less than proportional.** A tenfold limit cut the clipped share from 97% to 11%, but the
  actor's actual per-step parameter update grew only 1.20–1.29 times, because Adam's
  normalisation absorbs the rescaling.
* **H4 (descriptive).** At κ = 40 the sampled SD was .066 against .021, and the advantage–deviation
  correlation was +.037 against +.006.
* **Decision.** Close PPO without further tuning, as the protocol requires. Exploration (initial
  κ), not gradient clipping, was the main limit, but no tested setting approached the gates.
  EXP-010's decision is unchanged. No historical PPO.
* **Deviation.** report010b.py was fixed after the runs (a benchmark name in the curve function
  only). The protocol section and the other hashed files are unchanged.

### EXP-010 and EXP-010B review outcome and Area 3 closure (20 December 2026)

* **EXP-010.** Verified against `EXP-010-independent-review.zip` (SHA-256 693b6ba6...): ZIP intact,
  all checksums matched, and the private manifest matched `../CM52074-EXP010` (219 files). The
  shared documents differed only by the later EXP-010B additions. Committed as `a479b81`, with the
  register and summary exactly as archived.
* **EXP-010B.** Reviewed and accepted. Verified against `EXP-010B-independent-review.zip` (SHA-256
  9f6d18f4...): 34 checksums, every file identical on disk, private manifest matched
  `../CM52074-EXP010B` (242 files). Committed as `3f7b43c`.
* **Decisions unchanged.** PPO is closed; no historical PPO run was made.
* **Correction.** EXP-010 and EXP-010B say TD3 and SAC took "about 20,000" actor updates at 20,000
  interactions. The EXP-009B run records give TD3-logit 9,968 (policy delay 2), SAC and DDPG
  19,937, and PPO 1,600. The accepted reports are left unchanged.
* **Algorithm development is closed.** The qualifications that apply across experiments are in
  [AREA3.md](AREA3.md#qualifications-and-open-limitations). No further training, tuning,
  algorithm, financial download or test-set evaluation is planned in Area 3.

## EXP-011 | TD3-logit exploration and annealing | smoke only

[Protocol](results/EXP-011/PROTOCOL.md) and [audit](results/EXP-011/METHODS.md). Base 51ef0bf. A Gaussian, B constant replacement, C scheduled replacement, D adds pairwise actor diversity. No primary financial results. No winner selected.

**Closure, 28 December 2026.** Original protocol and budget stop preserved. Neither full nor reduced ablation will run. The 268 recorded tests passed. The smoke checks verified execution only. Annealing and diversity effects on learning remain unresolved. See [integration note](results/EXP-011/CHRIS.md).

**Review qualification (29 December 2026).** The SOM-occupancy comparison is biased towards replacement by construction. The arms differ in distribution, magnitude and replacement behaviour. The report figure averages seeds. See [README §7](results/EXP-011/README.md). Results and protocol unchanged.
