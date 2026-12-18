# Experiments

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
