# Experiments

Record experiments when they are conducted, including unsuccessful runs where informative. Use the structure below consistently. Store actual results and figures in `experiments/results/` when available, and link to them from the corresponding entry. Keep final-test evaluation separate from development and validation.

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

**Value check** (`tests/test_td3_agent.py`; 5-step episodes, reward 1 per step, γ 0.9, measured on the final code): bootstrapping through truncation learns 9.91 (expected 10), and all-terminal transitions learn 1.000 (expected 1). Treating data-end as terminal, the original DDPG behaviour, learns 3.38, well outside the test's ±10 % tolerance.

**Corrections after review:** bankruptcy now raises `UnexpectedBankruptcyError` instead of ending the episode quietly. Stored experience is copied and read-only. Non-finite scores, rewards, targets and losses raise `NonFiniteValueError`. Each correction has a regression test that fails when the correction is reverted. The independent review covered the earlier 20-test version; the suite now has 38 tests, and the local learning curve is unchanged.
