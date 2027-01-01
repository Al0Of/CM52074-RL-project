# EXP-005A | Can the attention critic represent execution costs?

> **In simple words**
>
> - **Question:** Is the critic network able to understand trading costs at all?
> - **What we found:** Yes. When taught with the correct answers, it ranked portfolios by cost correctly 94% to 96% of the time.
> - **What it means:** The network is capable. The difficulty is learning costs by trial and error.

18 December 2026 · Provisional individual study · Generated prices only · No RL

**Yes. With either state, the existing critic architecture learned to rank
candidate allocations by their broker execution cost on held-out histories
(94–96% of untied pairs). Its predicted contrasts had the right scale
(slope 0.94–1.10, range ratio 0.96–1.12). Adding actual holdings did not improve
that within-state ranking. It removed the state aliasing: level error fell by
about 80%, and alias-pair differences went from unpredictable to 97–98% sign-correct.**

The compressed action ranges seen in EXP-004 (critic ranges 21–72 times
smaller than 20-step bootstrapped references) are therefore not explained
by an inability of per-stock networks plus mean pooling to represent cost
differences. This is a supervised diagnostic with a low-noise target, not an
RL policy and not an expected-return estimator.

![Supervised capacity results](capacity.png)

## Design

**Prices and broker.** Seed 505 generated 1,000 business days for ten assets
with a common factor (training-split reward scale 0.01433, close to the
real snapshot's 0.01570). Env2 applied its usual preprocessing with
training-only statistics. Every branch used the EXP-003 broker rules: 1%
quoted spread, 2 bp commission, 2% eligibility threshold, one-step delay,
sales first, proportional funding, no reserve.

**Histories.** Each history starts from cash on a 27-session sub-window and
submits 1–6 prefix targets. Prefix targets mix repeats, sub-threshold,
around-threshold and medium shifts, Dirichlet draws, equal, concentrated and
near-replacement portfolios. At the decision point the state is the pending
target, the seven-session window and the broker's actual holdings. Held-out
histories use the later 40% of dates and an independent submission stream.
Alias pairs share the window, prefix length and last prefix target, so the
window and pending vector are bit-identical (checked), but the preceding
target differs. Their actual holdings differ by 0.49 (training) and 0.52
(held-out) in mean half-L1 distance.

| Split | States | Alias states | Samples | Candidates per state |
|---|---:|---:|---:|---:|
| Training | 3,800 | 800 | 38,000 | 10 |
| Held-out | 1,200 | 400 | 15,600 | 13 |

**Candidates.** Repeat (resubmit pending), equal, concentrated on the
largest pending weight, concentrated on a random asset, near replacement
(99.1% in the smallest pending weight), sub-threshold shift (0.3–1.5%),
around-threshold shift (1.5–3%), medium shift (5–25%), Dirichlet(1) and
"revert to actual holdings". Held-out states receive fresh draws of these
families plus three unseen families: sparse Dirichlet(0.3), a 50/50 two-asset
split, and the midpoint between pending and equal.

**Target and the execution delay.** A candidate submitted at close t
executes at t+1, after the pending target executes at t. Each branch submits
the candidate twice (subsequent submissions held fixed):

`E2 = [log(post_t / pre_t) + 0.99 log(post_t+1 / pre_t+1)] / scale`

The first term is the pending fill. It does not depend on the candidate but
does depend on actual holdings. The second term is the candidate's own fill
after one price move. Market returns are excluded. Mean candidate fill costs
ranged from 0.01 bp (repeat) to 101 bp (replacement). Repeat traded in only
1.3–1.8% of branches, sub-threshold shifts in 15–16% and around-threshold
shifts in 77–79%.

**Models.** Chris's `Critic` (num_attention_layers 2, all else default,
26,017 parameters) and `HoldingsCritic` (26,081, +64 in the first `phi`
layer). Same seed gives identical initial functions. Adam 1e-3, batch 64,
6,000 MSE updates, seeds 0, 1 and 2, CPU, one thread, deterministic
algorithms. Each fit took 75–98 s.

## Results (held-out, seeds 0 / 1 / 2)

| Measure | Original state | Holdings-aware |
|---|---|---|
| Level RMSE (reward units) | 0.345 / 0.357 / 0.348 | 0.085 / 0.059 / 0.063 |
| Level R² | 0.366 / 0.320 / 0.353 | 0.961 / 0.981 / 0.979 |
| Within-state ranking accuracy | 0.944 / 0.943 / 0.962 | 0.940 / 0.962 / 0.955 |
| Same, fresh draws of training families | 0.940 / 0.937 / 0.958 | 0.946 / 0.960 / 0.950 |
| Same, unseen families (vs repeat) | 0.988 / 0.983 / 0.990 | 0.986 / 0.984 / 0.991 |
| Contrast vs repeat R² | 0.918 / 0.958 / 0.972 | 0.911 / 0.962 / 0.940 |
| Contrast slope (predicted on true) | 1.105 / 1.009 / 0.970 | 0.951 / 0.935 / 0.935 |
| Median predicted ÷ true candidate range | 1.12 / 1.02 / 0.96 | 1.00 / 0.98 / 0.96 |
| Alias-pair difference RMSE | 0.366 (all seeds) | 0.089 / 0.061 / 0.054 |
| Alias-pair sign accuracy (864 rows with \|Δ\| > 0.01) | 0 (identical inputs) | 0.976 / 0.982 / 0.970 |
| Ranking within alias states | 0.942 / 0.941 / 0.960 | 0.937 / 0.957 / 0.953 |
| Finite-difference correlation, 600 directions | 0.78 / 0.80 / 0.80 | 0.80 / 0.80 / 0.74 |
| Finite-difference sign agreement (\|true\| > 0.05) | 0.84 / 0.86 / 0.85 | 0.86 / 0.85 / 0.82 |
| Median \|predicted\| ÷ \|true\| directional slope | 0.89 / 0.81 / 0.64 | 0.81 / 0.73 / 0.66 |

True alias-pair differences averaged 0.26 reward units, comparable to the
cost of a medium reallocation. Directional slopes used central differences
with ε = 0.03 along `e_j − e_i` at equal and Dirichlet allocations. That
step crosses the threshold, so true slopes contain kinks. Autograd
directional derivatives matched the model's own finite differences closely
(mean magnitudes 0.26–0.36 against a true 0.31).

The training-set ranking accuracy (0.94–0.96) matched held-out accuracy, so
the remaining 4–6% of misordered pairs is not overfitting. Original-state
training RMSE stayed at 0.20–0.23. This is the irreducible part: identical
inputs carry different pending-fill costs.

## Pre-registered decision

* Ranking rule (+5 points in all three seeds): **not met** (−0.4, +1.8,
  −0.7 points).
* Alias rule (alias-pair difference RMSE −50%): **met** (−76%, −83%, −85%).
* Architecture escalation (both below 75% ranking or 0.5 contrast R²): **not
  triggered**. The RL runs proceeded.

**Interpretation.** Actual holdings mainly determine how much the *pending*
order will cost, which is the same for every candidate. The candidate's own
fill depends mostly on the pending vector, because after the pending order
executes, holdings approximately equal it apart from threshold residues,
funding limits and drift. The existing state is therefore nearly sufficient
for ranking candidates by their direct cost but insufficient for the state
value. Stated before the EXP-005C results were inspected: holdings should
help TD targets that bootstrap across states, but need not sharpen critic
action discrimination in RL, where weak discrimination is more plausibly a
learning-signal problem (market-return noise, delayed credit, bootstrapping)
than a capacity problem.

## Limitations

The target excludes market returns, so it is far less noisy than RL Bellman
targets. Generated prices lack real cross-asset structure. Histories are
short (1–6 decisions from cash). Every candidate was sampled uniformly,
unlike an actor's on-policy distribution. Alias pairs were constructed, so
their frequency in real trajectories is unknown. Supervised regression on
a known target shows what the architecture *can* represent, not what TD
learning will find. It establishes capacity for execution-cost differences
under controlled conditions; it does not entirely rule out architectural
limits in learning long-horizon expected returns.

## Files and reproduction

[results.csv](results.csv) (all metrics per representation and seed),
[families.csv](families.csv) (held-out RMSE by candidate family),
[dataset.csv](dataset.csv) (target and cost statistics),
[curves.csv](curves.csv) (training loss). Generated prices, datasets and
prefixes stay in the private folder `../CM52074-EXP005/capacity` and are
regenerated byte-identically from the seeds.

```powershell
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
.venv/Scripts/python.exe -B -m experiments.capacity generate     # ~6 min, writes private datasets
.venv/Scripts/python.exe -B -m experiments.capacity directions   # finite differences, 600 directions
.venv/Scripts/python.exe -B -m experiments.capacity evaluate     # 6 fits, ~8 min
.venv/Scripts/python.exe -B -c "from experiments.report005 import capacity_figure; capacity_figure()"
```
