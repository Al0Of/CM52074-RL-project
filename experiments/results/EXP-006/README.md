# EXP-006 | Delayed credit and critic learning

> **In simple words**
>
> - **Question:** Orders are carried out one day late. Does this hide the effect of a choice?
> - **What we found:** Yes. The first reward was the same whatever the agent chose. Looking two rewards ahead brought the signal back, but the critic still ranked choices correctly only 42% to 44% of the time.
> - **What it means:** The delay is real, but fixing it alone is not enough.

**Keep one-step TD3 for Area 3.** Two-step targets restored action contrast in the labels, but the critics failed to learn it.

19 December 2026 | Area 3 | Development data only | Base a4014b2

[Predefined hypotheses and gate](../../EXPERIMENTS.md#exp-006--phase-7-pre-experiment-protocol-base-a4014b2)
and [literature synthesis, derivation and methods](METHODS.md).

## A. Where does the action signal appear?

**The first reward was identical for all five actions in every matched history.**
The second reward changed in all 48 seed-date groups. Final holdings-aware
TD3-projection snapshots put very little action contrast into the one-step
bootstrap. Its median range was 0.0144 against 1.4994 for the discounted
two-reward sum. The ordinary two-step TD range exceeded the one-step range
in every group, by 1.435 on average (minimum 0.281). This supports H1 under
these snapshots. It does not establish how the same networks would have
learned with an immediate-execution broker.

| Signal | Mean range | Within-state variance | Mean absolute pair difference | Actor minus repeat | Order vs G20 | Order vs G330 |
|---|---:|---:|---:|---:|---:|---:|
| First reward | 0 | 0 | 0 | 0 | 50.0% | 50.0% |
| Second reward | 1.468 | .34352 | .693 | -.541 | 92.7% | 94.7% |
| G2 | 1.453 | .33669 | .686 | -.535 | 92.7% | 94.7% |
| G5 | 1.440 | .33769 | .687 | -.495 | 100% | 100% |
| G20 | 1.440 | .33767 | .687 | -.495 | 100% | 100% |
| G330 | 1.371 | .32743 | .651 | -.274 | 100% | 100% |
| Snapshot Q1 | .016 | .00005 | .007 | +.001 | 42.5% | 47.8% |
| One-step TD | .019 | .00009 | .009 | +.001 | 55.0% | 53.3% |
| Observed two-step TD | 1.454 | .33675 | .687 | -.542 | 92.5% | 93.9% |
| Corrected two-step TD | 1.454 | .33675 | .687 | -.542 | 92.5% | 93.9% |

G denotes discounted broker rewards only. TD rows include target critics.
Units are scaled clipped rewards. A tied forecast earns half credit.
G330 comparisons use 18 groups, all others 48. Short and long realised
returns share their initial rewards and paired continuation noise, so high
agreement between horizons is not independent confirmation. Mean absolute
G330 difference between the two draws was .209. See [paths](paths/) and
[per-history statistics](signals.csv).

## B. How much local action variation does replay contain?

Among 60,000 submissions, small exploratory moves became more frequent in
every configuration. Entries compare the first and last thousand interactions,
averaged over three seeds. A/B use corrected DDPG, C/D use TD3-projection,
and B/D observe holdings.

| Arm | Submitted HHI | Filled HHI | Exploration L1 | Eligible-order L1 estimate | Exploration below .02 | Gap vs L1 rank correlation |
|---|---:|---:|---:|---:|---:|---:|
| A | .568 to .882 | .552 to .877 | .039 to .012 | .029 to .012 | 44% to 81% | -.953 |
| B | .568 to .826 | .552 to .809 | .039 to .018 | .029 to .018 | 42% to 73% | -.893 |
| C | .328 to .637 | .319 to .624 | .058 to .035 | .036 to .035 | 18% to 44% | -.734 |
| D | .344 to .701 | .332 to .690 | .057 to .030 | .035 to .030 | 20% to 54% | -.758 |

![Replay windows](coverage.png)

Each arm has 18,090 within-run same-date pairs with subsequent fills.
Counts are pooled, distances and duplicate rates average seed statistics.

| Arm | Comparable pairs | Date-only submitted L1 | Local submitted / filled L1 | Local near duplicates submitted / filled | Local actor support |
|---|---:|---:|---:|---:|---:|
| A | 1668 | 1.417 | .594 / .597 | 42.2% / 34.2% | 12.83% |
| B | 2747 | 1.180 | .499 / .512 | 57.5% / 29.6% | 19.15% |
| C | 66 | 1.392 | .879 / .881 | 9.5% / 1.4% | .18% |
| D | 64 | 1.402 | 1.243 / 1.242 | 12.0% / 1.9% | .19% |

For D, 36, 18 and 10 pairs met the local tolerances across seeds. In the
full replay the repeat, equal, concentrated and replacement candidates had
.234%, 0%, .227% and .013% support respectively. D exhibits both sparse
comparable visits and large distances when visits recur. Concentrated DDPG
runs revisit similar states more often but frequently repeat the same action.
Seed-level averages mask substantial variation, including 24 to 1583 local
pairs in B. No eligible equal-weight match appeared in any final buffer.

The Spearman association between mean five-candidate support and EXP-005
common-history fixed-continuation G20 ranking was -.280 across 12 final
runs. This comparison links training support to separate validation rankings,
with algorithm and seed confounding. It gives no convincing positive
association. H2 is supported for declining effective exploration. Sparse
local support is a plausible limitation, but its deterioration over time
is unresolved because visits accumulate and there are no repeat dates
in the first window. See [windows](windows.csv) and [support](support.csv).

## C. Can the intermediate action be replaced?

**Yes, for this queue and this horizon.** The 480 paired reruns all passed
the physical equality checks with distinct intermediate actions. The order
selected at t+1 remains pending at t+2. Replacing it in the bootstrap input
preserves the observed market window, actual holdings and both rewards.
H3 passed. The mean absolute change from observed to corrected TD was only
.00733 across draw-averaged candidates. The correction is justified by timing
but adds little discrimination to these existing targets.

## D. Fixed-policy comparison

**Neither two-step target cleared the predefined gate.** Q1 learned almost
no differences among candidates despite the large action signal in the
two-step labels. On the same held-out histories the mean realised range
was 1.371. Mean fitted ranges were below .0006 in all arms.

| Arm | Seed 0 order | Seed 1 | Seed 2 | Mean | Contrast MAE | Return RMSE | Gradient order |
|---|---:|---:|---:|---:|---:|---:|---:|
| One | 55.0% | 35.0% | 43.3% | 44.4% | .65063 | 46.90 | 45.8% |
| Observed two | 41.7% | 53.3% | 36.7% | 43.9% | .65076 | 45.47 | 44.2% |
| Corrected two | 41.7% | 51.7% | 32.5% | 41.9% | .65071 | 45.60 | 45.0% |

Both alternatives improved ranking only on seed 1. Mean changes were
-0.56 and -2.50 percentage points against a required +5. Neither reduced
contrast error. Matching against G20 gave the same ordering statistics.
G330 averaged -49.15, -52.10 and -45.57 across the three seeds. All fits
substantially underestimated cumulative losses. A smaller absolute return
error can coexist with nearly constant predictions within a history.

| Arm | Q1 range | Holdings sensitivity | Last 100 TD MSE | Last 100 twin gap | Peak absolute sampled Q1 |
|---|---:|---:|---:|---:|---:|
| One | .00051 | .00153 | .342 | .240 | 4.44 |
| Observed two | .00049 | .00219 | .673 | .369 | 7.02 |
| Corrected two | .00036 | .00223 | .685 | .364 | 6.75 |

![Target ranges, training residuals and ranking](targets.png)

Residuals declined and all 18,000 critic updates remained finite. The
two-step residuals include another stochastic reward, so their larger
scale alone is inconclusive. The small holdings perturbation responses
do not establish correct holdings dependence. See [comparison](comparison.csv),
[histories](histories.csv), and the three predictions and learning files.

In the [exact task](toy.csv), fitted one-step iteration reached numerical
precision after three backups. Corrected two-step did so after two.
Observed two-step initially improved order from 50% to 94% relative to the
first one-step backup, then fell to 77% by iteration two. Its RMSE reached
2.368 at iteration six because the intermediate action kept requesting
full concentration under a target policy that requests equal weights.
This demonstrates a possible bias when policies differ. It did not yield
a corresponding financial advantage for correction.

## Area 3 decision

Stop the target investigation. Retain the existing one-step TD3-projection
and corrected DDPG comparators. Keep holdings visible and common across
the main algorithm ablations for state clarity. Preserve the planned twin,
delay and smoothing controls. Report turnover, saturation and paired critic
rankings alongside economic outcomes. H4 failed, so there was no agent
change or online pilot. Economic improvement from changing targets remains
untested.

If one further refinement is available, test a single controlled change
to replay coverage. On generated training histories, compare ordinary
sampling with matched alternative feasible actions from the same broker
state, recomputing actual executions and rewards within a fixed sample
budget. Hold the target rule constant and evaluate on separate histories.
This would directly manipulate local support, which the observational
correlation cannot resolve. Do not add it to the main ablation without
separate evidence.

## Audit, deviations and reproduction

The initial tree was clean. Fetch showed main at f296f36, including Env2
preprocessing, action handling and score broadcasting changes. Its Env2
matched this branch. No teammate files or prior results were edited.
SHA-256 verification passed for EXP-003 (117 private and 20 archived files),
EXP-005 (402 private and 38 archived files) and all 411 entries in the
separate EXP-005 manifest. These lists overlap. The raw price file was
deliberately not hashed end to end. The existing reader checks the recorded
snapshot identity and reads two headers and 2011 development rows only.

* A 335-step attempt stopped at the data boundary. Validation has 489
  executable steps after preprocessing. All long paths were rerun at 330
  steps on the same dates. No reset, padding or holdout access.
* Inverting softmax noise exceeded an initial 5e-6 numerical tolerance.
  The rerun checked 1e-4 and measured maximum absolute L1 discrepancy
  6.562e-6. Near-threshold classifications may differ due to rounding.
* The first toy basis omitted the linear term needed to represent the
  behaviour continuation. Adding it to every arm removed that projection
  confound. Financial architecture and the decision gate were unchanged.
* Only two smoothing draws, three seeds, six long validation starts, one
  spread and a short fixed optimisation budget. The validation reference
  is conditional on one market history and the frozen actor. No claim
  about unseen test performance or profitability.

Use the EXP-005 CPU environment, paths relative to repository root,
private sibling directories CM52074-EXP003 and CM52074-EXP005, and the
unchanged base checkout with this review overlay. The review ZIP contains
the changed files, base identifier, protocol patch, results, test information
and checksums. It omits raw prices, replay tensors and model snapshots.

```powershell
$p = ".venv/Scripts/python.exe"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $p -B -m experiments.verify006
& $p -B -W ignore -m pytest -p no:cacheprovider -q tests/test_delay006.py tests/test_execution.py tests/test_holdings.py tests/test_td3_mechanisms.py tests/test_tradingenv_semantics.py --tb=short
& $p -B -W ignore -m experiments.paths006
& $p -B -W ignore -m experiments.coverage006
& $p -B -W ignore -m experiments.fit006
& $p -B -W ignore -m experiments.report006
& $p -B -m experiments.review006
```

The focused suite passed 99 tests. The controlled comparison and replay
analysis use previously saved training histories. No shared algorithm or
financial execution setting was changed.

