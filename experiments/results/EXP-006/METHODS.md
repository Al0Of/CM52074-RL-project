# EXP-006 | Research basis and methods

## What the papers establish

* [Fujimoto, van Hoof & Meger (2018)](https://proceedings.mlr.press/v80/fujimoto18a.html)
  address approximation error with the lower twin target estimate, less frequent
  policy updates and target policy smoothing. Policy-update delay refers to
  learning frequency. A broker queue introduces a separate execution delay.
* [Derman, Dalal & Mannor (2021)](https://arxiv.org/abs/2101.11992)
  analyse committed actions under fixed execution delays. Their sufficiency
  result concerns non-stationary deterministic Markov policies under their
  model. It gives no guarantee for a stationary network on a short market window.
* [Ramstedt, Bouteiller et al. (2021)](https://arxiv.org/abs/2010.02966)
  show when parts of a delayed trajectory can be resampled without changing
  earlier physical outcomes. Their random-delay actor-critic application uses
  soft values. We borrow the causal criterion only.
* [Cetin et al. (2022)](https://proceedings.mlr.press/v162/cetin22a.html)
  link low-magnitude rewards, convolutional representations and TD learning
  to instability in pixel tasks. This motivates measuring contrast and stability
  separately. Our zero immediate action contrast is distinct from a small
  absolute reward. We have no evidence of the same pixel-learning pathology.
* [Hernandez-Garcia & Sutton (2019)](https://arxiv.org/abs/1901.07510)
  found benefits from longer backups on Mountain Car and mixed effects from
  off-policy corrections. Their results motivate the observed two-step control.
  The best horizon for a portfolio remains an empirical question.

## Our adaptation and causal test

Write s0 = (p0, x0, h0) for the outstanding order, observed market window and
actual risky holdings, with implicit cash. Index rewards by arrival. A transition
submits a, executes p0 against the current account with the frozen broker rules,
marks holdings to market and returns r1 and s1 = (a, x1, h1). Submitting b from
s1 executes a and returns r2 and s2 = (b, x2, h2). A threshold can suppress an
order, and cash can scale buys. The observed h2 generally differs from a.

Let U(s,e) be the target actor's softmax weights perturbed with independent
Gaussian weight noise (SD .025 clipped at +/-.0625) and projected onto the simplex.
Let V(s,e) = min_i Qbar_i(s,U(s,e)). For genuine terminal flags d1,d2,

    Y1 = r1 + gamma (1-d1) V(s1,e1)
    G2 = r1 + gamma (1-d1) r2
    Y2 = G2 + gamma^2 (1-d1)(1-d2) V(s2,e2)
    u = U(s1,e1)
    s2* = (u,x2,h2)
    Y2* = G2 + gamma^2 (1-d1)(1-d2) V(s2*,e2)

Here gamma = .99. Expand the one-step policy evaluation recursion once and
integrate over u. Conditional on the complete history through s1, r2, x2, h2
and termination have a distribution independent of u. The expectation over u
can therefore be sampled after observing these outcomes. Re-evaluate the final
actor with the new queue and a fresh draw e2. Keeping b instead integrates over
the behaviour decision at that point. Twin clipping, learned values, replay
selection and observation aliasing still permit bias.

This requires a single delayed order, no submission fee, reservation, market
impact, cancellation, immediate action-dependent stopping or other hidden queue
effects, and independent policy noise. It holds for the audited simulator and
the tested histories. The seven-session observation and holdings need not be
Markov for financial markets. The argument replaces a decision conditional
on history and cannot recover a missing latent market regime.

The broker audit replays the EXP-005 random validation prefix from reset,
checks account value, queued order and first reward, then varies the submitted
order across repeat, equal, concentrated on the pending maximum, near replacement
on the minimum, and online actor. Within each candidate it compares the logged
next random action to a smoothed target decision. Exact checks cover market
arrays, rewards, cash, quantities, marked and filled weights, fees, spread,
turnover, fill counts, funding and rounding. The broker also verifies the
identity of the executed pending vector. Only the submitted target field is
excluded from the record comparison. The second path is genuinely stepped.
All subsequent realised returns use the frozen smoothed target actor. The
same two noise sequences are paired across candidates. EXP-005 shared-path
Q1, Y1, G2 and G20 are checked again in the report script.

## Replay and controlled learning

Every training buffer is matched to the submitted action log. Actual holdings
before the decision come from the preceding mark or cash at reset. Execution
of a submission comes from the next fill within the episode. Same-date pair
statistics exclude submissions without that fill. Local pairs additionally
require both pending and held risky weights within .10 L1. Support means another
local visit with a submission within .10 L1 of that candidate. Non-reset states
without neighbours contribute zero. The 1000-step prefix has no repeated dates.
Near duplicates use strict L1 below .02. HHI is the sum of squared risky weights.
Window summaries include initial cash fills. Saturation uses clean max weight
at least .99.

For estimated clean actions, undo the seeded Gaussian score perturbation by
multiplying submitted weights by exp(-noise) and renormalising. Compare the
resulting displacement to the logged clean/noisy L1. At the next execution
mark, retain each submitted or reconstructed clean weight if its absolute
difference from holdings reaches .02 or its target is zero, otherwise keep
the held weight. The resulting L1 compares eligible orders only, before cash
scaling and costs. It may increase at a threshold crossing. No unobserved
clean fill is presented as broker output.

The three financial arms share each seed's D replay, frozen final D target
actor, fresh attention twin initialisation and 2000 Adam updates (LR .001,
batch 64 with replacement). The external actor is in evaluation mode. Target
critics follow the existing .005 Polyak update every second step. Minibatches,
final noise and intermediate noise have distinct streams seeded with 6000,
7000 and 8000 plus run seed. Both critics see the same target. No actor step.
The 4996 adjacent pairs per run require the same run, split and episode,
increasing date, consecutive step, no preceding terminal or data end and
exact next-state continuity. The last row and three data boundaries use Y1
with a valid next state. A genuine terminal masks the remaining tail even
on the second step. Truncation retains bootstrapping. There were no genuine
financial terminations.

Evaluation uses the first six EXP-005 common probe indices (12 to 157 in
steps of 29), disjoint from optimisation dates. G330 uses no estimated tail.
The matching policy and discount make it a finite proxy for continuing value.
With rewards clipped at +/-2 the worst absolute omitted tail is
2 x .99^330 / .01, about 7.18 per value, potentially important for contrasts.
Two draws give a noisy conditional estimate on a single historical market
path. Adjacent windows overlap heavily. Seeds are paired and share market dates.
There is no population-level significance claim.

Within each history average draws first, use all ten unordered candidate
pairs, drop reference differences at or below 1e-8, and give prediction
ties half credit. Contrast error is mean absolute error of signed pair
differences. Gradient agreement compares each directed Q1 derivative along
the simplex segment toward another candidate to the sign of its realised
endpoint difference. This checks direction toward a finite alternative,
not a true infinitesimal return derivative. Holdings sensitivity is mean
absolute Q1 change on substituting pending for held inputs at fixed action,
an input perturbation only. Training MSE averages both squared TD residuals.
Report per-seed RMSE across all 30 predictions then average seeds.

## Exact supplementary task

Two assets, scalar first weight, state (h,p), transition (p,a), reward
-(h-p)^2. The constant target policy selects .5, and the replay intermediate
action is always 1. All 125 triples on the quarter grid are enumerated.
The exact target-policy value is

    -(h-p)^2 - gamma (p-a)^2 - gamma^2 (a-.5)^2.

Use full-grid fitted least squares from zero with intercept, the three
squared features and a linear action term. This isolates backup propagation
without sampling, smoothing or neural optimisation. It tests the algebra
on enumerated inputs and does not estimate generalisation.
