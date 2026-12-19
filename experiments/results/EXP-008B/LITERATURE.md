# EXP-008B | Literature synthesis and predefined hypotheses

Written 19 December 2026 before any EXP-008B training or financial outcome existed.
The gradient diagnostics cited here use only frozen EXP-008 snapshots.

## Sources and what was verified

| Source | Access | Verified content |
|---|---|---|
| [Hautsch & Voigt (2019)](https://arxiv.org/abs/1709.06296), J. Econometrics 212(1) | arXiv v2 HTML, Sections 1 to 2.2.2 read in full, later sections only in summary | Cost-aware mean-variance problem, quadratic and proportional cost results, limits as costs grow |
| [DeMiguel, Garlappi, Nogales & Uppal (2009)](https://doi.org/10.1287/mnsc.1080.0986), Management Science 55(5) | Publisher copy refused (HTTP 403). The authors' October 2007 workshop slides were read, hosted at cim.pt | Norm-constrained minimum-variance problem, Propositions 1 and 2, calibration methods, evaluation criteria. Published numeric results were not verified |
| [Boyd et al. (2017)](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html), Found. Trends Optim. 3(1) | Full PDF text extracted locally | Sections 4.4 to 4.8 and 7.3: trading aversion, concentration limit, hyper-parameter back-tests |
| [Mysore et al. (2021)](https://arxiv.org/abs/2012.06644), ICRA | arXiv v2 HTML, about 80% read (conclusion tail and references not read) | CAPS Equations (1) to (4), the actor-only design and the reported smoothness/performance trade-off |

## What each result establishes

**Turnover control as regularisation (Hautsch & Voigt).** With quadratic costs
(beta/2)||w - w+||^2, the cost-aware mean-variance problem equals a cost-free problem with
covariance Sigma + (beta/gamma) I and a mean shifted towards current holdings w+
(Section 2.2.1, Eqs. 3 to 6). Costs therefore shrink the covariance towards the identity
while anchoring the solution to where the investor already is. Proportional costs
beta||w - w+||_1 (Section 2.2.2, Eqs. 11 to 16) act as a lasso-type turnover penalty with
no closed form. As beta grows the optimum tends to the current allocation (Prop. 1) and
the long-run portfolio to the initial allocation (Prop. 2). Below a threshold beta* the
initial allocation is forgotten (Props. 3 and 4). Their daily S&P 500 study reports that
ex ante penalisation improves net Sharpe ratios and lowers turnover relative to 1/N and
shrinkage competitors. The setting is a forecast-driven convex problem whose cost term
models genuine costs. It is not an actor trained against a learned critic.

**Concentration control by norm constraints (DeMiguel et al.).** Adding
||w||_2^2 <= delta to the minimum-variance problem is equivalent, for weights summing to
one, to bounding sum (w_i - 1/N)^2 by delta - 1/N. The 1/N portfolio is the special case
delta = 1/N, and for each Ledoit-Wolf shrinkage intensity there is an equivalent delta
(Proposition 2). A 1-norm bound of one reproduces the short-sale-constrained portfolio
(Proposition 1). The thresholds are calibrated by cross-validated out-of-sample variance
or last-period return. Evaluation uses out-of-sample variance, Sharpe ratio and turnover.
The squared 2-norm is the Herfindahl index and 1/||w||_2^2 is the effective number of
assets. The result concerns estimation error in a static covariance problem. Diversifying
is valuable there because the inputs are noisy. Nothing in it says that pulling an RL
actor towards 1/N preserves the ability to exploit genuine opportunities.

**Cost terms as tuned knobs (Boyd et al.).** In single-period optimisation the transaction
and holding cost terms "can be inspired or motivated by" true costs but are better treated
as "knobs" (Section 4.8). Scaling them by a trading aversion parameter deters trading and
lowers turnover, and one can add quadratic trade terms "not because we think it is a good
model of transaction costs". Section 4.4 gives a convex concentration limit on the
largest holdings. In the back-tests (Section 7.3, Figures 7.2 to 7.4) the choice of
gamma_trade is "critical". Some values give curves too poor to plot, and the Pareto
points concentrate around gamma_trade of 5.5 to 8 in that example. Over-weighting costs
helps only within a range. Values are chosen by back-testing, and the authors warn that
this needs further what-if and stress testing.

**Smooth policies in RL (Mysore et al., CAPS).** CAPS adds lambda_T D(pi(s_t), pi(s_{t+1}))
and lambda_S D(pi(s), pi(s_bar)), s_bar ~ N(s, sigma), with Euclidean D, to the actor
objective only (Eqs. 1 to 3). Rewards and critic learning are unchanged. On four Gym tasks
and a real quadrotor the policies became much smoother by a frequency-domain metric
(Eq. 4). There was a "nominal performance hit" on Pendulum and LunarLander attributed to
slower goal attainment. The weights came from an ablation that the paper does not report.
The temporal term compares policy outputs on consecutive states. It does not compare
against a queued past action. The authors also warn that filtering without the matching
state history can break the Markov property.

## How the four strands relate

Turnover control and concentration control pull in different directions once a policy
holds a concentrated position. An L1 turnover term anchors the policy to its previous
target, whatever that target is. If the previous target is concentrated, the anchor keeps
it concentrated (Hautsch & Voigt Props. 1 and 2, and the EXP-008 streaks). A squared
2-norm term pulls towards 1/N wherever the policy is. Combining them can either
diversify through small steps or freeze at the equal-weight anchor. The literature
improves economic performance when these terms reduce estimation error or genuine cost
drag. In each case the gain depends on a calibrated penalty, and very large penalties
recover the anchor (current or initial allocation, or 1/N) rather than better decisions.
Smooth-control results show that actor-only regularisers can trade a little task
performance for much smoother actions, but at weights chosen by ablation.

## What our adaptation adds and what it does not

* **Different object.** We penalise a learned deterministic actor inside TD3. We do not
  optimise portfolio weights directly. The critic's Q1 gradient is the only economic signal
  in the actor update. Both penalties are added to the actor loss only. Critic targets,
  rewards (which already include the 1% quoted spread and commission) and broker
  accounting are untouched. The penalty is therefore a preference, not a cost model. This
  is closest to CAPS and to Boyd's "knob" view, not to Hautsch & Voigt's cost-aware optimum.
* **Different anchor.** P_T compares the clean actor output to the queued, possibly
  exploratory, submission in the replay state. CAPS compares outputs on successive states.
  Hautsch & Voigt compare to drifted holdings.
* **Concentration term.** P_C = (sum w^2 - 1/N)/(1 - 1/N) is a normalised Herfindahl
  index, the penalised (Lagrangian) form of the DeMiguel 2-norm constraint. It is zero at
  1/N and one at a single asset. It is applied to every clean submitted allocation in the
  batch, including decisions from the all-cash reset state.
* **No calibration claim.** The coefficient levels are fixed in advance as multiples of the
  EXP-008 value (50 bp per full one-way switch in unscaled log-return units). None of the
  cited works supplies a coefficient for this broker, delay or learning dynamics. Unlike
  the cited studies, we do not choose a coefficient on the evaluation period.
* **Not established by the literature.** That P_C prevents RL actor collapse, that weaker
  P_T keeps EXP-008's gains, or that any of these terms creates adaptive (state-dependent)
  allocation rather than a static portfolio.

## Preliminary gradient diagnostics (frozen EXP-008 snapshots)

[Per row](gradients_pre.csv) and [per configuration](gradients_pre_configs.csv). Six TD3
snapshots per seed: EXP-008 C (unregularised) and D (turnover) at 1000, 3000 and 5000
interactions. Two fixed 64-state batches per seed, replay rows 10, 20, ..., 640 of each
arm's own training run. Gradients of -Q1, P_T and P_C are taken separately over all actor
parameters with no update. Coefficient pairs are then combined linearly.

* On the unregularised snapshot the actor's targets have P_C of .43 to .71, 2.0 to 4.3
  effective assets and 20% to 50% saturated rows. The Q gradient norm is .0008 to .035.
  The unweighted P_T and P_C gradient norms are 1.8 to 6.1 and 4.2 to 7.6.
* On the unregularised snapshot (both batches) the weighted penalty gradient exceeds the
  Q gradient by median factors of 101 to 108 (B), 189 to 191 (E) and 250 to 260 (F).
  D (0.1x) gives 10 to 11, and C (0.01x) gives 1.0 to 1.1. On the turnover snapshot the
  factors are 59 to 158 (B) and 3.4 to 189 (E), depending on the batch. The median
  projection of the combined gradient onto the Q direction, as a share of the combined
  norm squared, is at most .004 for B, E and F, at most .06 for D and .32 to .69 for C.
* P_T and P_C gradients are strongly aligned on concentrated states (cosine .64 to .97),
  so on these states the two penalties reinforce each other. The cosine of either penalty
  with the Q gradient varies in sign across snapshots (-.41 to .43).
* On the turnover-regularised snapshot and its own early replay states the actor is
  already close to equal weight (9.9 effective assets) and the P_C gradient nearly vanishes.
  Softmax saturation also removes the P_C gradient (unit tests). A penalty cannot
  pull a fully saturated row back.

These are first-order snapshot diagnostics. Adam rescales per-parameter steps, replay
states change as the policy changes, and critics co-adapt. The ratios do not predict
trained behaviour. They are recorded as the basis for the predictions below.

## Predefined hypotheses (no outcome inspected)

* **H1 sensitivity.** Mean executed validation turnover orders A > C > D > B.
* **H2 retention.** C or D keeps part of B's log-wealth gain over A while passing the
  original concentration and saturation safeguards.
* **H3 concentration alone.** E reduces concentration relative to A. Given the gradient
  dominance we predict near-equal targets and a risk of copying a static equal portfolio.
  Whether E lowers turnover enough to pass the turnover gate is uncertain.
* **H4 joint.** F gives near-equal, near-static targets with turnover similar to B and
  economics close to equal rebalancing. It may pass every financial gate while showing no
  adaptive learning. This is why the static-copy diagnostics and the generated task exist.
* **H5 interaction.** Report (F - E) - (B - A) for log wealth, turnover and effective
  assets by seed, without significance claims.
* **H6 generated task.** A responds to opportunities. B, E and F suppress the response
  and C retains it. All regularisers reduce unnecessary trading in the no-signal control.
