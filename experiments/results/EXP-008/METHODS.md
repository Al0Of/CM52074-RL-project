# EXP-008 | Research basis, protocol and reproduction

[Predefined protocol](../../EXPERIMENTS.md#exp-008--phase-9-protocol-fixed-before-training-4b7bec7)
and [EXP-007 financial definitions](../EXP-007/REPRODUCE.md).

## What the research supports

[Fujimoto, van Hoof & Meger (2018)](https://proceedings.mlr.press/v80/fujimoto18a.html)
motivate TD3's clipped twin target, less frequent policy and target updates,
and target policy smoothing as controls for function approximation error.
They do not establish that portfolio turnover is controlled by those mechanisms.
EXP-007 found substantial switching even with these controls.

[Hautsch & Voigt (2019)](https://arxiv.org/abs/1709.06296) connect ex ante
transaction cost penalties to regularisation and covariance shrinkage in
portfolio optimisation. They report empirical benefits under model uncertainty.
That result concerns portfolio optimisation under their cost and return models.
It does not establish a coefficient, a causal effect on executed turnover or
an optimal actor objective for this delayed RL broker.

## What we changed

Our adaptation uses a differentiable path through the clean softmax allocation
and the usual absolute-value subgradient (zero at equality). For previous
submitted target p, replay state s, batch size N and deterministic actor pi,

    d(s) = 0.5 sum_i |pi_i(s) - stop_gradient(p_i)|
    L = sum_s [-Q1(s,pi(s)) + lambda I(p) d(s)] / N
    lambda = .005 / .01570270184966107 = .318416540533623

A valid p is nonnegative and sums to one within 1e-5. The reset vector is
zero. Invalid rows retain their Q term, add zero regularisation and remain
in the denominator. Pending inputs are detached before the actor and Q1
forward passes. The coefficient is a heuristic preference equivalent to
50 basis points of unscaled log return per full one-way switch. It neither
estimates the spread paid on a specific trade nor corrects the critic.

During training p is the queued behaviour submission and can include
exploration noise. The current side is the clean actor output. After one
step the broker executes the pending target subject to the threshold,
prices and funding constraints. The reward already includes actual costs.
Training now prefers smaller changes even if Q already prices a trade.
Evaluation uses the same frozen deterministic actor interface and unmodified
net wealth. No artificial fee is deducted. Only the actor update formula
changes. Future replay, critics and Bellman target values can diverge as
the learned actions diverge.

## Controls and measurement

The controls are EXP-007 A and D, with A originating in EXP-005 B.
New B and D match those configurations except for the coefficient. Three
seed-matched runs per arm, one CPU thread per run, 5000 interactions.
Holdings-aware attention, unscaled softmax, Gaussian score exploration
SD .1, batch 64, capacity 10000, gamma .99, tau .005, actor/critic Adam
rates .0001/.001. DDPG uses Q1 and period one. TD3-logit uses twin minimum
one-step targets, period two and clipped score noise (.2 SD, .5 bound).
All runs retain the same 1% quoted spread, .02% commission, 2% threshold,
one-step execution queue, self-financing rules and log rewards clipped
after training-derived scaling to +/-2. The original development reader
uses only 1508 training and 503 validation sessions and never constructs
a test broker. The original snapshot identity comes from verified metadata.
The full raw file is not rehashed.

* Evaluate at initialisation and every 1000 steps using 489 actionable
  validation steps. The identical initial actor for each seed uses the
  verified EXP-005 untrained trajectory across arms. Equal rebalance and
  buy-hold are the existing frozen benchmarks. AUC uses trapezoids on the
  six log wealth observations, with no checkpoint selection.
* Gross turnover sums traded absolute notional divided by pretrade wealth.
  Execution loss sums pre-fill minus post-fill wealth. Execution log adds
  the corresponding log ratios. Market log is the residual along the funded
  trajectory. It is not a simulation with costs removed. Allocation error
  is half L1 of executed versus queued weights including cash. Near replacements
  count >=90% half-L1 actual reallocations after entry. Sharpe uses daily
  simple returns, zero risk-free rate, sample SD and sqrt(252). Drawdown
  is the most negative cumulative decline from a running wealth peak.
* Submitted turnover uses consecutive targets within episodes including
  the last unfilled order. The first order has no predecessor. Training
  window totals omit transitions across window edges. The overall row
  (end=0) uses the full log. Near-static means a one-way move below .01.
  Dispersion is mean half L1 from the temporal mean submission. Dominant
  persistence counts consecutive equal argmax indices, including ties
  resolved by first index. This is sensitive to small changes near equality.
* Risky HHI sums squared marked risky weights. Effective asset count
  normalises out cash and averages the inverse HHI of invested risky
  weights per close. Cash persistence is screened separately. The first
  cash-only step is omitted from holdings summaries. Training saturation
  uses clean actions before exploration and validation uses submitted clean
  targets. Exploration is mean L1 from clean to noisy weights.
* Baseline Q loss is the logged actor loss. For new runs the mean negative
  Q1 and weighted penalty are recorded separately before the Adam step.
  A logged norm over actual updates includes both terms. On the three
  fixed diagnostic batches we differentiate the scalar terms separately
  over all actor parameters without stepping. Cosine is undefined for a
  zero norm. Common baseline states control the inputs but can be far from
  the regularised policy's visited states. The gradients describe the
  objective before adaptive optimiser scaling.
* Final Q1 probes replay common validation prefixes 12, 41, 70 and 99 from
  the EXP-005 random log. Candidates are repeat, equal, concentration on
  the pending maximum, near replacement on its minimum and the current
  actor. After the candidate, either repeat it or follow the frozen online
  actor for the rest of 20 discounted rewards. Compare ten within-state
  pairs, dropping reference ties within 1e-8 and scoring prediction ties
  half. The four histories and the arm-specific candidates and continuations
  limit comparison. These realised paths omit the tail and do not identify
  expected Q or critic bias.

## Reproduction

Use the uncommitted overlay on local commit 4b7bec7, Python 3.12.10,
[CPU pins](../../../tests/requirements-lock.txt), matplotlib 3.11.2, the
existing sibling EXP-003, EXP-005 and EXP-007 directories named CM52074-EXPnnn
and EXP-007-independent-review.zip at repository root. Use a fresh sibling
CM52074-EXP008 for new runs. Completed runs are reused, incomplete directories
are protected against overwrite. Run from repository root in PowerShell.

```powershell
$p = ".venv/Scripts/python.exe"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $p -B -m experiments.verify006
& $p -B -W ignore -m pytest -q -p no:cacheprovider tests/test_exp008.py tests/test_exp007.py tests/test_td3_agent.py tests/test_td3_mechanisms.py tests/test_holdings.py tests/test_financial.py tests/test_execution.py tests/test_tradingenv_semantics.py --tb=short
& $p -B -W ignore -m experiments.exp008 run
& $p -B -W ignore -m experiments.probe008
& $p -B -W ignore -m experiments.report008
& $p -B -m experiments.review008
```

The new runner performs the compatibility checks before training. The
historical EXP-007 source hash check belongs on its original commit, because
the agent source and configuration schema now include the optional field.
Old checkpoints default to zero. All private step logs, replay and weights
remain outside Git. The review archive carries file hashes, the tracked
diff and edited files, and earlier and current private manifests.
