# EXP-008B | Methods, definitions and reproduction

[Protocol fixed before training](../../EXPERIMENTS.md#exp-008b--phase-10a-protocol-fixed-before-training-base-e2607e2),
[literature and hypotheses](LITERATURE.md), [EXP-008 methods](../EXP-008/METHODS.md).

## Objective and implementation

For replay state s with detached pending submission p, clean deterministic actor
weights w = softmax(pi(s)) over N = 10 risky assets and batch size B:

    P_T(s) = I(p) * 0.5 * sum_i |w_i - p_i|          (EXP-008, I = 0 without a valid previous order)
    P_C(s) = (sum_i w_i^2 - 1/N) / (1 - 1/N)         (normalised risky HHI, 0 at 1/N, 1 at one asset)
    L      = (1/B) sum_s [-Q1(s, w) + lambda_T P_T(s) + lambda_C P_C(s)]
    K      = .005 / .01570270184966107 = .318416540533623

`scripts/TD3.py` adds `concentration_lambda` (default 0, finite and nonnegative) and
`portfolio_concentration`. `Agent.actor_penalty` builds the weighted terms. With
`concentration_lambda = 0` it executes exactly the EXP-008 expression and logs no new
metric keys. With a nonzero value it also logs the weighted `actor_turnover_penalty` and
`actor_concentration_penalty` before the Adam step. For simplex weights
sum w^2 - 1/N = sum (w - 1/N)^2, so P_C is the squared Euclidean distance from 1/N rescaled
to [0, 1], and 1/(sum w^2) is the effective asset count. Its gradient vanishes at 1/N
and as the softmax saturates. Critic targets, rewards, reward scale, replay contents,
broker and evaluation code are unchanged. The runner checks the shared files against
`e2607e2` before training.

## Financial protocol

Unchanged from EXP-008 apart from the coefficients: TD3-logit (twin minimum one-step
targets, policy delay 2, clipped logit target noise .2/.5), holdings-aware attention,
Gaussian score exploration SD .1, batch 64, capacity 10000, gamma .99, tau .005, Adam
1e-4/1e-3, seeds 0/1/2, 5000 interactions, one CPU thread per run. The same snapshot,
1508 training and 503 validation sessions (489 actionable steps), 1% quoted spread,
.02% commission, 2% threshold, one-step queue and self-financing broker. Frozen
deterministic validation at 0, 1000, ..., 5000. A and B are EXP-008 C and D, reused after
the protocol checks in `exp008b.verify` and the bit-for-bit prefix re-execution in
`exp008b.compat`. All new arms start from the same actor, critics and generator states
as A in each seed.

Financial definitions follow [EXP-008](../EXP-008/METHODS.md) and EXP-007: log wealth,
simple-return Sharpe and drawdown, gross executed turnover, execution loss, near
replacements, risky HHI, effective assets (per close, invested closes only), streaks,
saturation (clean max weight >= .99, training and validation), exploration L1 and
trapezoidal AUC over the six checkpoints. Added measures:

* `equal_distance`: mean half-L1 distance of submitted validation targets from 1/N.
* `target_concentration`: mean P_C of submitted validation targets.
* `peak_held`: largest executed risky weight at any close. `max_held` is its mean.
* Static-copy flags per seed: near-equal static (equal_distance < .05 and >= 95% of
  successive submissions moving < .01) and single-asset static (same-asset streak at
  <= 1.25 effective assets of at least 60 closes).
* Single-asset buy-and-hold for every asset: a one-hot target at the first close, a delayed
  entry through the queue, then no trades (verified per run). All ten are reported.
* Snapshot gradients (`probe008b.py`) at 1000, 3000 and 5000 on two fixed 64-state batches
  (replay rows 10, 20, ..., 640 of A's run and of the arm's own run). These are the norms
  and cosines of the separately differentiated Q, P_T and P_C terms, plus the arm's own
  weighted penalty. No optimiser step is taken.
* Q1 ranking agreement uses the four EXP-008 common histories and five candidates with
  frozen-online and fixed 20-step continuations, unchanged from EXP-008.

## Generated task

`experiments/synth008b.py`. Four assets and cash, five features and a seven-close window,
so the attention networks match the financial models apart from the asset count. Regimes:
calm (drift .02% a day for all) or an opportunity in one asset (+.4% a day extra), with
1.2% daily volatility, calm-to-opportunity probability 1/30 and opportunity-to-calm 1/25.
Feature 0 is the regime indicator plus N(0, .3²) noise. Feature 1 is the standardised
return and features 2 to 4 are noise. The no-signal control draws the indicator from an
independent regime path. Broker: the target submitted at close t executes at close t+1
(first affecting the second reward). Trades in an asset are skipped when the change is
below 2% and the target is nonzero. Costs are half the 1% quoted spread plus 2 bp on
traded notional, targets apply to pre-cost wealth, and cash absorbs costs. Reward is
clip(log return / .01570270184966107, -2, 2). The same K therefore means 50 bp per full
switch.

Training: TD3-logit with the financial hyperparameters, configurations A to F, seeds
0/1/2, both tasks, 5000 interactions over five 1000-close generated episodes. Evaluation:
the final and the matched untrained actor, deterministic, on ten independent 500-close
paths (seeds 10000 to 10009) shared by every policy. Benchmarks: equal rebalance,
buy-hold (equal entry, then re-submit any order in flight or the current weights), each
single asset and the feasible rule (one-hot on the asset whose last three indicators
average above .5, else hold). Before any agent was trained, the only calibration was to
fix two benchmark-implementation errors and set the indicator noise from .5 to .3, using
the fixed policies alone. The errors were a buy-hold that re-submitted 1/N, and a hold
that ignored the in-flight order and oscillated under the queue.

Metrics per evaluation path, averaged over the ten paths: log wealth, costs, executed
turnover, turnover in the first five closes after a regime change (useful trading),
turnover in calm closes at least five after a change (unnecessary trading), executed
weight on the opportunity asset from the second opportunity close on, effective
assets, saturation and concentration of targets. Capture = (policy - buy-hold) / (rule -
buy-hold) in log wealth.

## Reproduction

Python 3.12.10 with the [CPU pins](../../../tests/requirements-lock.txt), local base
`e2607e2` plus the uncommitted EXP-008B overlay. The sibling folders CM52074-EXP003,
CM52074-EXP005, CM52074-EXP007 and CM52074-EXP008 and EXP-007/EXP-008 review ZIPs at the
repository root are needed. Use a fresh sibling CM52074-EXP008B. Completed runs are reused,
and existing incomplete folders are protected against overwrite. Run from the repository
root in PowerShell:

```powershell
$p = ".venv/Scripts/python.exe"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $p -B -W ignore -m pytest -q -p no:cacheprovider tests/test_exp008b.py tests/test_exp008.py tests/test_exp007.py tests/test_td3_agent.py tests/test_td3_mechanisms.py tests/test_holdings.py tests/test_financial.py tests/test_execution.py tests/test_tradingenv_semantics.py --tb=short
& $p -B -W ignore -m experiments.diag008b          # pre-training gradients on EXP-008 snapshots
& $p -B -W ignore -m experiments.exp008b compat    # 600-step zero-coefficient re-execution
& $p -B -m experiments.synth008b benchmarks        # fixed generated-task policies
& $p -B -W ignore -m experiments.exp008b run       # 12 trainings, 60 validations, 10 single assets
& $p -B -W ignore -m experiments.synth008b run 5   # 36 generated-task runs
& $p -B -W ignore -m experiments.probe008b
& $p -B -W ignore -m experiments.report008b
& $p -B -m experiments.review008b
```

Private step logs, replay, weights, generated-task logs and checkpoints stay in
../CM52074-EXP008B and outside Git. The review archive carries their SHA-256 manifest.
