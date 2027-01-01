# EXP-008B | Turnover and diversification trade-off

> **In simple words**
>
> - **Question:** Can a second penalty stop agents from putting everything in one stock?
> - **What we found:** Yes, but only because they stayed close to equal shares. None learned to react to a made-up market with known opportunities.
> - **What it means:** Passing the checks is not the same as learning.

Area 3 individual research, 19 December 2026. Development validation only, no test data.
[Protocol fixed before training](../../EXPERIMENTS.md#exp-008b--phase-10a-protocol-fixed-before-training-base-e2607e2)
(section SHA-256 in [protocol.sha256](protocol.sha256)), [literature and hypotheses](LITERATURE.md),
[methods and reproduction](METHODS.md).

**Formally, two configurations qualify. In substance, none learned anything useful.**
Concentration regularisation at the EXP-008 coefficient, alone (E) or with the turnover
term (F), passes every original EXP-008 gate against unregularised TD3-logit (A). It does
so by keeping the actor at its near-equal initialisation. E and F hold 9.94 and 9.96
effective assets, sit .0075 and .0102 (half-L1) from equal weight, and earn .084 and .088
log wealth. Equal rebalancing earns .088 and the matched untrained actor .089. Neither
beats its own untrained actor in more than one seed. Weaker turnover penalties did not
find a middle ground. At 0.1x (D) the actor concentrated like B. At 0.01x (C) it kept
trading heavily and failed the saturation and concentration safeguards. On the generated
task no configuration, including unregularised A, responded profitably to opportunities.
The regularised actors copied buy-and-hold instead. No valuable adaptive learning was
shown.

## Decisions

| Gate versus A (unchanged from EXP-008) | B (K, 0) | C (.01K, 0) | D (.1K, 0) | E (0, K) | F (K, K) |
|---|---:|---:|---:|---:|---:|
| Log-wealth gains (seeds), mean | 3/3, +2.589 | 3/3, +1.597 | 3/3, +2.536 | 3/3, +2.694 | 3/3, +2.698 |
| Executed turnover falls, drop in arm mean | 3/3, 99.50% | 3/3, 62.17% | 3/3, 99.51% | 3/3, 99.72% | 3/3, 99.71% |
| Constraint violations | 0 | 0 | 0 | 0 | 0 |
| Training saturation change, mean / max seed (pp) | +27.2 / +34.6 | +1.2 / **+17.3** | +27.3 / +34.7 | -24.8 / -15.2 | -13.7 / -9.3 |
| Validation saturation change, mean / max seed (pp) | +15.8 / +62.8 | -21.3 / +14.5 | +20.9 / +63.2 | -58.7 / -20.9 | -58.7 / -20.9 |
| Seeds failing concentration safeguard | 3 | 1 | 3 | 0 | 0 |
| **Promising (all gates)** | No | No | No | **Yes** | **Yes** |
| Beats matched untrained actor (seeds) | 1 | 0 | 1 | 0 | 1 |
| Beats equal rebalance (seeds) | 1 | 0 | 1 | 1 | 2 |
| Static-copy flag (seeds) | 3 single-asset | 0 | 3 single-asset | 0 (see below) | 3 near-equal |
| Generated task: responds successfully | No | No | No | No | No |
| **Valuable adaptive learning** | No | No | No | No | No |

(lambda_T, lambda_C) with K = .005 / training scale = .31841654. A and B are EXP-008 C
and D, reused after verification. [Machine-readable decisions](decisions.csv).

**E and F as "promising".** The gates measure improvement over A, which loses 92.5% on
average through 558 units of turnover. A policy that stops trading clears them. Under the
protocol, qualification permits one step only: a separate confirmation on new seeds.
That confirmation would test whether TD3-logit plus a strong concentration penalty
reliably reproduces 1/N. Our evidence already shows that it does here, and that 1/N is
available without RL. I would rank the confirmation below the planned SAC and PPO work.
The group should make that call.

**The static-copy screen missed E.** The predefined near-equal flag needs >=95% of
successive submissions to move <.01. E's submissions jitter around 1/N: 57% to 72% of
moves are below .01, with 4.7 units of submitted turnover. They stay within .0065 to
.0083 of equal weight and the 2% execution threshold absorbs most of the jitter. The flag
is reported as predefined and was not changed. The other measures (9.94 effective assets,
peak weight .120, executed turnover 1.55 against 1.33 for equal rebalancing) show the
same equal-weight copying as F.

## What the portfolios did

![Turnover, diversification and wealth of final policies](tradeoff.png)

| Arm | Log wealth | Return | Sharpe | Drawdown | Executed turnover | Submitted | Execution loss | Effective assets | Peak weight | Distance from 1/N | AUC / 5000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A (0, 0) | -2.610 | -92.48% | -4.83 | -92.70% | 557.86 | 281.60 | 940498 | 1.33 | 1.000 | .840 | -2.310 |
| B (K, 0) | -.021 | -.89% | .09 | -34.63% | 2.82 | .98 | 18694 | 3.26 | .981 | .678 | .054 |
| C (.01K, 0) | -1.013 | -54.23% | -2.34 | -64.54% | 211.03 | 112.06 | 534252 | 1.72 | .997 | .778 | -.083 |
| D (.1K, 0) | -.074 | -6.38% | -.10 | -34.07% | 2.71 | .97 | 18158 | 2.93 | .937 | .722 | .072 |
| E (0, K) | .084 | +8.79% | .35 | -21.05% | 1.55 | 4.69 | 12560 | 9.94 | .120 | .0075 | .086 |
| F (K, K) | .088 | +9.21% | .36 | -20.68% | 1.63 | 1.60 | 13106 | 9.96 | .120 | .0102 | .101 |
| Untrained, matched mean | .089 | +9.34% | .37 | -20.84% | 1.35 | | 11654 | 9.93 | | | |
| Equal rebalance | .088 | +9.18% | .36 | -20.78% | 1.33 | | 11516 | | | | |
| Equal buy-hold | .079 | +8.23% | .34 | -20.07% | 1.00 | | 10148 | | | | |

Seed means. Execution loss is in account units on 1 million. Distance is the mean half-L1
of submitted targets from 1/N. The ten fixed single-asset buy-and-hold references range
from -.397 to +.340 log wealth (median .095). E and F beat five of the ten in every seed.
Hindsight could pick a single asset that beats every policy here. That is why all ten
are reported and none is used as a comparator. [Final per seed](final.csv),
[benchmarks](benchmarks.csv).

![Effective assets along validation for every final actor](concentration.png)

* **B and D** formed same-asset streaks of 76 to 408 closes. At 0.1x the turnover
  penalty already behaves like the full coefficient: turnover 2.71 against 2.82, with the
  same concentration pattern. H1's predicted ordering failed between D and B.
* **C** kept 211 units of executed turnover (62% below A). Seed 0 concentrated (132-close
  streak, 54 on one asset), and seeds 1 and 2 kept switching (427 and 166). It lost
  money in every seed. Training saturation rose 17.3 pp in seed 0, breaching the 15 pp
  limit.
* **E and F** stayed at equal weight on almost every checkpoint. F seed 0 left equal
  weight at the 3000-interaction checkpoint (3.6 effective assets, a 349-close streak)
  and returned by 4000. In the 2x2, adding the turnover term to the concentration term
  changed nothing economically. F-E was +.010, -.000 and +.002 log wealth by seed,
  against +2.07 to +2.85 for B-A. The interaction (F-E)-(B-A) averaged -2.585
  (median -2.835, SD .450).

![Learning curves](learning.png)

## Generated task: does regularisation suppress useful trading?

![Generated-task response, trading location and no-signal control](synthetic.png)

| Config | Signal log wealth | Capture | Opportunity weight | Calm turnover | Turnover after changes | No-signal log wealth | No-signal turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | -1.370 | -3.62 | .198 | 154.8 | 54.7 | -1.068 | 250.3 |
| B | .284 | -.022 | .253 | .40 | 1.14 | .283 | 1.96 |
| C | -.268 | -1.22 | .440 | 88.9 | 24.8 | -1.260 | 299.7 |
| D | .283 | -.025 | .252 | .47 | 1.16 | .273 | 3.42 |
| E | .284 | -.023 | .253 | .44 | 1.18 | .284 | 1.80 |
| F | .285 | -.021 | .253 | .45 | 1.16 | .284 | 1.95 |
| Feasible rule | .754 | 1 | .975 | 2.2 | 14.6 | .100 | 15.1 |
| Buy-hold / equal rebalance | .295 / .286 | 0 | .27 / .25 | 0 / .31 | 1.0 / 1.09 | .295 / .286 | 1.0 / 1.69 |

Means over three seeds and ten independent 500-close paths. Opportunity weight 1/N = .25.
[Per seed](synthetic_summary.csv), [decisions](synthetic_decisions.csv).

* The unregularised learner did not learn the task in 5000 interactions. It traded
  heavily in calm periods, held .20 of the opportunity asset on average and lost in
  every seed on both tasks. Because A did no useful trading, the predefined "useful trading
  suppressed versus A" comparison is false for every arm. It cannot show suppression.
* B, D, E and F reproduced buy-and-hold almost exactly, with opportunity weight equal
  to 1/N and capture of -.02. They avoided A's losses and the costly trades in the
  no-signal control. They also ignored a signal that a simple feasible rule turns into +.46
  log wealth over buy-hold. Removing trading removed both the unnecessary and the
  useful kind.
* C was the only arm whose opportunity weight rose above 1/N (.85 in seed 0). It still
  lost money because it kept trading in calm periods. It did not reduce unnecessary
  trading in the no-signal control.
* H6 held in part: regularisation removed unnecessary trading (except C). A did not
  respond, so the task could not test whether C retains a response.

## Actor and critic diagnostics

| Arm | Actor Q loss | Weighted penalty (turnover / concentration) | Train saturation | Exploration L1 | Online order | Fixed order | Q1 range |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1.332 | 0 | 24.8% | .036 | 42.5% | 54.2% | .0205 |
| B | .257 | .0046 / 0 | 52.0% | .036 | 53.3% | 49.2% | .0073 |
| C | .279 | .0002 / 0 | 26.0% | .042 | 38.3% | 60.0% | .0114 |
| D | .267 | .0005 / 0 | 52.1% | .036 | 44.2% | 51.7% | .0064 |
| E | .222 | 0 / .000005 | 0.0% | .076 | 56.7% | 67.5% | .0054 |
| F | .254 | .0150 / .0099 | 11.1% | .067 | 54.2% | 43.3% | .0048 |

![Loss terms and snapshot gradients](actor.png)

E's weighted concentration term averaged about 5e-6, so the actor barely left the
penalty's minimum. On E's own replay states the Q gradient norm was 2e-4 or less at every
snapshot. The penalty gradient stayed at .6 to .9 times the Q gradient. The pre-training
diagnostics measured ratios near 190 on concentrated EXP-008 states. Those ratios describe
the pull on an actor that has already concentrated. In training, the penalty stops that
happening in the first place. The Q signal never grows large enough to move the actor.
With unscaled softmax, equal weights also give the largest exploration L1 (.076 against
.036), but this did not turn into learning. Ranking agreement varied between 38% and 68%
with Q1 ranges of .005 to .02 on four histories. That says little about critic quality.
[Gradients](gradients.csv), [rankings](rankings.csv), [training windows](training.csv).

## Hypotheses

| | Prediction | Outcome |
|---|---|---|
| H1 | Executed turnover A > C > D > B | A > C > D held. D (2.71) < B (2.82): 0.1x already saturates the effect |
| H2 | C or D keeps part of B's gain while passing safeguards | Not supported. C failed saturation and one seed's concentration. D failed both in 3/3 |
| H3 | E diversifies, risks static 1/N | Supported. Near-equal targets in every seed and all gates passed |
| H4 | F near-equal and near-static, passes gates without adaptive learning | Supported in every respect |
| H5 | 2x2 interaction | The turnover term adds nothing once P_C is active: (F-E) is about 0 vs (B-A) of +2.59 |
| H6 | A responds, B/E/F suppress, C retains | A did not respond. Regularisation removed unnecessary trading (except C). Retention untestable |

## Interpretation

Over this history and budget the actor objective has three regimes. With weak or no
penalty the critic's gradient drives frequent, costly reallocation (A, and C in two
seeds). A moderate or full turnover penalty anchors the actor to its queued target. That
eventually locks in whichever asset it drifted into (B, D, and C seed 0). A concentration
penalty at the EXP-008 scale pins the actor to 1/N, its initial behaviour (E, F). This
matches the literature's limiting cases rather than its calibrated middle. Hautsch and
Voigt's large-cost limit recovers the current or initial allocation. DeMiguel et al.'s
tight 2-norm bound recovers 1/N. Boyd et al. stress that only a back-tested band of
trading aversion helps. We fixed the levels in advance and searched no band. The
generated task suggests the binding constraint lies upstream of regularisation. The same
learner fails to exploit a strong, observable, persistent opportunity even without
penalties. This is consistent with EXP-005 to EXP-007, where critic action rankings were
unreliable.

Three seeds share one repeatedly used validation path. None of this establishes
behaviour on other markets, and the generated task is one stylised design with one
budget.

## Recommendation

Keep both coefficients at zero for subsequent work. Retain the implementation and these
negative findings. E and F are the only configurations eligible, under the protocol, for
a separate confirmation on new seeds. Any such confirmation should compare against the
matched untrained actor and equal rebalancing, not only A, because the effect to confirm
is a return to 1/N. Proceed to SAC and PPO as planned. Evaluate them against the same
benchmarks and on the generated task, which provides a cheap check of adaptive learning
before financial runs.

## Audit

* The EXP-008 archive, overlay and 144 private hashes were verified before the EXP-008
  commit (`e2607e2`). origin/main was unchanged at `f296f36`.
* With lambda_C = 0 the 600-step re-executions of A and B were bit-identical to their
  logs ([compatibility.csv](compatibility.csv)). 165 regression tests passed. The runner
  checked shared code against `e2607e2`, the pins, scale and broker settings, and the
  initial actor, critics and generator states of every new arm.
* The report audit covered all 18 training histories (update counts, final RNG streams,
  first 64 replay transitions, checkpoint configs, penalty bounds and sums) and all
  108 validations. A and B reproduced EXP-008 validation, probe and gradient records.
* A memory shortage stopped the first batch, after C and D had completed. Partial E, F
  and five generated-task folders were moved, unread, to ../CM52074-EXP008B-interrupted.
  The reruns reproduced their roughly 3,600 logged steps per run and the 1000/2000/3000
  snapshots byte for byte. Worker counts were lowered.
* [Checks](checks.txt), [compute](compute.csv), [paired effects](paired.csv),
  [summaries](summary.csv), [paired summaries](paired_summary.csv),
  [validation curves](validation.csv), [probe candidates](probe.csv).
