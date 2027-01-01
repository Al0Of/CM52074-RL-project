# Area 3: can reinforcement learning manage a portfolio?

Research by Ablaye Dia. Last updated 1 January 2027.
This page explains every experiment in simple words. Each one links to its full report.
The detailed plans are in [EXPERIMENTS.md](EXPERIMENTS.md).

**Status:** the work on algorithms is finished. The test period has not been used, because the
group has not yet agreed how the final test should be run.

## The short version

1. **No agent learned to trade real prices well.** Most lost over 80% of their money by trading
   too much.
2. **The few good results were not skill.** They came from holding one stock, or from staying
   at equal shares.
3. **The critic is the weak point.** This is the network that scores each choice. On real
   prices, its rankings were not reliable.
4. **The agents can learn.** SAC and TD3 both learned on made-up markets with a clear signal.
5. **The exact cause is still open.** Real prices may simply hold no pattern strong enough to
   pay for the trading costs. This was not tested.

## The setting

| Item | Choice |
|---|---|
| Stocks | IBM, INTC, JNJ, JPM, KO, MCD, MMM, MRK, MSFT, NKE, plus cash |
| Training | 2016 to 2021 (1,494 decisions) |
| Validation | 2022 to 2023 (489 decisions) |
| Costs | 1% gap between buying and selling price, plus a 0.02% fee |
| Rules | No borrowing, orders carried out at the next close, trades under 2% of wealth skipped |
| Reward | Daily change in wealth after costs (log return divided by 0.0157, limited to between -2 and +2) |
| Runs | Three seeds (0, 1, 2), except EXP-003 and EXP-004, which use one |

**How to read the scores.** Results are given as *log wealth*. Zero means no gain or loss.

| Benchmark | Log wealth | Roughly |
|---|---:|---:|
| Agent before any training (close to equal shares) | +0.089 | +9% |
| Equal shares, rebalanced | +0.088 | +9% |
| Equal shares, never touched | +0.079 | +8% |
| Random portfolios (average) | -2.35 | -90% |

## All experiments at a glance

| Experiment | Question | Answer |
|---|---|---|
| [001](#exp-001-turning-scores-into-a-portfolio) | Is the portfolio calculated correctly? | No. One fault found, and fixed in our agents |
| [002](#exp-002-adding-noise-to-a-portfolio) | How should TD3 add noise to a portfolio? | Two methods, each with a weakness |
| [003](#exp-003-first-test-on-real-prices) | Do the agents make money? | No. They lost 93% to 99% |
| [004](#exp-004-are-costs-the-only-problem) | Are costs the only problem? | Not shown. The critic is weak too |
| [005](#exp-005-showing-the-agent-what-it-holds) | Does seeing its real holdings help? | Not consistently |
| [006](#exp-006-does-the-delay-hide-the-effect-of-a-choice) | Does the order delay hide the signal? | Yes, but fixing it was not enough |
| [007](#exp-007-which-parts-of-td3-help-main-study) | Which parts of TD3 help? | None beat equal shares |
| [008](#exp-008-a-penalty-for-trading) | Does a penalty for trading help? | It cut losses, but the agents froze |
| [008B](#exp-008b-a-penalty-for-putting-everything-in-one-stock) | What if we also punish concentration? | The agents just stayed at equal shares |
| [009](#exp-009-sac-and-made-up-markets) | Can SAC learn? | Yes on made-up markets, no on real prices |
| [009B](#exp-009b-training-four-times-longer) | Does longer training help? | No real skill appeared |
| [010](#exp-010-ppo) | Can PPO learn? | No, it moved too slowly |
| [010B](#exp-010b-why-was-ppo-slow) | Why was PPO slow? | Mostly too little exploration |
| [011](#exp-011-checking-a-new-way-to-explore) | Does a new exploration method reach more portfolios? | Yes, but the check favours it. Learning not tested |

---

## EXP-001: turning scores into a portfolio

**Problem.** The network gives each stock a score, and the scores become portfolio shares. The
shared code scaled scores using a whole group of days at once, so the choice for one day
depended on other, unrelated days.

**What I did.** I compared three ways to turn scores into shares.

**Result.** The fault was confirmed. Treating each day on its own removes it.

**Lesson.** All later agents use a simple *softmax* for each day. Its weakness is that it can
get stuck on one stock, which mattered later.

[Record](EXPERIMENTS.md#exp-001--actor-score-transformation-and-batch-independence) ·
[results](results/EXP-001/results.json) · commit `c1f5ba5`

## EXP-002: adding noise to a portfolio

**Problem.** TD3 adds small random changes to portfolios while learning. After that, the shares
may no longer add up to 100%.

**What I did.** I compared two fixes: adding noise to the scores (*logit*), or adding noise to
the shares and then correcting them (*projection*).

**Result.** Logit noise stops working when the agent is stuck on one stock. Projection keeps
working, but is biased when a share is close to zero.

**Lesson.** Neither is clearly better, so both were tested in training.

[Record](EXPERIMENTS.md#exp-002--target-policy-smoothing-on-the-simplex) ·
[results](results/EXP-002/results.json) · commit `88ff537`

## EXP-003: first test on real prices

**Problem.** Can DDPG or TD3 make money after costs?

**What I did.** I trained four agents for 5,000 steps each, with one seed.

**Result.** Final returns were -98.6%, -95.9%, -98.0% and -93.5%. All 20 saved versions did
worse than the untrained agent.

**Lesson.** The agents trade far too much, and costs eat the money.

[Report](results/EXP-003/README.md) · figures: [wealth](results/EXP-003/wealth.png),
[learning](results/EXP-003/learning.png), [behaviour](results/EXP-003/behaviour.png) ·
commit `5b80c3f`

## EXP-004: are costs the only problem?

**Problem.** Were the losses only due to costs, or was the learning itself failing?

**What I did.** I replayed the same trained agents with different trading costs, without
training them again. I also checked whether the critic could tell good choices from bad ones.

**Result.**
- With no buying and selling gap, two agents roughly matched equal shares and two still lost.
- The critic gave almost the same score to very different portfolios. Its scores were spread
  21 to 72 times too narrowly.
- The agent could not see what it really held, so it could not work out its costs.

**Lesson.** Costs are the main way money is lost, but they are not proven to be the only cause.

[Report](results/EXP-004/README.md) · figure: [diagnostics](results/EXP-004/diagnostics.png) ·
commit `21afb31`

## EXP-005: showing the agent what it holds

**Problem.** Would the agent trade more carefully if it could see its real holdings?

**What I did.** I added the real holdings to what the agent sees. In a side test (EXP-005A), I
taught the critic about costs directly, using the correct answers.

**Result.**
- Seeing holdings gave no consistent improvement.
- When taught directly, the critic ranked portfolios by cost correctly 94% to 96% of the time.

**Lesson.** The network is able to understand costs. It fails to learn them by trial and error.

[EXP-005 report](results/EXP-005/README.md), [EXP-005A report](results/EXP-005A/README.md) ·
figures: [financial](results/EXP-005/financial.png), [critic](results/EXP-005/critic.png),
[capacity](results/EXP-005A/capacity.png) · commit `71b2c5e`

## EXP-006: does the delay hide the effect of a choice?

**Problem.** Orders are carried out one day late, so a choice changes the *second* reward and
not the first. The usual learning rule looks only one reward ahead.

**What I did.** I trained the critic again with rules that look two rewards ahead.

**Result.** Looking further ahead brought the missing signal back. But the critic still ranked
new choices correctly only 42% to 44% of the time, where guessing gives about 50%.

**Lesson.** The delay is real, but fixing it alone is not enough.

[Report](results/EXP-006/README.md) · figures: [targets](results/EXP-006/targets.png),
[coverage](results/EXP-006/coverage.png) · commit `1aa2c29`

## EXP-007: which parts of TD3 help? (main study)

**Problem.** TD3 adds three ideas to DDPG: two critics, slower updates and noise smoothing.
Which ones help here?

**What I did.** I compared seven versions, from plain DDPG to full TD3. That made 21 runs and
105 saved versions.

**Result.**

| Version | Log wealth | Roughly |
|---|---:|---:|
| DDPG | -2.48 | -92% |
| TD3, logit noise | -2.61 | -93% |
| TD3, projection noise | -3.79 | -98% |
| Equal shares | +0.088 | +9% |

No saved version reached equal shares. Logit noise beat projection noise in every seed.

**Lesson.** TD3's ideas changed how stable training was, but did not create trading skill.

[Report](results/EXP-007/README.md) · figures: [learning](results/EXP-007/learning.png),
[ablation](results/EXP-007/ablation.png), [stability](results/EXP-007/stability.png) ·
commit `4b7bec7`

## EXP-008: a penalty for trading

**Problem.** The agents trade too much. What if trading is punished during learning?

**What I did.** I added one fixed penalty to DDPG and TD3, with three seeds each.

**Result.** Trading fell by 99.5% and losses became small (-0.11 for DDPG, -0.02 for TD3). But
five of six runs put almost everything in one stock and kept it there for 336 to 408 days.

**Lesson.** The penalty froze the agents. It did not teach them when to trade.

[Report](results/EXP-008/README.md) · figures: [wealth](results/EXP-008/wealth.png),
[concentration](results/EXP-008/concentration.png), [paired](results/EXP-008/paired.png) ·
commit `e2607e2`

## EXP-008B: a penalty for putting everything in one stock

**Problem.** Can we stop over-trading without freezing on one stock?

**What I did.** I tested six mixes of two penalties, and a made-up market with known
opportunities.

**Result.** The agents with the concentration penalty passed the checks (+0.084 and +0.088),
but only by staying close to equal shares. None learned to react in the made-up market.

**Lesson.** Penalties swap one bad habit for another. Passing a check is not the same as learning.

[Report](results/EXP-008B/README.md) · figures: [trade-off](results/EXP-008B/tradeoff.png),
[concentration](results/EXP-008B/concentration.png), [made-up market](results/EXP-008B/synthetic.png) ·
commit `78138d9`

## EXP-009: SAC and made-up markets

**Problem.** Is the code able to learn at all? And does an agent with built-in randomness do
better?

**What I did.** I built SAC for portfolios. I also made four practice markets, from easy
(level 1) to hard (level 4), where the good strategy is known.

**Result.**

| Steps | SAC | TD3 |
|---|---|---|
| 5,000 | Solved no level | Solved level 2 |
| 20,000 | Solved levels 1, 2 and 3 in all three runs | Solved levels 1 and 2 in all runs, level 3 in two of three |

Level 4 was tried only with 5,000 steps, and was not solved. On real prices with 5,000 steps,
SAC lost about as much as TD3 (-2.61), although it spread its money better.

**Lesson.** The agents can learn, but they need more steps and a clear signal. Level 3 has costs
and delays like the real setting, but it is a separate, simpler simulator.

[Report](results/EXP-009/README.md) · figures: [levels at 5,000](results/EXP-009/levels_5000.png),
[levels at 20,000](results/EXP-009/levels_20000.png), [financial learning](results/EXP-009/financial_learning.png) ·
commit `167d87b`

## EXP-009B: training four times longer

**Problem.** SAC needed 20,000 steps on made-up markets. Was 5,000 too few for real prices?

**What I did.** I trained DDPG, TD3 and SAC for 20,000 steps on real prices.

**Result.**

| Agent | Log wealth | Roughly |
|---|---:|---:|
| SAC | -2.50 | -92% |
| DDPG | -1.63 | -80% |
| TD3 (logit) | +0.12 | +13% |

TD3's gain is not skill. Each run held one stock, and a different one each time. The critics
still ranked choices no better than guessing, on average.

**Lesson.** Longer training alone did not help. It repeats the same 1,494 days about 13 times
and adds no new market information.

[Report](results/EXP-009B/README.md) · figures: [learning curves](results/EXP-009B/learning_curves.png),
[training and validation gap](results/EXP-009B/train_validation_gap.png),
[critic](results/EXP-009B/critic_diagnostics.png), [hard made-up market](results/EXP-009B/l4sf.png) ·
commit `f95afa0`

## EXP-010: PPO

**Problem.** The earlier agents all depend on a critic that ranks choices badly. PPO does not
use the critic in that way. Does it do better?

**What I did.** I built PPO and tested it on the made-up markets first.

**Result.** PPO solved no level. Its reaction to the signal was about 0.004, when 0.15 was needed
to pass. An easy check showed that it learns in the right direction, but far too slowly. By the
rules set in advance, it was not run on real prices.

**Lesson.** Avoiding the critic was not enough. PPO also made far fewer updates: 1,600, against
9,968 for TD3 and 19,937 for SAC.

[Report](results/EXP-010/README.md) · figures: [levels](results/EXP-010/levels.png),
[PPO details](results/EXP-010/levels_ppo_diagnostics.png), [easy check](results/EXP-010/known_answer.png) ·
commit `a479b81`

## EXP-010B: why was PPO slow?

**Problem.** Was PPO slow because it explored too little, or because its updates were limited too
strongly?

**What I did.** I tested both ideas on the easiest level, with three seeds.

**Result.** More exploration helped in all six comparisons, but the best reaction was only 0.08,
still below 0.15. Allowing updates ten times larger made the real steps only 1.2 to 1.3 times
larger, and did not help.

**Lesson.** Too little exploration was the bigger problem, but fixing it was not enough. Work on
PPO stopped here.

[Report](results/EXP-010B/README.md) ·
figure: [learning](results/EXP-010B/l1_learning_and_mechanics.png) · commit `3f7b43c`

## EXP-011: checking a new way to explore

**Problem.** Chris added a new way to explore: sometimes replace the agent's choice with a fully
random portfolio. Does it try more kinds of portfolio?

**What I did.** I compared it with the usual small random changes. I used a map that groups
portfolios into 100 cells and counted how many cells each method reached. I also checked the code.

**Result.**
- The new method reached all 100 cells. The usual method reached 22 to 24.
- **This was almost certain to happen.** The map was built from the same kind of random
  portfolios that the new method uses, so the comparison favours it.
- The code check found two mismatches between the notebook and the agent settings.

**Lesson.** The new method makes bigger and more varied changes. Whether this helps learning is
unknown: only short code checks were run, and none of the 12 planned training runs was started.

[Report](results/EXP-011/README.md) · [note for Chris](results/EXP-011/CHRIS.md) ·
figure: [report figure](results/EXP-011/report.png) · commit `d049c98`

---

## Qualifications and open limitations

**Limits of the study**
- **One market history.** The validation period was used many times, and three seeds are few.
- **No final test.** The test period has never been opened.
- **Can prices be predicted at all?** This was never tested. It could explain the failures as
  well as any fault in the algorithms.
- **The practice markets are simpler than real ones.** In levels 1 and 2, the "no signal" version
  still gives a small hint through past returns.
- **Different algorithms differ in many ways at once.** Comparing PPO with SAC does not show
  which difference matters.
- **Same steps, different amounts of learning.** SAC makes about twice as many actor updates as
  TD3, and far more than PPO.

**Claims to avoid**

| Do not say | Say instead |
|---|---|
| "No agent beat random" | On average they were close to random at 5,000 steps, but some runs did better: 3 of 21 in EXP-007, and 2 of 3 DDPG runs and 1 of 3 SAC runs at 20,000 steps |
| "The critic was never better than chance" | It gave no consistent or reliable ranking. One early test reached 61% to 66% |
| "Costs caused the failure" | Costs were the main way money was lost, but not proven to be the only cause |
| "These fixes do not matter" | Each fix was not enough on its own. None is ruled out |
| "PPO failed only because of exploration" | More exploration helped, but that change also affected other parts of PPO |
