# EXP-010 methods

**What was executed.** Sections 1, 2 and 6 were run. PPO learned neither L1 nor L2, so the
protocol stopped the historical runs (section 3) and the probe (section 4). Their code is kept
as written and smoke-tested, but no outcome exists. Section 6 was added after the gates failed.

## 1. PPO with a Dirichlet policy (`scripts/PPO.py`)

**Policy.** π_θ(a|s) = Dirichlet(κ·m_θ(s)) on the simplex of the N risky assets. Cash is
not an action dimension; targets are fully invested, as for every agent in this project.
- m_θ(s) = (1 − .001)·softmax(scores_θ(s)) + .001/N. The scores come from the
  holdings-aware attention actor.
- κ = exp(log κ_min + (log κ_max − log κ_min)·sigmoid(ρ)) is a single learnable parameter.
  It starts at 999 (N = 10) or 399 (N = 4), with bounds [N, 10⁵].

**Value function.** V_φ(s) = Q-architecture critic evaluated at a zero action. A separate
network with its own Adam optimiser. Its action input column receives zero input and
therefore zero gradient.

**Initialisation.** Python, NumPy and PyTorch are seeded. The base actor is built first,
consuming the same draws as the TD3 and SAC actors. The value network is built next,
consuming the same draws as SAC's first critic. The Dirichlet wrapper draws nothing. Tests
check that both networks equal SAC's, and that PPO's first sampled action equals SAC's for
the same seed (same interaction stream, seed + 1,000,003).

**Acting.**
- An action is one Dirichlet draw from the interaction generator, clamped away from exact
  zero, renormalised and cast to float32.
- Its log density is computed on exactly that float32 vector, and that vector is what the
  broker receives.
- The executed holdings differ from the target (one-step queue, 2% threshold, costs). They
  enter the next state but never the probability ratio.

**Rollout.** Each interaction stores the state, the submitted target, its log density, the
reward, the next state and an end flag. All stored arrays are read-only copies. The rollout
holds exactly 500 interactions. It is used by one update and then cleared; adding to a full
rollout raises an error.

**Advantages.** After a rollout, V is evaluated on all stored states. The value after step
t, V(s'_t), is:
- the next stored state's value, inside an episode;
- the stored next state's value, after an episode end (a data end, which is a time limit,
  so it bootstraps) and after the last step of the rollout.

Then:

    δ_t = r_t + γ (1 − terminal_t) V(s'_t) − V(s_t)
    A_t = δ_t + γ λ (1 − end_t) A_{t+1},  A_500 = 0
    value target_t = A_t + V(s_t)

Genuine terminals never occur in this project. They would not bootstrap, and they must also
end the episode.

**Update.** For each of 4 epochs, the 500 indices are permuted with the update generator
and split into 10 minibatches of 50. For each minibatch:
1. Compute log π_θ(a|s) for the stored targets and the ratio exp(log π_θ − log π_old). Both
   the stored log π_old and the stored targets are constants.
2. Normalise the advantages within the minibatch.
3. Actor loss = −mean min(r·A, clip(r, .8, 1.2)·A) − 0·entropy. Backpropagate, clip the
   gradient norm at .5, take an Adam step (lr 3e-4).
4. Value loss = mean (V_φ(s) − target)². Backpropagate, clip the gradient norm at .5, take an
   Adam step (lr 1e-3).

The two losses share no parameters.

**Diagnostics** (per update, `updates.csv` / `updates.jsonl`):
- Ratio statistics over all minibatches; the maximum |r − 1| before any step.
- Approximate KL: mean of (r − 1) − log r, for all, first and last epoch. Clip fraction
  |r − 1| > .2, for all, first and last epoch.
- On the full rollout after the update: final KL, clip fraction and ratio 5–95% range.
- Mean analytic entropy and κ.
- Advantage mean, standard deviation and 5/50/95% quantiles (before normalisation).
- Value mean and squared error against the targets before and after the update; explained
  variance 1 − Var(target − V)/Var(target).
- Mean pre-clipping gradient norms and the share of minibatches clipped.

## 2. Generated levels (`experiments/levels010.py`)

**Tasks and paths.** L1–L3 come unchanged from `levels009` and L4SF from `levels009b`.
- Training path for episode e of seed s: generator seed 1000·s + e, 1000 steps.
- Evaluation: 10 paths of 500 steps with fixed seeds (L1/L2: 21,000+j; L3: 23,000+j;
  L4SF: 10,000+j).
- Both tasks: signal, and indicator-ablated (independent regime path for the indicator).

**Budget.** Continuous training to 20,000 interactions (40 updates). The actor after update
10 is the 5,000 checkpoint.

**Evaluation.** Deterministic (Dirichlet mean) and stochastic (one draw per close,
generator 7,000,000 + 1000·seed + path) for the untrained, 5,000 and 20,000 actors. The
summary metrics are `levels009.summarise`.

**Gates (unchanged EXP-009 definitions).**
- U = log wealth − untrained actor.
- S = log wealth − best static benchmark (equal rebalancing, buy-and-hold, random).
- R = weight on the opportunity asset during established opportunities minus its weight in
  established calm.
- Rc = R of the ablated control.
- Capture = S / (reference − best static).
- A seed passes when U > 0, S > 0, R >= .15, R − Rc >= .10 and capture >= .25. A level is
  learned when at least 2 seeds pass and the mean U and S are positive, in either evaluation
  mode.

The report recomputes the TD3-logit and SAC decisions from their archived evaluations
(EXP-009, EXP-009B) through the same code and asserts that they equal the published
decisions.

**Advantage usefulness** (`advantage_usefulness.csv`).
- The executing step is the step at which a target is executed: t for L1, t + 1 for the
  delayed levels, within the same episode.
- For each interaction whose executing step is in an opportunity regime k, excess_t =
  w_t[k] − 1/4.
- Reported: the Pearson correlation of excess_t with the GAE advantage A_t over all 20,000
  interactions and over the last 5,000; the mean advantage of the top and bottom quintile
  of excess; the mean excess in the first and last 5,000 interactions.
- The correlation is partly mechanical, because A_t contains the reward earned by the
  target. It shows whether advantages credit useful targets, not that they cause learning.

## 3. Historical runs (`experiments/exp010.py`)

**Training.** The environment loop is identical to `sac009.train`:
- `prior.prepared("train")`, reset, `install(env, reserve=False, hold=False)`,
  `broker_holdings`, `account(...)`;
- one row per interaction in `steps.jsonl`, written after each update, with the advantage,
  value and value target;
- update diagnostics in `updates.jsonl`.

The data end at decision 1,494 is a time limit. The episode ends inside the rollout, its
final next state is bootstrapped, and the next episode starts from cash in the same rollout.
Snapshots are saved after every update. 20,000 interactions are 13 full passes plus 578
decisions.

**Evaluation.** `financial.run` validation with `PPOPolicy` bound through
`env2_adapter.bind_policy`, as for SAC:
- validation (503 sessions, 489 actionable closes) at the 12 EXP-009B checkpoints;
- deterministic mean and seeded draws (8,000,000 + 1000·seed + step);
- training-period runs at 0, 5000, 10000 and 20000.

Each evaluation checks that the checkpoint's data hash, split, environment and reward
settings equal the prepared data. Benchmarks (equal rebalancing, genuine buy-and-hold,
random seeds 0–2, both periods) are recomputed and asserted equal to EXP-009B's.

**Metrics.** `report009b.metrics`, unchanged, plus:
- `executed_equal_distance`: mean half-L1 distance of executed weights from 1/N over
  invested closes;
- `dominant_share`: the share of invested closes whose largest executed position is the
  most frequent largest asset. This is the protocol's "dominant asset held". It counts the
  largest position whatever its size, so a diversified but tilted portfolio can score high.
  The report states which case applies.

**Safeguards (EXP-008 definitions).**
- *Concentration:* per seed, under 80% of invested closes at effective count <= 1.25, and
  no run of 60 or more such closes.
- *Saturation:* mean rise in the share of targets with largest weight >= .99, relative to
  the untrained actor, no more than .05; no seed above .15.

## 4. Probe (`experiments/probe010.py`)

The 16 dates (`critic005.DATES`) on the common random-policy validation history give
identical states for every algorithm.
- For the candidates repeat, equal, concentrated and replace, the fixed-continuation
  return (the candidate resubmitted for 20 closes, discounted reward) does not depend on the
  policy. The probe asserts that it equals EXP-009B's `critic_probe.csv` values.
- Preference of a policy for a candidate = −½‖m(s) − a‖₁.
- `preference_rank` and `change_rank` are pairwise sign agreements (`critic007.rank`) of
  preferences, and of preference changes since the untrained actor, with the fixed returns
  over the 6 pairs.
- PPO's V(s) is compared by Spearman correlation across dates with the realised 20-close
  return of its own deterministic policy. This is descriptive only, because V is an
  untruncated, stochastic-policy value.

## 5. Concurrency and environment

At most two training workers at once. CPU only, one thread per process, with the pinned
`tests/requirements-lock.txt`. Private outputs are in `../CM52074-EXP010`.

## 6. Known-answer diagnostic (`experiments/check010.py`, added after the gates)

This checks the implementation, and was added once both mandatory gates had failed. It is not
part of the hashed protocol.
- **Agent.** The unchanged agent and EXP-010 settings act on Level 1 signal episodes (training
  paths seed 1000·s + e).
- **Reward.** Each market reward is replaced by r_t = c·(w_t[k] − 1/4) when the executed return
  comes from an opportunity in asset k, and 0 in calm. The best action is therefore known:
  move weight onto the indicated asset.
- **Scales.**
  - c = .62 matches the real L1 signal: the opportunity adds about .155 reward per step at
    equal weights, about .62 per unit of weight.
  - c = 10 is 16 times that.
  - c = 0 is a no-reward control.
- **Measurement.** Every 2,500 interactions, the mean deterministic weight on the opportunity
  asset minus 1/4, over five fixed L1 evaluation paths (seeds 10,000–10,004 of the same seed's
  generator). Seeds 0–2.
- **Advantage normalisation.** Advantages are standardised per minibatch, so for any c > 0 the
  policy loss is unchanged by the reward scale (exactly, if V also scales). Equal progress at
  c = .62 and c = 10 is therefore expected. It does not show that signal size is irrelevant in
  noisy markets.
