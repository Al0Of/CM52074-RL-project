# Exploratory TD3 development probes (synthetic, not financial)

**Status: exploratory results.** Not a pre-registered experiment, not part of the test suite and not evidence for ranking the variants. Kept separately from the committed TD3 implementation.

These are exploratory learning runs made while implementing twin critics, delayed updates and target smoothing in `scripts/TD3.py`. They were used to design the multi-step learning test and to choose the episode budgets in `tests/test_td3_learning.py`. They are kept because the failures are informative. They are not a pre-registered experiment.

## Provenance

- **Code:** the working-tree TD3 implementation under review, built on top of commit `3bd2383`. It was uncommitted when the probes ran.
- **Environment:** Python 3.12.10 and PyTorch 2.10.0+cpu (see `tests/requirements-lock.txt`), on CPU with one thread, Windows 11.
- **How the outputs were recorded:** the scripts printed to the console and saved nothing. The files in `outputs/` are verbatim copies of those console lines.
- **Scripts:** the files in `scripts/` are as run, except as noted below.
  - `regime_switch_probe.py` is the first version of a probe script that was later edited in place to become `delayed_probe_gamma.py`. It was rebuilt by reversing exactly those edits: the environment class, the logged `turnover` field, and 60 episodes instead of 40.
  - `regime_switch_env.py` holds the `RegimeSwitchEnv` class exactly as it stood in `tests/synthetic_envs.py`, where it was later removed. Only the module header and the import were added.
  - The two regime scripts import `RegimeSwitchEnv` from `tests.synthetic_envs`. To rerun them, import it from `regime_switch_env.py` instead.
- **Running a script:** from the repository root, run `python <script> <repo root> [arguments]`, using the arguments shown in each section below.

## Settings

All runs used the defaults below unless the label says otherwise:
- γ 0.99, τ 0.005, learning rates 1e-4 / 1e-3, batch 64, inverse temperature 1;
- exploration noise 0.5 on the scores;
- 3 assets, 50-step episodes;
- the training environment seeded with the agent seed;
- deterministic evaluation on episode seeds 100, 101 and 102.

TD3 uses the provisional smoothing settings in `scripts/TD3.py`: σ 0.2 and clip 0.5 for logit; σ 0.025 and clip 0.0625 for projection. Each curve shows the evaluation reward per step after every 10 training episodes.

## 1. First multi-step task: regime switching with costs (rejected)

`RegimeSwitchEnv`: the winning asset stays the same for 10 steps, and trading costs 2 × turnover. The design assumed that following the winner pays off only over several steps, so a myopic agent (γ = 0) should not follow it.

- `outputs/1_regime_switch_baselines.txt` (`regime_switch_baselines.py`): fixed policies. Following the winner earns 0.635; buying once and holding earns 0.057; equal weights earn −0.040.
- `outputs/2_regime_switch_probe.txt` (`regime_switch_probe.py "<names>"`): each column is reward / turnover.
  - **The myopic control (`ddpg g0`) also learned to follow the winner (+0.64), so the task did not test multi-step credit assignment, and it was rejected.**
  - A plausible explanation, which was not tested: the single rule "hold the signalled winner" is optimal in 90 % of states and earns more on average than buying and holding, so a function approximator with no foresight converges to it too.

## 2. Delayed-execution task (adopted)

`DelayedExecutionEnv` in `tests/synthetic_envs.py`: the action submitted at step k is held during step k + 1, as with tradingenv's `steps_delay=1`. A myopic agent therefore gets no learning signal. The optimum is 0.975 per step.

- `outputs/3_delayed_probe_gamma.txt` (`delayed_probe_gamma.py "<names>"`, 40 episodes, seed 0): each column is reward / weight held on the winner.
  - The γ = 0 control stayed at 0.00, as intended.
  - TD3-logit with γ 0.9 passed through **−0.49 at episode 30**: all weight on a losing asset.
  - TD3-projection with γ 0.9 had not converged by episode 40 (+0.08).
- `outputs/4_variant_probe_seed0.txt` and `outputs/5_variant_probe_seeds1_2.txt` (`variant_probe.py <task> <variant> <episodes> [seed]`, default γ 0.99): the bandit ran 40 episodes on seed 0 only; the delayed task ran 80 episodes on seeds 0–2.

Episodes needed to reach 90 % of the optimum on the delayed task (first evaluation ≥ 0.88):

| Variant | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| DDPG | 20 | 20 | 20 |
| Twin-critic DDPG | 20 | 50 | 20 |
| TD3, logit | 80 | 30 | 50 |
| TD3, projection | 50 | 60 | 30 |

**Temporary TD3-logit failures:** in seeds 0 and 2, TD3-logit sat at −0.48 to −0.49 for 10–20 episodes before recovering. That value means the policy put essentially all its weight on a losing asset. The cause has not been investigated. The update counts were correct in every run (actor and target updates = ⌊critic updates / 2⌋ for TD3).

## Interpretation and limits

- Three seeds on one easy synthetic task cannot rank the variants.
- On this task TD3 learned more slowly than DDPG in every seed. With delay 2 the actor is updated half as often, and the twin-critic minimum makes value estimates more cautious; either could explain it, but neither was tested.
- Budgets in `tests/test_td3_learning.py`: 80 episodes on the delayed task for every variant, which every variant met on seeds 0–2. On the bandit, 30 episodes for twin-critic DDPG and both TD3 variants, chosen from **seed 0 only**: no other bandit seed was probed for them. In that run, evaluated every 10 episodes, every variant scored at least 0.99 (two decimals) at episode 20; the extra 10 episodes are a margin, not a measured requirement. The DDPG bandit test keeps its earlier 20-episode budget (VAL-001), so the bandit budgets are not uniform across variants.
- None of this says anything about financial performance.
