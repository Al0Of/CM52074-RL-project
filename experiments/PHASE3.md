# Phase 3 synthetic experiments

Run from the repository root with Python, NumPy and PyTorch. The example reuses
`tests.synthetic_envs.DelayedExecutionEnv`. Keep the tests package available.
No market data or external services are needed.

## Evaluate a supplied checkpoint

With the inference file in the current directory, run

```sh
python -m experiments.synthetic evaluate --path demo.pt --seed 100 --length 50
python -m experiments.synthetic evaluate --path demo.pt --policy untrained
python -m experiments.synthetic evaluate --policy equal
python -m experiments.synthetic evaluate --policy hold
python -m experiments.synthetic evaluate --policy random
```

Output is JSON Lines. The Python function
`evaluate(path, policy, seed=100, length=50, noise=0.1, policy_seed=0)`
also exposes observation noise and the independent random allocation seed.
The untrained comparator recreates the initial actor from the saved training seed.
The random policy draws a fresh uniform-simplex allocation per step.

Every scenario starts with 100 units in cash, one step of execution delay and
zero fees. A row reports the submitted target and the risky weights executed
for that period. The last target remains pending. Buy-and-hold submits equal
weights once, then a null target leaves the previous holdings to drift.
Value compounds the executed weights' returns directly. Each episode resets
wealth. These conventions apply only to this fixture.

For other environments, load `experiments.checkpoints.Policy(path)` and call
`policy(pending, raw_observation)`. Match the saved asset and feature order
in `policy.data` before calling. Each window row is asset-major with contiguous
features per asset. The policy subtracts the saved feature means and divides
by the saved effective scales. The synthetic example uses fixed divisors.
Future adapters should supply training-only preprocessing, ordered labels,
dataset SHA-256 and split metadata, and read actual value and holdings from
the environment. The synthetic hash chains the previous digest (initially
SHA-256 of empty bytes), raw reset window, then each winner index and return
pair as little-endian float64 followed by the raw next window.

## Generate an example and resume

```sh
python -m experiments.synthetic train --variant logit --path demo.pt --every 1
python -m experiments.synthetic resume --path demo.pt.full
python -m experiments.synthetic profile
python -m pytest -p no:cacheprovider -q
```

Choose a fresh output name. Training writes an inference file and a
`.full` snapshot. Resume adds one episode and writes a new pair with
`.continued` appended to the input name. Variants are `ddpg`, `twin`, `logit`
and `projection`. In a GPU Colab runtime run
`!python -m experiments.synthetic gpu` from the repository root to exercise
CUDA action selection, replay sampling, target smoothing and both optimisers.

Use trusted snapshots from this code revision. Both formats use tensor and
plain Python state with restricted loading. The factory records the shared
attention model constructor arguments. Full resume restores global Python,
NumPy and Torch RNGs as well as both private noise streams. Use the same
device, versions, deterministic settings and thread count. The training
adapter recreates each episode from first seed plus completed episodes.
There is no mid-episode environment snapshot. Use a separate process for
concurrent evaluation since actor construction briefly forks CPU RNG state.

## Reading the measurements

Positive logging intervals sample interactions and always include episode
ends. Zero disables logging. Losses and gradients are only available on
updates. Gradient norms are Euclidean across parameters. The score range and
0.99 maximum-weight saturation threshold use the noise-free acting scores.
Critic means and mean absolute disagreement use the sampled replay actions.
Smoothing is mean L1 distance between the target critic's actual input action
and the unsmoothed allocation. Entropy (natural log) and concentration
(sum of squared weights) use executed risky positions, excluding cash.

The one-thread CPU profile uses 3 assets, 5 features, a 7-step window,
batch 16, 20 warm-up interactions and 100 measured steps per variant.
Interaction includes acting, stepping and storing. Update includes replay
sampling and any scheduled actor and target updates. Memory is the payload
of model states, gradients, optimiser tensors and replay arrays plus two
8-byte scalars per transition. It excludes Python overhead, temporary
activations and allocator caches. Repeat on idle target hardware before
making compute-budget decisions.

## Local GPU validation after merging f296f36

The review ZIP's `review/colab_check.py` ran twice on an RTX 3050 Ti Laptop
GPU with PyTorch 2.10.0+cu128 and NumPy 2.5.5. The synthetic check used
10 assets, 5 features, window 7, two attention layers and batch size 64.
Each run timed 64 interactions after 80 warm-up steps and checked 16
held-out allocations after loading the checkpoint into an independent CPU actor.

| Variant | Steps/s, first run | Steps/s, second run | Critic / actor / target updates |
|---|---:|---:|---:|
| Corrected DDPG | 29.81 | 27.78 | 81 / 81 / 81 |
| Twin DDPG | 20.70 | 20.96 | 81 / 81 / 81 |
| TD3 logit | 24.64 | 24.75 | 81 / 40 / 40 |
| TD3 projection | 23.48 | 24.46 | 81 / 40 / 40 |

Maximum absolute CPU/GPU allocation difference was 2.24e-8 or less.
Repeated CPU actions matched exactly. These are short local measurements.
GPU training resumption and Colab hardware were outside this check.

## Env2 integration pending group agreement

Use `experiments.env2_adapter.preprocessing(market)` on the built shared
environment. Include its fields with dataset hash and split metadata when
saving. The actual asset-major feature order in the offline check was
Close, High, Low, Open, Volume. Bind a loaded policy via
`bind_policy(policy, market)` to check order and statistics before inference.
Pass Env2 observations directly. Env2 has already applied the training
statistics, and TradingEnvXY clips the window. The existing raw-input policy
call rejects marked Env2 snapshots. A mismatch fails rather than refitting.

Both gaps use the effective logits (inverse temperature times the actor
scores) before exploration. Within each state, `score_gap` is the range and
`top_two_gap` is the largest minus the second largest, or null for one asset.
Single-state calls log scalars. Batches keep separate values per state.
After each
successful step, `broker_row(env, submitted, info)` records the current target,
post-execution weights, end-of-step holdings and units, cash weight, broker
wealth and reported trade charges. Avoid subtracting costs again from wealth.
`verify_buy_and_hold(rows)` checks one delayed entry and unchanged units with
no further trades or costs. Audit the entire episode. Repeating equal targets
can trigger rebalancing after drift. A guaranteed no-trade instruction still
requires agreement on the shared execution interface.
