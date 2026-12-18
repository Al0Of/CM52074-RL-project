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
