# EXP-009 methods

The protocol, hypotheses and criteria were fixed in `experiments/EXPERIMENTS.md` ("EXP-009 |
Phase 10B protocol fixed before training") before any SAC training. Its hash, and the hashes
of the five files written before training, are in `protocol.sha256`.

## Dirichlet actor (`scripts/dirichlet.py`)

- Policy: Dirichlet(alpha) with alpha = kappa · m.
- Mean: m = (1 − .001) · softmax(scores) + .001/N. The scores come from the unchanged
  holdings-aware attention actor (`scripts/holdings.py`, which subclasses
  `ModelsAttention.Actor`).
- Total concentration: one learnable scalar, log kappa = log kappa_min +
  (log kappa_max − log kappa_min) · sigmoid(raw), initialised without random draws.
- Interface: distribution parameters (`parameters_of`), reparameterised samples with log
  densities (`sample`), `log_prob`, analytic `entropy` and the deterministic `mean`. PPO can
  reuse these for likelihood ratios and entropy bonuses.
- Sampling: `torch._sample_dirichlet` with a caller-supplied generator. The backward pass is
  PyTorch's own implicit Dirichlet gradient (`_Dirichlet_backward`). Samples are clamped at
  the smallest positive float32, so log densities stay finite at the boundary.
- Seeding: with the same seed, the base actor and both critics are bit-identical to
  TD3-logit's (`sac009.verify`). The initial mean matches TD3's initial clean action to
  within 5e-7 for N = 10.

## SAC (`scripts/SAC.py`)

The algorithm is that of Haarnoja et al. (2018b, Algorithm 1). Details are in the module
docstring and in `tests/test_exp009.py`.

- Random streams: interaction, update and target generators (seed + k · 1,000,003), plus
  per-path evaluation generators. Replay sampling uses Python's random module, as in TD3.
- Update schedule: one critic update, one actor update, one temperature update and one
  Polyak update per interaction, starting once the buffer holds a batch.
- Episode ends are time-limit truncations, stored with terminal = 0.

## Calibration (`experiments/calib009.py`)

Calibration used analytical entropies and Monte Carlo displacement only: 20,000 draws for
each setting, against TD3's Gaussian score noise at SD .1. The initial temperature is the
execution cost per nat of entropy between kappa_init and 10 · kappa_init. That cost was
simulated with i.i.d. draws around the uniform mean, the 2% threshold, half the 1% spread
plus 2 bp, and the reward scale. Values are in `calibration*.csv` and the protocol.

## Progressive benchmark (`experiments/levels009.py`)

The level definitions, timing conventions and brokers are in the module docstring.

- Fixed benchmarks: equal rebalancing, buy-and-hold, random Dirichlet(1) and the known
  reference rules. Results are in `levels_benchmarks.csv`.
- Evaluation: 10 independent paths of 500 closes. Deterministic evaluation uses the
  Dirichlet mean or the clean softmax. Stochastic evaluation takes one seeded draw per close:
  a Dirichlet sample for SAC, Gaussian score noise at SD .1 for TD3.
- Metrics (`summarise`):
  - log wealth, costs and turnover;
  - calm and onset turnover;
  - opportunity weight (executed weight on the opportunity asset, two or more closes into
    an opportunity);
  - response (that weight minus the same asset's weight in calm periods);
  - executed weight on the new asset 1 to 5 closes after onset;
  - effective assets, saturation and minimum cash.
- Gates (`report009.gates`): as fixed in the protocol.
- SAC critic discrimination (`critic009.py`): Q1 rankings on reference-policy states in
  established opportunities. The TD3 level runs saved actors only.

## Historical runs (`experiments/sac009.py`)

- Training reproduces the environment loop of `financial.run`. Validation calls
  `financial.run` itself with a frozen `SACPolicy` bound through `bind_policy`, once
  deterministically and once with seeded draws (seed 8,000,000 + 1,000 · seed + step).
- Snapshots: `actor-0.pt` (initial), `actor-1000.pt` to `actor-4000.pt` and `actor.pt`. Each
  holds the actor, critics, targets and temperature. `mid_episode.pt` adds the optimisers,
  generators, replay and process RNG states.
- `report009.financial` computes the same metrics as EXP-008B for SAC, and adds:
  - the distance of the mean from 1/N;
  - kappa and analytic entropy along the path;
  - sampled-minus-mean displacement;
  - the share of closes with executed change below 1%.
- `probe009.py`:
  - EXP-008 held-out Q1 rankings on the common path (`probe008.histories`), compared with
    EXP-008B arm A;
  - the actor gradient split into alpha · log pi and −min Q on 64 fixed replay states from
    the TD3-logit run ("common") and from SAC's own replay ("own").
- Soft-value references: because alpha ends near 1e-4, the discounted 20-close entropy bonus
  alpha · E[−log pi] · (1 − .99^20)/(1 − .99) is about −.05 reward units (Dirichlet differential
  entropy is negative here). That is small beside the mean range of 1.32 reward units across
  candidate actions in the probe's realised returns. It is also the same for every candidate
  at a state, so the rankings compare soft Q with net returns.
