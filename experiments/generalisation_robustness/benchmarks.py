"""Static and naive comparators, run through the same environment: same delay, costs, threshold and dates."""
from __future__ import annotations

import numpy as np

from experiments.generalisation_robustness import episode


def fixed(w):
    w = np.asarray(w, dtype=np.float32)
    return lambda state: w


def once(k):
    return k == 1


def every(n):
    return lambda k: k >= 1 and (k - 1) % n == 0


def training_weights(close_train) -> dict:
    """Static portfolios chosen from real TRAINING prices only."""
    r = np.log(close_train).diff().dropna()
    best = np.zeros(r.shape[1])
    best[int(np.argmax(r.sum().to_numpy()))] = 1
    inverse = 1 / r.std().to_numpy()
    return dict(best=best, inverse_vol=inverse / inverse.sum())


def specs(close_train, seed=0) -> dict:
    """name -> () -> (act, schedule). schedule None = trade whenever the env's own 2% threshold allows."""
    n = close_train.shape[1]
    w, ew = training_weights(close_train), np.full(n, 1 / n)

    def random_policy():
        rng = np.random.default_rng(seed)
        return (lambda s: rng.dirichlet(np.ones(n)).astype(np.float32)), None
    return {
        "cash": lambda: (fixed(np.zeros(n)), None),
        "ew_hold": lambda: (fixed(ew), once),
        "ew_rebalance": lambda: (fixed(ew), None),
        "ew_monthly": lambda: (fixed(ew), every(21)),
        "inverse_vol_hold": lambda: (fixed(w["inverse_vol"]), once),
        "best_train_asset": lambda: (fixed(w["best"]), once),
        "random": random_policy,
    }


def run(env, spec) -> episode.Episode:
    act, schedule = spec()
    return episode.run(env, act, schedule=schedule)
