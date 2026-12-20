"""EXP-009 entropy calibration (before any SAC training). No market data, no returns.

Compares symmetric and tilted Dirichlet distributions with the repository's TD3 exploration
(Gaussian score noise SD .1 through an unscaled softmax), for the action dimensions used
here (N = 4 generated assets, N = 10 historical assets).

  python -m experiments.calib009     -> experiments/results/EXP-009/calibration*.csv
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.dirichlet import dirichlet_entropy, reference_kappa

OUT = Path(__file__).resolve().parent / "results" / "EXP-009"
SAMPLES = 20_000
THRESHOLD = .02          # the broker's per-asset trade threshold
TILTS = (None, .25, .4, .5, .7, .9)


def tilted(n, p):
    if p is None:
        return np.full(n, 1 / n)
    return np.r_[p, np.full(n - 1, (1 - p) / (n - 1))]


def entropy(m, kappa):
    return float(dirichlet_entropy(torch.tensor(kappa * m, dtype=torch.float64)))


def dirichlet_stats(m, kappa, rng):
    w = rng.dirichlet(kappa * m, size=SAMPLES)
    d = np.abs(w - m)
    return dict(l1=d.sum(1).mean(), max_dev=d.max(1).mean(), traded_assets=(d >= THRESHOLD).mean() * len(m),
                any_trade=(d >= THRESHOLD).any(1).mean())


def gaussian_stats(m, rng, sd=.1):
    scores = np.log(m)
    s = scores + sd * rng.standard_normal((SAMPLES, len(m)))
    w = np.exp(s - s.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    d = np.abs(w - m)
    return dict(l1=d.sum(1).mean(), max_dev=d.max(1).mean(), traded_assets=(d >= THRESHOLD).mean() * len(m),
                any_trade=(d >= THRESHOLD).any(1).mean())


def kappa_for_entropy(m, target, hi=1e7):
    """Dirichlet entropy is not monotone in kappa (it tends to -inf as kappa -> 0). It is
    decreasing once every alpha_i = kappa m_i >= 1, so bisect on [1 / min(m), hi]."""
    lo = 1.0 / float(np.min(m))
    f = lambda k: entropy(m, k) - target
    if f(lo) < 0:
        return float("nan")
    if f(hi) > 0:
        return float("inf")
    a, b = math.log(lo), math.log(hi)
    for _ in range(200):
        c = (a + b) / 2
        (a, b) = (c, b) if f(math.exp(c)) > 0 else (a, c)
    return math.exp((a + b) / 2)


def temperature_direction():
    """One Adam step on J(alpha) = -log(alpha) (log pi + H): sign of the change in alpha."""
    rows = []
    for label, logp, target in (("entropy below target", 15.0, -10.0), ("entropy above target", 5.0, -10.0)):
        log_alpha = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([log_alpha], lr=1e-3)
        loss = -(log_alpha * (torch.tensor(logp) + target))
        loss.backward()
        opt.step()
        rows.append(dict(case=label, entropy=-logp, target=target, alpha_after=float(log_alpha.detach().exp()),
                         direction="up" if log_alpha.item() > 0 else "down"))
    return rows


def exploration_cost(n, kappa, rng, steps=20_000, spread=.01, fee=.0002, scale=.01570270184966107):
    """Reward-unit execution cost per step of i.i.d. Dirichlet(kappa / N) draws around the
    uniform mean, with the broker's per-asset 2% threshold (no price moves, no drift).
    Cost per unit traded: half the quoted spread plus commission."""
    m = np.full(n, 1 / n)
    held = m.copy()
    traded = np.empty(steps)
    draws = rng.dirichlet(kappa * m, size=steps)
    for t in range(steps):
        move = np.where(np.abs(draws[t] - held) >= THRESHOLD, draws[t] - held, 0.0)
        traded[t] = np.abs(move).sum()
        held = held + move
        held = held / held.sum()
    return dict(N=n, kappa=kappa, executed_l1=traded.mean(),
                cost_reward_units=traded.mean() * (spread / 2 + fee) / scale)


def initial_temperature(rng):
    """alpha_0 = marginal execution cost of exploration per nat of entropy between kappa_ref
    and 10 kappa_ref around the uniform mean: at alpha_0 the soft objective values the
    entropy the reference exploration buys at the execution cost that noise incurs."""
    rows = []
    for n in (4, 10):
        ref = reference_kappa(n)
        a, b = exploration_cost(n, ref, rng), exploration_cost(n, 10 * ref, rng)
        dh = entropy(np.full(n, 1 / n), ref) - entropy(np.full(n, 1 / n), 10 * ref)
        rows += [a, b]
        rows.append(dict(N=n, kappa=np.nan, executed_l1=np.nan, cost_reward_units=np.nan, entropy_gap=dh,
                         alpha0=(a["cost_reward_units"] - b["cost_reward_units"]) / dh))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261219)
    rows = []
    for n in (4, 10):
        ref = reference_kappa(n)
        h_sym = entropy(tilted(n, None), ref)
        for p in TILTS:
            if p is not None and p <= 1 / n:
                continue
            m = tilted(n, p)
            g = gaussian_stats(m, rng)
            rows.append(dict(N=n, tilt=1 / n if p is None else p, policy="td3-gaussian-sd.1", kappa=np.nan,
                             entropy=np.nan, **g))
            for kappa in sorted({n, 10 * n, 30 * n, 100 * n - 1, 300 * n, 1000 * n, 1e5}):
                rows.append(dict(N=n, tilt=m[0], policy="dirichlet", kappa=kappa, entropy=entropy(m, kappa),
                                 **dirichlet_stats(m, kappa, rng)))
            k_same = kappa_for_entropy(m, h_sym)
            rows.append(dict(N=n, tilt=m[0], policy="dirichlet-at-symmetric-target", kappa=k_same, entropy=h_sym,
                             **(dirichlet_stats(m, k_same, rng) if np.isfinite(k_same) else {})))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "calibration.csv", index=False, float_format="%.6g")
    pd.DataFrame(temperature_direction()).to_csv(OUT / "calibration_temperature.csv", index=False)
    alpha = pd.DataFrame(initial_temperature(rng))
    alpha.to_csv(OUT / "calibration_alpha.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(table.round(4).to_string(index=False))
        print(pd.DataFrame(temperature_direction()).to_string(index=False))
        print(alpha.to_string(index=False))


if __name__ == "__main__":
    main()
