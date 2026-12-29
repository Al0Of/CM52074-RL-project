"""Generalisation gap, seed sensitivity, market regimes and reward checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def regimes(close_train: pd.DataFrame, close_all: pd.DataFrame, trend=63, vol=21) -> pd.DataFrame:
    """Causal labels from an equal-weight index of the universe: the label at date t uses data up to t only.
    trend: sign of the trailing 63-day return. vol: trailing 21-day volatility against the TRAINING median."""
    r = np.log(close_all).diff().mean(axis=1)
    past = r.rolling(trend).sum()
    sd = r.rolling(vol).std()
    cut = np.log(close_train).diff().mean(axis=1).rolling(vol).std().median()
    t = pd.Series(np.where(past >= 0, "rising", "falling"), r.index).where(past.notna())
    v = pd.Series(np.where(sd >= cut, "high-vol", "low-vol"), r.index).where(sd.notna())
    return pd.DataFrame(dict(trend=t, vol=v, combined=t + " / " + v))


def generalisation_gap(summary: pd.DataFrame, benchmark="ew_rebalance") -> pd.DataFrame:
    """Input: rows with policy, split and log_growth. Two gaps, both in annualised net log growth:
      raw_gap    = train - validation, which mixes overfitting with a different market;
      excess_gap = (policy - benchmark) on train - (policy - benchmark) on validation,
                   which removes the part of the change that the benchmark also suffered.
    Reward is deliberately not used: its scale differs between the two environments, and it is clipped."""
    t = summary.pivot(index="policy", columns="split", values="log_growth")
    out = pd.DataFrame(dict(train=t.train, validation=t.validation, raw_gap=t.train - t.validation))
    out["train_excess"] = t.train - t.train[benchmark]
    out["validation_excess"] = t.validation - t.validation[benchmark]
    out["excess_gap"] = out.train_excess - out.validation_excess
    return out.reset_index()


def adaptation(summary: pd.DataFrame, benchmark="ew_rebalance") -> pd.DataFrame:
    """Split the agent's advantage over equal weight, in annualised net log growth:

        agent - equal weight = selection + adaptation
        selection  = static mean allocation - equal weight     (which assets, on average)
        adaptation = agent - static mean allocation            (changing weights over time)
        adaptation_gross = adaptation + extra trading cost     (value of the timing before paying for it)

    Selection can be positive on permuted data only because each asset's total growth is preserved."""
    rows = []
    for split, t in summary.groupby("split"):
        t = t.set_index("policy")
        a, s, b = t.loc["agent"], t.loc["agent_static_mean"], t.loc[benchmark]
        net, extra = a.log_growth - s.log_growth, a.cost_drag - s.cost_drag
        rows.append(dict(split=split, total_excess=a.log_growth - b.log_growth, selection=s.log_growth - b.log_growth,
                         adaptation=net, extra_cost=extra, adaptation_gross=net + extra,
                         sharpe_vs_static=a["sharpe"] - s["sharpe"], drawdown_vs_static=a["max_drawdown"] - s["max_drawdown"]))
    return pd.DataFrame(rows)


def seed_summary(frame: pd.DataFrame, by, values) -> pd.DataFrame:
    """Per-group mean, SD, range and 95% t-interval across seeds. With three seeds the interval is wide
    and assumes normality: always show the individual seeds as well. Seeds share one market history, so
    this measures training variability, not uncertainty about future markets."""
    rows = []
    for key, g in frame.groupby(by, sort=False):
        if g.seed.duplicated().any():
            raise ValueError(f"duplicate seeds in {key}")
        for v in values:
            x = g[v].dropna().to_numpy(dtype=float)
            n = len(x)
            half = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "metric": v, "n": n,
                         "mean": x.mean() if n else np.nan, "sd": x.std(ddof=1) if n > 1 else np.nan,
                         "min": x.min() if n else np.nan, "max": x.max() if n else np.nan,
                         "ci_low": x.mean() - half if n else np.nan, "ci_high": x.mean() + half if n else np.nan})
    return pd.DataFrame(rows)


def paired_modes(agent: pd.DataFrame, values) -> pd.DataFrame:
    """Permuted minus real training for the same algorithm and seed, with the number of seeds that agree."""
    rows = []
    for a, g in agent.groupby("algorithm", sort=False):
        for v in values:
            d = g.pivot(index="seed", columns="mode", values=v)
            d = (d.permuted - d.real).dropna()
            rows.append(dict(algorithm=a, metric=v, n=len(d), mean_difference=d.mean(), sd=d.std(ddof=1),
                             min=d.min(), max=d.max(), seeds_permuted_higher=int((d > 0).sum())))
    return pd.DataFrame(rows)


def validation_selection(epochs: pd.DataFrame, tail=5) -> dict:
    """Three readings of one validation curve. `best` is optimistic: it is a maximum over noisy epochs."""
    v = epochs.val_reward_per_year
    return dict(final=float(v.iloc[-1]), last_mean=float(v.tail(tail).mean()), last_sd=float(v.tail(tail).std(ddof=1)),
                best=float(v.max()), best_epoch=int(epochs.epoch[v.idxmax()]))
