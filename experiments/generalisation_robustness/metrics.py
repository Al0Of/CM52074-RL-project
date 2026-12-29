"""Financial metrics from realised net liquidation values. Conventions: 252 days/year, sample SD (ddof=1),
annualised log growth for gap analysis (additive), Sharpe on simple daily returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

YEAR = 252


def drawdown(nlv) -> np.ndarray:
    v = np.asarray(nlv, dtype=float)
    return v / np.maximum.accumulate(v) - 1.0


def performance(nlv, rf_daily=0.0) -> dict:
    """nlv includes the initial value, so n values give n - 1 returns. rf_daily: scalar or n - 1 values."""
    v = np.asarray(nlv, dtype=float)
    if v.ndim != 1 or len(v) < 3 or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("need at least three finite, positive values")
    r = v[1:] / v[:-1] - 1
    excess = r - rf_daily
    years = len(r) / YEAR
    sd, down = excess.std(ddof=1), np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    growth, mdd = np.log(v[-1] / v[0]) / years, float(drawdown(v).min())
    cagr = float(np.expm1(growth))
    return dict(days=len(r), total_return=v[-1] / v[0] - 1, cagr=cagr, log_growth=float(growth),
                volatility=float(r.std(ddof=1) * np.sqrt(YEAR)),
                sharpe=float(excess.mean() / sd * np.sqrt(YEAR)) if sd * np.sqrt(YEAR) > 1e-3 else np.nan,
                sortino=float(excess.mean() / down * np.sqrt(YEAR)) if down > 1e-12 else np.nan,
                max_drawdown=mdd, calmar=cagr / -mdd if mdd < 0 else np.nan)


def summarise(ep) -> dict:
    """All metrics for one episode. reward_per_year is the learning signal, kept apart from returns."""
    s = ep.steps
    out = performance(np.r_[ep.initial_nlv, s.nlv.to_numpy()])
    held = ep.executed.to_numpy()
    invested = held.sum(1) > 0.5
    w = held[invested] / held[invested].sum(1, keepdims=True)      # shares of the risky part
    top = w.argmax(1) if len(w) else np.array([])
    out.update(
        reward_per_year=ep.reward_per_year, reward_scale=ep.reward_scale,
        clipped_days=float((s.reward.abs() >= 2 - 1e-9).mean()),
        turnover_per_year=float(s.turnover.sum() / (len(s) / YEAR)),
        cost_drag=float(-np.log1p(-s.cost).sum() / (len(s) / YEAR)),
        trade_days=float((s.trades > 0).mean()),
        proposed_change=float(0.5 * ep.proposed.diff().abs().sum(axis=1).iloc[1:].mean()),
        effective_assets=float((1 / (w ** 2).sum(1)).mean()) if len(w) else 0.0,
        top_asset=ep.executed.columns[np.bincount(top).argmax()] if len(top) else None,
        top_asset_share=float(np.bincount(top).max() / len(top)) if len(top) else 0.0,
        min_cash=float(s.cash_weight.min()))
    return out


def by_group(ep, labels: pd.Series) -> pd.DataFrame:
    """Return attribution by label. `labels` is indexed by date; each step uses the label at its decision date."""
    s = ep.steps.assign(label=labels.reindex(pd.DatetimeIndex(ep.steps.decision)).to_numpy()).dropna(subset=["label"])
    rows = []
    for name, g in s.groupby("label"):
        r = np.expm1(g.log_return)
        sd = r.std(ddof=1)
        rows.append(dict(label=name, days=len(g), log_growth=g.log_return.mean() * YEAR,
                         volatility=sd * np.sqrt(YEAR), sharpe=r.mean() / sd * np.sqrt(YEAR) if sd > 0 else np.nan,
                         turnover_per_year=g.turnover.mean() * YEAR, contribution=g.log_return.sum()))
    return pd.DataFrame(rows)
