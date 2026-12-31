"""Arithmetic on portfolio weights: disagreement, estimated risk, and what the broker will do with an order."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

YEAR = 252


def on_simplex(w, tol=1e-4) -> np.ndarray:
    """Validate a target: long-only and fully invested. Rounding error is removed, anything larger is refused."""
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or not np.isfinite(w).all() or (w < -tol).any() or abs(w.sum() - 1) > tol:
        raise ValueError(f"not a long-only, fully invested allocation: {w}")
    w = np.clip(w, 0, None)
    return w / w.sum()


def ensemble_mean(proposals) -> np.ndarray:
    return on_simplex(np.mean([on_simplex(w) for w in proposals], axis=0))


def disagreement(proposals) -> float:
    """Mean over member pairs of 0.5 * sum |w_i - w_j|. 0 = identical; 1 = no asset in common."""
    w = [on_simplex(p) for p in proposals]
    if len(w) < 2:
        raise ValueError("disagreement needs at least two members")
    return float(np.mean([0.5 * np.abs(a - b).sum() for a, b in combinations(w, 2)]))


def risk(w, cov) -> float:
    """Annualised volatility of the risky weights w. Cash has no weight in w and contributes no volatility."""
    w = np.asarray(w, dtype=float)
    return float(np.sqrt(max(YEAR * w @ cov @ w, 0)))


class Covariance:
    """Sample covariance (ddof 1) of the last `window` simple daily returns dated STRICTLY BEFORE the decision day.
    The return of the decision day itself is left out, although the agents see that day's close."""

    def __init__(self, prices: pd.DataFrame, window: int):
        if prices.isna().any().any() or (prices <= 0).any().any() or not prices.index.is_monotonic_increasing:
            raise ValueError("covariance needs complete, positive, ordered prices")
        self.returns, self.window = prices.pct_change().iloc[1:], int(window)

    def _end(self, day) -> int:
        return self.returns.index.searchsorted(pd.Timestamp(day).normalize(), side="left")

    def before(self, day) -> np.ndarray:
        """All returns dated strictly before the decision day."""
        return self.returns.to_numpy()[:self._end(day)]

    def at(self, day) -> np.ndarray | None:
        """None when fewer than `window` earlier returns exist."""
        end = self._end(day)
        if end < self.window:
            return None
        return np.cov(self.returns.to_numpy()[end - self.window:end], rowvar=False, ddof=1)


@dataclass(frozen=True)
class Costs:
    spread: float
    fee: float
    margin: float       # the environment's no-trade threshold, 0.02


def _trades(held, target, costs):
    r = (1 - costs.spread / 2) / (1 + costs.spread / 2)                 # bid / ask
    trade = target - held / r                                           # in wealth, at the ask
    trade = np.where(trade < 0, trade * r, trade)                       # sales are priced at the bid
    return np.where((np.abs(trade) < costs.margin) & (target != 0), 0, trade), r


def after_order(held, target, costs: Costs) -> np.ndarray:
    """Risky weights right after the broker executes `target` at today's prices, starting from `held`.

    Reproduces tradingenv's Rebalancing.make_trades: the target buys at the ask, holdings are valued at the bid,
    and a trade smaller than `margin` of wealth is skipped, unless the target weight is exactly zero."""
    held, target = np.asarray(held, dtype=float), np.asarray(target, dtype=float)
    trade, r = _trades(held, target, costs)
    lost = np.clip(trade, 0, None).sum() * (1 - r) + costs.fee * np.abs(trade).sum()
    return (held + np.where(trade > 0, trade * r, trade)) / (1 - lost)


def funded(held, target, costs: Costs, limit) -> np.ndarray:
    """Cut purchases in proportion until the order is ESTIMATED to borrow at most `limit` of wealth.

    The estimate uses today's prices and holdings. The order executes one day later, after prices have moved, so some sales
    may then fall below the 2% threshold or purchases rise above it. `limit` is therefore not a cap on realised borrowing. If the
    portfolio already borrows more than `limit`, purchases stop but nothing is sold to repay it, so even the estimate can exceed it.

    Why it is needed: the broker skips each trade below 2% separately. If a target needs one 6% purchase and four 1.5%
    sales, the purchase happens and the sales do not, so cash turns negative. Small repeated steps make this common.
    The result is long-only and sums to at most one."""
    held, target = np.asarray(held, dtype=float), np.array(target, dtype=float)
    for _ in range(50):
        excess = after_order(held, target, costs).sum() - 1 - limit
        trade, r = _trades(held, target, costs)
        buys = trade > 0
        if excess <= 1e-9 or not buys.any():
            break
        cut = min(1, 1.001 * excess / (r * trade[buys].sum()))
        target[buys] -= cut * trade[buys]
    return target


def reference(name, cov, n) -> np.ndarray:
    """Candidate 'safer' portfolio. Its estimated risk is always checked: neither choice is safer by definition."""
    if name == "equal_weight":
        return np.full(n, 1 / n)
    sd = np.sqrt(np.diag(cov))
    if (sd <= 0).any():
        return np.full(n, 1 / n)
    return (1 / sd) / (1 / sd).sum()
