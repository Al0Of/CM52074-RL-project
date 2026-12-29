"""Causal covariance-aware action overlay for an existing portfolio policy.

This module does not modify or retrain TD3/DDPG/SAC/PPO. It takes an existing
long-only fully-invested action and, using ONLY trailing asset returns supplied
by the caller, shrinks it toward a long-only global minimum-variance portfolio
until the estimated annualised volatility is within a configured budget.

The overlay is an ex-ante risk control, not a guarantee of realised risk.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _simplex_projection(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum(w) = 1}."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all():
        raise ValueError("v must be a finite 1-D vector with at least two assets")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    idx = np.arange(1, v.size + 1)
    valid = u - cssv / idx > 0
    rho = np.flatnonzero(valid)[-1]
    theta = cssv[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)


def estimate_covariance(
    trailing_returns: np.ndarray,
    *,
    shrinkage: float = 0.10,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Estimate covariance from past daily simple returns.

    Uses a transparent diagonal-target shrinkage:
        Sigma = (1-a) * sample_cov + a * diag(sample_cov) + ridge * I.
    The caller is responsible for passing data ending strictly before the
    current decision. Rows are observations; columns are assets.
    """
    x = np.asarray(trailing_returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("trailing_returns must have shape (T, N), T>=2, N>=2")
    if not np.isfinite(x).all():
        raise ValueError("trailing_returns contains non-finite values")
    if not 0.0 <= shrinkage <= 1.0 or ridge < 0 or not np.isfinite(ridge):
        raise ValueError("invalid shrinkage or ridge")
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    cov = (1.0 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov))
    cov = cov + ridge * np.eye(x.shape[1])
    return (cov + cov.T) / 2.0


def minimum_variance_weights(
    covariance: np.ndarray,
    *,
    max_iter: int = 5000,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Long-only fully-invested global minimum-variance weights.

    Solves min_w w' Sigma w by projected gradient descent on the simplex.
    """
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 2:
        raise ValueError("covariance must be a square matrix with at least 2 assets")
    if not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("covariance must be finite and symmetric")
    eig_max = float(np.linalg.eigvalsh(cov).max())
    if eig_max <= 0:
        raise ValueError("covariance must be positive semidefinite with positive scale")
    step = 1.0 / (2.0 * eig_max)
    w = np.full(cov.shape[0], 1.0 / cov.shape[0])
    for _ in range(max_iter):
        nxt = _simplex_projection(w - step * (2.0 * cov @ w))
        if np.linalg.norm(nxt - w, ord=2) <= tolerance:
            w = nxt
            break
        w = nxt
    return w / w.sum()


def annualised_volatility(weights: np.ndarray, covariance: np.ndarray, periods: int = 252) -> float:
    w = np.asarray(weights, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    variance = float(w @ cov @ w)
    return float(np.sqrt(max(variance, 0.0) * periods))


@dataclass(frozen=True)
class OverlayResult:
    weights: np.ndarray
    base_volatility: float
    adjusted_volatility: float
    minimum_variance_volatility: float
    blend: float
    target_met: bool
    covariance: np.ndarray


class VolatilityBudgetOverlay:
    """Risk overlay for an existing long-only portfolio policy.

    `apply(base_weights, trailing_returns)` is called before each order.
    `trailing_returns` must contain only returns observable before that order.
    If the history is too short, the original action is returned unchanged.
    When the minimum-variance portfolio can meet the volatility budget, a
    bisection finds the largest blend of the original policy that meets it.
    Otherwise the minimum-variance portfolio is returned and target_met=False.
    """

    def __init__(
        self,
        target_annual_volatility: float,
        *,
        lookback: int = 60,
        min_observations: int = 20,
        shrinkage: float = 0.10,
        ridge: float = 1e-8,
        periods_per_year: int = 252,
        bisection_steps: int = 60,
    ):
        if not np.isfinite(target_annual_volatility) or target_annual_volatility <= 0:
            raise ValueError("target_annual_volatility must be finite and positive")
        if lookback < 2 or min_observations < 2 or min_observations > lookback:
            raise ValueError("require 2 <= min_observations <= lookback")
        if periods_per_year < 1 or bisection_steps < 1:
            raise ValueError("periods_per_year and bisection_steps must be positive")
        self.target = float(target_annual_volatility)
        self.lookback = int(lookback)
        self.min_observations = int(min_observations)
        self.shrinkage = float(shrinkage)
        self.ridge = float(ridge)
        self.periods = int(periods_per_year)
        self.bisection_steps = int(bisection_steps)

    def apply(self, base_weights: np.ndarray, trailing_returns: np.ndarray) -> OverlayResult:
        base = np.asarray(base_weights, dtype=np.float64)
        history = np.asarray(trailing_returns, dtype=np.float64)
        if base.ndim != 1 or base.size < 2 or not np.isfinite(base).all():
            raise ValueError("base_weights must be a finite vector with at least two assets")
        if np.any(base < -1e-10) or not np.isclose(base.sum(), 1.0, atol=1e-6):
            raise ValueError("base_weights must be long-only and sum to one")
        if history.ndim != 2 or history.shape[1] != base.size:
            raise ValueError("trailing_returns must have one column per asset")
        if not np.isfinite(history).all():
            raise ValueError("trailing_returns contains non-finite values")
        history = history[-self.lookback:]
        if history.shape[0] < self.min_observations:
            nan = float("nan")
            return OverlayResult(base.copy(), nan, nan, nan, 1.0, False, np.empty((0, 0)))

        cov = estimate_covariance(history, shrinkage=self.shrinkage, ridge=self.ridge)
        min_var = minimum_variance_weights(cov)
        base_vol = annualised_volatility(base, cov, self.periods)
        min_vol = annualised_volatility(min_var, cov, self.periods)

        if min_vol > self.target:
            return OverlayResult(min_var, base_vol, min_vol, min_vol, 0.0, False, cov)

        if base_vol <= self.target:
            return OverlayResult(base.copy(), base_vol, base_vol, min_vol, 1.0, True, cov)

        # Search for the largest actor-policy blend that satisfies the budget.
        lo, hi = 0.0, 1.0
        best = min_var.copy()
        for _ in range(self.bisection_steps):
            mid = (lo + hi) / 2.0
            candidate = (1.0 - mid) * min_var + mid * base
            vol = annualised_volatility(candidate, cov, self.periods)
            if vol <= self.target:
                lo, best = mid, candidate
            else:
                hi = mid
        adjusted_vol = annualised_volatility(best, cov, self.periods)
        return OverlayResult(best, base_vol, adjusted_vol, min_vol, lo, adjusted_vol <= self.target * (1 + 1e-8), cov)


class RiskAwarePolicyAdapter:
    """Wrap an existing agent without subclassing or editing its implementation.

    Call `select_action` before env.step(), then call `observe_asset_returns`
    with the just-realised per-asset simple returns after the transition.
    This ordering prevents the current return leaking into its own covariance.
    """

    def __init__(self, agent, overlay: VolatilityBudgetOverlay, initial_returns: np.ndarray):
        history = np.asarray(initial_returns, dtype=np.float64)
        if history.ndim != 2 or history.shape[0] < 0 or not np.isfinite(history).all():
            raise ValueError("initial_returns must be a finite (T, N) array")
        self.agent = agent
        self.overlay = overlay
        self._history = history.copy()

    @property
    def return_history(self) -> np.ndarray:
        return self._history.copy()

    def select_action(self, state, noise: bool = False) -> OverlayResult:
        base = self.agent.select_action(state, noise=noise)
        return self.overlay.apply(base, self._history)

    def observe_asset_returns(self, realised_returns: np.ndarray) -> None:
        row = np.asarray(realised_returns, dtype=np.float64)
        if row.ndim != 1 or row.size != self._history.shape[1] or not np.isfinite(row).all():
            raise ValueError("realised_returns must be a finite vector with one value per asset")
        self._history = np.vstack((self._history, row))
        self._history = self._history[-self.overlay.lookback:]
