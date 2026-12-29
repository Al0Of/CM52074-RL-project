import numpy as np
import pytest

from experiments.risk_overlay import (
    VolatilityBudgetOverlay,
    annualised_volatility,
    estimate_covariance,
    minimum_variance_weights,
    RiskAwarePolicyAdapter,
)


def correlated_returns(seed=3, n=3, t=120):
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.012, size=(t, 1))
    idio = rng.normal(0, 0.006, size=(t, n))
    scales = np.linspace(0.7, 1.8, n)
    return common + idio * scales


def test_covariance_is_symmetric_psd_and_finite():
    x = correlated_returns()
    cov = estimate_covariance(x)
    assert np.isfinite(cov).all()
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_minimum_variance_weights_are_feasible_and_reduce_variance():
    cov = estimate_covariance(correlated_returns())
    w = minimum_variance_weights(cov)
    assert np.all(w >= 0)
    assert w.sum() == pytest.approx(1.0)
    equal = np.full(3, 1 / 3)
    assert w @ cov @ w <= equal @ cov @ equal + 1e-12


def test_overlay_leaves_low_risk_base_unchanged():
    x = correlated_returns()
    overlay = VolatilityBudgetOverlay(target_annual_volatility=0.50)
    base = np.full(3, 1 / 3)
    result = overlay.apply(base, x)
    np.testing.assert_allclose(result.weights, base)
    assert result.target_met


def test_overlay_shrinks_risky_actor_policy_towards_min_variance():
    x = correlated_returns()
    cov = estimate_covariance(x[-60:])
    base = np.array([0.95, 0.04, 0.01])
    target = annualised_volatility(minimum_variance_weights(cov), cov) * 1.001
    result = VolatilityBudgetOverlay(target_annual_volatility=target).apply(base, x)
    assert result.blend < 1.0
    assert result.adjusted_volatility <= target * (1 + 1e-8)
    assert np.all(result.weights >= 0)
    assert result.weights.sum() == pytest.approx(1.0)


def test_infeasible_budget_returns_minimum_variance_and_flags_it():
    x = correlated_returns()
    cov = estimate_covariance(x[-60:])
    min_w = minimum_variance_weights(cov)
    min_vol = annualised_volatility(min_w, cov)
    result = VolatilityBudgetOverlay(target_annual_volatility=min_vol * 0.5).apply(
        np.array([0.8, 0.1, 0.1]), x
    )
    assert not result.target_met
    np.testing.assert_allclose(result.weights, min_w, atol=1e-7)


def test_warmup_does_not_change_policy():
    base = np.array([0.2, 0.3, 0.5])
    result = VolatilityBudgetOverlay(0.2, min_observations=20).apply(base, correlated_returns(t=10))
    np.testing.assert_allclose(result.weights, base)
    assert np.isnan(result.adjusted_volatility)


def test_rejects_bad_inputs():
    overlay = VolatilityBudgetOverlay(0.2)
    with pytest.raises(ValueError):
        overlay.apply(np.array([0.5, 0.6]), correlated_returns(n=2))
    with pytest.raises(ValueError):
        overlay.apply(np.array([0.5, 0.5]), np.full((30, 2), np.nan))



def test_adapter_calls_existing_agent_and_updates_history_after_transition():
    class DummyAgent:
        def __init__(self):
            self.calls = 0
        def select_action(self, state, noise=False):
            self.calls += 1
            return np.array([0.8, 0.1, 0.1])

    x = correlated_returns(t=30)
    agent = DummyAgent()
    adapter = RiskAwarePolicyAdapter(
        agent, VolatilityBudgetOverlay(0.5, lookback=30, min_observations=20), x
    )
    before = adapter.return_history
    result = adapter.select_action(state=None, noise=False)
    assert agent.calls == 1
    np.testing.assert_array_equal(adapter.return_history, before)
    adapter.observe_asset_returns(np.array([0.01, -0.01, 0.0]))
    assert adapter.return_history.shape == (30, 3)
    np.testing.assert_array_equal(adapter.return_history[-1], [0.01, -0.01, 0.0])
    assert result.weights.sum() == pytest.approx(1.0)
