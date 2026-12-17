"""Runtime behaviour of tradingenv 0.1.3 as configured by scripts/Enviroment.py,
on synthetic prices (no downloads). Skipped if tradingenv is not installed.

Run: .venv/Scripts/python -m pytest tests/test_tradingenv_semantics.py
"""

import warnings

import numpy as np
import pandas as pd
import pytest

tradingenv = pytest.importorskip("tradingenv")
from tradingenv.broker.broker import EndOfEpisodeError  # noqa: E402
from tradingenv.env import TradingEnvXY  # noqa: E402

from scripts.TD3 import AgentConfig, UnexpectedBankruptcyError, build_agent, run_episode  # noqa: E402

TICKERS, FEATURES, WINDOW, N_DAYS = ["AAA", "BBB"], ["f1", "f2"], 3, 30
A1, A2 = np.array([0.7, 0.3]), np.array([0.2, 0.8])


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def synthetic_xy(seed=0, crash_from=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=N_DAYS)
    Y = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (N_DAYS, 2)), axis=0), index=dates, columns=TICKERS)
    if crash_from is not None:
        Y.iloc[crash_from:, 0] *= 0.05
    X = pd.DataFrame(rng.normal(0, 1, (N_DAYS, 4)), index=dates,
                     columns=pd.MultiIndex.from_product([TICKERS, FEATURES]))
    return X, Y


def make_env(X, Y, max_long=1.0):
    """Same arguments as Enviroment._make_env (rate=None, steps_delay=1, clip=5)."""
    return TradingEnvXY(X=X, Y=Y, transformer=None, reward="logret", cash=1_000_000, spread=0.01, markup=0.005,
                        fee=0.0002, fixed=0, margin=0.02, rate=None, latency=0, steps_delay=1, window=WINDOW,
                        clip=5.0, max_long=max_long, max_short=-0.0, calendar="NYSE")


def run_alternating(env):
    """Submit A1, A2, A1, ... until done. Returns per-step records."""
    env.reset()
    records, done, k = [], False, 0
    while not done:
        action = A1 if k % 2 == 0 else A2
        nlv_before = env.broker.net_liquidation_value()
        obs, reward, done, info = env.step(action)
        weights = env.broker.holdings_weights()
        records.append(dict(action=action, obs=obs, reward=reward, done=done, info=info, now=env.now(),
                            nlv_before=nlv_before, nlv=env.broker.net_liquidation_value(),
                            nlv_pre=env.broker.track_record[-1].context_pre.nlv,
                            w=np.array([float(v) for a, v in weights.items() if getattr(a, "symbol", None) in TICKERS])))
        k += 1
    return records


def test_episode_ends_by_data_exhaustion_with_a_valid_final_observation():
    X, Y = synthetic_xy()
    env = make_env(X, Y)
    records = run_alternating(env)
    assert len(records) == len(env._transmitter.timesteps) - 1
    assert [r["done"] for r in records] == [False] * (len(records) - 1) + [True]
    assert all("_rebalancing" in r["info"] for r in records)          # no termination reason exposed
    last = records[-1]
    assert last["now"] == env.end == X.index[-1]                       # last date of the data given
    window = X.loc[:last["now"]].iloc[-WINDOW:].clip(-5, 5).to_numpy()
    np.testing.assert_allclose(last["obs"], window)                    # real observation, own data only
    assert env.broker.net_liquidation_value() > 0
    with pytest.raises(EndOfEpisodeError):
        env.step(A1)


def test_every_observation_is_the_window_ending_now():
    X, Y = synthetic_xy()
    env = make_env(X, Y)
    obs = env.reset()
    np.testing.assert_allclose(obs, X.loc[:env.now()].iloc[-WINDOW:].clip(-5, 5).to_numpy())
    for r in run_alternating(env):
        np.testing.assert_allclose(r["obs"], X.loc[:r["now"]].iloc[-WINDOW:].clip(-5, 5).to_numpy())


def test_initial_holdings_are_cash_and_the_pending_action_is_null():
    X, Y = synthetic_xy()
    env = make_env(X, Y)
    env.reset()
    assert {str(k): float(v) for k, v in env.broker.holdings_quantity.items()} == {"Cash(USD)": 1_000_000.0}
    assert len(env._queue_actions) == 1 and np.array_equal(env._queue_actions[0], np.zeros(2))
    records = run_alternating(env)
    assert records[0]["reward"] == 0.0 and np.allclose(records[0]["w"], 0.0)   # null action executed first


def test_execution_is_delayed_one_step_and_the_last_action_never_executes():
    X, Y = synthetic_xy()
    env = make_env(X, Y)
    records = run_alternating(env)
    for previous, current in zip(records, records[1:]):
        np.testing.assert_allclose(current["w"], previous["action"], atol=0.01)  # held = action submitted one step earlier
    last, before_last = records[-1], records[-2]
    assert not np.allclose(last["w"], last["action"], atol=0.1)
    np.testing.assert_allclose(last["w"], before_last["action"], atol=0.01)
    assert len(env.broker.track_record) == len(records)   # one rebalance per step: the null action + all but the last


def test_reward_is_the_scaled_clipped_log_change_in_portfolio_value():
    X, Y = synthetic_xy()
    env = make_env(X, Y)
    records = run_alternating(env)
    scale, clip = env._reward.scale, env._reward.clip
    assert scale == pytest.approx(float(np.log(Y).diff().std().mean()))   # std of the env's own Y log returns
    assert clip == 2.0                                                      # env clip=5 applies to observations only
    for r in records:
        assert r["nlv_pre"] == pytest.approx(r["nlv_before"])
        assert r["reward"] == pytest.approx(float(np.clip(np.log(r["nlv"] / r["nlv_before"]) / scale, -clip, clip)))
    raw = [np.log(r["nlv"] / r["nlv_before"]) / scale for r in records]
    assert max(abs(x) for x in raw) > clip                                  # clipping occurs on these data
    # Wealth cannot be recovered as cash * exp(0.01 * sum(rewards)) (DDPG.ipynb inference).
    naive = 1_000_000 * np.exp(0.01 * sum(r["reward"] for r in records))
    assert abs(naive - records[-1]["nlv"]) / records[-1]["nlv"] > 1e-3


def test_bankruptcy_raises_out_of_step_instead_of_returning_done():
    X, Y = synthetic_xy(crash_from=15)
    env = make_env(X, Y, max_long=3.0)   # leverage is needed: long-only <= 100% cannot go bankrupt here
    env.reset()
    steps = 0
    with pytest.raises(EndOfEpisodeError):
        for _ in range(N_DAYS):
            env.step(np.array([3.0, 0.0]))
            steps += 1
    assert 0 < steps < len(env._transmitter.timesteps) - 1
    assert env.broker.net_liquidation_value(raise_if_broke=False) <= 0
    with pytest.raises(EndOfEpisodeError):
        env.step(np.array([3.0, 0.0]))


def test_corrected_agent_on_tradingenv_stores_truncation_as_non_terminal():
    X, Y = synthetic_xy()
    env = make_env(X, Y)
    agent = build_agent(num_assets=2, num_features=2, config=AgentConfig(seed=0, batch_size=10_000))
    result = run_episode(env, agent, train=True)
    stored = agent.replay_buffer.buffer
    assert result.ended_by == "data_end" and result.transitions_stored == result.steps == len(stored)
    assert all(t[4] == 0.0 for t in stored)
    np.testing.assert_allclose(stored[-1][3][1], X.iloc[-WINDOW:].clip(-5, 5).to_numpy(), rtol=1e-6)
    np.testing.assert_array_equal(stored[0][0][0], np.zeros(2))


def test_corrected_agent_fails_explicitly_on_tradingenv_bankruptcy():
    X, Y = synthetic_xy(crash_from=15)
    env = make_env(X, Y, max_long=3.0)
    agent = build_agent(num_assets=2, num_features=2, config=AgentConfig(seed=0, batch_size=10_000))
    agent.select_action = lambda state, noise: np.array([3.0, 0.0], dtype=np.float32)  # 300% in the crashing asset
    with pytest.raises(UnexpectedBankruptcyError) as failure:
        run_episode(env, agent, train=True)
    assert isinstance(failure.value.__cause__, EndOfEpisodeError)
    assert 0 < len(agent.replay_buffer) < len(env._transmitter.timesteps) - 1
    assert all(t[4] == 0.0 for t in agent.replay_buffer.buffer)


def test_shared_enviroment_keeps_each_split_inside_its_own_dates():
    yf = pytest.importorskip("yfinance")  # noqa: F841  (imported by scripts.Enviroment)
    from scripts.Enviroment import Enviroment

    rng = np.random.default_rng(0)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300, tz="America/New_York")
    data = {}
    for t in ["AAA", "BBB", "CCC", "^IRX"]:
        close = np.full(300, 4.0) if t == "^IRX" else 100 * np.cumprod(1 + rng.normal(0, 0.01, 300))
        for field, value in (("Open", close * 0.999), ("High", close * 1.01), ("Low", close * 0.99),
                             ("Close", close), ("Volume", rng.integers(10**5, 10**6, 300).astype(float))):
            data[(field, t)] = value
    market = Enviroment(subset_size=3, window_size=7, download_progress=False).build(
        raw=pd.DataFrame(data, index=idx).sort_index(axis=1))
    obs = market.train_env.reset()
    assert np.shape(obs) == (7, 3 * 5)
    assert market.train_env.end == market.X_train.index.max()
    assert market.test_env.start > market.X_train.index.max()
    assert market.X_train.index.max() < market.X_test.index.min()
