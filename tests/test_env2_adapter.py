"""Offline integration checks. Never download data or train on prices."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("tradingenv")
pytest.importorskip("yfinance")
from scripts.Env2 import Enviroment
from scripts.TD3 import AgentConfig, build_agent, initial_pending_action
from experiments.checkpoints import Policy, save
from experiments.env2_adapter import bind_policy, broker_row, preprocessing, verify_buy_and_hold
from experiments.metrics import observe, score_gaps


@pytest.fixture
def market():
    dates = pd.bdate_range("2023-01-03", periods=150)
    rng = np.random.default_rng(1)
    fields = ["Open", "High", "Low", "Close", "Volume"]
    columns = pd.MultiIndex.from_product([fields, ["AAA", "BBB", "CCC", "^IRX"]])
    raw = pd.DataFrame(rng.uniform(99.9, 100.1, (len(dates), len(columns))),
                       index=dates, columns=columns)
    # Place the shock after TradingEnvXY warm-up and delayed purchase.
    raw.loc[dates[24]:, ("Close", "AAA")] *= 1.5
    return Enviroment(subset_size=3, fractions=[.6, .2, .2]).build(raw=raw)


def test_per_state_logit_gaps():
    scores = torch.tensor([[100., 102., 101.], [-3., -3., -8.]])
    assert score_gaps(scores, 2.5) == dict(score_gap=[5., 12.5], top_two_gap=[2.5, 0.])
    assert score_gaps(scores[:, :1], .5)["top_two_gap"] is None


def test_env2_checkpoint_and_score_gaps(market):
    data = preprocessing(market)
    assert data["features"] == ["Close", "High", "Low", "Open", "Volume"]
    assert data["assets"] == ["AAA", "BBB", "CCC"]
    agent = build_agent(3, 5, AgentConfig(inverse_temperature=2.0))
    env = market.get_envs()[1]
    obs = env.reset()
    pending = initial_pending_action(3)
    state = pending, obs
    with observe(agent, True) as row:
        expected = agent.select_action(state, noise=False)
    agent.actor.eval()
    with torch.no_grad():
        scores = sorted(agent.actor(agent.replay_buffer.state_to_tensor(state)).flatten().tolist())
    assert row["score_gap"] == pytest.approx(2 * (scores[-1] - scores[0]))
    assert row["top_two_gap"] == pytest.approx(2 * (scores[-1] - scores[-2]))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "policy.pt"
        save(path, agent, dict(data, sha256="fixture", split="validation"), {})
        policy = Policy(path)
    with pytest.raises(ValueError, match="bind_policy"):
        policy(pending, obs)
    np.testing.assert_array_equal(bind_policy(policy, market)(pending, obs), expected)
    policy.data["scale"][0] *= 2
    with pytest.raises(ValueError, match="scale"):
        bind_policy(policy, market)
    market.envs[1].X = market.envs[1].X.iloc[:, ::-1]
    with pytest.raises(ValueError, match="values"):
        preprocessing(market)
    market.X_splits[1] = market.X_splits[1].iloc[:, ::-1]
    with pytest.raises(ValueError, match="order"):
        preprocessing(market)


def test_delayed_entry_and_hold_audit(market):
    env = market.get_envs()[0]
    env.reset()
    rows = []
    equal = np.full(3, 1 / 3)
    # Repeated equal weights look like holding until drift breaches the margin.
    for _ in range(25):
        _, _, _, info = env.step(equal)
        rows.append(broker_row(env, equal, info))
        assert rows[-1]["value"] == env.broker.net_liquidation_value()
        if len(rows) > 2 and rows[-1]["trades"]:
            break
    assert rows[0]["cash_weight"] == 1
    assert rows[1]["commissions"] > 0 and rows[1]["spread"] > 0
    assert rows[1]["executed"] != rows[1]["holdings"]
    assert rows[1]["holdings"] != rows[3]["holdings"]
    assert rows[-1]["commissions"] > 0
    verify_buy_and_hold(rows[:-1])
    with pytest.raises(ValueError, match="traded"):
        verify_buy_and_hold(rows)
