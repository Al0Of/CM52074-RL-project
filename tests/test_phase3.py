import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from experiments.checkpoints import Policy, read, resume, save, transform
from experiments.synthetic import Market, VARIANTS, evaluate, metadata, train
from scripts.TD3 import build_agent, initial_pending_action


@pytest.fixture
def checkpoint_dir():
    # Avoid retaining full training snapshots in pytest's shared temp tree.
    with TemporaryDirectory() as directory:
        yield Path(directory)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("variant", VARIANTS)
def test_exact_resume_and_logging(checkpoint_dir, variant):
    def fresh():
        agent = build_agent(3, 5, VARIANTS[variant](seed=17, batch_size=4),
                            model_kwargs={"dropout": 0.1})
        agent.set_exploration_std(0.23)
        agent.replay_buffer.capacity = 10
        return agent, metadata(7, 8), dict(steps=0, seconds=0., episodes=0)

    def snapshot(args):
        save(checkpoint_dir / "end", *args, full=True)
        result = read(checkpoint_dir / "end")
        assert result["progress"].pop("seconds") > 0
        return result

    args = fresh()
    train(*args, 2)
    expected = snapshot(args)
    args = fresh()
    rows = []
    train(*args, 2, 1, rows.append)
    equal(expected, snapshot(args))
    assert len(rows) == 16 and rows[-1]["done"]
    assert any("actor_grad" in row for row in rows)
    assert ("disagreement" in rows[-1]) == (variant != "ddpg")
    assert (rows[-1]["smoothing_l1"] > 0) == (variant in ("logit", "projection"))

    args = fresh()
    train(*args, 1)
    save(checkpoint_dir / "mid", *args, full=True)
    random.random()
    torch.rand(10)
    np.random.rand()
    args = resume(checkpoint_dir / "mid")
    train(*args, 1)
    equal(expected, snapshot(args))
    assert not args[0].replay_buffer.buffer[0][0][0].flags.writeable


@pytest.mark.parametrize("variant", VARIANTS)
def test_independent_evaluation(checkpoint_dir, variant):
    agent = build_agent(3, 5, VARIANTS[variant](batch_size=4))
    data = metadata(0, 6)
    data["mean"][0] = 0.4
    progress = dict(steps=0, seconds=0., episodes=0)
    obs = Market(seed=100).reset()
    pending = initial_pending_action(3)
    state = pending, transform(obs, data)
    initial = agent.select_action(state, False)
    train(agent, data, progress, 1)
    path = checkpoint_dir / "policy"
    save(path, agent, data, progress)
    assert "replay" not in read(path)
    with pytest.raises(ValueError):
        resume(path)
    before = checkpoint_dir / "before"
    save(before, agent, data, progress, full=True)
    policy = Policy(path)
    assert not policy.actor.training and not any(p.requires_grad for p in policy.actor.parameters())
    np.testing.assert_array_equal(policy(pending, obs), agent.select_action(state, False))
    np.testing.assert_array_equal(evaluate(path, "untrained", length=2)[0]["target"], initial)
    assert evaluate(path, length=5) == evaluate(before, length=5)
    policy.data["mean"][0] = 42
    save(checkpoint_dir / "after", agent, data, progress, full=True)
    equal(read(before), read(checkpoint_dir / "after"))


def test_benchmarks_and_execution():
    equal_rows = evaluate(policy="equal", length=5)
    hold = evaluate(policy="hold", length=5)
    for row in equal_rows:
        assert row["value"] == pytest.approx(100.)
        np.testing.assert_allclose(row["target"], 1 / 3)
    assert hold[0]["executed"] == [0.] * 3
    assert hold[1]["executed"] == hold[0]["target"]
    assert hold[1]["target"] is None
    np.testing.assert_allclose(sorted(hold[2]["executed"]), np.array([.995, .995, 1.01]) / 3)
    random_rows = evaluate(policy="random", length=5)
    assert random_rows == evaluate(policy="random", length=5)
    assert random_rows != evaluate(policy="random", length=5, policy_seed=1)
    assert random_rows[1]["executed"] == random_rows[0]["target"]
    assert sum(random_rows[0]["target"]) == pytest.approx(1)


def test_logging_cadence_and_provenance():
    agent = build_agent(3, 5, VARIANTS["logit"](batch_size=2))
    data = metadata(0, 5)
    progress = dict(steps=0, episodes=0, seconds=0.)
    rows = []
    train(agent, data, progress, 1, 3, rows.append)
    first = data["sha256"]
    assert [r["step"] for r in rows] == [3, 5]
    assert rows[0]["actor_grad"] > 0 and rows[0]["critic_grad"] > 0
    assert rows[1]["done"] and rows[1]["value"] > 0
    train(agent, data, progress, 1)
    assert first != data["sha256"]


def test_value_uses_realised_returns_even_if_reward_changes(monkeypatch):
    from tests.synthetic_envs import DelayedExecutionEnv

    step = DelayedExecutionEnv.step

    def zero_reward(env, action):
        obs, _, done, info = step(env, action)
        return obs, 0., done, info

    monkeypatch.setattr(DelayedExecutionEnv, "step", zero_reward)
    env = Market(seed=1, length=2)
    env.reset()
    env.step(np.eye(3)[env.winners[1]])
    _, reward, _, info = env.step(np.ones(3) / 3)
    assert reward == 0 and info["value"] == pytest.approx(101.)


def test_order_and_scale_checks(checkpoint_dir):
    agent = build_agent(3, 5)
    data = metadata(0, 5)
    data["assets"].reverse()
    save(checkpoint_dir / "policy", agent, data, {})
    with pytest.raises(ValueError, match="order"):
        evaluate(checkpoint_dir / "policy")
    data["scale"][0] = 0
    with pytest.raises(ValueError, match="preprocessing"):
        save(checkpoint_dir / "policy", agent, data, {})
