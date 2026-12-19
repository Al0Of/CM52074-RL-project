"""Actor-only turnover tests on synthetic replay."""
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.checkpoints import Policy, read, resume, save
from experiments.synthetic import metadata
from scripts.TD3 import AgentConfig, build_agent, target_turnover
from tests.test_td3_agent import random_states


def test_turnover_rows_and_reset():
    p = torch.tensor([[1., 0.]]*3 + [[0., 0.], [.2, .1]], requires_grad=True)
    w = torch.tensor([[1., 0.], [.75, .25], [0., 1.], [.4, .6], [0., 1.]], requires_grad=True)
    values = target_turnover(w, p)
    torch.testing.assert_close(values, torch.tensor([0., .25, 1., 0., 0.]))
    assert values.mean().item() == .25
    assert torch.equal(values, torch.cat([target_turnover(a, b) for a, b in zip(w.split(1), p.split(1))]))
    values.sum().backward()
    assert p.grad is None and w.grad[1].abs().sum() > 0 and not w.grad[3:].any()


@pytest.mark.parametrize("gap", [0., .00001, 16., 90.])
def test_finite_gradient(gap):
    x = torch.tensor([[gap, 0., -gap]], requires_grad=True)
    target_turnover(x.softmax(-1), torch.tensor([[0., 1., 0.]])).mean().backward()
    assert torch.isfinite(x.grad).all()


def make(cfg):
    agent = build_agent(3, 5, cfg, state="holdings")
    states = [(p, x, .98*p) for p, x in random_states(20)]
    for i, (s, t) in enumerate(zip(states, states[1:])):
        agent.store(s, t[0], .01*i, t, False)
    return agent


def legacy(agent, states):
    agent.critics.requires_grad_(False)
    loss = -agent.critics[0](states, agent.policy(agent.actor(states))).mean()
    agent.actor_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    agent.actor_optimizer.step()
    agent.critics.requires_grad_(True)
    return loss.item()


@pytest.mark.parametrize("factory", [AgentConfig.ddpg, AgentConfig.td3])
def test_zero_trajectory(factory):
    cfg = factory(batch_size=8)
    original = make(cfg)
    original.update_actor = lambda states: legacy(original, states)
    new = make(replace(cfg, turnover_lambda=0.))
    for _ in range(8):
        rng = random.getstate()
        expected = original.update()
        random.setstate(rng)
        assert new.update() == expected
        for name in ("actor", "critics", "actor_target", "critic_targets"):
            for a, b in zip(getattr(original, name).parameters(), getattr(new, name).parameters(), strict=True):
                assert torch.equal(a, b)


def test_only_actor_changes():
    cfg = AgentConfig.td3(batch_size=8)
    a, b = make(cfg), make(replace(cfg, turnover_lambda=.32))
    s, _, r, t, d = a.replay_buffer.sample(8)
    rewards = r.clone()
    assert torch.equal(a.compute_targets(r, t, d), b.compute_targets(r, t, d))
    assert torch.equal(r, rewards)
    s[0].requires_grad_()
    metrics = {}
    with torch.no_grad():
        w = b.policy(b.actor(s))
        expected = .32 * .5 * (w-s[0]).abs().sum(-1).mean()
    loss = b.update_actor(s, metrics=metrics)
    assert metrics["actor_penalty"] == pytest.approx(expected.item())
    assert loss == pytest.approx(metrics["actor_q_loss"] + metrics["actor_penalty"])
    assert s[0].grad is None
    a.update_actor(s)
    assert any(not torch.equal(p.grad, q.grad) for p, q in zip(a.actor.parameters(), b.actor.parameters()))
    assert all(p.grad is None for p in b.critics.parameters())


def test_checkpoint_and_evaluation(tmp_path):
    cfg = AgentConfig.ddpg(batch_size=8, turnover_lambda=.32)
    agent = make(cfg)
    assert agent.update()["actor_penalty"] > 0
    data = metadata(0, 8)
    data.update(assets=list("abc"), features=list("abcde"))
    path = tmp_path/"agent.pt"
    save(path, agent, data, dict(steps=8, episodes=1), full=True)
    loaded, _, _ = resume(path)
    assert loaded.config == cfg
    s = agent.replay_buffer.buffer[0][0]
    expected = agent.select_action(s, False)
    np.testing.assert_array_equal(Policy(path).preprocessed(*s), expected)
    old = read(path)
    del old["config"]["turnover_lambda"]
    torch.save(old, path)
    assert resume(path)[0].config.turnover_lambda == 0
    np.testing.assert_array_equal(Policy(path).preprocessed(*s), expected)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_bad_coefficient(bad):
    with pytest.raises(ValueError):
        AgentConfig(turnover_lambda=bad)
