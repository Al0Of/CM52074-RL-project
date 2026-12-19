"""EXP-008B: actor-only concentration penalty on synthetic replay."""
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.checkpoints import Policy, read, resume, save
from experiments.synthetic import metadata
from scripts.TD3 import AgentConfig, build_agent, portfolio_concentration, target_turnover
from tests.test_exp008 import make

COEF = .005/.01570270184966107


def test_bounds_equal_and_concentrated():
    for n in (2, 3, 10):
        equal = torch.full((1, n), 1/n)
        torch.testing.assert_close(portfolio_concentration(equal), torch.zeros(1), atol=1e-7, rtol=0)
        torch.testing.assert_close(portfolio_concentration(torch.eye(n)), torch.ones(n))
    with pytest.raises(ValueError):
        portfolio_concentration(torch.ones(3, 1))


def test_simplex_identity_and_range():
    w = torch.distributions.Dirichlet(torch.full((10,), .3)).sample((500,))
    value = portfolio_concentration(w)
    torch.testing.assert_close(value, ((w-.1)**2).sum(-1)/.9, atol=1e-6, rtol=0)
    assert value.min() >= -1e-7 and value.max() <= 1+1e-6
    effective = 1/(w*w).sum(-1)
    torch.testing.assert_close(value, (1/effective-.1)/.9, atol=1e-6, rtol=0)


def test_permutation_and_rows():
    w = torch.softmax(torch.randn(6, 10), -1)
    torch.testing.assert_close(portfolio_concentration(w[:, torch.randperm(10)]), portfolio_concentration(w))
    rows = torch.cat([portfolio_concentration(r) for r in w.split(1)])
    assert torch.equal(rows, portfolio_concentration(w))
    assert portfolio_concentration(w).mean() == pytest.approx(rows.mean().item())


@pytest.mark.parametrize("gap", [0., 1e-5, 4., 16., 90.])
def test_gradients_finite_and_vanish_at_saturation(gap):
    x = torch.tensor([[gap, 0., -gap, 0.]], requires_grad=True)
    portfolio_concentration(x.softmax(-1)).sum().backward()
    assert torch.isfinite(x.grad).all()
    if gap == 0.:
        assert x.grad.abs().max() < 1e-7          # equal weights are the minimum
    if gap >= 16.:
        assert x.grad.abs().max() < 1e-5          # softmax saturation removes the gradient


def test_gradient_points_towards_equal_weights():
    x = torch.tensor([[1., 0., 0., 0.]], requires_grad=True)
    portfolio_concentration(x.softmax(-1)).sum().backward()
    assert x.grad[0, 0] > 0 and (x.grad[0, 1:] < 0).all()  # descent lowers the leader


def legacy_turnover(agent, states, metrics):
    """The EXP-008 actor update (e2607e2), verbatim apart from the agent reference."""
    agent.critics.requires_grad_(False)
    states = (states[0].detach(), *states[1:])
    weights = agent.policy(agent.actor(states))
    loss = -agent.critics[0](states, weights).mean()
    penalty = agent.config.turnover_lambda * target_turnover(weights, states[0]).mean()
    metrics.update(actor_q_loss=loss.item(), actor_penalty=penalty.item())
    loss = loss + penalty
    agent.actor_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    agent.actor_optimizer.step()
    agent.critics.requires_grad_(True)
    return loss.item()


@pytest.mark.parametrize("factory", [AgentConfig.ddpg, AgentConfig.td3])
def test_zero_concentration_matches_exp008(factory):
    cfg = factory(batch_size=8, turnover_lambda=COEF)
    original = make(cfg)
    original.update_actor = lambda states, metrics: legacy_turnover(original, states, metrics)
    new = make(replace(cfg, concentration_lambda=0.))
    for _ in range(8):
        rng = random.getstate()
        expected = original.update()
        random.setstate(rng)
        got = new.update()
        assert got == expected and set(got) == set(expected)
        for name in ("actor", "critics", "actor_target", "critic_targets"):
            for a, b in zip(getattr(original, name).parameters(), getattr(new, name).parameters(), strict=True):
                assert torch.equal(a, b)


def test_unregularised_metrics_unchanged():
    metrics = make(AgentConfig.td3(batch_size=8)).update()
    assert set(metrics) == {"critic_loss", "actor_loss", "target_mean"}


@pytest.mark.parametrize("turnover", [0., COEF])
def test_actor_terms_and_isolation(turnover):
    cfg = AgentConfig.td3(batch_size=8, policy_delay=1)
    plain, reg = make(cfg), make(replace(cfg, turnover_lambda=turnover, concentration_lambda=COEF))
    s, a, r, t, d = reg.replay_buffer.sample(8)
    stored = [x.clone() for x in (*s, a, r, *t, d)]
    assert torch.equal(plain.compute_targets(r, t, d), reg.compute_targets(r, t, d))
    s[0].requires_grad_()
    with torch.no_grad():
        w = reg.policy(reg.actor(s))
        q = -reg.critics[0](s, w).mean()
        conc = COEF*(((w*w).sum(-1)-1/3)/(1-1/3)).mean()
        turn = turnover*target_turnover(w, s[0].detach()).mean()
    metrics = {}
    loss = reg.update_actor(s, metrics=metrics)
    assert metrics["actor_concentration_penalty"] == pytest.approx(conc.item(), rel=1e-6)
    assert metrics["actor_turnover_penalty"] == pytest.approx(turn.item(), rel=1e-6, abs=1e-12)
    assert metrics["actor_penalty"] == pytest.approx(conc.item()+turn.item(), rel=1e-6)
    assert metrics["actor_q_loss"] == pytest.approx(q.item(), rel=1e-6)
    assert loss == pytest.approx(metrics["actor_q_loss"]+metrics["actor_penalty"], rel=1e-6)
    assert s[0].grad is None and all(p.grad is None for p in reg.critics.parameters())
    for x, y in zip((*s, a, r, *t, d), stored):
        assert torch.equal(x.detach(), y)
    for state, action, reward, nxt, done in reg.replay_buffer.buffer:  # replay stays read-only
        assert all(isinstance(v, np.ndarray) and not v.flags.writeable for v in (*state, action, *nxt))
    plain.update_actor(s)
    assert any(not torch.equal(p.grad, q.grad) for p, q in zip(plain.actor.parameters(), reg.actor.parameters()))


def test_concentration_lowers_hhi_with_flat_critic():
    """With a critic that is indifferent to the action, only the penalty moves the actor."""
    cfg = AgentConfig.td3(batch_size=8, policy_delay=1, actor_lr=1e-2, concentration_lambda=COEF)
    agent = make(cfg)
    for c in agent.critics:
        c.forward = lambda state, action: action.sum(-1, keepdim=True)*0
    s = agent.replay_buffer.sample(8)[0]
    with torch.no_grad():
        before = portfolio_concentration(agent.policy(agent.actor(s))).mean()
    for _ in range(30):
        agent.update_actor(s, metrics={})
    with torch.no_grad():
        after = portfolio_concentration(agent.policy(agent.actor(s))).mean()
    assert after < before


def test_simplex_actions_after_updates():
    agent = make(AgentConfig.td3(batch_size=8, turnover_lambda=COEF, concentration_lambda=COEF))
    for _ in range(6):
        agent.update()
    state = agent.replay_buffer.buffer[3][0]
    for noise in (False, True):
        w = agent.select_action(state, noise)
        assert w.min() >= 0 and abs(w.sum()-1) < 1e-6


def test_checkpoint_reconstruction(tmp_path):
    cfg = AgentConfig.td3(batch_size=8, turnover_lambda=COEF, concentration_lambda=COEF)
    agent = make(cfg)
    for _ in range(4):
        out = agent.update()
    assert out["actor_concentration_penalty"] > 0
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
    del old["config"]["concentration_lambda"]
    torch.save(old, path)
    assert resume(path)[0].config.concentration_lambda == 0
    np.testing.assert_array_equal(Policy(path).preprocessed(*s), expected)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_bad_coefficient(bad):
    with pytest.raises(ValueError):
        AgentConfig(concentration_lambda=bad)
