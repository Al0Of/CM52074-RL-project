"""EXP-010B: configurations, convention and non-interfering instrumentation."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
import torch

from experiments import exp010b as X
from experiments import levels009 as lv
from experiments import levels010 as L
from scripts.PPO import PPOConfig, build_ppo_agent


def test_configurations_change_only_concentration_and_gradient_limit():
    base = asdict(PPOConfig(seed=1))
    expected = {"A": (None, .5), "B": (40.0, .5), "C": (None, 5.0), "D": (40.0, 5.0)}
    for name, (kappa, limit) in expected.items():
        c = asdict(X.config(name, 1))
        assert c["kappa_init"] == kappa and c["max_grad_norm"] == limit
        assert {k: v for k, v in c.items() if k not in ("kappa_init", "max_grad_norm")} == \
               {k: v for k, v in base.items() if k not in ("kappa_init", "max_grad_norm")}
    assert X.config("A", 0) == L.config(0)                   # A is EXP-010 exactly


def test_total_concentration_convention_and_identical_networks():
    agents = {n: build_ppo_agent(lv.N, lv.F, X.config(n, 0), state="holdings") for n in X.CONFIGS}
    assert float(agents["A"].actor.kappa().detach()) == pytest.approx(399, rel=1e-6)
    assert float(agents["B"].actor.kappa().detach()) == pytest.approx(40, rel=1e-6)
    state = L.make_env(1, 0, 0, "signal").reset()
    batch = agents["A"].batch([state])
    for n, a in agents.items():
        alpha = a.actor(batch)
        assert alpha.sum().item() == pytest.approx(float(a.actor.kappa().detach()), rel=1e-5)   # alpha = kappa * mean
        for p, q in zip(a.actor.base.parameters(), agents["A"].actor.base.parameters()):
            assert torch.equal(p, q)
        for p, q in zip(a.value.parameters(), agents["A"].value.parameters()):
            assert torch.equal(p, q)
    m_a = agents["A"].actor(batch) / 399.0001
    m_b = agents["B"].actor(batch) / float(agents["B"].actor.kappa().detach())
    assert torch.allclose(m_a / m_a.sum(), m_b / m_b.sum(), atol=1e-6)        # same initial mean


def plain_training(name, steps):
    """The levels010 training loop without instrumentation."""
    torch.set_num_threads(1)
    agent = build_ppo_agent(lv.N, lv.F, X.config(name, 0), state="holdings")
    t, episode, rewards = 0, 0, []
    while t < steps:
        env = L.make_env(1, 0, episode, "signal")
        s, done = env.reset(), False
        while not done and t < steps:
            a, logp = agent.sample_action(s)
            s2, r, done, _ = env.step(a)
            agent.record(s, a, logp, r, s2, end=done)
            t, s = t + 1, s2
            rewards.append(r)
            if agent.ready():
                agent.update()
        episode += 1
    return agent, rewards


@pytest.mark.parametrize("name", ["A", "D"])
def test_instrumentation_does_not_change_training(tmp_path, name):
    agent = X.train((name, 1, "signal", 0), steps=1500, out=tmp_path / name, evaluate=False)
    plain, rewards = plain_training(name, 1500)
    for p, q in zip(agent.actor.parameters(), plain.actor.parameters()):
        assert torch.equal(p, q)
    for p, q in zip(agent.value.parameters(), plain.value.parameters()):
        assert torch.equal(p, q)
    log = pd.read_csv(tmp_path / name / "steps.csv.gz")
    assert np.array_equal(log.reward.to_numpy(), np.array(rewards))
    u = pd.read_csv(tmp_path / name / "updates.csv")
    limit = X.config(name, 0).max_grad_norm
    assert len(u) == 3
    assert (u.clipped_grad_norm <= limit * (1 + 1e-5)).all()
    assert (u.actor_displacement > 0).all()
    assert (u.actor_displacement <= u.param_update_norm_sum * (1 + 1e-6)).all()   # triangle inequality
    assert u[["sampled_sd", "analytic_sd", "mean_change_half_l1", "advantage_deviation_corr"]].notna().all().all()


def test_step_meter_measures_the_actual_parameter_change():
    agent = build_ppo_agent(lv.N, lv.F, X.config("C", 0), state="holdings")
    meter = X.StepMeter(agent)
    p = next(agent.actor.parameters())
    p.grad = torch.ones_like(p)
    for q in list(agent.actor.parameters())[1:]:
        q.grad = torch.zeros_like(q)
    before = X.flat(agent.actor)
    agent.actor_optimizer.step()
    change = float((X.flat(agent.actor) - before).norm())
    assert meter.rows[0]["param_update_norm"] == pytest.approx(change, rel=1e-6)
    assert meter.rows[0]["clipped_grad_norm"] == pytest.approx(float(p.numel()) ** .5, rel=1e-6)


def test_executing_regime_respects_delay_and_episodes():
    rows = [dict(regime=r, episode=e) for r, e in [(1, 0), (2, 0), (0, 0), (3, 1), (4, 1)]]
    assert np.array_equal(X.executing_regime(rows, 0), [1, 2, 0, 3, 4])
    out = X.executing_regime(rows, 1)
    assert np.array_equal(out[:2], [2, 0]) and np.isnan(out[2]) and out[3] == 4 and np.isnan(out[4])
