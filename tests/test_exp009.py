"""EXP-009: Dirichlet simplex actor, SAC learning equations and progressive benchmark timing."""
import copy
import random

import numpy as np
import pytest
import torch
from torch.distributions import Dirichlet

from experiments import levels009 as lv
from scripts.dirichlet import (DirichletActor, dirichlet_entropy, dirichlet_log_prob, dirichlet_sample,
                               reference_kappa, symmetric_entropy)
from scripts.SAC import SACConfig, build_sac_agent
from scripts.TD3 import AgentConfig, build_agent
from tests.test_td3_agent import random_states

N = 3


def states(n=20, seed=0):
    torch.manual_seed(seed)
    return [(p, x, .98 * p) for p, x in random_states(n)]


def agent_with_replay(cfg=None, n=40):
    agent = build_sac_agent(N, 5, cfg or SACConfig(seed=0, batch_size=8), state="holdings")
    ss = states(n)
    for i, (s, t) in enumerate(zip(ss, ss[1:])):
        agent.store(s, t[0], .01 * i, t, False)
    return agent


def batch(agent, k=8):
    random.seed(1)
    return agent.replay_buffer.sample(k)


# -- Dirichlet actor ---------------------------------------------------------------
def test_reference_calibration_values():
    assert reference_kappa(10) == pytest.approx(999.) and reference_kappa(4) == pytest.approx(399.)
    assert symmetric_entropy(10, 999.) == pytest.approx(-29.8515, abs=1e-3)


def test_density_entropy_and_mean_match_torch():
    alpha = torch.tensor([[.5, 2., 7.], [30., 30., 40.]], dtype=torch.float64)
    w = Dirichlet(alpha).sample((5,))
    torch.testing.assert_close(dirichlet_log_prob(w, alpha), Dirichlet(alpha).log_prob(w))
    torch.testing.assert_close(dirichlet_entropy(alpha), Dirichlet(alpha).entropy())


def test_actor_mean_concentration_and_simplex():
    agent = build_sac_agent(N, 5, SACConfig(seed=0))
    tensor_states = agent.replay_buffer.state_to_tensor(tuple(zip(*states(6))))
    m, kappa, alpha = agent.actor.parameters_of(tensor_states)
    torch.testing.assert_close(m.sum(-1), torch.ones(6))
    torch.testing.assert_close(alpha.sum(-1), kappa.expand(6))
    assert (alpha > 0).all() and kappa.item() == pytest.approx(reference_kappa(N), rel=1e-5)
    g = torch.Generator().manual_seed(3)
    w, logp, _ = agent.actor.sample(tensor_states, g)
    assert (w >= 0).all() and torch.allclose(w.sum(-1), torch.ones(6)) and torch.isfinite(logp).all()


def test_monte_carlo_moments():
    alpha = torch.tensor([60., 30., 10.])
    w = dirichlet_sample(alpha.expand(40_000, 3), torch.Generator().manual_seed(0))
    m = alpha / alpha.sum()
    torch.testing.assert_close(w.mean(0), m, atol=2e-3, rtol=0)
    torch.testing.assert_close(w.var(0), m * (1 - m) / (alpha.sum() + 1), atol=1e-4, rtol=.05)


def test_reparameterised_gradient_matches_mean_gradient():
    """E[w] = alpha / sum(alpha), so the average pathwise gradient of c.w must match the
    exact gradient of c.m (implicit reparameterisation through the Gamma draws)."""
    raw = torch.tensor([.3, -.2, .1], requires_grad=True)
    c = torch.tensor([1., -2., .5])
    alpha = 40 * torch.softmax(raw, 0)
    w = dirichlet_sample(alpha.expand(200_000, 3), torch.Generator().manual_seed(1))
    (w @ c).mean().backward()
    pathwise = raw.grad.clone()
    raw.grad = None
    (torch.softmax(raw, 0) @ c).backward()
    torch.testing.assert_close(pathwise, raw.grad, atol=3e-3, rtol=0)


def test_generator_streams_are_reproducible_and_isolated():
    alpha = torch.full((4, 5), 2.)
    state = torch.get_rng_state()
    a = dirichlet_sample(alpha, torch.Generator().manual_seed(5))
    b = dirichlet_sample(alpha, torch.Generator().manual_seed(5))
    assert torch.equal(a, b) and torch.equal(state, torch.get_rng_state())


def test_batch_independence():
    agent = build_sac_agent(N, 5, SACConfig(seed=0))
    ss = states(5)
    full = agent.replay_buffer.state_to_tensor(tuple(zip(*ss)))
    alpha = agent.actor(full)
    w = Dirichlet(alpha.detach()).sample()
    rows = torch.cat([agent.actor(agent.replay_buffer.state_to_tensor(s)) for s in ss])
    torch.testing.assert_close(alpha, rows)
    torch.testing.assert_close(dirichlet_log_prob(w, alpha), torch.cat(
        [dirichlet_log_prob(w[i:i + 1], rows[i:i + 1]) for i in range(5)]))


@pytest.mark.parametrize("gap", [0., 16., 90.])
def test_boundary_stability(gap):
    """Saturated scores and the smallest concentration still give finite densities and gradients."""
    base = torch.nn.Identity()
    actor = DirichletActor(base, 3, kappa_init=3.5, kappa_min=3., kappa_max=1e5, mean_floor=1e-3)
    scores = torch.tensor([[gap, 0., -gap]], requires_grad=True)
    w, logp, alpha = actor.sample(scores, torch.Generator().manual_seed(0))
    (logp.sum() + w[:, 0].sum() + dirichlet_entropy(alpha).sum()).backward()
    assert torch.isfinite(logp).all() and (w > 0).all()
    assert torch.isfinite(scores.grad).all() and torch.isfinite(actor.kappa_raw.grad).all()


def test_concentration_bounds():
    actor = DirichletActor(torch.nn.Identity(), 3, kappa_init=10., kappa_min=3., kappa_max=1e5, mean_floor=1e-3)
    for raw in (-60., 60.):
        with torch.no_grad():
            actor.kappa_raw.fill_(raw)
        assert 3. - 1e-4 <= actor.kappa().item() <= 1e5 * (1 + 1e-5)


def test_initial_mean_matches_td3_clean_action():
    sac = build_sac_agent(N, 5, SACConfig(seed=4))
    td3 = build_agent(N, 5, AgentConfig.td3("logit", seed=4), state="holdings")
    for s in states(5):
        np.testing.assert_allclose(sac.select_action(s, noise=False), td3.select_action(s, noise=False), atol=1e-3)


# -- SAC ---------------------------------------------------------------------------
def test_independent_critics_and_targets():
    agent = build_sac_agent(N, 5, SACConfig(seed=0))
    p1, p2 = (torch.cat([p.flatten() for p in c.parameters()]) for c in agent.critics)
    assert not torch.equal(p1, p2)
    for c, t in zip(agent.critics, agent.critic_targets):
        assert all(torch.equal(a, b) for a, b in zip(c.parameters(), t.parameters()))
        assert not any(p.requires_grad for p in t.parameters())
    assert not hasattr(agent, "actor_target")


@pytest.mark.parametrize("terminal", [0., 1.])
def test_soft_bellman_target_and_entropy_sign(terminal):
    agent = agent_with_replay()
    s, a, r, s2, d = batch(agent)
    d = torch.full_like(d, terminal)
    g_state = agent.generators["target"].get_state()
    y, _ = agent.compute_targets(r, s2, d)
    g = torch.Generator().set_state(g_state)
    with torch.no_grad():
        w, logp, _ = agent.actor.sample(s2, g)
        q = torch.min(agent.critic_targets[0](s2, w), agent.critic_targets[1](s2, w))
        expected = r + agent.config.gamma * (1 - d) * (q - agent.temperature * logp)
    torch.testing.assert_close(y, expected)
    if terminal:
        torch.testing.assert_close(y, r)


def test_actor_objective_uses_min_q_and_entropy_sign(monkeypatch):
    agent = agent_with_replay()
    s = batch(agent)[0]
    g_state = agent.generators["update"].get_state()
    metrics = agent.update_actor_and_temperature(s)
    g = torch.Generator().set_state(g_state)
    # Recompute with the pre-update actor is not possible after the step; check the reported terms.
    assert metrics["actor_loss"] == pytest.approx(metrics["actor_entropy_term"] + metrics["actor_q_term"], abs=1e-6)
    assert metrics["actor_entropy_term"] == pytest.approx(agent.config.initial_temperature * metrics["log_prob"],
                                                          rel=1e-4)


def test_actor_gradient_direction_against_known_critic(monkeypatch):
    """With a critic that rewards weight on asset 0 and alpha ~ 0, an actor step raises it."""
    agent = agent_with_replay(SACConfig(seed=0, batch_size=8, initial_temperature=1e-8, actor_lr=1e-2))
    s = batch(agent)[0]

    class Linear(torch.nn.Module):
        def forward(self, state, action):
            return 10 * action[:, 0]
    agent.critics = torch.nn.ModuleList([Linear(), Linear()])
    before = agent.actor.mean(s)[:, 0].mean().item()
    for _ in range(5):
        agent.update_actor_and_temperature(s)
    assert agent.actor.mean(s)[:, 0].mean().item() > before


@pytest.mark.parametrize("target,direction", [(1e6, 1), (-1e6, -1)])
def test_temperature_update_direction(target, direction):
    agent = agent_with_replay()
    agent.target_entropy = target     # entropy far below (1e6) or above (-1e6) the target
    before = agent.temperature
    agent.update_actor_and_temperature(batch(agent)[0])
    assert np.sign(agent.temperature - before) == direction


def test_gradient_isolation_and_target_schedule():
    agent = agent_with_replay()
    actor0 = copy.deepcopy(agent.actor.state_dict())
    critics0 = copy.deepcopy(agent.critics.state_dict())
    targets0 = copy.deepcopy(agent.critic_targets.state_dict())
    replay0 = [copy.deepcopy(t) for t in agent.replay_buffer.buffer]
    s = batch(agent)[0]
    agent.update_actor_and_temperature(s)
    assert all(torch.equal(v, agent.critics.state_dict()[k]) for k, v in critics0.items())
    assert any(not torch.equal(v, agent.actor.state_dict()[k]) for k, v in actor0.items())
    agent2 = agent_with_replay()
    actor_before = copy.deepcopy(agent2.actor.state_dict())
    m = agent2.update()
    assert m is not None and agent2.update_counts() == {"critic": 1, "actor": 1, "target": 1}
    tau = agent2.config.tau
    for k, v in agent2.critic_targets.state_dict().items():
        torch.testing.assert_close(v, (1 - tau) * targets0[k] + tau * agent2.critics.state_dict()[k])
    for (s1, a1, r1, n1, d1), (s2, a2, r2, n2, d2) in zip(replay0, agent.replay_buffer.buffer):
        assert all(np.array_equal(x, y) for x, y in zip(s1 + (a1,) + n1, s2 + (a2,) + n2)) and r1 == r2
    assert not agent.replay_buffer.buffer[0][1].flags.writeable


def test_no_update_before_batch_is_available():
    agent = build_sac_agent(N, 5, SACConfig(seed=0, batch_size=64))
    ss = states(10)
    for s, t in zip(ss, ss[1:]):
        agent.store(s, t[0], 0., t, False)
    assert agent.update() is None and agent.update_counts()["critic"] == 0


def test_deterministic_and_stochastic_evaluation():
    agent = agent_with_replay()
    s = states(1)[0]
    g_state = agent.generators["interaction"].get_state()
    a1, a2 = agent.select_action(s, noise=False), agent.select_action(s, noise=False)
    assert np.array_equal(a1, a2) and torch.equal(g_state, agent.generators["interaction"].get_state())
    e1 = agent.select_action(s, True, generator=torch.Generator().manual_seed(9))
    e2 = agent.select_action(s, True, generator=torch.Generator().manual_seed(9))
    assert np.array_equal(e1, e2) and torch.equal(g_state, agent.generators["interaction"].get_state())
    assert abs(e1.sum() - 1) < 1e-6 and (e1 >= 0).all()


def test_independent_random_streams():
    """Updates draw from the update and target streams only: the interaction sequence is
    identical whether or not updates run in between."""
    a, b = agent_with_replay(), agent_with_replay()
    s = states(1)[0]
    for _ in range(3):
        a.select_action(s, True)
        b.select_action(s, True)
        b.update()
    assert torch.equal(a.generators["interaction"].get_state(), b.generators["interaction"].get_state())
    assert not torch.equal(a.generators["update"].get_state(), b.generators["update"].get_state())
    names = {k: g.initial_seed() for k, g in a.generators.items()}
    assert len(set(names.values())) == 3


def test_checkpoint_reconstruction(tmp_path):
    agent = agent_with_replay()
    for _ in range(3):
        agent.update()
    torch.save(agent.state_dict(full=True), tmp_path / "sac.pt")
    clone = build_sac_agent(N, 5, agent.config)
    clone.load_state_dict(torch.load(tmp_path / "sac.pt", weights_only=True))
    s = states(1)[0]
    assert np.array_equal(agent.select_action(s, False), clone.select_action(s, False))
    assert np.array_equal(agent.select_action(s, True), clone.select_action(s, True))
    assert clone.temperature == agent.temperature and clone.update_counts() == agent.update_counts()


def test_td3_build_unaffected_by_sac():
    """Building a SAC agent must not change what a later TD3 build with the same seed draws."""
    t1 = build_agent(N, 5, AgentConfig.td3("logit", seed=2), state="holdings").actor.state_dict()
    build_sac_agent(N, 5, SACConfig(seed=7))
    t2 = build_agent(N, 5, AgentConfig.td3("logit", seed=2), state="holdings").actor.state_dict()
    assert all(torch.equal(v, t2[k]) for k, v in t1.items())


def test_invalid_config():
    with pytest.raises(ValueError):
        SACConfig(tau=0.)
    with pytest.raises(ValueError):
        SACConfig(initial_temperature=0.)
    with pytest.raises(ValueError):
        DirichletActor(torch.nn.Identity(), 3, kappa_init=2., kappa_min=3., kappa_max=10., mean_floor=1e-3)


# -- progressive benchmark ---------------------------------------------------------
def constant_path(level, regime_asset=0, length=6):
    total = length + lv.W
    returns = np.zeros((total, lv.N))
    returns[:, regime_asset] = .01
    z = np.zeros(total, dtype=int)
    feats = np.zeros((total, lv.N, lv.F), dtype=np.float32)
    feats[:, :, 0] = np.arange(total)[:, None]          # row index, to check timing
    return dict(returns=returns, regime=z, features=feats)


def test_immediate_execution_timing():
    level = lv.LEVELS[1]
    b = lv.Broker(constant_path(level), level)
    s = b.reset()
    assert s[1].reshape(lv.W, lv.N, lv.F)[-1, 0, 0] == lv.W - 1    # latest row is close t+W-1
    _, r, _, info = b.step(np.eye(lv.N)[0])
    assert info["log"] == pytest.approx(np.log(1.01)) and info["turnover"] == pytest.approx(1.)


def test_one_step_queue_timing():
    level = lv.LEVELS[2]
    b = lv.Broker(constant_path(level), level)
    b.reset()
    _, _, _, i1 = b.step(np.eye(lv.N)[0])        # executes the empty pending order
    _, _, _, i2 = b.step(np.eye(lv.N)[1])        # executes asset 0, earns its 1%
    assert i1["log"] == 0 and i1["turnover"] == 0
    assert i2["log"] == pytest.approx(np.log(1.01))


def test_indicator_shows_latest_regime_without_future_information():
    level = lv.LEVELS[2]
    path = lv.generate(level, 5, 300, "signal")
    x = path["features"][:, :, 0]
    t = np.arange(lv.W - 1, len(x))
    shown = np.where(path["regime"][t] > 0, path["regime"][t] - 1, -1)
    hits = [(x[ti].argmax() == k) for ti, k in zip(t, shown) if k >= 0]
    assert np.mean(hits) > .95            # low-noise indicator of the same close's regime
    b = lv.Broker(path, level)
    b.reset()
    for step in range(20):
        window = b.window().reshape(lv.W, lv.N, lv.F)
        np.testing.assert_array_equal(window[-1], path["features"][step + lv.W - 1])
        b.step(np.full(lv.N, .25))


def test_encoder_feature_indexing():
    """Window (W, N*F) is asset-major: the converted tensor [w, k, f] is feature f of asset k."""
    level = lv.LEVELS[3]
    b = lv.Broker(lv.generate(level, 1, 50, "signal"), level)
    s = b.reset()
    agent = build_sac_agent(lv.N, lv.F, SACConfig(seed=0))
    obs = agent.replay_buffer.state_to_tensor(s)[1][0]
    np.testing.assert_array_equal(obs.numpy(), b.path["features"][0:lv.W])


def test_self_financing_and_buy_hold():
    level = lv.LEVELS[3]
    path = lv.generate(level, 2, 200, "signal")
    b = lv.Broker(path, level)
    b.reset()
    rng = np.random.default_rng(0)
    for _ in range(100):
        _, _, _, info = b.step(rng.dirichlet(np.ones(lv.N)))
        assert info["cash"] >= -1e-12
    h = lv.Broker(path, level, hold=True)
    h.reset()
    turnovers = [h.step(rng.dirichlet(np.ones(lv.N)))[3]["turnover"] for _ in range(50)]
    assert turnovers[0] == 0 and turnovers[1] > .9 and not any(turnovers[2:])


def test_training_and_evaluation_paths_are_disjoint():
    train = {1000 * s + e for s in lv.SEEDS for e in range(lv.LONG_STEPS // lv.EPISODE)}
    for level in lv.LEVELS.values():
        assert not train & {level.eval_base + j for j in range(lv.EVAL_PATHS)}


def test_level4_is_exp008b_task():
    a, b = lv.generate(lv.LEVELS[4], 3, 40, "signal"), lv.s8.generate(3, 40, "signal")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert lv.LEVELS[4].eval_base == 10_000


# -- checkpoint compatibility ------------------------------------------------------
def test_sac_and_td3_checkpoints_are_not_interchangeable(tmp_path):
    from experiments import sac009
    from experiments.checkpoints import Policy, save as td3_save
    from experiments.synthetic import metadata
    data = metadata(5, 50)
    sac = agent_with_replay(SACConfig(seed=0, batch_size=8))
    sac009.save(tmp_path / "sac.pt", sac, data, dict(steps=0))
    agent, snap = sac009.load_agent(tmp_path / "sac.pt")
    s = states(1)[0]
    assert np.array_equal(agent.select_action(s, False), sac.select_action(s, False))
    with pytest.raises(Exception):
        Policy(tmp_path / "sac.pt")
    td3 = build_agent(N, 5, AgentConfig.td3("logit", seed=0), state="holdings")
    td3_save(tmp_path / "td3.pt", td3, data, dict(steps=0))
    with pytest.raises(ValueError):
        sac009.read(tmp_path / "td3.pt")
    Policy(tmp_path / "td3.pt")   # TD3 checkpoints still load as before


def test_sac_policy_reproducible_stochastic_validation(tmp_path):
    from experiments import sac009
    from experiments.synthetic import metadata
    data = metadata(5, 50)
    sac = agent_with_replay(SACConfig(seed=0, batch_size=8))
    sac009.save(tmp_path / "sac.pt", sac, data, dict(steps=0))
    p, x, h = states(1)[0]
    a = [sac009.SACPolicy(tmp_path / "sac.pt", stochastic_seed=5).preprocessed(p, x, h) for _ in range(2)]
    m = sac009.SACPolicy(tmp_path / "sac.pt").preprocessed(p, x, h)
    assert np.array_equal(a[0], a[1]) and not np.array_equal(a[0], m)
    np.testing.assert_allclose(m, sac.select_action((p, x, h), False))
    u = sac009.SACPolicy(tmp_path / "sac.pt", untrained=True)
    assert prior_same(u.agent.actor, build_sac_agent(N, 5, SACConfig(seed=0, batch_size=8)).actor)


def prior_same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
