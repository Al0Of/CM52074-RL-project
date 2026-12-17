"""Synthetic tests of the TD3 mechanisms in scripts/TD3.py: twin critics,
delayed updates and target-policy smoothing (logit and projection).

No market data, no tradingenv. Run: python -m pytest tests/test_td3_mechanisms.py
"""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.TD3 import (AgentConfig, NonFiniteValueError, build_agent, project_simplex, run_episode,
                         scores_to_weights)
from tests.synthetic_envs import ConstantRewardEnv
from tests.test_td3_agent import FEAT, O, W, fill_buffer, max_change, params, random_states

SMOOTHING = ("logit", "projection")


def make(config_name="td3", smoothing="logit", **overrides):
    overrides = {"seed": 0, "batch_size": 8, **overrides}
    if config_name == "td3":
        config = AgentConfig.td3(smoothing, **overrides)
    else:
        config = getattr(AgentConfig, config_name)(**overrides)
    agent = build_agent(num_assets=O, num_features=FEAT, config=config)
    fill_buffer(agent)
    return agent


def sample(agent, n=8):
    return agent.replay_buffer.sample(n)


# -- configuration ------------------------------------------------------------------
def test_presets_set_the_documented_switches():
    ddpg, twin = AgentConfig.ddpg(), AgentConfig.twin_ddpg()
    td3_l, td3_p = AgentConfig.td3("logit"), AgentConfig.td3("projection")
    assert (ddpg.num_critics, ddpg.policy_delay, ddpg.target_smoothing) == (1, 1, "none")
    assert ddpg == AgentConfig()
    assert (twin.num_critics, twin.policy_delay, twin.target_smoothing) == (2, 1, "none")
    assert (td3_l.num_critics, td3_l.policy_delay, td3_l.target_smoothing) == (2, 2, "logit")
    assert (td3_l.target_noise_std, td3_l.target_noise_clip) == (0.2, 0.5)
    assert (td3_p.target_smoothing, td3_p.target_noise_std, td3_p.target_noise_clip) == ("projection", 0.025, 0.0625)
    with pytest.raises(ValueError):
        AgentConfig.td3("none")


# -- twin critics -----------------------------------------------------------------
def test_twin_critics_are_independent_and_share_the_ddpg_actor_and_critic_1():
    twin, ddpg = make("twin_ddpg"), make("ddpg")
    c1, c2 = twin.critics
    random_init = [(a, b) for a, b in zip(c1.parameters(), c2.parameters()) if a.unique().numel() > 1]
    assert len(random_init) > 0 and all(not torch.equal(a, b) for a, b in random_init)  # constant inits (LayerNorm, biases) match by design
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(c1.parameters(), c2.parameters()))
    for online, target in zip(twin.critics, twin.critic_targets):     # each target starts as its own critic
        assert all(torch.equal(a, b) for a, b in zip(online.parameters(), target.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(twin.actor.parameters(), ddpg.actor.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(c1.parameters(), ddpg.critics[0].parameters()))


def test_both_critics_are_updated():
    agent = make("twin_ddpg")
    before = [params(c) for c in agent.critics]
    agent.update()
    assert all(max_change(b, c) > 0 for b, c in zip(before, agent.critics))


def test_target_is_the_minimum_of_the_two_target_critics():
    agent = make("twin_ddpg", gamma=0.9)
    _, _, rewards, next_states, _ = sample(agent)
    terminals = torch.tensor([1, 0] * 4, dtype=torch.float32)
    targets = agent.compute_targets(rewards, next_states, terminals)
    with torch.no_grad():
        a_next = scores_to_weights(agent.actor_target(next_states))
        q1, q2 = (c(next_states, a_next) for c in agent.critic_targets)
    expected = rewards + 0.9 * (1 - terminals) * torch.minimum(q1, q2)
    torch.testing.assert_close(targets, expected, rtol=0, atol=0)
    assert not targets.requires_grad


@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_both_target_critics_see_the_same_smoothed_action(smoothing):
    agent = make("td3", smoothing, target_noise_std=0.3, target_noise_clip=0.6)
    seen = []
    hooks = [c.register_forward_hook(lambda m, inputs, out: seen.append(inputs[1].clone()))
             for c in agent.critic_targets]
    _, _, rewards, next_states, terminals = sample(agent)
    agent.compute_targets(rewards, next_states, terminals)
    for h in hooks:
        h.remove()
    assert len(seen) == 2 and torch.equal(seen[0], seen[1])
    with torch.no_grad():
        unsmoothed = scores_to_weights(agent.actor_target(next_states))
    assert (seen[0] - unsmoothed).abs().max() > 1e-3           # the shared action is the smoothed one


def test_both_critics_are_trained_against_the_same_target(monkeypatch):
    agent = make("td3", "projection")
    captured, real = [], F.mse_loss
    monkeypatch.setattr(F, "mse_loss", lambda pred, target: captured.append(target) or real(pred, target))
    agent.update()
    assert len(captured) == 2 and captured[0] is captured[1] and not captured[0].requires_grad


def test_actor_gradient_comes_from_critic_1_only():
    agent = make("twin_ddpg")
    states, *_ = sample(agent)
    actor_copy, c1, c2 = copy.deepcopy(agent.actor), copy.deepcopy(agent.critics[0]), copy.deepcopy(agent.critics[1])
    critic2_before = params(agent.critics[1])
    agent.update_actor(states)

    def manual_grads(critic):
        actor = copy.deepcopy(actor_copy)
        (-critic(states, scores_to_weights(actor(states))).mean()).backward()
        return [p.grad for p in actor.parameters()]

    for got, want in zip((p.grad for p in agent.actor.parameters()), manual_grads(c1)):
        torch.testing.assert_close(got, want)
    differs = any(not torch.allclose(g, w) for g, w in zip((p.grad for p in agent.actor.parameters()),
                                                           manual_grads(c2)))
    assert differs                                              # critic 2 would give a different gradient
    assert all(p.grad is None for p in agent.critics[1].parameters())
    assert max_change(critic2_before, agent.critics[1]) == 0


# -- delayed updates ----------------------------------------------------------------
def test_update_counts_follow_the_policy_delay():
    agent = make("td3", policy_delay=3)
    actor_trace = []
    for _ in range(10):
        before = params(agent.actor)
        agent.update()
        actor_trace.append(max_change(before, agent.actor) > 0)
    assert agent.update_counts() == {"critic": 10, "actor": 3, "target": 3}
    assert actor_trace == [i % 3 == 2 for i in range(10)]   # actor moves on critic updates 3, 6, 9


def test_skipped_updates_are_not_counted():
    agent = build_agent(O, FEAT, AgentConfig.td3("logit", seed=0, batch_size=64))
    fill_buffer(agent, n=10)
    assert all(agent.update() is None for _ in range(5))
    assert agent.update_counts() == {"critic": 0, "actor": 0, "target": 0}


def test_target_networks_soft_update_exactly_on_the_delayed_schedule():
    agent = make("td3", tau=0.25)
    nets = lambda: (agent.actor_target, *agent.critic_targets)
    online = lambda: (agent.actor, *agent.critics)
    start = [params(n) for n in nets()]
    agent.update()                                              # critic update 1: no target update
    assert all(max_change(s, n) == 0 for s, n in zip(start, nets()))
    agent.update()                                              # critic update 2: soft update
    for old, target, source in zip(start, nets(), online()):
        for o, t, p in zip(old, target.parameters(), source.parameters()):
            torch.testing.assert_close(t, 0.75 * o + 0.25 * p.detach())


# -- target smoothing ---------------------------------------------------------------
def test_projection_is_the_validated_exp002_implementation():
    path = Path(__file__).resolve().parents[1] / "research" / "individual" / "investigation_02_target_smoothing.py"
    spec = importlib.util.spec_from_file_location("exp002", path)
    exp002 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp002)
    g = torch.Generator().manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        v = torch.randn(500, O, generator=g, dtype=dtype) * 0.5
        assert torch.equal(project_simplex(v), exp002.project_simplex(v))


@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_smoothed_actions_are_feasible(smoothing):
    agent = make("td3", smoothing, target_noise_std=2.0, target_noise_clip=5.0)
    g = torch.Generator().manual_seed(1)
    scores = torch.cat([torch.randn(200, O, generator=g) * s for s in (0.0, 1.0, 10.0, 50.0)])
    a = agent.target_action(scores)
    assert a.shape == scores.shape and torch.isfinite(a).all()
    assert (a >= 0).all() and torch.allclose(a.sum(-1), torch.ones(len(a)), atol=1e-5, rtol=0)


def test_target_noise_is_clipped_gaussian():
    agent = make("td3", "logit", target_noise_std=1.0, target_noise_clip=0.3)
    replay = torch.Generator().manual_seed(agent.target_noise_generator.initial_seed())
    noise = agent.target_noise((5000, O))
    raw = torch.randn((5000, O), generator=replay)
    assert torch.equal(noise, raw.clamp(-0.3, 0.3))
    assert noise.abs().max().item() == pytest.approx(0.3) and (noise.abs() < 0.3).any()


@pytest.mark.parametrize("smoothing", SMOOTHING)
@pytest.mark.parametrize("zero", [{"target_noise_std": 0.0, "target_noise_clip": 0.5},
                                  {"target_noise_std": 0.5, "target_noise_clip": 0.0},
                                  {"target_noise_std": 0.0, "target_noise_clip": 0.0}],
                         ids=["std0", "clip0", "both0"])
def test_zero_noise_bypasses_smoothing_exactly(smoothing, zero):
    """Zero std or clip switches smoothing off: bitwise the unsmoothed target, no noise drawn,
    and (for projection) no projection rounding."""
    smoothed, plain = make("td3", smoothing, **zero), make("twin_ddpg", policy_delay=2)
    assert not smoothed.smoothing_active
    _, _, rewards, next_states, terminals = sample(smoothed)
    rng_before = smoothed.target_noise_generator.get_state()
    got = smoothed.compute_targets(rewards, next_states, terminals)
    assert torch.equal(got, plain.compute_targets(rewards, next_states, terminals))
    assert torch.equal(rng_before, smoothed.target_noise_generator.get_state())
    scores = torch.randn(16, O, generator=torch.Generator().manual_seed(4)) * 30   # saturated rows too
    assert torch.equal(smoothed.target_action(scores), scores_to_weights(scores))


@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_zero_noise_training_matches_unsmoothed_training_bitwise(smoothing):
    def run(agent):
        for _ in range(6):
            agent.update()
        return [p.detach().clone() for m in (agent.actor, agent.critics, agent.critic_targets) for p in m.parameters()]
    smoothed = run(make("td3", smoothing, target_noise_std=0.0, target_noise_clip=0.0))
    plain = run(make("twin_ddpg", policy_delay=2))
    assert all(torch.equal(a, b) for a, b in zip(smoothed, plain))


@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_smoothing_is_batch_independent(smoothing):
    agent = make("td3", smoothing, target_noise_std=0.3, target_noise_clip=0.6)
    g = torch.Generator().manual_seed(2)
    scores, noise = torch.randn(32, O, generator=g) * 3, torch.randn(32, O, generator=g)
    agent.target_noise = lambda shape: noise
    batched = agent.target_action(scores)
    rows = []
    for i in range(32):
        agent.target_noise = lambda shape, i=i: noise[i:i + 1]
        rows.append(agent.target_action(scores[i:i + 1]))
    assert torch.equal(batched, torch.cat(rows))


@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_training_is_reproducible(smoothing):
    def run():
        agent = make("td3", smoothing)
        for _ in range(6):
            agent.update()
        return [p.detach().clone() for m in (agent.actor, agent.critics, agent.critic_targets) for p in m.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(run(), run()))


def test_exploration_noise_is_independent_of_target_smoothing():
    with_smoothing, without = make("td3", "logit"), make("twin_ddpg", policy_delay=2)
    state = random_states(1, seed=5)[0]
    _, _, rewards, next_states, terminals = sample(with_smoothing)
    for _ in range(5):
        with_smoothing.compute_targets(rewards, next_states, terminals)    # draws smoothing noise
        np.testing.assert_array_equal(with_smoothing.select_action(state, noise=True),
                                      without.select_action(state, noise=True))


@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_smoothing_is_not_used_for_acting_or_actor_updates(smoothing):
    agent = make("td3", smoothing, target_noise_std=0.5, target_noise_clip=1.0)
    state = random_states(1, seed=6)[0]
    rng_before = agent.target_noise_generator.get_state()
    acted = agent.select_action(state, noise=False)
    with torch.no_grad():
        expected = scores_to_weights(agent.actor(agent.replay_buffer.state_to_tensor(state))).squeeze(0)
    np.testing.assert_array_equal(acted, expected.numpy())
    states, *_ = sample(agent)
    agent.update_actor(states)
    assert torch.equal(rng_before, agent.target_noise_generator.get_state())


def test_ddpg_never_draws_smoothing_noise():
    agent = make("ddpg")
    rng_before = agent.target_noise_generator.get_state()
    for _ in range(4):
        agent.update()
    assert torch.equal(rng_before, agent.target_noise_generator.get_state())
    assert agent.update_counts() == {"critic": 4, "actor": 4, "target": 4}


# -- non-finite safeguards added after the TD3 review --------------------------------
def _force_output(module, value):
    return module.register_forward_hook(lambda _m, _i, out: torch.full_like(out, value))


@pytest.mark.parametrize("bad_critic", [0, 1])
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -float("inf")])
def test_each_target_critic_is_checked_before_the_minimum(bad_critic, bad):
    """+inf in one critic would be hidden by min(); it must be reported, naming the critic."""
    agent = make("twin_ddpg")
    _force_output(agent.critic_targets[bad_critic], bad)
    critic_before = params(agent.critics)
    with pytest.raises(NonFiniteValueError, match=f"target critic {bad_critic + 1} estimates"):
        agent.update()
    assert max_change(critic_before, agent.critics) == 0
    assert agent.update_counts() == {"critic": 0, "actor": 0, "target": 0}


FLOAT_FIELDS = ("gamma", "tau", "actor_lr", "critic_lr", "inverse_temperature", "exploration_std")


@pytest.mark.parametrize("field", FLOAT_FIELDS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_hyperparameters_are_rejected(field, bad):
    with pytest.raises(ValueError, match=field):
        AgentConfig(**{field: bad})


@pytest.mark.parametrize("field", ["target_noise_std", "target_noise_clip"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("smoothing", SMOOTHING)
def test_non_finite_smoothing_settings_are_rejected(field, bad, smoothing):
    with pytest.raises(ValueError, match=field):
        AgentConfig.td3(smoothing, **{field: bad})


def test_non_positive_learning_rates_are_rejected():
    for kwargs in ({"actor_lr": 0.0}, {"critic_lr": -1e-3}):
        with pytest.raises(ValueError, match="lr"):
            AgentConfig(**kwargs)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_non_finite_or_negative_exploration_std_is_rejected_at_runtime(bad):
    agent = make("ddpg")
    with pytest.raises(ValueError, match="exploration std"):
        agent.set_exploration_std(bad)
    assert agent.exploration_std == agent.config.exploration_std


def test_non_finite_actions_are_rejected_even_when_scores_are_finite():
    """Finite scores times a large inverse temperature overflow to inf; softmax then gives NaN."""
    agent = make("ddpg", inverse_temperature=1e10)
    agent.actor.register_forward_hook(lambda _m, _i, out: out * 1e30)
    with pytest.raises(NonFiniteValueError, match="action"):
        agent.select_action(random_states(1)[0], noise=False)


class _NaNRewardEnv(ConstantRewardEnv):
    def step(self, action):
        obs, _reward, done, info = super().step(action)
        return obs, float("nan") if self.t == 2 else 1.0, done, info


@pytest.mark.parametrize("train", [False, True], ids=["evaluation", "training"])
def test_non_finite_episode_rewards_are_rejected(train):
    agent = make("ddpg", batch_size=10_000)
    stored_before = len(agent.replay_buffer)
    with pytest.raises(NonFiniteValueError, match="reward"):
        run_episode(_NaNRewardEnv(O, FEAT, W, length=5), agent, train=train)
    assert len(agent.replay_buffer) == stored_before + (1 if train else 0)   # step 1 only
