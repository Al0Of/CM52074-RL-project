"""Synthetic correctness tests for the corrected single-critic DDPG in scripts/TD3.py.

No market data, no tradingenv. Run: python -m pytest tests/test_td3_agent.py
"""

import copy

import numpy as np
import pytest
import torch

from scripts.TD3 import (Agent, AgentConfig, NonFiniteValueError, UnexpectedBankruptcyError, build_agent,
                         initial_pending_action, run_episode, scores_to_weights)
from tests.synthetic_envs import ConstantRewardEnv, ScriptedEnv

O, FEAT, W = 3, 5, 7


def make_agent(**overrides) -> Agent:
    config = AgentConfig(**{"seed": 0, "batch_size": 8, **overrides})
    return build_agent(num_assets=O, num_features=FEAT, config=config)


def random_states(n, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.dirichlet(np.ones(O)).astype(np.float32),
             rng.standard_normal((W, O * FEAT)).astype(np.float32)) for _ in range(n)]


def fill_buffer(agent, n=32, terminal_every=None, seed=0):
    rng = np.random.default_rng(seed)
    states = random_states(n + 1, seed)
    for i in range(n):
        action = rng.dirichlet(np.ones(O)).astype(np.float32)
        terminal = terminal_every is not None and i % terminal_every == 0
        agent.store(states[i], action, float(rng.normal()), (action, states[i + 1][1]), terminal)


def params(module):
    return [p.detach().clone() for p in module.parameters()]


def max_change(before, module):
    return max((a - b).abs().max().item() for a, b in zip(before, module.parameters()))


# -- action transformation -------------------------------------------------------
def test_weights_are_feasible_and_batch_independent():
    scores = torch.randn(64, O, generator=torch.Generator().manual_seed(0)) * 5
    batched = scores_to_weights(scores)
    alone = torch.cat([scores_to_weights(s.unsqueeze(0)) for s in scores])
    assert torch.equal(batched, alone)
    assert torch.all(batched >= 0) and torch.allclose(batched.sum(-1), torch.ones(64), atol=1e-6)
    # Inverse temperature multiplies the scores; beta = 1 is the plain softmax.
    assert torch.allclose(scores_to_weights(scores, 2.0), torch.softmax(2.0 * scores, -1))
    assert torch.equal(scores_to_weights(scores, 1.0), torch.softmax(scores, -1))


def test_actor_policy_is_batch_independent():
    agent = make_agent()
    states = random_states(64)
    batch = agent.replay_buffer.state_to_tensor(tuple(zip(*states)))
    with torch.no_grad():
        batched = agent.policy(agent.actor(batch))
    alone = np.stack([agent.select_action(s, noise=False) for s in states])
    np.testing.assert_allclose(batched.numpy(), alone, atol=1e-6, rtol=0)


def test_initial_pending_action_is_all_cash():
    np.testing.assert_array_equal(initial_pending_action(O), np.zeros(O, dtype=np.float32))


# -- determinism, seeds, devices --------------------------------------------------
def test_select_action_is_deterministic_without_noise_and_seeded_with_noise():
    state = random_states(1)[0]
    agent = make_agent(exploration_std=0.5)
    first = agent.select_action(state, noise=False)
    assert all(np.array_equal(first, agent.select_action(state, noise=False)) for _ in range(5))
    noisy = [agent.select_action(state, noise=True) for _ in range(3)]
    assert not np.allclose(noisy[0], noisy[1])
    other = make_agent(exploration_std=0.5)  # same seed -> same networks and same noise sequence
    np.testing.assert_array_equal(first, other.select_action(state, noise=False))
    for expected in noisy:
        np.testing.assert_array_equal(expected, other.select_action(state, noise=True))


def test_select_action_restores_training_mode():
    agent = make_agent()
    agent.actor.train()
    agent.select_action(random_states(1)[0], noise=False)
    assert agent.actor.training


def test_device_placement_is_consistent():
    agent = make_agent()
    fill_buffer(agent)
    devices = {p.device for m in (agent.actor, agent.critics, agent.actor_target, agent.critic_targets)
               for p in m.parameters()}
    s, a, r, s2, d = agent.replay_buffer.sample(4)
    devices |= {s[0].device, s[1].device, a.device, r.device, s2[0].device, s2[1].device, d.device}
    assert devices == {torch.device("cpu")}


def test_invalid_td3_switches_are_rejected():
    for kwargs in ({"num_critics": 3}, {"num_critics": 0}, {"policy_delay": 0}, {"policy_delay": 1.5},
                   {"target_smoothing": "gaussian"}, {"target_noise_std": 0.2},
                   {"target_smoothing": "logit", "target_noise_std": -0.1},
                   {"target_smoothing": "projection", "target_noise_clip": -1.0}):
        with pytest.raises(ValueError):
            AgentConfig(**kwargs)


# -- targets, gradients, target networks -------------------------------------------
def test_targets_are_detached_and_masked_only_for_terminal_states():
    agent = make_agent(gamma=0.9)
    fill_buffer(agent)
    _, _, _, next_states, _ = agent.replay_buffer.sample(8)
    rewards = torch.arange(8, dtype=torch.float32)
    terminals = torch.tensor([1, 0] * 4, dtype=torch.float32)
    targets = agent.compute_targets(rewards, next_states, terminals)
    with torch.no_grad():
        q_next = agent.critic_targets[0](next_states, agent.policy(agent.actor_target(next_states)))
    assert not targets.requires_grad
    torch.testing.assert_close(targets[terminals == 1], rewards[terminals == 1], rtol=0, atol=0)
    torch.testing.assert_close(targets[terminals == 0], (rewards + 0.9 * q_next)[terminals == 0])


def test_actor_update_changes_only_the_actor():
    agent = make_agent()
    fill_buffer(agent)
    states, *_ = agent.replay_buffer.sample(8)
    critic_before, actor_before = params(agent.critics), params(agent.actor)
    agent.update_actor(states)
    assert max_change(critic_before, agent.critics) == 0
    assert all(p.grad is None for p in agent.critics.parameters())
    assert all(p.requires_grad for p in agent.critics.parameters())  # restored afterwards
    grads = [p.grad for p in agent.actor.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0
    assert max_change(actor_before, agent.actor) > 0


def test_update_trains_online_networks_and_soft_updates_targets():
    agent = make_agent(tau=0.25)
    fill_buffer(agent)
    old_actor_t, old_critic_t = params(agent.actor_target), params(agent.critic_targets)
    actor_before, critic_before = params(agent.actor), params(agent.critics)
    metrics = agent.update()
    assert metrics is not None and np.isfinite(metrics["critic_loss"]) and np.isfinite(metrics["actor_loss"])
    assert max_change(actor_before, agent.actor) > 0 and max_change(critic_before, agent.critics) > 0
    for old, target, online in ((old_actor_t, agent.actor_target, agent.actor),
                                (old_critic_t, agent.critic_targets, agent.critics)):
        for o, t, p in zip(old, target.parameters(), online.parameters()):
            torch.testing.assert_close(t, 0.75 * o + 0.25 * p.detach())
            assert not t.requires_grad


def test_update_waits_for_a_full_batch():
    agent = make_agent(batch_size=8)
    fill_buffer(agent, n=7)
    actor_before = params(agent.actor)
    assert agent.update() is None and max_change(actor_before, agent.actor) == 0


# -- episode handling ---------------------------------------------------------------
def test_truncation_is_stored_as_non_terminal_with_the_true_next_observation():
    env, agent = ScriptedEnv(O, FEAT, W, length=4), make_agent(batch_size=10_000)  # no updates
    result = run_episode(env, agent, train=True)
    stored = agent.replay_buffer.buffer
    assert (result.ended_by, result.steps, result.transitions_stored) == ("data_end", 4, 4)
    assert [t[4] for t in stored] == [0.0] * 4
    # First state: reset observation with the real all-cash pending action.
    np.testing.assert_array_equal(stored[0][0][0], np.zeros(O))
    assert np.all(stored[0][0][1] == -1)
    for t, (state, action, reward, next_state, _) in enumerate(stored, start=1):
        assert reward == t
        assert np.all(next_state[1] == t)                 # the env's own next observation
        np.testing.assert_array_equal(next_state[0], action)  # pending action = submitted action
        np.testing.assert_array_equal(action, env.actions[t - 1])
    for previous, current in zip(stored, stored[1:]):    # transitions chain
        np.testing.assert_array_equal(previous[3][0], current[0][0])
        np.testing.assert_array_equal(previous[3][1], current[0][1])


def test_no_next_state_is_a_reset_observation_across_episodes():
    env, agent = ScriptedEnv(O, FEAT, W, length=3), make_agent(batch_size=10_000)
    for _ in range(3):
        run_episode(env, agent, train=True)
    next_obs = np.stack([t[3][1] for t in agent.replay_buffer.buffer])
    assert len(next_obs) == 9 and np.all(next_obs >= 0)  # reset observations are negative
    assert sorted({float(x[0, 0]) for x in next_obs}) == [1, 2, 3, 1001, 1002, 1003, 2001, 2002, 2003]


@pytest.mark.parametrize("env_kwargs", [{"bankrupt_at": 3}, {"raise_at": 3}],
                         ids=["done_with_nlv_below_zero", "step_raises"])
def test_bankruptcy_fails_the_run_without_storing_the_bankrupt_step(env_kwargs):
    env, agent = ScriptedEnv(O, FEAT, W, length=5, **env_kwargs), make_agent(batch_size=10_000)
    with pytest.raises(UnexpectedBankruptcyError, match="step 3 after 2 stored transitions"):
        run_episode(env, agent, train=True)
    assert [t[2] for t in agent.replay_buffer.buffer] == [1.0, 2.0]   # steps 1-2 only, nothing fabricated
    assert all(t[4] == 0.0 for t in agent.replay_buffer.buffer)


def test_bankruptcy_also_fails_evaluation_runs():
    with pytest.raises(UnexpectedBankruptcyError):
        run_episode(ScriptedEnv(O, FEAT, W, length=5, raise_at=2), make_agent(), train=False)


# -- stored experience is immutable ----------------------------------------------------
def test_store_keeps_read_only_copies():
    agent = make_agent()
    prev, obs = np.full(O, 0.2, np.float32), np.ones((W, O * FEAT), np.float32)
    action, next_obs = np.full(O, 1 / O, np.float32), np.full((W, O * FEAT), 2.0, np.float32)
    agent.store((prev, obs), action, 0.5, (action, next_obs), terminal=False)
    for array in (prev, obs, action, next_obs):
        array += 100.0                                         # caller reuses its buffers
    (s_prev, s_obs), s_action, _, (n_prev, n_obs), _ = agent.replay_buffer.buffer[0]
    np.testing.assert_array_equal(s_prev, np.full(O, 0.2, np.float32))
    np.testing.assert_array_equal(s_obs, np.ones((W, O * FEAT)))
    np.testing.assert_array_equal(s_action, np.full(O, 1 / O, np.float32))
    np.testing.assert_array_equal(n_prev, np.full(O, 1 / O, np.float32))
    np.testing.assert_array_equal(n_obs, np.full((W, O * FEAT), 2.0))
    assert n_prev is not s_action                               # no aliasing between stored fields
    for stored in (s_prev, s_obs, s_action, n_prev, n_obs):
        assert stored.dtype == np.float32 and not stored.flags.writeable
        with pytest.raises(ValueError):
            stored[...] = 0.0


def test_episode_transitions_do_not_share_arrays():
    env, agent = ScriptedEnv(O, FEAT, W, length=3), make_agent(batch_size=10_000)
    run_episode(env, agent, train=True)
    first, second = agent.replay_buffer.buffer[:2]
    assert first[3][1] is not second[0][1] and first[3][0] is not second[0][0]
    np.testing.assert_array_equal(first[3][1], second[0][1])


# -- non-finite values -------------------------------------------------------------
def _poison(module):
    with torch.no_grad():
        next(module.parameters()).fill_(float("nan"))


def test_non_finite_reward_is_rejected():
    agent = make_agent()
    state = random_states(1)[0]
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(NonFiniteValueError, match="reward"):
            agent.store(state, np.full(O, 1 / O), bad, state, terminal=False)
    assert len(agent.replay_buffer) == 0


def test_non_finite_actor_scores_are_rejected_when_acting_and_learning():
    agent = make_agent()
    fill_buffer(agent)
    states, *_ = agent.replay_buffer.sample(8)
    _poison(agent.actor)
    with pytest.raises(NonFiniteValueError, match="actor scores"):
        agent.select_action(random_states(1)[0], noise=False)
    with pytest.raises(NonFiniteValueError, match="actor scores"):
        agent.update_actor(states)


def test_non_finite_targets_are_rejected_before_the_critic_step():
    agent = make_agent()
    fill_buffer(agent)
    _poison(agent.critic_targets)
    critic_before = params(agent.critics)
    with pytest.raises(NonFiniteValueError, match="target critic 1 estimates"):  # caught before the minimum
        agent.update()
    assert max_change(critic_before, agent.critics) == 0


def test_targets_that_overflow_from_finite_parts_are_rejected():
    """Finite rewards and finite critic estimates can still sum to inf in float32."""
    agent = make_agent(gamma=1.0)
    states = random_states(9)
    for i in range(8):
        agent.store(states[i], np.full(O, 1 / O), 1e38, (np.full(O, 1 / O), states[i + 1][1]), terminal=False)
    agent.critic_targets[0].register_forward_hook(lambda _m, _i, out: torch.full_like(out, 3e38))
    critic_before = params(agent.critics)
    with pytest.raises(NonFiniteValueError, match="critic targets"):
        agent.update()
    assert max_change(critic_before, agent.critics) == 0


def test_non_finite_critic_loss_is_rejected_before_the_critic_step():
    agent = make_agent()
    fill_buffer(agent)
    _poison(agent.critics)
    with pytest.raises(NonFiniteValueError, match="critic loss"):
        agent.update()


def test_non_finite_actor_loss_is_rejected_before_the_actor_step():
    agent = make_agent()
    fill_buffer(agent)
    states, *_ = agent.replay_buffer.sample(8)
    _poison(agent.critics)
    actor_before = params(agent.actor)
    with pytest.raises(NonFiniteValueError, match="actor loss"):
        agent.update_actor(states)
    assert max_change(actor_before, agent.actor) == 0
    assert all(p.requires_grad for p in agent.critics.parameters())   # restored after the failure


def test_evaluation_is_deterministic_and_does_not_learn():
    agent = make_agent(exploration_std=1.0)
    snapshot = copy.deepcopy(agent.actor.state_dict()), copy.deepcopy(agent.critics.state_dict())
    env_a, env_b = ScriptedEnv(O, FEAT, W, length=4), ScriptedEnv(O, FEAT, W, length=4)
    run_episode(env_a, agent, train=False)
    run_episode(env_b, agent, train=False)
    assert len(agent.replay_buffer) == 0
    for a, b in zip(env_a.actions, env_b.actions):
        np.testing.assert_array_equal(a, b)
    for name, value in agent.actor.state_dict().items():
        assert torch.equal(value, snapshot[0][name])
    for name, value in agent.critics.state_dict().items():
        assert torch.equal(value, snapshot[1][name])


# -- value learning: truncation vs termination ----------------------------------------
@pytest.mark.parametrize("terminal, expected", [(False, 10.0), (True, 1.0)])
def test_critic_learns_the_correct_value_for_truncated_and_terminal_transitions(terminal, expected):
    """Reward 1 per step, gamma 0.9. If every transition bootstraps (truncation of a
    continuing task) the value is 1 / (1 - 0.9) = 10; if every transition is
    terminal it is 1. Treating 5-step truncations as terminal gives about 3."""
    torch.manual_seed(0)
    agent = make_agent(gamma=0.9, tau=0.05, critic_lr=3e-3, batch_size=32, exploration_std=0.3)
    env = ConstantRewardEnv(O, FEAT, W, length=5)
    while len(agent.replay_buffer) < 200:   # same rollout as run_episode, with the terminal flag chosen here
        state, done = (initial_pending_action(O), env.reset()), False
        while not done:
            action = agent.select_action(state, noise=True)
            obs, reward, done, _ = env.step(action)
            agent.store(state, action, reward, (action, obs), terminal=terminal)
            state = (action, obs)
    for _ in range(1500):
        agent.update()
    states, actions, *_ = agent.replay_buffer.sample(32)
    with torch.no_grad():
        q = agent.critics[0](states, actions)
    assert abs(q.mean().item() - expected) < 0.1 * expected, q.mean().item()


def test_run_episode_bootstraps_through_truncation_in_value_learning():
    """End-to-end: transitions collected by run_episode give the continuing-task value 10."""
    torch.manual_seed(0)
    agent = make_agent(gamma=0.9, tau=0.05, critic_lr=3e-3, batch_size=32, exploration_std=0.3)
    env = ConstantRewardEnv(O, FEAT, W, length=5)
    while len(agent.replay_buffer) < 200:
        run_episode(env, agent, train=True)
    for _ in range(1500):
        agent.update()
    states, actions, *_ = agent.replay_buffer.sample(32)
    with torch.no_grad():
        q = agent.critics[0](states, actions)
    assert abs(q.mean().item() - 10.0) < 1.0, q.mean().item()
