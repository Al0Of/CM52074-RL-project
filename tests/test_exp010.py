"""EXP-010: Dirichlet PPO learning equations, rollout handling and timing."""
import copy

import numpy as np
import pytest
import torch
from torch.distributions import Dirichlet

from experiments import levels009 as lv
from scripts.dirichlet import dirichlet_log_prob
from scripts.PPO import PPOConfig, RolloutBuffer, build_ppo_agent, clipped_surrogate, gae
from scripts.SAC import SACConfig, build_sac_agent
from scripts.TD3 import AgentConfig, build_agent

N, F, W = lv.N, lv.F, lv.W


def make_states(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        held = rng.dirichlet(np.ones(N + 1))[:N].astype(np.float32)
        out.append((rng.dirichlet(np.ones(N)).astype(np.float32),
                    rng.standard_normal((W, N * F)).astype(np.float32), held))
    return out


def agent(cfg=None):
    return build_ppo_agent(N, F, cfg or PPOConfig(seed=0, rollout_length=40, minibatch_size=10), state="holdings")


def fill(a, n=None, ends=(), terminal=(), seed=0):
    n = n or a.config.rollout_length
    ss = make_states(n + 1, seed)
    rng = np.random.default_rng(seed + 1)
    for t in range(n):
        w, lp = a.sample_action(ss[t])
        a.record(ss[t], w, lp, float(rng.normal()), ss[t + 1], end=t in ends or t in terminal,
                 terminal=t in terminal)
    return ss


# -- configuration and initialisation ------------------------------------------------
def test_config_validation():
    with pytest.raises(ValueError):
        PPOConfig(rollout_length=500, minibatch_size=64)
    with pytest.raises(ValueError):
        PPOConfig(clip_epsilon=0.)
    with pytest.raises(ValueError):
        PPOConfig(entropy_coef=-.1)
    assert PPOConfig().rollout_length % PPOConfig().minibatch_size == 0


def test_initialisation_matches_sac_actor_and_first_critic():
    for seed in (0, 1):
        p = build_ppo_agent(N, F, PPOConfig(seed=seed), state="holdings")
        s = build_sac_agent(N, F, SACConfig(seed=seed), state="holdings")
        for x, y in ((p.actor, s.actor), (p.value.critic, s.critics[0])):
            for (k1, v1), (k2, v2) in zip(x.state_dict().items(), y.state_dict().items()):
                assert k1 == k2 and torch.equal(v1, v2)
        state = make_states(1, seed)[0]
        np.testing.assert_array_equal(p.select_action(state, noise=False), s.select_action(state, noise=False))
        np.testing.assert_array_equal(p.sample_action(state)[0], s.select_action(state, noise=True))


def test_value_is_state_only():
    a = agent()
    s = a.batch(make_states(5))
    v = a.value(s)
    assert v.shape == (5,)
    critic = a.value.critic
    other = critic(s, torch.rand(5, N))
    assert not torch.allclose(v, other)   # the critic does use actions; V fixes them at zero
    torch.testing.assert_close(v, critic(s, torch.zeros(5, N)))


# -- actions and densities --------------------------------------------------------------
def test_sampled_actions_and_exact_log_probability():
    a = agent()
    for state in make_states(10):
        w, lp = a.sample_action(state)
        assert w.dtype == np.float32 and (w > 0).all() and abs(w.sum() - 1) < 1e-6
        _, _, alpha = a.distribution(state)
        ref = Dirichlet(alpha.double()).log_prob(torch.tensor(w, dtype=torch.float64) / float(np.sum(w, dtype=np.float64)))
        assert lp == pytest.approx(float(ref), abs=1e-2)
        assert lp == pytest.approx(float(dirichlet_log_prob(torch.tensor(w), alpha)), abs=1e-5)


def test_log_probability_and_gradients_finite_near_saturated_portfolios():
    a = agent()
    s = a.batch(make_states(4))
    w = torch.tensor([[1 - 3e-7, 1e-7, 1e-7, 1e-7], [.97, .01, .01, .01], [.25] * 4, [1e-30, 1 - 2e-30, 1e-30, 1e-30]])
    alpha = a.actor(s)
    lp = dirichlet_log_prob(w, alpha)
    assert torch.isfinite(lp).all()
    lp.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in a.actor.parameters() if p.grad is not None)


def test_deterministic_evaluation_uses_mean_and_no_random_draws():
    a = agent()
    state = make_states(1)[0]
    before = a.generators["interaction"].get_state()
    x, y = a.select_action(state, noise=False), a.select_action(state, noise=False)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(x, a.distribution(state)[0].numpy())
    assert torch.equal(before, a.generators["interaction"].get_state())


def test_reproducible_sampled_evaluation_is_isolated():
    a = agent()
    state = make_states(1)[0]
    before = a.generators["interaction"].get_state()
    global_before = torch.random.get_rng_state()
    x = [a.select_action(state, True, torch.Generator().manual_seed(7)) for _ in range(2)]
    np.testing.assert_array_equal(x[0], x[1])
    assert torch.equal(before, a.generators["interaction"].get_state())
    assert torch.equal(global_before, torch.random.get_rng_state())


# -- surrogate ----------------------------------------------------------------------------
def test_clipping_positive_and_negative_advantages():
    eps = .2
    r = torch.tensor([.5, .9, 1., 1.1, 1.5], requires_grad=True)
    pos = clipped_surrogate(r, torch.ones(5), eps)
    torch.testing.assert_close(pos.detach(), torch.tensor([.5, .9, 1., 1.1, 1.2]))
    pos.sum().backward()
    torch.testing.assert_close(r.grad, torch.tensor([1., 1., 1., 1., 0.]))   # no incentive above 1 + eps
    r.grad = None
    neg = clipped_surrogate(r, -torch.ones(5), eps)
    torch.testing.assert_close(neg.detach(), torch.tensor([-.8, -.9, -1., -1.1, -1.5]))
    neg.sum().backward()
    torch.testing.assert_close(r.grad, torch.tensor([0., -1., -1., -1., -1.]))  # no incentive below 1 - eps


# -- GAE -----------------------------------------------------------------------------------
def test_gae_hand_calculation():
    g, lam = .9, .5
    rewards, values, nxt = [1., 2., 3.], [.5, 1., 1.5], [1., 1.5, 2.]
    adv, ret = gae(rewards, values, nxt, [False, False, False], [False] * 3, g, lam)
    d = [1 + .9 * 1 - .5, 2 + .9 * 1.5 - 1, 3 + .9 * 2 - 1.5]
    a2 = d[2]
    a1 = d[1] + g * lam * a2
    a0 = d[0] + g * lam * a1
    np.testing.assert_allclose(adv, [a0, a1, a2])
    np.testing.assert_allclose(ret, np.array([a0, a1, a2]) + values)


def test_gae_lambda_special_cases():
    rewards, values, nxt = [1., -1., 2.], [.2, .1, .3], [.1, .3, .4]
    adv0, _ = gae(rewards, values, nxt, [False] * 3, [False] * 3, .99, 0.)
    np.testing.assert_allclose(adv0, np.array(rewards) + .99 * np.array(nxt) - values)
    adv1, _ = gae(rewards, values, nxt, [False] * 3, [False] * 3, .99, 1.)
    mc = [rewards[0] + .99 * rewards[1] + .99 ** 2 * rewards[2] + .99 ** 3 * nxt[2] - values[0]]
    assert adv1[0] == pytest.approx(mc[0])


def test_gae_stops_at_episode_ends_and_terminals_do_not_bootstrap():
    rewards, values, nxt = [1., 1., 1., 1.], [0., 0., 0., 0.], [5., 7., 5., 5.]
    adv, _ = gae(rewards, values, nxt, [False, True, False, False], [False] * 4, 1., 1.)
    assert adv[1] == pytest.approx(1 + 7)                  # truncation: bootstrap V(s'_1), nothing after
    assert adv[0] == pytest.approx(1 + 5 - 0 + adv[1])     # within the episode the recursion continues
    adv_t, _ = gae(rewards, values, nxt, [False, True, False, False], [False, True, False, False], 1., 1.)
    assert adv_t[1] == pytest.approx(1.)                   # genuine terminal: no bootstrap
    with pytest.raises(ValueError):
        gae(rewards, values, nxt, [False] * 4, [True, False, False, False], 1., 1.)


def test_rollout_next_values_use_stored_final_observations():
    a = agent(PPOConfig(seed=0, rollout_length=6, minibatch_size=3))
    ss = make_states(9, seed=3)
    order = [0, 1, 2, 3, 4, 5]
    nexts = [ss[1], ss[2], ss[7], ss[4], ss[5], ss[8]]   # step 2 ends an episode: s'_2 is not the reset state
    rng = np.random.default_rng(0)
    for t in order:
        state = ss[3] if t == 3 else ss[t]
        w, lp = a.sample_action(state)
        a.record(state, w, lp, float(rng.normal()), nexts[t], end=t == 2)
    values, next_values, adv, ret = a.advantages()
    with torch.no_grad():
        v = lambda s: float(a.value(a.tensor(s)))
    assert next_values[2] == pytest.approx(v(ss[7]), abs=1e-5)       # truncation bootstraps the final observation
    assert next_values[5] == pytest.approx(v(ss[8]), abs=1e-5)       # rollout boundary inside an episode
    assert next_values[0] == pytest.approx(values[1], abs=1e-6)       # ordinary steps use the next stored state
    assert next_values[2] != pytest.approx(values[3], abs=1e-6)
    np.testing.assert_allclose(ret, adv + values)
    expected, _ = gae(a.rollout.rewards, values, next_values, a.rollout.ends, a.rollout.terminals, .99, .95)
    np.testing.assert_allclose(adv, expected)


# -- update ----------------------------------------------------------------------------
def test_ratio_starts_at_one_and_old_log_probs_are_fixed():
    a = agent()
    fill(a)
    stored = np.array(a.rollout.log_probs)
    actions = np.stack(a.rollout.actions).copy()
    a.trace = []
    out = a.update()
    assert out["metrics"]["initial_ratio_max_error"] < 1e-3
    assert {t["epoch"] for t in a.trace} == set(range(a.config.epochs))
    for t in a.trace:
        idx = t["index"].numpy()
        np.testing.assert_array_equal(t["old_log_prob"].numpy(), stored[idx].astype(np.float32))
        np.testing.assert_array_equal(t["actions"].numpy(), actions[idx])
        assert not t["actions"].requires_grad and not t["old_log_prob"].requires_grad
    m = out["metrics"]
    assert all(np.isfinite(v) for v in m.values() if isinstance(v, float))
    assert m["gradient_steps"] == a.config.epochs * a.config.rollout_length // a.config.minibatch_size


def test_each_epoch_visits_every_sample_once():
    a = agent()
    fill(a)
    a.trace = []
    a.update()
    for e in range(a.config.epochs):
        idx = np.concatenate([t["index"].numpy() for t in a.trace if t["epoch"] == e])
        assert sorted(idx) == list(range(a.config.rollout_length))


def test_no_stale_rollout_reuse():
    a = agent()
    fill(a)
    with pytest.raises(RuntimeError):
        a.record(*make_states(1)[0:1], np.full(N, .25, np.float32), 0., 0., make_states(1)[0], end=False)
    a.update()
    assert len(a.rollout) == 0 and not a.ready()
    with pytest.raises(RuntimeError):
        a.update()


def test_stored_data_are_read_only_copies():
    buf = RolloutBuffer(2)
    state = make_states(1)[0]
    action = np.full(N, .25, np.float32)
    buf.add(state, action, -1., .5, state, False, False)
    action[0] = 9.
    assert buf.actions[0][0] == .25 and not buf.actions[0].flags.writeable
    with pytest.raises(ValueError):
        buf.add(state, action, -1., .5, state, False, True)    # terminal without episode end


def test_actor_and_value_updates_are_isolated():
    a = agent()
    fill(a)
    value_before = copy.deepcopy(a.value.state_dict())
    actor_before = copy.deepcopy(a.actor.state_dict())
    cfg = a.config
    b = build_ppo_agent(N, F, PPOConfig(seed=0, rollout_length=40, minibatch_size=10, value_lr=1e-30), state="holdings")
    fill(b)
    a.update()
    b.update()
    # A negligible value learning rate leaves V (almost) unchanged but the actor still learns identically:
    # the actor loss does not depend on the value parameters except through the fixed advantages.
    for k, v in b.value.state_dict().items():
        torch.testing.assert_close(v, value_before[k], rtol=0, atol=1e-20)
    for k in actor_before:
        torch.testing.assert_close(a.actor.state_dict()[k], b.actor.state_dict()[k])
    assert any(not torch.equal(a.actor.state_dict()[k], actor_before[k]) for k in actor_before)
    assert cfg.entropy_coef == 0.


def test_global_random_state_untouched_by_acting_and_updating():
    a = agent()
    state = torch.random.get_rng_state()
    fill(a)
    a.update()
    assert torch.equal(state, torch.random.get_rng_state())


def test_checkpoint_reconstruction_reproduces_the_next_update():
    a = agent()
    fill(a, seed=4)
    a.update()
    snap = copy.deepcopy(a.state_dict(full=True))
    b = agent()
    b.load_state_dict(snap)
    assert b.update_counts() == a.update_counts()
    fill(a, seed=5)
    fill(b, seed=5)
    np.testing.assert_array_equal(np.stack(a.rollout.actions), np.stack(b.rollout.actions))
    ma, mb = a.update()["metrics"], b.update()["metrics"]
    for k in a.actor.state_dict():
        assert torch.equal(a.actor.state_dict()[k], b.actor.state_dict()[k])
    assert ma["value_loss"] == mb["value_loss"]


# -- timing on the delayed generated broker ----------------------------------------
def test_submitted_actions_pair_with_their_rewards_and_execute_one_step_later():
    level = lv.LEVELS[2]
    env = lv.make_broker(level, lv.generate(level, 5, 60, "signal"))
    a = agent(PPOConfig(seed=0, rollout_length=20, minibatch_size=10))
    state, executed, rewards = env.reset(), [], []
    for t in range(20):
        w, lp = a.sample_action(state)
        nxt, reward, done, info = env.step(w)
        a.record(state, w, lp, reward, nxt, end=done)
        executed.append(info["executed"])
        rewards.append(reward)
        state = nxt
    r = a.rollout
    for t in range(19):
        np.testing.assert_array_equal(r.next_states[t][0], r.actions[t])          # submitted order is pending
        np.testing.assert_array_equal(r.states[t + 1][0], r.actions[t])
        np.testing.assert_allclose(executed[t + 1], r.actions[t], atol=1e-6)     # executed at the next close
    assert r.rewards == rewards
    assert not np.allclose(executed[0], r.actions[0])                             # not executed immediately


def test_existing_agents_unchanged():
    td3 = build_agent(N, F, AgentConfig.td3("logit", seed=0), state="holdings")
    sac = build_sac_agent(N, F, SACConfig(seed=0), state="holdings")
    ppo = build_ppo_agent(N, F, PPOConfig(seed=0), state="holdings")
    for x, y in zip(td3.actor.state_dict().values(), ppo.actor.base.state_dict().values()):
        assert torch.equal(x, y)
    assert len(sac.critics) == 2 and hasattr(td3, "critics")
