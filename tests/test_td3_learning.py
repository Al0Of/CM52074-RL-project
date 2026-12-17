"""Controlled learning checks for the agent variants in scripts/TD3.py.

Synthetic tasks only; results say nothing about financial performance.

1. Contextual bandit (tests/synthetic_envs.SignalEnv): one of three assets
   returns +1% and the others -0.5%; the observation reveals which. Optimal
   reward per step is log(1.01)/0.01 = 0.995; equal weights earn 0. Control:
   the same task with the signal hidden (nothing to learn).
2. Delayed execution (DelayedExecutionEnv): as in tradingenv with
   steps_delay=1, an action is held during the next step, so it affects only
   the next reward. Optimum 0.975 per step over 50 steps. Control: gamma = 0,
   which gives the actor no learning signal.

All variants use the same settings (gamma 0.99, tau 0.005, learning rates
1e-4/1e-3, batch 64, inverse temperature 1, exploration noise 0.5 on the
scores, seed 0) and differ only in the switches under test. Evaluation is
deterministic (noise=False) on three held-out episode seeds. Episode budgets
come from exploratory development probes
(experiments/results/TD3-development-probes/): the 80-episode delayed-task
budget was met by every variant on seeds 0, 1 and 2. The 30-episode bandit
budget for twin-critic DDPG and TD3 rests on seed 0 only, the only bandit seed
probed for them; the DDPG bandit test keeps its 20-episode budget from VAL-001.
Each test runs seed 0, so it checks convergence on that seed, not robustness
across seeds.

Run with output: python -m pytest tests/test_td3_learning.py -s
"""

import dataclasses

import numpy as np
import pytest

from scripts.TD3 import AgentConfig, build_agent, initial_pending_action, run_episode
from tests.synthetic_envs import DelayedExecutionEnv, SignalEnv

O, FEAT, W = 3, 5, 7
TRAIN_EPISODES, EPISODE_LENGTH, EVAL_SEEDS = 20, 50, (100, 101, 102)
VARIANTS = {
    "ddpg": AgentConfig.ddpg(),
    "twin_ddpg": AgentConfig.twin_ddpg(),
    "td3_logit": AgentConfig.td3("logit"),
    "td3_projection": AgentConfig.td3("projection"),
}


def evaluate(agent, make_env):
    """Mean reward per step, noise off, on held-out episodes."""
    rewards = []
    for seed in EVAL_SEEDS:
        env = make_env(seed)
        state, done = (initial_pending_action(O), env.reset()), False
        while not done:
            action = agent.select_action(state, noise=False)
            obs, reward, done, _ = env.step(action)
            rewards.append(reward)
            state = (action.astype(np.float32), obs)
    return float(np.mean(rewards))


def train(config, make_env, episodes, label, every=10):
    config = dataclasses.replace(config, seed=0, exploration_std=0.5)
    agent = build_agent(O, FEAT, config)
    before = evaluate(agent, make_env)
    env, curve = make_env(config.seed), []
    for episode in range(1, episodes + 1):
        run_episode(env, agent, train=True)
        if episode % every == 0:
            curve.append(evaluate(agent, make_env))
    print(f"\n{label}: before {before:+.3f} | " + " ".join(f"{r:+.3f}" for r in curve)
          + f" (every {every} episodes) | updates {agent.update_counts()}")
    return before, curve[-1], agent


def signal_env(reveal=True):
    return lambda seed: SignalEnv(O, FEAT, W, length=EPISODE_LENGTH, seed=seed, reveal=reveal)


def delayed_env(seed):
    return DelayedExecutionEnv(O, FEAT, W, length=EPISODE_LENGTH, seed=seed)


# -- contextual bandit ----------------------------------------------------------------
@pytest.mark.slow
def test_agent_learns_the_signalled_allocation():
    before, after, _ = train(AgentConfig.ddpg(), signal_env(), TRAIN_EPISODES, "bandit ddpg", every=5)
    assert abs(before) < 0.05
    assert after > 0.9 * SignalEnv.optimal_reward()


@pytest.mark.slow
def test_agent_gains_nothing_without_a_signal():
    _, after, _ = train(AgentConfig.ddpg(), signal_env(reveal=False), TRAIN_EPISODES, "bandit control", every=5)
    assert after < 0.05


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["twin_ddpg", "td3_logit", "td3_projection"])
def test_td3_variants_learn_the_signalled_allocation(variant):
    _, after, _ = train(VARIANTS[variant], signal_env(), 30, f"bandit {variant}")
    assert after > 0.9 * SignalEnv.optimal_reward()


# -- delayed execution (multi-step credit assignment) ----------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_variants_learn_when_actions_pay_off_one_step_later(variant):
    _, after, agent = train(VARIANTS[variant], delayed_env, 80, f"delayed {variant}")
    assert after > 0.9 * delayed_env(0).optimal_mean_reward()
    counts = agent.update_counts()
    assert counts["actor"] == counts["target"] == counts["critic"] // agent.config.policy_delay


@pytest.mark.slow
def test_myopic_agent_cannot_learn_the_delayed_task():
    _, after, _ = train(AgentConfig.ddpg(gamma=0.0), delayed_env, 40, "delayed ddpg gamma=0")
    assert after < 0.1
