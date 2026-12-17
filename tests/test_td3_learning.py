"""Controlled learning check for the corrected DDPG agent (scripts/TD3.py).

Task (tests/synthetic_envs.SignalEnv): one of three assets returns +1% and the
others -0.5%; the observation reveals which. Optimal reward per step is
log(1.01)/0.01 = 0.995 (all weight on the winner); equal weights earn 0.
Control: the same task with the signal hidden, where no allocation has a
positive expected reward, so any apparent "learning" would be an artefact.

Agent settings are the defaults (gamma 0.99, tau 0.005, lr 1e-4/1e-3, batch 64,
inverse temperature 1) with exploration noise std 0.5 on the scores.
Evaluation is deterministic (noise=False) on held-out episode seeds.

Run with output: python -m pytest tests/test_td3_learning.py -s
"""

import numpy as np
import pytest

from scripts.TD3 import AgentConfig, build_agent, initial_pending_action, run_episode
from tests.synthetic_envs import SignalEnv

O, FEAT, W = 3, 5, 7
TRAIN_EPISODES, EPISODE_LENGTH, EVAL_SEEDS = 20, 50, (100, 101, 102)


def evaluate(agent, reveal):
    """Mean reward per step and mean weight on the winning asset, noise off."""
    rewards, winner_weights = [], []
    for seed in EVAL_SEEDS:
        env = SignalEnv(O, FEAT, W, length=EPISODE_LENGTH, seed=seed, reveal=reveal)
        state, done = (initial_pending_action(O), env.reset()), False
        while not done:
            action = agent.select_action(state, noise=False)
            obs, reward, done, info = env.step(action)
            rewards.append(reward)
            winner_weights.append(info["winner_weight"])
            state = (action.astype(np.float32), obs)
    return float(np.mean(rewards)), float(np.mean(winner_weights))


def train_and_evaluate(reveal, seed=0):
    agent = build_agent(O, FEAT, AgentConfig(seed=seed, exploration_std=0.5))
    before = evaluate(agent, reveal)
    env = SignalEnv(O, FEAT, W, length=EPISODE_LENGTH, seed=seed, reveal=reveal)
    curve = []
    for episode in range(1, TRAIN_EPISODES + 1):
        run_episode(env, agent, train=True)
        if episode % 5 == 0:
            curve.append((episode, *evaluate(agent, reveal)))
    print(f"\nreveal={reveal} seed={seed} optimum={SignalEnv.optimal_reward():.3f} equal-weight=0.000")
    print(f"  before training : reward/step {before[0]:+.3f}  winner weight {before[1]:.3f}")
    for episode, reward, weight in curve:
        print(f"  after {episode:2d} episodes: reward/step {reward:+.3f}  winner weight {weight:.3f}")
    return before, curve[-1][1:]


@pytest.mark.slow
def test_agent_learns_the_signalled_allocation():
    before, after = train_and_evaluate(reveal=True)
    assert abs(before[0]) < 0.05 and abs(before[1] - 1 / 3) < 0.05   # near-uniform at initialisation
    assert after[0] > 0.9 * SignalEnv.optimal_reward() and after[1] > 0.9


@pytest.mark.slow
def test_agent_gains_nothing_without_a_signal():
    _, after = train_and_evaluate(reveal=False)
    assert after[0] < 0.05
