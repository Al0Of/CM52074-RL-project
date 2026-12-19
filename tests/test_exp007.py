"""EXP-007 mechanism matrix on generated holdings inputs."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.exp007 import config
from scripts.TD3 import build_agent
from tests.test_td3_agent import random_states


@pytest.mark.parametrize("arm,count,delay,mode", [
    ("A", 1, 1, "none"), ("B", 2, 1, "none"), ("C", 2, 2, "none"),
    ("D", 2, 2, "logit"), ("E", 2, 2, "projection"),
    ("F", 1, 2, "projection"), ("G", 2, 1, "projection")])
def test_matrix(arm, count, delay, mode):
    cfg = replace(config(arm, 0), batch_size=4)
    agent = build_agent(3, 5, cfg, state="holdings")
    assert (len(agent.critics), cfg.policy_delay, cfg.target_smoothing) == (count, delay, mode)
    states = [(p, x, .95*p) for p, x in random_states(9)]
    for s, t in zip(states, states[1:]):
        agent.store(s, t[0], .25, t, False)
    before = agent.select_action(states[0], False)
    s, _, r, _, d = agent.replay_buffer.sample(4)
    with torch.no_grad():
        rng = agent.target_noise_generator.get_state()
        u = agent.target_action(agent.actor_target(s))
        assert u.min() >= 0
        torch.testing.assert_close(u.sum(1), torch.ones(4))
        expected = r + .99*torch.stack([q(s, u) for q in agent.critic_targets]).amin(0)
        agent.target_noise_generator.set_state(rng)
        torch.testing.assert_close(agent.compute_targets(r, s, d), expected)
    np.testing.assert_array_equal(before, agent.select_action(states[0], False))
    for i in range(1, 5):
        agent.update()
        assert agent.update_counts() == dict(critic=i, actor=i//delay, target=i//delay)
