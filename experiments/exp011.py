import numpy as np
import torch
from scripts.TD3 import Agent, AgentConfig, build_agent

EPOCH = 1494
HORIZON = 20000
def decay(t):
    return max(.01, .95 ** (t // EPOCH))

MEAN = sum(map(decay, range(HORIZON))) / HORIZON

class Trial(Agent):
    @property
    def actor_regularised(self):
        return self.arm == 'D'

    def actor_penalty(self, weights, pending):
        return -.05 * torch.pdist(weights, p=1).mean(), {}

    def behave(self, state):
        policy = self.select_action(state, False)
        p = dict(A=0., B=MEAN, C=decay(self.t), D=decay(self.t))[self.arm]
        replace = self.coin.random() < p
        sample = self.draw.dirichlet(np.ones(len(policy))).astype('f')
        action = self.select_action(state, True) if self.arm == 'A' else sample if replace else policy
        assert np.isfinite(action).all() and action.min() >= 0 and abs(action.sum()-1)<1e-6
        self.t += 1
        return action, policy, p, replace

def make(arm, seed, features):
    agent = build_agent(10, features, AgentConfig.td3('logit', seed=seed, device='cpu'))
    agent.__class__ = Trial
    agent.t, agent.arm = 0, arm
    agent.coin, agent.draw = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    return agent

def checkpoint(agent):
    """Trusted local CPU snapshots only. Environment restart at epoch boundaries."""
    import io, random
    f = io.BytesIO()
    torch.save((agent, random.getstate(), np.random.get_state(), torch.get_rng_state(),
                EPOCH, HORIZON, MEAN), f)
    return f.getvalue()

def restore(blob):
    import io, random
    agent, py, npstate, cpu, epoch, horizon, mean = torch.load(io.BytesIO(blob), weights_only=False)
    assert (epoch, horizon, mean) == (EPOCH, HORIZON, MEAN)
    random.setstate(py)
    np.random.set_state(npstate)
    torch.set_rng_state(cpu)
    return agent
