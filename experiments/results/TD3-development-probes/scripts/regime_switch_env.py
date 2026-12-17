"""First multi-step task, removed from tests/synthetic_envs.py because its
myopic control (gamma = 0) also learned the task (see ../README.md).
Preserved verbatim as it was when the probes ran; it lived in
tests/synthetic_envs.py and used FakeBroker from that module."""

import numpy as np

from tests.synthetic_envs import FakeBroker


class RegimeSwitchEnv:
    """Multi-step allocation task: an earlier decision changes later rewards.

    One of `num_assets` assets is the winner for a regime of `regime_length`
    steps (+1% per step, the others -0.5%); each new regime has a different
    winner. The observation reveals the current winner as in SignalEnv, and the
    state's pending action shows the current holdings. Reward:
        log(w . (1 + r)) / 0.01  -  cost * |w - w_prev|_1,
    with w_prev the previous action (all cash, zeros, at reset).

    Moving fully from a losing asset to the winner gains 0.995 + 0.501 = 1.5
    reward per step but costs 2 * cost = 4 once, so it does not pay within one
    step; it pays only by holding the winner for the rest of the regime. A
    myopic agent (gamma = 0) therefore has no reason to follow the winner.
    Episodes end by truncation after `length` steps.
    """

    UP, DOWN = 0.01, -0.005

    def __init__(self, num_assets=3, num_features=5, window=7, length=50, regime_length=10, cost=2.0,
                 seed=0, noise=0.1):
        self.O, self.F, self.W = num_assets, num_features, window
        self.length, self.regime_length, self.cost, self.noise = length, regime_length, cost, noise
        self.rng = np.random.default_rng(seed)
        self.broker = FakeBroker()

    def _observe(self):
        x = self.noise * self.rng.standard_normal((self.W, self.O, self.F))
        x[-1, :, 0] = -1.0
        x[-1, self.winner, 0] = 1.0
        return x.reshape(self.W, self.O * self.F).astype(np.float32)

    def reset(self):
        self.t = 0
        self.winner = int(self.rng.integers(self.O))
        self.holdings = np.zeros(self.O)
        return self._observe()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        returns = np.full(self.O, self.DOWN)
        returns[self.winner] = self.UP
        turnover = float(np.abs(action - self.holdings).sum())
        reward = float(np.log(np.dot(action, 1.0 + returns)) / 0.01 - self.cost * turnover)
        info = {"winner_weight": float(action[self.winner]), "turnover": turnover}
        self.holdings = action
        self.t += 1
        if self.t % self.regime_length == 0:
            self.winner = int((self.winner + self.rng.integers(1, self.O)) % self.O)
        return self._observe(), reward, self.t >= self.length, info
