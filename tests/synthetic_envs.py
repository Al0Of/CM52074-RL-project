"""Synthetic environments with the tradingenv interface used by scripts.TD3.

They return observations shaped (W, O*F) like TradingEnvXY, expose
`broker.net_liquidation_value(raise_if_broke=False)`, and make every
observation identifiable so tests can check exactly what was stored.
"""

from __future__ import annotations

import numpy as np

from scripts.TD3 import EndOfEpisodeError


class FakeBroker:
    def __init__(self, nlv: float = 1.0):
        self.nlv = nlv

    def net_liquidation_value(self, raise_if_broke: bool = True) -> float:
        if raise_if_broke and self.nlv <= 0:
            raise EndOfEpisodeError(f"Net liquidation value {self.nlv}")
        return self.nlv


class ScriptedEnv:
    """Deterministic episode of `length` steps. Every entry of the observation
    returned after step t equals `episode * 1000 + t`; reset observations equal
    `-(episode + 1)`. Reward of step t is `t`.

    bankrupt_at: step at which done=True is returned with NLV <= 0.
    raise_at: step at which step() raises EndOfEpisodeError (tradingenv 0.1.3 behaviour).
    """

    def __init__(self, num_assets=3, num_features=5, window=7, length=5, bankrupt_at=None, raise_at=None):
        self.shape = (window, num_assets * num_features)
        self.length, self.bankrupt_at, self.raise_at = length, bankrupt_at, raise_at
        self.episode, self.t = -1, 0
        self.actions = []
        self.broker = FakeBroker()

    def reset(self):
        self.episode += 1
        self.t = 0
        self.broker = FakeBroker()
        return np.full(self.shape, -(self.episode + 1), dtype=np.float32)

    def step(self, action):
        self.t += 1
        self.actions.append(np.array(action, copy=True))
        if self.raise_at is not None and self.t == self.raise_at:
            raise EndOfEpisodeError("synthetic bankruptcy")
        done = self.t >= self.length
        if self.bankrupt_at is not None and self.t == self.bankrupt_at:
            self.broker.nlv, done = -1.0, True
        obs = np.full(self.shape, self.episode * 1000 + self.t, dtype=np.float32)
        return obs, float(self.t), done, {}


class ConstantRewardEnv:
    """Reward 1 every step, constant observation; episodes are truncated after `length` steps."""

    def __init__(self, num_assets=3, num_features=5, window=7, length=5, seed=0):
        rng = np.random.default_rng(seed)
        self.obs = rng.normal(0, 1, (window, num_assets * num_features)).astype(np.float32)
        self.length = length
        self.broker = FakeBroker()

    def reset(self):
        self.t = 0
        self.broker = FakeBroker()
        return self.obs.copy()

    def step(self, action):
        self.t += 1
        return self.obs.copy(), 1.0, self.t >= self.length, {}


class SignalEnv:
    """Contextual allocation task with a known optimum.

    Each step one asset is the winner (+1% next return, others -0.5%). The last
    row of feature 0 reveals it (+1 winner, -1 others); all other entries are
    N(0, 0.1) noise. Reward = log(w . (1 + r)) / 0.01, so all weight on the
    winner earns log(1.01)/0.01 = 0.995 per step and equal weights earn 0.
    No trading costs; episodes end by truncation after `length` steps.
    With reveal=False the signal row is noise too (control: nothing to learn,
    and no allocation has positive expected log return).
    """

    UP, DOWN = 0.01, -0.005

    def __init__(self, num_assets=3, num_features=5, window=7, length=50, seed=0, noise=0.1, reveal=True):
        self.O, self.F, self.W, self.length, self.noise = num_assets, num_features, window, length, noise
        self.reveal = reveal
        self.rng = np.random.default_rng(seed)
        self.broker = FakeBroker()

    def _observe(self):
        x = self.noise * self.rng.standard_normal((self.W, self.O, self.F))
        if self.reveal:
            x[-1, :, 0] = -1.0
            x[-1, self.winner, 0] = 1.0
        return x.reshape(self.W, self.O * self.F).astype(np.float32)

    def reset(self):
        self.t = 0
        self.winner = int(self.rng.integers(self.O))
        return self._observe()

    def step(self, action):
        returns = np.full(self.O, self.DOWN)
        returns[self.winner] = self.UP
        reward = float(np.log(np.dot(action, 1.0 + returns)) / 0.01)
        info = {"winner_weight": float(action[self.winner])}
        self.t += 1
        self.winner = int(self.rng.integers(self.O))
        return self._observe(), reward, self.t >= self.length, info

    @classmethod
    def optimal_reward(cls) -> float:
        return float(np.log(1 + cls.UP) / 0.01)



class DelayedExecutionEnv:
    """Multi-step task: an action only affects the next step's reward.

    Execution is delayed one step, as in tradingenv with steps_delay=1: the
    action submitted at step k is held during step k+1, and reset starts with an
    all-cash pending action. The observation reveals which asset will win while
    the next submitted action is held (+1% for it, -0.5% for the others). Reward
    at step k is log(1 + held . r_k) / 0.01, where cash earns 0.

    The reward at step k depends only on the pending action already in the
    state, never on the action chosen at step k, so a myopic agent (gamma = 0)
    gets no learning signal, while an agent that values the next reward can
    learn to earn 0.995 per step (0 on the first step, which holds cash).
    Episodes end by truncation after `length` steps.
    """

    UP, DOWN = 0.01, -0.005

    def __init__(self, num_assets=3, num_features=5, window=7, length=50, seed=0, noise=0.1):
        self.O, self.F, self.W, self.length, self.noise = num_assets, num_features, window, length, noise
        self.rng = np.random.default_rng(seed)
        self.broker = FakeBroker()

    def _observe(self):
        x = self.noise * self.rng.standard_normal((self.W, self.O, self.F))
        x[-1, :, 0] = -1.0
        x[-1, self.winners[1], 0] = 1.0          # winner of the period the next action will be held in
        return x.reshape(self.W, self.O * self.F).astype(np.float32)

    def reset(self):
        self.t = 0
        self.winners = [int(self.rng.integers(self.O)) for _ in range(2)]
        self.pending = np.zeros(self.O)
        return self._observe()

    def step(self, action):
        returns = np.full(self.O, self.DOWN)
        returns[self.winners[0]] = self.UP
        held = self.pending
        reward = float(np.log1p(np.dot(held, returns)) / 0.01)
        info = {"held_winner_weight": float(held[self.winners[0]])}
        self.pending = np.array(action, dtype=np.float64, copy=True)
        self.winners = [self.winners[1], int(self.rng.integers(self.O))]
        self.t += 1
        return self._observe(), reward, self.t >= self.length, info

    def optimal_mean_reward(self) -> float:
        return float(np.log1p(self.UP) / 0.01) * (self.length - 1) / self.length
