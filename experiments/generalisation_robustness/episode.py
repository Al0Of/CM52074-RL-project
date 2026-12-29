"""One episode, with accounting read from the broker's execution records.

The interaction sequence is identical to run_episode in the notebook and scripts/TD3.py (a parity test
checks this). The addition is one row per step:

  reward      the learning signal: log return / (price volatility of this env), clipped to [-2, 2]
  log_return  log(NLV after / NLV before): the actual net portfolio return, after all costs
  turnover    sum |executed trade notional| / NLV before trading (two-way: buys + sells)
  cost        NLV lost at execution (spread + commission), from the broker before/after trading
Proposed weights are stored separately. They differ from executed holdings because of the one-day
delay, the 2% no-trade threshold, price drift and costs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from tradingenv.broker.broker import EndOfEpisodeError

from scripts.TD3 import UnexpectedBankruptcyError, check_finite, initial_pending_action, is_bankrupt


@dataclass
class Episode:
    steps: pd.DataFrame          # one row per step, indexed by valuation date
    proposed: pd.DataFrame       # submitted targets
    executed: pd.DataFrame       # broker weights immediately after trading
    initial_nlv: float
    reward_scale: float
    ended_by: str

    @property
    def reward_per_year(self) -> float:
        """The notebook's quantity: total clipped, scaled reward / (steps / 252)."""
        return float(self.steps.reward.sum() / (len(self.steps) / 252))


def restrict_trading(broker, schedule) -> None:
    """Benchmarks only: skip all trades at executions where schedule(k) is False. k = 0 is the queued
    all-cash action after reset; k = 1 is the first real order. Interest and accounting are unchanged."""
    original, count = broker.rebalance, iter(range(10 ** 9))

    def rebalance(request):
        if not schedule(next(count)):
            request.make_trades = lambda b: []
        original(request)
    broker.rebalance = rebalance


def run(env, act, *, agent=None, schedule=None, max_steps=2_000) -> Episode:
    """act(state) -> weights. With `agent`, store every transition and update after each step."""
    obs = env.reset()
    if schedule is not None:
        restrict_trading(env.broker, schedule)
    contracts, cash = env.action_space.contracts, env.broker.base_currency
    names = [c.symbol for c in contracts]
    state = (initial_pending_action(len(contracts)), np.asarray(obs, dtype=np.float32))
    initial = previous = float(env.broker.net_liquidation_value())
    rows, proposed, executed, dates, ended = [], [], [], [], "max_steps"
    while len(rows) < max_steps:
        decision = env.now()
        action = act(state)
        try:
            next_obs, reward, done, info = env.step(action)
        except EndOfEpisodeError as exc:
            raise UnexpectedBankruptcyError(f"env.step raised at step {len(rows) + 1}: {exc}") from exc
        if is_bankrupt(env):
            raise UnexpectedBankruptcyError(f"net liquidation value <= 0 at step {len(rows) + 1}")
        check_finite("reward", float(reward))
        next_state = (action, next_obs)
        if agent is not None:
            agent.store(state, action, reward, next_state, terminal=False)
            agent.update()
        req = info["_rebalancing"]
        pre, post, nlv = req.context_pre, req.context_post, float(env.broker.net_liquidation_value())
        rows.append(dict(
            decision=decision, reward=float(reward), nlv=nlv, log_return=np.log(nlv / previous),
            turnover=sum(abs(t.notional) for t in req.trades) / pre.nlv, trades=len(req.trades),
            cost=(pre.nlv - post.nlv) / pre.nlv,
            commission=sum(t.cost_of_commissions for t in req.trades) / pre.nlv,
            buy_spread=sum(t.cost_of_spread for t in req.trades if t.quantity > 0) / pre.nlv,
            interest=float(req.profit_on_idle_cash) / pre.nlv, cash_weight=float(post.weights.get(cash, 0.0))))
        proposed.append(np.asarray(action, dtype=float))
        executed.append([float(post.weights.get(c, 0.0)) for c in contracts])
        dates.append(env.now())
        previous, state = nlv, next_state
        if done:
            ended = "data_end"
            break
    index = pd.DatetimeIndex(dates, name="date")
    return Episode(pd.DataFrame(rows, index=index), pd.DataFrame(proposed, index, names),
                   pd.DataFrame(executed, index, names), initial, float(env._reward.scale), ended)


def train(env, agent) -> Episode:
    return run(env, lambda s: agent.select_action(s, noise=True), agent=agent)


def evaluate(env, agent) -> Episode:
    """Greedy: no exploration, no learning, nothing stored."""
    return run(env, lambda s: agent.select_action(s, noise=False))
