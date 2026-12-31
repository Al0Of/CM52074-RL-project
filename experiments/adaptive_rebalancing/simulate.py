"""Run one execution rule in a fresh Study 1 environment, through Study 1's own episode loop.

Timing (one-step delay). On day t: the rule decides, then the order decided on day t-1 executes at day t's close,
then the clock moves to t+1. Two consequences:
  * The broker's holdings, read at decision time, do not yet contain yesterday's order. Decisions therefore use the
    holdings AFTER that pending order (`committed`), which is computable exactly because it executes at today's prices.
  * Skipping day t's order means suppressing the broker's trades on day t+1. Resubmitting old weights is not a skip,
    because prices drift and the broker would trade back to them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.adaptive_rebalancing import portfolio, rules
from experiments.generalisation_robustness import episode


class Nominal:
    """The members' own proposal sequences (shadow proposals), one row per decision day.

    A Study 1 policy sees the market window and its own previous proposal, never its holdings. So its proposals do
    not depend on what is executed, and one sequence per member serves every condition. A test checks this against
    live inference inside each condition."""

    def __init__(self, names, episodes):
        self.names, self.days = list(names), pd.DatetimeIndex(episodes[0].steps.decision)
        self.assets = list(episodes[0].proposed.columns)
        for e in episodes:
            if not self.days.equals(pd.DatetimeIndex(e.steps.decision)) or list(e.proposed.columns) != self.assets:
                raise ValueError("members were evaluated on different days or in a different asset order")
        self.weights = np.stack([e.proposed.to_numpy(dtype=float) for e in episodes], axis=1)      # day, member, asset
        self.mean = np.stack([portfolio.ensemble_mean(w) for w in self.weights])
        # One member has nobody to disagree with: not a number, which never counts as high.
        self.disagreement = np.array([portfolio.disagreement(w) if len(episodes) > 1 else np.nan for w in self.weights])


MATERIAL = 1e-4         # portfolio difference (total variation) below which two orders count as the same


def submitted(today, decision) -> np.ndarray:
    """The order as sent to the broker: float32, after the borrowing limit."""
    target = portfolio.on_simplex(decision.target)
    return (today.order(target) if decision.execute else target).astype(np.float32)


class Controller:
    """Connects a rule to the environment and logs everything it saw and did."""

    def __init__(self, env, nominal, rule, params, covariance, costs, limit, without):
        self.limit, self.without, self.others = limit, without, {}
        self.env, self.nominal, self.rule, self.params = env, nominal, rule, params
        self.covariance, self.costs = covariance, costs
        self.executes, self.pending, self.log = [], None, []

    def schedule(self, k) -> bool:
        """Order j executes at broker call j + 1. Call 0 is the environment's empty initial order."""
        return k == 0 or self.executes[k - 1]

    def __call__(self, state) -> np.ndarray:
        j, day, n = len(self.log), self.env.now(), self.nominal
        if pd.Timestamp(day) != n.days[j]:
            raise ValueError(f"proposal for {n.days[j]} used on {day}")
        contracts = self.env.action_space.contracts
        if [c.symbol for c in contracts] != n.assets:
            raise ValueError("asset order of the broker and the proposals differ")
        weights = self.env.broker.holdings_weights()
        held = np.array([weights.get(c, 0.0) for c in contracts], dtype=float)
        current = held if self.pending is None else portfolio.after_order(held, self.pending, self.costs)
        for k, order in self.others.items():        # yesterday's order executes now: did component k change the actual trades?
            other = held if order is None else portfolio.after_order(held, order, self.costs)
            self.log[-1][f"{k}_changed_trade"] = bool(np.abs(other - current).sum() / 2 > MATERIAL)
            self.log[-1][f"{k}_trade_change"] = float(np.abs(other - current).sum() / 2)
        cov = self.covariance.at(day)
        today = rules.Today(j, n.mean[j], float(n.disagreement[j]), current, cov, self.costs, self.limit,
                            self.covariance.before(day))
        d = self.rule(today, self.params)
        wanted = portfolio.on_simplex(d.target)
        target = submitted(today, d)
        self.others, changed = {}, {}
        for k, rule in self.without.items():
            alternative = rule(today, self.params)
            order = submitted(today, alternative)
            self.others[k] = order if alternative.execute else None
            changed[f"{k}_changed_decision"] = bool(d.execute != alternative.execute or (d.execute and np.abs(order - target).sum() / 2 > MATERIAL))
            changed[f"{k}_changed_trade"], changed[f"{k}_trade_change"] = False, 0.0
        expected = portfolio.after_order(current, target, self.costs) if d.execute else current
        risks = d.risks or {}
        r = lambda w: np.nan if cov is None else portfolio.risk(w, cov)
        self.log.append(dict(
            decision=day, disagreement=today.disagreement, risk_held=r(held), risk_current=today.risk_now(),
            risk_ensemble=r(n.mean[j]), risk_reference=np.nan if cov is None else
            r(portfolio.reference(self.params.reference, cov, len(target))),
            risk_after_ensemble_full=risks.get("ensemble_full", np.nan),
            risk_after_ensemble_partial=risks.get("ensemble_partial", np.nan),
            risk_after_reference_partial=risks.get("reference_partial", np.nan), risk_expected=r(expected),
            high_disagreement=today.disagreement > self.params.high_disagreement,
            high_risk=bool(today.risk_now() > self.params.high_risk), risk_available=cov is not None,
            execute=d.execute, step=d.step, direction=d.direction, reason=d.reason,
            order_trades=bool(d.execute and not np.allclose(expected, current, atol=1e-12)),
            funding_cut=float(wanted.sum() - target.sum()), cash_current=1 - current.sum(),
            order_borrowing_estimate=max(0.0, float(expected.sum() - 1)) if d.execute else 0.0, **changed,
            **{f"held_{a}": x for a, x in zip(n.assets, held)}, **{f"current_{a}": x for a, x in zip(n.assets, current)},
            **{f"ensemble_{a}": x for a, x in zip(n.assets, n.mean[j])},
            **{f"{m}_{a}": x for i, m in enumerate(n.names) for a, x in zip(n.assets, n.weights[j, i])}))
        self.executes.append(bool(d.execute))
        self.pending = target if d.execute else None
        return target


def run(env, nominal, rule, params, covariance, costs, limit=1.0, without=None) -> tuple[episode.Episode, pd.DataFrame]:
    c = Controller(env, nominal, rule, params, covariance, costs, limit, without or {})
    ep = episode.run(env, c, schedule=c.schedule)
    if len(ep.steps) != len(nominal.days):
        raise ValueError("the condition covers a different number of days from the proposals")
    return ep, pd.DataFrame(c.log)


def costs_of(data) -> portfolio.Costs:
    return portfolio.Costs(spread=data.spread, fee=data.fee, margin=data.margin)
