"""The decision rules. Pure functions of today's information: no environment, no file, no hidden state.

Notation: c = current risky weights (after the order that is already pending), E = ensemble target,
S = safer reference, a = adjustment step, D = disagreement, R(.) = estimated risk.
partial(X) = (1 - a) * c' + a * X, where c' is c rescaled to sum to one.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from experiments.adaptive_rebalancing import portfolio

ENTRY_LEVEL = .5        # less than half invested: treat as not yet invested


@dataclass(frozen=True)
class Params:
    step: float
    high_disagreement: float
    high_risk: float
    reference: str = "equal_weight"
    min_reduction: float = 0.0


@dataclass
class Today:
    index: int                      # 0 for the first decision
    ensemble: np.ndarray            # E
    disagreement: float             # D
    current: np.ndarray             # c, not rescaled: cash is 1 - sum(c)
    cov: np.ndarray | None
    costs: portfolio.Costs
    borrowing_limit: float = 1.0
    returns: np.ndarray | None = None       # all earlier daily returns, for the optional external comparator

    def order(self, target) -> np.ndarray:
        """The target as it will be submitted, after the borrowing limit."""
        return portfolio.funded(self.current, target, self.costs, self.borrowing_limit)

    def risk_now(self) -> float:
        return np.nan if self.cov is None else portfolio.risk(self.current, self.cov)

    def risk_after(self, target) -> float:
        """Estimated risk of what would really be held, after the 2% threshold and borrowing limit, not of the target on paper."""
        return portfolio.risk(portfolio.after_order(self.current, self.order(target), self.costs), self.cov)


@dataclass
class Decision:
    target: np.ndarray
    execute: bool
    step: float                     # 0 = skip, 1 = full move
    direction: str                  # ensemble | reference | none
    reason: str
    high_disagreement: bool = False
    high_risk: bool = False
    risks: dict | None = None       # estimated risk after each candidate


def partial(today, towards, step) -> np.ndarray:
    base = np.clip(today.current, 0, None)          # weights are long-only; cash or a small overdraft is rescaled away
    return portfolio.on_simplex((1 - step) * base / base.sum() + step * towards)


def move(today, step, reason, **flags) -> Decision:
    """Move towards the ensemble by `step`. A zero step is a real skip, not a resubmission."""
    if step <= 0:
        return skip(today, reason + "_skip", **flags)
    target = today.ensemble if step >= 1 else partial(today, today.ensemble, step)
    return Decision(target, True, min(step, 1), "ensemble", reason, **flags)


def skip(today, reason, **flags) -> Decision:
    """`execute=False` makes the broker place no order. The target shown is only a label for the log."""
    return Decision(partial(today, today.ensemble, 0), False, 0, "none", reason, **flags)


def entry(today) -> Decision | None:
    """The same first investment for every ensemble condition."""
    if today.index == 0 or today.current.sum() < ENTRY_LEVEL:
        return Decision(today.ensemble, True, 1, "ensemble", "entry")
    return None


def follow(today, p) -> Decision:
    """Condition 2: unmodified ensemble."""
    return entry(today) or move(today, 1, "follow")


def every(days):
    """Control: execute the ensemble target only on every n-th decision, starting with the first."""
    def rule(today, p):
        return entry(today) or (move(today, 1, "scheduled") if today.index % days == 0 else skip(today, "not_scheduled"))
    return rule


def constant(step):
    """Control: the same partial step every day, blind to disagreement and risk."""
    def rule(today, p):
        return entry(today) or move(today, step, "constant_step")
    return rule


def on_days(flags, step_name="random_day"):
    """Control: partial steps on given days, whatever the disagreement."""
    def rule(today, p):
        return entry(today) or (move(today, p.step, step_name) if flags[today.index] else move(today, 1, "follow"))
    return rule


def disagreement_rule(today, p) -> Decision:
    """Condition 3: full move when the members agree, partial step when they do not."""
    high = today.disagreement > p.high_disagreement
    return entry(today) or (move(today, p.step, "high_disagreement", high_disagreement=True) if high else move(today, 1, "follow"))


def disagreement_risk_rule(today, p) -> Decision:
    """Condition 4. Identical to Condition 3 unless current risk is high. When it is high:

      members agree and E lowers risk              -> follow E
      otherwise                                    -> the lower-risk of partial(E) and partial(S), if it lowers risk
      no candidate lowers risk                     -> hold, and say so

    So in the high-risk state no order is placed that is estimated to increase risk, and holding is chosen
    only after both alternatives were compared with it. The partial step is the one of Condition 3."""
    first = entry(today)
    if first:
        return first
    if today.cov is None:
        d = disagreement_rule(today, p)
        d.reason += "|risk_unavailable"
        return d
    now = today.risk_now()
    if not now > p.high_risk:
        return disagreement_rule(today, p)
    high = today.disagreement > p.high_disagreement
    flags = dict(high_disagreement=high, high_risk=True)
    safer = portfolio.reference(p.reference, today.cov, len(today.ensemble))
    risks = {"ensemble_full": today.risk_after(today.ensemble)}
    limit = now * (1 - p.min_reduction)
    if not high and risks["ensemble_full"] < limit:
        return Decision(today.ensemble, True, 1, "ensemble", "high_risk_follow_reduces_risk", **flags, risks=risks)
    if p.step > 0:
        options = {"ensemble": partial(today, today.ensemble, p.step), "reference": partial(today, safer, p.step)}
        risks.update({f"{k}_partial": today.risk_after(w) for k, w in options.items()})
        best = min(options, key=lambda k: risks[f"{k}_partial"])
        if risks[f"{best}_partial"] < limit:
            return Decision(options[best], True, p.step, best, f"high_risk_partial_to_{best}", **flags, risks=risks)
    d = skip(today, "high_risk_no_candidate_reduces_risk", **flags)
    d.risks = risks
    return d


def risk_only_rule(today, p) -> Decision:
    """Ablation: Condition 4 with the disagreement component switched off. It is the same function with a disagreement
    threshold that is never exceeded, so thresholds, step, reference and order handling cannot differ."""
    return disagreement_risk_rule(today, replace(p, high_disagreement=np.inf))


# For each adaptive rule: what it would do, from the same state, without one of its components.
WITHOUT = {"disagreement": dict(disagreement=follow),
           "risk_only": dict(risk=follow),
           "disagreement_risk": dict(risk=disagreement_rule, disagreement=risk_only_rule)}
