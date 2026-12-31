"""Optional external comparator: Vivek's volatility-budget overlay (EXP-012). HIS method and HIS code.

This file contains no part of his method. It only loads his unmodified `experiments/risk_overlay.py`, from his branch
`exp-012-volatility-overlay` (e738ff0), after checking its hash, and passes our ensemble target through it. His own
experiment applies the overlay to one frozen TD3 policy; here it is applied to our ensemble, so these numbers are not
the results of his EXP-012 and must be credited as "Vivek's overlay applied to the Study 2 ensemble".
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np

from experiments.adaptive_rebalancing import rules
from experiments.generalisation_robustness.data import REPO, sha256

PATH = REPO / "experiments" / "risk_overlay.py"
SHA256 = "d9723d02339755018c5d204ed0473758a8f43555a6643fa152e40a8d2c72370b"      # his file at e738ff0, LF line endings
LOOKBACK, MIN_OBSERVATIONS = 60, 40                                                # the example values in his EXP-012 note


def load():
    if not PATH.exists():
        raise ValueError(f"Vivek's file is not present: {PATH}. See INTEGRATION.md, section 5")
    if sha256(PATH, text=True) != SHA256:
        raise ValueError("risk_overlay.py differs from Vivek's version e738ff0")
    spec = importlib.util.spec_from_file_location("vivek_risk_overlay", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                 # his dataclasses need the module to be registered
    spec.loader.exec_module(module)
    return module


def rule(target_volatility: float):
    """Move fully to his adjusted version of the ensemble target every day. Same entry, delay, costs and borrowing limit."""
    method = load().VolatilityBudgetOverlay(target_volatility, lookback=LOOKBACK, min_observations=MIN_OBSERVATIONS)

    def apply(today, p):
        first = rules.entry(today)
        if first:
            return first
        r = method.apply(today.ensemble, today.returns)
        reason = "warm_up" if r.covariance.size == 0 else "budget_infeasible" if not r.target_met else \
            "unchanged" if r.blend == 1 else "reduced_to_budget"
        return rules.Decision(np.clip(r.weights, 0, None) / r.weights.sum(), True, 1, "ensemble", f"vivek_{reason}")
    return apply
