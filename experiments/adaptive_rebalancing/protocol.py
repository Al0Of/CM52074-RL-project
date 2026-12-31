"""Study 2 protocol: what is fixed, what is provisional, and who approved it.

    approved      fixed by Aya's written specification, or approved with `approve`
    provisional   a proposal with a value; usable in a rehearsal, refused in a real evaluation until approved
    UNRESOLVED    no value yet
The order is: approve every setting -> calibrate (training data only) -> freeze -> validate.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

UNRESOLVED, PROVISIONAL, APPROVED = "UNRESOLVED", "provisional", "approved"
SPEC = "Aya's Study 2 specification, 29 Dec 2026"
SEEDS = (0, 1, 2)
REFERENCE_NOTE = "proposed by Aya because DDPG/permuted is Study 1's original reference experiment, not because it performed best"
RANDOM_DAYS_SEED = 20260000        # draw i of the random-days control uses seed RANDOM_DAYS_SEED + i, fixed before any result
ALGORITHMS = ("DDPG", "TD3", "SAC")

CHOICES = dict(primary_algorithm=ALGORITHMS, primary_mode=("real", "permuted"),
               safer_reference=("equal_weight", "inverse_vol"), primary_metric=("sharpe",), vivek_overlay=("off", "on"))
RANGES = dict(disagreement_quantile=(0, 1), risk_quantile=(0, 1), adjustment_step=(0, 1), risk_window=(10, 252),
              min_risk_reduction=(0, .5), order_borrowing_limit=(0, 1), random_days_draws=(0, 200),
              retrospective_permutations=(0, 200), min_active_days=(1, 400), overlay_volatility=(.01, 1), bootstrap_block=(1, 126), bootstrap_draws=(200, 20000),
              growth_tolerance=(0, .5))


def _s(value, status, note):
    return dict(value=value, status=status, note=note)


def default(rehearsal=False) -> dict:
    s = dict(
        primary_algorithm=_s("DDPG", PROVISIONAL, REFERENCE_NOTE),
        primary_mode=_s("permuted", PROVISIONAL, "training mode of ALL ensembles; " + REFERENCE_NOTE),
        disagreement_quantile=_s(.75, PROVISIONAL, "disagreement is 'high' above this quantile of the training period"),
        risk_quantile=_s(.75, PROVISIONAL, "risk is 'high' above this quantile of the unmodified ensemble's training-period risk"),
        adjustment_step=_s(.25, PROVISIONAL, "alpha of every partial adjustment; 0 means skip"),
        risk_window=_s(63, PROVISIONAL, "trailing trading days in the covariance estimate"),
        safer_reference=_s("equal_weight", PROVISIONAL, "candidate direction in the high-risk branch; its risk is always checked"),
        min_risk_reduction=_s(0.0, PROVISIONAL, "relative reduction in estimated risk a candidate must achieve"),
        order_borrowing_limit=_s(.02, PROVISIONAL, "purchases are cut so that the ESTIMATED borrowing of an order, at decision-time prices, "
                                 "does not exceed this share of wealth. Not a cap: existing borrowing is not repaid, and realised borrowing can be higher. 1 = off"),
        random_days_draws=_s(20, PROVISIONAL, "control, primary ensemble only: partial steps on random days, with the high-disagreement "
                             "frequency of the TRAINING period and fixed seeds"),
        retrospective_permutations=_s(0, PROVISIONAL, "diagnostic only, not a strategy: shuffles Condition 3's actual validation days. 0 = off"),
        min_active_days=_s(20, PROVISIONAL, "a component that changed executed trades on fewer validation days is reported as inconclusive"),
        vivek_overlay=_s("off", PROVISIONAL, "optional external comparator, Vivek's EXP-012, credited separately"),
        overlay_volatility=_s(.18, PROVISIONAL, "annual volatility budget for that comparator: the example value in Vivek's note"),
        primary_metric=_s("sharpe", PROVISIONAL, "Study 1 convention: simple daily returns, risk-free rate 0, 252 days"),
        growth_tolerance=_s(.01, PROVISIONAL, "largest acceptable loss of net log growth per year in the success criteria"),
        bootstrap_block=_s(21, PROVISIONAL, "block length in days of the paired bootstrap"),
        bootstrap_draws=_s(2000, PROVISIONAL, "number of bootstrap draws"),
    )
    p = dict(rehearsal=rehearsal, settings=s, fixed=dict(
        members="three per ensemble; final-epoch Study 1 policies; greedy inference",
        ensemble_target="equal-weight mean of the members' proposed weights",
        disagreement="mean pairwise total-variation distance",
        risk="sqrt(252 w' S w); S = sample covariance of simple returns dated strictly before the decision day",
        state="shadow proposals: each member sees its own previous proposal under every condition",
        random_days=f"independent draws with seeds {RANDOM_DAYS_SEED} + i",
        individuals="reported twice: exactly as in Study 1, and re-run under the same borrowing limit as the ensembles",
        entry="every ensemble condition executes the first ensemble target in full",
        thresholds="calibrated separately for each ensemble on 2016-2021 real prices",
        source=SPEC))
    if rehearsal:
        s["random_days_draws"]["value"] = 3
        s["retrospective_permutations"]["value"] = 1
        s["bootstrap_draws"]["value"] = 200
        for v in s.values():
            v["status"] = "rehearsal"
    return p


def read(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf8")
    os.replace(tmp, path)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def values(p) -> dict:
    return {k: v["value"] for k, v in p["settings"].items()}


def validate_value(name, value) -> None:
    if name in CHOICES and value not in CHOICES[name]:
        raise ValueError(f"{name} must be one of {CHOICES[name]}")
    if name in RANGES:
        low, high = RANGES[name]
        whole = name in ("risk_window", "random_days_draws", "retrospective_permutations", "min_active_days", "bootstrap_block", "bootstrap_draws")
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or not low <= value <= high:
            raise ValueError(f"{name} must be {'a whole number' if whole else 'a number'} between {low} and {high}")


def approve(folder, name, by, value=None) -> dict:
    """Record a decision. Without a value, the current value is approved."""
    folder = Path(folder)
    p = read(folder / "protocol.json")
    if (folder / "frozen.json").exists():
        raise ValueError("this protocol is frozen. A different protocol needs a new study folder")
    if name not in p["settings"]:
        raise ValueError(f"unknown setting {name}; choose from {sorted(p['settings'])}")
    if not by.strip():
        raise ValueError("say who approved it")
    old = p["settings"][name]
    value = old["value"] if value is None else value
    if value is None:
        raise ValueError(f"{name} has no value yet")
    validate_value(name, value)
    p["settings"][name] = _s(value, APPROVED, f"{old['note']} | approved by {by}, {now()[:10]} (was {old['value']}, {old['status']})")
    write(folder / "protocol.json", p)
    return p


def open_settings(p) -> list[str]:
    return [k for k, v in p["settings"].items() if v["status"] not in (APPROVED, "rehearsal") or v["value"] is None]
