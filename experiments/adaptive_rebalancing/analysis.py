"""Tables from finished validation results: conditions, paired contrasts, behaviour, proposed success criteria."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.adaptive_rebalancing import protocol

YEAR = 252
METRICS = ("sharpe", "log_growth", "total_return", "volatility", "sortino", "max_drawdown", "turnover_per_year", "cost_drag",
           "gross_log_growth", "trading_days", "trade_days", "effective_assets", "largest_weight")
# (label, treatment, control, component whose activity decides whether the contrast is informative)
CONTRASTS = (("disagreement awareness", "disagreement", "ensemble", "disagreement"),
             ("risk awareness alone", "risk_only", "ensemble", "risk"),
             ("risk awareness", "disagreement_risk", "disagreement", "risk"),
             ("disagreement given risk", "disagreement_risk", "risk_only", "disagreement"),
             ("full method", "disagreement_risk", "ensemble", None),
             ("disagreement vs trading less", "disagreement", "constant_matched", None),
             ("full method vs trading less", "disagreement_risk", "constant_matched", None),
             ("full method vs weekly", "disagreement_risk", "weekly", None),
             ("full method vs monthly", "disagreement_risk", "monthly", None),
             ("full method vs Vivek's overlay", "disagreement_risk", "vivek_overlay", None))
SETS = {"random_days": "random_days_mean", "retrospective": "retrospective_mean (diagnostic)"}


MIN_VOLATILITY = 1e-3        # Study 1 (metrics.performance): Sharpe is undefined unless annualised volatility exceeds 0.1%


def sharpe(r) -> np.ndarray:
    """Study 1's definition along the last axis, including its minimum volatility. Undefined values are NaN, never inf or 0."""
    r = np.asarray(r, dtype=float)
    sd = r.std(-1, ddof=1)
    defined = sd * np.sqrt(YEAR) > MIN_VOLATILITY           # also False when r contains NaN
    return np.where(defined, r.mean(-1) / np.where(defined, sd, 1) * np.sqrt(YEAR), np.nan)


def paired_bootstrap(a, b, block, draws, seed=0) -> dict:
    """95% percentile intervals for a minus b, resampling the SAME blocks of days for both (circular blocks).
    b may hold several series, one per row; then the control is the MEAN of their separate Sharpe ratios and growth rates.
    If the statistic is undefined in any draw, the interval is undefined: dropping such draws would bias it.
    The interval describes day-to-day sampling noise within one two-year history, not uncertainty about other markets."""
    a, b = np.asarray(a, dtype=float), np.atleast_2d(np.asarray(b, dtype=float))
    if a.shape != b.shape[1:]:
        raise ValueError("paired comparison needs identical days")
    n = len(a)
    starts = np.random.default_rng(seed).integers(0, n, (draws, -(-n // block)))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    out = {}
    for name, f in (("sharpe", sharpe), ("growth", lambda r: np.log1p(r).mean(-1) * YEAR)):
        d = f(a[idx]) - np.mean([f(x[idx]) for x in b], axis=0)
        bad = int((~np.isfinite(d)).sum())
        low, high = (np.nan, np.nan) if bad else np.quantile(d, [.025, .975])
        if name == "sharpe":
            out["undefined_draws"] = bad
        out.update({f"{name}_difference": float(f(a) - np.mean([f(x) for x in b])), f"{name}_ci_low": float(low), f"{name}_ci_high": float(high)})
    return out


def load(folder):
    """All finished conditions of one frozen protocol: summary rows, daily steps and decision logs."""
    frozen = protocol.read(Path(folder) / "frozen.json")["sha256"]
    rows, steps, logs = [], {}, {}
    for f in sorted((Path(folder) / "results").glob("*/*/summary.json")):
        s = protocol.read(f)
        if s["frozen_sha256"] != frozen:
            raise ValueError(f"{f.parent} belongs to another protocol")
        rows.append(s)
        key = (s["ensemble"] or ("funded" if s["condition"] == "individual_funded" else ""), s["member"] or s["condition"])
        steps[key] = pd.read_csv(f.parent / "steps.csv", index_col="date", parse_dates=["date", "decision"])
        if s["ensemble"]:
            logs[key] = pd.read_csv(f.parent / "decisions.csv", parse_dates=["decision"])
    days = {tuple(s.index) for s in steps.values()}
    if len(days) != 1:
        raise ValueError("results cover different dates and cannot be paired")
    return pd.DataFrame(rows), steps, logs


def tables(folder) -> dict:
    p = protocol.read(Path(folder) / "protocol.json")
    v, frozen = protocol.values(p), protocol.read(Path(folder) / "frozen.json")
    t, steps, logs = load(folder)
    simple = {k: np.expm1(s.log_return.to_numpy()) for k, s in steps.items()}
    original, funded = (t[t.condition == c].set_index("member") for c in ("individual", "individual_funded"))
    boot = lambda a, b: paired_bootstrap(a, b, v["bootstrap_block"], v["bootstrap_draws"])
    mean = lambda m: {**{k: m[k].mean(skipna=False) for k in METRICS},      # one undefined run makes the mean undefined
                      **{f"{k}_sd": m[k].std(ddof=1, skipna=False) for k in ("sharpe", "log_growth", "max_drawdown")}}
    out, contrasts, activity, behaviour, reasons, draws = [], [], [], [], [], []
    for name, members in frozen["inputs"]["ensembles"].items():
        here = t[t.ensemble == name].set_index("condition")
        # Means of separate results, never the result of an averaged portfolio.
        out.append(dict(ensemble=name, condition="individual_mean", runs=3, **mean(original.loc[members])))
        out.append(dict(ensemble=name, condition="individual_funded_mean", runs=3, **mean(funded.loc[members])))
        core = [c for c in here.index if not c.startswith(tuple(SETS))]
        out += [dict(ensemble=name, condition=c, runs=1, **{k: here.loc[c, k] for k in METRICS}) for c in core]
        # Ensembling: against the members under the SAME borrowing limit. The unmatched version is kept for transparency.
        for label, m, key in (("ensembling", funded, "funded"), ("ensembling (unmatched, Study 1 members)", original, "")):
            contrasts.append(dict(ensemble=name, contrast=label, treatment="ensemble", control="mean of 3 members",
                                  **boot(simple[name, "ensemble"], [simple[key, i] for i in members]),
                                  **_differences(here.loc["ensemble"], m.loc[members, list(METRICS)].mean(skipna=False))))
        for label, a, b, component in CONTRASTS:
            if a not in here.index or b not in here.index:
                continue
            row = dict(ensemble=name, contrast=label, treatment=a, control=b, **boot(simple[name, a], simple[name, b]),
                       **_differences(here.loc[a], here.loc[b]))
            if component:
                days = int(here.loc[a, f"{component}_changed_trade_days"])
                row.update(active_days=days, reading="informative" if days >= v["min_active_days"] else "inconclusive: component rarely active")
            contrasts.append(row)
        for prefix, label in SETS.items():
            r = here[here.index.str.startswith(prefix)]
            if len(r):
                out.append(dict(ensemble=name, condition=label, runs=len(r), **mean(r)))
                contrasts.append(dict(ensemble=name, contrast=f"disagreement vs {label}", treatment="disagreement", control=f"mean of {len(r)} draws",
                                      **boot(simple[name, "disagreement"], [simple[name, i] for i in r.index]),
                                      **_differences(here.loc["disagreement"], r[list(METRICS)].mean(skipna=False)),
                                      draws_with_lower_sharpe=int((r["sharpe"] < here.loc["disagreement", "sharpe"]).sum())
                                      if np.isfinite([*r["sharpe"], here.loc["disagreement", "sharpe"]]).all() else np.nan))
                draws += [dict(ensemble=name, draw=i, **{k: r.loc[i, k] for k in ("mean_step", *METRICS)}) for i in r.index]
        c = {k: here.loc[k, "sharpe"] for k in ("ensemble", "disagreement", "risk_only", "disagreement_risk")}
        contrasts.append(dict(ensemble=name, contrast="interaction (descriptive)", treatment="disagreement_risk + ensemble", control="disagreement + risk_only",
                              sharpe_difference=c["disagreement_risk"] + c["ensemble"] - c["disagreement"] - c["risk_only"]))
        for a, others in (("disagreement", {"disagreement": "ensemble"}), ("risk_only", {"risk": "ensemble"}),
                          ("disagreement_risk", {"risk": "disagreement", "disagreement": "risk_only"})):
            for component, b in others.items():
                x, y = (steps[name, k] for k in (a, b))
                activity.append(dict(ensemble=name, condition=a, component=component, days=len(logs[name, a]) - 1,
                                     high_state_days=int(logs[name, a].iloc[1:][f"high_{component}"].sum()),
                                     **{k: here.loc[a, f"{component}_{k}"] for k in ("changed_decision_days", "changed_trade_days", "changed_trade_episodes",
                                                                                    "mean_trade_change")},
                                     compared_with=b, days_with_different_turnover=int((np.abs(x.turnover - y.turnover) > 1e-4).sum()),
                                     informative=bool(here.loc[a, f"{component}_changed_trade_days"] >= v["min_active_days"])))
        for c in core:
            log = logs[name, c].iloc[1:]
            behaviour.append(dict(ensemble=name, condition=c, **{k: here.loc[c, k] for k in (
                "mean_step", "skipped", "funding_cuts", "orders_below_threshold", "share_high_disagreement", "share_high_risk",
                "mean_estimated_risk", "risk_unavailable")},
                share_both_high=float((log.high_disagreement & log.high_risk).mean()),
                share_moved_to_reference=float((log.direction == "reference").mean()),
                share_risk_lowering_orders=float((log.execute & (log.risk_expected < log.risk_current)).mean()),
                share_held_no_candidate=float(log.reason.str.startswith("high_risk_no_candidate").mean())))
            reasons += [dict(ensemble=name, condition=c, reason=r, days=int(d)) for r, d in log.reason.value_counts().items()]
    for row in contrasts:
        if not np.isfinite([row["sharpe_difference"], row.get("sharpe_ci_low", 0), row.get("sharpe_ci_high", 0)]).all():
            row["reading"] = "inconclusive: Sharpe undefined"
    fixed = t[t.condition.isin(["ew_rebalance", "ew_hold", "inverse_vol_hold"])]
    out += [dict(ensemble="benchmark", condition=r["condition"], runs=1, **{k: r[k] for k in METRICS}) for _, r in fixed.iterrows()]
    b = t[~t.condition.str.startswith(tuple(SETS))]
    borrowing = b[["ensemble", "condition", "member", "estimated_borrowing_max", "realised_borrowing_max", "realised_borrowing_mean",
                   "realised_borrowing_days", "days_realised_above_limit"]]
    individuals = original[list(METRICS)].join(funded[list(METRICS)], rsuffix="_funded")
    individuals["sharpe_effect_of_limit"] = individuals["sharpe_funded"] - individuals["sharpe"]
    result = dict(conditions=pd.DataFrame(out), contrasts=pd.DataFrame(contrasts), activity=pd.DataFrame(activity), borrowing=borrowing,
                  individuals=individuals.reset_index(), random_draws=pd.DataFrame(draws), behaviour=pd.DataFrame(behaviour),
                  reasons=pd.DataFrame(reasons))
    result["criteria"] = criteria(result, v)
    return result


def _differences(a, b) -> dict:
    return dict(drawdown_difference=a["max_drawdown"] - b["max_drawdown"], volatility_difference=a["volatility"] - b["volatility"],
                cost_difference=a["cost_drag"] - b["cost_drag"], turnover_difference=a["turnover_per_year"] - b["turnover_per_year"])


def verdict(active_days, needed, rows) -> str:
    """rows: criterion key -> True, False, or None when it is undefined. Checked in this order, so neither a rarely active
    risk branch nor an undefined number is ever read as evidence, for or against."""
    if active_days < needed:
        return "inconclusive: the risk branch rarely changed trades"
    if None in (rows["higher"], rows["ci_above_zero"], rows["ci_below_zero"]):
        return "inconclusive: the primary Sharpe comparison is undefined"
    if rows["higher"] and rows["supporting"] is None:
        return "inconclusive: a supporting criterion is undefined"
    if rows["ci_above_zero"] and rows["supporting"]:
        return "supported"
    if rows["higher"]:
        return "suggestive: interval includes zero" if rows["supporting"] else "mixed: higher Sharpe, but a supporting criterion failed"
    return "contradicted: interval below zero" if rows["ci_below_zero"] else "not supported"


def holds(value, test) -> bool | None:
    """test(value), or None when the value is missing or not finite. A comparison with NaN is False, which would look like a failure."""
    return bool(test(value)) if np.isfinite(value) else None


def criteria(t, v) -> pd.DataFrame:
    """PROPOSED criteria for the primary homogeneous ensemble: Condition 4 against Condition 3. Sharpe is primary."""
    name = f"homogeneous_{v['primary_algorithm']}_{v['primary_mode']}"
    c = t["contrasts"].query("ensemble == @name").set_index("contrast")
    risk, less, days = c.loc["risk awareness"], c.loc["full method vs trading less"], int(c.loc["risk awareness"].active_days)
    positive = lambda x: x > 0
    higher, above, below = holds(risk.sharpe_difference, positive), holds(risk.sharpe_ci_low, positive), holds(risk.sharpe_ci_high, lambda x: x < 0)
    growth = holds(risk.growth_difference, lambda x: x >= -v["growth_tolerance"])
    depth, control = holds(risk.drawdown_difference, lambda x: x >= 0), holds(less.sharpe_difference, positive)
    support = (growth, depth, control)
    supporting = False if False in support else None if None in support else True
    rows = [("precondition", f"Risk branch changed executed trades on at least {v['min_active_days']} days", days, days >= v["min_active_days"]),
            ("primary", "Sharpe higher than disagreement-only", risk.sharpe_difference, higher),
            ("primary", "Lower end of its 95% interval above zero", risk.sharpe_ci_low, above),
            ("supporting", f"Net log growth lower by at most {v['growth_tolerance']:g} per year", risk.growth_difference, growth),
            ("supporting", "Maximum drawdown not deeper", risk.drawdown_difference, depth),
            ("supporting", "Sharpe higher than the matched constant step", less.sharpe_difference, control),
            ("reported", "Change in trading cost per year (already inside Sharpe and growth)", risk.cost_difference, None),
            ("reported", "Change in turnover per year", risk.turnover_difference, None),
            ("reported", "Net log growth difference, 95% interval, low", risk.growth_ci_low, None),
            ("reported", "Net log growth difference, 95% interval, high", risk.growth_ci_high, None)]
    out = pd.DataFrame([dict(role=r, criterion=a, value=float(b), met="" if r == "reported" else "undefined" if m is None else "yes" if m else "no") for r, a, b, m in rows])
    word = verdict(days, v["min_active_days"], dict(higher=higher, ci_above_zero=above, ci_below_zero=below, supporting=supporting))
    return pd.concat([out, pd.DataFrame([dict(role="VERDICT", criterion=word, value=np.nan, met="")])], ignore_index=True)
