"""Calibration, freezing and validation. Order: approve -> calibrate -> freeze -> validate."""
from __future__ import annotations

import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.adaptive_rebalancing import overlay, portfolio, protocol, rules, simulate, study1
from experiments.generalisation_robustness import benchmarks, metrics
from experiments.generalisation_robustness.data import REPO, sha256, source_hash

HERE = Path(__file__).parent
CODE = tuple(f"experiments/adaptive_rebalancing/{f}.py" for f in ("study1", "portfolio", "rules", "simulate", "experiment", "analysis", "overlay"))
PARITY = 1e-5           # tolerated difference from Study 1's saved evaluation (float32 inference on another machine)


def code_hash() -> str:
    return source_hash(CODE)


def data_quality(prices: pd.DataFrame) -> dict:
    """Missing or stale quotes make estimated risk look too low. Prompted by Arvin's missing-price study
    (environment_validation/findings.md), which recommends reporting stale runs before trusting volatility."""
    unchanged = prices.diff().eq(0)
    longest = {c: int(s.groupby((~s).cumsum()).sum().max()) for c, s in unchanged.items()}
    return dict(missing=int(prices.isna().sum().sum()), longest_unchanged_run=max(longest.values()), per_asset=longest)


class Context:
    """Verified members, data and proposals for all ensembles of one protocol. Read-only on Study 1."""

    def __init__(self, folder, study1_folder, snapshot):
        self.folder, self.p = Path(folder), protocol.read(Path(folder) / "protocol.json")
        v, rehearsal = protocol.values(self.p), self.p["rehearsal"]
        lock = study1.verify_source()
        if not lock["ok"]:
            raise ValueError(f"Study 1 source differs from commit {lock['commit']}: changed {lock['changed']}, added {lock['added']}")
        if v["primary_algorithm"] is None or v["primary_mode"] is None:
            raise ValueError("primary_algorithm and primary_mode are unresolved")
        torch.set_num_threads(1)
        study1.check_snapshot(study1_folder, snapshot)
        self.ensembles = study1.ensembles(v["primary_algorithm"], v["primary_mode"])
        cells = list(dict.fromkeys(c for e in self.ensembles.values() for c in e))
        for e in self.ensembles.values():
            study1.check_members(e)
        runs = study1.select(study1_folder, cells, rehearsal=rehearsal)
        self.members = {c: study1.Member(c, runs[c], snapshot) for c in cells}
        self.data = study1.load_data(next(iter(self.members.values())), snapshot)
        self.snapshot_sha256, self.values, self.costs = sha256(snapshot), v, simulate.costs_of(self.data)
        self.cache, self.parity = {}, []

    def prices(self, split) -> pd.DataFrame:
        """Prices the risk estimate may use. Calibration never receives validation prices."""
        return self.data.Y_train if split == "train" else pd.concat([self.data.Y_train, self.data.Y_val])

    def individual(self, cell, split):
        """Condition 1, by Study 1's evaluator. Refused unless it reproduces Study 1's saved result."""
        if (cell, split) not in self.cache:
            ep = self.members[cell].evaluate(self.data, split)
            check = self.members[cell].parity(split, ep)
            self.parity.append(check)
            if max(check["metrics"], check["proposed"], check["executed"]) > PARITY:
                raise ValueError(f"Study 1's saved evaluation is not reproduced: {check}")
            self.cache[cell, split] = ep
        return self.cache[cell, split]

    def nominal(self, name, split) -> simulate.Nominal:
        cells = self.ensembles[name]
        return simulate.Nominal([self.members[c].name for c in cells], [self.individual(c, split) for c in cells])

    def funded_individual(self, cell):
        """Condition 1 under the ensembles' borrowing limit: one member's own proposals, followed fully every day."""
        cov = portfolio.Covariance(self.prices("validation"), self.values["risk_window"])
        nominal = simulate.Nominal([self.members[cell].name], [self.individual(cell, "validation")])
        return simulate.run(self.data.eval_env("validation"), nominal, rules.follow, rules.Params(step=1, **UNLIMITED), cov, self.costs,
                            self.values["order_borrowing_limit"])

    def simulate(self, name, split, rule, params, without=None):
        cov = portfolio.Covariance(self.prices(split), self.values["risk_window"])
        return simulate.run(self.data.eval_env(split), self.nominal(name, split), rule, params, cov, self.costs,
                            self.values["order_borrowing_limit"], without)

    def inputs(self) -> dict:
        return dict(rehearsal=self.p["rehearsal"], snapshot_sha256=self.snapshot_sha256, study2_code_sha256=code_hash(),
                    study1=study1.verify_source(), policies={m.name: m.sha256 for m in self.members.values()},
                    ensembles={k: [self.members[c].name for c in v] for k, v in self.ensembles.items()},
                    vivek_overlay_sha256=overlay.SHA256 if self.values["vivek_overlay"] == "on" else None)


UNLIMITED = dict(high_disagreement=np.inf, high_risk=np.inf)


ADAPTIVE = {"disagreement": rules.disagreement_rule, "risk_only": rules.risk_only_rule, "disagreement_risk": rules.disagreement_risk_rule}


def activity(log) -> dict:
    """For each component of the rule: on how many days did it change the decision, and the trades really executed?
    `episodes` counts separate runs of consecutive days, because ten days in one crisis are not ten pieces of evidence."""
    z, out = log.iloc[1:], {}
    for k in ("disagreement", "risk"):
        if f"{k}_changed_trade" in z:
            t = z[f"{k}_changed_trade"].astype(bool)
            out.update({f"{k}_changed_decision_days": int(z[f"{k}_changed_decision"].sum()), f"{k}_changed_trade_days": int(t.sum()),
                        f"{k}_changed_trade_episodes": int((t & ~t.shift(fill_value=False)).sum()),
                        f"{k}_mean_trade_change": float(z.loc[t, f"{k}_trade_change"].mean()) if t.any() else 0.0})
    return out


def calibrate(folder, study1_folder, snapshot) -> dict:
    """Thresholds from the real 2016-2021 prices only: quantiles of disagreement, and of the risk of the unmodified
    ensemble's own holdings. constant_matched gets the same AVERAGE step as Condition 3 had in training."""
    folder = Path(folder)
    if (folder / "frozen.json").exists():
        raise ValueError("this protocol is frozen")
    x = Context(folder, study1_folder, snapshot)
    v, out = x.values, {}
    for name in x.ensembles:
        params = rules.Params(step=v["adjustment_step"], reference=v["safer_reference"], **UNLIMITED)
        _, log = x.simulate(name, "train", rules.follow, params)
        days = pd.DatetimeIndex(log.decision)
        if days.max() >= pd.Timestamp(x.data.val_start):
            raise ValueError("calibration reached the validation period")
        r = log.risk_current[1:].dropna()               # the first decision still holds only cash
        high_d, high_r = float(log.disagreement.quantile(v["disagreement_quantile"])), float(r.quantile(v["risk_quantile"]))
        share = float((log.disagreement > high_d).mean())
        warnings = []
        if share < (1 - v["disagreement_quantile"]) / 2:
            warnings.append(f"disagreement is saturated: only {share:.1%} of training days lie above its quantile, so the rule will rarely act")
        behaviour, calibrated = {}, rules.Params(v["adjustment_step"], high_d, high_r, v["safer_reference"], v["min_risk_reduction"])
        for c, rule in ADAPTIVE.items():        # how often each component would act in training. No performance is reported here
            _, z = x.simulate(name, "train", rule, calibrated, rules.WITHOUT[c])
            behaviour[c] = dict(reasons={k: int(n) for k, n in z.reason.value_counts().items()}, **activity(z))
        if behaviour["disagreement_risk"]["risk_changed_trade_days"] < .05 * len(log):
            warnings.append("the risk branch changes executed trades on fewer than 5% of training days: expect an inconclusive comparison")
        out[name] = dict(warnings=warnings, high_disagreement=high_d, high_risk=high_r, matched_step=1 - (1 - v["adjustment_step"]) * share,
                         training_share_high_disagreement=share, training_days=len(log), risk_days=len(r),
                         first=str(days.min().date()), last=str(days.max().date()),
                         training_behaviour=behaviour,
                         disagreement=log.disagreement.describe().round(6).to_dict(), risk=r.describe().round(6).to_dict())
    result = dict(time_utc=protocol.now(), settings=v, inputs=x.inputs(), thresholds=out, parity=x.parity,
                  data_quality=data_quality(x.prices("train")))
    protocol.write(folder / "calibration.json", result)
    return result


def freeze(folder, by) -> dict:
    """Fix the protocol, thresholds, checkpoints, data and code in one hashed record. Needs every setting approved."""
    folder = Path(folder)
    p = protocol.read(folder / "protocol.json")
    if (folder / "frozen.json").exists():
        raise ValueError("already frozen")
    still_open = protocol.open_settings(p)
    if still_open:
        raise ValueError(f"not approved yet: {', '.join(still_open)}")
    if not by.strip():
        raise ValueError("say who approved freezing")
    if not (folder / "calibration.json").exists():
        raise ValueError("run calibrate first")
    c = protocol.read(folder / "calibration.json")
    if c["settings"] != protocol.values(p):
        raise ValueError("settings changed after calibration: run calibrate again")
    if c["inputs"]["study2_code_sha256"] != code_hash():
        raise ValueError("code changed after calibration: run calibrate again")
    body = dict(protocol=p, thresholds=c["thresholds"], inputs=c["inputs"], by=by, time_utc=protocol.now(),
                python=platform.python_version(), torch=torch.__version__)
    body["sha256"] = protocol.digest(body)
    protocol.write(folder / "frozen.json", body)
    return body


def load_frozen(folder) -> dict:
    f = Path(folder) / "frozen.json"
    if not f.exists():
        raise ValueError("the protocol is not frozen: approve, calibrate and freeze first")
    b = protocol.read(f)
    if protocol.digest({k: v for k, v in b.items() if k != "sha256"}) != b["sha256"]:
        raise ValueError("frozen.json was edited after freezing")
    if protocol.digest(protocol.read(Path(folder) / "protocol.json")) != protocol.digest(b["protocol"]):
        raise ValueError("protocol.json differs from the frozen protocol")
    return b


def conditions(params, matched_step) -> dict:
    return {"ensemble": rules.follow, "disagreement": rules.disagreement_rule, "risk_only": rules.risk_only_rule,
            "disagreement_risk": rules.disagreement_risk_rule, "weekly": rules.every(5), "monthly": rules.every(21),
            "constant_step": rules.constant(params.step), "constant_matched": rules.constant(matched_step)}


def summary(ep, log=None, limit=1.0) -> dict:
    """Study 1's metrics plus execution counts. Borrowing appears twice: `estimated` is what the rule expected of its own order
    at decision time; `realised` is the broker's negative cash after each day's execution, as a share of wealth."""
    s, w = metrics.summarise(ep), ep.executed.to_numpy()
    w = w[w.sum(1) > .5]
    s.update(gross_log_growth=s["log_growth"] + s["cost_drag"], total_turnover=float(ep.steps.turnover.sum()),
             trading_days=int((ep.steps.trades > 0).sum()), largest_weight=float(w.max(1).mean()))
    borrowed = (-ep.steps.cash_weight).clip(lower=0)
    s.update(realised_borrowing_max=float(borrowed.max()), realised_borrowing_mean=float(borrowed.mean()),
             realised_borrowing_days=int((borrowed > 1e-6).sum()))
    if log is not None:
        z = log.iloc[1:]
        s.update(activity(log))
        s.update(estimated_borrowing_max=float(log.order_borrowing_estimate.max()),
                 days_realised_above_limit=int((borrowed > limit + 1e-6).sum()) if limit < 1 else 0)
        s.update(mean_step=float(z.step.mean()), skipped=float((~z.execute).mean()),
                 funding_cuts=float((z.funding_cut > 1e-6).mean()),
                 orders_below_threshold=float((z.execute & ~z.order_trades).mean()),
                 share_high_disagreement=float(z.high_disagreement.mean()), share_high_risk=float(z.high_risk.mean()),
                 mean_estimated_risk=float(z.risk_current.mean()), risk_unavailable=int((~z.risk_available).sum()))
    return s


def _save(out, ep, log, info) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ep.steps.to_csv(out / "steps.csv")
    ep.executed.to_csv(out / "executed_weights.csv")
    ep.proposed.to_csv(out / "submitted_targets.csv")
    if log is not None:
        log.to_csv(out / "decisions.csv", index=False)
    protocol.write(out / "summary.json", info)          # written last: its presence means the condition is complete


def validate(folder, study1_folder, snapshot) -> Path:
    """Evaluate every condition on 2022-2023. Finished conditions are skipped, so the command can be repeated."""
    folder = Path(folder)
    frozen = load_frozen(folder)
    x = Context(folder, study1_folder, snapshot)
    if x.inputs() != frozen["inputs"]:
        a, b = x.inputs(), frozen["inputs"]
        raise ValueError(f"inputs differ from the frozen protocol: {[k for k in b if a.get(k) != b[k]]}")
    results, v = folder / "results", x.values
    base = dict(split="validation", frozen_sha256=frozen["sha256"], surrogate=x.p["rehearsal"], final_test_accessed=False)

    def finished(out) -> bool:
        f = out / "summary.json"
        if not f.exists():
            return False
        if protocol.read(f)["frozen_sha256"] != frozen["sha256"]:
            raise ValueError(f"{out} belongs to another protocol")
        return True

    for cell, m in x.members.items():
        out = results / "individual" / m.name
        if not finished(out):
            ep = x.individual(cell, "validation")
            _save(out, ep, None, dict(base, condition="individual", ensemble="", member=m.name, **summary(ep)))
        out = results / "individual_funded" / m.name
        if not finished(out):
            ep, log = x.funded_individual(cell)
            _save(out, ep, log, dict(base, condition="individual_funded", ensemble="", member=m.name,
                                     **summary(ep, log, v["order_borrowing_limit"])))
    for name, spec in benchmarks.specs(x.data.Y_train).items():
        out = results / "benchmark" / name
        if name in ("ew_rebalance", "ew_hold", "inverse_vol_hold") and not finished(out):
            ep = benchmarks.run(x.data.eval_env("validation"), spec)
            _save(out, ep, None, dict(base, condition=name, ensemble="", member="", **summary(ep)))
    for name in x.ensembles:
        t = frozen["thresholds"][name]
        params = rules.Params(v["adjustment_step"], t["high_disagreement"], t["high_risk"], v["safer_reference"], v["min_risk_reduction"])
        todo = conditions(params, t["matched_step"])
        if v["vivek_overlay"] == "on":
            todo["vivek_overlay"] = overlay.rule(v["overlay_volatility"])
        if name == next(iter(x.ensembles)):             # random-day controls for the primary homogeneous ensemble only
            n = x.nominal(name, "validation")
            for i in range(v["random_days_draws"]):
                # Usable in advance: the frequency comes from training and each day is drawn independently of the data.
                flags = np.random.default_rng(protocol.RANDOM_DAYS_SEED + i).random(len(n.days)) < t["training_share_high_disagreement"]
                todo[f"random_days_{i:03d}"] = rules.on_days(flags)
            for i in range(v["retrospective_permutations"]):
                # NOT usable in advance: it needs the number of high-disagreement days in the whole validation period.
                high = np.random.default_rng(i).permutation(n.disagreement > params.high_disagreement)
                todo[f"retrospective_{i:03d}"] = rules.on_days(high, "retrospective_day")
        for condition, rule in todo.items():
            out = results / name / condition
            if finished(out):
                continue
            start = perf_counter()
            ep, log = x.simulate(name, "validation", rule, params, rules.WITHOUT.get(condition))
            if ep.steps.index.max() >= pd.Timestamp(x.data.test_start):
                raise ValueError("validation reached the final test period")
            _save(out, ep, log, dict(base, condition=condition, ensemble=name, member="", **summary(ep, log, v["order_borrowing_limit"]),
                                     seconds=round(perf_counter() - start, 2)))
            print(f"{name:32s} {condition}", flush=True)
    protocol.write(folder / "validation.json", dict(
        base, time_utc=protocol.now(), parity=x.parity, data_quality=data_quality(x.prices("validation"))))
    return results
