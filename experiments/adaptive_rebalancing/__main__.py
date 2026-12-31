"""Study 2 command line. Run from the repository root; GUIDE.md explains each step.

    python -m experiments.adaptive_rebalancing COMMAND --help

  Any time:              verify-study1, rehearse, checkpoints
  Study 2, in order:     init, approve (each setting), calibrate, freeze, validate, analyse
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from time import perf_counter

import pandas as pd

from experiments.adaptive_rebalancing import analysis, experiment, plots, protocol, study1


def show(p) -> None:
    for k, s in p["settings"].items():
        print(f"  {s['status']:12s} {k:22s} {s['value']}   [{s['note']}]")


def analyse(folder) -> None:
    frozen = experiment.load_frozen(folder)
    done = folder / "validation.json"
    if not done.exists() or protocol.read(done)["frozen_sha256"] != frozen["sha256"]:
        raise ValueError("validation is not complete")
    t, (_, steps, logs), surrogate = analysis.tables(folder), analysis.load(folder), frozen["inputs"]["rehearsal"]
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    for name, table in t.items():
        if surrogate:
            table = table.assign(SURROGATE=True)
        table.to_csv(out / f"{name}.csv", index=False)
    plots.report(out / "figures", t, steps, logs, frozen, surrogate)
    if surrogate:
        print("*** SURROGATE REHEARSAL: these numbers test the code and are not results ***")
    cols = ["ensemble", "condition", "sharpe", "log_growth", "volatility", "max_drawdown", "turnover_per_year", "cost_drag"]
    print(t["conditions"][cols].round(3).to_string(index=False))
    print("\nPaired contrasts (Sharpe difference, 95% block-bootstrap interval)")
    print(t["contrasts"][["ensemble", "contrast", "sharpe_difference", "sharpe_ci_low", "sharpe_ci_high", "growth_difference",
                          "drawdown_difference", "cost_difference", "active_days", "reading"]].round(3).to_string(index=False))
    print("\nDid each component really act? (days on which it changed the decision, and the executed trades)")
    print(t["activity"].drop(columns=["days", "compared_with"]).round(3).to_string(index=False))
    print("\nBorrowing, share of wealth: estimated when the order was sent, and realised at the broker")
    print(t["borrowing"].query("member == '' or condition != 'individual'").round(4).to_string(index=False))
    print("\nProposed success criteria, primary ensemble")
    print(t["criteria"].round(3).to_string(index=False))
    print("tables and figures in", out)


def rehearse(out) -> None:
    """The whole pipeline on fake policies and fake prices."""
    from experiments.adaptive_rebalancing import fixtures
    from experiments.generalisation_robustness import surrogate
    if out.exists():
        raise ValueError(f"{out} exists: choose a new folder")
    snapshot = out / "surrogate.csv"
    surrogate.main(["--out", str(snapshot)])
    source = fixtures.study1_folder(out / "fixture_study1", snapshot)
    study2 = out / "study2"
    study2.mkdir()
    protocol.write(study2 / "protocol.json", protocol.default(rehearsal=True))
    for step in ("calibrate", "freeze", "validate"):
        t = perf_counter()
        args = (study2, "rehearsal") if step == "freeze" else (study2, source, snapshot)
        getattr(experiment, step)(*args)
        print(f"{step}: {perf_counter() - t:.0f} s", flush=True)
    analyse(study2)


def main(argv=None) -> None:
    warnings.filterwarnings("ignore", category=getattr(pd.errors, "Pandas4Warning", FutureWarning))
    p = argparse.ArgumentParser(prog="adaptive_rebalancing", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, help, *names):
        s = sub.add_parser(name, help=help)
        for n in names:
            s.add_argument(f"--{n}", type=Path, required=True)
        return s
    command("verify-study1", "check that no Study 1 or team file changed")
    command("rehearse", "full dry run on fake policies and prices", "out")
    s = command("checkpoints", "state of the 18 Study 1 runs", "study1")
    s.add_argument("--rehearsal", action="store_true")
    s = command("init", "create a Study 2 folder", "study2")
    s.add_argument("--rehearsal", action="store_true")
    command("status", "show the protocol and progress", "study2")
    s = command("approve", "approve a setting, or change and approve it", "study2")
    s.add_argument("--setting", required=True)
    s.add_argument("--value", help='only to change it. JSON, e.g. 0.75 or "DDPG"')
    s.add_argument("--by", required=True)
    command("calibrate", "thresholds from 2016-2021 only", "study2", "study1", "snapshot")
    s = command("freeze", "lock protocol, thresholds, checkpoints, data and code", "study2")
    s.add_argument("--by", required=True)
    command("validate", "evaluate all conditions on 2022-2023", "study2", "study1", "snapshot")
    command("analyse", "tables and figures", "study2")
    a = p.parse_args(argv)

    if a.command == "verify-study1":
        r = study1.verify_source()
        print(json.dumps(r, indent=2))
        if not r["ok"]:
            raise ValueError("Study 1 files differ from the frozen commit")
    elif a.command == "rehearse":
        rehearse(a.out)
    elif a.command == "checkpoints":
        t = study1.discover(a.study1, rehearsal=a.rehearsal)
        print(t.drop(columns="run").to_string(index=False), f"\nready: {(t.state == 'ok').sum()} of 18")
    elif a.command == "init":
        if (a.study2 / "protocol.json").exists():
            raise ValueError("this study already exists")
        a.study2.mkdir(parents=True, exist_ok=True)
        protocol.write(a.study2 / "protocol.json", protocol.default(a.rehearsal))
        show(protocol.default(a.rehearsal))
    elif a.command == "status":
        show(protocol.read(a.study2 / "protocol.json"))
        for f in ("calibration.json", "frozen.json", "validation.json"):
            print(f"  {f}: {'yes' if (a.study2 / f).exists() else 'no'}")
        print(f"  finished conditions: {len(list((a.study2 / 'results').glob('*/*/summary.json')))}")
    elif a.command == "approve":
        value = None
        if a.value is not None:
            try:
                value = json.loads(a.value)
            except json.JSONDecodeError:
                value = a.value                         # allows --value DDPG without quotes
        show(protocol.approve(a.study2, a.setting, a.by, value))
    elif a.command == "calibrate":
        r = experiment.calibrate(a.study2, a.study1, a.snapshot)
        for name, t in r["thresholds"].items():
            print(f"{name}: high disagreement > {t['high_disagreement']:.4f}, high risk > {t['high_risk']:.4f}, "
                  f"matched step {t['matched_step']:.4f} ({t['first']} to {t['last']})")
            b = t["training_behaviour"]["disagreement_risk"]
            print("   full method in training, days per reason:", b["reasons"])
            print(f"   the risk branch changed the decision on {b['risk_changed_decision_days']} and the executed trades on "
                  f"{b['risk_changed_trade_days']} of {t['training_days']} training days")
            for w in t["warnings"]:
                print("   WARNING:", w)
        print("data quality:", {k: v for k, v in r["data_quality"].items() if k != "per_asset"})
    elif a.command == "freeze":
        print("frozen", experiment.freeze(a.study2, a.by)["sha256"])
    elif a.command == "validate":
        print("results in", experiment.validate(a.study2, a.study1, a.snapshot))
    elif a.command == "analyse":
        analyse(a.study2)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(f"REFUSED: {exc}")
