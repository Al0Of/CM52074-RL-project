"""Command line. Run from the repository root; GUIDE.md explains each step.

    python -m experiments.generalisation_robustness COMMAND --help

  Checks (no study needed):   timing, smoke
  Study 1, in order:          init, confirm, reference, accept-reference, run-all, status, analyse
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from time import perf_counter

import pandas as pd

from experiments.generalisation_robustness import agents, episode, evaluation, protocol, study, training
from experiments.generalisation_robustness.config import ALGORITHMS, reference
from experiments.generalisation_robustness.data import make_data

PLACEHOLDER_GAMMA = 0.95    # timing and smoke tests only: gamma does not affect speed or whether the code runs


def timing(cfg, snapshot, steps):
    """Seconds per step for each algorithm. Nothing is saved, and no learning result is reported."""
    import torch
    torch.set_num_threads(cfg.threads)
    data = make_data(cfg, snapshot).build()
    rows = []
    for name in ALGORITHMS:
        c = cfg.with_(algorithm=name)
        agent = agents.build(c, len(data.features))
        act = lambda s: agent.select_action(s, noise=True)
        episode.run(data.train_env, act, agent=agent, max_steps=c.batch_size + 20)     # fill the buffer, warm up
        t = perf_counter()
        episode.run(data.train_env, act, agent=agent, max_steps=steps)
        train = (perf_counter() - t) / steps
        t = perf_counter()
        n = len(episode.evaluate(data.val_env, agent).steps)
        val = (perf_counter() - t) / n
        hours = cfg.epochs * (1455 * train + n * val + 3) / 3600
        rows.append(dict(algorithm=name, ms_per_train_step=1e3 * train, ms_per_val_step=1e3 * val,
                         hours_per_run=hours, hours_for_6_runs=6 * hours))
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False), f"\n18 runs ({cfg.epochs} epochs, one at a time): {t.hours_for_6_runs.sum():.1f} h")


def smoke(snapshot, out):
    for mode in ("real", "permuted"):
        cfg = reference(mode=mode, epochs=2, gamma=PLACEHOLDER_GAMMA, notes="smoke test, placeholder gamma")
        run = training.train(cfg, snapshot, out)
        tables = evaluation.evaluate_run(run, snapshot)
        study.report_run(run, tables)
        if json.loads((run / "run.json").read_text())["SURROGATE_DATA"]:
            print("*** SURROGATE DATA: tests the code, not a result ***")
        cols = ["policy", "reward_per_year", "total_return", "log_growth", "sharpe", "max_drawdown", "turnover_per_year", "cost_drag"]
        print(tables["summary"].query("split == 'validation'")[cols].round(3).to_string(index=False))


def show(p):
    for k, s in p["settings"].items():
        value = ", ".join(s["value"]) if isinstance(s["value"], list) else s["value"]
        print(f"  {s['status']:10s} {k:21s} {value}   [{s['source']}]")


def main(argv=None):
    warnings.filterwarnings("ignore", category=getattr(pd.errors, "Pandas4Warning", FutureWarning))
    warnings.filterwarnings("ignore", message=".*requires_grad=True to a scalar.*")
    p = argparse.ArgumentParser(prog="generalisation_robustness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, help, snapshot=False, needs_study=True):
        s = sub.add_parser(name, help=help)
        if needs_study:
            s.add_argument("--study", type=Path, required=True)
        if snapshot:
            s.add_argument("--snapshot", type=Path, required=True)
        return s
    s = command("timing", "measure speed on this machine", True, False)
    s.add_argument("--steps", type=int, default=300)
    s = command("smoke", "two short DDPG runs", True, False)
    s.add_argument("--out", type=Path, required=True)
    s = command("init", "create a study folder with its protocol file")
    s.add_argument("--rehearsal", action="store_true", help="1-epoch dry run on surrogate prices")
    s = command("confirm", "record a confirmed setting")
    s.add_argument("--setting", required=True)
    s.add_argument("--value", required=True, help="JSON value, e.g. 0.95")
    s.add_argument("--by", required=True, help="who confirmed it")
    for name, h in (("reference", "train and evaluate DDPG / permuted / seed 0"), ("run-all", "run every unfinished experiment")):
        s = command(name, h, True)
        s.add_argument("--resume-every", type=int, default=1, help="epochs between full-state saves (default 1)")
    s = command("accept-reference", "record the decision to continue")
    s.add_argument("--by", required=True)
    s.add_argument("--note", required=True)
    command("reference-report", "show the reference result")
    command("status", "progress of the 18 runs")
    command("analyse", "combined tables and figures")
    a = p.parse_args(argv)

    if a.command == "timing":
        timing(reference(gamma=PLACEHOLDER_GAMMA), a.snapshot, a.steps)
    elif a.command == "smoke":
        smoke(a.snapshot, a.out)
    elif a.command == "init":
        if (a.study / "protocol.json").exists():
            p.error("this study already exists")
        a.study.mkdir(parents=True, exist_ok=True)
        protocol.save(a.study, protocol.rehearsal() if a.rehearsal else protocol.default())
        show(protocol.load(a.study))
    elif a.command == "confirm":
        show(protocol.confirm(a.study, a.setting, json.loads(a.value), a.by))
    elif a.command == "reference":
        study.reference(a.study, a.snapshot, a.resume_every)
        print(study.reference_report(a.study))
    elif a.command == "reference-report":
        print(study.reference_report(a.study))
    elif a.command == "accept-reference":
        study.accept_reference(a.study, a.by, a.note)
    elif a.command == "run-all":
        failed = study.run_all(a.study, a.snapshot, a.resume_every)
        print(study.status(a.study).to_string(index=False))
        if failed:
            sys.exit(f"{len(failed)} run(s) failed: {failed}")
    elif a.command == "status":
        show(protocol.load(a.study))
        print(study.status(a.study).to_string(index=False))
    elif a.command == "analyse":
        out = study.analyse(a.study)
        print(pd.read_csv(out / "seeds_performance.csv").query("split == 'validation'").round(3).to_string(index=False))
        print("tables and figures in", out)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(f"REFUSED: {exc}")
