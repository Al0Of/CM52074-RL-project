"""Study 1: the 18-run matrix, its gates, the consistency checks and the combined analysis.

    STUDY/protocol.json              settings and their status
    STUDY/runs/<run_id>/             one folder per run
    STUDY/reference_accepted.json    a person's decision that the reference run is good enough to continue
    STUDY/analysis/                  combined tables and figures
"""
from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiments.generalisation_robustness import analysis, evaluation, plots, protocol, training
from experiments.generalisation_robustness.config import RunConfig
from experiments.generalisation_robustness.data import anchor_check, read_snapshot, sha256


class InconsistentRuns(ValueError):
    """Runs that must not be compared with each other."""


def read(path) -> dict:
    return json.loads(Path(path).read_text())


def evaluated(run_dir, epochs) -> Path:
    return Path(run_dir) / "evaluation" / f"epoch_{epochs:03d}"


def check_snapshot(p, snapshot) -> None:
    """Real studies accept only a genuine snapshot; a rehearsal accepts only a surrogate one."""
    manifest = Path(snapshot).with_suffix(".manifest.json")
    if not manifest.exists():
        raise ValueError(f"{manifest.name} is missing: the origin of the snapshot is unknown")
    m = read(manifest)
    if m["sha256"] != sha256(snapshot):
        raise ValueError("the snapshot does not match its manifest: the file was changed")
    if m["surrogate"] and not p["rehearsal"]:
        raise ValueError("surrogate prices are refused in a real study")
    if not m["surrogate"] and p["rehearsal"]:
        raise ValueError("a rehearsal uses surrogate prices only")
    s = p["settings"]["universe"]["value"]
    if not anchor_check(read_snapshot(snapshot), s, RunConfig().val_start).match.all():
        raise ValueError("snapshot prices do not match the prices behind the synthetic data")


def run_one(study, p, cell, snapshot, resume_every=1) -> Path:
    cfg = protocol.config(p, *cell)
    notes = {k: dict(status=v["status"], source=v["source"]) for k, v in p["settings"].items()}
    out = training.train(cfg, snapshot, Path(study) / "runs", provenance_notes=notes, resume_every=resume_every)
    done = evaluated(out, cfg.epochs)
    if not (done / "settings.json").exists():         # written last, so its presence means a full evaluation
        report_run(out, evaluation.evaluate_run(out, snapshot))
    return out


def report_run(run_dir, tables) -> None:
    run_dir = Path(run_dir)
    s, epochs, fig = read(run_dir / "run.json")["SURROGATE_DATA"], pd.read_csv(run_dir / "epochs.csv"), run_dir / "figures"
    fig.mkdir(exist_ok=True)
    plots.learning(epochs, fig / "learning.png", s)
    plots.wealth(tables["daily"], fig / "wealth_validation.png", surrogate=s)
    plots.gap(tables["gap"], fig / "gap.png", s)
    plots.costs(tables["costs"], fig / "costs.png", s)
    plots.frequency(tables["frequency"], fig / "frequency.png", surrogate=s)
    plots.regimes(tables["regimes"], fig / "regimes_validation.png", surrogate=s)
    plots.weights(tables["weights"], fig / "weights_validation.png", surrogate=s)


def reference(study, snapshot, resume_every=1) -> Path:
    p = protocol.load(study)
    check_snapshot(p, snapshot)
    return run_one(study, p, protocol.REFERENCE, snapshot, resume_every)


def reference_report(study) -> str:
    p = protocol.load(study)
    cfg = protocol.config(p, *protocol.REFERENCE)
    run = Path(study) / "runs" / cfg.run_id
    check_runs([run], expected_epochs=cfg.epochs, allow_surrogate=p["rehearsal"])
    s = pd.read_csv(evaluated(run, cfg.epochs) / "summary.csv").query("split == 'validation'").set_index("policy")
    r = analysis.validation_selection(pd.read_csv(run / "epochs.csv"))
    lines = ["SURROGATE REHEARSAL: not evidence about +13" if p["rehearsal"] else "Reference run, real validation prices",
             "Validation reward/year (Chris reported about +13; which reading he used is unknown):",
             f"  final epoch {r['final']:.2f} | mean of last 5 {r['last_mean']:.2f} | best {r['best']:.2f} (epoch {r['best_epoch']}, optimistic)",
             "The same quantity for static portfolios, needed to interpret +13:",
             *(f"  {plots.NAMES[k]:36s} reward/year {s.reward_per_year[k]:7.2f}   net growth/year {s.log_growth[k]:+.3f}   Sharpe {s["sharpe"][k]:.2f}"
               for k in ("agent", "agent_static_mean", "untrained", "ew_rebalance", "ew_hold", "best_train_asset"))]
    return "\n".join(lines)


def accept_reference(study, by: str, note: str) -> None:
    """Records a human decision. There is no automatic pass mark, because +13 is not exactly reproducible."""
    if not by.strip() or not note.strip():
        raise ValueError("give a name and a reason, including any difference from +13")
    print(reference_report(study))
    p = protocol.load(study)
    cfg = protocol.config(p, *protocol.REFERENCE)
    run = Path(study) / "runs" / cfg.run_id
    training.write_json(Path(study) / "reference_accepted.json", dict(
        run_id=cfg.run_id, policy_sha256=read(run / "complete.json")["final_policy_sha256"], by=by, note=note,
        time_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))


def run_all(study, snapshot, resume_every=1) -> list[str]:
    """Run every unfinished cell in order. Restarting the command continues where it stopped.
    A failed run is recorded and the others continue. Returns the failed run ids."""
    p = protocol.load(study)
    check_snapshot(p, snapshot)
    configs = [protocol.config(p, *c) for c in protocol.matrix()]     # refuses unresolved settings before any training
    ref = configs[0]
    accepted = Path(study) / "reference_accepted.json"
    if not accepted.exists():
        raise ValueError("the reference run has not been accepted: see `accept-reference`")
    a, complete = read(accepted), Path(study) / "runs" / ref.run_id / "complete.json"
    if a["run_id"] != ref.run_id or not complete.exists() or a["policy_sha256"] != read(complete)["final_policy_sha256"]:
        raise ValueError("the accepted reference run is not the one in this study")
    failed = []
    for i, cell in enumerate(protocol.matrix(), 1):
        name = protocol.config(p, *cell).run_id
        print(f"\n[{i}/18] {name}", flush=True)
        try:
            run_one(study, p, cell, snapshot, resume_every)
        except Exception:                               # KeyboardInterrupt still stops the whole queue
            failed.append(name)
            log = Path(study) / "runs" / name / "error.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(traceback.format_exc())
            print(f"FAILED {name}: {traceback.format_exc().splitlines()[-1]} (details in error.txt)", flush=True)
        else:
            (Path(study) / "runs" / name / "error.txt").unlink(missing_ok=True)
    return failed


def status(study) -> pd.DataFrame:
    p, rows = protocol.load(study), []
    for cell in protocol.matrix():
        row = dict(zip(("algorithm", "mode", "seed"), cell))
        if protocol.unresolved(p, cell[0]):
            rows.append({**row, "state": "blocked: " + ", ".join(protocol.unresolved(p, cell[0]))})
            continue
        cfg = protocol.config(p, *cell)
        run = Path(study) / "runs" / cfg.run_id
        epochs = len(pd.read_csv(run / "epochs.csv")) if (run / "epochs.csv").exists() else 0
        state = ("evaluated" if (evaluated(run, cfg.epochs) / "settings.json").exists() else
                 "trained" if training.is_complete(run) else "failed" if (run / "error.txt").exists() else
                 f"interrupted or running ({epochs}/{cfg.epochs})" if (run / "run.json").exists() else "not started")
        rows.append({**row, "state": state})
    return pd.DataFrame(rows)


def check_runs(run_dirs, *, expected_epochs=None, allow_surrogate=False, require_matrix=False) -> list[dict]:
    """Refuse any set of runs that is not a fair comparison. Raises InconsistentRuns listing every problem."""
    problems, runs = [], []
    for d in map(Path, run_dirs):
        if not (d / "complete.json").exists():
            problems.append(f"{d.name}: training incomplete")
            continue
        info, done = read(d / "run.json"), read(d / "complete.json")
        cfg = RunConfig.from_dict(info["config"])
        e = evaluated(d, cfg.epochs) / "settings.json"
        if not e.exists():
            problems.append(f"{d.name}: final epoch not evaluated")
            continue
        s, policy = read(e), d / "policies" / f"epoch_{cfg.epochs:03d}.pt"
        if info["SURROGATE_DATA"] and not allow_surrogate:
            problems.append(f"{d.name}: surrogate data")
        if not (sha256(policy) == done["final_policy_sha256"] == s["policy_sha256"]):
            problems.append(f"{d.name}: evaluated policy is not the trained final policy")
        if done["epochs"] != cfg.epochs or (expected_epochs and cfg.epochs != expected_epochs):
            problems.append(f"{d.name}: {done['epochs']} epochs, expected {expected_epochs or cfg.epochs}")
        if s["validation_last"] >= cfg.test_start or info["final_test_accessed"] or s["final_test_accessed"]:
            problems.append(f"{d.name}: reaches the final test period")
        runs.append(dict(dir=d, cfg=cfg, info=info, done=done, settings=s))

    def same(label, value, group=lambda r: "all runs"):
        seen = {}
        for r in runs:
            seen.setdefault(group(r), {}).setdefault(json.dumps(value(r), sort_keys=True), []).append(r["dir"].name)
        for g, values in seen.items():
            if len(values) > 1:
                problems.append(f"{label} differs within {g}: " + " | ".join(f"{len(v)} run(s) e.g. {v[0]}" for v in values.values()))
    free = {"algorithm", "mode", "seed", "data_seed", "notes", "gamma"}
    same("price snapshot", lambda r: r["info"]["data"]["snapshot_sha256"])
    same("synthetic data", lambda r: r["info"]["data"]["synthetic_tree_sha256"], lambda r: r["cfg"].mode)
    same("training budget (interactions)", lambda r: r["done"]["interactions"])
    same("training code", lambda r: r["info"]["training_code_sha256"])
    same("evaluation settings", lambda r: {k: r["settings"][k] for k in ("spreads", "fee", "frequencies", "action", "evaluation_code_sha256")})
    same("configuration", lambda r: {k: v for k, v in r["cfg"].to_dict().items() if k not in free})
    same("gamma", lambda r: r["cfg"].gamma, lambda r: "SAC" if r["cfg"].algorithm == "SAC" else "DDPG/TD3")
    for r in runs:
        if r["cfg"].path_seed != r["cfg"].seed:
            problems.append(f"{r['dir'].name}: data seed differs from the training seed")
    cells = [(r["cfg"].algorithm, r["cfg"].mode, r["cfg"].seed) for r in runs]
    if len(set(cells)) < len(cells):
        problems.append("duplicate algorithm/mode/seed cells")
    if require_matrix and set(cells) != set(protocol.matrix()):
        problems.append(f"{len(set(protocol.matrix()) - set(cells))} of 18 runs missing")
    if problems:
        raise InconsistentRuns("runs cannot be compared:\n  - " + "\n  - ".join(problems))
    return runs


def warnings_for(runs) -> list[str]:
    """Differences that do not invalidate a comparison but must be reported."""
    out = []
    torch = {s["versions"]["torch"] for r in runs for s in r["info"]["sessions"]}
    machines = {(s["hardware"]["machine"], s["hardware"]["system"]) for r in runs for s in r["info"]["sessions"]}
    if len(torch) > 1 or len(machines) > 1:
        out.append(f"runs used different software or machines: {sorted(torch)}, {sorted(machines)}")
    if len({r["cfg"].gamma for r in runs}) > 1:
        out.append("SAC uses a different gamma from DDPG/TD3, so algorithm differences are confounded with gamma")
    return out


ANALYSED = ("summary", "gap", "adaptation", "costs", "frequency", "regimes")
KEY_METRICS = ("log_growth", "total_return", "sharpe", "max_drawdown", "turnover_per_year", "cost_drag", "reward_per_year")


def analyse(study) -> Path:
    """Combined tables and figures. Requires all 18 runs and passes check_runs first."""
    p = protocol.load(study)
    epochs = p["settings"]["epochs"]["value"]
    dirs = [Path(study) / "runs" / protocol.config(p, *c).run_id for c in protocol.matrix()]
    runs = check_runs(dirs, expected_epochs=epochs, allow_surrogate=p["rehearsal"], require_matrix=True)
    out = Path(study) / "analysis"
    out.mkdir(exist_ok=True)
    t = {}
    for name in ANALYSED:
        t[name] = pd.concat([pd.read_csv(evaluated(r["dir"], epochs) / f"{name}.csv").assign(
            algorithm=r["cfg"].algorithm, mode=r["cfg"].mode, seed=r["cfg"].seed) for r in runs], ignore_index=True)
        t[name].to_csv(out / f"all_{name}.csv", index=False)
    group = ["algorithm", "mode", "split"]
    seeds = lambda f, by, m: analysis.seed_summary(f, by, m)
    agent = t["summary"].query("policy == 'agent'")
    final = dict(
        seeds_performance=seeds(agent, group, KEY_METRICS),
        seeds_static_mean=seeds(t["summary"].query("policy == 'agent_static_mean'"), group, KEY_METRICS),
        seeds_adaptation=seeds(t["adaptation"], group, ("total_excess", "selection", "adaptation", "extra_cost", "adaptation_gross")),
        seeds_gap=seeds(t["gap"].query("policy == 'agent'"), group[:2], ("raw_gap", "excess_gap", "validation_excess")),
        seeds_costs=seeds(t["costs"].query("policy == 'agent'"), [*group[:2], "spread"], ("log_growth", "sharpe")),
        seeds_frequency=seeds(t["frequency"].query("policy == 'agent'"), [*group, "frequency"], KEY_METRICS[:6]),
        seeds_regimes=seeds(t["regimes"].query("policy == 'agent'"), [*group, "dimension", "label"], ("contribution",)),
        # Paired by seed: the core question, does synthetic training generalise better than historical training?
        permuted_minus_real=analysis.paired_modes(agent.query("split == 'validation'"), KEY_METRICS))
    fixed = t["summary"][~t["summary"].policy.isin(("agent", "untrained", "agent_static_mean", "random"))]
    final["benchmarks"] = fixed.drop(columns=["algorithm", "mode", "seed"]).drop_duplicates(["policy", "split"])
    for name, f in final.items():
        f.to_csv(out / f"{name}.csv", index=False)
    plots.study(t, final["benchmarks"], out, surrogate=p["rehearsal"])
    notes = warnings_for(runs)
    training.write_json(out / "checks.json", dict(
        runs=len(runs), passed=True, warnings=notes, surrogate=p["rehearsal"], epochs=epochs,
        interactions_per_run=runs[0]["done"]["interactions"], snapshot_sha256=runs[0]["info"]["data"]["snapshot_sha256"],
        settings={k: [v["value"], v["status"]] for k, v in p["settings"].items()}))
    for n in notes:
        print("WARNING:", n)
    return out
