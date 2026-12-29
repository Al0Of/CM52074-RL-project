"""Evaluation of one frozen policy: benchmarks, static mean allocation, regimes, costs, execution frequency."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.generalisation_robustness import agents, analysis, benchmarks, episode, metrics
from experiments.generalisation_robustness.data import EVALUATION_CODE, make_data, sha256, source_hash

SPREADS = (0.0, 0.001, 0.005, 0.01, 0.02)     # last four: proposed in docs/PROJECT_SPECIFICATION.md
FREQUENCIES = {"daily": 1, "weekly": 5, "monthly": 21}      # trading days between executions
SWEEP = ("agent", "agent_static_mean", "ew_rebalance")


def static_mean(ep) -> np.ndarray:
    """The frozen agent's average decision over one episode. Called only on the real TRAINING period."""
    w = ep.proposed.mean().to_numpy()
    return w / w.sum()


def evaluate_run(run_dir, snapshot, *, epoch=None, spreads=SPREADS) -> dict:
    """epoch=None uses the final epoch. Real prices only, in both periods. Nothing is trained."""
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    if sha256(snapshot) != info["data"]["snapshot_sha256"]:
        raise ValueError("evaluation snapshot differs from the training snapshot")
    if not (run_dir / "complete.json").exists():
        raise ValueError(f"{run_dir.name}: training is not complete")
    policies = sorted((run_dir / "policies").glob("epoch_*.pt"))
    path = policies[-1] if epoch is None else run_dir / "policies" / f"epoch_{epoch:03d}.pt"
    agent, cfg, epoch = agents.load_policy(path)
    untrained, _, _ = agents.load_policy(run_dir / "policies" / "epoch_000.pt")
    data = make_data(cfg, snapshot)
    out = run_dir / "evaluation" / f"epoch_{epoch:03d}"
    out.mkdir(parents=True, exist_ok=True)

    decide = lambda a: (lambda s: a.select_action(s, noise=False))
    training = episode.evaluate(data.eval_env("train"), agent)
    mean = static_mean(training)
    specs = {"agent": lambda: (decide(agent), None), "untrained": lambda: (decide(untrained), None),
             "agent_static_mean": lambda: (benchmarks.fixed(mean), None), **benchmarks.specs(data.Y_train, cfg.seed)}
    labels = analysis.regimes(data.Y_train, pd.concat([data.Y_train, data.Y_val]))
    summary, regime, daily, weights, costs, frequency = [], [], [], [], [], []
    for split in ("train", "validation"):
        for name, spec in specs.items():
            ep = training if (name, split) == ("agent", "train") else benchmarks.run(data.eval_env(split), spec)
            summary.append(dict(policy=name, split=split, **metrics.summarise(ep)))
            daily.append(ep.steps.assign(policy=name, split=split).reset_index())
            if name in ("agent", "untrained", "agent_static_mean"):
                w = ep.executed.add_prefix("executed_").join(ep.proposed.add_prefix("proposed_"))
                weights.append(w.assign(policy=name, split=split).reset_index())
            for dim in labels:
                regime.append(metrics.by_group(ep, labels[dim]).assign(policy=name, split=split, dimension=dim))
        # Execution frequency: the policy still decides daily, and only every n-th order is executed. The state
        # holds the policy's own previous decision, not its holdings, so decisions are the same at every frequency
        # and only execution differs. Costs are the study's normal costs.
        for label, days in FREQUENCIES.items():
            for name in SWEEP:
                act, _ = specs[name]()
                ep = episode.run(data.eval_env(split), act, schedule=benchmarks.every(days))
                frequency.append(dict(policy=name, split=split, frequency=label, interval=days, spread=cfg.spread, fee=cfg.fee,
                                      **metrics.summarise(ep)))
    for s in spreads:
        for name in SWEEP:
            ep = benchmarks.run(data.eval_env("validation", spread=s), specs[name])
            costs.append(dict(policy=name, split="validation", spread=s, fee=cfg.fee, **metrics.summarise(ep)))

    tables = dict(summary=pd.DataFrame(summary), regimes=pd.concat(regime, ignore_index=True), costs=pd.DataFrame(costs),
                  frequency=pd.DataFrame(frequency), daily=pd.concat(daily, ignore_index=True),
                  weights=pd.concat(weights, ignore_index=True),
                  static_mean=pd.DataFrame(dict(ticker=training.proposed.columns, weight=mean)))
    tables["gap"] = analysis.generalisation_gap(tables["summary"])
    tables["adaptation"] = analysis.adaptation(tables["summary"])
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    val = tables["daily"].query("split == 'validation'").date
    (out / "settings.json").write_text(json.dumps(dict(
        run_id=cfg.run_id, epoch=epoch, policy_sha256=sha256(path), spreads=list(spreads), fee=cfg.fee,
        frequencies=FREQUENCIES, action="greedy", evaluation_code_sha256=source_hash(EVALUATION_CODE),
        static_mean_source="greedy decisions on the real training period only", snapshot_sha256=sha256(snapshot),
        SURROGATE_DATA=info["SURROGATE_DATA"], final_test_accessed=False,
        validation_first=str(val.min().date()), validation_last=str(val.max().date())), indent=2))
    return tables
