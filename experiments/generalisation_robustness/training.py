"""Epoch loop with the notebook's semantics, plus logging, checkpoints and exact resumption."""
from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.checkpoints import revision
from experiments.generalisation_robustness import agents, episode, metrics
from experiments.generalisation_robustness.config import RunConfig
from experiments.generalisation_robustness.data import TRAINING_CODE, make_data, provenance, sha256, source_hash


def hardware() -> dict:
    return dict(cpu_count=os.cpu_count(), machine=platform.machine(), system=platform.system(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def versions() -> dict:
    import tradingenv
    from importlib.metadata import version
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                pandas=pd.__version__, tradingenv=version("tradingenv"))


def epoch_row(prefix: str, ep) -> dict:
    s = metrics.summarise(ep)
    keys = ("reward_per_year", "reward_scale", "clipped_days", "total_return", "log_growth", "sharpe", "max_drawdown",
            "turnover_per_year", "cost_drag", "effective_assets", "top_asset", "top_asset_share", "min_cash")
    return {f"{prefix}_steps": len(ep.steps), **{f"{prefix}_{k}": s[k] for k in keys}}


def session(done: int) -> dict:
    return dict(started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), from_epoch=done,
                versions=versions(), hardware=hardware())


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def is_complete(run_dir) -> bool:
    return (Path(run_dir) / "complete.json").exists()


def train(cfg: RunConfig, snapshot, out_root, *, provenance_notes=None, resume_every=1, stop_after=None) -> Path:
    """Train one run, or continue it if it was interrupted. Safe to call repeatedly:
    a finished run is returned untouched; an unfinished one continues from its last saved epoch;
    one interrupted before its first save starts again. Data or code changes since the start are refused.

    Per epoch: sample a path, one exploratory learning episode, one greedy validation episode, anneal epsilon."""
    torch.set_num_threads(cfg.threads)
    out = Path(out_root) / cfg.run_id
    if is_complete(out):
        return out
    log, latest, manifest = out / "epochs.csv", out / "resume.pt", out / "run.json"
    source, code = provenance(cfg, snapshot), source_hash(TRAINING_CODE)
    data = make_data(cfg, snapshot)
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if info["training_code_sha256"] != code:
            raise ValueError(f"{cfg.run_id}: training code changed since this run started")
        for key in ("snapshot_sha256", "synthetic_tree_sha256"):
            if info["data"][key] != source[key]:
                raise ValueError(f"{cfg.run_id}: {key} changed since this run started")
    else:
        info = None
    if info and (latest.exists() or latest.with_suffix(".prev").exists()):
        agent, done, history = agents.load_resume(latest, cfg, data.rng)
        info["sessions"].append(session(done))
        print(f"{cfg.run_id}: resuming after epoch {done}", flush=True)
    else:
        (out / "policies").mkdir(parents=True, exist_ok=True)
        agent, done, history = agents.build(cfg, len(data.features)), 0, []
        info = dict(
            run_id=cfg.run_id, config=cfg.to_dict(), settings_provenance=provenance_notes, agent_config=asdict(agent.config),
            data=source, SURROGATE_DATA=bool((source["snapshot_manifest"] or {}).get("surrogate")), tickers=data.tickers,
            git=revision(), training_code_sha256=code, sessions=[session(0)], final_test_accessed=False)
        agents.save_policy(out / "policies" / "epoch_000.pt", agent, cfg, 0)
    write_json(manifest, info)
    while done < cfg.epochs and (stop_after is None or done < stop_after):
        t0 = perf_counter()
        data.build(mode=cfg.mode)
        t1 = perf_counter()
        eps = None if cfg.algorithm == "SAC" else float(agent.exploration_eps)
        tr = episode.train(data.train_env, agent)
        t2 = perf_counter()
        va = episode.evaluate(data.val_env, agent)
        t3 = perf_counter()
        agents.anneal(agent, cfg)
        done += 1
        history.append(dict(
            epoch=done, interactions=sum(h["train_steps"] for h in history) + len(tr.steps), epsilon=eps,
            path_indices=json.dumps(data.indices), critic_updates=agent.critic_updates, actor_updates=agent.actor_updates,
            temperature=agent.temperature if cfg.algorithm == "SAC" else None,
            **epoch_row("train", tr), **epoch_row("val", va),
            build_seconds=t1 - t0, train_seconds=t2 - t1, val_seconds=t3 - t2))
        agents.save_policy(out / "policies" / f"epoch_{done:03d}.pt", agent, cfg, done)
        if done % resume_every == 0 and done < cfg.epochs or done == stop_after:
            agents.save_resume(latest, agent, cfg, done, data.rng, history)
        pd.DataFrame(history).to_csv(log, index=False)
        h = history[-1]
        print(f"{cfg.run_id} epoch {done}/{cfg.epochs} eps={'-' if eps is None else round(eps, 3)} | "
              f"train reward/yr {h['train_reward_per_year']:.2f} net {h['train_total_return']:+.1%} | "
              f"val reward/yr {h['val_reward_per_year']:.2f} net {h['val_total_return']:+.1%} | {t3 - t0:.0f}s", flush=True)
    if done == cfg.epochs:
        final = out / "policies" / f"epoch_{done:03d}.pt"
        agents.save_final(out / "final_state.pt", agent, cfg, done)
        write_json(out / "complete.json", dict(
            epochs=done, interactions=history[-1]["interactions"], final_policy_sha256=sha256(final),
            epochs_csv_sha256=sha256(log), seconds=sum(h["build_seconds"] + h["train_seconds"] + h["val_seconds"] for h in history),
            finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        for p in (latest, latest.with_suffix(".prev"), latest.with_suffix(".tmp")):
            p.unlink(missing_ok=True)
    return out
