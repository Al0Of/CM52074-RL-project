"""Read-only access to Study 1. Nothing in this module writes to the Study 1 package or results folder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.adaptive_rebalancing.protocol import SEEDS
from experiments.generalisation_robustness import agents, episode, metrics
from experiments.generalisation_robustness import protocol as protocol1
from experiments.generalisation_robustness import study as study1
from experiments.generalisation_robustness.config import RunConfig
from experiments.generalisation_robustness.data import REPO, TRAINING_CODE, make_data, sha256, source_hash

LOCK = Path(__file__).with_name("study1_lock.json")
# Settings agreed for Study 1, stated in the Study 2 specification. Compared with the metadata of every run.
AGREED = dict(epochs=48, batch_size=64, gamma=.99, channels=16, embedding_dim=32, hidden_dim=32, num_heads=4,
              num_attention_layers=0, annealing=.9, window_size=28, spread=.01, fee=.0002,
              train_start="2016-01-01", val_start="2022-01-01", test_start="2024-01-01",
              universe=("MMM", "AOS", "ABT", "ABBV", "ACN", "ADBE", "AMD", "AFL", "A", "APD"))


def verify_source() -> dict:
    """Compare every Study 1 file, and the team files it runs, with their hashes at commit 688cc1b."""
    lock = json.loads(LOCK.read_text())
    changed = [n for n, h in lock["files"].items() if not (REPO / n).exists() or sha256(REPO / n, text=True) != h]
    package = REPO / "experiments" / "generalisation_robustness"
    present = {p.relative_to(REPO).as_posix() for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    added = sorted(present - set(lock["files"]))
    return dict(commit=lock["commit"], files=len(lock["files"]), changed=changed, added=added,
                training_code_sha256=source_hash(TRAINING_CODE), ok=not changed and not added)


def inspect_run(run, *, rehearsal=False, expected=None) -> tuple[str, str]:
    """(state, detail) of one Study 1 run folder. Only 'ok' runs may be used."""
    run = Path(run)
    try:
        info = study1.read(run / "run.json")
        cfg = RunConfig.from_dict(info["config"])
    except FileNotFoundError:
        return "missing", "no run.json"
    except (ValueError, KeyError, TypeError) as exc:
        return "corrupt", f"run.json: {exc}"
    if not (run / "complete.json").exists():
        return "incomplete", "training has not finished"
    policy = run / "policies" / f"epoch_{cfg.epochs:03d}.pt"
    if not policy.exists():
        return "missing", f"{policy.name} not found"
    try:
        done = study1.read(run / "complete.json")
        if sha256(policy) != done["final_policy_sha256"]:
            return "corrupt", "final policy does not match its recorded SHA-256"
        saved = torch.load(policy, weights_only=True, map_location="cpu")
    except Exception as exc:
        return "corrupt", f"{type(exc).__name__}: {exc}"
    if saved["kind"] != "policy" or saved["epoch"] != cfg.epochs or RunConfig.from_dict(saved["config"]) != cfg:
        return "incompatible", "policy file and run.json describe different runs"
    if info["training_code_sha256"] != source_hash(TRAINING_CODE):
        return "incompatible", "trained with different Study 1 code from the code in this repository"
    if expected is not None and cfg != expected:
        return "incompatible", "settings differ from the Study 1 protocol file"
    if info["SURROGATE_DATA"] != rehearsal:
        return "incompatible", "surrogate run in a real study" if info["SURROGATE_DATA"] else "real run in a rehearsal"
    if not rehearsal:
        wrong = {k: getattr(cfg, k) for k, v in AGREED.items() if getattr(cfg, k) != v}
        if wrong:
            return "incompatible", f"differs from the agreed settings: {wrong}"
    if not (study1.evaluated(run, cfg.epochs) / "settings.json").exists():
        return "not evaluated", "Study 1 has not evaluated its final epoch yet"
    return "ok", ""


def discover(folder, *, rehearsal=False) -> pd.DataFrame:
    """State of all 18 Study 1 cells. The run is found by its metadata, not by its folder name."""
    folder = Path(folder)
    p = study1.read(folder / "protocol.json")
    if p["rehearsal"] != rehearsal:
        raise ValueError("a rehearsal needs a Study 1 rehearsal folder" if rehearsal else "this is a Study 1 rehearsal folder")
    found = {}
    for f in sorted((folder / "runs").glob("*/run.json")):
        try:
            c = study1.read(f)["config"]
            found.setdefault((c["algorithm"], c["mode"], c["seed"]), []).append(f.parent)
        except (ValueError, KeyError):
            continue                                    # an unreadable file leaves its cell 'missing'
    rows = []
    for cell in protocol1.matrix():
        runs = found.get(cell, [])
        if len(runs) > 1:
            state, detail = "incompatible", f"{len(runs)} runs claim this cell"
        elif not runs:
            state, detail = "missing", "no run folder"
        else:
            state, detail = inspect_run(runs[0], rehearsal=rehearsal, expected=protocol1.config(p, *cell))
        rows.append(dict(zip(("algorithm", "mode", "seed"), cell), state=state, detail=detail,
                         run=str(runs[0]) if len(runs) == 1 else ""))
    return pd.DataFrame(rows)


def ensembles(algorithm, mode) -> dict:
    """The primary homogeneous ensemble and one heterogeneous ensemble per matched seed, all in one training mode."""
    if mode not in protocol1.STUDY_MODES:
        raise ValueError(f"unknown mode {mode}")
    out = {f"homogeneous_{algorithm}_{mode}": [(algorithm, mode, s) for s in SEEDS]}
    out.update({f"heterogeneous_{mode}_s{s}": [(a, mode, s) for a in ("DDPG", "TD3", "SAC")] for s in SEEDS})
    return out


def check_members(cells) -> str:
    """'homogeneous' or 'heterogeneous'; anything else is refused."""
    if len(cells) != 3 or len(set(cells)) != 3:
        raise ValueError("an ensemble needs three different models")
    algorithms, modes, seeds = (set(x) for x in zip(*cells))
    if len(modes) != 1:
        raise ValueError("an ensemble must not mix historical and permuted training")
    if len(algorithms) == 1 and len(seeds) == 3:
        return "homogeneous"
    if len(algorithms) == 3 and len(seeds) == 1:
        return "heterogeneous"
    raise ValueError("members must share the algorithm (seeds differ) or share the seed (algorithms differ)")


def select(folder, cells, *, rehearsal=False) -> dict:
    """{cell: run folder} for the requested cells, after every check including Study 1's own comparison checks."""
    table = discover(folder, rehearsal=rehearsal).set_index(["algorithm", "mode", "seed"])
    bad = [f"{'/'.join(map(str, c))}: {table.state[c]} ({table.detail[c]})" for c in cells if table.state[c] != "ok"]
    if bad:
        raise ValueError("required Study 1 checkpoints are not ready:\n  - " + "\n  - ".join(bad))
    runs = {c: Path(table.run[c]) for c in cells}
    study1.check_runs(list(runs.values()), allow_surrogate=rehearsal)     # same data, budget, code and settings
    return runs


def check_snapshot(folder, snapshot) -> None:
    """Study 1's own check: genuine and unaltered, or surrogate in a rehearsal; and matching the synthetic data."""
    study1.check_snapshot(study1.read(Path(folder) / "protocol.json"), snapshot)


class Member:
    """One frozen policy. Greedy only: no exploration, no gradient, no replay buffer."""

    def __init__(self, cell, run, snapshot):
        self.cell, self.run = cell, Path(run)
        info = study1.read(self.run / "run.json")
        if sha256(snapshot) != info["data"]["snapshot_sha256"]:
            raise ValueError(f"{self.run.name}: trained on a different price snapshot")
        epochs = info["config"]["epochs"]
        self.policy = self.run / "policies" / f"epoch_{epochs:03d}.pt"
        self.sha256 = sha256(self.policy)
        if self.sha256 != study1.read(self.run / "complete.json")["final_policy_sha256"]:
            raise ValueError(f"{self.run.name}: corrupt policy file")
        self.agent, self.config, _ = agents.load_policy(self.policy)
        for p in self.agent.actor.parameters():
            p.requires_grad_(False)

    @property
    def name(self) -> str:
        return f"{self.cell[0]}_{self.cell[1]}_s{self.cell[2]}"

    def act(self, state) -> np.ndarray:
        return self.agent.select_action(state, noise=False)

    def evaluate(self, data, split) -> episode.Episode:
        """Study 1's own evaluator, unchanged. `proposed` is then this member's nominal proposal sequence."""
        return episode.evaluate(data.eval_env(split), self.agent)

    def parity(self, split, ep) -> dict:
        """Largest difference from the evaluation that Study 1 saved for this policy."""
        folder = study1.evaluated(self.run, self.config.epochs)
        saved = pd.read_csv(folder / "summary.csv").query("policy == 'agent' and split == @split").iloc[0]
        w = pd.read_csv(folder / "weights.csv").query("policy == 'agent' and split == @split")
        mine = metrics.summarise(ep)
        keys = ("log_growth", "sharpe", "max_drawdown", "turnover_per_year", "cost_drag")
        compare = lambda prefix, frame: float(np.abs(w[[prefix + c for c in frame]].to_numpy() - frame.to_numpy()).max())
        return dict(member=self.name, split=split, metrics=max(abs(saved[k] - mine[k]) for k in keys),
                    proposed=compare("proposed_", ep.proposed), executed=compare("executed_", ep.executed))


def load_data(member: Member, snapshot):
    """Study 1's train/validation-only data object. It refuses snapshots that reach 2024."""
    return make_data(member.config, snapshot)
