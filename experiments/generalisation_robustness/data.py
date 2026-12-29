"""Train/validation-only data access, built on the team's unmodified `Enviroment` class.

What differs from the notebook, and why:
  1. Prices come from a frozen, hashed snapshot rather than a new download per run.
  2. The snapshot must end before `test_start`. Later rows raise an error, and no test environment is built.
  3. The universe is a fixed list. The notebook filters on coverage over 2016-2025, which uses
     test-period information. If the filter would drop a frozen ticker, this raises instead of adapting.
  4. The generator that samples synthetic paths is seeded.
Observations, rewards, costs, execution and normalisation are the team's code, unchanged.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.generalisation_robustness.config import RunConfig
from experiments.generalisation_robustness.notebook_env import Enviroment

REPO = Path(__file__).resolve().parents[2]


class HeldOutDataError(RuntimeError):
    """Final-test data reached the development workflow."""


def sha256(path, text=False) -> str:
    """text=True ignores Windows/Unix line-ending differences between clones."""
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n") if text else raw).hexdigest()


def source_hash(names) -> str:
    """One hash over the code that determines a result. Names are relative to the repository root."""
    h = hashlib.sha256()
    for n in sorted(names):
        h.update(f"{n} {sha256(REPO / n, text=True)}\n".encode())
    return h.hexdigest()


_HERE = "experiments/generalisation_robustness/"
TRAINING_CODE = ("scripts/TD3.py", "scripts/SAC.py", "scripts/ModelsAttention.py", "scripts/ReplayBuffer.py",
                 "scripts/dirichlet.py", *(_HERE + f for f in ("notebook_env.py", "config.py", "data.py", "agents.py",
                                                              "episode.py", "training.py")))
EVALUATION_CODE = tuple(_HERE + f for f in ("evaluation.py", "benchmarks.py", "metrics.py", "analysis.py"))


def read_snapshot(path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=[0])
    raw.columns.names = ["Price", "Ticker"]
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("snapshot dates must be unique and increasing")
    return raw


@dataclass
class DevEnviroment(Enviroment):
    snapshot: str = ""
    universe: tuple = ()

    def _download_data(self) -> pd.DataFrame:
        raw = read_snapshot(self.snapshot)
        if raw.index.max() >= pd.Timestamp(self.test_start):
            raise HeldOutDataError(f"snapshot reaches {raw.index.max().date()}, but the final test period "
                                   f"starts {self.test_start}")
        missing = (set(self.universe) | {"^IRX"}) - set(raw["Close"].columns)
        if missing:
            raise ValueError(f"snapshot lacks {sorted(missing)}")
        keep = raw.columns.get_level_values(1).isin([*self.universe, "^IRX"])
        return raw.loc[:, keep].sort_index(axis=1)[self.features]

    def prepare_data(self, raw=None):
        super().prepare_data(raw)
        if set(self.tickers) != set(self.universe):
            raise ValueError(f"coverage filter dropped {sorted(set(self.universe) - set(self.tickers))}; "
                             "agree a new frozen universe instead of adapting silently")
        self.X_test = self.Y_test = None
        return self

    def build(self, mode=None):
        """As the notebook's build(), without the test environment."""
        self.sample_fakes(mode=mode)
        self.val_env = self._make_env(self.X_val, self.Y_val)
        return self

    def eval_env(self, split: str, *, spread=None, fee=None):
        """Real-data environment for a frozen policy, optionally with other costs."""
        X, Y = {"train": (self.X_train, self.Y_train), "validation": (self.X_val, self.Y_val)}[split]
        old = self.spread, self.fee
        try:
            self.spread = old[0] if spread is None else spread
            self.fee = old[1] if fee is None else fee
            return self._make_env(X, Y)
        finally:
            self.spread, self.fee = old


def make_data(cfg: RunConfig, snapshot) -> DevEnviroment:
    return DevEnviroment(
        subset_size=len(cfg.universe), train_start=cfg.train_start, val_start=cfg.val_start,
        test_start=cfg.test_start, data_dir=str(REPO / "data"), joint_dir=str(REPO / "data_joint"),
        mode=cfg.mode, seed=cfg.path_seed, window_size=cfg.window_size, spread=cfg.spread, fee=cfg.fee,
        snapshot=str(snapshot), universe=cfg.universe)


def synthetic_files(cfg: RunConfig) -> list[Path]:
    if cfg.mode == "permuted":
        return [p for t in sorted(cfg.universe) for p in sorted((REPO / "data" / t).glob("*.csv"))]
    if cfg.mode == "joint":
        return sorted((REPO / "data_joint" / str(len(cfg.universe))).glob("*.csv"))
    return []


def provenance(cfg: RunConfig, snapshot) -> dict:
    files = synthetic_files(cfg)
    tree = hashlib.sha256()
    for p in files:
        tree.update(f"{p.relative_to(REPO).as_posix()} {sha256(p, text=True)}\n".encode())
    manifest = Path(snapshot).with_suffix(".manifest.json")
    return dict(snapshot=Path(snapshot).name, snapshot_sha256=sha256(snapshot),
                snapshot_manifest=json.loads(manifest.read_text()) if manifest.exists() else None,
                synthetic_files=len(files), synthetic_tree_sha256=tree.hexdigest() if files else None)


def anchor_check(raw: pd.DataFrame, universe, train_end: str) -> pd.DataFrame:
    """Every permuted path starts and ends at the real price of its asset, so a genuine snapshot must
    share the first and last training closes with the synthetic files. Detects a wrong or re-adjusted download."""
    train = raw[raw.index < pd.Timestamp(train_end)]
    rows = []
    for t in universe:
        fake = pd.read_csv(REPO / "data" / t / "0.csv", index_col=0)["Close"]
        close = train["Close"][t].dropna()
        rows.append(dict(ticker=t, real_first=close.iloc[0], fake_first=fake.iloc[0],
                         real_last=close.iloc[-1], fake_last=fake.iloc[-1]))
    out = pd.DataFrame(rows)
    out["match"] = (np.isclose(out.real_first, out.fake_first, rtol=1e-3)
                    & np.isclose(out.real_last, out.fake_last, rtol=1e-3))
    return out
