"""SURROGATE snapshot, for testing the plumbing when Yahoo Finance is unreachable. NOT market data.

Training slot:   one of the team's joint synthetic paths (real dates, real start/end prices).
Validation slot: a block bootstrap of daily moves from another joint path, on the 2022-2023 NYSE dates.
Results on it say nothing about performance, and its manifest marks it as surrogate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars

from experiments.generalisation_robustness.config import RunConfig
from experiments.generalisation_robustness.data import REPO, sha256

FEATURES = ["Open", "High", "Low", "Close", "Volume"]


def joint(i):
    d = pd.read_csv(REPO / "data_joint" / "10" / f"{i}.csv", parse_dates=["Date"])
    p = d.pivot(index="Date", columns="Ticker", values=FEATURES)
    p.columns.names = ["Price", "Ticker"]
    return p


def build(cfg=RunConfig(), seed=12345, block=20):
    rng = np.random.default_rng(seed)
    train, donor = joint(0), joint(1)
    dates = calendars.get_calendar("NYSE").valid_days(cfg.val_start, "2023-12-31").tz_localize(None)
    n = len(dates)
    starts = rng.integers(1, len(donor) - block, size=n // block + 1)
    rows = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    previous = donor["Close"].shift(1)
    close = train["Close"].iloc[-1].to_numpy() * np.cumprod((donor["Close"] / previous).to_numpy()[rows], axis=0)
    last = np.vstack([train["Close"].iloc[-1].to_numpy(), close[:-1]])
    parts = {f: pd.DataFrame(last * (donor[f] / previous).to_numpy()[rows], index=dates, columns=donor["Close"].columns)
             for f in FEATURES[:3]}
    parts["Close"] = pd.DataFrame(close, index=dates, columns=donor["Close"].columns)
    parts["Volume"] = pd.DataFrame(donor["Volume"].to_numpy()[rows], index=dates, columns=donor["Close"].columns)
    raw = pd.concat([train, pd.concat(parts, axis=1)])
    raw.columns.names = ["Price", "Ticker"]
    for f in FEATURES:
        raw[(f, "^IRX")] = 1.0      # constant 1% placeholder rate
    return raw.sort_index(axis=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args(argv).out
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = build()
    raw.to_csv(out, index_label="Date")
    out.with_suffix(".manifest.json").write_text(json.dumps(dict(
        kind="SURROGATE - not market data", surrogate=True, rows=len(raw), seed=12345, block=20,
        train="data_joint/10/0.csv", validation="block bootstrap of data_joint/10/1.csv", sha256=sha256(out)), indent=2))
    print("SURROGATE snapshot", out, raw.shape)


if __name__ == "__main__":
    main()
