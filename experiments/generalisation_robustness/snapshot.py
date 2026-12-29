"""Download the development snapshot once (2016-2023 only) and freeze it with its hash.

    python -m experiments.generalisation_robustness.snapshot --out snapshots/dev_2016_2023.csv

Uses the notebook's yfinance arguments. The request ends at the start of the test period,
so 2024-2025 prices are never downloaded.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiments.generalisation_robustness.config import RunConfig
from experiments.generalisation_robustness.data import anchor_check, read_snapshot, sha256

FEATURES = ["Open", "High", "Low", "Close", "Volume"]


def download(cfg: RunConfig) -> pd.DataFrame:
    import yfinance as yf
    got = {}
    for ticker in (*cfg.universe, "^IRX"):
        d = yf.download(ticker, start=cfg.train_start, end=cfg.test_start, progress=False,
                        auto_adjust=False, actions=False, threads=False)
        if d.empty:
            raise RuntimeError(f"no data for {ticker}")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        got[ticker] = d[FEATURES]
    raw = pd.concat(got, axis=1)
    raw.columns.names = ["Ticker", "Price"]
    return raw.swaplevel(0, 1, axis=1).sort_index(axis=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args(argv).out
    if out.exists():
        p.error(f"{out} exists; a frozen snapshot is never overwritten")
    cfg = RunConfig()
    raw = download(cfg)
    if raw.index.tz is not None:
        raw.index = raw.index.tz_localize(None)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out)
    check = anchor_check(read_snapshot(out), cfg.universe, cfg.val_start)
    import yfinance
    manifest = dict(kind="yfinance", surrogate=False, downloaded_utc=datetime.now(timezone.utc).isoformat(),
                    yfinance=yfinance.__version__, start=cfg.train_start, end_exclusive=cfg.test_start,
                    auto_adjust=False, tickers=[*cfg.universe, "^IRX"], rows=len(raw),
                    coverage={t: float(raw["Close"][t].notna().mean()) for t in raw["Close"].columns},
                    synthetic_anchor_match=bool(check.match.all()), sha256=sha256(out))
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(check.to_string(index=False))
    print(json.dumps(manifest, indent=2))
    if not check.match.all():
        raise SystemExit("WARNING: snapshot does not match the start/end prices of the synthetic data")


if __name__ == "__main__":
    main()
