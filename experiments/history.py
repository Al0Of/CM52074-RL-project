"""Build the private EXP-003 snapshot from the pinned local Kaggle archive."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars

TICKERS = "IBM INTC JNJ JPM KO MCD MMM MRK MSFT NKE".split()
SOURCE = "sadiqguru/s-and-p-500-stock-data-along-with-financials-and-news"


def snapshot(folder, downloaded):
    sessions = calendars.get_calendar("NYSE").valid_days("2016-01-01", "2025-12-31").tz_localize(None)
    archive = folder / "prices.zip"
    fields = ["Open", "High", "Low", "Close", "Volume"]
    series, audit = {}, {}
    with zipfile.ZipFile(archive) as z:
        for symbol in TICKERS:
            d = pd.read_csv(z.open(f"price_data/{symbol}.csv"), index_col=0, parse_dates=[0])
            d = d.loc["2016":"2025"]
            if not d.index.equals(sessions) or not d.Symbol.eq(symbol).all():
                raise ValueError(f"unexpected dates or symbol for {symbol}")
            block = d[fields]
            if not np.isfinite(block.values).all() or (block <= 0).any().any():
                raise ValueError(f"invalid OHLCV for {symbol}")
            stale = int(block.diff().eq(0).all(axis=1).sum())
            if stale or (d.High < d[["Open", "Close", "Low"]].max(axis=1) - 1e-4).any() or (
                    d.Low > d[["Open", "Close"]].min(axis=1) + 1e-4).any():
                raise ValueError(f"stale or inconsistent bar for {symbol}")
            audit[symbol] = dict(stale_bars=stale, missing=0,
                                 unchanged_close=int(d.Close.diff().eq(0).sum()))
            series[symbol] = block.astype(float)
    # Env2 requires a rate column but discards it. No interest or market signal.
    series["^IRX"] = pd.DataFrame(1., index=sessions, columns=fields)
    raw = pd.concat(series, axis=1).swaplevel(axis=1).sort_index(axis=1)
    raw.columns.names = ["Price", "Ticker"]
    target = folder / "ohlcv.csv"
    raw.to_csv(target, lineterminator="\n")
    manifest = dict(source=f"https://www.kaggle.com/datasets/{SOURCE}/versions/28",
                    download=f"https://www.kaggle.com/api/v1/datasets/download/{SOURCE}?datasetVersionNumber=28",
                    downloaded_utc=downloaded, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(), symbols=TICKERS,
                    selection="2015 Dow tickers beginning I through N, fixed before inspecting prices",
                    reference="https://www.fool.com/investing/general/2015/05/18/the-30-dow-jones-stocks.aspx",
                    adjustments="Vendor adjusted OHLC and supplied volume. No additional adjustments. ^IRX is an excluded constant placeholder.",
                    start="2016-01-01", end_exclusive="2026-01-01", calendar="NYSE",
                    rows=len(raw), audit=audit, features=["Close","High","Low","Open","Volume"],
                    split_offsets=[0, round(.6*len(raw)), round(.8*len(raw)), len(raw)])
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest["sha256"], manifest["split_offsets"], audit)


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]), sys.argv[2])
