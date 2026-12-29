# VERBATIM COPY (team code, not mine): `Enviroment` class from mainPipeline.ipynb, cell index 7,
# main commit b15ca1e. The class exists only inside that notebook, so it is extracted to be importable.
# Do not edit below the marker. tests/test_framework.py checks the hash of everything under it.
# SOURCE_SHA256 = 451ba32e95120d2b160a49d187bbbc306406d5fbe85ba14fc49656b037e5d194
# --- BEGIN VERBATIM ---
#@title Environment class (run once)
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd
import yfinance as yf
from tradingenv.env import TradingEnvXY
import torch
import torch.nn.functional as F
import random
from pathlib import Path

# Replay Buffer: stores [state,action,reward,next_state,done]
DEFAULT_CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
    "main/data/constituents.csv"
)

TRAIN_MODES = ("real", "permuted", "joint")

@dataclass
class Enviroment:
    subset_size: int = 10
    train_start: str = "2016-01-01"
    val_start: str = "2022-01-01"
    test_start: str = "2024-01-01"
    end_date: str = "2026-01-01"
    data_dir: str = "data"
    joint_dir: str = "data_joint"
    mode: str = "permuted"
    seed: Optional[int] = None
    cash: int = int(1e6)
    max_long: float = 1.0
    max_short: float = -0.0
    window_size: int = 7
    spread: float = 0.01
    constituents_url: str = DEFAULT_CONSTITUENTS_URL
    coverage_threshold: float = 0.99
    markup: float = 0.005
    fee: float = 0.0002
    fixed: float = 0.0
    margin: float = 0.02
    latency: int = 0
    steps_delay: int = 1
    clip: float = 5.0
    calendar: str = "NYSE"
    download_progress: bool = True

    def __post_init__(self):
        warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")
        self._check_mode(self.mode)
        self.features = ["Open", "High", "Low", "Close", "Volume"]
        self.rng = random.Random(self.seed)
        self.train_env = self.val_env = self.test_env = None
        self.rate = self.raw = self.tickers = self.market = None
        # permuted: list of indices (one per stock), joint: int, real: None
        self.indices = None
        self.prepare_data(self.raw)

    @staticmethod
    def _check_mode(mode: str):
        if mode not in TRAIN_MODES:
            raise ValueError(f"mode must be one of {TRAIN_MODES}, got {mode!r}")

    def _download_data(self) -> pd.DataFrame:
        """Download constituent symbols and return OHLCV MultiIndex data."""
        if self.subset_size < 1:
            raise ValueError("subset_size must be at least 1.")

        constituents = pd.read_csv(self.constituents_url)
        self.market = (
            constituents["Symbol"]
            .iloc[:self.subset_size]
            .str.replace(".", "-", regex=False)
            .tolist()
        )

        downloaded = {}
        for ticker in self.market + ["^IRX"]:
            data = yf.download(
                ticker,
                start=self.train_start,
                end=self.end_date,
                progress=self.download_progress,
                auto_adjust=False,
                actions=False,
                threads=False,
            )
            if data.empty:
                print(f"Warning: No data for {ticker}")
                continue
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            downloaded[ticker] = data[self.features]

        if "^IRX" not in downloaded:
            raise RuntimeError("^IRX data is missing.")

        history = pd.concat(downloaded, axis=1)
        history.columns.names = ["Ticker", "Price"]
        history = history.swaplevel(0, 1, axis=1).sort_index(axis=1)

        print(
            f"Downloaded {len(downloaded)} tickers: "
            f"{history.index.min().date()} to {history.index.max().date()}"
        )
        return history[self.features]

    def _to_xy(self, panel: pd.DataFrame):
        """Same processing for real and fake (Price, Ticker) data."""
        panel = panel.copy()
        panel["Volume"] = np.log(panel["Volume"])
        panel = panel.ffill().dropna(how="all")
        Y = panel["Close"].drop(columns="^IRX", errors="ignore")

        cols = pd.IndexSlice[["Open", "High", "Low", "Close"], :]
        panel.loc[:, cols] = panel.loc[:, cols].pct_change()

        X = panel.replace([np.inf, -np.inf], np.nan).fillna(0)
        X = X.swaplevel(0, 1, axis=1).sort_index(axis=1)
        return X.drop(columns="^IRX", level=0, errors="ignore"), Y

    def _normalize(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype(float)
        for f in self.features:
            cols = X.columns.get_level_values(1) == f
            X.loc[:, cols] = (X.loc[:, cols] - self.mean[f]) / (self.std[f] + 1e-8)
        X.columns = X.columns.to_flat_index()
        return X

    @staticmethod
    def _parse_dates(values) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(pd.Index(values).astype(str).str[:10]))

    def _load_fakes(self) -> dict:
        """Return {ticker: [fakes]} for per-stock fakes matching the train dates."""
        fakes = {}
        for ticker in self.tickers:
            matches = []
            for path in sorted(Path(self.data_dir, ticker).glob("*.csv")):
                df = pd.read_csv(path, index_col=0)
                df.index = self._parse_dates(df.index)
                if df.index.equals(self.X_train.index):
                    matches.append(df[self.features])
            if not matches:
                raise FileNotFoundError(
                    f"No fakes in {Path(self.data_dir, ticker)} match the train dates."
                )
            fakes[ticker] = matches
        return fakes

    def _read_joint(self, path: Path) -> Optional[pd.DataFrame]:
        """Long CSV -> (Price, Ticker) panel, or None if it does not fit."""
        df = pd.read_csv(path)
        names = {c.lower(): c for c in df.columns}
        if "ticker" not in names:
            raise ValueError(f"{path} has no ticker column.")
        ticker_col = names["ticker"]
        date_col = names.get("date") or next(c for c in df.columns if c != ticker_col)

        df[date_col] = self._parse_dates(df[date_col])
        df[ticker_col] = df[ticker_col].str.replace(".", "-", regex=False)
        df = df[df[ticker_col].isin(self.tickers)]
        if set(df[ticker_col]) != set(self.tickers):
            return None

        panel = df.pivot(index=date_col, columns=ticker_col, values=self.features)
        if not panel.index.equals(self.X_train.index):
            return None
        panel.columns.names = ["Price", "Ticker"]
        return panel.astype(float).sort_index(axis=1)

    def _load_joint(self) -> dict:
        """Return {i: panel} from joint_dir/{subset_size}/{i}.csv."""
        folder = Path(self.joint_dir, str(self.subset_size))
        paths = sorted(folder.glob("*.csv"), key=lambda p: int(p.stem))
        joint = {}
        for path in paths:
            panel = self._read_joint(path)
            if panel is not None:
                joint[int(path.stem)] = panel
        if not joint:
            raise FileNotFoundError(
                f"No joint fakes in {folder} match the train dates and tickers."
            )
        if len(joint) < len(paths):
            warnings.warn(
                f"Skipped {len(paths) - len(joint)} of {len(paths)} joint fakes "
                "(dates or tickers do not match)."
            )
        return joint

    def prepare_data(self, raw: Optional[pd.DataFrame] = None):
        train_start, val_start, test_start, end = map(
            pd.Timestamp,
            (self.train_start, self.val_start, self.test_start, self.end_date),
        )
        if not train_start < val_start < test_start < end:
            raise ValueError("Need train_start < val_start < test_start < end_date")

        raw = self._download_data() if raw is None else raw.copy()
        if raw.index.tz is not None:
            raw.index = raw.index.tz_localize(None)
        raw = raw[(raw.index >= train_start) & (raw.index < end)]

        coverage = raw.notna().mean()
        valid = coverage[coverage >= self.coverage_threshold].index.get_level_values(1)
        raw = raw.loc[:, raw.columns.get_level_values(1).isin(valid)]
        if "^IRX" not in raw["Close"].columns:
            raise RuntimeError("^IRX is missing after filtering.")
        self.raw = raw

        # decimal annual rate
        self.rate = raw["Close"]["^IRX"].ffill().bfill() / 100

        X, Y = self._to_xy(raw)
        self.tickers = list(Y.columns)

        train = (X.index >= train_start) & (X.index < val_start)
        val = (X.index >= val_start) & (X.index < test_start)
        test = X.index >= test_start

        # statistics come from the real training data only
        self.mean = pd.Series(
            {f: X[train].xs(f, axis=1, level=1).stack().mean() for f in self.features}
        )
        self.std = pd.Series(
            {f: X[train].xs(f, axis=1, level=1).stack().std() for f in self.features}
        )

        self.X_train, self.Y_train = self._normalize(X[train]), Y[train]
        self.X_val, self.Y_val = self._normalize(X[val]), Y[val]
        self.X_test, self.Y_test = self._normalize(X[test]), Y[test]

        # fakes are loaded on first use, and reloaded if the data changes
        self.fakes, self.joint = {}, {}
        return self

    def _make_env(self, X: pd.DataFrame, Y: pd.DataFrame) -> "TradingEnvXY":
        return TradingEnvXY(
            X=X,
            Y=Y,
            transformer=None,
            reward="logret",
            cash=self.cash,
            spread=self.spread,
            markup=self.markup,
            fee=self.fee,
            fixed=self.fixed,
            margin=self.margin,
            rate=self.rate,
            latency=self.latency,
            steps_delay=self.steps_delay,
            window=self.window_size,
            clip=self.clip,
            max_long=self.max_long,
            max_short=self.max_short,
            calendar=self.calendar,
        )

    def _permuted_panel(self, indices: Optional[list]):
        self.fakes = self.fakes or self._load_fakes()
        if indices is None:
            indices = [self.rng.randrange(len(self.fakes[t])) for t in self.tickers]
        if len(indices) != len(self.tickers):
            raise ValueError("Need one index per stock")

        panel = pd.concat(
            {t: self.fakes[t][i] for t, i in zip(self.tickers, indices)}, axis=1
        )
        return panel.swaplevel(0, 1, axis=1).sort_index(axis=1), list(indices)

    def _joint_panel(self, index: Optional[int]):
        self.joint = self.joint or self._load_joint()
        if index is None:
            index = self.rng.choice(list(self.joint))
        if index not in self.joint:
            raise ValueError(f"No usable joint fake {index}.csv")
        return self.joint[index], index

    def sample_fakes(
        self,
        indices: Union[list, int, None] = None,
        mode: Optional[str] = None,
    ):
        """New train env for `mode` (default: self.mode).

        indices: permuted -> one index per stock, in self.tickers order;
                 joint    -> the file number i; real -> ignored.
        """
        mode = self.mode if mode is None else mode
        self._check_mode(mode)

        if mode == "real":
            X, Y, chosen = self.X_train, self.Y_train, None
        else:
            load = self._permuted_panel if mode == "permuted" else self._joint_panel
            panel, chosen = load(indices)
            X, Y = self._to_xy(panel)
            X = self._normalize(X)

        self.mode, self.indices = mode, chosen
        self.train_env = self._make_env(X, Y)
        return self.train_env

    def build(self, mode: Optional[str] = None):
        """Create the train, val and test environments."""
        self.sample_fakes(mode=mode)
        self.val_env = self._make_env(self.X_val, self.Y_val)
        self.test_env = self._make_env(self.X_test, self.Y_test)
        return self
