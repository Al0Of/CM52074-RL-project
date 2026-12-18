from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from tradingenv.env import TradingEnvXY
import torch
import torch.nn.functional as F


DEFAULT_CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
    "main/data/constituents.csv"
)

@dataclass
class Enviroment:
    subset_size: int = 10
    start_date: str = "2016-01-01"
    end_date: str = "2026-01-01"
    train_split: int = 0
    cash: int = int(1e6)
    max_long: float = 1.0
    max_short: float = -0.0
    window_size: int = 7
    spread: float = 0.01
    fractions: list[float] = None
    constituents_url: str = DEFAULT_CONSTITUENTS_URL
    coverage_threshold: float = 0.95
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
        self.train_env = None
        self.test_env = None
        self.X_train = self.X_test = None
        self.Y_train = self.Y_test = None
        self.rate = None
        self.X = self.Y = None
        self.raw = None
        self.tickers = None
        self.market = None
        self.features = ["Open", "High", "Low", "Close", "Volume"]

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

        ticker_symbols = self.market + ["^IRX"]

        downloaded = {}

        for ticker in ticker_symbols:
            data = yf.download(
                ticker,
                start=self.start_date,
                end=self.end_date,
                progress=self.download_progress,
                auto_adjust=False,
                actions=False,
                threads=False
            )

            if data.empty:
                print(f"Warning: No data for {ticker}")
                continue

            # Ensure ordinary single-level OHLCV columns
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            downloaded[ticker] = data[self.features]

        if not downloaded:
            raise RuntimeError("No market data was downloaded.")

        # Construct (Price, Ticker) MultiIndex
        history = pd.concat(downloaded, axis=1)

        history.columns.names = ["Ticker", "Price"]

        history = history.swaplevel(0, 1, axis=1).sort_index(axis=1)

        if "^IRX" not in history.columns.get_level_values(1):
            raise RuntimeError("^IRX data is missing.")

        print(
            f"Downloaded {len(downloaded)} tickers: "
            f"{history.index.min().date()} to "
            f"{history.index.max().date()}"
        )

        return history[self.features]

    def prepare_data(self, raw: Optional[pd.DataFrame] = None):
        if raw is None:
            raw = self._download_data()
        self.raw = raw.copy()

        coverage = self.raw.notna().mean()
        if isinstance(coverage.index, pd.MultiIndex):
            valid = coverage[coverage >= self.coverage_threshold].index.get_level_values(1).unique()
            # yfinance normally returns (Price, Ticker) columns.
            self.raw = self.raw.loc[:, self.raw.columns.get_level_values(1).isin(valid)]
        else:
            raise ValueError("Expected yfinance MultiIndex columns (Price, Ticker).")

        self.raw["Volume"] = np.log(self.raw["Volume"])
        self.raw = self.raw.ffill().dropna(axis=0, how="all")
        # Use a timezone-naive index consistently for features, prices and splits.
        if isinstance(self.raw.index, pd.DatetimeIndex) and self.raw.index.tz is not None:
            self.raw.index = self.raw.index.tz_localize(None)
        close = self.raw["Close"].copy()
        self.Y = close.drop(columns=["^IRX"])

        feature_fields = ["Open", "High", "Low", "Close"]
        self.raw.loc[:, pd.IndexSlice[feature_fields, :]] = (
            self.raw.loc[:, pd.IndexSlice[feature_fields, :]].pct_change()
        )
        self.raw = self.raw.replace([np.inf, -np.inf], np.nan).fillna(0)
        self.raw = self.raw.swaplevel(0, 1, axis=1).sort_index(axis=1)

        if "^IRX" not in close.columns:
            raise RuntimeError("The ^IRX interest-rate series is missing after filtering.")
        self.X = self.raw.drop(columns=["^IRX"])

        self.tickers = list(self.Y.columns)
        
        # Divide the complete period into consecutive segments.
        n = len(self.X)
        boundaries = np.round(
            np.cumsum([0] + list(self.fractions)) * n
        ).astype(int)
        
        self.X_splits = []
        self.Y_splits = []
        
        for i in range(len(self.fractions)):
            start = boundaries[i]
            end = boundaries[i + 1]
        
            self.X_splits.append(self.X.iloc[start:end].copy())
            self.Y_splits.append(self.Y.iloc[start:end].copy())
        
        # Calculate feature-specific statistics using only the training split.
        self.mean = pd.Series({
            f: self.X_splits[self.train_split].xs(f, axis=1, level=1).stack().mean()
            for f in self.features
        })
        
        self.std = pd.Series({
            f: self.X_splits[self.train_split].xs(f, axis=1, level=1).stack().std()
            for f in self.features
        })
        
        # Normalize all splits using training-set statistics.
        for split in self.X_splits:
            for feature in self.features:
                cols = split.columns.get_level_values(1) == feature
                split.loc[:, cols] = (
                    split.loc[:, cols] - self.mean[feature]
                ) / (self.std[feature] + 1e-8)
        
        # Flatten columns.
        for i in range(len(self.X_splits)):
            self.X_splits[i].columns = self.X_splits[i].columns.to_flat_index()

        return self

    def _make_env(self, X: pd.DataFrame, Y: pd.DataFrame) -> TradingEnvXY:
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

    def build(self, raw: Optional[pd.DataFrame] = None):
        """Prepare data and create one environment per time segment."""

        self.prepare_data(raw=raw)

        self.envs = [
            self._make_env(X, Y)
            for X, Y in zip(self.X_splits, self.Y_splits)
        ]

        return self

    def get_envs(self):
        """Return all trading environments."""

        if not self.envs:
            raise RuntimeError("Call build() before requesting environments.")

        return self.envs

    def get_action(self,scores,temperature=1,noise_std=0):
        scores=scores/(scores.std(dim=-1).unsqueeze(-1)+1e-8)
        scores = scores+noise_std * torch.randn_like(scores)
        short_action = self.max_short * F.softmax(-temperature*scores, dim=-1)
        long_action = self.max_long * F.softmax(temperature*scores, dim=-1)
        return long_action + short_action

    def random_action(self):
        return self.get_action(torch.randn(len(self.tickers)))
