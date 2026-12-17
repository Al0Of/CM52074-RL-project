# -*- coding: utf-8 -*-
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
    period: str = "1y"
    cash: int = int(1e6)
    max_long: float = 1.0
    max_short: float = -0.0
    window_size: int = 7
    spread: float = 0.01
    test_months: int = 2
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
        """Download constituent symbols and their OHLCV history."""
        if self.subset_size < 1:
            raise ValueError("subset_size must be at least 1.")
        constituents = pd.read_csv(self.constituents_url)
        self.market = (
            constituents["Symbol"].iloc[: self.subset_size]
            .str.replace(".", "-", regex=False)
            .tolist()
        )
        ticker_symbols = self.market + ["^IRX"]
        history = yf.Tickers(ticker_symbols).history(
            period=self.period, progress=self.download_progress
        )
        if history.empty:
            raise RuntimeError("No market data was downloaded. Check the period/network.")
            
        missing = set(self.features).difference(history.columns.get_level_values(0))
        if missing:
            raise RuntimeError(f"Downloaded data is missing fields: {sorted(missing)}")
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
        self.raw = self.raw.ffill().bfill().dropna(axis=1, how="all")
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
        self.X = self.raw.drop(columns=["^IRX"], level=0)

        # Calculate global statistics for each feature across all tickers.
        self.mean = pd.Series({
            f: self.X.xs(f, axis=1, level=1).stack().mean()
            for f in self.features
        })

        self.std = pd.Series({
            f: self.X.xs(f, axis=1, level=1).stack().std()
            for f in self.features
        })

        # Normalize all tickers using the same feature-specific statistics.
        for feature in self.features:
            cols = self.X.columns.get_level_values(1) == feature
            self.X.loc[:, cols] = (
                self.X.loc[:, cols] - self.mean[feature]
            ) / (self.std[feature] + 1e-8)

        # Flatten columns.
        self.X.columns = self.X.columns.to_flat_index()

        self.tickers = list(self.Y.columns)

        today = pd.Timestamp.today()
        test_start = (today - pd.DateOffset(months=self.test_months)).replace(day=1)
        current_month_start = today.replace(day=1)
        test_mask = (self.X.index >= test_start) & (self.X.index < current_month_start)
        train_mask = self.X.index < test_start

        self.X_test, self.X_train = self.X.loc[test_mask], self.X.loc[train_mask]
        self.Y_test, self.Y_train = self.Y.loc[test_mask], self.Y.loc[train_mask]

        if self.X_train.empty or self.X_test.empty:
            raise ValueError(
                "The train or test split is empty. Download a longer period or "
                "adjust test_months/the data dates."
            )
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
        """Prepare data and create both environments; returns ``self``."""
        self.prepare_data(raw=raw)
        self.train_env = self._make_env(self.X_train, self.Y_train)
        self.test_env = self._make_env(self.X_test, self.Y_test)
        return self

    def get_envs(self):
        """Return ``(train_env, test_env)`` after build()."""
        if self.train_env is None or self.test_env is None:
            raise RuntimeError("Call build() before requesting environments.")
        return self.train_env, self.test_env

    def get_action(self,scores,temperature=1,noise_std=0):
        scores=scores/(scores.std()+1e-8)
        scores = scores+noise_std * torch.randn_like(scores)
        short_action = self.max_short * F.softmax(-temperature*scores, dim=-1)
        long_action = self.max_long * F.softmax(temperature*scores, dim=-1)
        return long_action + short_action
 
    def random_action(self):
        return self.get_action(torch.randn(len(self.tickers)))
