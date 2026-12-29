"""Read the TEAM's earlier results (Ablaye, EXP-009B) into this framework's tables. Used to validate the
analysis code on known numbers. These are team results: other tickers, split, state and window."""
import json

import numpy as np
import pandas as pd

from experiments.generalisation_robustness import analysis
from experiments.generalisation_robustness.data import REPO

FOLDER = REPO / "experiments" / "results" / "EXP-009B"


def summary(seed: int, algorithm: str) -> pd.DataFrame:
    """Final evaluations and equal-weight benchmark, in annualised net log growth."""
    ev = pd.read_csv(FOLDER / "evaluations.csv")
    ev = ev[(ev.algorithm == algorithm) & (ev.seed == seed) & (ev.step == ev.step.max())]
    ew = pd.read_csv(FOLDER / "benchmarks.csv").query("policy == 'equal-rebalance'").drop_duplicates("period")
    t = pd.concat([ev.assign(policy="agent"), ew.assign(policy="ew_rebalance")])
    t = t[t.period.isin(["train", "training", "validation"])]
    return pd.DataFrame(dict(policy=t.policy, split=t.period.replace("training", "train"),
                             log_growth=t.log_wealth / (t.steps / 252), log_wealth=t.log_wealth, steps=t.steps))


def seeds() -> pd.DataFrame:
    t = pd.read_csv(FOLDER / "per_seed.csv")[["algorithm", "seed", "lw_20000"]].rename(columns={"lw_20000": "log_wealth"})
    return analysis.seed_summary(t, ["algorithm"], ["log_wealth"])
