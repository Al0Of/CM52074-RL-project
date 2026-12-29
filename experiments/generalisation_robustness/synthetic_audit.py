"""Audit of the team's permuted paths. Needs no download: python -m experiments.generalisation_robustness.synthetic_audit --snapshot S
Path statistics use only files in data/. Benchmark rewards on the paths depend on the snapshot only through
the small ^IRX cash rate, so they are also meaningful with the surrogate snapshot."""
import argparse
import warnings

import numpy as np
import pandas as pd

from experiments.generalisation_robustness import benchmarks, metrics
from experiments.generalisation_robustness.config import UNIVERSE, reference
from experiments.generalisation_robustness.data import REPO, make_data


def paths() -> pd.DataFrame:
    rows = []
    for t in UNIVERSE:
        P = [np.log(pd.read_csv(f, index_col=0)) for f in sorted((REPO / "data" / t).glob("*.csv"))]
        C = np.array([p.Close for p in P])
        day = np.sort([(p.Close - p.Open).to_numpy() for p in P], axis=1)
        night = np.sort([(p.Open.to_numpy()[1:] - p.Close.to_numpy()[:-1]) for p in P], axis=1)
        r = np.diff(C, axis=1)
        rows.append(dict(ticker=t, paths=len(P), growth_per_year=(C[0, -1] - C[0, 0]) / (len(C[0]) / 252),
                         final_price_spread=np.ptp(np.exp(C[:, -1])), same_intraday_moves=np.allclose(day, day[0], atol=1e-6),
                         same_overnight_moves=np.allclose(night, night[0], atol=1e-6),
                         lag1_autocorr=np.mean([np.corrcoef(x[1:], x[:-1])[0, 1] for x in r]),
                         mean_corr_between_paths=np.corrcoef(r)[np.triu_indices(len(P), 1)].mean()))
    return pd.DataFrame(rows)


def main():
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--draws", type=int, default=20)
    a = p.parse_args()
    print(paths().round(3).to_string(index=False))
    data, rows = make_data(reference(), a.snapshot), []
    for i in range(a.draws):
        env = data.sample_fakes(mode="permuted")
        for name in ("ew_hold", "ew_rebalance", "best_train_asset"):
            m = metrics.summarise(benchmarks.run(env, benchmarks.specs(data.Y_train)[name]))
            rows.append(dict(policy=name, **{k: m[k] for k in ("reward_per_year", "log_growth", "reward_scale")}))
    print(f"\nStatic portfolios on {a.draws} permuted training paths")
    print(pd.DataFrame(rows).groupby("policy").agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
