"""Summarise matched EXP-006 results and build figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("experiments/results/EXP-006")
ARMS = ["one", "two", "corrected"]
COLORS = ["#335476", "#c45525", "#007b70"]


def differences(x):
    x = np.asarray(x)
    return (x[:, None]-x)[np.triu_indices(len(x), 1)]


def agreement(delta, ref):
    valid = np.abs(ref) > 1e-8
    return .5+.5*np.sign(delta[valid]*ref[valid]).mean() if valid.any() else np.nan


def toy():
    # Scalar two-asset weight. Execute p, pay squared turnover, then queue a.
    g = .99
    h, p, a = np.indices((5, 5, 5)).reshape(3, -1)/4
    b = np.ones_like(a)
    u = b*.5

    def features(x, y, z):
        return np.stack([b, (x-y)**2, (y-z)**2, (z-.5)**2, z], axis=1)

    design = features(h, p, a)
    truth = -(h-p)**2-g*(p-a)**2-g*g*(a-.5)**2
    results = []
    for arm in ARMS:
        w = np.zeros(5)
        for iteration in range(1, 7):
            target = -(h-p)**2
            if arm == "one":
                target += g*features(p, a, u)@w
            else:
                target += -g*(p-a)**2 + g*g*features(a, b if arm == "two" else u, u)@w
            w = np.linalg.lstsq(design, target, rcond=None)[0]
            q = design@w
            results.append(dict(arm=arm, iteration=iteration,
                                rmse=np.mean((q-truth)**2)**.5,
                                agreement=np.mean([agreement(differences(x).round(10), differences(y))
                                                   for x, y in zip(q.reshape(-1, 5), truth.reshape(-1, 5))])))
    pd.DataFrame(results).to_csv(OUT/"toy.csv", index=False)


def coverage():
    df = pd.read_csv(OUT/"windows.csv")
    print("max error", df.max_clean_error.max())
    group = df.groupby([df.run.str[0].rename("config"), "window"]).mean(numeric_only=True)
    group.to_csv(OUT/"coverage.csv")
    print(group.loc[(slice(None), [1000, 5000]), :].round(4).to_string())
    s = pd.read_csv(OUT/"support.csv").query("stage == 5000").copy()
    s["support"] = s[["repeat", "equal", "concentrated", "replace", "actor"]].mean(axis=1)
    print(s[["run", "local", "local_action", "local_fill", "support", "agree_s20"]])
    print("support/rank", s.support.rank().corr(s.agree_s20.rank()))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, key, label in zip(axes, ["submitted_hhi", "exploration_l1", "tiny"],
                              ["Submitted concentration", "Mean exploration L1", "Share below 0.02 L1"]):
        for c, color in zip("ABCD", COLORS+["#743d89"]):
            ax.plot(range(1, 6), group.loc[c, key], "o-", label=c, color=color)
        ax.set(title=label, xlabel="Training window (thousands)", xticks=range(1, 6))
        ax.grid(alpha=.2)
    axes[0].legend(ncol=2)
    fig.savefig(OUT/"coverage.png", dpi=170)


def diagnostic():
    paths = pd.concat(pd.read_csv(f) for f in sorted((OUT/"paths").glob("*.csv")))
    keys = ["seed", "index", "candidate"]
    assert len(paths) == 480 and not paths.duplicated(keys+["draw"]).any()
    mean = paths.groupby(keys).mean(numeric_only=True).reset_index()
    # Cross-check shared random numbers, actor and reward replay against EXP-005.
    old = pd.read_csv(OUT.parent/"EXP-005/critic/paths.csv.gz").query(
        "config == 'D' and stage == 5000 and history == 'common' and continuation == 'target' and draw < 2")
    merged = paths.merge(old, on=keys+["draw"], suffixes=("", "_old"))
    assert len(merged) == len(paths)
    for col, prior in [("q", "q1"), ("one", "bellman"), ("g2", "g2_old"), ("g20", "g20_old")]:
        np.testing.assert_allclose(merged[col], merged[prior], atol=1e-6)
    rows = []
    for (seed, i), f in mean.groupby(keys[:2]):
        for col in ["r1", "r2", "g2", "q", *ARMS, "g5", "g20", "g330"]:
            if f[col].isna().any():
                continue
            d = differences(f[col])
            rows.append(dict(seed=seed, index=i, signal=col, span=np.ptp(f[col].values),
                             variance=f[col].var(ddof=0), abs_pair=np.abs(d).mean(),
                             actor_repeat=f.set_index("candidate")[col]["actor"]-f.set_index("candidate")[col]["repeat"],
                             rank2=agreement(d, differences(f.g2)), rank20=agreement(d, differences(f.g20)),
                             rank330=agreement(d, differences(f.g330))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"signals.csv", index=False)
    print(df.groupby("signal").mean(numeric_only=True).round(6).to_string())
    print(df.groupby("signal").span.median(), "abs correction", (mean.two-mean.corrected).abs().mean())
    return mean.dropna(subset=["g330"]), df


def compare(ref, signals):
    pred = pd.concat(pd.read_csv(OUT/f"predictions-{s}.csv") for s in range(3))
    learning = pd.concat(pd.read_csv(OUT/f"learning-{s}.csv") for s in range(3))
    rows = []
    for (seed, arm, i), p in pred.groupby(["seed", "arm", "index"]):
        f = p.merge(ref, on=["seed", "index", "candidate"], suffixes=("", "_ref"))
        assert len(f) == 5
        q, y = f.prediction.values, f.g330.values
        d, r = differences(q), differences(y)
        slope = f[f.candidate.tolist()].to_numpy().ravel()
        rows.append(dict(seed=seed, arm=arm, index=i, mse=np.mean((q-y)**2),
                         agreement=agreement(d, r), contrast=np.abs(d-r).mean(),
                         gradient=agreement(slope, (y[None, :]-y[:, None]).ravel()),
                         sensitivity=f.sensitivity.mean(), span=np.ptp(q), ref_span=np.ptp(y),
                         rank20=agreement(d, differences(f.g20))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"histories.csv", index=False)
    summary = df.groupby(["seed", "arm"]).mean(numeric_only=True).drop(columns="index")
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    summary = summary.join(learning.query("block == 20").set_index(["seed", "arm"])[["mse", "twins"]])
    assert len(df) == 54 and len(summary) == 9 and np.isfinite(summary.values).all()
    summary.to_csv(OUT/"comparison.csv")
    print(summary.round(5).to_string(), summary.groupby("arm").mean().round(5).to_string(), sep="\n")
    print("max", learning.groupby("arm")[["max_q", "peak_mse"]].max())
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    names = ["r1", "one", "g2", "two", "corrected"]
    ax[0].barh(names, signals.groupby("signal").span.median()[names], color="#335476")
    ax[0].set(title="Median candidate range", xlabel="Reward units")
    for arm, color in zip(ARMS, COLORS):
        curve = learning[learning.arm == arm].groupby("block").mse.mean()
        ax[1].plot(curve.index*100, curve, label=arm, color=color)
        v = summary.xs(arm, level=1).agreement
        ax[2].scatter(v.index + .09*(ARMS.index(arm)-1), v, label=arm, color=color, s=60)
    ax[1].set(title="Training TD error", xlabel="Critic updates", ylabel="Mean squared residual")
    ax[1].legend()
    ax[2].axhline(.5, ls=":", color="gray")
    ax[2].set(title="Held-out pair agreement", xlabel="Seed", xticks=[0, 1, 2], ylim=(0, 1))
    fig.savefig(OUT/"targets.png", dpi=170)


if __name__ == "__main__":
    toy()
    coverage()
    compare(*diagnostic())
