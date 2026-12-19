"""Frozen evaluation, protocol audit and matched differences for EXP-007."""
import hashlib
import sys
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments.exp007 import (ARMS, CHECKPOINTS, OLD, OUT, PAIRS, REUSE, SEEDS,
                                config, directory, metadata, read, snapshot)
from experiments.pilot_report import financial, load, violations

STAGES = (0, *CHECKPOINTS)
BENCH = ("equal-rebalance", "buy-hold", "random")
COLORS = ["#475569", "#9a507c", "#a47914", "#2276bc", "#008276", "#d05438", "#663399"]


def validate(folder, policy, path=None):
    df, meta, _ = load(folder)
    assert meta["data"] == metadata(directory("A", 0, 1000))["data"]
    assert meta["arguments"]["policy"] == policy and not meta["arguments"]["reserve"]
    if path:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
    return dict(log_wealth=np.log(df.value.iloc[-1]/df.value_before.iloc[0]), **financial(df))


def stats(f, critics):
    out = dict(loss=f.critic_loss.mean(), per_critic=f.critic_loss.mean()/critics,
               loss_peak=f.critic_loss.max(), abs_batch_q=f.q1_mean.abs().mean(),
               peak_batch_q=f.q1_mean.abs().max(), saturation=f.saturated.mean(),
               smooth=f.smoothing_l1.mean(), explore=f.exploration_l1.mean(),
               tiny=(f.exploration_l1 < .02).mean(), train_hhi=f.concentration.mean(),
               train_violations=violations(f).sum())
    if critics == 2:
        out.update(twin_gap=f.disagreement.mean(), abs_batch_q2=f.q2_mean.abs().mean())
    for k in ["actor_grad", "critic_grad"]:
        out[k] = f[k].median()
        out[k+"_p95"] = f[k].quantile(.95)
        out[k+"_peak"] = f[k].max()
    assert np.isfinite(list(out.values())).all()
    return out


def streams(a, b):
    assert torch.equal(a["exploration"], b["exploration"])
    assert a["python"] == b["python"]


def audit(c, seed):
    folder = directory(c, seed)
    f, meta, done = load(folder)
    cfg = config(c, seed)
    base = metadata(directory("A", seed))
    assert meta["config"] == asdict(cfg) and meta["data"] == base["data"]
    assert meta["architecture"] == base["architecture"]
    for key, value in base["arguments"].items():
        if key not in ("variant", "out"):
            assert meta["arguments"][key] == value
    assert done["steps"] == 5000 and done["ended_by"] == "budget"
    assert f.data_end.sum() == 3 and f.episode.nunique() == 4
    assert f.critic_loss.count() == 4937 and f.actor_grad.count() == 4937//cfg.policy_delay
    for step, counts in enumerate(f.updates, 1):
        k = max(0, step-63)
        assert counts == dict(critic=k, actor=k//cfg.policy_delay, target=k//cfg.policy_delay)
    a = np.stack(f.target)
    assert a.min() >= 0 and np.max(np.abs(a.sum(1)-1)) < 1e-5
    full = read(folder/"mid_episode.pt")
    assert full["capacity"] == 10000 and full["updates"] == f.updates.iloc[-1]
    assert full["config"] == meta["config"] and full["data"] == meta["data"]
    np.testing.assert_array_equal(a.astype("f"), full["replay"][3].numpy())
    ref = read(directory("A", seed)/"mid_episode.pt")
    streams(full, ref)
    np.testing.assert_array_equal(full["replay"][3][:64], ref["replay"][3][:64])
    if cfg.target_smoothing != "none":
        ref = read(directory("E", seed)/"mid_episode.pt")
    assert torch.equal(full["smoothing"], ref["smoothing"])
    for n in CHECKPOINTS:
        ck = read(snapshot(c, seed, n))
        assert ck["kind"] == "networks" and ck["updates"] == f.updates.iloc[n-1]
        assert ck["data"] == meta["data"] and ck["config"] == meta["config"]
    return f, dict(arm=c, seed=seed, source="EXP-005 "+REUSE[c] if c in REUSE else "EXP-007",
                   seconds=done["seconds"], steps_per_second=5000/done["seconds"],
                   **f.updates.iloc[-1], **{k: v for k, v in asdict(cfg).items() if k != "seed"})


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    benchmarks = pd.DataFrame([dict(policy=b, **validate(OLD/"validation"/b, b)) for b in BENCH])
    benchmarks.to_csv(OUT/"benchmarks.csv", index=False)
    threshold = benchmarks.log_wealth.iloc[0]
    vals, overall, windows, compute = [], [], [], []
    for seed in SEEDS:
        initial = validate(directory("A", seed, 0), "untrained", snapshot("A", seed))
        for c in ARMS:
            train, cost = audit(c, seed)
            compute.append(cost)
            key = dict(arm=c, seed=seed)
            for n in CHECKPOINTS:
                windows.append(dict(**key, step=n, **stats(train.iloc[n-1000:n], cost["num_critics"])))
            run = [dict(**key, step=0, **initial)]
            for n in CHECKPOINTS:
                run.append(dict(**key, step=n, **validate(directory(c, seed, n), "trained",
                                                         snapshot(c, seed, n))))
            vals.extend(run)
            y = np.array([v["log_wealth"] for v in run])
            good = y >= threshold
            def first(mask):
                return next((n for n, hit in zip(STAGES, mask) if hit), np.nan)
            auc = np.trapezoid(y, STAGES)
            overall.append(dict(**run[-1], initial=y[0], change=y[-1]-y[0],
                                auc=auc, mean_curve=auc/5000, checkpoint_sd=y.std(ddof=1),
                                mean_abs_jump=np.abs(np.diff(y)).mean(), first_hit=first(good),
                                trained_hit=first(good & (np.array(STAGES)>0)),
                                recovered=first(good & np.maximum.accumulate(~good)),
                                **stats(train, cost["num_critics"])))
    for name, rows in [("validation", vals), ("training", windows), ("compute", compute), ("final", overall)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv", index=False)


def summary(df, key):
    result = df.groupby(key).agg(["mean", "median", "std", "count"])
    result.columns = ["_".join(c) for c in result.columns]
    return result


def compare():
    df = pd.read_csv(OUT/"final.csv").merge(pd.read_csv(OUT/"critic.csv"), on=["arm", "seed"],
                                            validate="one_to_one")
    assert len(df) == 21
    df = df.set_index(["arm", "seed"]).drop(columns=["step", "steps"])
    paired = pd.concat({a+"-"+b: df.loc[a]-df.loc[b] for a, b in PAIRS}, names=["pair", "seed"])
    paired.to_csv(OUT/"paired.csv")
    summary(df, "arm").to_csv(OUT/"summary.csv")
    summary(paired, "pair").to_csv(OUT/"paired_summary.csv")
    print(df.groupby("arm").mean().round(5).T.to_string())
    print(paired.log_wealth.unstack().round(4))
    print(df[["log_wealth", "first_hit", "trained_hit", "recovered"]].to_string())
    curves = pd.read_csv(OUT/"validation.csv")
    threshold = pd.read_csv(OUT/"benchmarks.csv").log_wealth.iloc[0]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey=True, sharex=True, layout="constrained")
    for c, color, ax in zip(ARMS, COLORS, axes.flat):
        t = curves[curves.arm == c].pivot(index="step", columns="seed", values="log_wealth")
        for seed, ls in enumerate(["-", "--", ":"]):
            ax.plot(t.index/1000, t[seed], ls, color=color, alpha=.7, lw=1.4)
        ax.plot(t.index/1000, t.mean(axis=1), color="#172434", lw=2)
        ax.axhline(threshold, color="#b76117", ls="--", lw=1)
        ax.set(title=c, xticks=range(6))
        ax.grid(alpha=.15)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(.03, .92, "Validation log wealth\n\nBlack line    Mean\nOrange        Equal rebalance\n\nSolid            Seed 0\nDashed       Seed 1\nDotted         Seed 2", va="top", transform=ax.transAxes)
    fig.supxlabel("Training interactions (thousands)")
    fig.savefig(OUT/"learning.png", dpi=160)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained")
    for ax, key, title in zip(axes, ["log_wealth", "mean_curve", "turnover"],
                              ["Final log wealth", "Area / 5,000", "Gross turnover"]):
        t = paired[key].unstack().reindex([a+"-"+b for a, b in PAIRS])
        ax.axvline(0, color="#777", lw=1)
        y = np.arange(len(t))
        for j in SEEDS:
            ax.scatter(t[j], y+.14*(j-1), color=COLORS[j+2], s=24, label=str(j))
        ax.scatter(t.mean(axis=1), y, color="#142334", marker="D", label="Mean", s=21)
        ax.set(yticks=y, yticklabels=t.index, title=title)
        ax.invert_yaxis()
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel("Paired difference (left arm minus right arm)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    fig.savefig(OUT/"ablation.png", dpi=160)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for ax, k, title in zip(axes.flat, ["saturation", "explore", "per_critic", "actor_grad",
                                        "online_rank", "online_direction"],
                             ["Saturation share", "Exploration L1", "Loss per critic",
                              "Median actor gradient norm", "Online pair agreement", "Directional agreement"]):
        t = df[k].unstack()
        for j, color in enumerate(COLORS):
            ax.scatter([j-.12, j, j+.12], t.iloc[j], color=color)
            ax.plot([j-.24, j+.24], [t.iloc[j].mean()]*2, color="#111")
        if "online" in k:
            ax.axhline(.5, color="gray", ls=":")
        ax.set(xticks=range(7), xticklabels=list(ARMS), title=title)
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel("Seed 0, 1, 2 from left to right within each arm. Black bars show means.")
    fig.savefig(OUT/"stability.png", dpi=160)


if __name__ == "__main__":
    if "plot" not in sys.argv:
        collect()
    compare()
