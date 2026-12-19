"""EXP-008 private-log audit, economics, diagnostic tables and decisions."""
from itertools import groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments.exp008 import (AgentConfig, BASE, COEF, OUT, checkpoint, config,
                                folder, prior, read)
from experiments.pilot_report import load, violations
from experiments.report007 import STAGES, stats, streams, summary, validate

COLORS = ["#536075", "#00796b", "#a34b20", "#3755c3"]


def longest(mask):
    return max((len(list(group)) for val, group in groupby(mask) if val), default=0)


def submissions(df):
    a = np.stack(df.target)
    assert np.isfinite(a).all() and a.min() >= 0 and np.max(np.abs(a.sum(1)-1)) < 1e-5
    valid = np.diff(df.episode.to_numpy()) == 0
    d = np.abs(np.diff(a, axis=0)).sum(1)[valid]/2
    return dict(submitted=d.sum(), mean_move=d.mean(), near_static=(d < .01).mean(),
                target_dispersion=np.abs(a-a.mean(0)).sum(1).mean()/2,
                target_max=a.max(1).mean(), target_saturation=(a.max(1) >= .99).mean(),
                dominant_persistence=(np.diff(a.argmax(1))[valid] == 0).mean())


def validation(c, seed, n):
    path = folder(c, seed, n)
    result = validate(path, "trained" if n else "untrained",
                      checkpoint(c, seed, n) if n else prior.snapshot("A", seed))
    f, _, _ = load(path)
    w = np.stack(f.holdings)[1:]
    invested = w.sum(1) > 1e-10
    count = np.divide(w.sum(1)**2, (w*w).sum(1), out=np.full(len(w), np.nan), where=invested)
    concentrated = count <= 1.25
    leaders = np.where(concentrated, w.argmax(1), -1)
    same_asset = max((len(list(g)) for k, g in groupby(leaders) if k >= 0), default=0)
    return dict(arm=c, seed=seed, step=n, **result, **submissions(f),
                effective=np.nanmean(count), max_held=w.max(1).mean(),
                concentrated=concentrated[invested].mean() if invested.any() else 0.,
                streak=longest(concentrated), same_asset_streak=same_asset,
                end_effective=count[-1], cash_streak=longest(w.sum(1) <= .05))


def train(c, seed):
    path = folder(c, seed)
    f, meta, progress = load(path)
    ref = prior.directory(BASE[c], seed)
    cfg = config(c, seed)
    base = prior.metadata(ref)
    assert meta["data"] == base["data"] and meta["architecture"] == base["architecture"]
    assert AgentConfig(**meta["config"]) == cfg
    for k, v in base["arguments"].items():
        if k not in ("variant", "out"):
            assert meta["arguments"][k] == v
    assert len(f) == 5000 and f.data_end.sum() == 3 and progress["ended_by"] == "budget"
    for step, counts in enumerate(f.updates, 1):
        k = max(0, step-63)
        assert counts == dict(critic=k, actor=k//cfg.policy_delay, target=k//cfg.policy_delay)
    full = read(path/"mid_episode.pt")
    old = read(ref/"mid_episode.pt")
    assert full["capacity"] == 10000 and AgentConfig(**full["config"]) == cfg
    streams(full, old)
    assert torch.equal(full["smoothing"], old["smoothing"])
    for a, b in zip(full["replay"], old["replay"], strict=True):
        assert torch.equal(a[:64], b[:64])
    np.testing.assert_array_equal(np.stack(f.target).astype("f"), full["replay"][3].numpy())
    for n in prior.CHECKPOINTS:
        ck = read(checkpoint(c, seed, n))
        assert ck["updates"] == f.updates.iloc[n-1] and ck["data"] == meta["data"]
        assert AgentConfig(**ck["config"]) == cfg
    if cfg.turnover_lambda == 0:
        f["actor_q_loss"] = f.actor_loss
        f["actor_penalty"] = f.actor_loss*0
    use = f.actor_loss.notna()
    assert use.sum() == 4937//cfg.policy_delay
    assert f.actor_penalty.notna().equals(use) and f.actor_q_loss.notna().equals(use)
    assert f.actor_penalty[use].between(0, COEF+1e-6).all()
    np.testing.assert_allclose(f.actor_loss[use], (f.actor_penalty+f.actor_q_loss)[use], atol=1e-6)
    rows = []
    for n in STAGES:
        part = f.iloc[n-1000:n] if n else f
        measures = stats(part, cfg.num_critics)
        measures["train_violations"] = violations(part).sum()
        rows.append(dict(arm=c, seed=seed, end=n, **measures,
                         train_submitted=submissions(part)["submitted"],
                         actor_q=part.actor_q_loss.mean(), penalty=part.actor_penalty.mean(),
                         actor_total=part.actor_loss.mean()))
    return rows, dict(arm=c, seed=seed, seconds=progress["seconds"], **f.updates.iloc[-1],
                      coefficient=cfg.turnover_lambda, source="new" if c in "BD" else "EXP-007")


def collect():
    OUT.mkdir(exist_ok=True, parents=True)
    vals, windows, compute = [], [], []
    for seed in prior.SEEDS:
        for c in BASE:
            rows, cost = train(c, seed)
            windows.extend(rows)
            compute.append(cost)
            vals.extend(validation(c, seed, n) for n in STAGES)
    curves = pd.DataFrame(vals)
    assert len(curves) == 72 and curves.violations.sum() == 0
    prior_vals = pd.read_csv(prior.OUT/"validation.csv")
    for c in "AC":
        for k in ["log_wealth", "turnover", "hhi", "execution_loss", "replacements_90"]:
            before = prior_vals[prior_vals.arm == BASE[c]].sort_values(["seed", "step"])
            np.testing.assert_allclose(curves[curves.arm == c][k], before[k], atol=1e-8)
    curves.to_csv(OUT/"validation.csv", index=False)
    pd.DataFrame(windows).to_csv(OUT/"training.csv", index=False)
    pd.DataFrame(compute).to_csv(OUT/"compute.csv", index=False)
    benchmarks = pd.read_csv(prior.OUT/"benchmarks.csv")
    benchmarks[benchmarks.policy != "random"].to_csv(OUT/"benchmarks.csv", index=False)


def gates(final):
    rows = []
    for c, base in ["BA", "DC"]:
        b, a = final.loc[c], final.loc[base]
        improve = b.log_wealth-a.log_wealth
        drop = 1-b.turnover.mean()/a.turnover.mean()
        fewer = (b.turnover < a.turnover).sum()
        train, val = b.saturation-a.saturation, b.target_saturation-a.target_saturation
        saturation = all(x.mean() <= .05 and x.max() <= .15 for x in (train, val))
        collapse = ((b.concentrated >= .80) | (b.streak >= 60) | (b.cash_streak >= 60))
        constraints = (b.violations+b.train_violations).sum() == 0
        wealth = improve.mean() > 0 and (improve > 0).sum() >= 2
        turnover = fewer >= 2 and drop >= .25
        rows.append(dict(pair=c+"-"+base, gains=(improve>0).sum(), mean_gain=improve.mean(),
                         falls=fewer, reduction=drop, replacements_down=(b.replacements_90<a.replacements_90).sum(),
                         mean_train_delta=train.mean(), max_train_delta=train.max(),
                         mean_val_delta=val.mean(), max_val_delta=val.max(),
                         wealth=wealth, turnover=turnover, constraints=constraints,
                         saturation=saturation, collapsed_seeds=collapse.sum(),
                         promising=wealth and turnover and constraints and saturation and not collapse.any()))
    return pd.DataFrame(rows)


def report():
    keys = ["arm", "seed"]
    curves = pd.read_csv(OUT/"validation.csv")
    training = pd.read_csv(OUT/"training.csv")
    ranks = pd.read_csv(OUT/"rankings.csv").groupby(keys).mean().drop(columns="index")
    f = curves.query("step == 5000").set_index(keys).drop(columns=["steps", "step"])
    wide = curves.pivot(index=keys, columns="step", values="log_wealth")
    f["initial"] = wide[0]
    f["change"] = wide[5000]-wide[0]
    aligned = wide.loc[f.index, list(STAGES)]
    f["auc"] = np.trapezoid(aligned.values, STAGES, axis=1)
    for (c, seed), area in f.auc.items():
        t = curves[(curves.arm == c) & (curves.seed == seed)].sort_values("step")
        np.testing.assert_allclose(area, 500*(t.log_wealth.values[:-1]+t.log_wealth.values[1:]).sum())
    f["mean_curve"] = f.auc/5000
    f = f.join(training.query("end == 0").set_index(keys).drop(columns="end")).join(ranks)
    assert len(f) == 12 and f.online_rank.notna().all()
    f.to_csv(OUT/"final.csv")
    pairs = {b+"-"+a: f.loc[b]-f.loc[a] for b, a in ("BA", "DC")}
    pairs["(D-C)-(B-A)"] = pairs["D-C"]-pairs["B-A"]
    paired = pd.concat(pairs, names=["pair", "seed"])
    paired.to_csv(OUT/"paired.csv")
    summary(f, "arm").to_csv(OUT/"summary.csv")
    summary(paired, "pair").to_csv(OUT/"paired_summary.csv")
    decisions = gates(f)
    decisions.to_csv(OUT/"decisions.csv", index=False)
    print(decisions.to_string(index=False))
    plot(curves, training, f)
    trajectories()


def trajectories():
    """Final frozen wealth, effective assets and executed turnover along validation."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    rows = []
    for i, arms in enumerate(["AB", "CD"]):
        for c in arms:
            color = COLORS[list(BASE).index(c)]
            paths = []
            for seed in prior.SEEDS:
                f, _, _ = load(folder(c, seed, 5000))
                w = np.stack(f.holdings)[1:]
                wealth = np.r_[1., f.value.to_numpy()/f.value_before.iloc[0]]
                turnover = np.r_[0., np.cumsum(f.turnover)]
                effective = np.divide(w.sum(1)**2, (w*w).sum(1), out=np.full(len(w), np.nan),
                                      where=w.sum(1) > 1e-10)
                paths.append((wealth, turnover, np.r_[np.nan, np.nan, effective]))
                for k in [*range(0, len(wealth), 10), len(wealth)-1]:
                    rows.append(dict(arm=c, seed=seed, close=k, wealth_ratio=wealth[k],
                                     cumulative_turnover=turnover[k], effective=paths[-1][2][k]))
            for ax, j in zip(axes[i], [0, 2]):
                series = np.array([p[j] for p in paths])
                start = 2 if j else 0
                x = np.arange(start, series.shape[1])
                mean = np.mean(series[:, start:], axis=0)
                ax.plot(x, mean, label=c, color=color, lw=1.6)
                ax.fill_between(x, series[:, start:].min(0), series[:, start:].max(0),
                                color=color, alpha=.10)
        for policy, ls in [("equal-rebalance", ":"), ("buy-hold", "--")]:
            b, _, _ = load(prior.OLD/"validation"/policy)
            axes[i, 0].plot(np.r_[1., b.value.to_numpy()/b.value_before.iloc[0]], ls,
                            color="#343740", label=policy, lw=1)
        axes[i, 0].set_yscale("log")
        axes[i, 0].set_ylabel("DDPG" if not i else "TD3-logit")
        axes[i, 0].legend(ncol=2, fontsize=8)
        for ax in axes[i]:
            ax.grid(alpha=.2)
    axes[0, 0].set_title("Wealth / starting wealth (log scale)")
    axes[0, 1].set_title("Effective number of risky assets")
    fig.supxlabel("Validation step. Lines show means and shading spans seeds.", fontsize=10)
    fig.savefig(OUT/"wealth.png", dpi=160)
    sampled = pd.DataFrame(rows)
    sampled.to_csv(OUT/"trajectories.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True, layout="constrained")
    for i, pair in enumerate(["AB", "CD"]):
        for seed, ax in enumerate(axes[i]):
            ax.axhspan(1, 1.25, color="#edc1bb")
            for arm in pair:
                t = sampled[(sampled.arm == arm) & (sampled.seed == seed)]
                ax.plot(t.close, t.effective, color=COLORS[list(BASE).index(arm)],
                        lw=1 if arm == pair[0] else 2, label=arm)
            ax.set(title=f"{'DDPG' if not i else 'TD3-logit'}    Seed {seed}", ylim=(.8, 10.4))
            ax.legend(loc="center right", fontsize=8)
            ax.grid(alpha=.14)
    fig.supylabel("Effective risky assets", fontsize=11)
    fig.supxlabel("Validation step, sampled every 10 closes. Shading marks 1 to 1.25 effective assets.", fontsize=10)
    fig.savefig(OUT/"concentration.png", dpi=160)


def plot(curves, train, final):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, k, title in zip(axes.flat, ["log_wealth", "turnover", "effective", "target_saturation"],
                            ["Net log wealth", "Gross executed turnover", "Effective risky assets",
                             "Share of targets at least 99% in one asset"]):
        for c, color in zip(BASE, COLORS):
            t = curves[curves.arm == c].pivot(index="step", columns="seed", values=k)
            ax.plot(t.index/1000, t.mean(axis=1), "o-", color=color, label=c, markersize=4)
        if k == "log_wealth":
            ax.axhline(pd.read_csv(OUT/"benchmarks.csv").log_wealth.iloc[0], ls=":", color="black",
                       label="Equal rebalance")
        ax.grid(alpha=.18)
        ax.set(title=title, xticks=range(6))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    fig.supxlabel("Training interactions (thousands), means across three seeds")
    fig.savefig(OUT/"learning.png", dpi=160)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
    for ax, k, title in zip(axes.flat, ["log_wealth", "submitted", "turnover", "replacements_90",
                                        "effective", "saturation"],
                            ["Net log wealth", "One-way submitted turnover", "Gross executed turnover",
                             "Replacements of at least 90%", "Effective risky assets", "Training saturation"]):
        for i, (a, b) in enumerate(("AB", "CD")):
            for seed in prior.SEEDS:
                ax.plot([3*i, 3*i+1], [final.loc[(c, seed), k] for c in (a, b)], "o-",
                        color=COLORS[seed], lw=1.4, label=f"Seed {seed}")
        ax.set(title=title, xticks=[0, 1, 3, 4], xticklabels=list(BASE))
        ax.grid(axis="y", alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[:3], labels[:3], loc="outside upper center", ncol=3)
    fig.supxlabel("A to B    DDPG                              C to D    TD3-logit")
    fig.savefig(OUT/"paired.png", dpi=160)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    g = pd.read_csv(OUT/"gradients.csv")
    for c, color in zip(BASE, COLORS):
        t = train[(train.arm == c) & (train.end > 0)].groupby("end").mean(numeric_only=True)
        for ax, key in zip(axes[:2], ["actor_q", "penalty"]):
            ax.plot(t.index/1000, t[key], "o-", color=color, label=c)
        if c in "BD":
            part = g[g.arm == c].groupby("step").mean(numeric_only=True)
            for k, ls in [("q_grad", "-"), ("penalty_grad", "--")]:
                axes[2].plot(part.index/1000, part[k], marker="o", ls=ls, color=color)
    for ax, title in zip(axes, ["Actor Q loss", "Weighted turnover loss", "Gradient L2 on common replay"]):
        ax.set(title=title)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=2)
    axes[2].set_yscale("log")
    fig.supxlabel("Thousands of interactions. Gradients for B and D use solid Q and dashed penalty lines.", fontsize=10)
    fig.savefig(OUT/"actor.png", dpi=160)


if __name__ == "__main__":
    collect()
    report()
