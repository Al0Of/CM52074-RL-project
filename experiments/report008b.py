"""EXP-008B private-log audit, economics, safeguards, generated-task summary and figures."""
from itertools import groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments import synth008b as synth
from experiments.exp008b import (LAMBDAS, NEW, OUT, ROOT, checkpoint, config, folder, prior)
from experiments.checkpoints import read
from experiments.pilot_report import load, violations
from experiments.report007 import STAGES, stats, streams, summary, validate
from experiments.report008 import longest, submissions
from scripts.TD3 import AgentConfig

ARMS = list(LAMBDAS)
COLORS = dict(A="#475569", B="#2276bc", C="#a47914", D="#d05438", E="#008276", F="#9a507c")
KEYS = ["arm", "seed"]


def static_flags(row):
    return dict(near_equal_static=bool(row["equal_distance"] < .05 and row["near_static"] >= .95),
                single_asset_static=bool(row["same_asset_streak"] >= 60))


def validation(c, seed, n):
    path = folder(c, seed, n)
    result = validate(path, "trained" if n else "untrained",
                      checkpoint(c, seed, n) if n else prior.snapshot("A", seed))
    f, _, _ = load(path)
    w = np.stack(f.holdings)[1:]
    a = np.stack(f.target)
    invested = w.sum(1) > 1e-10
    count = np.divide(w.sum(1)**2, (w*w).sum(1), out=np.full(len(w), np.nan), where=invested)
    concentrated = count <= 1.25
    leaders = np.where(concentrated, w.argmax(1), -1)
    same_asset = max((len(list(g)) for k, g in groupby(leaders) if k >= 0), default=0)
    row = dict(arm=c, seed=seed, step=n, **result, **submissions(f),
               effective=np.nanmean(count), max_held=w.max(1).mean(), peak_held=w.max(),
               concentrated=concentrated[invested].mean() if invested.any() else 0.,
               streak=longest(concentrated), same_asset_streak=same_asset,
               end_effective=count[-1], cash_streak=longest(w.sum(1) <= .05),
               equal_distance=(.5*np.abs(a-.1).sum(1)).mean(),
               target_concentration=(((a*a).sum(1)-.1)/.9).mean())
    return dict(row, **static_flags(row))


def train(c, seed):
    """Audit one training history against the TD3-logit reference and summarise it."""
    path = folder(c, seed)
    f, meta, progress = load(path)
    ref = prior.directory("D", seed)
    cfg = config(c, seed)
    base = prior.metadata(ref)
    assert meta["data"] == base["data"] and meta["architecture"] == base["architecture"]
    assert AgentConfig(**meta["config"]) == cfg
    for k, v in base["arguments"].items():
        if k not in ("variant", "out"):
            assert meta["arguments"][k] == v, k
    assert len(f) == 5000 and f.data_end.sum() == 3 and progress["ended_by"] == "budget"
    for step, counts in enumerate(f.updates, 1):
        k = max(0, step-63)
        assert counts == dict(critic=k, actor=k//2, target=k//2)
    full, old = read(path/"mid_episode.pt"), read(ref/"mid_episode.pt")
    assert full["capacity"] == 10000 and AgentConfig(**full["config"]) == cfg
    streams(full, old)
    assert torch.equal(full["smoothing"], old["smoothing"])
    for x, y in zip(full["replay"], old["replay"], strict=True):
        assert torch.equal(x[:64], y[:64])
    np.testing.assert_array_equal(np.stack(f.target).astype("f"), full["replay"][3].numpy())
    for n in prior.CHECKPOINTS:
        ck = read(checkpoint(c, seed, n))
        assert ck["updates"] == f.updates.iloc[n-1] and ck["data"] == meta["data"]
        assert AgentConfig(**ck["config"]) == cfg
    lt, lc = LAMBDAS[c]
    if not (lt or lc):
        f["actor_q_loss"], f["actor_penalty"] = f.actor_loss, f.actor_loss*0
    if not lc:
        f["actor_turnover_penalty"], f["actor_concentration_penalty"] = f.actor_penalty, f.actor_penalty*0
    use = f.actor_loss.notna()
    assert use.sum() == 4937//2
    for k in ("actor_penalty", "actor_q_loss", "actor_turnover_penalty", "actor_concentration_penalty"):
        assert f[k].notna().equals(use), k
    assert f.actor_turnover_penalty[use].between(0, lt+1e-6).all()
    assert f.actor_concentration_penalty[use].between(-1e-6, lc+1e-6).all()
    np.testing.assert_allclose(f.actor_loss[use], (f.actor_penalty+f.actor_q_loss)[use], atol=1e-6)
    np.testing.assert_allclose(f.actor_penalty[use],
                               (f.actor_turnover_penalty+f.actor_concentration_penalty)[use], atol=1e-6)
    rows = []
    for n in STAGES:
        part = f.iloc[n-1000:n] if n else f
        rows.append(dict(arm=c, seed=seed, end=n, **stats(part, 2),
                         train_submitted=submissions(part)["submitted"],
                         actor_q=part.actor_q_loss.mean(), penalty=part.actor_penalty.mean(),
                         turnover_term=part.actor_turnover_penalty.mean(),
                         concentration_term=part.actor_concentration_penalty.mean(),
                         actor_total=part.actor_loss.mean()))
    return rows, dict(arm=c, seed=seed, seconds=progress["seconds"], **f.updates.iloc[-1],
                      lambda_t=lt, lambda_c=lc, source="new" if c in NEW else "EXP-008")


def collect():
    vals, windows, compute = [], [], []
    for seed in prior.SEEDS:
        for c in ARMS:
            rows, cost = train(c, seed)
            windows += rows
            compute.append(cost)
            vals += [validation(c, seed, n) for n in STAGES]
    curves = pd.DataFrame(vals)
    assert len(curves) == 108 and curves.violations.sum() == 0
    old = pd.read_csv("experiments/results/EXP-008/validation.csv")
    for c, o in (("A", "C"), ("B", "D")):
        before = old[old.arm == o].sort_values(["seed", "step"])
        for k in ["log_wealth", "turnover", "hhi", "execution_loss", "effective", "streak"]:
            np.testing.assert_allclose(curves[curves.arm == c][k], before[k], atol=1e-8)
    curves.to_csv(OUT/"validation.csv", index=False)
    pd.DataFrame(windows).to_csv(OUT/"training.csv", index=False)
    pd.DataFrame(compute).to_csv(OUT/"compute.csv", index=False)
    bench = pd.read_csv("experiments/results/EXP-008/benchmarks.csv")
    for k in range(10):
        path = ROOT/"validation"/f"single-{k}"
        _, meta, _ = load(path)
        assert meta["arguments"]["single_asset"] == k
        bench = pd.concat([bench, pd.DataFrame([dict(policy=f"single-{k}", asset=meta["data"]["assets"][k],
                                                     **validate(path, "buy-hold"))])], ignore_index=True)
    bench.to_csv(OUT/"benchmarks.csv", index=False)


def gates(final):
    rows = []
    a = final.loc["A"]
    for c in "BCDEF":
        b = final.loc[c]
        improve = b.log_wealth-a.log_wealth
        drop = 1-b.turnover.mean()/a.turnover.mean()
        fewer = (b.turnover < a.turnover).sum()
        tr, va = b.saturation-a.saturation, b.target_saturation-a.target_saturation
        saturation = all(x.mean() <= .05 and x.max() <= .15 for x in (tr, va))
        collapse = (b.concentrated >= .80) | (b.streak >= 60) | (b.cash_streak >= 60)
        constraints = (b.violations+b.train_violations).sum() == 0
        wealth = improve.mean() > 0 and (improve > 0).sum() >= 2
        turnover = fewer >= 2 and drop >= .25
        rows.append(dict(config=c, gains=(improve > 0).sum(), mean_gain=improve.mean(), falls=fewer,
                         reduction=drop, mean_train_delta=tr.mean(), max_train_delta=tr.max(),
                         mean_val_delta=va.mean(), max_val_delta=va.max(), wealth=wealth,
                         turnover=turnover, constraints=constraints, saturation=saturation,
                         collapsed_seeds=collapse.sum(),
                         promising=wealth and turnover and constraints and saturation and not collapse.any()))
    return pd.DataFrame(rows)


def synthetic():
    ev = pd.read_csv(OUT/"synthetic_evaluation.csv")
    bench = pd.read_csv(OUT/"synthetic_benchmarks.csv")
    per = ev.groupby(["task", "config", "seed", "policy"]).mean(numeric_only=True).drop(columns="path")
    b = bench.groupby(["task", "policy"]).mean(numeric_only=True).drop(columns="path")
    rows = []
    for (task, c, seed), g in per.groupby(level=[0, 1, 2]):
        t, u = g.xs("trained", level=3).iloc[0], g.xs("untrained", level=3).iloc[0]
        hold, rule, eq = (b.loc[(task, p)] for p in ("buy_hold", "reference", "equal_rebalance"))
        rows.append(dict(task=task, config=c, seed=seed, **t.add_prefix(""),
                         untrained_log_wealth=u.log_wealth,
                         capture=(t.log_wealth-hold.log_wealth)/(rule.log_wealth-hold.log_wealth),
                         beats_untrained=t.log_wealth > u.log_wealth,
                         beats_equal=t.log_wealth > eq.log_wealth, beats_hold=t.log_wealth > hold.log_wealth))
    s = pd.DataFrame(rows)
    s.to_csv(OUT/"synthetic_summary.csv", index=False)
    sig = s[s.task == "signal"].set_index(["config", "seed"])
    out = []
    for c in ARMS:
        x = sig.loc[c]
        a = sig.loc["A"]
        responds = x.opportunity_weight.mean() >= .5 and (x.capture > 0).sum() >= 2
        suppressed = None if c == "A" else bool(((x.opportunity_weight < a.opportunity_weight) &
                                                 (x.capture < a.capture)).sum() >= 2)
        ns = s[(s.task == "nosignal") & (s.config == c)]
        out.append(dict(config=c, opportunity_weight=x.opportunity_weight.mean(), capture=x.capture.mean(),
                        capture_positive=(x.capture > 0).sum(), responds=responds, useful_suppressed=suppressed,
                        beats_untrained=int(x.beats_untrained.sum()), beats_equal=int(x.beats_equal.sum()),
                        beats_hold=int(x.beats_hold.sum()), signal_log_wealth=x.log_wealth.mean(),
                        calm_turnover=x.calm_turnover.mean(), onset_turnover=x.onset_turnover.mean(),
                        signal_effective=x.effective.mean(), nosignal_log_wealth=ns.log_wealth.mean(),
                        nosignal_turnover=ns.turnover.mean(), nosignal_beats_hold=int(ns.beats_hold.sum())))
    return pd.DataFrame(out)


def report():
    curves = pd.read_csv(OUT/"validation.csv")
    training = pd.read_csv(OUT/"training.csv")
    ranks = pd.read_csv(OUT/"rankings.csv").groupby(KEYS).mean().drop(columns="index")
    f = curves.query("step == 5000").set_index(KEYS).drop(columns=["steps", "step"])
    wide = curves.pivot(index=KEYS, columns="step", values="log_wealth")
    f["initial"], f["change"] = wide[0], wide[5000]-wide[0]
    aligned = wide.loc[f.index, list(STAGES)]
    f["auc"] = np.trapezoid(aligned.values, STAGES, axis=1)
    for (c, seed), area in f.auc.items():
        t = curves[(curves.arm == c) & (curves.seed == seed)].sort_values("step")
        np.testing.assert_allclose(area, 500*(t.log_wealth.values[:-1]+t.log_wealth.values[1:]).sum())
    f["mean_curve"] = f.auc/5000
    untrained = curves.query("step == 0").set_index(KEYS)
    f["beats_untrained"] = f.log_wealth > untrained.log_wealth.loc[f.index]
    bench = pd.read_csv(OUT/"benchmarks.csv").set_index("policy")
    f["beats_equal"] = f.log_wealth > bench.loc["equal-rebalance", "log_wealth"]
    f["beats_hold"] = f.log_wealth > bench.loc["buy-hold", "log_wealth"]
    singles = bench.loc[[f"single-{k}" for k in range(10)], "log_wealth"].values
    f["singles_beaten"] = [(v > singles).sum() for v in f.log_wealth]
    f = f.join(training.query("end == 0").set_index(KEYS).drop(columns="end")).join(ranks)
    assert len(f) == 18 and f.online_rank.notna().all()
    f.to_csv(OUT/"final.csv")
    numeric = f.select_dtypes("number")
    pairs = {c+"-A": numeric.loc[c]-numeric.loc["A"] for c in "BCDEF"}
    pairs["(F-E)-(B-A)"] = (numeric.loc["F"]-numeric.loc["E"])-(numeric.loc["B"]-numeric.loc["A"])
    paired = pd.concat(pairs, names=["pair", "seed"])
    paired.to_csv(OUT/"paired.csv")
    summary(numeric, "arm").to_csv(OUT/"summary.csv")
    summary(paired, "pair").to_csv(OUT/"paired_summary.csv")
    decisions = gates(f)
    syn = synthetic()
    syn.to_csv(OUT/"synthetic_decisions.csv", index=False)
    adaptive = []
    for c in ARMS:
        x = f.loc[c]
        static = (x.near_equal_static | x.single_asset_static).sum()
        responds = bool(syn.set_index("config").loc[c, "responds"])
        adaptive.append(dict(config=c, beats_untrained=int(x.beats_untrained.sum()),
                             beats_equal=int(x.beats_equal.sum()), static_seeds=int(static),
                             near_equal_static=int(x.near_equal_static.sum()),
                             single_asset_static=int(x.single_asset_static.sum()),
                             generated_task_responds=responds,
                             adaptive=bool(x.beats_untrained.sum() >= 2 and x.beats_equal.sum() >= 2
                                           and static <= 1 and responds)))
    adaptive = pd.DataFrame(adaptive)
    decisions = decisions.merge(adaptive, on="config", how="right")
    decisions.to_csv(OUT/"decisions.csv", index=False)
    print(decisions.to_string(index=False))
    print(syn.to_string(index=False))
    figures(curves, training, f, bench)


def figures(curves, train, final, bench):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, k, title in zip(axes.flat, ["log_wealth", "turnover", "effective", "target_saturation",
                                        "equal_distance", "streak"],
                            ["Net log wealth", "Gross executed turnover", "Effective risky assets",
                             "Share of targets >=99% in one asset", "Mean distance from equal weight",
                             "Longest <=1.25-asset streak"]):
        for c in ARMS:
            t = curves[curves.arm == c].pivot(index="step", columns="seed", values=k)
            ax.plot(t.index/1000, t.mean(axis=1), "o-", color=COLORS[c], label=c, markersize=4)
        if k == "log_wealth":
            ax.axhline(bench.loc["equal-rebalance", "log_wealth"], ls=":", color="black", label="Equal rebalance")
        if k == "turnover":
            ax.set_yscale("symlog", linthresh=1)
        ax.grid(alpha=.18)
        ax.set(title=title, xticks=range(6))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=7)
    fig.supxlabel("Training interactions (thousands), means across three seeds")
    fig.savefig(OUT/"learning.png", dpi=160)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for c in ARMS:
        x = final.loc[c]
        ax[0].scatter(x.turnover, x.effective, color=COLORS[c], label=c, s=40)
        ax[1].scatter(x.turnover, x.log_wealth, color=COLORS[c], label=c, s=40)
    for p, m in (("equal-rebalance", "s"), ("buy-hold", "D")):
        w = np.stack(load(prior.OLD/"validation"/p)[0].holdings)[1:]
        eff = np.nanmean(np.divide(w.sum(1)**2, (w*w).sum(1), out=np.full(len(w), np.nan),
                                   where=w.sum(1) > 1e-10))
        ax[0].scatter(bench.loc[p, "turnover"], eff, marker=m, color="black", label=p)
        ax[1].scatter(bench.loc[p, "turnover"], bench.loc[p, "log_wealth"], marker=m, color="black", label=p)
    singles = bench.loc[[f"single-{k}" for k in range(10)]]
    ax[1].scatter(singles.turnover, singles.log_wealth, marker="_", s=120, color="#888",
                  label="single-asset buy-hold (10)")
    ax[0].axhspan(0.9, 1.25, color="#edc1bb")
    for a, t in zip(ax, ["Effective risky assets", "Net log wealth"]):
        a.set_xscale("log")
        a.set(xlabel="Gross executed validation turnover (log scale)", title=t)
        a.grid(alpha=.2)
    ax[1].legend(fontsize=8, ncol=2)
    fig.suptitle("Final policies per seed at 5000 interactions")
    fig.savefig(OUT/"tradeoff.png", dpi=160)

    fig, axes = plt.subplots(3, 6, figsize=(14, 6.6), sharex=True, sharey=True, layout="constrained")
    for j, c in enumerate(ARMS):
        for seed in prior.SEEDS:
            ax = axes[seed, j]
            f, _, _ = load(folder(c, seed, 5000))
            w = np.stack(f.holdings)[1:]
            eff = np.divide(w.sum(1)**2, (w*w).sum(1), out=np.full(len(w), np.nan), where=w.sum(1) > 1e-10)
            ax.axhspan(.8, 1.25, color="#edc1bb")
            ax.plot(np.arange(len(eff))+2, eff, color=COLORS[c], lw=1)
            ax.set(ylim=(.8, 10.4))
            ax.grid(alpha=.14)
            if seed == 0:
                ax.set_title(f"{c}  lambda_T={LAMBDAS[c][0]:.3g}, lambda_C={LAMBDAS[c][1]:.3g}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"Seed {seed}")
    fig.supylabel("Effective risky assets (every close)")
    fig.supxlabel("Validation close of the final actor. Shading marks at most 1.25 effective assets.")
    fig.savefig(OUT/"concentration.png", dpi=160)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    g = pd.read_csv(OUT/"gradients.csv").query("batch == 'own'")
    for c in ARMS:
        t = train[(train.arm == c) & (train.end > 0)].groupby("end").mean(numeric_only=True)
        axes[0].plot(t.index/1000, t.actor_q, "o-", color=COLORS[c], label=c)
        axes[1].plot(t.index/1000, t.penalty, "o-", color=COLORS[c], label=c)
        part = g[g.arm == c].groupby("step").mean(numeric_only=True)
        axes[2].plot(part.index/1000, part.q_grad, "o-", color=COLORS[c])
        if c != "A":
            axes[2].plot(part.index/1000, part.weighted_penalty_grad, "o--", color=COLORS[c])
    for ax, title in zip(axes, ["Actor Q loss", "Weighted penalty", "Gradient L2 on own replay batch"]):
        ax.set(title=title)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3, fontsize=8)
    axes[2].set_yscale("log")
    fig.supxlabel("Thousands of interactions. Right: solid Q gradient, dashed weighted penalty gradient.")
    fig.savefig(OUT/"actor.png", dpi=160)

    s = pd.read_csv(OUT/"synthetic_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    b = pd.read_csv(OUT/"synthetic_benchmarks.csv").groupby(["task", "policy"]).mean(numeric_only=True)
    for c in ARMS:
        x = s[(s.task == "signal") & (s.config == c)]
        y = s[(s.task == "nosignal") & (s.config == c)]
        axes[0].scatter(x.opportunity_weight, x.capture, color=COLORS[c], label=c, s=40)
        axes[1].scatter(x.calm_turnover+1e-3, x.onset_turnover+1e-3, color=COLORS[c], s=40)
        axes[2].scatter(y.turnover, y.log_wealth, color=COLORS[c], s=40)
    axes[0].axhline(0, color="black", lw=.8)
    axes[0].axvline(.25, color="black", ls=":", lw=.8)
    axes[0].scatter(b.loc[("signal", "reference"), "opportunity_weight"], 1, marker="*", s=120, color="black",
                    label="feasible rule")
    axes[2].axhline(b.loc[("nosignal", "buy_hold"), "log_wealth"], ls=":", color="black", label="buy-hold")
    axes[0].set(xlabel="Executed weight on the opportunity asset", ylabel="Capture of rule's excess",
                title="Signal task: response")
    axes[1].set(xscale="log", yscale="log", xlabel="Calm turnover (unnecessary)",
                ylabel="Turnover after regime changes", title="Signal task: where trading happens")
    axes[2].set(xlabel="Executed turnover", ylabel="Log wealth", title="No-signal control")
    for ax in axes:
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, ncol=2)
    axes[2].legend(fontsize=8)
    fig.savefig(OUT/"synthetic.png", dpi=160)


if __name__ == "__main__":
    collect()
    report()
