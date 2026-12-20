"""EXP-009B analysis: historical learning curves, training-validation gap, critic diagnostics,
L4SF gates and the predefined hypotheses.

  python -m experiments.report009b
"""
from __future__ import annotations

import hashlib
import json
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.exp009b import (ALGORITHMS, CHECKPOINTS, OUT, ROOT, STEPS, TRAIN_CHECKPOINTS, eval_folder,
                                 prior, snapshot, train_folder)
from experiments.pilot_report import financial, violations
from experiments.report008 import longest, submissions

COLOR = {"SAC": "#257de0", "TD3-logit": "#f47230", "DDPG": "#00b894"}   # dataviz default slots 1-3
ORDER = ("DDPG", "TD3-logit", "SAC")
GREY = "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cbd5df",
                     "axes.grid": True, "grid.color": "#efefef", "font.size": 9, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "text.color": "#191919", "axes.labelcolor": "#191919"})


# -- frozen evaluations ------------------------------------------------------------
def frame(path, expected):
    meta = json.loads((path / "run.json").read_text())
    progress = json.loads((path / "completed.json").read_text())
    df = pd.DataFrame([json.loads(s) for s in (path / "steps.jsonl").read_text().splitlines()])
    assert progress["steps"] == len(df) == expected and progress["ended_by"] == "data_end"
    assert not violations(df).any() and "updates" not in df and not meta["arguments"]["reserve"]
    return df, meta


def metrics(df):
    w = np.stack(df.holdings)[1:]
    has_targets = df.target.map(lambda t: t is not None).all()   # buy-and-hold logs no target after entry
    invested = w.sum(1) > 1e-10
    count = np.divide(w.sum(1) ** 2, (w * w).sum(1), out=np.full(len(w), np.nan), where=invested)
    concentrated = count <= 1.25
    leaders = np.where(concentrated, w.argmax(1), -1)
    executed = np.abs(np.diff(w, axis=0)).sum(1) / 2
    targets = {}
    if has_targets:
        a = np.stack(df.target)
        targets = dict(**submissions(df), equal_distance=(.5 * np.abs(a - .1).sum(1)).mean())
    return dict(log_wealth=np.log(df.value.iloc[-1] / df.value_before.iloc[0]), **financial(df), **targets,
                effective=np.nanmean(count), max_held=w.max(1).mean(),
                concentrated=concentrated[invested].mean() if invested.any() else 0., streak=longest(concentrated),
                same_asset_streak=max((len(list(g)) for k, g in groupby(leaders) if k >= 0), default=0),
                executed_static=(executed < .01).mean())


def evaluation_row(period, c, seed, step, stochastic=False):
    path = eval_folder(period, c, seed, step, stochastic)
    df, meta = frame(path, 489 if period == "validation" else 1494)
    ck = snapshot(c, seed, step)
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
    row = dict(period=period, algorithm=ALGORITHMS[c] + ("-stochastic" if stochastic else ""), seed=seed, step=step,
               **metrics(df))
    if c == "C":
        pol = pd.read_json(path / "policy.jsonl", lines=True)
        m = np.stack(pol["mean"])
        row.update(policy_kappa=pol.kappa.mean(), policy_entropy=pol.entropy.mean(),
                   mean_equal_distance=(.5 * np.abs(m - .1).sum(1)).mean(),
                   sample_mean_l1=np.abs(np.stack(df.target) - m).sum(1).mean())
    return row


def benchmark_rows():
    rows = []
    for period, n in (("validation", 489), ("training", 1494)):
        for name in ("equal-rebalance", "buy-hold", "random-0", "random-1", "random-2"):
            df, _ = frame(ROOT / period / f"benchmark-{name}", n)
            rows.append(dict(period=period, policy=name, **metrics(df)))
    return pd.DataFrame(rows)


def evaluations():
    rows = []
    for c in "ABC":
        for seed in prior.SEEDS:
            rows += [evaluation_row("validation", c, seed, n) for n in CHECKPOINTS]
            if c == "C":
                rows += [evaluation_row("validation", c, seed, n, True) for n in CHECKPOINTS]
            rows += [evaluation_row("training", c, seed, n) for n in TRAIN_CHECKPOINTS]
    return pd.DataFrame(rows)


# -- training logs -----------------------------------------------------------------
def training_rows(c, seed):
    path = train_folder(c, seed)
    progress = json.loads((path / "completed.json").read_text())
    df = pd.DataFrame([json.loads(s) for s in (path / "steps.jsonl").read_text().splitlines()])
    assert len(df) == STEPS == progress["steps"] and progress["ended_by"] == "budget"
    out = []
    for end in range(2500, STEPS + 1, 2500):
        part = df.iloc[end - 2500:end]
        u = part.actor_loss.notna() if "actor_loss" in part else part.critic_loss.notna()
        a = np.stack(part.target)
        row = dict(algorithm=ALGORITHMS[c], seed=seed, end=end, reward=part.reward.mean(),
                   train_turnover=part.turnover.sum(), critic_loss=part.critic_loss.mean(),
                   q1=part.q1_mean.mean() if "q1_mean" in part else np.nan,
                   explore_any=(part.exploration_threshold_assets > 0).mean(),
                   saturation=(a.max(1) >= .99).mean(), equal_distance=(.5 * np.abs(a - .1).sum(1)).mean())
        if c == "C":
            row.update(temperature=part.temperature[u].mean(), kappa=part.policy_kappa.mean(),
                       entropy=part.policy_entropy.mean(), actor_entropy_term=part.actor_entropy_term[u].mean(),
                       actor_q_term=part.actor_q_term[u].mean())
        out.append(row)
    last = df.updates.iloc[-1]
    compute = dict(algorithm=ALGORITHMS[c], seed=seed, seconds=progress["seconds"],
                   seconds_per_1000=1000 * progress["seconds"] / STEPS, episodes=progress["episodes"],
                   updates=json.dumps(last))
    return out, compute


# -- tables --------------------------------------------------------------------------
def auc(curve, budget):
    f = curve[curve.step <= budget].sort_values("step")
    return np.trapezoid(f.log_wealth, f.step) / budget


def tables(ev, bench):
    val = ev[ev.period == "validation"]
    vb = bench[bench.period == "validation"].set_index("policy").log_wealth
    best_static = max(vb["equal-rebalance"], vb["buy-hold"])
    final = val[val.step == STEPS]
    rows = []
    for (alg, seed), f in val.groupby(["algorithm", "seed"]):
        f = f.set_index("step")
        untrained = f.loc[0, "log_wealth"]
        beats_u = [n for n in CHECKPOINTS[1:] if f.loc[n, "log_wealth"] > untrained]
        beats_s = [n for n in CHECKPOINTS[1:] if f.loc[n, "log_wealth"] > best_static]
        rows.append(dict(algorithm=alg, seed=seed, untrained=untrained, lw_5000=f.loc[5000, "log_wealth"],
                         lw_10000=f.loc[10000, "log_wealth"], lw_20000=f.loc[STEPS, "log_wealth"],
                         change_5000_20000=f.loc[STEPS, "log_wealth"] - f.loc[5000, "log_wealth"],
                         auc_5000=auc(f.reset_index(), 5000), auc_20000=auc(f.reset_index(), STEPS),
                         first_beats_untrained=beats_u[0] if beats_u else np.nan,
                         first_beats_static=beats_s[0] if beats_s else np.nan,
                         beats_untrained_20000=f.loc[STEPS, "log_wealth"] > untrained,
                         beats_equal_20000=f.loc[STEPS, "log_wealth"] > vb["equal-rebalance"],
                         beats_buyhold_20000=f.loc[STEPS, "log_wealth"] > vb["buy-hold"],
                         turnover_5000=f.loc[5000, "turnover"], turnover_20000=f.loc[STEPS, "turnover"],
                         execution_loss_20000=f.loc[STEPS, "execution_loss"],
                         effective_20000=f.loc[STEPS, "effective"], saturation_20000=f.loc[STEPS, "target_saturation"],
                         streak_20000=f.loc[STEPS, "same_asset_streak"]))
    per_seed = pd.DataFrame(rows)
    keys = ["log_wealth", "cumulative", "sharpe", "drawdown", "turnover", "submitted", "execution_loss",
            "effective", "max_held", "target_saturation", "same_asset_streak", "streak", "equal_distance",
            "executed_static"]
    summary = final.groupby("algorithm")[keys].mean()
    summary["lw_min"] = final.groupby("algorithm").log_wealth.min()
    summary["lw_max"] = final.groupby("algorithm").log_wealth.max()
    paired = []
    piv = final.pivot(index="seed", columns="algorithm", values="log_wealth")
    unt = val[val.step == 0].pivot(index="seed", columns="algorithm", values="log_wealth")
    for seed in prior.SEEDS:
        r = dict(seed=seed, sac_minus_td3=piv.loc[seed, "SAC"] - piv.loc[seed, "TD3-logit"],
                 sac_minus_ddpg=piv.loc[seed, "SAC"] - piv.loc[seed, "DDPG"],
                 td3_minus_ddpg=piv.loc[seed, "TD3-logit"] - piv.loc[seed, "DDPG"],
                 stochastic_minus_mean=piv.loc[seed, "SAC-stochastic"] - piv.loc[seed, "SAC"])
        for alg in ORDER:
            r[f"{alg}_minus_untrained"] = piv.loc[seed, alg] - unt.loc[seed, alg]
            r[f"{alg}_minus_equal"] = piv.loc[seed, alg] - vb["equal-rebalance"]
            r[f"{alg}_minus_buyhold"] = piv.loc[seed, alg] - vb["buy-hold"]
        paired.append(r)
    tb = bench[bench.period == "training"].set_index("policy").log_wealth
    gap = []
    tr = ev[ev.period == "training"]
    for (alg, seed), f in tr.groupby(["algorithm", "seed"]):
        f = f.set_index("step")
        v = val[(val.algorithm == alg) & (val.seed == seed)].set_index("step")
        for n in TRAIN_CHECKPOINTS:
            gap.append(dict(algorithm=alg, seed=seed, step=n, train_log_wealth=f.loc[n, "log_wealth"],
                            validation_log_wealth=v.loc[n, "log_wealth"],
                            train_vs_untrained=f.loc[n, "log_wealth"] - f.loc[0, "log_wealth"],
                            validation_vs_untrained=v.loc[n, "log_wealth"] - v.loc[0, "log_wealth"],
                            train_vs_equal=f.loc[n, "log_wealth"] - tb["equal-rebalance"],
                            validation_vs_equal=v.loc[n, "log_wealth"] - vb["equal-rebalance"],
                            train_turnover=f.loc[n, "turnover"], validation_turnover=v.loc[n, "turnover"]))
    return per_seed, summary.reset_index(), pd.DataFrame(paired), pd.DataFrame(gap)


# -- hypotheses ------------------------------------------------------------------------
def hypotheses(per_seed, gap, final, crit, gates):
    out = []
    r = crit.groupby(["algorithm", "seed", "step"]).online_rank.mean().unstack("step")
    for alg in ORDER:
        rr = r.loc[alg]
        d = rr[20000] - rr[5000]
        h1 = bool(d.mean() >= .05 and (d > 0).sum() >= 2)
        p = per_seed[per_seed.algorithm == alg].set_index("seed")
        h2 = bool(h1 and (p.change_5000_20000 > 0).sum() >= 2 and p.change_5000_20000.mean() > 0)
        g = gap[gap.algorithm == alg].pivot(index="seed", columns="step", values="train_log_wealth")
        v = gap[gap.algorithm == alg].pivot(index="seed", columns="step", values="validation_log_wealth")
        h5 = bool(((g[20000] - g[5000]) > 0).sum() >= 2 and (v[20000] - v[5000]).mean() <= 0)
        out += [dict(hypothesis="H1", algorithm=alg, supported=h1, rank_5000=rr[5000].mean(), rank_20000=rr[20000].mean(),
                     seeds_up=int((d > 0).sum())),
                dict(hypothesis="H2", algorithm=alg, supported=h2, lw_change_mean=p.change_5000_20000.mean(),
                     seeds_up=int((p.change_5000_20000 > 0).sum())),
                dict(hypothesis="H5", algorithm=alg, supported=h5, train_change_mean=(g[20000] - g[5000]).mean(),
                     train_seeds_up=int(((g[20000] - g[5000]) > 0).sum()),
                     validation_change_mean=(v[20000] - v[5000]).mean())]
    f = final.set_index(["algorithm", "seed"])
    sac, td3, ddpg = (f.loc[a] for a in ("SAC", "TD3-logit", "DDPG"))
    h3 = bool((sac.effective > td3.effective).all() and (sac.target_saturation < td3.target_saturation).all())
    cheaper = ((sac.turnover < td3.turnover) & (sac.turnover < ddpg.turnover)
               & (sac.execution_loss < td3.execution_loss) & (sac.execution_loss < ddpg.execution_loss)).sum()
    richer = ((sac.log_wealth > td3.log_wealth) & (sac.log_wealth > ddpg.log_wealth)).sum()
    h4 = bool(cheaper >= 2 and richer >= 2 and sac.log_wealth.mean() > max(td3.log_wealth.mean(), ddpg.log_wealth.mean()))
    out += [dict(hypothesis="H3", algorithm="SAC", supported=h3, seeds_more_effective=int((sac.effective > td3.effective).sum()),
                 seeds_less_saturated=int((sac.target_saturation < td3.target_saturation).sum())),
            dict(hypothesis="H4", algorithm="SAC", supported=h4, seeds_cheaper=int(cheaper), seeds_richer=int(richer))]
    for alg in ("sac", "td3"):
        g6 = gates[gates.algorithm == alg]
        out.append(dict(hypothesis="H6" if alg == "sac" else "H6 (TD3 reference)", algorithm=alg,
                        supported=bool(g6.passed.any()), seeds_passing=int(g6.seeds_passing.max())))
    return pd.DataFrame(out)


def candidates(per_seed):
    rows = []
    for alg, p in per_seed.groupby("algorithm"):
        ok = p.beats_untrained_20000 & p.beats_equal_20000 & p.beats_buyhold_20000
        rows.append(dict(algorithm=alg, seeds_qualifying=int(ok.sum()), mean_lw=p.lw_20000.mean(),
                         mean_untrained=p.untrained.mean(),
                         candidate=bool(ok.sum() >= 2 and p.lw_20000.mean() > p.untrained.mean())))
    return pd.DataFrame(rows)


# -- L4SF ----------------------------------------------------------------------------------
def l4sf():
    from experiments.report009 import gates
    b = pd.read_csv(OUT / "l4sf_benchmarks.csv").groupby(["level", "task", "policy"]).mean(numeric_only=True).reset_index()
    ev = pd.read_csv(OUT / "l4sf_evaluation.csv")
    keys = ["algorithm", "level", "task", "seed", "budget", "policy", "mode"]
    e = ev.groupby(keys).mean(numeric_only=True).drop(columns="path").reset_index()
    # tradingenv (imported through Env2) attaches a NDFrame.level method, which shadows the "level"
    # column that report009.gates reads by attribute. Hide it while the unchanged gates run.
    from pandas.core.generic import NDFrame
    patched = NDFrame.__dict__.get("level")
    if patched is not None:
        delattr(NDFrame, "level")
    try:
        g, d, learns = gates(b, e)
    finally:
        if patched is not None:
            NDFrame.level = patched
    g.to_csv(OUT / "l4sf_gates.csv", index=False)
    d.to_csv(OUT / "l4sf_decisions.csv", index=False)
    return b, e, g, d


# -- figures -------------------------------------------------------------------------------
def figures(ev, bench, gap, crit, l4):
    val = ev[ev.period == "validation"]
    vb = bench[bench.period == "validation"].set_index("policy")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, title in zip(axes, ("log_wealth", "turnover", "effective"),
                              ("Validation log wealth", "Validation turnover (log scale)", "Effective assets held")):
        for alg in ORDER:
            f = val[val.algorithm == alg]
            for seed, s in f.groupby("seed"):
                ax.plot(s.step, s[key], color=COLOR[alg], lw=.8, alpha=.35)
            m = f.groupby("step")[key].mean()
            ax.plot(m.index, m.values, color=COLOR[alg], lw=2, marker="o", ms=4, label=alg)
        if key == "log_wealth":
            for pol, ls in (("equal-rebalance", "--"), ("buy-hold", ":")):
                ax.axhline(vb.loc[pol, "log_wealth"], color=GREY, ls=ls, lw=1)
            ax.annotate("equal rebalance (--) / buy-and-hold (:)", (STEPS, vb["log_wealth"].loc["equal-rebalance"]),
                        color=GREY, fontsize=8, xytext=(0, 4), textcoords="offset points", ha="right")
        if key == "turnover":
            ax.set_yscale("log")
        ax.axvline(5000, color="#cbd5df", lw=1)
        ax.set_title(title)
        ax.set_xlabel("training interactions")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("train_vs_untrained", "validation_vs_untrained"),
                              ("Training period: log wealth minus untrained", "Validation: log wealth minus untrained")):
        for alg in ORDER:
            f = gap[gap.algorithm == alg]
            for seed, s in f.groupby("seed"):
                ax.plot(s.step, s[key], color=COLOR[alg], lw=.8, alpha=.35)
            m = f.groupby("step")[key].mean()
            ax.plot(m.index, m.values, color=COLOR[alg], lw=2, marker="o", ms=4, label=alg)
        ax.axhline(0, color=GREY, lw=1)
        ax.set_title(title)
        ax.set_xlabel("training interactions")
    axes[0].legend(frameon=False)
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)
    fig.tight_layout()
    fig.savefig(OUT / "train_validation_gap.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    s = crit.groupby(["algorithm", "seed", "step"])[["online_rank", "fixed_rank", "q_range"]].mean().reset_index()
    for ax, key, title in zip(axes, ("online_rank", "fixed_rank", "q_range"),
                              ("Held-out ranking agreement (online)", "Held-out ranking agreement (fixed)",
                               "Q range across candidates")):
        for alg in ORDER:
            f = s[s.algorithm == alg]
            for seed, t in f.groupby("seed"):
                ax.plot(t.step, t[key], color=COLOR[alg], lw=.8, alpha=.35)
            m = f.groupby("step")[key].mean()
            ax.plot(m.index, m.values, color=COLOR[alg], lw=2, marker="o", ms=4, label=alg)
        if key != "q_range":
            ax.axhline(.5, color=GREY, ls="--", lw=1)
            ax.annotate("chance", (20000, .5), color=GREY, fontsize=8, xytext=(0, 3), textcoords="offset points",
                        ha="right")
        ax.set_title(title)
        ax.set_xlabel("training interactions")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "critic_diagnostics.png", dpi=130)
    plt.close(fig)

    b, e, g, d = l4
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bl = b[b.task == "signal"].set_index("policy").log_wealth
    for ax, key, title in zip(axes, ("log_wealth", "response"), ("L4SF signal: log wealth", "L4SF signal: response")):
        labels, vals, errs, cols = [], [], [], []
        for alg, name in (("sac", "SAC"), ("td3", "TD3-logit")):
            for mode in ("deterministic", "stochastic"):
                for pol in ("untrained", "trained"):
                    f = e[(e.algorithm == alg) & (e.task == "signal") & (e["mode"] == mode) & (e.policy == pol)]
                    labels.append(f"{name}\n{mode[:3]} {pol[:5]}")
                    vals.append(f[key].mean())
                    errs.append([[f[key].mean() - f[key].min()], [f[key].max() - f[key].mean()]])
                    cols.append(COLOR[name] if pol == "trained" else "#cbd5df")
        x = np.arange(len(vals))
        ax.bar(x, vals, color=cols, width=.7)
        ax.errorbar(x, vals, yerr=np.hstack(errs), fmt="none", ecolor="#191919", lw=1, capsize=2)
        ax.set_xticks(x, labels, fontsize=7)
        if key == "log_wealth":
            for pol, ls in (("reference", "--"), ("buy_hold", ":"), ("equal_rebalance", "-.")):
                ax.axhline(bl[pol], color=GREY, ls=ls, lw=1)
            ax.annotate("reference rule", (len(vals) - .5, bl["reference"]), color=GREY, fontsize=8, xytext=(0, 3),
                        textcoords="offset points", ha="right")
            ax.annotate("buy-and-hold (:) / equal rebalance (-.)", (len(vals) - .5, bl["buy_hold"]), color=GREY,
                        fontsize=8, xytext=(0, 4), textcoords="offset points", ha="right")
        ax.axhline(0, color="#cbd5df", lw=1)
        ax.set_axisbelow(True)
        ax.set_title(title)
    fig.suptitle("Bars: mean over seeds 0-2; whiskers: seed minimum to maximum", fontsize=8, color=GREY, x=.99,
                 ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "l4sf.png", dpi=130)
    plt.close(fig)


def main():
    ev = evaluations()
    bench = benchmark_rows()
    ev.to_csv(OUT / "evaluations.csv", index=False)
    bench.to_csv(OUT / "benchmarks.csv", index=False)
    train, compute = zip(*[training_rows(c, s) for c in "ABC" for s in prior.SEEDS])
    pd.DataFrame([r for t in train for r in t]).to_csv(OUT / "training.csv", index=False)
    pd.DataFrame(compute).to_csv(OUT / "compute.csv", index=False)
    per_seed, summary, paired, gap = tables(ev, bench)
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    gap.to_csv(OUT / "train_validation_gap.csv", index=False)
    crit = pd.read_csv(OUT / "critic_rankings.csv")
    l4 = l4sf()
    final = ev[(ev.period == "validation") & (ev.step == STEPS)]
    h = hypotheses(per_seed, gap, final, crit, l4[3])
    h.to_csv(OUT / "hypotheses.csv", index=False)
    cand = candidates(per_seed)
    cand.to_csv(OUT / "candidates.csv", index=False)
    figures(ev, bench, gap, crit, l4)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.round(4).to_string(index=False))
        print(per_seed.round(4).to_string(index=False))
        print(paired.round(4).to_string(index=False))
        print(gap.round(4).to_string(index=False))
        print(h.to_string(index=False))
        print(cand.to_string(index=False))
        print(l4[3].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
