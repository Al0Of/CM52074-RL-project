"""EXP-009 analysis: predefined level gates, figures and (if run) historical comparisons.

  python -m experiments.report009 levels
  python -m experiments.report009 financial
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("experiments/results/EXP-009")
STATIC = ("equal_rebalance", "buy_hold", "random")
LEVEL_ROOT = Path("../CM52074-EXP009/levels")
COLORS = dict(sac="#2a6fb0", td3="#c8553d")


# -- generated levels ----------------------------------------------------------------
def level_tables():
    bench = pd.read_csv(OUT / "levels_benchmarks.csv")
    b = bench.groupby(["level", "task", "policy"]).mean(numeric_only=True).reset_index()
    ev = pd.read_csv(OUT / "levels_evaluation.csv")
    keys = ["algorithm", "level", "task", "seed", "budget", "policy", "mode"]
    e = ev.groupby(keys).mean(numeric_only=True).drop(columns="path").reset_index()
    return b, e


def gates(b, e):
    rows = []
    sig = e[e.task == "signal"]
    for (alg, level, budget, mode, seed), f in sig.groupby(["algorithm", "level", "budget", "mode", "seed"]):
        tr = f[f.policy == "trained"].iloc[0]
        un = f[f.policy == "untrained"].iloc[0]
        ctrl = e[(e.algorithm == alg) & (e.level == level) & (e.budget == budget) & (e["mode"] == mode)
                 & (e.seed == seed) & (e.task == "nosignal") & (e.policy == "trained")]
        bl = b[(b.level == level) & (b.task == "signal")].set_index("policy")
        best = bl.loc[list(STATIC), "log_wealth"].max()
        ref = bl.loc["reference", "log_wealth"]
        rc = ctrl.response.iloc[0] if len(ctrl) else np.nan
        row = dict(algorithm=alg, level=level, budget=budget, mode=mode, seed=seed,
                   log_wealth=tr.log_wealth, untrained=un.log_wealth, best_static=best, reference=ref,
                   U=tr.log_wealth - un.log_wealth, S=tr.log_wealth - best, R=tr.response, Rc=rc,
                   capture=(tr.log_wealth - best) / (ref - best), opportunity_weight=tr.opportunity_weight,
                   calm_turnover=tr.calm_turnover, turnover=tr.turnover, effective=tr.effective,
                   saturation=tr.saturation, nosignal_log_wealth=ctrl.log_wealth.iloc[0] if len(ctrl) else np.nan,
                   **{f"onset_{k}": tr[f"onset_{k}"] for k in range(1, 6)})
        row["seed_pass"] = bool(row["U"] > 0 and row["S"] > 0 and row["R"] >= .15 and row["R"] - row["Rc"] >= .10
                                and row["capture"] >= .25)
        rows.append(row)
    g = pd.DataFrame(rows)
    dec = []
    for (alg, level, budget, mode), f in g.groupby(["algorithm", "level", "budget", "mode"]):
        crit = dict(U=(f.U > 0).sum(), S=(f.S > 0).sum(), R=(f.R >= .15).sum(),
                    control=((f.R - f.Rc) >= .10).sum(), capture=(f.capture >= .25).sum())
        passed = bool(f.seed_pass.sum() >= 2 and f.U.mean() > 0 and f.S.mean() > 0)
        dec.append(dict(algorithm=alg, level=level, budget=budget, mode=mode, seeds_passing=int(f.seed_pass.sum()),
                        mean_U=f.U.mean(), mean_S=f.S.mean(), mean_R=f.R.mean(), mean_Rc=f.Rc.mean(),
                        mean_capture=f.capture.mean(), **{f"n_{k}": int(v) for k, v in crit.items()},
                        passed=passed))
    d = pd.DataFrame(dec)
    learns = d.groupby(["algorithm", "level", "budget"]).passed.any().rename("learns").reset_index()
    return g, d, learns


def level_figures(b, e, g, budget=5000):
    levels = sorted(e[e.budget == budget].level.unique())
    fig, axes = plt.subplots(2, len(levels), figsize=(4 * len(levels), 7), sharey="row")
    for j, level in enumerate(levels):
        for i, metric in enumerate(("log_wealth", "response")):
            ax = axes[i, j]
            labels, vals, errs, cols = [], [], [], []
            for alg in ("sac", "td3"):
                for mode in ("deterministic", "stochastic"):
                    for pol in ("untrained", "trained"):
                        f = e[(e.algorithm == alg) & (e.level == level) & (e.task == "signal") & (e.budget == budget)
                              & (e["mode"] == mode) & (e.policy == pol)]
                        if f.empty:
                            continue
                        labels.append(f"{alg.upper()} {mode[:3]} {pol[:5]}")
                        vals.append(f[metric].mean())
                        errs.append(f[metric].std())
                        cols.append(COLORS[alg] if pol == "trained" else "#bbbbbb")
            ax.bar(range(len(vals)), vals, yerr=errs, color=cols, capsize=2)
            bl = b[(b.level == level) & (b.task == "signal")].set_index("policy")
            for pol, style in (("reference", "--"), ("buy_hold", ":"), ("equal_rebalance", "-.")):
                ax.axhline(bl.loc[pol, metric], ls=style, color="k", lw=.8, label=pol)
            ax.set_xticks(range(len(vals)), labels, rotation=70, fontsize=7)
            ax.set_title(f"L{level} signal, {budget} interactions: {metric.replace('_', ' ')}", fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"levels_{budget}.png", dpi=130)
    plt.close(fig)


def training_figure():
    paths = sorted(LEVEL_ROOT.glob("sac-*-signal-*-20000/steps.csv.gz"))
    if not paths:
        return
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    for p in paths:
        _, lv, _, seed, _ = p.parent.name.split("-")
        s = pd.read_csv(p)
        c = plt.cm.viridis((int(lv[1]) - 1) / 3)
        for ax, m in zip(axes, ("reward", "temperature", "kappa", "entropy")):
            if m in s:
                y = s[m].rolling(200, min_periods=50).mean() if m == "reward" else s[m]
                ax.plot(s.step, y, color=c, lw=.8, label=lv if seed == "0" else None)
                ax.set_title(f"SAC {m} (signal tasks, L1-L3, 20000)", fontsize=9)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "levels_training.png", dpi=130)
    plt.close(fig)


def levels():
    b, e = level_tables()
    g, d, learns = gates(b, e)
    g.to_csv(OUT / "levels_gates.csv", index=False)
    d.to_csv(OUT / "levels_decisions.csv", index=False)
    learns.to_csv(OUT / "levels_learns.csv", index=False)
    level_figures(b, e, g, 5000)
    level_figures(b, e, g, 20000)
    training_figure()
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(d.round(3).to_string(index=False))
        print(learns.to_string(index=False))
    return d, learns


# -- historical runs -------------------------------------------------------------------
PRIOR = {  # label: (results folder, arm)
    "DDPG": ("EXP-008", "A"), "TD3-logit": ("EXP-008", "C"), "TD3-projection": ("EXP-007", "E"),
    "Reg DDPG": ("EXP-008", "B"), "Reg TD3-logit": ("EXP-008", "D"),
    "008B-C (.01K turnover)": ("EXP-008B", "C"), "008B-D (.1K turnover)": ("EXP-008B", "D"),
    "008B-E (K concentration)": ("EXP-008B", "E"), "008B-F (K both)": ("EXP-008B", "F")}


def sac_validation(seed, n, stochastic):
    from itertools import groupby
    from experiments.pilot_report import load
    from experiments.report007 import validate
    from experiments.report008 import longest, submissions
    from experiments.report008b import static_flags
    from experiments.sac009 import folder, snapshot
    path = folder(seed, n, stochastic)
    result = validate(path, "trained", snapshot(seed, n if n else 0))
    f, _, _ = load(path)
    w = np.stack(f.holdings)[1:]
    a = np.stack(f.target)
    invested = w.sum(1) > 1e-10
    count = np.divide(w.sum(1) ** 2, (w * w).sum(1), out=np.full(len(w), np.nan), where=invested)
    concentrated = count <= 1.25
    leaders = np.where(concentrated, w.argmax(1), -1)
    same_asset = max((len(list(g)) for k, g in groupby(leaders) if k >= 0), default=0)
    pol = pd.read_json(path / "policy.jsonl", lines=True)
    m = np.stack(pol["mean"])
    executed = np.abs(np.diff(w, axis=0)).sum(1) / 2
    row = dict(arm="SAC-stochastic" if stochastic else "SAC", seed=seed, step=n, **result, **submissions(f),
               effective=np.nanmean(count), max_held=w.max(1).mean(), peak_held=w.max(),
               concentrated=concentrated[invested].mean() if invested.any() else 0., streak=longest(concentrated),
               same_asset_streak=same_asset, end_effective=count[-1], cash_streak=longest(w.sum(1) <= .05),
               equal_distance=(.5 * np.abs(a - .1).sum(1)).mean(),
               target_concentration=(((a * a).sum(1) - .1) / .9).mean(),
               mean_equal_distance=(.5 * np.abs(m - .1).sum(1)).mean(), policy_kappa=pol.kappa.mean(),
               policy_entropy=pol.entropy.mean(), sample_mean_l1=np.abs(a - m).sum(1).mean(),
               executed_static=(executed < .01).mean())
    return dict(row, **static_flags(row))


def sac_training(seed):
    from experiments.pilot_report import load
    from experiments.report008 import submissions
    from experiments.sac009 import folder
    f, meta, progress = load(folder(seed))
    assert len(f) == 5000 and progress["ended_by"] == "budget"
    rows = []
    for end in (1000, 2000, 3000, 4000, 5000):
        part = f.iloc[end - 1000:end]
        u = part.actor_loss.notna()
        a = np.stack(part.target)
        rows.append(dict(seed=seed, end=end, critic_loss=part.critic_loss[u].mean(), q1=part.q1_mean[u].mean(),
                         twin_gap=part.disagreement[u].mean(), temperature=part.temperature[u].mean(),
                         kappa=part.policy_kappa.mean(), entropy=part.policy_entropy.mean(),
                         sampled_entropy=part.entropy[u].mean(), target_entropy=meta["architecture"]["target_entropy"],
                         explore=part.exploration_l1.mean(), explore_threshold=part.exploration_threshold_assets.mean(),
                         explore_any=(part.exploration_threshold_assets > 0).mean(),
                         actor_entropy_term=part.actor_entropy_term[u].mean(), actor_q_term=part.actor_q_term[u].mean(),
                         train_turnover=part.turnover.sum(), saturation=part.saturated.mean(),
                         mean_max=np.stack(part.clean_weights).max(1).mean(),
                         replay_equal_distance=(.5 * np.abs(a - .1).sum(1)).mean(),
                         replay_max_p90=np.quantile(a.max(1), .9), replay_max_p10=np.quantile(a.max(1), .1),
                         train_submitted=submissions(part)["submitted"]))
    return rows


def financial():
    from experiments.exp008 import prior
    vals = [sac_validation(s, n, st) for s in prior.SEEDS for n in (0, 1000, 2000, 3000, 4000, 5000)
            for st in (False, True)]
    sac = pd.DataFrame(vals)
    assert sac.violations.sum() == 0
    sac.to_csv(OUT / "financial_validation.csv", index=False)
    pd.DataFrame([r for s in prior.SEEDS for r in sac_training(s)]).to_csv(OUT / "financial_training.csv", index=False)
    frames = [sac]
    for label, (exp, arm) in PRIOR.items():
        v = pd.read_csv(f"experiments/results/{exp}/validation.csv")
        frames.append(v[v.arm == arm].assign(arm=label))
    allv = pd.concat(frames, ignore_index=True)
    untrained = sac[(sac.step == 0) & (sac.arm == "SAC")].assign(arm="untrained (SAC mean)")
    final = pd.concat([allv[allv.step == 5000], untrained], ignore_index=True)
    final.to_csv(OUT / "financial_final.csv", index=False)
    bench = pd.read_csv("experiments/results/EXP-008B/benchmarks.csv")
    eq = bench.set_index("policy").loc["equal-rebalance", "log_wealth"]
    ref = final[final.arm == "TD3-logit"].set_index("seed")
    unt = untrained.set_index("seed")
    rows = []
    for arm, f in final.groupby("arm"):
        f = f.set_index("seed")
        row = dict(arm=arm, log_wealth=f["log_wealth"].mean(), lw_min=f["log_wealth"].min(),
                   lw_max=f["log_wealth"].max(), sharpe=f["sharpe"].mean(), drawdown=f["drawdown"].mean(),
                   turnover=f["turnover"].mean(), execution_loss=f["execution_loss"].mean(),
                   beats_equal=int((f.log_wealth > eq).sum()),
                   beats_untrained=int((f.log_wealth > unt.log_wealth.reindex(f.index)).sum()),
                   vs_td3_logit=(f.log_wealth - ref.log_wealth.reindex(f.index)).mean())
        for k in ("effective", "max_held", "streak", "same_asset_streak", "target_saturation", "equal_distance",
                  "near_static", "near_equal_static", "single_asset_static", "hhi"):
            if k in f and f[k].notna().any():   # earlier tables lack some columns: leave those empty
                row[k] = f[k].astype(float).mean() if k not in ("near_equal_static", "single_asset_static") \
                    else int(f[k].astype(bool).sum())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("log_wealth", ascending=False)
    summary.to_csv(OUT / "financial_summary.csv", index=False)
    paired = []
    for seed in prior.SEEDS:
        s = sac[(sac.seed == seed) & (sac.step == 5000)].set_index("arm")
        paired.append(dict(seed=seed, sac=s.loc["SAC", "log_wealth"], sac_stochastic=s.loc["SAC-stochastic", "log_wealth"],
                           td3_logit=ref.loc[seed, "log_wealth"], untrained=unt.loc[seed, "log_wealth"], equal=eq,
                           sac_minus_td3=s.loc["SAC", "log_wealth"] - ref.loc[seed, "log_wealth"],
                           sac_minus_untrained=s.loc["SAC", "log_wealth"] - unt.loc[seed, "log_wealth"],
                           sac_minus_equal=s.loc["SAC", "log_wealth"] - eq,
                           stochastic_minus_mean=s.loc["SAC-stochastic", "log_wealth"] - s.loc["SAC", "log_wealth"],
                           stochastic_extra_execution=s.loc["SAC-stochastic", "execution_loss"] - s.loc["SAC", "execution_loss"]))
    pd.DataFrame(paired).to_csv(OUT / "financial_paired.csv", index=False)
    financial_figures(allv, bench)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(4).to_string(index=False))
        print(pd.DataFrame(paired).round(4).to_string(index=False))


def financial_figures(allv, bench):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    show = ["SAC", "SAC-stochastic", "DDPG", "TD3-logit", "TD3-projection", "008B-E (K concentration)"]
    eq = bench.set_index("policy").loc["equal-rebalance"]
    palette = dict(zip(show, ("#2a6fb0", "#7fb3e0", "#475569", "#c8553d", "#9a507c", "#008276")))
    for arm in show:
        f = allv[allv.arm == arm].groupby("step")
        for ax, k in zip(axes, ("log_wealth", "turnover", "effective")):
            if k in allv and f[k].mean().notna().any():
                m, sd = f[k].mean(), f[k].std()
                ax.plot(m.index, m.values, marker="o", label=arm, color=palette[arm],
                        lw=2 if arm.startswith("SAC") else 1)
                ax.fill_between(m.index, m - sd, m + sd, alpha=.1, color=palette[arm])
    axes[0].axhline(eq.log_wealth, color="k", ls="--", lw=.8, label="equal rebalance")
    for ax, t in zip(axes, ("validation log wealth", "validation turnover", "effective assets held")):
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("training interactions")
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "financial_learning.png", dpi=130)
    plt.close(fig)
    t = pd.read_csv(OUT / "financial_training.csv")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    for seed, f in t.groupby("seed"):
        for ax, k in zip(axes, ("temperature", "kappa", "explore_any", "actor_q_term")):
            ax.plot(f.end, f[k], marker="o", label=f"seed {seed}")
    for ax, title in zip(axes, ("temperature alpha", "Dirichlet total concentration kappa",
                                "P(sample crosses 2% threshold vs mean)", "actor Q term (-min Q)")):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("training interactions")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "financial_entropy.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    {"levels": levels, "financial": financial}[sys.argv[1]]()
