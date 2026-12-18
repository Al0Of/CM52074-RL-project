"""EXP-005 tables and figures from frozen logs. No environment or agent is stepped."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.exp005 import CHECKPOINTS, CONFIGS, LABELS, OUT, ROOT, SEEDS, run_id
from experiments.pilot_report import diagnostics, financial, load

# Hue = algorithm (validated categorical slots 1 and 2); state = line style / fill.
HUE = {"ddpg": "#257de0", "projection": "#f47230"}
STYLE = {"original": dict(ls="--", fill=False), "holdings": dict(ls="-", fill=True)}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PAIRS = (("B", "A"), ("D", "C"))
CAPACITY = OUT.parent / "EXP-005A"


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK)


def validation_table():
    rows = []
    for config, (variant, state) in CONFIGS.items():
        for seed in SEEDS:
            for n in CHECKPOINTS:
                df, meta, _ = load(ROOT / "validation" / f"{run_id(config, seed)}-{n}")
                rows.append(dict(policy=config, label=LABELS[config], variant=variant, state=state,
                                 seed=seed, trained_steps=n, **financial(df)))
    for seed in SEEDS:
        for config in ("A", "B"):
            df, _, _ = load(ROOT / "validation" / f"untrained-{config}-{seed}")
            rows.append(dict(policy=f"untrained-{config}", label="Untrained", seed=seed,
                             trained_steps=0, **financial(df)))
    for policy in ("equal-rebalance", "buy-hold", "random"):
        df, _, _ = load(ROOT / "validation" / policy)
        rows.append(dict(policy=policy, label=policy, seed=0, trained_steps=0, **financial(df)))
    frame = pd.DataFrame(rows)
    frame["log_wealth"] = np.log(frame.wealth / 1e6)
    return frame


def training_tables():
    episodes, windows, compute = [], [], []
    for config, (variant, state) in CONFIGS.items():
        for seed in SEEDS:
            folder = ROOT / "train" / run_id(config, seed)
            df, meta, progress = load(folder)
            for ep, g in df.groupby("episode"):
                episodes.append(dict(policy=config, seed=seed, episode=ep, steps=len(g),
                                     log_return=np.log(g.value.iloc[-1] / g.value_before.iloc[0]),
                                     turnover=g.turnover.sum(), execution_loss=g.execution_loss.sum()))
            for start in range(0, len(df), 500):
                g = df.iloc[start:start + 500]
                windows.append(dict(policy=config, seed=seed, start=start + 1, **diagnostics(g),
                                    exploration_max=g.exploration_max.mean(),
                                    exploration_threshold_assets=g.exploration_threshold_assets.mean()))
            arch = meta["architecture"]
            compute.append(dict(policy=config, seed=seed, seconds=progress["seconds"],
                                steps_per_second=progress["steps"] / progress["seconds"],
                                **{f"updates_{k}": v for k, v in df.updates.iloc[-1].items()},
                                state=arch.get("state", "original")))
    return pd.DataFrame(episodes), pd.DataFrame(windows), pd.DataFrame(compute)


METRICS = ["log_wealth", "cumulative", "sharpe", "drawdown", "turnover", "execution_loss",
           "replacements_90", "hhi", "error", "execution_log", "market_log"]


def paired(val):
    rows = []
    trained = val[val.policy.isin(CONFIGS)].set_index(["policy", "seed", "trained_steps"])
    for treated, control in PAIRS:
        for n in CHECKPOINTS:
            for seed in SEEDS:
                t, c = trained.loc[(treated, seed, n)], trained.loc[(control, seed, n)]
                rows.append(dict(pair=f"{treated}-{control}", seed=seed, trained_steps=n,
                                 **{m: t[m] - c[m] for m in METRICS}))
    d = pd.DataFrame(rows)
    agg = (d.groupby(["pair", "trained_steps"])[METRICS]
           .agg(["mean", "std", "min", "max", lambda x: int((x > 0).sum())]))
    agg.columns = [f"{m}_{s if isinstance(s, str) else 'positive'}".replace("<lambda_0>", "positive")
                   for m, s in agg.columns]
    return d, agg.reset_index()


def figures(val, windows):
    trained = val[val.policy.isin(CONFIGS)]
    untrained = val[val.policy.str.startswith("untrained-A")]
    # 1. Learning curves: validation log wealth by checkpoint, per seed and mean.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
    for ax, variant in zip(axes, ("ddpg", "projection")):
        for config, (v, state) in CONFIGS.items():
            if v != variant:
                continue
            d = trained[trained.policy == config]
            for seed in SEEDS:
                s = d[d.seed == seed].sort_values("trained_steps")
                x = np.r_[0, s.trained_steps]
                y = np.r_[untrained[untrained.seed == seed].log_wealth.iloc[0], s.log_wealth]
                ax.plot(x, y, color=HUE[variant], ls=STYLE[state]["ls"], lw=1, alpha=.45)
            m = d.groupby("trained_steps").log_wealth.mean()
            ax.plot(np.r_[0, m.index], np.r_[untrained.log_wealth.mean(), m.values], color=HUE[variant],
                    ls=STYLE[state]["ls"], lw=2.2, marker="o", ms=8 if state == "holdings" else 7,
                    mfc=HUE[variant] if state == "holdings" else "white", label=f"{state} (mean of 3 seeds)")
        for b, ls in (("equal-rebalance", ":"),):
            ax.axhline(val[val.policy == b].log_wealth.iloc[0], color=MUTED, ls=ls, lw=1)
        ax.text(5000, val[val.policy == "equal-rebalance"].log_wealth.iloc[0], " equal rebalance",
                color=MUTED, fontsize=7, va="bottom", ha="right")
        ax.axhline(0, color=MUTED, lw=.6)
        style(ax, "Corrected DDPG" if variant == "ddpg" else "TD3-projection")
        ax.set_xlabel("Training interactions (0 = untrained actor)", fontsize=8, color=MUTED)
        ax.set_xticks([0, *CHECKPOINTS])
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylabel("Validation log wealth, log(V_end / V_0)", fontsize=8, color=MUTED)
    fig.suptitle("Frozen validation over 489 steps. Thin lines are individual seeds.", x=.01, ha="left",
                 fontsize=9, color=MUTED)
    fig.savefig(OUT / "learning.png", dpi=150)
    plt.close(fig)

    # 2. Final financial outcomes per seed, paired by seed.
    final = trained[trained.trained_steps == 5000]
    panels = [("log_wealth", "Log wealth"), ("turnover", "Turnover (x wealth)"),
              ("execution_log", "Execution log contribution"), ("replacements_90", "Near replacements (of 487)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), layout="constrained")
    for ax, (metric, title) in zip(axes, panels):
        for k, config in enumerate(CONFIGS):
            v, state = CONFIGS[config]
            d = final[final.policy == config].sort_values("seed")
            x = k + np.array([-.22, 0, .22])
            ax.bar(x, d[metric], width=.2, color=HUE[v] if state == "holdings" else "white",
                   edgecolor=HUE[v], lw=1.5)
        for treated, control in PAIRS:
            a = final[final.policy == control].sort_values("seed")[metric].values
            b = final[final.policy == treated].sort_values("seed")[metric].values
            i, j = list(CONFIGS).index(control), list(CONFIGS).index(treated)
            for s in range(3):
                ax.plot([i - .22 + .22 * s, j - .22 + .22 * s], [a[s], b[s]], color=MUTED, lw=.5, alpha=.6)
        ax.set_xticks(range(4), ["DDPG\norig", "DDPG\nhold", "TD3-P\norig", "TD3-P\nhold"], fontsize=8)
        ax.axhline(0, color=MUTED, lw=.6)
        style(ax, title)
    fig.suptitle("Final checkpoint (5,000 interactions); bars are seeds 0, 1, 2; grey lines pair seeds. "
                 "Hollow = original state, filled = holdings-aware.", x=.01, ha="left", fontsize=9, color=MUTED)
    fig.savefig(OUT / "financial.png", dpi=150)
    plt.close(fig)

    # 3. Training behaviour by 500-step window.
    panels = [("turnover", "Training turnover per step"), ("critic_grad", "Critic gradient norm (median)"),
              ("actor_grad", "Actor gradient norm (median)"), ("exploration_threshold_assets",
                                                               "Assets moved >= 2% by noise")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    for ax, (metric, title) in zip(axes, panels):
        for config, (v, state) in CONFIGS.items():
            m = windows[windows.policy == config].groupby("start")[metric].mean()
            ax.plot(m.index + 250, m.values, color=HUE[v], ls=STYLE[state]["ls"], lw=1.8,
                    label=LABELS[config])
        style(ax, title)
        ax.set_xlabel("Interaction", fontsize=8, color=MUTED)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Mean over seeds of 500-step windows.", x=.01, ha="left", fontsize=9, color=MUTED)
    fig.savefig(OUT / "behaviour.png", dpi=150)
    plt.close(fig)


def critic_figure():
    path = OUT / "critic" / "summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    panels = [("agree_g20", "Q1 agreement with realised G20"), ("agree_s5", "Q1 agreement, held-fixed S5"),
              ("q1_range", "Mean Q1 range over 5 candidates"), ("prefers_costlier_worse",
                                                                 "Prefers costlier and worse than repeat")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), layout="constrained", sharex=True)
    for row, kind in enumerate(("common", "own")):
        for ax, (metric, title) in zip(axes[row], panels):
            d = s[s.history == kind]
            for config, (v, state) in CONFIGS.items():
                g = d[d.config == config]
                for seed in SEEDS:
                    gs = g[g.seed == seed].sort_values("stage")
                    ax.plot(gs.stage, gs[metric], color=HUE[v], ls=STYLE[state]["ls"], lw=.8, alpha=.35)
                m = g.groupby("stage")[metric].mean()
                ax.plot(m.index, m.values, color=HUE[v], ls=STYLE[state]["ls"], lw=2, marker="o",
                        mfc=HUE[v] if state == "holdings" else "white", label=LABELS[config])
            if metric.startswith("agree"):
                ax.axhline(.5, color=MUTED, lw=.6, ls=":")
            style(ax, f"{title}\n({kind} history)")
            ax.set_xticks([1000, 3000, 5000])
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Critic diagnostics at predetermined snapshots. Thin lines are seeds; 16 dates x 5 candidates each.",
                 x=.01, ha="left", fontsize=9, color=MUTED)
    fig.savefig(OUT / "critic.png", dpi=150)
    plt.close(fig)


def capacity_figure():
    path = CAPACITY / "results.csv"
    if not path.exists():
        return
    r = pd.read_csv(path)
    panels = [("heldout_ranking", "Held-out within-state ranking"),
              ("heldout_r2", "Held-out level R^2 (E2)"),
              ("heldout_alias_rmse", "Alias-pair difference RMSE"),
              ("heldout_contrast_r2", "Held-out contrast R^2 (vs repeat)"),
              ("direction_sign", "Finite-difference sign agreement")]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 3.4), layout="constrained")
    for ax, (metric, title) in zip(axes, panels):
        for k, rep in enumerate(("original", "holdings")):
            v = r[r.rep == rep].sort_values("seed")[metric]
            ax.bar(k + np.array([-.25, 0, .25]), v, width=.22, color=HUE["ddpg"] if rep == "holdings" else "white",
                   edgecolor=HUE["ddpg"], lw=1.5)
        ax.set_xticks([0, 1], ["original", "holdings"], fontsize=8)
        style(ax, title)
    fig.suptitle("EXP-005A supervised critics, seeds 0-2 (bars). Target: two-fill execution diagnostic E2, not Q.",
                 x=.01, ha="left", fontsize=9, color=MUTED)
    fig.savefig(CAPACITY / "capacity.png", dpi=150)
    plt.close(fig)


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    val = validation_table()
    val.to_csv(OUT / "validation.csv", index=False)
    episodes, windows, compute = training_tables()
    episodes.to_csv(OUT / "training.csv", index=False)
    windows.to_csv(OUT / "diagnostics.csv", index=False)
    compute.to_csv(OUT / "compute.csv", index=False)
    d, agg = paired(val)
    d.to_csv(OUT / "paired.csv", index=False)
    agg.to_csv(OUT / "paired_summary.csv", index=False)
    figures(val, windows)
    critic_figure()
    capacity_figure()
    print("report written to", OUT)
