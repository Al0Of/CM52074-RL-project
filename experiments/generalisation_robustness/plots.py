"""Static report figures. One colour per policy everywhere; surrogate-data figures are stamped."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#5f5e5b", "#e4e3df"
SERIES = ("#257de0", "#eb6834", "#1baf7a")      # first three slots of a CVD-validated palette
COLOURS = {"agent": SERIES[0], "ew_rebalance": SERIES[1], "agent_static_mean": SERIES[2]}
NAMES = {"agent": "Agent", "ew_rebalance": "Equal weight, rebalanced", "ew_hold": "Equal weight, held",
         "ew_monthly": "Equal weight, monthly", "agent_static_mean": "Agent's average portfolio, fixed",
         "untrained": "Untrained agent", "inverse_vol_hold": "Inverse volatility, held",
         "best_train_asset": "Best training asset, held", "random": "Random", "cash": "Cash"}


def _figure(surrogate, n=1, size=(8, 4.2), **kw):
    fig, ax = plt.subplots(1, n, figsize=size, layout="constrained", squeeze=False, **kw)
    for a in ax[0]:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(MUTED)
        a.tick_params(colors=MUTED)
        a.grid(axis="y", color=GRID, lw=.8)
        a.set_axisbelow(True)
    if surrogate:
        fig.suptitle("SURROGATE DATA: code test only, not a result", color=INK, fontsize=10, fontweight="bold")
    return fig, ax[0]


def _save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def learning(epochs, path, surrogate=False):
    """Reward and return are different quantities, so they get separate panels."""
    fig, (a, b) = _figure(surrogate, 2, (11, 4))
    for ax, col, label, k in ((a, "reward_per_year", "Reward per year (scaled, clipped)", 1),
                              (b, "log_growth", "Net log growth per year (%)", 100)):
        for prefix, name, c in (("train", "Training (exploring)", SERIES[0]), ("val", "Validation (greedy)", SERIES[1])):
            ax.plot(epochs.epoch, k * epochs[f"{prefix}_{col}"], color=c, lw=2, marker="o", ms=4, label=name)
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.xaxis.get_major_locator().set_params(integer=True)
    a.legend(frameon=False)
    _save(fig, path)


def wealth(daily, path, split="validation", surrogate=False):
    fig, (ax,) = _figure(surrogate)
    for name in COLOURS:
        g = daily[(daily.policy == name) & (daily.split == split)]
        ax.plot(g.date, np.exp(g.log_return.cumsum()), color=COLOURS[name], lw=2, label=NAMES[name])
    ax.set_yscale("log")
    ax.set(ylabel="Net wealth, start = 1 (log scale)", title=f"{split.capitalize()} period")
    ax.legend(frameon=False)
    _save(fig, path)


def gap(table, path, surrogate=False):
    """Dumbbell: training and validation growth for each policy."""
    t = table.sort_values("validation").reset_index(drop=True)
    fig, (ax,) = _figure(surrogate, size=(8.5, 5))
    y = np.arange(len(t))
    ax.hlines(y, 100 * t.train, 100 * t.validation, color=GRID, lw=3)
    ax.scatter(100 * t.train, y, s=60, color=SERIES[0], label="Training period", zorder=3)
    ax.scatter(100 * t.validation, y, s=60, color=SERIES[1], marker="D", label="Validation period", zorder=3)
    ax.set_yticks(y, [NAMES.get(p, p) for p in t.policy])
    ax.axvline(0, color=MUTED, lw=.8)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Net log growth per year (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2)
    _save(fig, path)


def costs(table, path, surrogate=False):
    fig, (ax,) = _figure(surrogate)
    for name in COLOURS:
        g = table[table.policy == name].sort_values("spread")
        ax.plot(100 * g.spread, 100 * g.log_growth, color=COLOURS[name], lw=2, marker="o", ms=6, label=NAMES[name])
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set(xlabel="Quoted spread (%)", ylabel="Validation net log growth per year (%)")
    ax.legend(frameon=False)
    _save(fig, path)


def regimes(table, path, split="validation", surrogate=False):
    t = table[(table.dimension == "combined") & (table.split == split)]
    labels = sorted(t.label.unique())
    fig, (ax,) = _figure(surrogate, size=(9, 4.4))
    for i, name in enumerate(COLOURS):
        g = t[t.policy == name].set_index("label").reindex(labels)
        ax.bar(np.arange(len(labels)) + (i - 1) * .27, 100 * g.contribution, width=.25, color=COLOURS[name], label=NAMES[name])
    days = t[t.policy == "agent"].set_index("label").days
    ax.set_xticks(range(len(labels)), [f"{x}\n{days.get(x, 0)} days" for x in labels])
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_ylabel("Contribution to net log return (%)")
    ax.legend(frameon=False)
    _save(fig, path)


def frequency(table, path, split="validation", surrogate=False):
    fig, (a, b) = _figure(surrogate, 2, (11, 4))
    t = table[table.split == split]
    for name in COLOURS:
        g = t[t.policy == name].sort_values("interval")
        a.plot(range(len(g)), 100 * g.log_growth, color=COLOURS[name], lw=2, marker="o", ms=6, label=NAMES[name])
        b.plot(range(len(g)), 100 * g.cost_drag, color=COLOURS[name], lw=2, marker="o", ms=6)
    for ax, y in ((a, "Net log growth per year (%)"), (b, "Trading cost per year (% of wealth, log)")):
        ax.set_xticks(range(3), ["Daily", "Weekly", "Monthly"])
        ax.set(xlabel="Execution frequency", ylabel=y)
        ax.axhline(0, color=MUTED, lw=.8)
    a.legend(frameon=False)
    _save(fig, path)


def weights(table, path, split="validation", surrogate=False):
    """Executed agent weights as a heatmap: ten assets are too many for ten colours."""
    t = table[(table.policy == "agent") & (table.split == split)]
    cols = [c for c in t if c.startswith("executed_")]
    fig, (ax,) = _figure(surrogate, size=(9, 3.8))
    im = ax.imshow(t[cols].to_numpy().T, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(cols)), [c.removeprefix("executed_") for c in cols])
    at = np.linspace(0, len(t) - 1, 6).astype(int)
    ax.set_xticks(at, [str(d)[:7] for d in t.date.iloc[at]])
    ax.grid(visible=False)
    ax.set_title("Agent: weights held after each day's execution", fontsize=10)
    fig.colorbar(im, ax=ax, label="Portfolio weight")
    _save(fig, path)


MODE_COLOURS = {"real": SERIES[0], "permuted": SERIES[1]}
MODE_NAMES = {"real": "Historical training", "permuted": "Permuted synthetic training"}


def _panels(table, x, y, order, labels, ylabel, path, *, baseline=None, scale=100, join=True, surrogate=False, xlabel=None):
    """One panel per algorithm. Every seed is a dot; the line or bar is the mean over seeds."""
    algorithms = [a for a in ("DDPG", "TD3", "SAC") if a in set(table.algorithm)]
    fig, axes = _figure(surrogate, len(algorithms), (4.1 * len(algorithms), 4.3), sharey=True)
    pos = np.arange(len(order))
    for ax, algorithm in zip(axes, algorithms):
        for k, (mode, colour) in enumerate(MODE_COLOURS.items()):
            g = table[(table.algorithm == algorithm) & (table["mode"] == mode)]
            offset = .12 * (2 * k - 1)
            means = np.array([g[g[x] == o][y].mean() for o in order])
            for p, o in zip(pos, order):
                v = g[g[x] == o][y]
                ax.scatter(np.full(len(v), p + offset), scale * v, s=26, color=colour, alpha=.55, lw=0, zorder=3)
            if join:
                ax.plot(pos + offset, scale * means, color=colour, lw=2, label=MODE_NAMES[mode])
            else:
                ax.hlines(scale * means, pos + offset - .1, pos + offset + .1, color=colour, lw=3, label=MODE_NAMES[mode])
        if baseline is not None:
            ax.plot(pos, [scale * baseline[o] for o in order], color=INK, lw=1.4, ls="--" if join else "", marker="_", mew=2, ms=12, label=NAMES["ew_rebalance"])
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set_xticks(pos, labels)
        ax.set_title(algorithm, color=INK)
        if xlabel:
            ax.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="outside lower center", ncols=3)
    _save(fig, path)


def study(t, benchmarks, out, surrogate=False):
    """Combined figures: dots are single seeds, lines are means."""
    growth = "Net log growth per year (%)"
    ew = benchmarks[benchmarks.policy == "ew_rebalance"].set_index("split")
    agent = t["summary"][t["summary"].policy == "agent"]
    splits, names = ["train", "validation"], ["Training\n2016-2021", "Validation\n2022-2023"]
    _panels(agent, "split", "log_growth", splits, names, growth, out / "fig1_generalisation.png", baseline=ew.log_growth, surrogate=surrogate)
    _panels(agent, "split", "sharpe", splits, names, "Sharpe ratio", out / "fig2_sharpe.png", baseline=ew["sharpe"], scale=1, surrogate=surrogate)
    parts = ["selection", "adaptation_gross", "extra_cost", "adaptation"]
    d = t["adaptation"].query("split == 'validation'").melt(["algorithm", "mode", "seed"], parts, "part", "value")
    d.loc[d.part == "extra_cost", "value"] *= -1
    _panels(d, "part", "value", parts, ["Asset\nselection", "Timing\nbefore cost", "Extra\ncost", "Timing\nafter cost"],
            "Effect on validation growth per year (%)", out / "fig3_selection_vs_adaptation.png", join=False, surrogate=surrogate)
    c = t["costs"]
    s = sorted(c.spread.unique())
    base = c[c.policy == "ew_rebalance"].drop_duplicates("spread").set_index("spread").log_growth
    _panels(c[c.policy == "agent"], "spread", "log_growth", s, [f"{100 * v:g}" for v in s], growth, out / "fig4_costs.png",
            baseline=base, xlabel="Quoted spread (%)", surrogate=surrogate)
    f = t["frequency"].query("split == 'validation'")
    base = f[f.policy == "ew_rebalance"].drop_duplicates("frequency").set_index("frequency").log_growth
    _panels(f[f.policy == "agent"], "frequency", "log_growth", ["daily", "weekly", "monthly"], ["Daily", "Weekly", "Monthly"],
            growth, out / "fig5_rebalancing_frequency.png", baseline=base, xlabel="Execution frequency", surrogate=surrogate)
    r = t["regimes"].query("split == 'validation' and dimension == 'combined'")
    order = sorted(r.label.unique())
    base = r[r.policy == "ew_rebalance"].drop_duplicates("label").set_index("label").contribution
    _panels(r[r.policy == "agent"], "label", "contribution", order, [o.replace(" / ", "\n") for o in order],
            "Contribution to net log return (%)", out / "fig6_market_conditions.png", baseline=base, join=False, surrogate=surrogate)
