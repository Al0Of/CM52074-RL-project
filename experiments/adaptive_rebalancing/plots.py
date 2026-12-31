"""Report figures. Same colour for the same condition in every figure; surrogate figures are stamped."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#5f5e5b", "#e4e3df"
BLUE, ORANGE, GREEN, VIOLET = "#257de0", "#eb6834", "#1baf7a", "#8a5cd6"
NAMES = {"individual_mean": "Single agents, as in Study 1 (mean)", "individual_funded_mean": "Single agents, same borrowing limit (mean)",
         "risk_only": "Ensemble + risk", "vivek_overlay": "Vivek's overlay (EXP-012)", "ensemble": "Ensemble", "disagreement": "Ensemble + disagreement",
         "disagreement_risk": "Ensemble + disagreement + risk", "weekly": "Weekly", "monthly": "Monthly",
         "constant_step": "Constant partial step", "constant_matched": "Matched constant step", "random_days_mean": "Random partial days",
         "retrospective_mean (diagnostic)": "Shuffled days (diagnostic)",
         "ew_rebalance": "Equal weight, rebalanced", "ew_hold": "Equal weight, held", "inverse_vol_hold": "Inverse volatility, held"}
MAIN = {"ensemble": BLUE, "disagreement": ORANGE, "risk_only": VIOLET, "disagreement_risk": GREEN}


def title(name) -> str:
    kind, *rest = name.split("_")
    if kind == "homogeneous":
        return f"{rest[0]} x 3 seeds, {rest[1]} training"
    return f"DDPG + TD3 + SAC, seed {rest[1][1:]}, {rest[0]} training"


def _figure(surrogate, rows=1, cols=1, size=(8, 4.2), **kw):
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained", squeeze=False, **kw)
    for a in axes.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(MUTED)
        a.tick_params(colors=MUTED, labelsize=9)
        a.grid(axis="y", color=GRID, lw=.8)
        a.set_axisbelow(True)
    if surrogate:
        fig.suptitle("SURROGATE REHEARSAL: code test only, not a result", color=INK, fontsize=10, fontweight="bold")
    return fig, axes


def _save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def wealth(steps, members, name, path, surrogate=False):
    """Net portfolio value. Grey lines are the single agents, so ensembling is visible too."""
    fig, axes = _figure(surrogate)
    ax = axes[0, 0]
    curve = lambda s: np.exp(s.log_return.cumsum())
    for i, m in enumerate(members):
        ax.plot(steps["funded", m].index, curve(steps["funded", m]), color="#a9a7a0", lw=1, label="Single agents, same borrowing limit" if i == 0 else None)
    s = steps["", "ew_rebalance"]
    ax.plot(s.index, curve(s), color=INK, lw=1.3, ls="--", label=NAMES["ew_rebalance"])
    for c, colour in MAIN.items():
        ax.plot(steps[name, c].index, curve(steps[name, c]), color=colour, lw=2, label=NAMES[c])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:g}")
    ax.yaxis.set_minor_formatter(lambda x, _: f"{x:.2g}")
    ax.set(ylabel="Net portfolio value, start = 1 (log scale)", title=title(name))
    ax.legend(frameon=False, fontsize=8.5)
    _save(fig, path)


def tradeoff(conditions, name, path, surrogate=False):
    """Return against risk, and return against turnover. Points are labelled directly."""
    t = conditions[(conditions.ensemble == name) | (conditions.condition == "ew_rebalance")]
    fig, axes = _figure(surrogate, 1, 2, (11, 4.6), sharey=True)
    order = t.sort_values("log_growth").condition.tolist()
    for ax, x, label, k in ((axes[0, 0], "volatility", "Annualised volatility (%)", 100),
                            (axes[0, 1], "turnover_per_year", "Executed turnover per year (x wealth)", 1)):
        for r in t.itertuples():
            ax.scatter(k * getattr(r, x), 100 * r.log_growth, s=70, zorder=3, color=MAIN.get(r.condition, MUTED),
                       marker=chr(ord("A") + order.index(r.condition)).join("$$"))
        ax.set_xlabel(label)
        ax.margins(.12)
    axes[0, 0].set_ylabel("Net log growth per year (%)")
    key = "\n".join(f"{chr(ord('A') + i)}  {NAMES[c]}" for i, c in reversed(list(enumerate(order))))
    axes[0, 1].annotate(key, (1.03, .98), xycoords="axes fraction", va="top", fontsize=8.5, color=INK, annotation_clip=False)
    _save(fig, path)


ACTIONS = (("Full move to ensemble", BLUE, lambda d: d.execute & (d.step >= 1)),
           ("Partial move to ensemble", ORANGE, lambda d: d.execute & (d.step < 1) & (d.direction == "ensemble")),
           ("Partial move to safer reference", GREEN, lambda d: d.direction == "reference"),
           ("Hold", INK, lambda d: ~d.execute),
           ("Risk branch changed the trade", VIOLET, lambda d: d.risk_changed_trade))


def decisions(log, thresholds, name, path, surrogate=False):
    """Disagreement, estimated risk and the resulting action on each day, for the full method."""
    fig, axes = _figure(surrogate, 3, 1, (9.5, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 2.4]))
    d = log.iloc[1:]
    for ax, y, limit, label, k in ((axes[0, 0], d.disagreement, thresholds["high_disagreement"], "Disagreement", 1),
                                   (axes[1, 0], d.risk_current, thresholds["high_risk"], "Estimated risk\n(% per year)", 100)):
        ax.plot(d.decision, k * y, color=MUTED, lw=1.2)
        ax.axhline(k * limit, color=ORANGE, lw=1.4, ls="--", label="Training-period threshold")
        ax.fill_between(d.decision, k * limit, k * y, where=y > limit, color=ORANGE, alpha=.3, lw=0)
        ax.set_ylabel(label)
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 0].set_title(title(name))
    ax = axes[2, 0]
    for i, (label, colour, pick) in enumerate(ACTIONS):
        days = d.decision[pick(d)]
        ax.plot(days, np.full(len(days), -i), "|", color=colour, ms=11)
    ax.set_yticks([-i for i in range(len(ACTIONS))], [f"{a} ({int(pick(d).sum())} d)" for a, _, pick in ACTIONS])
    ax.set_ylim(.4 - len(ACTIONS), .6)
    ax.grid(visible=False)
    _save(fig, path)


def increments(contrasts, path, surrogate=False):
    """What each added component changes, for every ensemble. Intervals where a paired daily comparison exists."""
    parts = ["ensembling", "disagreement awareness", "risk awareness", "disagreement given risk", "full method vs trading less"]
    labels = ["Ensembling\nvs single\nagents", "Disagreement\nvs ensemble", "Full method\nvs without\nrisk", "Full method\nvs without\ndisagreement", "Full method\nvs matched\nstep"]
    names = list(dict.fromkeys(contrasts.ensemble))
    fig, axes = _figure(surrogate, 1, 3, (15.5, 4.8))
    for ax, (col, label, k) in zip(axes.flat, (("sharpe_difference", "Change in Sharpe ratio", 1),
                                               ("drawdown_difference", "Change in max. drawdown (points)\nabove 0 = shallower", 100),
                                               ("cost_difference", "Change in cost per year (points)\nbelow 0 = cheaper", 100))):
        for j, n in enumerate(names):
            t = contrasts[contrasts.ensemble == n].set_index("contrast").reindex(parts)
            x = np.arange(len(parts)) + .16 * (j - (len(names) - 1) / 2)
            homogeneous = n.startswith("homogeneous")
            if col == "sharpe_difference":
                ax.vlines(x, t.sharpe_ci_low, t.sharpe_ci_high, color=BLUE if homogeneous else "#a9a7a0", lw=1.4)
            ax.plot(x, k * t[col], "o" if homogeneous else "D", color=BLUE if homogeneous else MUTED, ms=7 if homogeneous else 5,
                    label="Homogeneous (primary)" if homogeneous else "Heterogeneous (seeds 0, 1, 2)" if j == 1 else None)
        ax.axhline(0, color=INK, lw=.8)
        ax.set_xticks(range(len(parts)), labels, fontsize=7.5)
        ax.set_ylabel(label)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="outside lower center", ncols=2, fontsize=9)
    _save(fig, path)


def report(folder, t, steps, logs, frozen, surrogate) -> None:
    for name, members in frozen["inputs"]["ensembles"].items():
        out = folder / name
        out.mkdir(parents=True, exist_ok=True)
        wealth(steps, members, name, out / "fig1_net_value.png", surrogate)
        tradeoff(t["conditions"], name, out / "fig2_risk_return_turnover.png", surrogate)
        decisions(logs[name, "disagreement_risk"], frozen["thresholds"][name], name, out / "fig3_decisions.png", surrogate)
    increments(t["contrasts"], folder / "fig4_increments.png", surrogate)
