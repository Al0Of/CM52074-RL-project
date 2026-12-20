"""EXP-010B analysis: gates, paired contrasts, optimisation mechanics, learning curves, hypotheses.

  python -m experiments.report010b
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.exp010b import CONFIGS, OUT, ROOT, SEEDS, STEPS
from experiments.report009 import STATIC
from experiments.report010 import gates_frame

EXP9 = Path("experiments/results/EXP-009")
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}   # dataviz categorical slots 1-4
LABEL = {"A": "A  κ 399, limit .5", "B": "B  κ 40, limit .5", "C": "C  κ 399, limit 5", "D": "D  κ 40, limit 5"}
GREY = "#666666"
PAIRS = {"concentration": (("B", "A"), ("D", "C")), "gradient limit": (("C", "A"), ("D", "B"))}
MECHANICS = ["actor_grad_norm", "clipped_grad_norm", "actor_grad_clipped", "param_update_norm_mean",
             "actor_displacement", "kappa_param_update_sum", "clip_fraction", "approx_kl", "final_kl", "entropy",
             "kappa", "sampled_sd", "analytic_sd", "mean_change_half_l1", "opportunity_mean_change",
             "advantage_deviation_corr", "advantage_excess_corr", "explained_variance"]


def benchmarks():
    b = pd.read_csv(EXP9 / "levels_benchmarks.csv")
    b["level"] = b["level"].astype(str)
    return b.groupby(["level", "task", "policy"], as_index=False).mean(numeric_only=True)


def evaluations():
    e = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("*/evaluation.csv"))], ignore_index=True)
    e["level"] = e["level"].astype(str)
    return e.drop(columns="config").groupby(["algorithm", "level", "task", "seed", "budget", "policy", "mode"],
                                            as_index=False).mean(numeric_only=True)


def tables(b, e):
    g, d, learns = gates_frame(b, e)
    for f in (g, d, learns):
        f["config"] = f.algorithm.str[-1]
    g.to_csv(OUT / "gates.csv", index=False)
    d.to_csv(OUT / "decisions.csv", index=False)
    learns.to_csv(OUT / "learns.csv", index=False)
    l1 = learns[(learns["level"] == "1") & (learns.budget == STEPS)][["config", "learns"]]
    l1.to_csv(OUT / "l1_learns.csv", index=False)
    return g, d, learns, l1


def paired(g, level="1"):
    gd = g[(g["mode"] == "deterministic") & (g.budget == STEPS) & (g["level"] == level)].set_index(["config", "seed"])
    rows = []
    for factor, pairs in PAIRS.items():
        for hi, lo in pairs:
            for s in SEEDS:
                if (hi, s) in gd.index and (lo, s) in gd.index:
                    rows.append(dict(factor=factor, contrast=f"{hi}-{lo}", seed=s,
                                     **{f"d{m}": gd.loc[(hi, s), m] - gd.loc[(lo, s), m]
                                        for m in ("R", "U", "S", "capture", "turnover")}))
    return pd.DataFrame(rows)


def updates(level=1):
    rows = []
    for p in sorted(ROOT.glob(f"ppo*-L{level}-*/updates.csv")):
        name, _, task, seed, _ = p.parent.name.split("-")
        rows.append(pd.read_csv(p).assign(config=name[-1], task=task, seed=int(seed)))
    return pd.concat(rows, ignore_index=True)


def mechanics(u):
    sig = u[u.task == "signal"]
    per_seed = sig.groupby(["config", "seed"])[MECHANICS].mean()
    per_seed["kappa_final"] = sig.sort_values("update").groupby(["config", "seed"]).kappa.last()
    per_seed["opportunity_mean_change_total"] = sig.groupby(["config", "seed"]).opportunity_mean_change.sum()
    per_seed["mean_change_total"] = sig.groupby(["config", "seed"]).mean_change_half_l1.sum()
    per_seed = per_seed.reset_index()
    return per_seed, per_seed.drop(columns="seed").groupby("config").mean()


def hypotheses(pairs, per_seed):
    out = []
    for i, factor in enumerate(PAIRS):
        f = pairs[pairs.factor == factor]
        higher = [int((f[f.contrast == c].dR > 0).sum()) for c in f.contrast.unique()]
        lower = [int((f[f.contrast == c].dR < 0).sum()) for c in f.contrast.unique()]
        verdict = ("supported" if len(higher) == 2 and min(higher) >= 2 else
                   "rejected" if len(lower) == 2 and min(lower) >= 2 else "mixed")
        out.append(dict(hypothesis=f"H{i + 1}", factor=factor, supported=verdict,
                        detail="; ".join(f"{c}: R higher in {(f[f.contrast == c].dR > 0).sum()}/3 seeds, "
                                         f"mean dR {f[f.contrast == c].dR.mean():+.4f}, "
                                         f"mean dU {f[f.contrast == c].dU.mean():+.4f}"
                                         for c in f.contrast.unique())))
    p = per_seed.set_index(["config", "seed"]).param_update_norm_mean
    ratios = {c: [p[(c, s)] / p[(lo, s)] for s in SEEDS] for c, lo in (("C", "A"), ("D", "B"))}
    mean = float(np.mean([np.mean(v) for v in ratios.values()]))
    verdict = "proportional" if mean >= 5 else "less than proportional" if mean > 1 else "none"
    out.append(dict(hypothesis="H3", factor="gradient limit -> actual update size", supported=verdict,
                    detail="; ".join(f"{c}/{lo}: per-step actor update norm ratio "
                                     + ", ".join(f"{r:.2f}" for r in ratios[c])
                                     for c, lo in (("C", "A"), ("D", "B"))) + " (limit ratio 10)"))
    s = per_seed.set_index(["config", "seed"])
    out.append(dict(hypothesis="H4", factor="concentration -> exploration and advantage quality",
                    supported="descriptive",
                    detail="; ".join(f"{c}: sampled SD {s.loc[c].sampled_sd.mean():.4f}, "
                                     f"advantage-deviation corr {s.loc[c].advantage_deviation_corr.mean():+.4f}"
                                     for c in CONFIGS if c in s.index.get_level_values(0))))
    return pd.DataFrame(out)


def curves(b):
    c = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("*-L1-*/curve.csv"))], ignore_index=True)
    bl = b[(b["level"] == "1") & (b.task == "signal")].set_index("policy").log_wealth
    best = bl[list(STATIC)].max()
    c["capture"] = (c.log_wealth - best) / (bl["reference"] - best)
    return c


def figure(c, per_seed, u):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    sig = c[c.task == "signal"]
    panels = (("response", "Signal response R (deterministic)", .15), ("capture", "Reference increment captured", .25))
    for ax, (col, title, gate) in zip(axes[0, :2], panels):
        for name, f in sig.groupby("config"):
            m = f.groupby("step")[col].agg(["mean", "min", "max"])
            ax.plot(m.index, m["mean"], color=COLOR[name], lw=2, label=LABEL[name])
            ax.fill_between(m.index, m["min"], m["max"], color=COLOR[name], alpha=.15, lw=0)
        ax.axhline(gate, color="#333333", ls=":", lw=1)
        ax.text(200, gate, f" gate {gate}", fontsize=8, va="bottom", color="#333333")
        ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    axes[0, 0].legend(frameon=False, fontsize=8)
    us = u[u.task == "signal"]
    panels = (("param_update_norm_mean", "Actor update norm per Adam step"),
              ("clip_fraction", "Ratio clip fraction"), ("sampled_sd", "Sampled weight SD around the mean"),
              ("advantage_deviation_corr", "corr(advantage, sampled deviation on opportunity)"))
    for ax, (col, title) in zip([axes[0, 2], *axes[1]], panels):
        for name, f in us.groupby("config"):
            m = f.groupby("step")[col].mean()
            ax.plot(m.index, m.values, color=COLOR[name], lw=1.6, label=LABEL[name])
        ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
        if col == "param_update_norm_mean":
            ax.set_yscale("log")
        if col == "advantage_deviation_corr":
            ax.axhline(0, color="#333333", lw=.8)
    for ax in axes.flat:
        ax.set_xlabel("training interactions")
        ax.grid(color="#e8edf2")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("EXP-010B, Level 1 signal task. Lines: mean of seeds 0-2; bands: seed range", fontsize=8,
                 color=GREY, x=.99, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "l1_learning_and_mechanics.png", dpi=130)
    plt.close(fig)


def main():
    b, e = benchmarks(), evaluations()
    g, d, learns, l1 = tables(b, e)
    pairs = paired(g)
    pairs.to_csv(OUT / "paired.csv", index=False)
    u = updates(1)
    per_seed, summary = mechanics(u)
    per_seed.to_csv(OUT / "mechanics_per_seed.csv", index=False)
    summary.to_csv(OUT / "mechanics.csv")
    hyp = hypotheses(pairs, per_seed)
    hyp.to_csv(OUT / "hypotheses.csv", index=False)
    c = curves(b)
    c.to_csv(OUT / "curves.csv", index=False)
    figure(c, per_seed, u)
    pd.set_option("display.width", 220)
    print(d.round(3).to_string())
    print(learns.to_string())
    print(pairs.round(4).to_string())
    print(summary.round(4).T.to_string())
    print(hyp.to_string())


if __name__ == "__main__":
    main()
