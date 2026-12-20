"""EXP-010 analysis: generated gates, advantage diagnostics, historical results, PPO diagnostics,
hypotheses and the confirmation-candidate rule.

  python -m experiments.report010 levels       generated gates (decides the historical runs)
  python -m experiments.report010              everything
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import exp010
from experiments.exp010 import CHECKPOINTS, OUT, ROOT, STEPS, TRAIN_CHECKPOINTS, eval_folder, snapshot, train_folder
from experiments.exp008 import prior
from experiments.report009b import auc, frame, metrics

EXP9, EXP9B = Path("experiments/results/EXP-009"), Path("experiments/results/EXP-009B")
LEVELS_ROOT = ROOT / "levels"
COLOR = {"SAC": "#257de0", "TD3-logit": "#f47230", "DDPG": "#00b894", "PPO": "#f2a600"}   # dataviz slots 1-4
LEVEL_COLOR = {"sac": COLOR["SAC"], "td3": COLOR["TD3-logit"], "ppo": COLOR["PPO"]}
ORDER = ("DDPG", "TD3-logit", "SAC", "PPO")
GREY = "#666666"
RANDOM_TURNOVER = 453.0   # mean validation turnover of seeded random allocation (EXP-009B), H4 limit = 10%


# -- generated levels ----------------------------------------------------------------------
def gates_frame(b, e):
    """report009.gates with tradingenv's NDFrame.level attribute hidden (it shadows the column)."""
    from pandas.core.generic import NDFrame
    from experiments.report009 import gates
    patched = NDFrame.__dict__.get("level")
    if patched is not None:
        delattr(NDFrame, "level")
    try:
        return gates(b, e)
    finally:
        if patched is not None:
            NDFrame.level = patched


def level_data():
    ppo = pd.read_csv(OUT / "levels_evaluation.csv")
    old = pd.read_csv(EXP9 / "levels_evaluation.csv")
    sf = pd.read_csv(EXP9B / "l4sf_evaluation.csv")
    e = pd.concat([ppo, old, sf], ignore_index=True)
    e["level"] = e["level"].astype(str)
    b = pd.concat([pd.read_csv(EXP9 / "levels_benchmarks.csv"), pd.read_csv(EXP9B / "l4sf_benchmarks.csv")],
                  ignore_index=True)
    b["level"] = b["level"].astype(str)
    b = b.groupby(["level", "task", "policy"], as_index=False).mean(numeric_only=True)
    e = e.groupby(["algorithm", "level", "task", "seed", "budget", "policy", "mode"], as_index=False).mean(numeric_only=True)
    return b, e


def advantage_usefulness():
    """Correlation of GAE advantages with the excess weight on the executing-step opportunity asset."""
    rows = []
    for p in sorted(LEVELS_ROOT.glob("ppo-*/steps.csv.gz")):
        _, name, task, seed, _ = p.parent.name.split("-")
        s = pd.read_csv(p)
        delay = 0 if name == "L1" else 1
        w = s[[f"w{i}" for i in range(4)]].to_numpy()
        executing = s.regime.shift(-delay).to_numpy() if delay else s.regime.to_numpy()
        same_episode = (s.episode.shift(-delay) == s.episode).to_numpy() if delay else np.ones(len(s), bool)
        use = same_episode & (np.nan_to_num(executing, nan=0) > 0)
        k = np.nan_to_num(executing, nan=1).astype(int) - 1
        excess = w[np.arange(len(w)), k] - .25
        a = s.advantage.to_numpy()
        corr = np.corrcoef(a[use], excess[use])[0, 1] if use.sum() > 10 else np.nan
        top = excess[use] >= np.quantile(excess[use], .8)
        bottom = excess[use] <= np.quantile(excess[use], .2)
        late = use & (s.step.to_numpy() > STEPS - 5000)
        rows.append(dict(level=name, task=task, seed=int(seed), opportunity_steps=int(use.sum()), correlation=corr,
                         correlation_last_5000=np.corrcoef(a[late], excess[late])[0, 1] if late.sum() > 10 else np.nan,
                         advantage_top_quintile=a[use][top].mean(), advantage_bottom_quintile=a[use][bottom].mean(),
                         mean_excess_first_5000=excess[use & (s.step.to_numpy() <= 5000)].mean(),
                         mean_excess_last_5000=excess[late].mean()))
    return pd.DataFrame(rows)


def level_tables():
    b, e = level_data()
    g, d, learns = gates_frame(b, e)
    # The combined pipeline must reproduce the published off-policy decisions exactly.
    published = pd.concat([pd.read_csv(EXP9 / "levels_decisions.csv"), pd.read_csv(EXP9B / "l4sf_decisions.csv")])
    published["level"] = published["level"].astype(str)
    mine = d[d.algorithm != "ppo"].merge(published, on=["algorithm", "level", "budget", "mode"], suffixes=("", "_pub"))
    assert len(mine) == len(published) == len(d[d.algorithm != "ppo"])
    assert (mine.seeds_passing == mine.seeds_passing_pub).all() and (mine.passed == mine.passed_pub).all()
    assert np.allclose(mine.mean_U, mine.mean_U_pub) and np.allclose(mine.mean_S, mine.mean_S_pub)
    g.to_csv(OUT / "levels_gates.csv", index=False)
    d.to_csv(OUT / "levels_decisions.csv", index=False)
    learns.to_csv(OUT / "levels_learns.csv", index=False)
    adv = advantage_usefulness()
    adv.to_csv(OUT / "advantage_usefulness.csv", index=False)
    u = pd.read_csv(OUT / "levels_updates.csv")
    last = u[u.step > STEPS - 5000].groupby(["level", "task", "seed"])[
        ["approx_kl", "clip_fraction", "final_kl", "explained_variance", "kappa", "entropy", "advantage_std",
         "value_error_before", "actor_grad_norm", "value_grad_norm", "actor_grad_clipped", "initial_ratio_max_error"]].mean()
    last.reset_index().to_csv(OUT / "levels_ppo_diagnostics.csv", index=False)
    return b, e, g, d, learns, adv


def level_hypotheses(d, learns, adv, g):
    L = learns.assign(level=learns["level"].astype(str)).set_index(["algorithm", "level", "budget"]).learns
    get = lambda a, lv, bud: bool(L.get((a, str(lv), bud), False))
    out = []
    l1, l2 = get("ppo", 1, STEPS), get("ppo", 2, STEPS)
    out.append(dict(hypothesis="H1", supported="yes" if l1 and l2 else "partly" if l1 or l2 else "no",
                    detail=f"L1 learned {l1}, L2 learned {l2} at 20,000"))
    a2 = adv[(adv["level"] == "L2") & (adv.task == "signal")]
    pos = int((a2.correlation > 0).sum())
    out.append(dict(hypothesis="H2", supported="yes" if l2 and pos >= 2 else "no",
                    detail=f"L2 learned {l2}; advantage correlation positive in {pos}/3 signal seeds "
                           f"(mean {a2.correlation.mean():.3f})"))
    det = d[d["mode"] == "deterministic"].assign(level=lambda x: x["level"].astype(str)).set_index(
        ["algorithm", "level", "budget"])
    gd = g[g["mode"] == "deterministic"].assign(level=lambda x: x["level"].astype(str))
    calm = gd.groupby(["algorithm", "level", "budget"]).calm_turnover.mean()
    h3a = get("ppo", "L4SF", STEPS)
    l3 = get("ppo", 3, STEPS)
    s_ppo = det.mean_S.get(("ppo", "3", STEPS), np.nan)
    if l3 and s_ppo > max(det.mean_S[("td3", "3", STEPS)], det.mean_S[("sac", "3", STEPS)]) and \
            calm[("ppo", "3", STEPS)] < min(calm[("td3", "3", STEPS)], calm[("sac", "3", STEPS)]):
        h3a = True
    out.append(dict(hypothesis="H3a", supported="yes" if h3a else "no",
                    detail=f"L4SF learned {get('ppo', 'L4SF', STEPS)}; L3 learned {l3}, mean S {s_ppo:.3f} "
                           f"(TD3 {det.mean_S[('td3', '3', STEPS)]:.3f}, SAC {det.mean_S[('sac', '3', STEPS)]:.3f}); "
                           f"calm turnover PPO {calm.get(('ppo', '3', STEPS), np.nan):.3f}, TD3 {calm[('td3', '3', STEPS)]:.3f}, "
                           f"SAC {calm[('sac', '3', STEPS)]:.3f}"))
    for other in ("td3", "sac"):
        x_not_p = [(lv, b) for lv in (1, 2, 3) for b in (5000, STEPS) if get(other, lv, b) and not get("ppo", lv, b)]
        p_not_x = [(lv, b) for lv in (1, 2, 3) for b in (5000, STEPS) if get("ppo", lv, b) and not get(other, lv, b)]
        verdict = "yes" if x_not_p and not p_not_x else "no" if p_not_x and not x_not_p else "mixed"
        out.append(dict(hypothesis=f"H6 vs {other}", supported=verdict,
                        detail=f"{other} learns where PPO does not: {x_not_p}; PPO learns where {other} does not: {p_not_x}"))
    return out


# -- historical -----------------------------------------------------------------------------
def evaluation_row(period, seed, step, stochastic=False):
    path = eval_folder(period, seed, step, stochastic)
    df, meta = frame(path, 489 if period == "validation" else 1494)
    assert hashlib.sha256(snapshot(seed, step).read_bytes()).hexdigest() == meta["checkpoint_sha256"]
    pol = pd.read_json(path / "policy.jsonl", lines=True)
    m = np.stack(pol["mean"])
    w = np.stack(df.holdings)[1:]
    invested = w.sum(1) > 1e-10
    leaders = w.argmax(1)[invested]
    mode = np.bincount(leaders, minlength=10).argmax() if invested.any() else -1
    return dict(period=period, algorithm="PPO" + ("-stochastic" if stochastic else ""), seed=seed, step=step,
                **metrics(df), policy_kappa=pol.kappa.mean(), policy_entropy=pol.entropy.mean(),
                mean_equal_distance=(.5 * np.abs(m - .1).sum(1)).mean(),
                sample_mean_l1=np.abs(np.stack(df.target) - m).sum(1).mean(), value_mean=pol.value.mean(),
                executed_equal_distance=(.5 * np.abs(w[invested] - .1).sum(1)).mean() if invested.any() else np.nan,
                dominant_share=(leaders == mode).mean() if invested.any() else np.nan)


def benchmark_check():
    """Recomputed benchmarks must equal EXP-009B's."""
    rows = []
    for period, n in (("validation", 489), ("training", 1494)):
        for name in ("equal-rebalance", "buy-hold", "random-0", "random-1", "random-2"):
            df, _ = frame(ROOT / period / f"benchmark-{name}", n)
            rows.append(dict(period=period, policy=name, **metrics(df)))
    new = pd.DataFrame(rows)
    old = pd.read_csv(EXP9B / "benchmarks.csv")
    m = new.merge(old, on=["period", "policy"], suffixes=("", "_old"))
    assert len(m) == 10 and np.allclose(m.log_wealth, m.log_wealth_old, atol=1e-12, rtol=0)
    assert np.allclose(m.turnover, m.turnover_old, atol=1e-9, rtol=0)
    return new


def historical_evaluations():
    rows = []
    for seed in prior.SEEDS:
        rows += [evaluation_row("validation", seed, n) for n in CHECKPOINTS]
        rows += [evaluation_row("validation", seed, n, True) for n in CHECKPOINTS]
        rows += [evaluation_row("training", seed, n) for n in TRAIN_CHECKPOINTS]
    ppo = pd.DataFrame(rows)
    old = pd.read_csv(EXP9B / "evaluations.csv")
    return pd.concat([old, ppo], ignore_index=True)


def training_logs():
    out, compute = [], []
    for seed in prior.SEEDS:
        path = train_folder(seed)
        progress = json.loads((path / "completed.json").read_text())
        df = pd.DataFrame([json.loads(s) for s in (path / "steps.jsonl").read_text().splitlines()])
        assert len(df) == STEPS == progress["steps"] and progress["ended_by"] == "budget"
        for end in range(2500, STEPS + 1, 2500):
            part = df.iloc[end - 2500:end]
            a = np.stack(part.target)
            out.append(dict(algorithm="PPO", seed=seed, end=end, reward=part.reward.mean(),
                            train_turnover=part.turnover.sum(), explore_any=(part.exploration_threshold_assets > 0).mean(),
                            saturation=(a.max(1) >= .99).mean(), equal_distance=(.5 * np.abs(a - .1).sum(1)).mean(),
                            kappa=part.policy_kappa.mean(), entropy=part.policy_entropy.mean(),
                            advantage_std=part.advantage.std(), value=part.value.mean()))
        compute.append(dict(algorithm="PPO", seed=seed, seconds=progress["seconds"],
                            seconds_per_1000=1000 * progress["seconds"] / STEPS, episodes=progress["episodes"],
                            updates=json.dumps(progress["updates"])))
    updates = pd.concat([pd.DataFrame([json.loads(s) for s in (train_folder(seed) / "updates.jsonl").read_text()
                                       .splitlines()]).assign(seed=seed) for seed in prior.SEEDS], ignore_index=True)
    old_t = pd.read_csv(EXP9B / "training.csv")
    old_c = pd.read_csv(EXP9B / "compute.csv")
    return (pd.concat([old_t, pd.DataFrame(out)], ignore_index=True),
            pd.concat([old_c, pd.DataFrame(compute)], ignore_index=True), updates)


def historical_tables(ev, bench):
    val = ev[ev.period == "validation"]
    vb = bench[bench.period == "validation"].set_index("policy").log_wealth
    rows = []
    for (alg, seed), f in val.groupby(["algorithm", "seed"]):
        f = f.set_index("step")
        untrained = f.loc[0, "log_wealth"]
        beats_u = [n for n in CHECKPOINTS[1:] if f.loc[n, "log_wealth"] > untrained]
        rows.append(dict(algorithm=alg, seed=seed, untrained=untrained, lw_5000=f.loc[5000, "log_wealth"],
                         lw_10000=f.loc[10000, "log_wealth"], lw_20000=f.loc[STEPS, "log_wealth"],
                         change_5000_20000=f.loc[STEPS, "log_wealth"] - f.loc[5000, "log_wealth"],
                         auc_5000=auc(f.reset_index(), 5000), auc_20000=auc(f.reset_index(), STEPS),
                         first_beats_untrained=beats_u[0] if beats_u else np.nan,
                         beats_untrained_20000=f.loc[STEPS, "log_wealth"] > untrained,
                         beats_equal_20000=f.loc[STEPS, "log_wealth"] > vb["equal-rebalance"],
                         beats_buyhold_20000=f.loc[STEPS, "log_wealth"] > vb["buy-hold"],
                         turnover_20000=f.loc[STEPS, "turnover"], execution_loss_20000=f.loc[STEPS, "execution_loss"],
                         effective_20000=f.loc[STEPS, "effective"], saturation_20000=f.loc[STEPS, "target_saturation"],
                         saturation_0=f.loc[0, "target_saturation"], concentrated_20000=f.loc[STEPS, "concentrated"],
                         streak_20000=f.loc[STEPS, "streak"], same_asset_streak_20000=f.loc[STEPS, "same_asset_streak"],
                         equal_distance_20000=f.loc[STEPS, "equal_distance"]))
    per_seed = pd.DataFrame(rows)
    final = val[val.step == STEPS]
    keys = ["log_wealth", "cumulative", "sharpe", "drawdown", "turnover", "submitted", "execution_loss", "effective",
            "max_held", "target_saturation", "same_asset_streak", "streak", "equal_distance", "executed_static"]
    summary = final.groupby("algorithm")[keys].mean()
    summary["lw_min"] = final.groupby("algorithm").log_wealth.min()
    summary["lw_max"] = final.groupby("algorithm").log_wealth.max()
    five = val[val.step == 5000].groupby("algorithm").log_wealth.mean().rename("lw_5000")
    summary = summary.join(five)
    piv = final.pivot(index="seed", columns="algorithm", values="log_wealth")
    unt = val[val.step == 0].pivot(index="seed", columns="algorithm", values="log_wealth")
    paired = []
    for seed in prior.SEEDS:
        r = dict(seed=seed, stochastic_minus_mean=piv.loc[seed, "PPO-stochastic"] - piv.loc[seed, "PPO"],
                 ppo_minus_untrained=piv.loc[seed, "PPO"] - unt.loc[seed, "PPO"],
                 ppo_minus_equal=piv.loc[seed, "PPO"] - vb["equal-rebalance"],
                 ppo_minus_buyhold=piv.loc[seed, "PPO"] - vb["buy-hold"])
        for alg in ("DDPG", "TD3-logit", "SAC"):
            r[f"ppo_minus_{alg}"] = piv.loc[seed, "PPO"] - piv.loc[seed, alg]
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
                            validation_vs_equal=v.loc[n, "log_wealth"] - vb["equal-rebalance"]))
    return per_seed, summary.reset_index(), pd.DataFrame(paired), pd.DataFrame(gap)


def safeguards(per_seed):
    p = per_seed.copy()
    p["concentration_ok"] = (p.concentrated_20000 < .8) & (p.streak_20000 < 60)
    rise = p.saturation_20000 - p.saturation_0
    out = []
    for alg, f in p.groupby("algorithm"):
        r = rise[f.index]
        out.append(dict(algorithm=alg, concentration_ok_all=bool(f.concentration_ok.all()),
                        saturation_ok=bool(r.mean() <= .05 and (r <= .15).all()),
                        saturation_rise_mean=r.mean(), saturation_rise_max=r.max()))
    return pd.DataFrame(out).set_index("algorithm")


def historical_hypotheses(per_seed, summary, ev, safe):
    final = ev[(ev.period == "validation") & (ev.step == STEPS)].set_index(["algorithm", "seed"])
    p = per_seed.set_index(["algorithm", "seed"])
    ppo, td3, sac = (final.loc[a] for a in ("PPO", "TD3-logit", "SAC"))
    out = []
    richer = int(((ppo.log_wealth > td3.log_wealth) & (ppo.log_wealth > sac.log_wealth)).sum())
    safe_ppo = bool(safe.loc["PPO", "concentration_ok_all"] and safe.loc["PPO", "saturation_ok"])
    h3b = richer >= 2 and ppo.log_wealth.mean() > max(td3.log_wealth.mean(), sac.log_wealth.mean()) and safe_ppo
    out.append(dict(hypothesis="H3b", supported="yes" if h3b else "no",
                    detail=f"PPO richer than both in {richer}/3 seeds; means PPO {ppo.log_wealth.mean():.3f}, "
                           f"TD3-logit {td3.log_wealth.mean():.3f}, SAC {sac.log_wealth.mean():.3f}; safeguards {safe_ppo}"))
    conc = (ppo.concentrated < .8) & (ppo.streak < 60)
    sat = ppo.target_saturation < .05
    turn = ppo.turnover < RANDOM_TURNOVER / 10
    h4 = bool((conc & sat & turn).all())
    out.append(dict(hypothesis="H4", supported="yes" if h4 else "no",
                    detail=f"seeds passing concentration {int(conc.sum())}/3, saturation {int(sat.sum())}/3, "
                           f"turnover < {RANDOM_TURNOVER / 10:.1f} {int(turn.sum())}/3 "
                           f"(turnover {', '.join(f'{x:.1f}' for x in ppo.turnover)})"))
    pp = p.loc["PPO"]
    ok = pp.beats_untrained_20000 & pp.beats_equal_20000 & pp.beats_buyhold_20000
    h5a = bool(ok.sum() >= 2 and pp.lw_20000.mean() > pp.untrained.mean())
    out.append(dict(hypothesis="H5a", supported="yes" if h5a else "no",
                    detail=f"{int(ok.sum())}/3 seeds beat untrained, equal and buy-and-hold; mean {pp.lw_20000.mean():.3f} "
                           f"vs untrained {pp.untrained.mean():.3f}"))
    a = per_seed.groupby("algorithm")[["auc_20000", "lw_5000"]].mean()
    others = [x for x in ("DDPG", "TD3-logit", "SAC")]
    h5b = bool(all(a.loc["PPO", "auc_20000"] > a.loc[x, "auc_20000"] for x in others)
               and all(a.loc["PPO", "lw_5000"] > a.loc[x, "lw_5000"] for x in others))
    out.append(dict(hypothesis="H5b", supported="yes" if h5b else "no",
                    detail="mean AUC " + ", ".join(f"{x} {a.loc[x, 'auc_20000']:.3f}" for x in ORDER)
                           + "; mean log wealth at 5,000 " + ", ".join(f"{x} {a.loc[x, 'lw_5000']:.3f}" for x in ORDER)))
    return out, h5a


def candidate(per_seed, ev, safe):
    final = ev[(ev.period == "validation") & (ev.step == STEPS) & (ev.algorithm == "PPO")].set_index("seed")
    pp = per_seed[per_seed.algorithm == "PPO"].set_index("seed")
    ok = pp.beats_untrained_20000 & pp.beats_equal_20000 & pp.beats_buyhold_20000
    rule = bool(ok.sum() >= 2 and pp.lw_20000.mean() > pp.untrained.mean())
    not_equal = final.executed_equal_distance >= .05
    not_single = final.dominant_share < .95
    safe_ok = bool(safe.loc["PPO", "concentration_ok_all"] and safe.loc["PPO", "saturation_ok"])
    return dict(algorithm="PPO", rule_009b=rule, seeds_qualifying=int(ok.sum()), safeguards=safe_ok,
                not_near_equal_all=bool(not_equal.all()), not_single_asset_all=bool(not_single.all()),
                executed_equal_distance=", ".join(f"{x:.3f}" for x in final.executed_equal_distance),
                dominant_share=", ".join(f"{x:.3f}" for x in final.dominant_share),
                candidate=bool(rule and safe_ok and not_equal.all() and not_single.all()))


# -- figures ----------------------------------------------------------------------------------
def level_figure(b, g):
    gd = g[g["mode"] == "deterministic"].assign(level=lambda x: x["level"].astype(str))
    levels = ["1", "2", "3", "L4SF"]
    names = {"1": "L1 signal, no delay", "2": "L2 signal, delay", "3": "L3 costs, delay", "L4SF": "L4SF noisy, costs"}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharey="row")
    for j, lv in enumerate(levels):
        for i, (metric, label) in enumerate((("S", "log wealth minus best static"), ("R", "signal response R"))):
            ax = axes[i, j]
            x = 0
            ticks, labels = [], []
            for budget in (5000, STEPS):
                for alg in ("td3", "sac", "ppo"):
                    f = gd[(gd.algorithm == alg) & (gd["level"] == lv) & (gd.budget == budget)]
                    if len(f):
                        ax.bar(x, f[metric].mean(), width=.8, color=LEVEL_COLOR[alg])
                        ax.errorbar(x, f[metric].mean(), yerr=[[f[metric].mean() - f[metric].min()],
                                                               [f[metric].max() - f[metric].mean()]],
                                    color="#0b0b0b", capsize=3, lw=1)
                    ticks.append(x)
                    labels.append({"td3": "TD3", "sac": "SAC", "ppo": "PPO"}[alg] + f"\n{budget // 1000}k")
                    x += 1
                x += .6
            ax.axhline(0, color="#cbd5df", lw=1)
            if metric == "R":
                ax.axhline(.15, color=GREY, ls=":", lw=1)
            ax.set_xticks(ticks, labels, fontsize=7)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e8edf2")
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(names[lv], fontsize=10, fontweight="bold", loc="left")
            if j == 0:
                ax.set_ylabel(label)
    fig.suptitle("Generated levels, deterministic evaluation, signal task. Bars: mean of seeds 0-2; "
                 "whiskers: seed min to max. Dotted line: R gate .15", fontsize=8, color=GREY, x=.99, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "levels.png", dpi=130)
    plt.close(fig)


def historical_figure(ev, bench):
    val = ev[ev.period == "validation"]
    vb = bench[bench.period == "validation"].set_index("policy")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (key, title) in zip(axes, (("log_wealth", "Validation log wealth"),
                                       ("turnover", "Validation turnover (log scale)"),
                                       ("effective", "Effective assets held"))):
        for alg in ORDER:
            f = val[val.algorithm == alg]
            for seed, s in f.groupby("seed"):
                ax.plot(s.step, s[key], color=COLOR[alg], lw=.8, alpha=.35)
            m = f.groupby("step")[key].mean()
            ax.plot(m.index, m.values, color=COLOR[alg], lw=2, marker="o", ms=4, label=alg)
        if key == "log_wealth":
            ax.axhline(vb.loc["equal-rebalance", "log_wealth"], color=GREY, ls="--", lw=1)
            ax.annotate("equal rebalance", (STEPS, vb.loc["equal-rebalance", "log_wealth"]), color=GREY, fontsize=8,
                        xytext=(0, 4), textcoords="offset points", ha="right")
            ax.legend(frameon=False, fontsize=9, loc="lower left")
        if key == "turnover":
            ax.set_yscale("log")
        ax.axvline(5000, color="#cbd5df", lw=1)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("training interactions")
        ax.grid(color="#e8edf2")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=130)
    plt.close(fig)


def ppo_figure(updates, level_updates):
    keys = (("approx_kl", "Approximate KL per update"), ("clip_fraction", "Clip fraction"),
            ("explained_variance", "Value explained variance (before update)"), ("kappa", "Dirichlet concentration κ"))
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (key, title) in zip(axes, keys):
        for seed, f in updates.groupby("seed"):
            ax.plot(f.step, f[key], color=COLOR["PPO"], lw=1.4, alpha=.9, label="historical" if seed == 0 else None)
        sig = level_updates[(level_updates["level"] == "L2") & (level_updates.task == "signal")]
        for seed, f in sig.groupby("seed"):
            ax.plot(f.step, f[key], color=GREY, lw=1, ls="--", alpha=.8, label="generated L2 signal" if seed == 0 else None)
        ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
        ax.set_xlabel("training interactions")
        ax.grid(color="#e8edf2")
        ax.spines[["top", "right"]].set_visible(False)
        if key == "kappa":
            ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("One line per seed", fontsize=8, color=GREY, x=.99, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "ppo_diagnostics.png", dpi=130)
    plt.close(fig)


def levels_ppo_figure(level_updates):
    """Per-update PPO diagnostics on the generated L1 and L2 signal runs (added after the gates)."""
    keys = (("actor_grad_norm", "Actor gradient norm before clipping"), ("clip_fraction", "Ratio clip fraction"),
            ("approx_kl", "Approximate KL per update"), ("kappa", "Dirichlet concentration κ"),
            ("mean_max", "Largest mean weight in rollout"))
    sig = level_updates[(level_updates["level"].isin(["L1", "L2"])) & (level_updates.task == "signal")]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
    for ax, (key, title) in zip(axes, keys):
        for (lv_, seed), f in sig.groupby(["level", "seed"]):
            ax.plot(f.step, f[key], color=COLOR["PPO"] if lv_ == "L1" else GREY, lw=1.2, alpha=.9,
                    label=f"{lv_} signal" if seed == 0 else None)
        if key == "actor_grad_norm":
            ax.axhline(.5, color="#333333", ls=":", lw=1)
            ax.text(500, .55, "limit .5", fontsize=8, color="#333333")
        if key == "mean_max":
            ax.axhline(.25, color="#333333", ls=":", lw=1)
            ax.text(500, .252, "equal weights", fontsize=8, color="#333333")
        ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
        ax.set_xlabel("training interactions")
        ax.grid(color="#e8edf2")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("PPO updates on the generated signal tasks, one line per seed", fontsize=8, color=GREY,
                 x=.99, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "levels_ppo_diagnostics.png", dpi=130)
    plt.close(fig)


def main(levels_only=False):
    b, e, g, d, learns, adv = level_tables()
    hyp = level_hypotheses(d, learns, adv, g)
    level_figure(b, g)
    levels_ppo_figure(pd.read_csv(OUT / "levels_updates.csv"))
    print(d[d.budget.isin([5000, STEPS])].round(3).to_string())
    print(learns.to_string())
    print(adv.round(3).to_string())
    if levels_only:
        pd.DataFrame(hyp).to_csv(OUT / "hypotheses_levels.csv", index=False)
        return
    bench = benchmark_check()
    bench.to_csv(OUT / "benchmarks.csv", index=False)
    ev = historical_evaluations()
    ev.to_csv(OUT / "evaluations.csv", index=False)
    training, compute, updates = training_logs()
    training.to_csv(OUT / "training.csv", index=False)
    compute.to_csv(OUT / "compute.csv", index=False)
    updates.to_csv(OUT / "updates.csv", index=False)
    per_seed, summary, paired, gap = historical_tables(ev, bench)
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    gap.to_csv(OUT / "train_validation_gap.csv", index=False)
    safe = safeguards(per_seed)
    safe.to_csv(OUT / "safeguards.csv")
    hist, _ = historical_hypotheses(per_seed, summary, ev, safe)
    pd.DataFrame(hyp + hist).to_csv(OUT / "hypotheses.csv", index=False)
    pd.DataFrame([candidate(per_seed, ev, safe)]).to_csv(OUT / "candidates.csv", index=False)
    historical_figure(ev, bench)
    ppo_figure(updates, pd.read_csv(OUT / "levels_updates.csv"))
    print(summary.round(3).to_string())
    print(pd.DataFrame(hyp + hist).to_string())


if __name__ == "__main__":
    main(levels_only=len(sys.argv) > 1 and sys.argv[1] == "levels")
