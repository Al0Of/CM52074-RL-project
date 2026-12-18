"""Summarise frozen EXP-003 logs. No environment, agent or data feed is loaded."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

LABELS = {"ddpg": "DDPG", "twin": "Twin DDPG", "logit": "TD3 logit",
          "projection": "TD3 projection", "equal-rebalance": "Equal rebalance",
          "buy-hold": "Buy and hold", "random": "Random", "untrained": "Untrained"}
COLORS = dict(zip(LABELS, ["#bd402b", "#8136a5", "#087c87", "#2850b5",
                           "#1d2738", "#768400", "#a76c09", "#667688"]))
STEPS = [1000, 2000, 3000, 4000, 5000]


def violations(df):
    return ((df.minimum_fill_cash < -1e-7) | (df.cash < -1e-7) |
            (df.quantities.map(min) < 0) | (df.holdings.map(sum) > 1 + 1e-12))


def load(path):
    meta = json.loads((path / "run.json").read_text())
    progress = json.loads((path / "completed.json").read_text())
    rows = [json.loads(s) for s in (path / "steps.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    assert progress["steps"] == len(df) and min(df.value) > 0
    assert df.step.tolist() == list(range(1, len(df) + 1))
    assert not violations(df).any()
    assert not np.isinf(df.select_dtypes(include="number")).any().any()
    if meta["arguments"]["mode"] == "validate":
        assert "updates" not in df and progress["ended_by"] == "data_end"
        assert len(df) == 489 and df.date.is_unique and df.date.is_monotonic_increasing
    return df, meta, progress


def financial(df):
    wealth = np.r_[df.value_before.iloc[0], df.value.to_numpy()]
    np.testing.assert_array_equal(wealth[:-1], df.value_before)
    r = wealth[1:] / wealth[:-1] - 1
    downside = np.sqrt(np.mean(np.minimum(0., r) ** 2))
    execution_log = np.log1p(-df.execution_loss / df.value_before).sum()
    # Compare holdings just before and after each rebalance, excluding cash entry.
    delta = np.stack(df.executed)[2:] - np.stack(df.holdings)[1:-1]
    reallocated = (np.abs(delta).sum(axis=1) + np.abs(delta.sum(axis=1))) / 2
    return dict(steps=len(r), wealth=wealth[-1], cumulative=wealth[-1]/wealth[0]-1,
                annual=(wealth[-1]/wealth[0])**(252/len(r))-1, volatility=r.std(ddof=1)*np.sqrt(252),
                sharpe=np.sqrt(252)*r.mean()/r.std(ddof=1), sortino=np.sqrt(252)*r.mean()/downside,
                drawdown=min(wealth/np.maximum.accumulate(wealth)-1),
                turnover=df.turnover.sum(), replacements_90=(reallocated >= .9).sum(),
                trades=df.trades.sum(), commission=df.commissions.sum(),
                reported_spread=df.spread.sum(), execution_loss=df.execution_loss.sum(),
                execution_drag=(df.execution_loss / df.value_before).sum(),
                execution_log=execution_log, market_log=np.log(wealth[-1]/wealth[0]) - execution_log,
                rounding=df.broker_rounding.sum(), error=df.allocation_error.iloc[1:].mean(),
                hhi=df.concentration.iloc[1:].mean(), entropy=df.entropy.iloc[1:].mean(),
                mean_cash_weight=df.cash_weight.iloc[1:].mean(), min_fill_cash=df.minimum_fill_cash.min(),
                peak_exposure=max(map(sum, df.holdings)), violations=violations(df).sum(),
                resized=(df.buy_factor < 1).sum(), mean_reward=df.reward.mean())


def diagnostics(d):
    means = ["actor_loss", "critic_loss", "q1_mean", "q2_mean", "disagreement",
             "smoothing_l1", "score_gap", "top_two_gap", "saturated", "exploration_l1",
             "entropy", "concentration", "reward", "turnover"]
    result = {k: d[k].mean() for k in means if k in d}
    for key in ("actor_grad", "critic_grad"):
        values = d[key].dropna()
        result[key] = values.median()
        result[key + "_below_1e-8"] = (values < 1e-8).mean()
    return result


def plots(out, paths, checkpoints, training):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#cbd5df",
                         "font.size": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    def line(ax, key, x, y, **kwargs):
        ax.plot(x, y, label=LABELS[key], color=COLORS[key], lw=1.6, **kwargs)
        ax.grid(axis="y", alpha=.22)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7.8), layout="constrained")
    for ax, keys, title in [(axes[0], list(LABELS)[:4], "Frozen actors at 5,000 interactions"),
                            (axes[1], list(LABELS)[4:], "Benchmarks on the same dates")]:
        for k in keys:
            line(ax, k, np.arange(len(paths[k])+1), np.r_[1., paths[k].value.to_numpy()/1e6],
                 linestyle="--" if k in ("untrained", "projection") else "-")
        ax.set_title(title)
        ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.01))
        ax.set_ylim(0, 1.48)
        ax.set_ylabel("Wealth per initial unit")
    axes[1].set_xlabel("Validation interaction")
    fig.savefig(out / "wealth.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for k in list(LABELS)[:4]:
        z = checkpoints[checkpoints.policy == k]
        for ax, col in zip(axes[0], ["cumulative", "turnover"]):
            line(ax, k, [0]+STEPS, [checkpoints[checkpoints.policy == "untrained"][col].iloc[0]]
                 + z[col].tolist(), marker="o", markersize=4)
        for i, (_, d) in enumerate(training[k].groupby("episode")):
            axes[1, 0].plot(d.step, d.value/1e6, color=COLORS[k], lw=1)
        d = training[k]
        line(axes[1, 1], k, d.step, d.reward.rolling(100).mean())
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_yscale("log")
    for ax, title in zip(axes.flat, ["Validation return", "Validation turnover (times wealth)",
                                    "Training wealth per unit, resets each episode", "Training reward, trailing 100 steps"]):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Training interactions")
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(out / "learning.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    for key, df in training.items():
        grouped = df.groupby((df.step - 1) // 250)
        for ax, (col, title) in zip(axes.flat, [
                ("score_gap", "Mean logit range"), ("top_two_gap", "Mean top-two gap"),
                ("saturated", "Maximum weight ≥ 99%"), ("exploration_l1", "Exploration • mean L1"),
                ("actor_grad", "Median actor gradient norm"), ("turnover", "Mean turnover per step")]):
            series = grouped[col].median() if col == "actor_grad" else grouped[col].mean()
            line(ax, key, (series.index + 1) * 250, series, marker=".", markersize=4)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Training interactions")
    axes[0, 2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].set_yscale("log")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(out / "behaviour.png", dpi=160)
    plt.close(fig)


def main(root, out):
    out.mkdir(exist_ok=True, parents=True)
    training, paths, validation, learning, episodes, timings = {}, {}, [], [], [], []
    reference = None
    dates = None
    for key in LABELS:
        learned = key in list(LABELS)[:4]
        if learned:
            d, meta, progress = load(root / "pilot" / key)
            training[key] = d
            assert len(d) == 5000
            delay = meta["config"]["policy_delay"]
            assert d.updates.iloc[-1] == dict(critic=4937, actor=4937//delay, target=4937//delay)
            if reference is None:
                reference = meta["data"]
            assert meta["data"] == reference
            timings.append(dict(policy=key, **progress, **d.updates.iloc[-1], steps_s=5000/progress["seconds"]))
            for block, group in d.groupby((d.step - 1)//500):
                learning.append(dict(policy=key, through=(block+1)*500, **diagnostics(group)))
            for i, group in d.groupby("episode"):
                episodes.append(dict(policy=key, episode=i, complete=group.data_end.iloc[-1], **financial(group)))
        for step in STEPS if learned else [0]:
            folder = root / "validation" / (f"{key}-{step}" if learned else key)
            d, meta, _ = load(folder)
            if dates is None:
                dates = d.date.tolist()
            assert dates == d.date.tolist()
            assert meta["data"] == dict(reference, active_split="validate")
            if learned:
                file = root / "pilot" / key / ("actor.pt" if step == 5000 else f"actor-{step}.pt")
                assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
            validation.append(dict(policy=key, trained_steps=step, **financial(d)))
            paths[key] = d
    for name, rows in [("validation", validation), ("diagnostics", learning),
                       ("training", episodes), ("throughput", timings)]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    plots(out, paths, pd.DataFrame(validation), training)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
