"""EXP-010 known-answer diagnostic (added after the gates failed; not part of the hashed protocol).

The unchanged PPO agent and EXP-010 settings act on the Level 1 signal task, but the market reward
is replaced by a noise-free one: r_t = c * (w_t[k] - 1/4) when the executed return comes from an
opportunity in asset k, and 0 in calm. The best response is known (move weight onto the indicated
asset), so the run shows whether the update moves the policy the right way and how fast.

c = .62 is the size of the real L1 signal: the opportunity raises equal-weight reward by about .155
per step, i.e. about .62 per unit of weight on the asset. c = 10 is 16 times stronger. c = 0 is a
no-reward control showing drift from noise alone. With advantage normalisation, c > 0 rescales the
advantages away, so equal progress at c = .62 and c = 10 is expected and is not evidence that the
signal size is irrelevant in noisy markets.

  python -m experiments.check010 [workers]
  python -m experiments.check010 figure
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments import levels009 as lv
from experiments import levels010 as L
from scripts.PPO import build_ppo_agent

OUT = Path("experiments/results/EXP-010")
SCALES = (0.0, 0.62, 10.0)
SEEDS = (0, 1, 2)
STEPS = 20_000
PROBE_EVERY = 2_500


def opportunity_excess(agent, seed, paths=5):
    """Mean deterministic weight on the opportunity asset minus 1/4, on 5 fixed L1 paths."""
    out = []
    for j in range(paths):
        env = L.make_env(1, seed, 10_000 + j, "signal")
        s, done = env.reset(), False
        while not done:
            a = agent.select_action(s, noise=False)
            s2, _, done, info = env.step(a)
            if info["regime"] > 0:
                out.append(a[info["regime"] - 1] - 0.25)
            s = s2
    return float(np.mean(out))


def run(job):
    c, seed = job
    torch.set_num_threads(1)
    agent = build_ppo_agent(lv.N, lv.F, L.config(seed), state="holdings")
    rows = [dict(c=c, seed=seed, step=0, excess=opportunity_excess(agent, seed))]
    t, episode = 0, 0
    while t < STEPS:
        env = L.make_env(1, seed, episode, "signal")
        s, done = env.reset(), False
        while not done and t < STEPS:
            a, logp = agent.sample_action(s)
            s2, _, done, info = env.step(a)
            k = info["regime"]
            agent.record(s, a, logp, c * (a[k - 1] - 0.25) if k > 0 else 0.0, s2, end=done)
            t, s = t + 1, s2
            if agent.ready():
                m = agent.update()["metrics"]
                if t % PROBE_EVERY == 0:
                    rows.append(dict(c=c, seed=seed, step=t, excess=opportunity_excess(agent, seed),
                                     kappa=m["kappa"], clip_fraction=m["clip_fraction"],
                                     actor_grad_norm=m["actor_grad_norm"],
                                     actor_grad_clipped=m["actor_grad_clipped"]))
        episode += 1
    return rows


def main(workers=2):
    jobs = [(c, s) for c in SCALES for s in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for out in pool.map(run, jobs) for r in out]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "known_answer.csv", index=False)
    print(d.pivot_table(index="step", columns="c", values="excess", aggfunc="mean").round(4).to_string())


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(OUT / "known_answer.csv")
    colors = {0.0: "#666666", 0.62: "#f2a600", 10.0: "#257de0"}
    labels = {0.0: "no reward (c = 0)", 0.62: "L1-sized signal (c = .62)", 10.0: "16x signal (c = 10)"}
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, f in d.groupby("c"):
        m = f.groupby("step").excess.agg(["mean", "min", "max"])
        ax.plot(m.index, m["mean"], color=colors[c], lw=2, label=labels[c])
        ax.fill_between(m.index, m["min"], m["max"], color=colors[c], alpha=.15, lw=0)
    ax.axhline(.15, color="#333333", ls=":", lw=1)
    ax.text(300, .152, "for scale: signal-response gate R = .15", fontsize=8, va="bottom", color="#333333")
    ax.set_xlabel("training interactions")
    ax.set_ylabel("extra mean weight on opportunity asset")
    ax.set_title("PPO on a noise-free known-answer task (EXP-010 settings)", fontsize=10, fontweight="bold",
                 loc="left")
    ax.grid(color="#e8edf2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.text(.99, .01, "Lines: mean of seeds 0-2; bands: seed range", fontsize=7, color="#666666", ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "known_answer.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
