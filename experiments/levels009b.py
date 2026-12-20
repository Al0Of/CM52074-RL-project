"""EXP-009B generated-market extension: L4SF, a self-financing variant of Level 4.

L4SF keeps the EXP-008B / EXP-009 Level 4 market unchanged (experiments.synth008b.generate:
the opportunity process, volatility, indicator noise .3, training and evaluation path seeds).
It also keeps the one-step queue, the 1% quoted spread, 2 bp commission and the 2% trade
threshold. Only the affordability mechanism changes. Level 4's broker applies targets to
pre-cost wealth and lets cash go negative; L4SF uses the validated self-financing generated
broker of Levels 1-3 (experiments.levels009.Broker), which scales buys down so that cash
never falls below zero. The original Level 4 is unchanged and its results stand.

The fixed benchmarks are recomputed under the corrected rules:
- equal rebalancing;
- genuine buy-and-hold (equal weights bought once, then broker-enforced hold mode);
- seeded random Dirichlet(1) allocation;
- the EXP-008B reference rule (synth008b.reference).

In the indicator-ablated control the indicator comes from an independent regime path.
Returns still carry regime information, so the control is not information-free.

  python -m experiments.levels009b verify
  python -m experiments.levels009b run [workers<=3]
  python -m experiments.levels009b collect
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments import levels009 as lv
from experiments import synth008b as s8

ROOT = Path("../CM52074-EXP009B/levels")
OUT = Path("experiments/results/EXP-009B")
STEPS = 20_000
LEVEL = lv.Level("L4SF", 1, s8.SPREAD, s8.FEE, s8.MARGIN, s8.BOOST, s8.NOISE, s8.ON, s8.OFF, 10_000)


def generate(seed, length, task):
    return s8.generate(seed, length, task)


def broker(path, hold=False):
    return lv.Broker(path, LEVEL, hold)


def policies():
    return dict(equal_rebalance=lv.equal(LEVEL), buy_hold=lv.equal(LEVEL), random=lv.random_policy(LEVEL),
                reference=lambda state, j=None: s8.reference(state))


def evaluate(act, task, hold=False):
    rows = []
    for j in range(lv.EVAL_PATHS):
        env = broker(generate(LEVEL.eval_base + j, lv.EVAL_LENGTH, task), hold=hold)
        state, done, trace = env.reset(), False, []
        while not done:
            action = act(state, j)
            state, _, done, info = env.step(action)
            trace.append(dict(info, target=action))
        rows.append(lv.summarise(trace, j))
    return rows


def benchmarks():
    rows = []
    for task in lv.TASKS:
        for name, act in policies().items():
            rows += [dict(level="L4SF", task=task, policy=name, **r)
                     for r in evaluate(act, task, hold=name == "buy_hold")]
    return pd.DataFrame(rows)


def verify():
    """Pre-training checks of the corrected broker on the unchanged Level 4 market."""
    path = generate(10_000, lv.EVAL_LENGTH, "signal")
    old = lv.generate(lv.LEVELS[4], 10_000, lv.EVAL_LENGTH, "signal")
    assert all(np.array_equal(path[k], old[k]) for k in path)          # same market as Level 4
    # Same execution as the Level 4 broker whenever cash stays non-negative: hold an affordable portfolio.
    a, b = broker(path), s8.Broker(path)
    a.reset(), b.reset()
    for t in range(40):
        target = np.full(lv.N, .2, dtype=np.float32) if t % 7 else np.eye(lv.N, dtype=np.float32)[t % lv.N] * .5
        ra, rb = a.step(target), b.step(target)
        assert np.isclose(ra[1], rb[1], atol=1e-12) and np.allclose(ra[0][2], rb[0][2], atol=1e-12)
    # Fully invested trades: the old broker goes negative, the corrected one never does.
    rows = benchmarks()
    assert (rows.min_cash >= -1e-12).all()
    hold = rows[rows.policy == "buy_hold"]
    trace = []
    env = broker(generate(10_000, lv.EVAL_LENGTH, "signal"), hold=True)
    s, done = env.reset(), False
    while not done:
        s, _, done, info = env.step(lv.equal(LEVEL)(s))
        trace.append(info["turnover"])
    assert trace[0] == 0 and trace[1] > .9 and not any(trace[2:])     # one delayed purchase, then no trades
    sig = rows[rows.task == "signal"].groupby("policy").log_wealth.mean()
    assert sig["reference"] > sig[["equal_rebalance", "buy_hold", "random"]].max()
    rows.to_csv(OUT / "l4sf_benchmarks.csv", index=False)
    cols = ["log_wealth", "turnover", "opportunity_weight", "response", "calm_turnover", "min_cash"]
    print(rows.groupby(["task", "policy"])[cols].mean().round(4).to_string())
    print("Verified: unchanged Level 4 market, identical execution when affordable, non-negative cash, "
          "genuine buy-and-hold, reference above static benchmarks on the signal task")


def train(job):
    """levels009.train with the L4SF market and broker. Matched seeds and budget for both algorithms."""
    algorithm, task, seed = job
    torch.set_num_threads(1)
    out = ROOT / f"{algorithm}-L4SF-{task}-{seed}-{STEPS}"
    if (out / "completed.json").exists():
        return
    out.mkdir(parents=True, exist_ok=False)
    agent = lv.make_agent(algorithm, seed)
    untrained = lv.actor_state(agent)
    torch.save(dict(actor=untrained), out / "untrained.pt")
    start, steps, episode, log = perf_counter(), 0, 0, []
    while steps < STEPS:
        env = broker(generate(1000 * seed + episode, lv.EPISODE, task))
        state, done = env.reset(), False
        while not done and steps < STEPS:
            action = agent.select_action(state, noise=True)
            nxt, reward, done, info = env.step(action)
            agent.store(state, action, reward, nxt, terminal=False)
            metrics = agent.update() or {}
            steps += 1
            log.append(dict(step=steps, episode=episode, reward=reward, turnover=info["turnover"],
                            regime=info["regime"], target_max=float(np.max(action)), cash=info["cash"],
                            **{m: v for m, v in metrics.items() if isinstance(v, (int, float))}))
            state = nxt
        episode += 1
    torch.save(dict(actor=lv.actor_state(agent)), out / "actor.pt")
    if algorithm == "sac":
        torch.save(agent.state_dict(full=False), out / "networks.pt")
    else:
        torch.save(dict(critics=agent.critics.state_dict()), out / "critics.pt")
    pd.DataFrame(log).to_csv(out / "steps.csv.gz", index=False)
    trained = lv.actor_state(agent)
    rows = []
    for label, weights in (("trained", trained), ("untrained", untrained)):
        agent.actor.load_state_dict(weights)
        for mode in ("deterministic", "stochastic"):
            act = lv.agent_policy(agent, algorithm, mode == "stochastic", seed)
            rows += [dict(policy=label, mode=mode, **r) for r in evaluate(act, task)]
    pd.DataFrame(rows).assign(algorithm=algorithm, level="L4SF", task=task, seed=seed,
                              budget=STEPS).to_csv(out / "evaluation.csv", index=False)
    (out / "completed.json").write_text(json.dumps(dict(steps=steps, seconds=perf_counter() - start)))
    print(out, round(perf_counter() - start), flush=True)


def jobs():
    return [(a, task, s) for a in lv.ALGORITHMS for task in lv.TASKS for s in lv.SEEDS]


def collect():
    df = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("*/evaluation.csv"))], ignore_index=True)
    df.to_csv(OUT / "l4sf_evaluation.csv", index=False)
    rows = []
    for p in sorted(ROOT.glob("*/steps.csv.gz")):
        algorithm, _, task, seed, budget = p.parent.name.split("-")
        s = pd.read_csv(p)
        tail = s[s.step > s.step.max() - 1000]
        row = dict(algorithm=algorithm, level="L4SF", task=task, seed=int(seed), budget=int(budget),
                   train_turnover=s.turnover.sum(), saturation=(s.target_max >= .99).mean(),
                   reward_first=s.reward[s.step <= 1000].mean(), reward_last=tail.reward.mean(),
                   min_cash=s.cash.min(), seconds=json.loads((p.parent / "completed.json").read_text())["seconds"])
        for m in ("temperature", "kappa", "entropy", "sample_l1", "actor_entropy_term", "actor_q_term",
                  "critic_loss", "mean_max"):
            if m in s:
                row[f"{m}_last"] = tail[m].mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "l4sf_training.csv", index=False)
    return df


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    command = sys.argv[1]
    if command == "verify":
        verify()
    elif command == "run":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        if workers > 3:
            raise SystemExit("at most three concurrent workers")
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train, jobs()))
        collect()
    elif command == "collect":
        collect()
