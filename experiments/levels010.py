"""EXP-010 progressive generated benchmark for Dirichlet PPO. Generated data only.

Reuses the verified EXP-009 suite unchanged: Levels 1-3 (experiments.levels009) and the
EXP-009B self-financing Level 4 variant L4SF (experiments.levels009b). Same training paths
(seed 1000 * seed + episode, 1000-step episodes), evaluation paths, benchmarks, reference
policies, summary metrics and gates. Signal and indicator-ablated controls; the control still
carries regime information through returns.

Each run trains continuously to 20,000 interactions. The 5,000-interaction checkpoint is the
policy after the tenth update of the same run (no duplicated runs). The episode end at 1000
steps is a time limit: PPO bootstraps there (scripts.PPO), as TD3 and SAC store terminal=False.

Evaluation: deterministic Dirichlet mean and one draw per close from a generator seeded
7,000,000 + 1000 seed + path (the EXP-009 streams), for the untrained, 5,000 and 20,000 actors.

  python -m experiments.levels010 run [workers<=2]
  python -m experiments.levels010 collect
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments import levels009 as lv
from experiments import levels009b as l4sf
from scripts.PPO import PPOConfig, build_ppo_agent

ROOT = Path("../CM52074-EXP010/levels")
OUT = Path("experiments/results/EXP-010")
STEPS, SCREEN = 20_000, 5_000
LEVELS = (1, 2, 3, "L4SF")


def config(seed):
    return PPOConfig(seed=seed)


def level_of(k):
    return l4sf.LEVEL if k == "L4SF" else lv.LEVELS[k]


def make_env(k, seed, episode, task):
    if k == "L4SF":
        return l4sf.broker(l4sf.generate(1000 * seed + episode, lv.EPISODE, task))
    level = lv.LEVELS[k]
    return lv.make_broker(level, lv.generate(level, 1000 * seed + episode, lv.EPISODE, task))


def evaluate(act, k, task):
    if k == "L4SF":
        return l4sf.evaluate(act, task)
    return lv.evaluate(act, lv.LEVELS[k], task)


def policy(agent, stochastic, seed):
    """The EXP-009 evaluation streams (levels009.agent_policy, Dirichlet branch)."""
    if not stochastic:
        return lambda state, j=None: agent.select_action(state, noise=False)
    gens = {}

    def act(state, j=0):
        g = gens.setdefault(j, torch.Generator().manual_seed(7_000_000 + 1000 * seed + j))
        return agent.select_action(state, noise=True, generator=g)
    return act


def folder(k, task, seed):
    name = k if k == "L4SF" else f"L{k}"
    return ROOT / f"ppo-{name}-{task}-{seed}-{STEPS}"


def train(job):
    k, task, seed = job
    torch.set_num_threads(1)
    out = folder(k, task, seed)
    if (out / "completed.json").exists():
        return
    out.mkdir(parents=True, exist_ok=False)
    agent = build_ppo_agent(lv.N, lv.F, config(seed), state="holdings")
    (out / "run.json").write_text(json.dumps(dict(level=str(k), task=task, seed=seed, steps=STEPS,
                                                  config=asdict(agent.config), architecture=agent.architecture),
                                             default=str, indent=2))
    snapshots = {0: lv.actor_state(agent)}
    torch.save(dict(actor=snapshots[0]), out / "untrained.pt")
    start, steps, episode, log, pending, updates = perf_counter(), 0, 0, [], [], []
    while steps < STEPS:
        env = make_env(k, seed, episode, task)
        state, done = env.reset(), False
        while not done and steps < STEPS:
            action, logp = agent.sample_action(state)
            nxt, reward, done, info = env.step(action)
            agent.record(state, action, logp, reward, nxt, end=done)
            steps += 1
            pending.append(dict(step=steps, episode=episode, reward=reward, turnover=info["turnover"],
                                regime=info["regime"], target_max=float(np.max(action)), cash=info["cash"],
                                log_prob=logp, **{f"w{i}": float(action[i]) for i in range(lv.N)}))
            state = nxt
            if agent.ready():
                result = agent.update()
                for row, a, r, v in zip(pending, result["advantages"], result["returns"], result["values"]):
                    row.update(advantage=float(a), value_target=float(r), value=float(v))
                log += pending
                pending = []
                updates.append(dict(step=steps, **result["metrics"]))
                if steps in (SCREEN, STEPS):
                    snapshots[steps] = lv.actor_state(agent)
                    torch.save(dict(actor=snapshots[steps]), out / f"actor-{steps}.pt")
        episode += 1
    if set(snapshots) != {0, SCREEN, STEPS} or pending:
        raise RuntimeError("expected snapshots at 0, 5000 and 20000 and no partial rollout")
    torch.save(agent.state_dict(full=True), out / "networks.pt")
    pd.DataFrame(log).to_csv(out / "steps.csv.gz", index=False)
    pd.DataFrame(updates).to_csv(out / "updates.csv", index=False)
    seconds = perf_counter() - start
    rows = []
    for budget, label in ((SCREEN, "trained"), (STEPS, "trained"), (0, "untrained")):
        agent.actor.load_state_dict(snapshots[budget])
        for mode in ("deterministic", "stochastic"):
            act = policy(agent, mode == "stochastic", seed)
            for r in evaluate(act, k, task):
                for b in ((SCREEN, STEPS) if budget == 0 else (budget,)):
                    rows.append(dict(policy=label, mode=mode, budget=b, **r))
    pd.DataFrame(rows).assign(algorithm="ppo", level=str(k), task=task, seed=seed).to_csv(
        out / "evaluation.csv", index=False)
    (out / "completed.json").write_text(json.dumps(dict(steps=steps, episodes=episode, seconds=seconds,
                                                        evaluation_seconds=perf_counter() - start - seconds,
                                                        updates=agent.update_counts())))
    print(out, round(perf_counter() - start), flush=True)


def jobs():
    return [(k, task, s) for k in LEVELS for task in lv.TASKS for s in lv.SEEDS]


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("*/evaluation.csv"))], ignore_index=True)
    df.to_csv(OUT / "levels_evaluation.csv", index=False)
    up = []
    for p in sorted(ROOT.glob("*/updates.csv")):
        _, name, task, seed, _ = p.parent.name.split("-")
        up.append(pd.read_csv(p).assign(level=name, task=task, seed=int(seed)))
    pd.concat(up, ignore_index=True).to_csv(OUT / "levels_updates.csv", index=False)
    return df


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "run":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        if workers > 2:
            raise SystemExit("at most two concurrent training workers")
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train, jobs()))
        collect()
    elif command == "collect":
        collect()
