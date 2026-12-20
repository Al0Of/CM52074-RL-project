"""EXP-010B: bounded PPO follow-up on initial Dirichlet concentration and the gradient-norm limit.

Four configurations of the unchanged EXP-010 PPO (scripts/PPO.py), everything else as EXP-010:

  A  kappa_init 399 (the EXP-010 value, "400"), gradient limit .5   (EXP-010 itself)
  B  kappa_init 40,                             gradient limit .5
  C  kappa_init 399,                            gradient limit 5
  D  kappa_init 40,                             gradient limit 5

kappa is the Dirichlet total concentration (alpha = kappa * mean). Stage 1 is Level 1 (signal and
indicator-ablated control, seeds 0-2, 20,000 interactions). Stage 2 (Levels 2 and 3) runs only
for configurations that learn Level 1 under the EXP-009 gates. A is rerun with the same
instrumentation and must reproduce the EXP-010 Level 1 runs exactly.

The instrumentation reads the agent before and after each update and wraps the actor optimiser's
step. It draws no random numbers and changes no state.

  python -m experiments.exp010b run 1 [workers]     Level 1, four configurations
  python -m experiments.exp010b run 2 [workers]     Levels 2 and 3 for configurations that learned L1
  python -m experiments.exp010b reuse               check A against EXP-010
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
from experiments import levels010 as L
from scripts.PPO import PPOConfig, build_ppo_agent

ROOT = Path("../CM52074-EXP010B/levels")
OUT = Path("experiments/results/EXP-010B")
EXP10 = Path("../CM52074-EXP010/levels")
STEPS, SCREEN, CURVE_EVERY = 20_000, 5_000, 2_500
CONFIGS = {"A": (None, 0.5), "B": (40.0, 0.5), "C": (None, 5.0), "D": (40.0, 5.0)}   # None: 399, as EXP-010
SEEDS, TASKS = (0, 1, 2), ("signal", "nosignal")


def config(name, seed):
    kappa, limit = CONFIGS[name]
    return PPOConfig(seed=seed, kappa_init=kappa, max_grad_norm=limit)


def folder(name, k, task, seed):
    return ROOT / f"ppo{name}-L{k}-{task}-{seed}-{STEPS}"


def flat(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()]).clone()


class StepMeter:
    """Wraps the actor optimiser's step: records the clipped gradient norm it receives and the
    norm of the parameter change it makes (all parameters, and the kappa parameter alone)."""

    def __init__(self, agent):
        self.agent, self.rows = agent, []
        self.params = list(agent.actor.parameters())
        self.kappa = agent.actor.kappa_raw
        opt = agent.actor_optimizer
        self.inner = opt.step
        opt.step = self.step

    def step(self, *args, **kwargs):
        grads = [p.grad.detach().reshape(-1) for p in self.params if p.grad is not None]
        clipped = float(torch.cat(grads).norm())
        before, k0 = [p.detach().clone() for p in self.params], float(self.kappa.detach())
        out = self.inner(*args, **kwargs)
        with torch.no_grad():
            norm = float(torch.sqrt(sum(((p - b) ** 2).sum() for p, b in zip(self.params, before))))
        self.rows.append(dict(clipped_grad_norm=clipped, param_update_norm=norm,
                              kappa_param_update=abs(float(self.kappa.detach()) - k0)))
        return out


def executing_regime(rows, delay):
    """Regime of the return each target earns (L1: same step; queue: next step, same episode)."""
    reg = np.array([r["regime"] for r in rows], float)
    if delay == 0:
        return reg
    ep = np.array([r["episode"] for r in rows])
    out = np.full(len(rows), np.nan)
    same = ep[1:] == ep[:-1]
    out[:-1][same] = reg[1:][same]
    return out


def rollout_diagnostics(agent, rows, before_alpha, after_alpha, advantages, delay, meter_rows):
    actions = torch.tensor(np.stack(agent_actions(rows)), dtype=torch.float32)
    m0 = before_alpha / before_alpha.sum(-1, keepdim=True)
    m1 = after_alpha / after_alpha.sum(-1, keepdim=True)
    kappa0 = before_alpha.sum(-1)
    dev = (actions - m0).numpy()
    reg = executing_regime(rows, delay)
    opp = np.nan_to_num(reg, nan=0) > 0
    k = np.nan_to_num(reg, nan=1).astype(int) - 1
    idx = np.arange(len(rows))
    adv = np.asarray(advantages, float)
    dev_k = dev[idx, k]
    excess = actions.numpy()[idx, k] - 0.25
    dm = (m1 - m0).numpy()

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 10 and np.std(x) > 0 and np.std(y) > 0 else np.nan

    analytic = (m0 * (1 - m0) / (kappa0[:, None] + 1)).mean().item()
    return dict(
        sampled_sd=float(np.sqrt((dev ** 2).mean())), analytic_sd=float(np.sqrt(analytic)),
        sampled_half_l1=float(0.5 * np.abs(dev).sum(1).mean()),
        mean_change_half_l1=float(0.5 * np.abs(dm).sum(1).mean()),
        opportunity_mean_change=float(dm[idx, k][opp].mean()) if opp.any() else np.nan,
        opportunity_mean_weight_after=float(m1.numpy()[idx, k][opp].mean()) if opp.any() else np.nan,
        advantage_deviation_corr=corr(adv[opp], dev_k[opp]),
        advantage_excess_corr=corr(adv[opp], excess[opp]),
        clipped_grad_norm=float(np.mean([r["clipped_grad_norm"] for r in meter_rows])),
        param_update_norm_mean=float(np.mean([r["param_update_norm"] for r in meter_rows])),
        param_update_norm_sum=float(np.sum([r["param_update_norm"] for r in meter_rows])),
        kappa_param_update_sum=float(np.sum([r["kappa_param_update"] for r in meter_rows])))


def agent_actions(rows):
    return [np.array([r[f"w{i}"] for i in range(lv.N)], np.float32) for r in rows]


def curve_point(agent, k, task, seed, step):
    rows = L.evaluate(L.policy(agent, False, seed), k, task)
    d = pd.DataFrame(rows).mean(numeric_only=True)
    return dict(step=step, log_wealth=d.log_wealth, response=d.response,
                opportunity_weight=d.opportunity_weight, turnover=d.turnover)


def train(job, steps=STEPS, out=None, evaluate=True):
    name, k, task, seed = job
    torch.set_num_threads(1)
    out = out or folder(name, k, task, seed)
    if (out / "completed.json").exists():
        return
    out.mkdir(parents=True, exist_ok=False)
    delay = 0 if k == 1 else 1
    agent = build_ppo_agent(lv.N, lv.F, config(name, seed), state="holdings")
    meter = StepMeter(agent)
    (out / "run.json").write_text(json.dumps(dict(config=name, level=k, task=task, seed=seed, steps=steps,
                                                  ppo=asdict(agent.config),
                                                  kappa_init=float(agent.actor.kappa().detach()),
                                                  architecture=agent.architecture), default=str, indent=2))
    snapshots = {0: lv.actor_state(agent)}
    curve = [curve_point(agent, k, task, seed, 0)] if evaluate else []
    start, t, episode, log, pending, updates = perf_counter(), 0, 0, [], [], []
    while t < steps:
        env = L.make_env(k, seed, episode, task)
        state, done = env.reset(), False
        while not done and t < steps:
            action, logp = agent.sample_action(state)
            nxt, reward, done, info = env.step(action)
            agent.record(state, action, logp, reward, nxt, end=done)
            t += 1
            pending.append(dict(step=t, episode=episode, reward=reward, turnover=info["turnover"],
                                regime=info["regime"], target_max=float(np.max(action)), cash=info["cash"],
                                log_prob=logp, **{f"w{i}": float(action[i]) for i in range(lv.N)}))
            state = nxt
            if agent.ready():
                with torch.no_grad():
                    states = agent.batch(agent.rollout.states)
                    before = agent.actor(states)
                theta0 = flat(agent.actor)
                meter.rows = []
                result = agent.update()
                with torch.no_grad():
                    after = agent.actor(states)
                diag = rollout_diagnostics(agent, pending, before, after, result["advantages"], delay, meter.rows)
                diag["actor_displacement"] = float((flat(agent.actor) - theta0).norm())
                for row, a, r, v in zip(pending, result["advantages"], result["returns"], result["values"]):
                    row.update(advantage=float(a), value_target=float(r), value=float(v))
                log += pending
                pending = []
                updates.append(dict(step=t, **result["metrics"], **diag))
                if t in (SCREEN, steps):
                    snapshots[t] = lv.actor_state(agent)
                    torch.save(dict(actor=snapshots[t]), out / f"actor-{t}.pt")
                if evaluate and t % CURVE_EVERY == 0:
                    curve.append(curve_point(agent, k, task, seed, t))
        episode += 1
    torch.save(agent.state_dict(full=True), out / "networks.pt")
    torch.save(dict(actor=snapshots[0]), out / "untrained.pt")
    pd.DataFrame(log).to_csv(out / "steps.csv.gz", index=False)
    pd.DataFrame(updates).to_csv(out / "updates.csv", index=False)
    seconds = perf_counter() - start
    if evaluate:
        pd.DataFrame(curve).assign(config=name, level=k, task=task, seed=seed).to_csv(out / "curve.csv", index=False)
        rows = []
        for budget, label in ((SCREEN, "trained"), (steps, "trained"), (0, "untrained")):
            agent.actor.load_state_dict(snapshots[budget])
            for mode in ("deterministic", "stochastic"):
                for r in L.evaluate(L.policy(agent, mode == "stochastic", seed), k, task):
                    for b in ((SCREEN, steps) if budget == 0 else (budget,)):
                        rows.append(dict(policy=label, mode=mode, budget=b, **r))
        pd.DataFrame(rows).assign(algorithm=f"ppo-{name}", config=name, level=str(k), task=task, seed=seed).to_csv(
            out / "evaluation.csv", index=False)
    (out / "completed.json").write_text(json.dumps(dict(steps=t, episodes=episode, seconds=seconds,
                                                        updates=agent.update_counts())))
    return agent


def stage_jobs(stage):
    if stage == 1:
        return [(n, 1, task, s) for n in CONFIGS for task in TASKS for s in SEEDS]
    learned = pd.read_csv(OUT / "l1_learns.csv")
    names = list(learned[learned.learns].config)
    return [(n, k, task, s) for n in names for k in (2, 3) for task in TASKS for s in SEEDS]


def reuse():
    """A must reproduce the EXP-010 Level 1 runs exactly (training log and evaluation)."""
    rows = []
    for task in TASKS:
        for s in SEEDS:
            new, old = folder("A", 1, task, s), EXP10 / f"ppo-L1-{task}-{s}-20000"
            a, b = pd.read_csv(new / "steps.csv.gz"), pd.read_csv(old / "steps.csv.gz")
            ea = pd.read_csv(new / "evaluation.csv").drop(columns=["algorithm", "config"])
            eb = pd.read_csv(old / "evaluation.csv").drop(columns=["algorithm"])
            ea, eb = ea[sorted(ea.columns)], eb[sorted(eb.columns)]
            rows.append(dict(task=task, seed=s, steps_identical=bool(a.equals(b[a.columns])),
                             evaluation_identical=bool(ea.reset_index(drop=True).equals(eb.reset_index(drop=True))),
                             actor_identical=all(torch.equal(x, y) for x, y in zip(
                                 torch.load(new / "actor-20000.pt")["actor"].values(),
                                 torch.load(old / "actor-20000.pt")["actor"].values()))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "reuse_A.csv", index=False)
    print(d.to_string())
    if not d[["steps_identical", "evaluation_identical", "actor_identical"]].all().all():
        raise SystemExit("A does not reproduce EXP-010")


def main(argv):
    if argv[0] == "run":
        stage, workers = int(argv[1]), min(2, int(argv[2]) if len(argv) > 2 else 2)
        jobs = stage_jobs(stage)
        ROOT.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(workers) as pool:
            for job, _ in zip(jobs, pool.map(train, jobs)):
                print(folder(*job), flush=True)
    elif argv[0] == "reuse":
        reuse()


if __name__ == "__main__":
    main(sys.argv[1:])
