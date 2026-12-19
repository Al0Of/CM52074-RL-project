"""EXP-008B controlled generated portfolio task. Synthetic data only.

Four risky assets and cash. A hidden regime is either calm (all assets share the same small
drift, so holding is preferable to paying for trades) or an opportunity in one asset (its
drift is high long enough to repay a reallocation). Feature 0 of each asset is a noisy
indicator of the current regime. In the no-signal control the indicator comes from an
independent regime path, so it carries no information about returns.

The broker mirrors the EXP-008 execution rules in simplified form: the submitted target is
queued and executed at the next close (first affecting the second reward), a 1% quoted
spread (half paid per traded notional) plus 2 bp commission, a 2% per-asset threshold for
nonzero targets, targets applied to pre-cost wealth, and self-financing from cash. Rewards
are log wealth changes divided by the EXP-008 training scale and clipped to +/-2, so the
EXP-008 coefficient keeps its meaning of 50 bp per full one-way switch.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from scripts.TD3 import AgentConfig, build_agent

SCALE = .01570270184966107
COEF = .005/SCALE
CONFIGS = dict(A=(0., 0.), B=(COEF, 0.), C=(.01*COEF, 0.), D=(.1*COEF, 0.), E=(0., COEF), F=(COEF, COEF))
TASKS = ("signal", "nosignal")
SEEDS = (0, 1, 2)
N, F, W = 4, 5, 7
STEPS, EPISODE = 5000, 1000          # five training episodes of 1000 closes
EVAL_PATHS, EVAL_LENGTH = 10, 500    # independent generated evaluation paths
SPREAD, FEE, MARGIN = .01, .0002, .02
SIGMA, CALM, BOOST = .012, .0002, .004
ON, OFF = 1/30, 1/25                 # calm -> opportunity, opportunity -> calm, per close
NOISE = .3                           # indicator noise SD (set from fixed-policy calibration only)
ROOT = Path("../CM52074-EXP008B/synthetic")
OUT = Path("experiments/results/EXP-008B")


def regimes(rng, length):
    z = np.zeros(length, dtype=int)  # 0 calm, k>0 opportunity in asset k-1
    for t in range(1, length):
        if z[t-1] == 0:
            z[t] = 1+rng.integers(N) if rng.random() < ON else 0
        else:
            z[t] = 0 if rng.random() < OFF else z[t-1]
    return z


def generate(seed, length, task):
    """Returns, true regimes and features for closes 0..length+W-1 (the first W-1 are warm-up)."""
    rng = np.random.default_rng(seed)
    total = length+W
    z = regimes(rng, total)
    drift = np.full((total, N), CALM)
    on = z > 0
    drift[on, z[on]-1] += BOOST
    returns = drift+SIGMA*rng.standard_normal((total, N))
    shown = z if task == "signal" else regimes(rng, total)
    indicator = np.zeros((total, N))
    indicator[shown > 0, shown[shown > 0]-1] = 1.
    x = rng.standard_normal((total, N, F))
    x[..., 0] = indicator+NOISE*rng.standard_normal((total, N))
    x[..., 1] = returns/SIGMA
    return dict(returns=returns, regime=z, features=x.astype(np.float32))


class Broker:
    """One-step queue. state = (pending target, window (W, N*F), pre-decision risky weights)."""
    def __init__(self, path):
        self.path = path
        self.length = len(path["returns"])-W

    def window(self):
        return self.path["features"][self.t:self.t+W].reshape(W, N*F)

    def reset(self):
        self.t = 0
        self.value = 1.
        self.held = np.zeros(N)            # account value in each risky asset
        self.cash = 1.
        self.pending = np.zeros(N, dtype=np.float32)
        return self.state()

    def weights(self):
        return self.held/self.value

    def state(self):
        return (self.pending.copy(), self.window(), self.weights().astype(np.float32))

    def step(self, action):
        before = self.value
        current = self.weights()
        target = self.pending.astype(np.float64)
        delta = target-current
        trade = ~((np.abs(delta) < MARGIN) & (target != 0))
        delta = np.where(trade, delta, 0.)
        notional = np.abs(delta)*before
        cost = (SPREAD/2+FEE)*notional.sum()
        self.held = self.held+delta*before
        self.cash = self.cash-(delta*before).sum()-cost
        executed = self.held/before
        r = self.path["returns"][self.t+W]   # return over the holding period after execution
        self.held = self.held*(1+r)
        self.value = self.cash+self.held.sum()
        self.pending = np.asarray(action, dtype=np.float32).copy()
        log = np.log(self.value/before)
        info = dict(log=log, cost=cost/before, turnover=notional.sum()/before,
                    executed=executed, regime=int(self.path["regime"][self.t+W]))
        self.t += 1
        return self.state(), float(np.clip(log/SCALE, -2, 2)), self.t >= self.length, info


# -- policies ----------------------------------------------------------------
def equal_rebalance(state):
    return np.full(N, 1/N, dtype=np.float32)


def hold(state):
    """No new trade under the one-step queue: re-submit an order still in flight, otherwise
    submit the actual pre-decision weights. From all cash with no order, buy equal weights."""
    p, w = state[0], state[2]
    if w.sum() < 1e-6:
        return p if p.any() else np.full(N, 1/N, dtype=np.float32)
    if np.abs(p-w).max() >= MARGIN:
        return p
    return (w/w.sum()).astype(np.float32)


def buy_hold(asset=None):
    if asset is None:
        return hold
    return lambda state: np.eye(N, dtype=np.float32)[asset]


def reference(state):
    """Known feasible rule: concentrate when the last three indicators agree, else hold."""
    signal = state[1].reshape(W, N, F)[-3:, :, 0].mean(0)
    if signal.max() > .5:
        return np.eye(N, dtype=np.float32)[signal.argmax()]
    return hold(state)


def actor_policy(agent):
    return lambda state: agent.select_action(state, False)


def evaluate(act, task):
    rows = []
    for j in range(EVAL_PATHS):
        env = Broker(generate(10_000+j, EVAL_LENGTH, task))
        state, done, trace = env.reset(), False, []
        while not done:
            action = act(state)
            state, _, done, info = env.step(action)
            trace.append(dict(info, target=action))
        rows.append(summarise(trace, j))
    return rows


def summarise(trace, path):
    z = np.array([t["regime"] for t in trace])
    w = np.stack([t["executed"] for t in trace])
    a = np.stack([t["target"] for t in trace])
    turnover = np.array([t["turnover"] for t in trace])
    since = np.zeros(len(z), dtype=int)   # closes since the last regime change
    for t in range(1, len(z)):
        since[t] = 0 if z[t] != z[t-1] else since[t-1]+1
    opp = (z > 0) & (since >= 2)          # allow the one-step queue to act
    calm = (z == 0) & (since >= 5)
    onset = since < 5
    invested = w.sum(1) > 1e-9
    hhi = np.where(invested, (w*w).sum(1)/np.maximum(w.sum(1), 1e-12)**2, np.nan)
    opp_weight = w[opp, z[opp]-1].mean() if opp.any() else np.nan
    return dict(path=path, log_wealth=sum(t["log"] for t in trace), cost=sum(t["cost"] for t in trace),
                turnover=turnover.sum(), calm_turnover=turnover[calm].sum(),
                onset_turnover=turnover[onset].sum(), opportunity_weight=opp_weight,
                effective=np.nanmean(1/hhi), saturation=(a.max(1) >= .99).mean(),
                concentration=np.mean(((a*a).sum(1)-1/N)/(1-1/N)),
                submitted=.5*np.abs(np.diff(a, axis=0)).sum(1).sum())


def benchmarks():
    rows = []
    policies = dict(equal_rebalance=equal_rebalance, buy_hold=buy_hold(), reference=reference,
                    **{f"asset_{k}": buy_hold(k) for k in range(N)})
    for task in TASKS:
        for name, act in policies.items():
            rows += [dict(task=task, policy=name, **r) for r in evaluate(act, task)]
    return pd.DataFrame(rows)


# -- training ----------------------------------------------------------------
def config(c, seed):
    lt, lc = CONFIGS[c]
    return replace(AgentConfig.td3("logit", seed=seed), turnover_lambda=lt, concentration_lambda=lc)


def train(job):
    c, task, seed = job
    torch.set_num_threads(1)
    out = ROOT/f"{task}-{c}-{seed}"
    if (out/"completed.json").exists():
        return
    out.mkdir(parents=True, exist_ok=False)
    cfg = config(c, seed)
    agent = build_agent(N, F, cfg, state="holdings")
    torch.save(dict(actor=agent.actor.state_dict(), config=asdict(cfg)), out/"untrained.pt")
    start, steps, episode, log = perf_counter(), 0, 0, []
    while steps < STEPS:
        env = Broker(generate(1000*seed+episode, EPISODE, task))
        state, done = env.reset(), False
        while not done and steps < STEPS:
            action = agent.select_action(state, noise=True)
            nxt, reward, done, info = env.step(action)
            agent.store(state, action, reward, nxt, terminal=False)
            metrics = agent.update() or {}
            steps += 1
            log.append(dict(step=steps, episode=episode, reward=reward, turnover=info["turnover"],
                            regime=info["regime"], target_max=float(action.max()),
                            **{k: v for k, v in metrics.items() if v is not None}))
            state = nxt
        episode += 1
    torch.save(dict(actor=agent.actor.state_dict(), config=asdict(cfg)), out/"actor.pt")
    pd.DataFrame(log).to_csv(out/"steps.csv.gz", index=False)
    rows = [dict(policy="trained", **r) for r in evaluate(actor_policy(agent), task)]
    agent.actor.load_state_dict(torch.load(out/"untrained.pt")["actor"])
    rows += [dict(policy="untrained", **r) for r in evaluate(actor_policy(agent), task)]
    pd.DataFrame(rows).assign(config=c, task=task, seed=seed).to_csv(out/"evaluation.csv", index=False)
    (out/"completed.json").write_text(json.dumps(dict(steps=steps, seconds=perf_counter()-start)))
    print(out, round(perf_counter()-start), flush=True)


def collect():
    frames = [pd.read_csv(p) for p in sorted(ROOT.glob("*/evaluation.csv"))]
    assert len(frames) == len(CONFIGS)*len(TASKS)*len(SEEDS)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT/"synthetic_evaluation.csv", index=False)
    train_rows = []
    for p in sorted(ROOT.glob("*/steps.csv.gz")):
        task, c, seed = p.parent.name.split("-")
        s = pd.read_csv(p)
        use = s.actor_loss.notna() if "actor_loss" in s else slice(None)
        train_rows.append(dict(task=task, config=c, seed=int(seed),
                               actor_q=s.get("actor_q_loss", s.actor_loss)[use].mean(),
                               penalty=s["actor_penalty"][use].mean() if "actor_penalty" in s else 0.,
                               saturation=(s.target_max >= .99).mean(), train_turnover=s.turnover.sum()))
    pd.DataFrame(train_rows).to_csv(OUT/"synthetic_training.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["benchmarks"]:
        b = benchmarks()
        b.to_csv(OUT/"synthetic_benchmarks.csv", index=False)
        print(b.groupby(["task", "policy"]).mean(numeric_only=True).drop(columns="path").round(4).to_string())
    elif sys.argv[1] == "run":
        jobs = [(c, task, s) for task in TASKS for c in CONFIGS for s in SEEDS]
        with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
            list(pool.map(train, jobs))
        collect()
    elif sys.argv[1:] == ["collect"]:
        collect()
