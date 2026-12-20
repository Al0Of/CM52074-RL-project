"""EXP-009 progressive controlled learning benchmark. Generated data only.

Four risky assets and cash, the EXP-008B regime design: a hidden regime is calm (all assets
share a small drift) or an opportunity in one asset (higher drift). Feature 0 of each asset is
a noisy indicator of the regime at the latest close; feature 1 is the asset's return divided
by SIGMA. In each no-signal control the indicator comes from an independent regime path.

Level 1  strong signal, immediate execution, no costs, no threshold.
Level 2  Level 1 with the one-step execution queue.
Level 3  persistent identifiable opportunities, 1% quoted spread, 2 bp commission,
         2% threshold, one-step queue.
Level 4  the unchanged EXP-008B task and broker (experiments.synth008b).

Timing (all levels). The state at decision t holds features up to close t (window rows
t..t+W-1 of the generated arrays), the pending order and the actual pre-decision weights. The
return credited at step t is returns[t+W], the regime it is drawn from is regime[t+W], and the
indicator at the latest row shows regime[t+W-1] (no future information). With immediate
execution the action submitted at t is executed before returns[t+W]; with the one-step queue
it is executed at the next step, before returns[t+W+1], and the pending order executes now.

Levels 1-3 use a self-financing broker: when costs would take cash below zero, buys are
scaled down so that cash ends at zero (as the financial broker's execution.install does).
Level 4 keeps the EXP-008B broker, which applies targets to pre-cost wealth and lets cash go
negative by about the cost of a fully invested trade (documented, not changed).

  python -m experiments.levels009 verify             pre-training checks and benchmarks
  python -m experiments.levels009 run [workers]      screening runs (5000 interactions)
  python -m experiments.levels009 long [workers]     predefined longer budget, if triggered
  python -m experiments.levels009 collect
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments import synth008b as s8
from scripts.SAC import SACConfig, build_sac_agent
from scripts.TD3 import AgentConfig, build_agent

N, F, W = s8.N, s8.F, s8.W
SCALE = s8.SCALE
SIGMA, CALM = s8.SIGMA, s8.CALM
SEEDS = (0, 1, 2)
TASKS = ("signal", "nosignal")
ALGORITHMS = ("sac", "td3")
STEPS, LONG_STEPS, EPISODE = 5000, 20_000, 1000
EVAL_PATHS, EVAL_LENGTH = 10, 500
ROOT = Path("../CM52074-EXP009/levels")
OUT = Path("experiments/results/EXP-009")

# SAC settings for N = 4, fixed by experiments.calib009 before training.
SAC_N4 = dict(initial_temperature=7.27042e-3, temperature_lr=1e-3)


@dataclass(frozen=True)
class Level:
    name: str
    delay: int           # 0 immediate execution, 1 one-step queue
    spread: float
    fee: float
    margin: float
    boost: float
    noise: float
    on: float
    off: float
    eval_base: int       # evaluation path seeds eval_base + j (disjoint from training seeds)


LEVELS = {
    1: Level("L1", 0, 0., 0., 0., .010, .1, 1/30, 1/25, 21_000),
    2: Level("L2", 1, 0., 0., 0., .010, .1, 1/30, 1/25, 21_000),   # same paths as L1
    3: Level("L3", 1, s8.SPREAD, s8.FEE, s8.MARGIN, .006, .1, 1/40, 1/60, 23_000),
    4: Level("L4", 1, s8.SPREAD, s8.FEE, s8.MARGIN, s8.BOOST, s8.NOISE, s8.ON, s8.OFF, 10_000),
}


# -- generation ----------------------------------------------------------------
def regimes(rng, length, on, off):
    z = np.zeros(length, dtype=int)
    for t in range(1, length):
        if z[t - 1] == 0:
            z[t] = 1 + rng.integers(N) if rng.random() < on else 0
        else:
            z[t] = 0 if rng.random() < off else z[t - 1]
    return z


def generate(level: Level, seed, length, task):
    if level.name == "L4":
        return s8.generate(seed, length, task)
    rng = np.random.default_rng(seed)
    total = length + W
    z = regimes(rng, total, level.on, level.off)
    drift = np.full((total, N), CALM)
    drift[z > 0, z[z > 0] - 1] += level.boost
    returns = drift + SIGMA * rng.standard_normal((total, N))
    shown = z if task == "signal" else regimes(rng, total, level.on, level.off)
    indicator = np.zeros((total, N))
    indicator[shown > 0, shown[shown > 0] - 1] = 1.
    x = rng.standard_normal((total, N, F))
    x[..., 0] = indicator + level.noise * rng.standard_normal((total, N))
    x[..., 1] = returns / SIGMA
    return dict(returns=returns, regime=z, features=x.astype(np.float32))


class Broker:
    """Levels 1-3. state = (pending order (zero with immediate execution), window (W, N*F),
    actual pre-decision risky weights)."""

    def __init__(self, path, level: Level, hold=False):
        """hold=True (buy-and-hold benchmark only): after the first purchase every later target
        is ignored, so the portfolio drifts with prices and never trades again."""
        self.path, self.level, self.hold = path, level, hold
        self.length = len(path["returns"]) - W

    def window(self):
        return self.path["features"][self.t:self.t + W].reshape(W, N * F)

    def reset(self):
        self.t, self.value, self.cash, self.invested = 0, 1., 1., False
        self.held = np.zeros(N)
        self.pending = np.zeros(N, dtype=np.float32)
        return self.state()

    def weights(self):
        return self.held / self.value

    def state(self):
        return (self.pending.copy(), self.window(), self.weights().astype(np.float32))

    def execute(self, target):
        lv, before = self.level, self.value
        if self.hold and self.invested:
            return 0., 0.
        delta = target - self.weights()
        delta = np.where((np.abs(delta) < lv.margin) & (target != 0), 0., delta)
        c = lv.spread / 2 + lv.fee
        buys, sells = np.clip(delta, 0, None), np.clip(-delta, 0, None)
        cash_after = self.cash / before - buys.sum() + sells.sum() - c * (buys.sum() + sells.sum())
        if cash_after < 0 and buys.sum() > 0:   # self-financing: shrink buys until cash is zero
            f = (self.cash / before + (1 - c) * sells.sum()) / ((1 + c) * buys.sum())
            buys = buys * min(max(f, 0.), 1.)
        delta = buys - sells
        notional = np.abs(delta) * before
        cost = c * notional.sum()
        self.held = self.held + delta * before
        self.cash = self.cash - (delta * before).sum() - cost
        if self.cash < -1e-12:
            raise RuntimeError("negative cash in the self-financing broker")
        self.invested = self.invested or bool(buys.sum() > 0)
        return cost / before, notional.sum() / before

    def step(self, action):
        before = self.value
        action = np.asarray(action, dtype=np.float64)
        if self.level.delay == 0:
            cost, turnover = self.execute(action)
        else:
            cost, turnover = self.execute(self.pending.astype(np.float64))
            self.pending = action.astype(np.float32).copy()
        executed = self.held / before
        r = self.path["returns"][self.t + W]
        self.held = self.held * (1 + r)
        self.value = self.cash + self.held.sum()
        log = np.log(self.value / before)
        info = dict(log=log, cost=cost, turnover=turnover, executed=executed, cash=self.cash / self.value,
                    regime=int(self.path["regime"][self.t + W]))
        self.t += 1
        return self.state(), float(np.clip(log / SCALE, -2, 2)), self.t >= self.length, info


def make_broker(level: Level, path, hold=False):
    if level.name == "L4":   # EXP-008B buy-and-hold uses its in-flight-aware policy instead
        b = s8.Broker(path)
        original = b.step

        def step(action):   # add the cash weight to info; dynamics unchanged
            out = original(action)
            out[3]["cash"] = b.cash / b.value
            return out
        b.step = step
        return b
    return Broker(path, level, hold)


# -- fixed policies ----------------------------------------------------------------
def equal(level):
    return lambda state, j=None: np.full(N, 1 / N, dtype=np.float32)


def hold(level):
    """Submit the actual weights (immediate execution) or the EXP-008B in-flight-aware hold."""
    if level.delay == 1:
        return lambda state, j=None: s8.hold(state)

    def act(state, j=None):
        w = state[2]
        return np.full(N, 1 / N, dtype=np.float32) if w.sum() < 1e-6 else (w / w.sum()).astype(np.float32)
    return act


def buy_hold(level):
    """Equal weights bought once. Levels 1-3 enforce it in the broker (hold mode); Level 4
    keeps the EXP-008B policy, whose 2% threshold already prevents drift trades."""
    return hold(level) if level.name == "L4" else equal(level)


def random_policy(level):
    rngs = {}

    def act(state, j=0):
        rng = rngs.setdefault(j, np.random.default_rng(900_000 + j))
        return rng.dirichlet(np.ones(N)).astype(np.float32)
    return act


def reference(level):
    """Known feasible rules. Levels 1-2: concentrate on the latest indicator above .5, else
    equal weights (no costs). Levels 3-4: concentrate when the mean of the last three
    indicators exceeds .5, else hold (the EXP-008B rule)."""
    if level.name == "L4":
        return lambda state, j=None: s8.reference(state)
    base = hold(level)

    def act(state, j=None):
        x = state[1].reshape(W, N, F)[:, :, 0]
        signal = x[-1] if level.name in ("L1", "L2") else x[-3:].mean(0)
        if signal.max() > .5:
            return np.eye(N, dtype=np.float32)[signal.argmax()]
        return np.full(N, 1 / N, dtype=np.float32) if level.name in ("L1", "L2") else base(state)
    return act


# -- evaluation ----------------------------------------------------------------
def summarise(trace, path):
    row = s8.summarise(trace, path)
    z = np.array([t["regime"] for t in trace])
    w = np.stack([t["executed"] for t in trace])
    since = np.zeros(len(z), dtype=int)
    for t in range(1, len(z)):
        since[t] = 0 if z[t] != z[t - 1] else since[t - 1] + 1
    opp = (z > 0) & (since >= 2)
    calm = (z == 0) & (since >= 5)
    # Signal response: weight on an asset while it is the opportunity minus its weight in calm.
    in_opp = [w[opp & (z == k + 1), k].mean() for k in range(N) if (opp & (z == k + 1)).any()]
    in_calm = [w[calm, k].mean() for k in range(N) if (opp & (z == k + 1)).any()] if calm.any() else []
    row["response"] = float(np.mean(in_opp) - np.mean(in_calm)) if in_opp and in_calm else np.nan
    for lag in range(1, 6):   # executed weight on the new opportunity asset, lag closes after onset
        sel = (z > 0) & (since == lag - 1)
        row[f"onset_{lag}"] = float(w[sel, z[sel] - 1].mean()) if sel.any() else np.nan
    row["min_cash"] = float(min(t["cash"] for t in trace))
    return row


def evaluate(act, level: Level, task, hold=False):
    rows = []
    for j in range(EVAL_PATHS):
        env = make_broker(level, generate(level, level.eval_base + j, EVAL_LENGTH, task), hold=hold)
        state, done, trace = env.reset(), False, []
        while not done:
            action = act(state, j)
            state, _, done, info = env.step(action)
            trace.append(dict(info, target=action))
        rows.append(summarise(trace, j))
    return rows


def benchmarks():
    rows = []
    for k, level in LEVELS.items():
        policies = dict(equal_rebalance=equal(level), buy_hold=buy_hold(level), random=random_policy(level),
                        reference=reference(level))
        for task in TASKS:
            for name, act in policies.items():
                rows += [dict(level=k, task=task, policy=name, **r)
                         for r in evaluate(act, level, task, hold=name == "buy_hold")]
    return pd.DataFrame(rows)


def agent_policy(agent, algorithm, stochastic, seed):
    """Deterministic: Dirichlet mean (SAC) or clean softmax (TD3). Stochastic: one draw per
    close from a generator seeded per evaluation path (Dirichlet sample, or TD3's own
    Gaussian score noise, SD .1), independent of the training streams."""
    if not stochastic:
        return lambda state, j=None: agent.select_action(state, noise=False)
    gens = {}

    def act(state, j=0):
        g = gens.setdefault(j, torch.Generator().manual_seed(7_000_000 + 1000 * seed + j))
        if algorithm == "sac":
            return agent.select_action(state, noise=True, generator=g)
        with torch.no_grad():
            scores = agent.actor(agent.replay_buffer.state_to_tensor(state)).squeeze(0)
            scores = scores + agent.exploration_std * torch.randn(scores.shape, generator=g)
            return torch.softmax(scores, -1).numpy().astype(np.float32)
    return act


# -- training ------------------------------------------------------------------
def make_agent(algorithm, seed):
    if algorithm == "sac":
        return build_sac_agent(N, F, SACConfig(seed=seed, **SAC_N4), state="holdings")
    return build_agent(N, F, AgentConfig.td3("logit", seed=seed), state="holdings")


def actor_state(agent):
    return {k: v.clone() for k, v in agent.actor.state_dict().items()}


def train(job):
    algorithm, k, task, seed, steps_budget = job
    level = LEVELS[k]
    torch.set_num_threads(1)
    out = ROOT / f"{algorithm}-{level.name}-{task}-{seed}-{steps_budget}"
    if (out / "completed.json").exists():
        return
    out.mkdir(parents=True, exist_ok=False)
    agent = make_agent(algorithm, seed)
    untrained = actor_state(agent)
    torch.save(dict(actor=untrained), out / "untrained.pt")
    start, steps, episode, log = perf_counter(), 0, 0, []
    while steps < steps_budget:
        env = make_broker(level, generate(level, 1000 * seed + episode, EPISODE, task))
        state, done = env.reset(), False
        while not done and steps < steps_budget:
            action = agent.select_action(state, noise=True)
            nxt, reward, done, info = env.step(action)
            agent.store(state, action, reward, nxt, terminal=False)
            metrics = agent.update() or {}
            steps += 1
            log.append(dict(step=steps, episode=episode, reward=reward, turnover=info["turnover"],
                            regime=info["regime"], target_max=float(np.max(action)),
                            **{m: v for m, v in metrics.items() if isinstance(v, (int, float))}))
            state = nxt
        episode += 1
    torch.save(dict(actor=actor_state(agent)), out / "actor.pt")
    if algorithm == "sac":
        torch.save(agent.state_dict(full=False), out / "networks.pt")
    pd.DataFrame(log).to_csv(out / "steps.csv.gz", index=False)
    trained = actor_state(agent)
    rows = []
    for label, weights in (("trained", trained), ("untrained", untrained)):
        agent.actor.load_state_dict(weights)
        for mode in ("deterministic", "stochastic"):
            act = agent_policy(agent, algorithm, mode == "stochastic", seed)
            rows += [dict(policy=label, mode=mode, **r) for r in evaluate(act, level, task)]
    pd.DataFrame(rows).assign(algorithm=algorithm, level=k, task=task, seed=seed,
                              budget=steps_budget).to_csv(out / "evaluation.csv", index=False)
    (out / "completed.json").write_text(json.dumps(dict(steps=steps, seconds=perf_counter() - start)))
    print(out, round(perf_counter() - start), flush=True)


def jobs(budget, levels=(1, 2, 3, 4)):
    out = []
    for k in levels:
        for algorithm in ALGORITHMS:
            if algorithm == "td3" and k == 4 and budget == STEPS:
                continue   # reused: EXP-008B synthetic configuration A (TD3-logit, lambda = 0)
            out += [(algorithm, k, task, s, budget) for task in TASKS for s in SEEDS]
    return out


def reused_td3_level4():
    """EXP-008B configuration A evaluated with this module's evaluation (both modes)."""
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            folder = s8.ROOT / f"{task}-A-{seed}"
            agent = make_agent("td3", seed)
            initial = actor_state(agent)
            for label, weights in (("trained", torch.load(folder / "actor.pt")["actor"]),
                                   ("untrained", torch.load(folder / "untrained.pt")["actor"])):
                if label == "untrained":
                    for key in initial:
                        if not torch.equal(initial[key], weights[key]):
                            raise RuntimeError("EXP-008B untrained actor differs from this build")
                agent.actor.load_state_dict(weights)
                for mode in ("deterministic", "stochastic"):
                    act = agent_policy(agent, "td3", mode == "stochastic", seed)
                    rows += [dict(policy=label, mode=mode, algorithm="td3", level=4, task=task, seed=seed,
                                  budget=STEPS, **r) for r in evaluate(act, LEVELS[4], task)]
    return pd.DataFrame(rows)


def collect():
    frames = [pd.read_csv(p) for p in sorted(ROOT.glob("*/evaluation.csv"))]
    df = pd.concat(frames, ignore_index=True)
    reused = OUT / "levels_td3_L4_reused.csv"
    if not reused.exists():
        reused_td3_level4().to_csv(reused, index=False)
    df = pd.concat([df, pd.read_csv(reused)], ignore_index=True)
    df.to_csv(OUT / "levels_evaluation.csv", index=False)
    rows = []
    for p in sorted(ROOT.glob("*/steps.csv.gz")):
        algorithm, lv, task, seed, budget = p.parent.name.split("-")
        s = pd.read_csv(p)
        tail = s[s.step > s.step.max() - 1000]
        row = dict(algorithm=algorithm, level=int(lv[1]), task=task, seed=int(seed), budget=int(budget),
                   train_turnover=s.turnover.sum(), saturation=(s.target_max >= .99).mean(),
                   reward_first=s.reward[s.step <= 1000].mean(), reward_last=tail.reward.mean())
        for m in ("temperature", "kappa", "entropy", "analytic_entropy", "sample_l1", "actor_entropy_term",
                  "actor_q_term", "critic_loss", "q1_mean", "target_mean", "mean_max"):
            if m in s:
                row[f"{m}_last"] = tail[m].mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "levels_training.csv", index=False)
    return df


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    command = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    if workers > 5:
        raise SystemExit("at most five concurrent workers")
    if command == "verify":
        b = benchmarks()
        b.to_csv(OUT / "levels_benchmarks.csv", index=False)
        cols = ["log_wealth", "turnover", "opportunity_weight", "response", "calm_turnover", "min_cash"]
        print(b.groupby(["level", "task", "policy"])[cols].mean().round(4).to_string())
    elif command in ("run", "long"):
        todo = jobs(STEPS) if command == "run" else jobs(LONG_STEPS, tuple(int(x) for x in sys.argv[3].split(",")))
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train, todo))
        collect()
    elif command == "collect":
        collect()
