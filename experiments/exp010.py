"""EXP-010 historical Dirichlet PPO on the unchanged EXP-009B development protocol.

Training reproduces the environment loop of experiments.sac009.train (same reset, broker
installation, holdings, accounting and logging) with the PPO agent: a 500-interaction rollout
is collected with sampled Dirichlet targets, then the policy and value networks are updated and
the rollout is discarded. The end of the training data is a time limit, so PPO bootstraps the
value of the final observation and starts a new episode inside the same rollout without
carrying advantages across the reset. Snapshots are saved after every update (every 500
interactions); only the EXP-009B CHECKPOINTS are evaluated, fixed before training.

Validation uses financial.run over the full development validation period (489 actionable
closes) with the deterministic Dirichlet mean (primary) and one seeded draw per close
(secondary, seed 8,000,000 + 1000 seed + step as in EXP-009/009B). Frozen deterministic
snapshots at TRAIN_CHECKPOINTS also run once through the training period. Benchmarks are
recomputed here and checked against EXP-009B. The test split is never constructed.

  python -m experiments.exp010 verify
  python -m experiments.exp010 run [workers<=2]     only after the generated gates allow it
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments import exp009b, financial, sac009
from experiments.checkpoints import revision, validate
from experiments.env2_adapter import bind_policy
from experiments.execution import account, install
from experiments.exp008 import prior
from scripts.dirichlet import dirichlet_entropy
from scripts.holdings import broker_holdings
from scripts.PPO import PPOConfig, build_ppo_agent
from scripts.TD3 import UnexpectedBankruptcyError, check_finite, initial_pending_action, is_bankrupt

ROOT = Path("../CM52074-EXP010")
OUT = Path("experiments/results/EXP-010")
BASE_COMMIT = "f95afa0"
KIND = "ppo-dirichlet"
STEPS = exp009b.STEPS
SAVE_EVERY = 500
CHECKPOINTS = exp009b.CHECKPOINTS
TRAIN_CHECKPOINTS = exp009b.TRAIN_CHECKPOINTS
PROBE_CHECKPOINTS = (0, 5000, 10000, 20000)
STOCHASTIC_SEED = sac009.STOCHASTIC_SEED
FROZEN = exp009b.FROZEN + ["experiments/exp009b.py", "experiments/levels009b.py", "experiments/probe009b.py",
                           "experiments/report009.py"]


def config(seed):
    return PPOConfig(seed=seed)


def train_folder(seed):
    return ROOT / "train" / f"P-{seed}"


def snapshot(seed, step):
    return train_folder(seed) / ("actor.pt" if step == STEPS else f"actor-{step}.pt")


def eval_folder(period, seed, step, stochastic=False):
    return ROOT / period / (f"P-{seed}-{step}" + ("-stochastic" if stochastic else ""))


# -- checkpoints -------------------------------------------------------------------
def save(path, agent, data, progress, *, full=False):
    validate(data, {k: agent.architecture[k] for k in ("num_assets", "num_features")})
    snap = dict(version=1, kind=KIND + ("-full" if full else ""), config=asdict(agent.config),
                architecture=agent.architecture, networks=agent.state_dict(full=full), data=data,
                progress=progress, git=revision(),
                versions=dict(numpy=str(np.__version__), torch=str(torch.__version__)))
    if full:
        name, keys, pos, has, cached = np.random.get_state()
        snap.update(python=random.getstate(), numpy=(name, keys.tolist(), pos, has, cached),
                    cpu=torch.get_rng_state())
    torch.save(snap, path)


def read(path):
    snap = torch.load(path, weights_only=True, map_location="cpu")
    if snap.get("version") != 1 or not str(snap.get("kind", "")).startswith(KIND):
        raise ValueError(f"not a PPO checkpoint: {path}")
    return snap


def load_agent(path):
    snap = read(path)
    arch = snap["architecture"]
    with torch.random.fork_rng(devices=[]):
        state = random.getstate(), np.random.get_state()
        agent = build_ppo_agent(arch["num_assets"], arch["num_features"], PPOConfig(**snap["config"]),
                                arch["model_kwargs"], arch["state"])
        random.setstate(state[0])
        np.random.set_state(state[1])
    agent.load_state_dict(snap["networks"])
    for m in (agent.actor, agent.value):
        m.eval().requires_grad_(False)
    agent.holdings_aware = arch["state"] == "holdings"
    return agent, snap


class PPOPolicy:
    """Frozen CPU Dirichlet policy for financial.run (deterministic mean, or one draw per close)."""

    def __init__(self, path, *, stochastic_seed=None):
        self.agent, snap = load_agent(path)
        self.data = snap["data"]
        self.holdings_aware = self.agent.holdings_aware
        self.generator = None if stochastic_seed is None else torch.Generator().manual_seed(stochastic_seed)
        self.trace = []

    @torch.inference_mode()
    def preprocessed(self, pending, obs, held=None):
        if self.holdings_aware != (held is not None):
            raise ValueError("supply actual holdings exactly when the actor is holdings-aware")
        state = (pending, obs, held) if held is not None else (pending, obs)
        m, kappa, alpha = self.agent.distribution(state)
        w = self.agent.select_action(state, noise=self.generator is not None, generator=self.generator)
        self.trace.append(dict(mean=m.numpy().tolist(), kappa=float(kappa), entropy=float(dirichlet_entropy(alpha)),
                               value=self.agent.state_value(state)))
        return w


# -- training ------------------------------------------------------------------------
def train(seed):
    out = train_folder(seed)
    if (out / "completed.json").exists():
        return
    torch.set_num_threads(1)
    market, env, data = prior.prepared("train")
    assert data["reward"]["scale"] == sac009.SCALE
    n = len(data["assets"])
    agent = build_ppo_agent(n, len(data["features"]), config(seed), state="holdings")
    out.mkdir(parents=True, exist_ok=False)
    run_info = dict(arguments=dict(mode="train", seed=seed, steps=STEPS, save_every=SAVE_EVERY, state="holdings",
                                   algorithm=KIND, reserve=False, data=str(prior.DATA)),
                    git=revision(), data=data, start=str(env.start), end=str(env.end),
                    config=asdict(agent.config), architecture=agent.architecture)
    (out / "run.json").write_text(json.dumps(run_info, default=str, indent=2, allow_nan=False), encoding="utf8")
    save(out / "actor-0.pt", agent, data, dict(steps=0))
    start, steps, episodes, done, pending = perf_counter(), 0, 0, False, []
    with (out / "steps.jsonl").open("x", encoding="utf8") as log, \
            (out / "updates.jsonl").open("x", encoding="utf8") as ulog:
        while steps < STEPS:
            episodes += 1
            state = initial_pending_action(n), env.reset()
            install(env, reserve=False, hold=False)
            state = (*state, broker_holdings(env))
            if state[2].any():
                raise RuntimeError("expected an all-cash broker after reset")
            total, done = 0., False
            while not done and steps < STEPS:
                before = float(env.broker.net_liquidation_value())
                mean, kappa, alpha = agent.distribution(state)
                entropy = float(dirichlet_entropy(alpha))
                action, logp = agent.sample_action(state)
                obs, r, done, info = env.step(action)
                if is_bankrupt(env):
                    raise UnexpectedBankruptcyError("broker insolvent")
                check_finite("reward", float(r))
                row = account(env, action, state[0], info, False)
                nxt = (action, obs, broker_holdings(env))
                agent.record(state, action, logp, r, nxt, end=bool(done))
                change = np.abs(action - mean.numpy())
                steps += 1
                total += float(r)
                row.update(exploration_l1=float(change.sum()), exploration_max=float(change.max()),
                           exploration_threshold_assets=int((change >= .02).sum()),
                           clean_weights=mean.numpy().tolist(), policy_kappa=float(kappa), policy_entropy=entropy,
                           log_prob=logp, saturated=bool(mean.max() >= .99), step=steps, episode=episodes,
                           date=str(env.now()), reward=float(r), episode_reward=total, value_before=before,
                           data_end=bool(done))
                pending.append(row)
                state = nxt
                if agent.ready():
                    result = agent.update()
                    for row, a, ret, v in zip(pending, result["advantages"], result["returns"], result["values"]):
                        row.update(advantage=float(a), value_target=float(ret), value=float(v),
                                   updates=agent.update_counts())
                        log.write(json.dumps(row, allow_nan=False) + "\n")
                    pending = []
                    ulog.write(json.dumps(dict(step=steps, **result["metrics"]), allow_nan=False) + "\n")
                    if steps % SAVE_EVERY == 0 and steps < STEPS:
                        log.flush()
                        ulog.flush()
                        save(out / f"actor-{steps}.pt", agent, data, dict(steps=steps))
    if pending:
        raise RuntimeError("the budget must end on a completed rollout")
    progress = dict(steps=steps, episodes=episodes if done else episodes - 1, seconds=perf_counter() - start,
                    ended_by="data_end" if done else "budget", updates=agent.update_counts())
    save(out / "actor.pt", agent, data, progress)
    save(out / ("training.pt" if done else "mid_episode.pt"), agent, data, progress, full=True)
    (out / "completed.json").write_text(json.dumps(progress), encoding="utf8")
    print(out, progress, flush=True)


# -- frozen evaluation --------------------------------------------------------------------
def evaluate(period, seed, step, stochastic=False):
    out = eval_folder(period, seed, step, stochastic)
    if (out / "completed.json").exists():
        return
    torch.set_num_threads(1)
    split = 1 if period == "validation" else 0
    path = snapshot(seed, step)
    holder = {}

    def action(args, market, env, data):
        policy = PPOPolicy(path, stochastic_seed=STOCHASTIC_SEED + 1000 * seed + step if stochastic else None)
        for key in ("sha256", "split", "environment", "reward"):
            if data[key] != policy.data.get(key):
                raise ValueError(f"checkpoint mismatch: {key}")
        holder["policy"] = policy
        return bind_policy(policy, market, selected=(split, env))

    length = "503" if period == "validation" else str(exp009b.TRAIN_LENGTH)
    args = financial.arguments(["validate", "--data", str(prior.DATA), "--out", str(out), "--steps", length,
                                "--policy", "trained", "--checkpoint", str(path)])
    original = financial.validation_action
    financial.validation_action = action
    try:
        financial.run(args, prepared=exp009b.prepared(period))
    finally:
        financial.validation_action = original
    pd.DataFrame(holder["policy"].trace).to_json(out / "policy.jsonl", orient="records", lines=True)


def benchmark(period, policy, seed=0):
    name = policy if policy != "random" else f"random-{seed}"
    out = ROOT / period / f"benchmark-{name}"
    if (out / "completed.json").exists():
        return
    length = "503" if period == "validation" else str(exp009b.TRAIN_LENGTH)
    args = financial.arguments(["validate", "--data", str(prior.DATA), "--out", str(out), "--steps", length,
                                "--policy", policy, "--seed", str(seed)])
    financial.run(args, prepared=exp009b.prepared(period))


def benchmarks():
    for period in ("validation", "training"):
        benchmark(period, "equal-rebalance")
        benchmark(period, "buy-hold")
        for seed in prior.SEEDS:
            benchmark(period, "random", seed)


def evaluations(seed):
    return ([("validation", seed, n, False) for n in CHECKPOINTS] + [("validation", seed, n, True) for n in CHECKPOINTS]
            + [("training", seed, n, False) for n in TRAIN_CHECKPOINTS])


def execute(seed):
    train(seed)
    for j in evaluations(seed):
        evaluate(*j)


# -- checks --------------------------------------------------------------------------
def verify():
    """Pins, data, broker settings and SAC calibration (via sac009.verify), shared code unchanged
    since BASE_COMMIT, and PPO's initial alignment with SAC and TD3-logit."""
    from scripts.SAC import build_sac_agent
    sac009.verify()
    for f in FROZEN:
        assert subprocess.run(["git", "diff", "--quiet", BASE_COMMIT, "--", f]).returncode == 0, f
    for seed in prior.SEEDS:
        ppo = build_ppo_agent(10, 5, config(seed), state="holdings")
        sac = build_sac_agent(10, 5, sac009.config(seed), state="holdings")
        assert prior.same(ppo.actor, sac.actor) and prior.same(ppo.value.critic, sac.critics[0])
        assert abs(ppo.architecture["kappa_init"] - 999.) < 1e-9
    print("Verified shared code unchanged since", BASE_COMMIT, "and PPO initial alignment with SAC", flush=True)


def gate_allows_historical():
    """Protocol: historical training proceeds if PPO learns Level 1 or Level 2 at 20,000."""
    d = pd.read_csv(OUT / "levels_learns.csv")
    d = d[(d.algorithm == "ppo") & (d.budget == STEPS) & d.level.astype(str).isin(["1", "2"])]
    return bool(d.learns.any()), d


def protocol_hash():
    text = Path("experiments/EXPERIMENTS.md").read_bytes().replace(b"\r", b"")
    start = text.index(b"## EXP-010")
    end = text.find(b"\n### EXP-010 findings")
    return hashlib.sha256(text[start:end if end > 0 else None]).hexdigest()


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "verify":
        verify()
    elif command == "run":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        if workers > 2:
            raise SystemExit("at most two concurrent training workers")
        allowed, table = gate_allows_historical()
        print(table.to_string(), flush=True)
        if not allowed and "--after-investigation" not in sys.argv:
            raise SystemExit("PPO learned neither Level 1 nor Level 2 at 20,000: investigate before historical runs")
        verify()
        print("protocol sha256", protocol_hash(), flush=True)
        benchmarks()
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(execute, prior.SEEDS))
