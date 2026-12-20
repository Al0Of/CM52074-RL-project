"""EXP-009 historical SAC runs on the unchanged EXP-007/008 development protocol.

Training reproduces the environment loop of experiments.financial.run (same reset, broker
installation, holdings, accounting, logging and snapshot schedule) with the SAC agent;
validation reuses financial.run itself with a Dirichlet policy bound through
env2_adapter.bind_policy. The test split is never constructed.

  python -m experiments.sac009 verify
  python -m experiments.sac009 run [workers<=5]
  python -m experiments.sac009 probe
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments import financial
from experiments.checkpoints import revision, validate
from experiments.env2_adapter import bind_policy
from experiments.execution import account, install
from experiments.exp008 import prior
from scripts.dirichlet import dirichlet_entropy
from scripts.holdings import broker_holdings
from scripts.SAC import SACConfig, build_sac_agent
from scripts.TD3 import UnexpectedBankruptcyError, check_finite, initial_pending_action, is_bankrupt

ROOT = Path("../CM52074-EXP009")
OUT = Path("experiments/results/EXP-009")
SCALE = .01570270184966107
N10 = dict(initial_temperature=1.00703e-3, temperature_lr=1e-3)   # experiments.calib009
STOCHASTIC_SEED = 8_000_000
KIND = "sac-dirichlet"


def config(seed):
    return SACConfig(seed=seed, **N10)


def folder(seed, step=None, stochastic=False):
    if step is None:
        return ROOT / "train" / f"S-{seed}"
    return ROOT / "validation" / (f"S-{seed}-{step}" + ("-stochastic" if stochastic else ""))


def snapshot(seed, step):
    return folder(seed) / ("actor.pt" if step == 5000 else f"actor-{step}.pt")


# -- checkpoints -------------------------------------------------------------------
def save(path, agent, data, progress, *, full=False):
    validate(data, {k: agent.architecture[k] for k in ("num_assets", "num_features")})
    snap = dict(version=1, kind=KIND + ("-full" if full else ""), config=asdict(agent.config),
                architecture=agent.architecture, networks=agent.state_dict(full=full), data=data,
                progress=progress, git=revision(),
                versions=dict(numpy=str(np.__version__), torch=str(torch.__version__)))
    if full:
        rows = [(*s, a, r, *t, d) for s, a, r, t, d in agent.replay_buffer.buffer]
        name, keys, pos, has, cached = np.random.get_state()
        snap.update(replay=[torch.from_numpy(np.stack(col)) for col in zip(*rows)],
                    python=random.getstate(), numpy=(name, keys.tolist(), pos, has, cached),
                    cpu=torch.get_rng_state())
    torch.save(snap, path)


def read(path):
    snap = torch.load(path, weights_only=True, map_location="cpu")
    if snap.get("version") != 1 or not str(snap.get("kind", "")).startswith(KIND):
        raise ValueError(f"not a SAC checkpoint: {path}")
    return snap


def load_agent(path, untrained=False):
    """Rebuild the agent (same seed, same draws); load trained networks unless untrained."""
    snap = read(path)
    arch = snap["architecture"]
    with torch.random.fork_rng(devices=[]):
        state = random.getstate(), np.random.get_state()
        agent = build_sac_agent(arch["num_assets"], arch["num_features"], SACConfig(**snap["config"]),
                                arch["model_kwargs"], arch["state"])
        random.setstate(state[0])
        np.random.set_state(state[1])
    if not untrained:
        agent.load_state_dict(snap["networks"])
    for m in (agent.actor, agent.critics, agent.critic_targets):
        m.eval().requires_grad_(False)
    agent.holdings_aware = arch["state"] == "holdings"
    return agent, snap


class SACPolicy:
    """Frozen CPU Dirichlet policy for financial.run validation (deterministic mean, or one
    draw per close from a dedicated generator)."""

    def __init__(self, path, *, untrained=False, stochastic_seed=None):
        self.agent, snap = load_agent(path, untrained)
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
        self.trace.append(dict(mean=m.numpy().tolist(), kappa=float(kappa),
                               entropy=float(dirichlet_entropy(alpha))))
        return w


# -- runs --------------------------------------------------------------------------
def train(seed, steps_budget=5000, save_every=1000):
    out = folder(seed)
    market, env, data = prior.prepared("train")
    assert data["reward"]["scale"] == SCALE
    n = len(data["assets"])
    agent = build_sac_agent(n, len(data["features"]), config(seed), state="holdings")
    out.mkdir(parents=True, exist_ok=False)
    run_info = dict(arguments=dict(mode="train", seed=seed, steps=steps_budget, save_every=save_every,
                                   state="holdings", algorithm=KIND, reserve=False, data=str(prior.DATA)),
                    git=revision(), data=data, start=str(env.start), end=str(env.end),
                    config=asdict(agent.config), architecture=agent.architecture)
    (out / "run.json").write_text(json.dumps(run_info, default=str, indent=2, allow_nan=False), encoding="utf8")
    save(out / "actor-0.pt", agent, data, dict(steps=0))
    start, steps, episodes, done = perf_counter(), 0, 0, False
    with (out / "steps.jsonl").open("x", encoding="utf8") as log:
        while steps < steps_budget:
            episodes += 1
            state = initial_pending_action(n), env.reset()
            install(env, reserve=False, hold=False)
            state = (*state, broker_holdings(env))
            if state[2].any():
                raise RuntimeError("expected an all-cash broker after reset")
            total, done = 0., False
            while not done and steps < steps_budget:
                before = float(env.broker.net_liquidation_value())
                mean, kappa, alpha = agent.distribution(state)
                entropy = float(dirichlet_entropy(alpha))
                action = agent.select_action(state, noise=True)
                obs, r, done, info = env.step(action)
                if is_bankrupt(env):
                    raise UnexpectedBankruptcyError("broker insolvent")
                check_finite("reward", float(r))
                row = account(env, action, state[0], info, False)
                nxt = (action, obs, broker_holdings(env))
                agent.store(state, action, r, nxt, terminal=False)
                row.update(agent.update() or {}, updates=agent.update_counts())
                change = np.abs(action - mean.numpy())
                row.update(exploration_l1=float(change.sum()), exploration_max=float(change.max()),
                           exploration_threshold_assets=int((change >= .02).sum()),
                           clean_weights=mean.numpy().tolist(), policy_kappa=float(kappa),
                           policy_entropy=entropy, saturated=bool(mean.max() >= .99))
                state = nxt
                steps += 1
                total += float(r)
                row.update(step=steps, episode=episodes, date=str(env.now()), reward=float(r),
                           episode_reward=total, value_before=before, data_end=bool(done))
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if steps % save_every == 0 and steps < steps_budget:
                    log.flush()
                    save(out / f"actor-{steps}.pt", agent, data, dict(steps=steps))
    progress = dict(steps=steps, episodes=episodes if done else episodes - 1,
                    seconds=perf_counter() - start, ended_by="data_end" if done else "budget")
    save(out / "actor.pt", agent, data, progress)
    save(out / ("training.pt" if done else "mid_episode.pt"), agent, data, progress, full=True)
    (out / "completed.json").write_text(json.dumps(progress), encoding="utf8")
    print(out, progress, flush=True)


def validate_run(seed, step, stochastic=False):
    out = folder(seed, step, stochastic)
    if (out / "completed.json").exists():
        return
    path = snapshot(seed, step if step else 0)
    holder = {}

    def action(args, market, env, data):
        policy = SACPolicy(path, untrained=False,
                           stochastic_seed=STOCHASTIC_SEED + 1000 * seed + step if stochastic else None)
        for key in ("sha256", "split", "environment", "reward"):
            if data[key] != policy.data.get(key):
                raise ValueError(f"checkpoint mismatch: {key}")
        holder["policy"] = policy
        return bind_policy(policy, market, selected=(1, env))

    args = financial.arguments(["validate", "--data", str(prior.DATA), "--out", str(out), "--steps", "503",
                                "--policy", "trained", "--checkpoint", str(path)])
    original = financial.validation_action
    financial.validation_action = action
    try:
        financial.run(args, prepared=prior.prepared("validate"))
    finally:
        financial.validation_action = original
    pd.DataFrame(holder["policy"].trace).to_json(out / "policy.jsonl", orient="records", lines=True)


def execute(seed):
    torch.set_num_threads(1)
    if not (folder(seed) / "completed.json").exists():
        train(seed)
    for step in (0, *prior.CHECKPOINTS):
        validate_run(seed, step)
        validate_run(seed, step, stochastic=True)


def verify():
    """Pins, data identity, protocol settings and initial alignment with TD3-logit."""
    import subprocess
    from experiments import exp008b
    from scripts.TD3 import build_agent
    exp008b.verify()   # pins, EXP-007/008 controls, data, broker settings, frozen shared code
    for f in exp008b.FROZEN + ["scripts/TD3.py"]:
        assert subprocess.run(["git", "diff", "--quiet", "78138d9", "--", f]).returncode == 0, f
    for seed in prior.SEEDS:
        sac = build_sac_agent(10, 5, config(seed), state="holdings")
        td3 = build_agent(10, 5, prior.config("D", seed), state="holdings")
        assert prior.same(sac.actor.base, td3.actor) and prior.same(sac.critics, td3.critics)
        assert abs(sac.architecture["kappa_init"] - 999.) < 1e-9 and abs(sac.target_entropy + 29.8515) < 1e-3
        assert abs(sac.temperature - N10["initial_temperature"]) < 1e-9
    print("Verified SAC calibration, unchanged shared code since 78138d9 and TD3-logit initial alignment")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "verify":
        verify()
    elif command == "run":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        if workers > 5:
            raise SystemExit("at most five concurrent workers")
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(execute, prior.SEEDS))
