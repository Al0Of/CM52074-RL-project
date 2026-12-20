"""EXP-009B historical runs: corrected DDPG, TD3-logit and Dirichlet SAC at 20,000 interactions.

Everything except the budget and the snapshot schedule is the EXP-007/008/009 protocol:
financial.run trains DDPG and TD3-logit, and experiments.sac009.train trains SAC. Snapshots
are saved every 500 interactions; only CHECKPOINTS are evaluated, fixed before training.
Validation uses the full development validation period (489 actionable closes). Frozen
snapshots at TRAIN_CHECKPOINTS are also run once through the training period
(1,494 decisions), deterministically, to measure the training-validation gap. The test split
is never constructed.

  python -m experiments.exp009b verify
  python -m experiments.exp009b run [workers<=3]
  python -m experiments.exp009b replicate
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments import financial, sac009
from experiments.checkpoints import Policy
from experiments.env2_adapter import bind_policy
from experiments.exp008 import prior
from scripts.SAC import SACConfig
from scripts.TD3 import AgentConfig

ROOT = Path("../CM52074-EXP009B")
OUT = Path("experiments/results/EXP-009B")
BASE_COMMIT = "167d87b"
STEPS = 20_000
SAVE_EVERY = 500
CHECKPOINTS = (0, 1000, 2000, 3000, 4000, 5000, 7500, 10000, 12500, 15000, 17500, 20000)
TRAIN_CHECKPOINTS = (0, 5000, 10000, 20000)
CRITIC_CHECKPOINTS = (5000, 10000, 20000)
TRAIN_LENGTH = 1600          # exceeds one training episode (1,494 decisions); run stops at data end
ALGORITHMS = dict(A="DDPG", B="TD3-logit", C="SAC")
STOCHASTIC_SEED = sac009.STOCHASTIC_SEED   # 8,000,000 + 1000 seed + step, as in EXP-009
# 5000-interaction references (EXP-007 A = EXP-005 B, EXP-007 D, EXP-009 S).
REFERENCE = dict(A=lambda s: Path(f"../CM52074-EXP005/runs/train/B-{s}"),
                 B=lambda s: Path(f"../CM52074-EXP007/train/D-{s}"),
                 C=lambda s: Path(f"../CM52074-EXP009/train/S-{s}"))
FROZEN = ["scripts/Env2.py", "scripts/holdings.py", "scripts/ModelsAttention.py", "scripts/ReplayBuffer.py",
          "scripts/TD3.py", "scripts/SAC.py", "scripts/dirichlet.py", "experiments/execution.py",
          "experiments/env2_adapter.py", "experiments/financial.py", "experiments/checkpoints.py",
          "experiments/metrics.py", "experiments/exp007.py", "experiments/exp008.py", "experiments/sac009.py",
          "experiments/levels009.py", "experiments/synth008b.py", "tests/requirements-lock.txt"]


def config(c, seed):
    return dict(A=lambda: prior.config("A", seed), B=lambda: prior.config("D", seed),
                C=lambda: sac009.config(seed))[c]()


def train_folder(c, seed):
    return ROOT / "train" / f"{c}-{seed}"


def snapshot(c, seed, step):
    """Step 0 is the untrained actor: SAC saves it; DDPG and TD3 rebuild it from actor.pt."""
    f = train_folder(c, seed)
    if step == STEPS or (step == 0 and c != "C"):
        return f / "actor.pt"
    return f / f"actor-{step}.pt"


def eval_folder(period, c, seed, step, stochastic=False):
    return ROOT / period / (f"{c}-{seed}-{step}" + ("-stochastic" if stochastic else ""))


def prepared(period):
    return prior.prepared({"validation": "validate", "training": "train"}[period])


# -- training ---------------------------------------------------------------------------
def train(c, seed):
    out = train_folder(c, seed)
    if (out / "completed.json").exists():
        return
    torch.set_num_threads(1)
    if c == "C":
        original = sac009.folder
        sac009.folder = lambda s, step=None, stochastic=False: out if step is None else original(s, step, stochastic)
        try:
            sac009.train(seed, steps_budget=STEPS, save_every=SAVE_EVERY)
        finally:
            sac009.folder = original
        return
    args = financial.arguments(["train", "--data", str(prior.DATA), "--out", str(out),
                                "--variant", "ddpg" if c == "A" else "logit", "--steps", str(STEPS),
                                "--save-every", str(SAVE_EVERY), "--state", "holdings",
                                "--network-snapshots", "--seed", str(seed)])
    p = prior.prepared("train")
    assert p[2]["reward"]["scale"] == sac009.SCALE
    financial.run(args, prepared=p, preset=config(c, seed))


# -- frozen evaluation --------------------------------------------------------------------
def evaluate(period, c, seed, step, stochastic=False):
    """One frozen pass through the period. Training-period runs bind the policy to split 0."""
    out = eval_folder(period, c, seed, step, stochastic)
    if (out / "completed.json").exists():
        return
    torch.set_num_threads(1)
    split = 1 if period == "validation" else 0
    path = snapshot(c, seed, step)
    holder = {}

    def action(args, market, env, data):
        if c == "C":
            policy = sac009.SACPolicy(path, stochastic_seed=STOCHASTIC_SEED + 1000 * seed + step
                                      if stochastic else None)
        else:
            policy = Policy(path, untrained=step == 0)
        for key in ("sha256", "split", "environment", "reward"):
            if data[key] != policy.data.get(key):
                raise ValueError(f"checkpoint mismatch: {key}")
        holder["policy"] = policy
        return bind_policy(policy, market, selected=(split, env))

    length = "503" if period == "validation" else str(TRAIN_LENGTH)
    args = financial.arguments(["validate", "--data", str(prior.DATA), "--out", str(out), "--steps", length,
                                "--policy", "untrained" if step == 0 and c != "C" else "trained",
                                "--checkpoint", str(path)])
    original = financial.validation_action
    financial.validation_action = action
    try:
        financial.run(args, prepared=prepared(period))
    finally:
        financial.validation_action = original
    if c == "C":
        pd.DataFrame(holder["policy"].trace).to_json(out / "policy.jsonl", orient="records", lines=True)


def benchmark(period, policy, seed=0):
    """Equal rebalancing, genuine equal buy-and-hold and seeded random allocation."""
    name = policy if policy != "random" else f"random-{seed}"
    out = ROOT / period / f"benchmark-{name}"
    if (out / "completed.json").exists():
        return
    length = "503" if period == "validation" else str(TRAIN_LENGTH)
    args = financial.arguments(["validate", "--data", str(prior.DATA), "--out", str(out), "--steps", length,
                                "--policy", policy, "--seed", str(seed)])
    financial.run(args, prepared=prepared(period))


def evaluations(c, seed):
    jobs = [("validation", c, seed, n, False) for n in CHECKPOINTS]
    if c == "C":
        jobs += [("validation", c, seed, n, True) for n in CHECKPOINTS]
    jobs += [("training", c, seed, n, False) for n in TRAIN_CHECKPOINTS]
    return jobs


def execute(job):
    c, seed = job
    train(c, seed)
    for j in evaluations(c, seed):
        evaluate(*j)


def benchmarks():
    for period in ("validation", "training"):
        benchmark(period, "equal-rebalance")
        benchmark(period, "buy-hold")
        for seed in prior.SEEDS:
            benchmark(period, "random", seed)


# -- checks --------------------------------------------------------------------------------
def rows(path, n):
    out = []
    with (path / "steps.jsonl").open() as f:
        for _ in range(n):
            out.append(json.loads(next(f)))
    return out


KEYS = ("step", "episode", "date", "reward", "target", "value_before", "critic_loss", "actor_loss", "updates",
        "temperature", "policy_kappa", "exploration_l1")


def replicate(c, seed, n=5000):
    """First n logged interactions of the 20,000 run against the 5000-interaction reference,
    plus the snapshot weights at 1000..5000."""
    new, ref = rows(train_folder(c, seed), n), rows(REFERENCE[c](seed), n)
    keys = [k for k in KEYS if k in ref[0] or any(k in r for r in ref[:100])]
    mismatch = next((i for i, (a, b) in enumerate(zip(new, ref)) if any(a.get(k) != b.get(k) for k in keys)), None)
    same_weights = []
    for step in (1000, 2000, 3000, 4000, 5000):
        a = torch.load(snapshot(c, seed, step), weights_only=True, map_location="cpu")
        b = torch.load(REFERENCE[c](seed) / ("actor.pt" if step == 5000 else f"actor-{step}.pt"),
                       weights_only=True, map_location="cpu")
        if c == "C":
            a, b = a["networks"], b["networks"]
            same = all(torch.equal(a[m][k], b[m][k]) for m in ("actor", "critics") for k in b[m])
        else:
            same = all(torch.equal(a["actor"][k], b["actor"][k]) for k in b["actor"])
            if "states" in b:
                same = same and all(torch.equal(a["states"]["critics"][k], b["states"]["critics"][k])
                                    for k in b["states"]["critics"])
        same_weights.append(same)
    return dict(algorithm=ALGORITHMS[c], seed=seed, rows=n, keys=";".join(keys),
                first_mismatch=-1 if mismatch is None else mismatch + 1,
                identical_rows=mismatch is None, identical_snapshots=all(same_weights))


def verify():
    """Pins, unchanged shared code since BASE_COMMIT, reference protocols and initial alignment."""
    sac009.verify()   # EXP-007/008 controls, data, broker settings, SAC calibration, TD3 alignment
    for f in FROZEN:
        assert subprocess.run(["git", "diff", "--quiet", BASE_COMMIT, "--", f]).returncode == 0, f
    for seed in prior.SEEDS:
        for c in "AB":
            meta = prior.metadata(REFERENCE[c](seed))
            assert AgentConfig(**meta["config"]) == config(c, seed)   # older runs predate the zero penalties
            assert meta["arguments"]["steps"] == 5000 and meta["arguments"]["state"] == "holdings"
            assert meta["arguments"]["batch_size"] == 64 and meta["arguments"]["log_every"] == 1
        meta = prior.metadata(REFERENCE["C"](seed))
        assert SACConfig(**meta["config"]) == config("C", seed)
    print("Verified unchanged shared code since", BASE_COMMIT, "and three 5000-interaction reference protocols",
          flush=True)


def protocol_hash():
    text = Path("experiments/EXPERIMENTS.md").read_bytes().replace(b"\r", b"")
    start = text.index(b"## EXP-009B")
    end = text.find(b"\n### EXP-009B findings")
    return hashlib.sha256(text[start:end if end > 0 else None]).hexdigest()


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "verify":
        verify()
    elif command == "run":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        if workers > 3:
            raise SystemExit("at most three concurrent workers")
        verify()
        print("protocol sha256", protocol_hash(), flush=True)
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(execute, [(c, s) for c in "CBA" for s in prior.SEEDS]))
        benchmarks()
    elif command == "replicate":
        OUT.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([replicate(c, s) for c in "ABC" for s in prior.SEEDS])
        df.to_csv(OUT / "replication.csv", index=False)
        print(df.to_string(index=False))
