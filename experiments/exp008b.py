"""EXP-008B financial runs. TD3-logit with actor turnover and concentration penalties.

A and B reuse EXP-008 C (EXP-007 D) and EXP-008 D. C, D, E and F are new. All prices come
from the unchanged development prefix. The test split is never constructed.
"""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments import exp008 as old, financial
from experiments.checkpoints import Policy, read
from experiments.exp008 import prior
from scripts.TD3 import AgentConfig, build_agent

ROOT = Path("../CM52074-EXP008B")
OUT = Path("experiments/results/EXP-008B")
COEF = old.COEF
SCALE = old.SCALE
LAMBDAS = dict(A=(0., 0.), B=(COEF, 0.), C=(.01*COEF, 0.), D=(.1*COEF, 0.), E=(0., COEF), F=(COEF, COEF))
NEW = "CDEF"
BASE_COMMIT = "e2607e2"
FROZEN = ["scripts/Env2.py", "scripts/holdings.py", "scripts/ModelsAttention.py", "scripts/ReplayBuffer.py",
          "experiments/execution.py", "experiments/env2_adapter.py", "experiments/financial.py",
          "experiments/checkpoints.py", "experiments/metrics.py", "experiments/exp007.py",
          "experiments/exp008.py", "tests/requirements-lock.txt"]


def config(c, seed):
    lt, lc = LAMBDAS[c]
    return replace(prior.config("D", seed), turnover_lambda=lt, concentration_lambda=lc)


def folder(c, seed, step=None):
    """Training folder (step None) or frozen validation folder. Step 0 is the shared untrained actor."""
    if c == "A":
        return old.folder("C", seed, step)
    if c == "B":
        return old.folder("D", seed, step)
    if step == 0:
        return prior.directory("D", seed, 0)
    key = f"{c}-{seed}"
    return ROOT/"train"/key if step is None else ROOT/"validation"/f"{key}-{step}"


def checkpoint(c, seed, n):
    return folder(c, seed)/("actor.pt" if n == 5000 else f"actor-{n}.pt")


def verify():
    """Pins, frozen shared code, data identity and initial alignment of every new arm."""
    old.verify()
    for f in FROZEN:
        assert subprocess.run(["git", "diff", "--quiet", BASE_COMMIT, "--", f]).returncode == 0, f
    for seed in prior.SEEDS:
        for c in "AB":
            meta = prior.metadata(folder(c, seed))
            assert AgentConfig(**meta["config"]) == config(c, seed), (c, seed)
        ref = build_agent(10, 5, config("A", seed), state="holdings")
        assert prior.same(ref.actor, Policy(checkpoint("A", seed, 5000), untrained=True).actor)
        for c in NEW:
            agent = build_agent(10, 5, config(c, seed), state="holdings")
            assert agent.architecture == prior.metadata(folder("A", seed))["architecture"]
            assert prior.same(agent.actor, ref.actor) and prior.same(agent.critics, ref.critics)
            for k in ("noise_generator", "target_noise_generator"):
                assert torch.equal(getattr(agent, k).get_state(), getattr(ref, k).get_state())
    print("Verified EXP-008 controls, frozen shared code since", BASE_COMMIT,
          "and initial alignment of four new arms in three seeds", flush=True)


def execute(job):
    c, seed = job
    assert c in NEW and torch.get_num_threads() == 1
    for n in (None, *prior.CHECKPOINTS):
        out = folder(c, seed, n)
        if (out/"completed.json").exists():
            continue
        common = ["--data", str(prior.DATA), "--out", str(out)]
        if n is None:
            args = financial.arguments(["train", *common, "--variant", "logit", "--steps", "5000",
                                        "--state", "holdings", "--network-snapshots", "--seed", str(seed)])
            prepared = prior.prepared("train")
            assert prepared[2]["reward"]["scale"] == SCALE
            financial.run(args, prepared=prepared, preset=config(c, seed))
        else:
            args = financial.arguments(["validate", *common, "--steps", "503", "--policy", "trained",
                                        "--checkpoint", str(checkpoint(c, seed, n))])
            financial.run(args, prepared=prior.prepared("validate"))


def single_asset(k):
    """Fixed buy-and-hold of asset k: delayed entry through the queue, then no trades."""
    out = ROOT/"validation"/f"single-{k}"
    if (out/"completed.json").exists():
        return
    prepared = prior.prepared("validate")
    _, env, data = prepared
    size = len(data["assets"])
    target = np.eye(size)[k]

    def action(args, market, env, data):
        return lambda pending, obs: target.copy() if env.now() == env.start else np.zeros(size)

    def check(rows):
        if len(rows) < 3 or rows[0]["trades"] or not rows[1]["trades"]:
            raise ValueError("expected a one-step delayed entry")
        units = np.asarray(rows[1]["quantities"])
        if not np.allclose(rows[0]["target"], target) or units[k] <= 0 or np.delete(units, k).any():
            raise ValueError("expected a single-asset entry")
        for row in rows[2:]:
            if row["trades"] or row["commissions"] or row["spread"] or row["quantities"] != rows[1]["quantities"]:
                raise ValueError("portfolio traded after entry")

    financial.validation_action, financial.verify_buy_and_hold = action, check
    args = financial.arguments(["validate", "--data", str(prior.DATA), "--out", str(out),
                                "--steps", "503", "--policy", "buy-hold"])
    args.single_asset = k
    financial.run(args, prepared=prepared)


def compat(steps=600):
    """Re-execute the first interactions of A and B seed 0 with the current agent code."""
    rows = []
    for c in "AB":
        out = ROOT/"compat"/f"{c}-0"
        if not (out/"completed.json").exists():
            args = financial.arguments(["train", "--data", str(prior.DATA), "--out", str(out),
                                        "--variant", "logit", "--steps", str(steps), "--state", "holdings",
                                        "--network-snapshots", "--seed", "0"])
            financial.run(args, prepared=prior.prepared("train"), preset=config(c, 0))
        new = [json.loads(line) for line in (out/"steps.jsonl").read_text().splitlines()]
        with (folder(c, 0)/"steps.jsonl").open() as f:
            ref = [json.loads(next(f)) for _ in range(steps)]
        keys = ["reward", "target", "critic_loss", "actor_loss", "target_mean", "actor_q_loss",
                "actor_penalty", "value_before", "updates"]
        same = all(a.get(k) == b.get(k) for a, b in zip(new, ref) for k in keys)
        extra = sorted(set().union(*new) - set().union(*ref))
        rows.append(dict(arm=c, steps=steps, identical=same, extra_keys=";".join(extra)))
        assert same and not extra, (c, extra)
    print(pd.DataFrame(rows).to_string(index=False))
    return pd.DataFrame(rows)


def protocol_hash():
    text = Path("experiments/EXPERIMENTS.md").read_bytes().replace(b"\r", b"")
    start = text.index(b"## EXP-008B")
    end = text.find(b"\n### EXP-008B findings")
    return hashlib.sha256(text[start:end if end > 0 else None]).hexdigest()


if __name__ == "__main__":
    verify()
    if sys.argv[1:] == ["compat"]:
        OUT.mkdir(parents=True, exist_ok=True)
        compat().to_csv(OUT/"compatibility.csv", index=False)
    elif sys.argv[1:2] == ["run"]:
        print("protocol sha256", protocol_hash(), flush=True)
        with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
            list(pool.map(execute, [(c, seed) for c in NEW for seed in prior.SEEDS]))
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(single_asset, range(10)))
