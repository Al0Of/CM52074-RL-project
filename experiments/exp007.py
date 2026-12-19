"""Area 3 one-step ablations. Only the 2011 development sessions are read."""
import hashlib
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import torch

from experiments import financial
from experiments.checkpoints import Policy, read
from experiments.diagnose import development
from experiments.env2_adapter import preprocessing
from experiments.exp005 import DATA, ROOT as OLD, SEEDS, CHECKPOINTS
from scripts.TD3 import AgentConfig, build_agent

ROOT = Path("../CM52074-EXP007")
OUT = Path("experiments/results/EXP-007")
REUSE = {"A": "B", "E": "D"}
ARMS = "ABCDEFG"
PAIRS = "BA CB EC DC EF EG ED EA DA".split()


def config(c, seed):
    return dict(A=AgentConfig.ddpg(seed=seed), B=AgentConfig.twin_ddpg(seed=seed),
                C=AgentConfig.twin_ddpg(seed=seed, policy_delay=2),
                D=AgentConfig.td3("logit", seed=seed),
                E=AgentConfig.td3("projection", seed=seed),
                F=AgentConfig.td3("projection", seed=seed, num_critics=1),
                G=AgentConfig.td3("projection", seed=seed, policy_delay=1))[c]


def directory(c, seed, step=None):
    if step == 0:
        return OLD/"validation"/f"untrained-B-{seed}"
    root = OLD if c in REUSE else ROOT
    key = f"{REUSE.get(c, c)}-{seed}"
    return root/"train"/key if step is None else root/"validation"/f"{key}-{step}"


def snapshot(c, seed, step=5000):
    return directory(c, seed)/("actor.pt" if step == 5000 else f"actor-{step}.pt")


def metadata(folder):
    return json.loads((folder/"run.json").read_text())


def prepared(mode):
    m, data = development()
    i = {"train": 0, "validate": 1}[mode]
    env = m._make_env(m.X_splits[i], m.Y_splits[i])
    env._reward.scale = data["reward"]["scale"]
    assert all(data[k] == v for k, v in preprocessing(m, selected=(i, env)).items())
    data = dict(data, active_split=mode)
    assert data == metadata(directory("A", 0, None if not i else 1000))["data"]
    return m, env, data


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))


def check():
    assert sys.version_info[:3] == (3, 12, 10) and torch.get_num_threads() == 1
    for line in Path("tests/requirements-lock.txt").read_text().splitlines():
        if "==" in line:
            name, expected = line.split("==")
            assert version(name) == expected, (name, version(name), expected)
    with ZipFile(OLD.parent/"EXP-005-independent-review.zip") as z:
        for f in ["scripts/holdings.py", "scripts/TD3.py", "experiments/checkpoints.py",
                  "experiments/env2_adapter.py"]:
            assert z.read(f).replace(b"\r", b"") == Path(f).read_bytes().replace(b"\r", b""), f
    data = prepared("train")[2]
    val = prepared("validate")[2]
    assert data["reward"]["scale"] == .01570270184966107 and data["reward"]["clip"] == 2
    assert [data["environment"][k] for k in ("spread", "fee", "margin", "steps_delay")] == [.01, .0002, .02, 1]
    for seed in SEEDS:
        base = build_agent(10, 5, config("A", seed), state="holdings")
        for c in ARMS:
            agent = build_agent(10, 5, config(c, seed), state="holdings")
            assert same(base.actor, agent.actor) and same(base.critics[0], agent.critics[0])
            assert random.getstate() == random.Random(seed).getstate()
            for key in ["noise_generator", "target_noise_generator"]:
                assert torch.equal(getattr(base, key).get_state(), getattr(agent, key).get_state())
        for c in REUSE:
            folder = directory(c, seed)
            meta = metadata(folder)
            assert meta["data"] == data and meta["config"] == asdict(config(c, seed))
            assert meta["architecture"] == base.architecture
            args = meta["arguments"]
            assert args == dict(mode="train", data=str(DATA), seed=seed, steps=5000, reserve=False,
                                out=str(folder), save_every=1000, device="cpu", log_every=1,
                                batch_size=64, state="holdings", network_snapshots=True,
                                variant="ddpg" if c == "A" else "projection")
            ck = read(folder/"mid_episode.pt")
            assert ck["capacity"] == 10000 and len(ck["replay"][0]) == 5000
            assert same(Policy(snapshot(c, seed), untrained=True).actor, base.actor)
            for n in CHECKPOINTS:
                v = metadata(directory(c, seed, n))
                assert v["data"] == val and v["arguments"]["steps"] == 503
                assert hashlib.sha256(snapshot(c, seed, n).read_bytes()).hexdigest() == v["checkpoint_sha256"]
    print("Verified pins, CPU, archived sources, data, six training protocols, 30 validation links, initial weights and streams.")


def execute(job):
    c, seed, n = job
    folder = directory(c, seed, n)
    if (folder/"completed.json").exists():
        return
    assert c not in REUSE and n != 0 and torch.get_num_threads() == 1
    common = ["--data", str(DATA), "--out", str(folder)]
    if n is None:
        args = financial.arguments(["train", *common, "--steps", "5000", "--state", "holdings",
                                    "--network-snapshots", "--seed", str(seed), "--variant", "twin"])
        args.variant = c
        financial.run(args, prepared=prepared("train"), preset=config(c, seed))
    else:
        args = financial.arguments(["validate", *common, "--steps", "503", "--policy", "trained",
                                    "--checkpoint", str(snapshot(c, seed, n))])
        financial.run(args, prepared=prepared("validate"))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        assert sys.argv[1] == "run"
        with ProcessPoolExecutor(int(os.getenv("EXP007_WORKERS", 8))) as pool:
            for stages in [(None,), CHECKPOINTS]:
                list(pool.map(execute, [(c, s, n) for c in ARMS if c not in REUSE
                                        for s in SEEDS for n in stages]))
