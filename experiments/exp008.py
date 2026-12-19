"""Four matched EXP-008 arms. All new prices come from the development prefix."""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import torch

from experiments import exp007 as prior, financial
from experiments.checkpoints import Policy, read
from scripts.TD3 import AgentConfig, build_agent

ROOT = Path("../CM52074-EXP008")
OUT = Path("experiments/results/EXP-008")
BASE = {"A": "A", "B": "A", "C": "D", "D": "D"}
SCALE = .01570270184966107
COEF = .005/SCALE


def config(c, seed):
    return replace(prior.config(BASE[c], seed), turnover_lambda=COEF if c in "BD" else 0.)


def folder(c, seed, step=None):
    if c in "AC" or step == 0:
        return prior.directory(BASE[c], seed, step)
    key = f"{c}-{seed}"
    return ROOT/"train"/key if step is None else ROOT/"validation"/f"{key}-{step}"


def checkpoint(c, seed, n):
    return folder(c, seed)/("actor.pt" if n == 5000 else f"actor-{n}.pt")


def verify():
    assert sys.version_info[:3] == (3, 12, 10) and torch.get_num_threads() == 1
    for line in Path("tests/requirements-lock.txt").read_text().splitlines():
        if "==" in line:
            name, pin = line.split("==")
            assert version(name) == pin
    train = prior.prepared("train")[2]
    val = prior.prepared("validate")[2]
    assert train["reward"]["scale"] == SCALE and train["reward"]["clip"] == 2
    assert [train["environment"][k] for k in ("spread", "fee", "margin", "steps_delay")] == [.01, .0002, .02, 1]
    for seed in prior.SEEDS:
        for left, right in ("AB", "CD"):
            path = folder(left, seed)
            meta = prior.metadata(path)
            cfg = config(left, seed)
            assert meta["data"] == train and AgentConfig(**meta["config"]) == cfg
            assert meta["architecture"]["state"] == "holdings"
            args = meta["arguments"]
            assert [args[k] for k in ("reserve", "steps", "save_every", "batch_size", "device",
                                      "seed", "state", "log_every")] == [False, 5000, 1000, 64, "cpu", seed, "holdings", 1]
            ck = read(path/"mid_episode.pt")
            assert ck["capacity"] == 10000 and len(ck["replay"][0]) == 5000
            a, b = [build_agent(10, 5, config(c, seed), state="holdings") for c in (left, right)]
            assert a.architecture == meta["architecture"]
            assert prior.same(a.actor, b.actor) and prior.same(a.critics, b.critics)
            assert prior.same(b.actor, Policy(checkpoint(left, seed, 5000), untrained=True).actor)
            for k in ("noise_generator", "target_noise_generator"):
                assert torch.equal(getattr(a, k).get_state(), getattr(b, k).get_state())
            for n in prior.CHECKPOINTS:
                p = checkpoint(left, seed, n)
                v = prior.metadata(folder(left, seed, n))
                assert v["data"] == val and hashlib.sha256(p.read_bytes()).hexdigest() == v["checkpoint_sha256"]
                assert AgentConfig(**read(p)["config"]) == cfg
    print("Verified six CPU controls, 30 trained validation links, pins, scale and initial alignment", flush=True)


def execute(job):
    c, seed = job
    assert c in "BD" and torch.get_num_threads() == 1
    for n in (None, *prior.CHECKPOINTS):
        out = folder(c, seed, n)
        if (out/"completed.json").exists():
            continue
        common = ["--data", str(prior.DATA), "--out", str(out)]
        if n is None:
            args = financial.arguments(["train", *common, "--variant", "ddpg" if c == "B" else "logit",
                                        "--steps", "5000", "--state", "holdings",
                                        "--network-snapshots", "--seed", str(seed)])
            prepared = prior.prepared("train")
            assert prepared[2]["reward"]["scale"] == SCALE
            financial.run(args, prepared=prepared, preset=config(c, seed))
        else:
            args = financial.arguments(["validate", *common, "--steps", "503", "--policy", "trained",
                                        "--checkpoint", str(checkpoint(c, seed, n))])
            financial.run(args, prepared=prior.prepared("validate"))


if __name__ == "__main__":
    verify()
    if sys.argv[1:] == ["run"]:
        with ProcessPoolExecutor(6) as pool:
            list(pool.map(execute, [(c, seed) for c in "BD" for seed in prior.SEEDS]))
