"""Agent construction and full-state checkpoints. Isolates the exploration_eps incompatibility.

The problem: mainPipeline.ipynb calls AgentConfig.ddpg(..., exploration_eps=1), but on SimulatedData
AgentConfig has no such field, so the call raises TypeError. The agent instead has an *attribute*
`exploration_eps`, initialised from `exploration_std` (default 0.1).
The solution: build AgentConfig from its real fields, then set the attribute, which is what Chris's own
Main.ipynb does. No team file is edited. SAC never receives exploration settings.

Why not reuse experiments/checkpoints.py `save`/`resume`? They predate the Dirichlet exploration: `resume`
restores exploration_std but not exploration_eps (it would silently reset epsilon to 0.1), and neither
supports SAC or the path sampler. Its module list and `revision` are reused.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from experiments.checkpoints import MODULES
from experiments.generalisation_robustness.config import RunConfig
from scripts.SAC import SACConfig, build_sac_agent
from scripts.TD3 import AgentConfig, build_agent

EXPLORATION = ("exploration_eps", "div_term", "alpha")


def build(cfg: RunConfig, num_features: int):
    if cfg.gamma is None:
        raise ValueError("gamma is unresolved: confirm it in the study protocol first")
    common = dict(actor_lr=cfg.actor_lr, critic_lr=cfg.critic_lr, batch_size=cfg.batch_size,
                  gamma=cfg.gamma, seed=cfg.seed, device=cfg.device)
    n = len(cfg.universe)
    if cfg.algorithm == "SAC":
        return build_sac_agent(n, num_features, SACConfig(**common), model_kwargs=cfg.model_kwargs, state="original")
    factory = AgentConfig.ddpg if cfg.algorithm == "DDPG" else AgentConfig.td3
    agent = build_agent(n, num_features, factory(**common), model_kwargs=cfg.model_kwargs)
    agent.exploration_eps = cfg.exploration_eps
    agent.div_term = cfg.div_term
    return agent


def anneal(agent, cfg: RunConfig) -> None:
    """Notebook schedule: once per epoch, DDPG and TD3 only."""
    if cfg.algorithm != "SAC":
        agent.exploration_eps = max(cfg.annealing * agent.exploration_eps, cfg.min_eps)


def save_final(path, agent, cfg: RunConfig, epoch: int) -> None:
    """Trained actor, critics and optimisers without the replay buffer (small)."""
    if cfg.algorithm == "SAC":
        state = agent.state_dict(full=True)
    else:
        state = dict(actor=agent.actor.state_dict(), **{k: getattr(agent, k).state_dict() for k in MODULES})
    _atomic_save(dict(kind="final", config=cfg.to_dict(), epoch=epoch, agent=state), Path(path))


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_policy(path, agent, cfg: RunConfig, epoch: int) -> None:
    """Small file: enough to act greedily."""
    _atomic_save(dict(kind="policy", config=cfg.to_dict(), epoch=epoch, num_features=agent.architecture["num_features"],
                      actor=agent.actor.state_dict()), Path(path))


def load_policy(path):
    s = torch.load(path, weights_only=True, map_location="cpu")
    cfg = RunConfig.from_dict(s["config"]).with_(device="cpu")
    agent = build(cfg, s["num_features"])
    agent.actor.load_state_dict(s["actor"])
    return agent, cfg, s["epoch"]


def save_resume(path, agent, cfg: RunConfig, epoch: int, data_rng: random.Random, history: list) -> None:
    """Everything needed to continue exactly from an epoch boundary (no broker state exists there).
    The log is stored inside, so log and agent can never disagree. The previous file is kept as a fallback
    in case the newest one is damaged, e.g. by a disconnected Google Drive."""
    buf = agent.replay_buffer
    rows = [(*s, a, r, *t, d) for s, a, r, t, d in buf.buffer]
    name, keys, pos, has, cached = np.random.get_state()
    s = dict(kind="resume", history=json.dumps(history), config=cfg.to_dict(), epoch=epoch, num_features=agent.architecture["num_features"],
             capacity=buf.capacity, replay=[torch.from_numpy(np.stack(c)) for c in zip(*rows)],
             python=random.getstate(), data_rng=data_rng.getstate(),
             numpy=(name, keys.tolist(), pos, has, cached), torch=torch.get_rng_state(),
             cuda=torch.cuda.get_rng_state_all() if agent.device.type == "cuda" else [])
    if cfg.algorithm == "SAC":
        s["agent"] = agent.state_dict(full=True)
    else:
        s["agent"] = dict(actor=agent.actor.state_dict(), updates=agent.update_counts(),
                          states={k: getattr(agent, k).state_dict() for k in MODULES},
                          exploration={k: float(getattr(agent, k)) for k in EXPLORATION},
                          noise=agent.noise_generator.get_state(), smoothing=agent.target_noise_generator.get_state())
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(s, tmp)
    if path.exists():
        os.replace(path, path.with_suffix(".prev"))
    os.replace(tmp, path)


def _newest_readable(path: Path):
    for p in (path, path.with_suffix(".prev")):
        try:
            return torch.load(p, weights_only=True, map_location="cpu")
        except FileNotFoundError:
            continue
        except Exception as exc:      # truncated or corrupt file: fall back to the previous one
            print(f"cannot read {p.name} ({type(exc).__name__}); trying the previous one", flush=True)
    raise FileNotFoundError(f"no readable resume file at {path}")


def load_resume(path, cfg: RunConfig, data_rng: random.Random):
    s = _newest_readable(Path(path))
    if s["kind"] != "resume":
        raise ValueError("this is a policy file; resuming needs resume.pt")
    if RunConfig.from_dict(s["config"]) != cfg:
        raise ValueError("checkpoint was written with a different configuration")
    agent = build(cfg, s["num_features"])
    a = s["agent"]
    if cfg.algorithm == "SAC":
        agent.load_state_dict(a)
    else:
        agent.actor.load_state_dict(a["actor"])
        for k in MODULES:
            getattr(agent, k).load_state_dict(a["states"][k])
        for k, v in a["updates"].items():
            setattr(agent, k + "_updates", v)
        for k, v in a["exploration"].items():
            setattr(agent, k, v)
        agent.noise_generator.set_state(a["noise"])
        agent.target_noise_generator.set_state(a["smoothing"])
    agent.replay_buffer.capacity = s["capacity"]
    for row in zip(*(c.numpy() for c in s["replay"])):
        agent.store(row[:2], row[2], row[3], row[4:6], bool(row[6]))
    random.setstate(s["python"])
    data_rng.setstate(s["data_rng"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])
    return agent, s["epoch"], json.loads(s["history"])
