"""Agent snapshots. Exact continuation requires a reproducible episode boundary."""
import platform
import random
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from scripts.holdings import models
from scripts.TD3 import AgentConfig, build_agent, check_finite, scores_to_weights


def transform(obs, data):
    x = np.asarray(obs, dtype=np.float32)
    mean, scale = (np.asarray(data[k], dtype=np.float32) for k in ("mean", "scale"))
    if x.ndim != 2 or x.shape[1] != len(data["assets"]) * len(data["features"]):
        raise ValueError("unexpected observation shape")
    return ((x.reshape(-1, len(mean)) - mean) / scale).reshape(x.shape)


def validate(data, arch):
    for key, n in (("assets", arch["num_assets"]), ("features", arch["num_features"])):
        if len(data[key]) != n or len(set(data[key])) != n:
            raise ValueError(key)
    for key in ("mean", "scale"):
        x = np.asarray(data[key])
        if x.shape != (arch["num_features"],) or not np.isfinite(x).all():
            raise ValueError(key)
    if np.min(data["scale"]) <= 0 or not data["sha256"] or not data["split"]:
        raise ValueError("invalid preprocessing or provenance")


def revision():
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[1],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        return dict(head=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        return None


MODULES = ("critics", "actor_target", "critic_targets", "actor_optimizer", "critic_optimizer")
NETWORKS = ("critics", "actor_target", "critic_targets")


def save(path, agent, data, progress, *, full=False, networks=False):
    """Pass plain Python metadata, including fitted feature means and effective divisors.
    networks=True (EXP-005) adds the critics and target networks to an inference snapshot
    for offline critic diagnostics, without optimiser, replay or random state."""
    validate(data, agent.architecture)
    boundary = progress.get("ended_by") == "data_end"
    if "ended_by" not in progress and isinstance(data["split"], dict):
        # The seeded synthetic runner reports completed fixed-length episodes.
        length = data["split"].get("length")
        boundary = length is not None and progress.get("steps") == length * progress.get("episodes", -1)
    kind = "resume" if boundary else "mid_episode"
    if full and networks:
        raise ValueError("a full snapshot already contains every network")
    snapshot = dict(version=1, kind=kind if full else ("networks" if networks else "inference"),
                    config=asdict(agent.config), architecture=agent.architecture,
                    actor=agent.actor.state_dict(), data=data, progress=progress,
                    updates=agent.update_counts(), git=revision(),
                    versions=dict(python=platform.python_version(), numpy=str(np.__version__),
                                  torch=str(torch.__version__), cuda=torch.version.cuda))
    if networks:
        snapshot["states"] = {k: getattr(agent, k).state_dict() for k in NETWORKS}
    if full:
        buf = agent.replay_buffer
        # Columns: state parts, action, reward, next-state parts, terminal.
        rows = [(*s, a, r, *t, d) for s, a, r, t, d in buf.buffer]
        name, keys, pos, has, cached = np.random.get_state()
        snapshot.update(
            states={k: getattr(agent, k).state_dict() for k in MODULES},
            exploration_std=agent.exploration_std, capacity=buf.capacity,
            replay=[torch.from_numpy(np.stack(col)) for col in zip(*rows)],
            python=random.getstate(), numpy=(name, keys.tolist(), pos, has, cached),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if agent.device.type == "cuda" else [],
            exploration=agent.noise_generator.get_state(),
            smoothing=agent.target_noise_generator.get_state())
    torch.save(snapshot, path)


def read(path):
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    if snapshot["version"] != 1:
        raise ValueError("unsupported checkpoint")
    validate(snapshot["data"], snapshot["architecture"])
    return snapshot


def resume(path):
    """Explicitly replaces process RNG state. Resume on the original device."""
    s = read(path)
    if s["kind"] == "mid_episode" or (s["kind"] == "resume" and
                                      s["progress"].get("ended_by") == "budget"):
        raise ValueError("mid-episode snapshot has no broker state for exact resumption")
    if s["kind"] != "resume":
        raise ValueError("training requires a full checkpoint")
    agent = build_agent(**s["architecture"], config=AgentConfig(**s["config"]))
    agent.actor.load_state_dict(s["actor"])
    for key in MODULES:
        getattr(agent, key).load_state_dict(s["states"][key])
    for key, count in s["updates"].items():
        setattr(agent, key + "_updates", count)
    agent.set_exploration_std(s["exploration_std"])
    agent.replay_buffer.capacity = s["capacity"]
    parts = state_parts(s["architecture"])
    for row in zip(*(col.numpy() for col in s["replay"])):
        state, (a, r), nxt, d = row[:parts], row[parts:parts + 2], row[parts + 2:-1], row[-1]
        agent.store(state, a, r, nxt, bool(d))
    agent.noise_generator.set_state(s["exploration"])
    agent.target_noise_generator.set_state(s["smoothing"])
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["cpu"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])
    return agent, s["data"], s["progress"]


def state_kind(architecture):
    """Checkpoints written before EXP-005 have no `state` entry: original state."""
    return architecture.get("state", "original")


def state_parts(architecture):
    return 3 if state_kind(architecture) == "holdings" else 2


class Policy:
    """Independent CPU actor. Construction preserves the caller's random stream.
    Rebuilds the actor class recorded in the checkpoint (original or holdings-aware)."""
    def __init__(self, path, *, untrained=False):
        s = read(path)
        self.data = s["data"]
        self.beta = s["config"]["inverse_temperature"]
        arch = s["architecture"]
        self.state = state_kind(arch)
        actor_cls, _, buffer_cls = models(self.state)
        # Same seed as build_agent: actor parameters are the first draws in both.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s["config"]["seed"])
            self.actor = actor_cls(F=arch["num_features"], num_stocks=arch["num_assets"],
                                   **arch["model_kwargs"])
        if not untrained:
            self.actor.load_state_dict(s["actor"])
        self.actor.eval().requires_grad_(False)
        self.converter = buffer_cls()
        self.converter.device = torch.device("cpu")

    @property
    def holdings_aware(self):
        return self.state == "holdings"

    @torch.inference_mode()
    def __call__(self, pending, obs, held=None):
        if self.data.get("preprocessed_by") == "Env2":
            raise ValueError("Use env2_adapter.bind_policy for Env2 checkpoints")
        return self.preprocessed(pending, transform(obs, self.data), held)

    @torch.inference_mode()
    def preprocessed(self, pending, obs, held=None):
        """Use only for observations already transformed with the checkpoint statistics.
        Holdings-aware actors require the actual pre-decision risky weights."""
        if self.holdings_aware != (held is not None):
            raise ValueError("supply actual holdings exactly when the actor is holdings-aware")
        state = self.converter.state_to_tensor((pending, obs) if held is None else (pending, obs, held))
        scores = self.actor(state).squeeze(0)
        check_finite("actor scores", scores)
        weights = scores_to_weights(scores, self.beta)
        check_finite("action", weights)
        return weights.numpy()
