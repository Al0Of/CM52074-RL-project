"""Agent snapshots. Exact continuation requires a reproducible episode boundary."""
import platform
import random
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from scripts.TD3 import Actor, AgentConfig, ReplayBuffer, build_agent, check_finite, scores_to_weights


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


def save(path, agent, data, progress, *, full=False):
    """Pass plain Python metadata, including fitted feature means and effective divisors."""
    validate(data, agent.architecture)
    boundary = progress.get("ended_by") == "data_end"
    if "ended_by" not in progress and isinstance(data["split"], dict):
        # The seeded synthetic runner reports completed fixed-length episodes.
        length = data["split"].get("length")
        boundary = length is not None and progress.get("steps") == length * progress.get("episodes", -1)
    kind = "resume" if boundary else "mid_episode"
    snapshot = dict(version=1, kind=kind if full else "inference",
                    config=asdict(agent.config), architecture=agent.architecture,
                    actor=agent.actor.state_dict(), data=data, progress=progress,
                    updates=agent.update_counts(), git=revision(),
                    versions=dict(python=platform.python_version(), numpy=str(np.__version__),
                                  torch=str(torch.__version__), cuda=torch.version.cuda))
    if full:
        buf = agent.replay_buffer
        rows = [(s[0], s[1], a, r, t[0], t[1], d) for s, a, r, t, d in buf.buffer]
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
    for p, x, a, r, q, y, d in zip(*(col.numpy() for col in s["replay"])):
        agent.store((p, x), a, r, (q, y), bool(d))
    agent.noise_generator.set_state(s["exploration"])
    agent.target_noise_generator.set_state(s["smoothing"])
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["cpu"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])
    return agent, s["data"], s["progress"]


class Policy:
    """Independent CPU actor. Construction preserves the caller's random stream."""
    def __init__(self, path, *, untrained=False):
        s = read(path)
        self.data = s["data"]
        self.beta = s["config"]["inverse_temperature"]
        arch = s["architecture"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s["config"]["seed"])
            self.actor = Actor(F=arch["num_features"], num_stocks=arch["num_assets"],
                               **arch["model_kwargs"])
        if not untrained:
            self.actor.load_state_dict(s["actor"])
        self.actor.eval().requires_grad_(False)
        self.converter = ReplayBuffer()
        self.converter.device = torch.device("cpu")

    @torch.inference_mode()
    def __call__(self, pending, obs):
        if self.data.get("preprocessed_by") == "Env2":
            raise ValueError("Use env2_adapter.bind_policy for Env2 checkpoints")
        return self.preprocessed(pending, transform(obs, self.data))

    @torch.inference_mode()
    def preprocessed(self, pending, obs):
        """Use only for observations already transformed with the checkpoint statistics."""
        state = self.converter.state_to_tensor((pending, obs))
        scores = self.actor(state).squeeze(0)
        check_finite("actor scores", scores)
        weights = scores_to_weights(scores, self.beta)
        check_finite("action", weights)
        return weights.numpy()
