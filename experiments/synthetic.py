"""Synthetic-only adapter and runnable Phase 3 example."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from experiments.checkpoints import Policy, resume, save, transform
from experiments.metrics import observe
from scripts.TD3 import AgentConfig, build_agent, initial_pending_action
from tests.synthetic_envs import DelayedExecutionEnv

VARIANTS = dict(ddpg=AgentConfig.ddpg, twin=AgentConfig.twin_ddpg,
                logit=AgentConfig.td3, projection=lambda **kw: AgentConfig.td3("projection", **kw))
POLICIES = ("trained", "untrained", "equal", "hold", "random")


class Market(DelayedExecutionEnv):
    """Account directly from period returns. None queues no trade."""
    def reset(self):
        self.value = 100.0
        self.drift = np.zeros(self.O)
        self.skip = False
        return super().reset()

    def step(self, action):
        if self.skip:
            self.pending = self.drift.copy()
        held = self.pending.copy()
        returns = np.full(self.O, self.DOWN)
        returns[self.winners[0]] = self.UP
        growth = 1 + held @ returns
        self.value *= growth
        self.drift = held * (1 + returns) / growth
        self.skip = action is None
        obs, reward, done, info = super().step(np.zeros(self.O) if self.skip else action)
        info.update(value=float(self.value), executed=held.tolist(),
                    target=None if self.skip else action.tolist(),
                    entropy=float(-held @ np.log(held.clip(1e-30))),
                    concentration=float(held @ held))
        return obs, reward, done, info


def metadata(seed, length):
    # Fixed synthetic scaling, never fitted on evaluation observations.
    split = dict(first_seed=seed, length=length, window=7, noise=0.1, delay=1, fee=0)
    return dict(assets=list("ABC"), features=list("abcde"), mean=[0.] * 5,
                scale=[1.] + [0.1] * 4, split=split, sha256=hashlib.sha256().hexdigest())


def evaluate(path=None, policy="trained", *, seed=100, length=50, noise=0.1, policy_seed=0):
    if policy not in POLICIES or length < 1:
        raise ValueError("invalid scenario")
    actor = Policy(path, untrained=policy == "untrained") if policy in POLICIES[:2] else None
    env = Market(seed=seed, length=length, noise=noise)
    if actor and (actor.data["assets"] != list("ABC") or actor.data["features"] != list("abcde")):
        raise ValueError("synthetic asset or feature order mismatch")
    rng = np.random.default_rng(policy_seed)
    obs = env.reset()
    pending = initial_pending_action(env.O)
    rows = []
    for t in range(length):
        if actor:
            action = actor(pending, obs)
        elif policy == "random":
            action = rng.dirichlet(np.ones(env.O))
        elif policy == "hold" and t:
            action = None
        else:
            action = np.full(env.O, 1 / env.O)
        obs, reward, done, info = env.step(action)
        rows.append(dict(step=t + 1, reward=reward, **info))
        pending = action
    return rows


def train(agent, data, progress, episodes, every=0, emit=print):
    """Resume by deriving each fresh episode's stream from the saved index."""
    split = data["split"]
    if (data["assets"] != list("ABC") or data["features"] != list("abcde")
            or split["delay"] != 1 or split["fee"] != 0 or split["length"] < 1):
        raise ValueError("incompatible synthetic configuration")
    start = perf_counter()
    for _ in range(episodes):
        seed = split["first_seed"] + progress["episodes"]
        env = Market(seed=seed, length=split["length"], noise=split["noise"], window=split["window"])
        raw = env.reset()
        # Chain episode hashes so resumed runs cover every raw observation and return.
        digest = hashlib.sha256(bytes.fromhex(data["sha256"]))
        digest.update(raw.tobytes())
        state = initial_pending_action(env.O), transform(raw, data)
        total = 0.
        while True:
            step = progress["steps"] + 1
            enabled = every > 0 and step % every == 0
            with observe(agent, enabled) as row:
                action = agent.select_action(state, noise=True)
                digest.update(np.array([env.winners[0], env.UP, env.DOWN], dtype="<f8").tobytes())
                obs, reward, done, info = env.step(action)
                digest.update(obs.tobytes())
                nxt = action, transform(obs, data)
                agent.store(state, action, reward, nxt, terminal=False)
                losses = agent.update()
            total += reward
            progress["steps"] = step
            state = nxt
            if enabled or (every > 0 and done):
                emit(dict(step=step, episode=progress["episodes"] + 1, reward=reward,
                          cumulative_reward=total, done=done, updates=agent.update_counts(),
                          seconds=progress["seconds"] + perf_counter() - start,
                          **info, **row, **(losses or {})))
            if done:
                break
        progress["episodes"] += 1
        data["sha256"] = digest.hexdigest()
    progress["seconds"] += perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "evaluate", "profile", "gpu", "resume"])
    parser.add_argument("--variant", choices=VARIANTS, default="logit")
    parser.add_argument("--path", default="demo.pt")
    parser.add_argument("--policy", choices=POLICIES, default="trained")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--every", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "evaluate":
        for row in evaluate(args.path, args.policy, seed=args.seed, length=args.length):
            print(json.dumps(row))
    elif args.mode == "profile":
        from experiments.profile_agents import profile
        for name, factory in VARIANTS.items():
            print(name, profile(factory))
    else:
        gpu = args.mode == "gpu"
        if gpu and not torch.cuda.is_available():
            raise SystemExit("No CUDA device available")
        if args.mode == "resume":
            agent, data, progress = resume(args.path)
            args.path += ".continued"
        else:
            config = VARIANTS[args.variant](batch_size=8, device="cuda" if gpu else "cpu")
            agent = build_agent(3, 5, config)
            data = metadata(0, 24)
            progress = dict(episodes=0, steps=0, seconds=0.)
        train(agent, data, progress, 1, args.every, lambda r: print(json.dumps(r)))
        if gpu:
            torch.cuda.synchronize()
            print(torch.cuda.get_device_name(), agent.update_counts())
        else:
            save(args.path, agent, data, progress)
            save(args.path + ".full", agent, data, progress, full=True)


if __name__ == "__main__":
    main()
