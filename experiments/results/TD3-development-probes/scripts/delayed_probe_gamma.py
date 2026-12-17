import sys, time; sys.path.insert(0, sys.argv[1])
import numpy as np, torch
torch.set_num_threads(1)
import scripts.TD3 as td3
from tests.synthetic_envs import DelayedExecutionEnv
def evaluate(agent):
    rs, turn = [], []
    for sd in (100, 101, 102):
        env = DelayedExecutionEnv(seed=sd); state, done = (td3.initial_pending_action(3), env.reset()), False
        while not done:
            a = agent.select_action(state, noise=False); obs, r, done, info = env.step(a)
            rs.append(r); turn.append(info["held_winner_weight"]); state = (a, obs)
    return np.mean(rs), np.mean(turn)
variants = {"ddpg g.9": td3.AgentConfig.ddpg(gamma=0.9), "ddpg g0": td3.AgentConfig.ddpg(gamma=0.0),
            "ddpg g.99": td3.AgentConfig.ddpg(), "td3-L g.9": td3.AgentConfig.td3("logit", gamma=0.9),
            "td3-P g.9": td3.AgentConfig.td3("projection", gamma=0.9), "twin g.9": td3.AgentConfig.twin_ddpg(gamma=0.9)}
for name in sys.argv[2].split(","):
    cfg = variants[name]
    import dataclasses; cfg = dataclasses.replace(cfg, seed=0, exploration_std=0.5)
    t0 = time.time(); agent = td3.build_agent(3, 5, cfg); env = DelayedExecutionEnv(seed=0); curve = []
    for ep in range(1, 41):
        td3.run_episode(env, agent, train=True)
        if ep % 10 == 0: curve.append(evaluate(agent))
    print(f"{name:10s} " + " | ".join(f"{r:+.2f}/{t:.2f}" for r, t in curve) + f"  [{time.time()-t0:.0f}s]", flush=True)
