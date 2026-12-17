import sys, time, dataclasses; sys.path.insert(0, sys.argv[1])
import numpy as np, torch
torch.set_num_threads(1)
import scripts.TD3 as td3
from tests.synthetic_envs import DelayedExecutionEnv, SignalEnv
task, name, episodes = sys.argv[2], sys.argv[3], int(sys.argv[4])
Env = {"bandit": SignalEnv, "delayed": DelayedExecutionEnv}[task]
cfg = {"ddpg": td3.AgentConfig.ddpg(), "twin": td3.AgentConfig.twin_ddpg(), "td3L": td3.AgentConfig.td3("logit"),
       "td3P": td3.AgentConfig.td3("projection")}[name]
cfg = dataclasses.replace(cfg, seed=int(sys.argv[5]) if len(sys.argv) > 5 else 0, exploration_std=0.5)
def evaluate(agent):
    rs = []
    for sd in (100, 101, 102):
        env = Env(seed=sd); state, done = (td3.initial_pending_action(3), env.reset()), False
        while not done:
            a = agent.select_action(state, noise=False); obs, r, done, _ = env.step(a); rs.append(r); state = (a, obs)
    return np.mean(rs)
t0 = time.time(); agent = td3.build_agent(3, 5, cfg); env = Env(seed=cfg.seed); curve = []
for ep in range(1, episodes + 1):
    td3.run_episode(env, agent, train=True)
    if ep % 10 == 0: curve.append(evaluate(agent))
print(f"{task:8s} {name:5s} seed {cfg.seed}: " + " ".join(f"{r:+.2f}" for r in curve) + f"  counts {agent.update_counts()} [{time.time()-t0:.0f}s]", flush=True)
