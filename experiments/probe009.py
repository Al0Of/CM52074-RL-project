"""EXP-009 post-run diagnostics for historical SAC snapshots (no learning).

* Held-out Q1 action ranking on the EXP-008 common path (experiments.probe008.histories),
  comparable with EXP-008B arm A (TD3-logit, lambda = 0).
* Actor gradient split on fixed replay batches (indices 10, 20, ..., 640): the entropy term
  alpha log pi(a~|s) and the Q term -min Q(s, a~), their norms and cosine, with a fixed
  sampling generator.
* Soft return reference for the online continuation: net discounted return plus the
  discounted analytic policy entropy bonus, kept separate from the net return.

  python -m experiments.probe009
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from experiments.critic007 import rank
from experiments.diag008b import INDICES
from experiments.exp008b import folder as td3_folder
from experiments.probe008 import histories
from experiments.sac009 import OUT, folder, load_agent, prior, read, snapshot

STEPS = (1000, 3000, 5000)


def replay(path):
    p, x, h = [v[INDICES].float() for v in read(path)["replay"][:3]]
    assert len(p) == 64 and (p.sum(1) > .99).all()
    return p, x.reshape(-1, 7, 10, 5), h


def td3_replay(seed):
    from experiments.checkpoints import read as td3_read
    p, x, h = [v[INDICES].float() for v in td3_read(td3_folder("A", seed) / "mid_episode.pt")["replay"][:3]]
    return p, x.reshape(-1, 7, 10, 5), h


def gradient_split(agent, s):
    params = tuple(agent.actor.parameters())
    agent.actor.requires_grad_(True)
    g = torch.Generator().manual_seed(12345)
    w, logp, alpha = agent.actor.sample(s, g)
    q = torch.min(agent.critics[0](s, w), agent.critics[1](s, w))
    temperature = agent.temperature
    entropy_term = (temperature * logp).mean()
    q_term = -q.mean()

    def grad(y):
        return torch.cat([v.flatten() for v in torch.autograd.grad(y, params, retain_graph=True)])
    a, b = grad(entropy_term), grad(q_term)
    agent.actor.requires_grad_(False)
    m = alpha / alpha.sum(-1, keepdim=True)
    return dict(temperature=temperature, kappa=float(alpha.sum(-1).mean()), entropy_term=entropy_term.item(),
                q_term=q_term.item(), entropy_grad=a.norm().item(), q_grad=b.norm().item(),
                entropy_to_q=(a.norm() / b.norm()).item() if b.norm() > 0 else np.nan,
                cosine=(torch.dot(a, b) / (a.norm() * b.norm())).item() if a.norm() * b.norm() > 0 else np.nan,
                mean_max=float(m.max(-1).values.mean()), mean_equal_l1=float((m - .1).abs().sum(-1).mean()))


def probe(seed):
    torch.set_num_threads(1)
    batches = dict(common=td3_replay(seed), own=replay(folder(seed) / "mid_episode.pt"))
    rows = []
    for step in STEPS:
        agent, _ = load_agent(snapshot(seed, step))
        for name, s in batches.items():
            rows.append(dict(seed=seed, step=step, batch=name, **gradient_split(agent, s)))
    agent, _ = load_agent(snapshot(seed, 5000))
    return rows, histories(agent, "SAC", seed)


def main():
    with ProcessPoolExecutor(1) as pool:   # memory: at most five workers in total
        grads, paths = zip(*pool.map(probe, prior.SEEDS))
    pd.DataFrame([r for b in grads for r in b]).to_csv(OUT / "financial_gradients.csv", index=False)
    df = pd.DataFrame([r for b in paths for r in b])
    df.to_csv(OUT / "financial_probe.csv", index=False)
    rows = []
    for (arm, seed, i), f in df.groupby(["arm", "seed", "index"]):
        def delta(k):
            y = f[k].values
            return (y[:, None] - y)[np.triu_indices(len(y), 1)]
        rows.append(dict(arm=arm, seed=seed, index=i, q_range=np.ptp(f.q.values),
                         online_rank=rank(delta("q"), delta("online")), fixed_rank=rank(delta("q"), delta("fixed"))))
    old = pd.read_csv("experiments/results/EXP-008B/rankings.csv").query("arm == 'A'").assign(arm="TD3-logit")
    out = pd.concat([pd.DataFrame(rows), old], ignore_index=True)
    out.to_csv(OUT / "financial_rankings.csv", index=False)
    print(out.groupby("arm")[["q_range", "online_rank", "fixed_rank"]].mean().round(3))


if __name__ == "__main__":
    main()
