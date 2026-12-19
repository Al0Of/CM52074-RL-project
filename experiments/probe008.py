"""EXP-008 held-out ranking and training replay gradient diagnostics."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from experiments.critic005 import (DATES, advance, broker, frozen, full_state, history,
                                   market, prefix)
from experiments.critic007 import rank
from experiments.exp008 import BASE, OUT, checkpoint, folder, prior, read
from scripts.TD3 import target_turnover


def gradient(agent, s):
    agent.actor.requires_grad_(True)
    params = tuple(agent.actor.parameters())
    w = agent.policy(agent.actor(s))
    q = -agent.critics[0](s, w).mean()
    distance = target_turnover(w, s[0]).mean()
    reg = agent.config.turnover_lambda * distance

    def grad(y):
        return torch.cat([v.flatten() for v in torch.autograd.grad(y, params, retain_graph=True)])

    a, b = grad(q), grad(reg)
    assert torch.isfinite(a+b).all()
    cosine = torch.dot(a, b)/(a.norm()*b.norm()) if a.norm() and b.norm() else None
    return dict(q_loss=q.item(), turnover=distance.item(), penalty=reg.item(),
                q_grad=a.norm().item(), penalty_grad=b.norm().item(),
                total_grad=(a+b).norm().item(), cosine=None if cosine is None else cosine.item())


@torch.no_grad()
def histories(agent, c, seed):
    env = broker(*market())
    ref, trace = history("common", "D", seed, 5000)
    rows = []
    for i in DATES[:4]:
        p, x = prefix(env, trace, i)
        assert env.broker.net_liquidation_value() == ref[i]["value_before"]
        state = full_state(agent, p, x, env)
        s = agent.replay_buffer.state_to_tensor(state)
        candidates = dict(repeat=p, equal=np.full(10, .1, np.float32),
                          concentrated=np.eye(10, dtype=np.float32)[p.argmax()],
                          replace=(.99*np.eye(10)[p.argmin()]+.001).astype(np.float32),
                          actor=agent.select_action(state, False))
        for name, a in candidates.items():
            row = dict(arm=c, seed=seed, index=i, candidate=name,
                       q=agent.critics[0](s, torch.tensor(a, dtype=torch.float32)[None]).item())
            for mode in ("fixed", "online"):
                pending, _ = prefix(env, trace, i)
                order, total = a, 0.
                for j in range(20):
                    (pending, x), r, done = advance(env, pending, order)
                    assert not done
                    if j == 0:
                        assert r["reward"] == ref[i]["reward"]
                    total += .99**j*r["reward"]
                    if mode == "online":
                        order = agent.select_action(full_state(agent, pending, x, env), False)
                row[mode] = total
            rows.append(row)
    return rows


def probe(job):
    c, seed = job
    control = "A" if c in "AB" else "C"
    cols = read(folder(control, seed)/"mid_episode.pt")["replay"]
    p, x, h = [v[10:641:10].float() for v in cols[:3]]
    assert len(p) == 64 and (p.sum(1) > .99).all()
    gradients = []
    for step in [1000, 3000, 5000]:
        agent = frozen(checkpoint(c, seed, step))
        gradients.append(dict(arm=c, seed=seed, step=step,
                              **gradient(agent, (p, x.reshape(-1, 7, 10, 5), h))))
    return gradients, histories(agent, c, seed)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(6) as pool:
        jobs = [(c, s) for c in BASE for s in prior.SEEDS]
        grads, paths = zip(*pool.map(probe, jobs))
    df = pd.DataFrame([r for batch in paths for r in batch])
    old = pd.read_csv(prior.OUT/"probe.csv").query("arm in ['A','D']").copy()
    old["arm"] = old.arm.replace({"D": "C"})
    check = old.merge(df, on=["arm", "seed", "index", "candidate"], suffixes=("_old", ""))
    assert len(check) == 120 and len(df) == 240
    for k in ["q", "online", "fixed"]:
        np.testing.assert_allclose(check[k], check[k+"_old"], atol=1e-6)
    df.to_csv(OUT/"probe.csv", index=False)
    pd.DataFrame([r for batch in grads for r in batch]).to_csv(OUT/"gradients.csv", index=False)
    rows = []
    for (arm, seed, i), f in df.groupby(["arm", "seed", "index"]):
        def delta(k):
            y = f[k].values
            return (y[:, None]-y)[np.triu_indices(5, 1)]
        rows.append(dict(arm=arm, seed=seed, index=i, q_range=np.ptp(f.q.values),
                         online_rank=rank(delta("q"), delta("online")),
                         fixed_rank=rank(delta("q"), delta("fixed"))))
    pd.DataFrame(rows).to_csv(OUT/"rankings.csv", index=False)


if __name__ == "__main__":
    main()
