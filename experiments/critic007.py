"""Final Q1 on common validation prefixes. All reference rewards use broker fills."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from experiments.critic005 import (DATES, advance, broker, frozen, full_state, history,
                                   market, prefix)
from experiments.exp007 import ARMS, OUT, SEEDS, snapshot


def probe(job):
    arm, seed = job
    agent = frozen(snapshot(arm, seed))
    env = broker(*market())
    ref, trace = history("common", "D", seed, 5000)
    result = []
    for i in DATES[:4]:
        p, x = prefix(env, trace, i)
        assert env.broker.net_liquidation_value() == ref[i]["value_before"]
        state = full_state(agent, p, x, env)
        s = agent.replay_buffer.state_to_tensor(state)
        actions = dict(repeat=p, equal=np.full(10, .1, np.float32),
                       concentrated=np.eye(10, dtype=np.float32)[p.argmax()],
                       replace=(.99*np.eye(10)[p.argmin()]+.001).astype(np.float32),
                       actor=agent.select_action(state, False))
        for name, a in actions.items():
            u = torch.tensor(a, dtype=torch.float32, requires_grad=True)
            q = agent.critics[0](s, u[None])
            grad, = torch.autograd.grad(q.sum(), u)
            row = dict(arm=arm, seed=seed, index=i, candidate=name, q=q.item(),
                       **{k: float(grad.numpy() @ (v-a)) for k, v in actions.items()})
            for mode in ("fixed", "online", "target"):
                pending, _ = prefix(env, trace, i)
                order, total = a, 0.
                agent.target_noise_generator.manual_seed(10000+10*i)
                for j in range(20):
                    (pending, x), r, done = advance(env, pending, order)
                    assert not done
                    if j == 0:
                        assert r["reward"] == ref[i]["reward"]
                    if j == 1:
                        cost = r["execution_loss"]/r["value_before"]
                        assert cost == row.setdefault("cost", cost)
                    total += .99**j*r["reward"]
                    state = full_state(agent, pending, x, env)
                    if mode == "online":
                        order = agent.select_action(state, False)
                    elif mode == "target":
                        with torch.no_grad():
                            tensor = agent.replay_buffer.state_to_tensor(state)
                            order = agent.target_action(agent.actor_target(tensor))[0].numpy()
                row[mode] = total
            result.append(row)
    print("probe", arm, seed, flush=True)
    return result


def rank(pred, ref):
    use = np.abs(ref) > 1e-8
    assert use.any()
    return .5+.5*np.sign(pred[use]*ref[use]).mean()


def summarise(df):
    summaries, contrasts = [], []
    for (arm, seed, i), f in df.groupby(["arm", "seed", "index"]):
        f = f.set_index("candidate").drop(columns=["arm", "seed", "index"])
        slopes = f[f.index].values
        q = f.q.values
        dq = q[None, :]-q[:, None]
        costly = f.cost.values > f.loc["repeat", "cost"]+1e-10
        prefer = q > f.loc["repeat", "q"]
        record = dict(arm=arm, seed=seed, index=i, q_span=np.ptp(q),
                      costlier=costly.sum(), preferred=(prefer & costly).sum())
        for mode in ("online", "fixed", "target"):
            y = f[mode].values
            dy = y[None, :]-y[:, None]
            record[mode+"_rank"] = rank(dq, dy)
            record[mode+"_direction"] = rank(slopes, dy)
            record[mode+"_pair_mae"] = np.abs(dq-dy)[np.triu_indices(5, 1)].mean()
            record[mode+"_span"] = np.ptp(y)
            ref = f.index.get_loc("repeat")
            record[mode+"_signed"] = (dq[ref]-dy[ref]).sum()/(len(f)-1)
            if mode == "target":
                record["target_mse"] = np.mean((q-y)**2)
            for k in f.index.drop("repeat"):
                delta = f.loc[k]-f.loc["repeat"]
                contrasts.append(dict(arm=arm, seed=seed, index=i, candidate=k,
                                      mode=mode, dq=delta.q, realised=delta[mode],
                                      signed_error=delta.q-delta[mode], cost_delta=delta.cost))
        summaries.append(record)
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv", index=False)
    detail = pd.DataFrame(summaries)
    detail.to_csv(OUT/"histories.csv", index=False)
    g = detail.groupby(["arm", "seed"]).mean().drop(columns="index")
    g["prefer_costlier"] = g.preferred/g.costlier
    g["target_rmse"] = np.sqrt(g.pop("target_mse"))
    g.to_csv(OUT/"critic.csv")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("EXP007_WORKERS", 6))) as pool:
        df = pd.DataFrame([r for batch in pool.map(probe, [(c, s) for c in ARMS for s in SEEDS])
                           for r in batch])
    assert len(df) == 420
    old = pd.read_csv(OUT.parent/"EXP-005/critic/paths.csv.gz").query(
        "history == 'common' and stage == 5000 and config in ['B','D'] and draw <= 0")
    old["arm"] = old.config.map({"B": "A", "D": "E"})
    for mode in ("fixed", "online", "target"):
        check = df.merge(old[old.continuation == mode], on=["arm", "seed", "index", "candidate"])
        assert len(check) == 120
        np.testing.assert_allclose(check[mode], check.g20, atol=1e-6)
        np.testing.assert_allclose(check.q, check.q1, atol=1e-6)
    df.to_csv(OUT/"probe.csv", index=False)
    summarise(df)
