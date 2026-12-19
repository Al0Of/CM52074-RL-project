"""EXP-008B post-run snapshot gradients and held-out Q1 ranking agreement."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.critic005 import frozen
from experiments.critic007 import rank
from experiments.diag008b import INDICES, measure
from experiments.exp008b import LAMBDAS, OUT, checkpoint, folder, prior, read
from experiments.probe008 import histories

STEPS = (1000, 3000, 5000)


def replay_batch(c, seed):
    p, x, h = [v[INDICES].float() for v in read(folder(c, seed)/"mid_episode.pt")["replay"][:3]]
    assert len(p) == 64 and (p.sum(1) > .99).all()
    return p, x.reshape(-1, 7, 10, 5), h


def probe(job):
    c, seed = job
    batches = dict(common=replay_batch("A", seed), own=replay_batch(c, seed))
    lt, lc = LAMBDAS[c]
    rows = []
    for step in STEPS:
        agent = frozen(checkpoint(c, seed, step))
        assert (agent.config.turnover_lambda, agent.config.concentration_lambda) == (lt, lc)
        for name, s in batches.items():
            row, combos = measure(agent, s)
            own = next(x for x in combos if (x["lambda_t"], x["lambda_c"]) == (lt, lc))
            rows.append(dict(arm=c, seed=seed, step=step, batch=name, **row,
                             weighted_penalty_grad=own["penalty_grad"], total_grad=own["total_grad"],
                             penalty_to_q=own["penalty_to_q"], cos_total_q=own["cos_total_q"]))
    return rows, histories(agent, c, seed)


def main():
    jobs = [(c, s) for c in LAMBDAS for s in prior.SEEDS]
    with ProcessPoolExecutor(3) as pool:
        grads, paths = zip(*pool.map(probe, jobs))
    df = pd.DataFrame([r for batch in paths for r in batch])
    old = pd.read_csv("experiments/results/EXP-008/probe.csv").query("arm in ['C','D']").copy()
    old["arm"] = old.arm.replace({"C": "A", "D": "B"})
    check = old.merge(df, on=["arm", "seed", "index", "candidate"], suffixes=("_old", ""))
    assert len(check) == 120 and len(df) == 360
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
    print("probe rows", len(df), "gradient rows", sum(map(len, grads)), "controls matched EXP-008")


if __name__ == "__main__":
    main()
