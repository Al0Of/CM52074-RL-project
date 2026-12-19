"""EXP-008B preliminary gradient diagnostics on frozen EXP-008 TD3-logit snapshots.

No parameter is updated. For each snapshot and fixed replay batch the actor parameter
gradients of three scalar terms are taken separately: the Q term -mean Q1(s, pi(s)), the
unweighted turnover distance P_T and the unweighted concentration P_C. The EXP-008B
coefficient pairs are then combined linearly on the same gradients.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.critic005 import frozen
from experiments.exp008 import checkpoint as old_checkpoint, folder as old_folder, prior, read
from scripts.TD3 import portfolio_concentration, target_turnover

OUT = Path("experiments/results/EXP-008B")
COEF = .005/.01570270184966107
CONFIGS = dict(A=(0., 0.), B=(COEF, 0.), C=(.01*COEF, 0.), D=(.1*COEF, 0.), E=(0., COEF), F=(COEF, COEF))
SNAPSHOTS = dict(unregularised="C", turnover="D")   # EXP-008 arm letters
STEPS = (1000, 3000, 5000)
INDICES = slice(10, 641, 10)   # zero-based replay rows 10, 20, ..., 640 (EXP-008 common batch)


def batch(arm, seed):
    """64 states from the first 641 replay rows of the EXP-008 arm's own training run."""
    p, x, h = [v[INDICES].float() for v in read(old_folder(arm, seed)/"mid_episode.pt")["replay"][:3]]
    assert len(p) == 64 and (p.sum(1) > .99).all()
    return p, x.reshape(-1, 7, 10, 5), h


def flat(y, params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(y, params, retain_graph=True)])


def cosine(a, b):
    na, nb = a.norm(), b.norm()
    return (torch.dot(a, b)/(na*nb)).item() if na > 0 and nb > 0 else np.nan


def measure(agent, s):
    agent.actor.requires_grad_(True)
    params = tuple(agent.actor.parameters())
    w = agent.policy(agent.actor(s))
    terms = dict(q=-agent.critics[0](s, w).mean(), turnover=target_turnover(w, s[0]).mean(),
                 concentration=portfolio_concentration(w).mean())
    g = {k: flat(v, params) for k, v in terms.items()}
    assert all(torch.isfinite(v).all() for v in g.values())
    with torch.no_grad():
        hhi = (w*w).sum(-1)
        row = dict(q_loss=terms["q"].item(), turnover=terms["turnover"].item(),
                   concentration=terms["concentration"].item(), effective=(1/hhi).mean().item(),
                   max_weight=w.max(-1).values.mean().item(),
                   saturation=(w.max(-1).values >= .99).float().mean().item(),
                   equal_distance=(.5*(w-.1).abs().sum(-1)).mean().item(),
                   q_grad=g["q"].norm().item(), turnover_grad=g["turnover"].norm().item(),
                   concentration_grad=g["concentration"].norm().item(),
                   cos_q_turnover=cosine(g["q"], g["turnover"]),
                   cos_q_concentration=cosine(g["q"], g["concentration"]),
                   cos_turnover_concentration=cosine(g["turnover"], g["concentration"]))
    combos = []
    for name, (lt, lc) in CONFIGS.items():
        penalty = lt*g["turnover"]+lc*g["concentration"]
        total = g["q"]+penalty
        combos.append(dict(config=name, lambda_t=lt, lambda_c=lc,
                           objective=(terms["q"]+lt*terms["turnover"]+lc*terms["concentration"]).item(),
                           penalty_grad=penalty.norm().item(), total_grad=total.norm().item(),
                           penalty_to_q=penalty.norm().item()/g["q"].norm().item(),
                           cos_total_q=cosine(total, g["q"]),
                           q_share=torch.dot(total, g["q"]).item()/total.norm().item()**2
                           if total.norm() > 0 else np.nan))
    agent.actor.requires_grad_(False)
    return row, combos


def main():
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    rows, combos = [], []
    for seed in prior.SEEDS:
        batches = {name: batch(arm, seed) for name, arm in SNAPSHOTS.items()}
        for snap, arm in SNAPSHOTS.items():
            for step in STEPS:
                agent = frozen(old_checkpoint(arm, seed, step))
                for bname, s in batches.items():
                    key = dict(seed=seed, snapshot=snap, step=step, batch=bname)
                    row, combo = measure(agent, s)
                    rows.append(dict(key, **row))
                    combos.extend(dict(key, **c) for c in combo)
    pd.DataFrame(rows).to_csv(out/"gradients_pre.csv", index=False)
    pd.DataFrame(combos).to_csv(out/"gradients_pre_configs.csv", index=False)
    print(len(rows), "snapshot-batch rows,", len(combos), "configuration rows")


if __name__ == "__main__":
    main()
