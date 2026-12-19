"""Local support on chronological training replay. No date-only state matches."""
import json

import numpy as np
import pandas as pd
import torch

from experiments.critic005 import CONFIGS, ROOT, STAGES, checkpoint, frozen, read
from experiments.paths006 import OUT


def replay(run):
    folder = ROOT / "train" / run
    rows = [dict(json.loads(line), split="train", run=run)
            for line in (folder / "steps.jsonl").read_text().splitlines()]
    ck = read(folder / "mid_episode.pt")
    return rows, ck


def l1(x):
    return np.abs(x).sum(-1)


@torch.no_grad()
def coverage(run):
    rows, ck = replay(run)
    df = pd.DataFrame(rows)
    seed = ck["config"]["seed"]
    cols = ck["replay"]
    k = (len(cols)-3)//2
    a, p = cols[k].numpy(), cols[0].numpy()
    np.testing.assert_array_equal(a, np.array(df.target.tolist(), np.float32))
    h = np.array(df.holdings.tolist())
    held = np.roll(h, 1, axis=0)
    reset = df.episode.diff().ne(0).to_numpy()
    held[reset] = 0
    if k == 3:
        np.testing.assert_array_equal(held.astype("f"), cols[2].numpy())
    filled = np.array(df.executed.tolist())
    gen = torch.Generator().manual_seed(seed)
    eps = torch.stack([torch.randn(10, generator=gen) for _ in rows]).numpy()
    clean = a.astype(float)*np.exp(-.1*eps.astype(float))
    clean /= clean.sum(1, keepdims=True)
    np.testing.assert_allclose(l1(a-clean), df.exploration_l1, atol=1e-4)
    # Threshold-only proxy at execution. Leave funding and costs to actual fill metrics.
    def eligible(u):
        return np.where((np.abs(u-h) >= .02) | (u == 0), u, h)

    post = l1(eligible(a)-eligible(clean))
    post[df.data_end] = np.nan
    post[-1] = np.nan
    df["threshold_l1"] = post
    df["unchanged"] = np.where(np.isnan(post), np.nan, post == 0)
    df["submitted_hhi"] = (a*a).sum(1)
    df["filled_hhi"] = (filled*filled).sum(1)
    df["tiny"] = df.exploration_l1 < .02
    df["window"] = ((df.step-1)//1000+1)*1000
    cols_mean = ["submitted_hhi", "filled_hhi", "concentration", "saturated", "tiny",
                 "exploration_l1", "threshold_l1", "unchanged", "top_two_gap", "turnover"]
    windows = df.groupby("window")[cols_mean].mean().reset_index()
    windows["run"] = run
    windows["max_clean_error"] = np.abs(l1(a-clean)-df.exploration_l1).max()
    windows["gap_corr"] = df.top_two_gap.rank().corr(df.exploration_l1.rank())
    # Match the execution of each submitted action to the following row.
    visits = df.loc[~df.data_end & (df.step < len(df)), ["date", "step"]]
    pairs = visits.merge(visits, on="date").query("step_x < step_y")
    i, j = pairs.step_x.to_numpy()-1, pairs.step_y.to_numpy()-1
    valid = (l1(held[i]-held[j]) <= .1) & (l1(p[i]-p[j]) <= .1)
    distance = l1(a[i]-a[j])
    executed = l1(filled[i+1]-filled[j+1])
    support = []
    for n in STAGES:
        agent = frozen(checkpoint(run[0], seed, n))
        # Also count states with no other comparable visit as unsupported.
        mask = valid & (j < n)
        left, right = np.r_[i[mask], j[mask]], np.r_[j[mask], i[mask]]
        state = [v[:n] for v in cols[:k]]
        state[1] = state[1].reshape(-1, 7, 10, 5)
        actor = torch.cat([agent.policy(agent.actor(tuple(v[b:b+256] for v in state)))
                           for b in range(0, n, 256)]).numpy()
        candidates = dict(repeat=p[:n], equal=np.full_like(p[:n], .1),
                          concentrated=np.eye(10)[p[:n].argmax(1)],
                          replace=.99*np.eye(10)[p[:n].argmin(1)]+.001, actor=actor)
        active = ~reset[:n] & ~df.data_end.to_numpy()[:n]
        record = dict(run=run, stage=n, pairs=int((j<n).sum()), local=int(mask.sum()))
        for label, subset in [("date", j<n), ("local", mask)]:
            for key, d in [("action", distance), ("fill", executed)]:
                if subset.any():
                    record[label+"_"+key] = d[subset].mean()
                    record[label+"_"+key+"_near"] = (d[subset] < .02).mean()
        for key, u in candidates.items():
            covered = np.zeros(n, bool)
            covered[left[l1(u[left]-a[right]) <= .1]] = True
            record[key] = covered[active].mean()
        support.append(record)
    return windows, pd.DataFrame(support)


if __name__ == "__main__":
    torch.set_num_threads(1)
    windows, support = zip(*(coverage(f"{c}-{s}") for c in CONFIGS for s in range(3)))
    pd.concat(windows).to_csv(OUT/"windows.csv", index=False)
    ranks = pd.read_csv(OUT.parent/"EXP-005/critic/summary.csv").query("history == 'common'")
    pd.concat(support).merge(ranks[["run", "stage", "agree_s20", "q1_range"]],
                             on=["run", "stage"]).to_csv(OUT/"support.csv", index=False)
