"""EXP-009B critic learning diagnostics on frozen historical snapshots (no learning).

At CRITIC_CHECKPOINTS (5000, 10000, 20000) for every algorithm and seed:

* Held-out candidate ranking on the common EXP-007/008 validation path (critic005.history,
  TD3-logit 5000 trace). Five candidates at each of the 16 predetermined dates
  (critic005.DATES): repeat, equal, concentrated, replace and actor. Each candidate is
  scored by Q1 and by realised 20-close discounted net reward under two continuations:
  "fixed" (the candidate resubmitted) and "online" (the frozen policy's deterministic
  action). Reported per state:
  - ranking agreement over the 10 candidate pairs (critic007.rank);
  - Q range;
  - contrast error, the mean absolute difference between Q contrasts and realised contrasts
    over pairs;
  - the realised range.
  The first four dates reproduce the EXP-008/009 subset.
  For SAC, Q1 is a soft value, so this is an economic-return ranking diagnostic, not soft-Q
  estimation error. Entropy bonuses along continuation paths can differ between candidates.
  Twenty closes truncate the infinite-horizon value for every algorithm, so contrast errors
  are descriptive.
* Feasible action-gradient direction. The gradient of Q1 with respect to the action at the
  policy's deterministic action is projected onto the simplex tangent space (mean
  removed). Reported: its cosine with the direction to the candidate with the highest
  realised online return, and its norm.
* Actor gradient contributions on the EXP-008 common replay batch (rows 10, 20, ..., 640 of
  EXP-008B arm A's replay). For SAC: the entropy term alpha log pi and the Q term -min Q
  (probe009.gradient_split). For DDPG and TD3-logit: the Q term only (zero penalties).
* Replay action coverage and exploration from the training logs. Over the most recent
  min(step, 10,000) submitted actions (the replay window), at each checkpoint:
  - mean half-L1 distance from equal weights;
  - share saturated (largest weight .99 or more);
  - normalised entropy of the largest-asset distribution;
  - mean pairwise half-L1 between 500 actions sampled at fixed positions;
  - over the last 1000 interactions, the share of interactions where exploration noise
    moved some asset by 2% or more (crossing the trade threshold);
  - the share of clean actions that are saturated;
  - for SAC, the temperature, kappa and policy entropy.

  python -m experiments.probe009b
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from experiments.critic005 import DATES, advance, broker, frozen, full_state, history, market, prefix
from experiments.critic007 import rank
from experiments.exp009b import ALGORITHMS, CRITIC_CHECKPOINTS, OUT, prior, snapshot, train_folder
from experiments.probe008 import gradient as td3_gradient
from experiments.probe009 import gradient_split, td3_replay
from experiments.sac009 import load_agent

HORIZON, GAMMA = 20, .99


def load(c, seed, step):
    if c == "C":
        return load_agent(snapshot(c, seed, step))[0]
    return frozen(snapshot(c, seed, step))


def direction(agent, s, a, best):
    u = torch.tensor(a, dtype=torch.float32)[None].requires_grad_(True)
    q = agent.critics[0](s, u).sum()
    (g,) = torch.autograd.grad(q, u)
    g = (g[0] - g[0].mean()).numpy()
    d = best - a
    nd, ng = np.linalg.norm(d), np.linalg.norm(g)
    return (float(g @ d / (ng * nd)) if nd > 1e-9 and ng > 0 else np.nan), float(ng)


def histories(agent, c, seed, step):
    env = broker(*market())
    ref, trace = history("common", "D", seed, 5000)
    rows, states = [], []
    for i in DATES:
        p, x = prefix(env, trace, i)
        assert env.broker.net_liquidation_value() == ref[i]["value_before"]
        state = full_state(agent, p, x, env)
        s = agent.replay_buffer.state_to_tensor(state)
        actor = np.asarray(agent.select_action(state, False), dtype=np.float32)
        candidates = dict(repeat=p, equal=np.full(10, .1, np.float32),
                          concentrated=np.eye(10, dtype=np.float32)[p.argmax()],
                          replace=(.99 * np.eye(10)[p.argmin()] + .001).astype(np.float32), actor=actor)
        for name, a in candidates.items():
            with torch.no_grad():
                row = dict(algorithm=ALGORITHMS[c], seed=seed, step=step, index=i, candidate=name,
                           q=agent.critics[0](s, torch.tensor(a, dtype=torch.float32)[None]).item())
            for mode in ("fixed", "online"):
                pending, _ = prefix(env, trace, i)
                order, total = a, 0.
                for j in range(HORIZON):
                    (pending, x2), r, done = advance(env, pending, order)
                    assert not done
                    if j == 0:
                        assert r["reward"] == ref[i]["reward"]
                    total += GAMMA ** j * r["reward"]
                    if mode == "online":
                        order = agent.select_action(full_state(agent, pending, x2, env), False)
                row[mode] = total
            rows.append(row)
        best = max(rows[-5:], key=lambda r: r["online"])["candidate"]
        cos, norm = direction(agent, s, actor, candidates[best])
        states.append(dict(algorithm=ALGORITHMS[c], seed=seed, step=step, index=i, best=best,
                           gradient_cosine=cos, gradient_norm=norm))
    return rows, states


def coverage(c, seed):
    out = []
    targets, explore, clean_sat, extra = [], [], [], []
    with (train_folder(c, seed) / "steps.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            targets.append(r["target"])
            explore.append(r.get("exploration_threshold_assets", 0) > 0)
            cw = r.get("clean_weights")
            clean_sat.append(max(cw) >= .99 if cw is not None else max(r["target"]) >= .99)
            extra.append((r.get("temperature"), r.get("policy_kappa"), r.get("policy_entropy")))
    a = np.asarray(targets)
    for step in CRITIC_CHECKPOINTS:
        w = a[max(0, step - 10_000):step]
        lead = np.bincount(w.argmax(1), minlength=10) / len(w)
        h = -(lead[lead > 0] * np.log(lead[lead > 0])).sum() / np.log(10)
        idx = np.linspace(0, len(w) - 1, 500).astype(int)
        sub = w[idx]
        pair = .5 * np.abs(sub[:, None] - sub[None]).sum(-1)
        last = slice(step - 1000, step)
        row = dict(algorithm=ALGORITHMS[c], seed=seed, step=step, replay_size=len(w),
                   replay_equal_distance=float((.5 * np.abs(w - .1).sum(1)).mean()),
                   replay_saturated=float((w.max(1) >= .99).mean()), replay_leader_entropy=float(h),
                   replay_pairwise=float(pair[np.triu_indices(500, 1)].mean()),
                   explore_threshold=float(np.mean(explore[last])), clean_saturated=float(np.mean(clean_sat[last])))
        if c == "C":
            t = np.array([e for e in extra[last]], dtype=float)
            row.update(temperature=np.nanmean(t[:, 0]), kappa=np.nanmean(t[:, 1]), policy_entropy=np.nanmean(t[:, 2]))
        out.append(row)
    return out


def probe(job):
    c, seed = job
    torch.set_num_threads(1)
    batch = td3_replay(seed)
    rank_rows, state_rows, grads = [], [], []
    for step in CRITIC_CHECKPOINTS:
        agent = load(c, seed, step)
        r, s = histories(agent, c, seed, step)
        rank_rows += r
        state_rows += s
        if c == "C":
            g = gradient_split(agent, batch)
        else:
            g = td3_gradient(agent, batch)
            agent.actor.requires_grad_(False)
        grads.append(dict(algorithm=ALGORITHMS[c], seed=seed, step=step, **g))
    return rank_rows, state_rows, grads, coverage(c, seed)


def summarise(df):
    rows = []
    for (alg, seed, step, i), f in df.groupby(["algorithm", "seed", "step", "index"]):
        def delta(k):
            y = f[k].values
            return (y[:, None] - y)[np.triu_indices(len(y), 1)]
        rows.append(dict(algorithm=alg, seed=seed, step=step, index=i, first_four=i in DATES[:4],
                         q_range=np.ptp(f.q.values), online_range=np.ptp(f.online.values),
                         online_rank=rank(delta("q"), delta("online")), fixed_rank=rank(delta("q"), delta("fixed")),
                         online_contrast_error=np.abs(delta("q") - delta("online")).mean(),
                         fixed_contrast_error=np.abs(delta("q") - delta("fixed")).mean()))
    return pd.DataFrame(rows)


def main(workers=3):
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(probe, [(c, s) for c in "ABC" for s in prior.SEEDS]))
    ranks = pd.DataFrame([r for p in parts for r in p[0]])
    ranks.to_csv(OUT / "critic_probe.csv", index=False)
    pd.DataFrame([r for p in parts for r in p[1]]).to_csv(OUT / "critic_directions.csv", index=False)
    pd.DataFrame([r for p in parts for r in p[2]]).to_csv(OUT / "critic_gradients.csv", index=False)
    pd.DataFrame([r for p in parts for r in p[3]]).to_csv(OUT / "critic_coverage.csv", index=False)
    s = summarise(ranks)
    s.to_csv(OUT / "critic_rankings.csv", index=False)
    print(s.groupby(["algorithm", "step"])[["online_rank", "fixed_rank", "q_range", "online_contrast_error"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
