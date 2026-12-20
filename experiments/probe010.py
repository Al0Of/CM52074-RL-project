"""EXP-010 policy-preference and value diagnostics on frozen historical snapshots (no learning).

PPO has no action-value function, so the EXP-009B Q ranking is not computed for it and its
state-value function is never compared with Q-ranking metrics. Instead, on the same common
held-out history (critic005, 16 dates, identical states for every algorithm):

* Policy preference. For each candidate a among repeat, equal, concentrated and replace
  (the EXP-009B candidates other than the policy's own action), preference = minus the half-L1
  distance between the policy's deterministic allocation m(s) and a. Dirichlet densities are
  not used because several candidates lie on the simplex boundary. Reported per date over the
  6 candidate pairs, against the realised 20-close discounted net reward of resubmitting the
  candidate ("fixed" continuation, policy independent):
  - preference_rank: agreement of preferences with realised returns;
  - change_rank: agreement of preference changes since the untrained actor with realised
    returns (did training move the policy towards candidates that realised more?).
  Computed for PPO at 0, 5000, 10000 and 20000 and, from the EXP-009B snapshots, for DDPG,
  TD3-logit and SAC at 5000, 10000 and 20000 (their untrained actors as references).
* Value association (PPO only, descriptive). V(s) at each date with the realised 20-close
  discounted reward of following the frozen deterministic PPO policy (online continuation).
  V estimates the stochastic policy's untruncated discounted return, so only rank
  correlation across dates is reported, not an error.
* Replay-free exploration coverage from the PPO training log (last 1000 interactions before
  each checkpoint): share of sampled targets moving some asset by 2% or more from the mean,
  saturation of mean allocations, and half-L1 distance of submitted targets from equal weights.

  python -m experiments.probe010
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from experiments import exp009b, exp010
from experiments.critic005 import DATES, advance, broker, full_state, history, market, prefix
from experiments.critic007 import rank
from experiments.exp008 import prior
from experiments.probe009b import load as load009b

HORIZON, GAMMA = 20, .99
FIXED = ("repeat", "equal", "concentrated", "replace")
OUT = exp010.OUT


def candidates(p):
    return dict(repeat=p, equal=np.full(10, .1, np.float32), concentrated=np.eye(10, dtype=np.float32)[p.argmax()],
                replace=(.99 * np.eye(10)[p.argmin()] + .001).astype(np.float32))


def states():
    """The 16 probe states (pending, window, holdings) and the four fixed candidates' realised returns."""
    env = broker(*market())
    ref, trace = history("common", "D", 0, 5000)
    out = []
    for i in DATES:
        p, x = prefix(env, trace, i)
        assert env.broker.net_liquidation_value() == ref[i]["value_before"]
        holdings = full_state(type("A", (), {"holdings_aware": True}), p, x, env)[2]
        fixed = {}
        for name, a in candidates(p).items():
            pending, _ = prefix(env, trace, i)
            total = 0.
            for j in range(HORIZON):
                (pending, _), r, done = advance(env, pending, a)
                assert not done
                total += GAMMA ** j * r["reward"]
            fixed[name] = total
        out.append(dict(index=i, state=(p, x, holdings), fixed=fixed))
    return out


def ppo_online(agent, i):
    env = broker(*market())
    _, trace = history("common", "D", 0, 5000)
    p, x = prefix(env, trace, i)
    order = agent.select_action(full_state(agent, p, x, env), False)
    pending, total = p, 0.
    for j in range(HORIZON):
        (pending, x2), r, done = advance(env, pending, order)
        assert not done
        total += GAMMA ** j * r["reward"]
        order = agent.select_action(full_state(agent, pending, x2, env), False)
    return total


def preferences(mean, fixed_candidates):
    return {k: -.5 * float(np.abs(mean - a).sum()) for k, a in fixed_candidates.items()}


def pair_deltas(d):
    y = np.array([d[k] for k in FIXED])
    return (y[:, None] - y)[np.triu_indices(len(y), 1)]


def probe_ppo(seed):
    torch.set_num_threads(1)
    probes = states()
    rows, base = [], None
    for step in exp010.PROBE_CHECKPOINTS:
        agent, _ = exp010.load_agent(exp010.snapshot(seed, step))
        agent.holdings_aware = True
        for pr in probes:
            m = agent.select_action(pr["state"], noise=False)
            pref = preferences(m, candidates(pr["state"][0]))
            rows.append(dict(algorithm="PPO", seed=seed, step=step, index=pr["index"], mean=m.tolist(),
                             value=agent.state_value(pr["state"]), online=ppo_online(agent, pr["index"]),
                             **{f"pref_{k}": v for k, v in pref.items()}, **{f"fixed_{k}": v for k, v in pr["fixed"].items()}))
    return rows


def probe_other(job):
    c, seed = job
    torch.set_num_threads(1)
    probes = states()
    rows = []
    for step in (0, *exp009b.CRITIC_CHECKPOINTS):
        agent = load009b(c, seed, step) if step else untrained(c, seed)
        for pr in probes:
            m = np.asarray(agent.select_action(pr["state"], noise=False), dtype=np.float32)
            pref = preferences(m, candidates(pr["state"][0]))
            rows.append(dict(algorithm=exp009b.ALGORITHMS[c], seed=seed, step=step, index=pr["index"],
                             mean=m.tolist(), **{f"pref_{k}": v for k, v in pref.items()},
                             **{f"fixed_{k}": v for k, v in pr["fixed"].items()}))
    return rows


def untrained(c, seed):
    if c == "C":
        return load009b(c, seed, 0)
    from experiments.checkpoints import Policy
    agent = Policy(exp009b.snapshot(c, seed, 0), untrained=True)
    return type("U", (), {"select_action": lambda self, s, noise=False: agent.preprocessed(*s)})()


def summarise(df):
    out = []
    for (alg, seed, i), f in df.groupby(["algorithm", "seed", "index"]):
        f = f.set_index("step")
        base = {k: f.loc[0, f"pref_{k}"] for k in FIXED}
        fixed = {k: f.iloc[0][f"fixed_{k}"] for k in FIXED}
        for step in f.index:
            if step == 0:
                continue
            pref = {k: f.loc[step, f"pref_{k}"] for k in FIXED}
            change = {k: pref[k] - base[k] for k in FIXED}
            out.append(dict(algorithm=alg, seed=seed, step=step, index=i,
                            preference_rank=rank(pair_deltas(pref), pair_deltas(fixed)),
                            change_rank=rank(pair_deltas(change), pair_deltas(fixed))
                            if np.abs(pair_deltas(change)).max() > 1e-6 else np.nan,
                            distance_from_untrained=float(.5 * np.abs(np.array(f.loc[step, "mean"])
                                                                      - np.array(f.loc[0, "mean"])).sum()),
                            equal_distance=float(.5 * np.abs(np.array(f.loc[step, "mean"]) - .1).sum())))
    return pd.DataFrame(out)


def value_association(df):
    p = df[df.algorithm == "PPO"]
    return pd.DataFrame([dict(seed=s, step=st, spearman=spearmanr(f.value, f.online).statistic,
                              value_mean=f.value.mean(), online_mean=f.online.mean())
                         for (s, st), f in p.groupby(["seed", "step"])])


def coverage(seed):
    rows = [json.loads(l) for l in (exp010.train_folder(seed) / "steps.jsonl").read_text().splitlines()]
    out = []
    for step in exp010.PROBE_CHECKPOINTS[1:]:
        w = rows[step - 1000:step]
        target = np.array([r["target"] for r in w])
        clean = np.array([r["clean_weights"] for r in w])
        out.append(dict(seed=seed, step=step, threshold_crossing=float(np.mean([r["exploration_threshold_assets"] > 0 for r in w])),
                        exploration_l1=float(np.mean([r["exploration_l1"] for r in w])),
                        mean_saturated=float((clean.max(1) >= .99).mean()),
                        target_equal_distance=float((.5 * np.abs(target - .1).sum(1)).mean()),
                        kappa=float(np.mean([r["policy_kappa"] for r in w]))))
    return out


def main(workers=2):
    with ProcessPoolExecutor(workers) as pool:
        ppo = list(pool.map(probe_ppo, prior.SEEDS))
        other = list(pool.map(probe_other, [(c, s) for c in "ABC" for s in prior.SEEDS]))
    df = pd.DataFrame([r for part in ppo + other for r in part])
    for k in FIXED:   # the fixed continuations are policy independent: identical for every algorithm
        assert df.groupby("index")[f"fixed_{k}"].nunique().max() == 1
    old = pd.read_csv(exp009b.OUT / "critic_probe.csv")
    old = old[old.candidate.isin(FIXED)].groupby(["index", "candidate"]).fixed.agg(["min", "max"])
    for (i, k), r in old.iterrows():
        v = df[df["index"] == i][f"fixed_{k}"].iloc[0]
        assert abs(r["min"] - v) < 1e-9 and abs(r["max"] - v) < 1e-9, (i, k)
    df.to_json(OUT / "policy_probe.jsonl", orient="records", lines=True)
    s = summarise(df)
    s.to_csv(OUT / "policy_preferences.csv", index=False)
    value_association(df).to_csv(OUT / "value_association.csv", index=False)
    pd.DataFrame([r for seed in prior.SEEDS for r in coverage(seed)]).to_csv(OUT / "exploration.csv", index=False)
    print(s.groupby(["algorithm", "step"])[["preference_rank", "change_rank", "distance_from_untrained",
                                            "equal_distance"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
