"""EXP-005 critic diagnostics at 1,000, 3,000 and 5,000 interactions (EXP-004 design).

Offline replay of validation development rows with the EXP-003 broker. No learning.

For each frozen snapshot, two broker histories are reconstructed exactly:
  common  the seed-0 Dirichlet benchmark submissions, identical for all twelve runs;
  own     the snapshot's own frozen validation submissions.
At validation indices 12, 41, ..., 447 five candidates branch from the identical
reconstructed state: repeat (resubmit pending), equal, concentrated (argmax pending),
replacement (99.1% in argmin pending) and actor (deterministic online choice).
Three continuations follow each candidate for 20 steps:
  online  frozen deterministic actor on its own observations          -> realised G_h
  fixed   subsequent submissions held at the candidate                 -> realised S_h
  target  frozen target actor with matched smoothing draws (TD3: 3)    -> Y_h = G_h + gamma^h min Q'
G_h and S_h are finite-horizon realised clipped rewards. Y_h adds a bootstrapped tail
from the same target networks; it is a reference, not a true expected Q-value.
E2 is the 005A execution diagnostic (two fills, market excluded) on the real broker.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.checkpoints import NETWORKS, read
from experiments.diagnose import advance, broker, development, reset
from experiments.exp005 import CONFIGS, OUT, ROOT, SEEDS, checkpoint, run_id
from scripts.holdings import broker_holdings
from scripts.TD3 import AgentConfig, build_agent

DATES = list(range(12, 460, 29))
STAGES = (1000, 3000, 5000)
HORIZON = 20
CANDIDATES = ("repeat", "equal", "concentrated", "replace", "actor")
CRITIC = OUT / "critic"


def frozen(path):
    ck = read(path)
    assert ck["kind"] == "networks", path
    agent = build_agent(**ck["architecture"], config=AgentConfig(**dict(ck["config"], device="cpu")))
    agent.actor.load_state_dict(ck["actor"])
    for name in NETWORKS:
        getattr(agent, name).load_state_dict(ck["states"][name])
    for model in (agent.actor, agent.actor_target, agent.critics, agent.critic_targets):
        model.eval().requires_grad_(False)
    agent.holdings_aware = ck["architecture"].get("state") == "holdings"
    return agent


def full_state(agent, pending, obs, env):
    return (pending, obs, broker_holdings(env)) if agent.holdings_aware else (pending, obs)


def values(agent, state, action):
    x = agent.replay_buffer.state_to_tensor(state)
    u = torch.as_tensor(action, dtype=torch.float32)[None]
    q = [c(x, u).item() for c in agent.critics]
    out = dict(q1=q[0], qmin=min(q))
    if len(q) == 2:
        out.update(q2=q[1], disagreement=abs(q[1] - q[0]))
    return out


def target(agent, state):
    x = agent.replay_buffer.state_to_tensor(state)
    a = agent.target_action(agent.actor_target(x))
    return a[0].numpy(), min(q(x, a).item() for q in agent.critic_targets)


def history(kind, config, seed, n):
    folder = ROOT / "validation" / ("random" if kind == "common" else f"{run_id(config, seed)}-{n}")
    rows = [json.loads(s) for s in (folder / "steps.jsonl").read_text().splitlines()]
    dtype = float if kind == "common" else np.float32
    return rows, [np.array(r["target"], dtype=dtype) for r in rows]


@lru_cache(maxsize=1)
def market():
    return development()


def prefix(env, trace, i):
    pending, obs = reset(env)
    for a in trace[:i]:
        (pending, obs), _, _ = advance(env, pending, a)
    return pending, obs


@torch.inference_mode()
def counterfactual(job):
    config, seed, n, kind = job
    m, data = market()
    env = broker(m, data)
    agent = frozen(checkpoint(config, seed, n))
    gamma, scale = agent.config.gamma, data["reward"]["scale"]
    ref, trace = history(kind, config, seed, n)
    output = []
    for i in DATES:
        pending, obs = prefix(env, trace, i)
        assert str(env.now()) == ref[i - 1]["date"]
        assert env.broker.net_liquidation_value() == ref[i]["value_before"]
        state0 = full_state(agent, pending, obs, env)
        actor = agent.select_action(state0, False)
        if kind == "own":
            np.testing.assert_array_equal(actor, trace[i])
        candidates = dict(repeat=pending, equal=np.full(10, .1, np.float32),
                          concentrated=np.eye(10, dtype=np.float32)[np.argmax(pending)],
                          replace=(.99 * np.eye(10)[np.argmin(pending)] + .001).astype(np.float32),
                          actor=actor)
        draws = [("online", -1), ("fixed", -1)] + [("target", d) for d in range(3 if agent.smoothing_active else 1)]
        for name, action in candidates.items():
            for mode, draw in draws:
                pending, obs = prefix(env, trace, i)
                state = full_state(agent, pending, obs, env)
                result = dict(run=run_id(config, seed), config=config, seed=seed, stage=n, history=kind,
                              index=i, date=str(env.now()), candidate=name, continuation=mode, draw=draw,
                              **values(agent, state, action))
                if agent.holdings_aware:
                    # Same state, holdings replaced by the pending vector (as if executed).
                    naive = (state[0], state[1], np.asarray(state[0], dtype=np.float32))
                    result["q1_naive_holdings"] = values(agent, naive, action)["q1"]
                if mode == "target":
                    agent.target_noise_generator.manual_seed(10000 + 10 * i + draw)
                u = action
                total = execution = 0.
                for j in range(HORIZON):
                    (pending, obs), row, done = advance(env, state[0], u)
                    assert not done
                    state = full_state(agent, pending, obs, env)
                    if j == 0:
                        assert row["value"] == ref[i]["value"] and row["reward"] == ref[i]["reward"]
                    if kind == "own" and name == "actor" and mode == "online":
                        assert row["value"] == ref[i + j]["value"] and row["quantities"] == ref[i + j]["quantities"]
                    total += gamma ** j * row["reward"]
                    if j < 2:
                        execution += gamma ** j * np.log1p(-row["execution_loss"] / row["value_before"])
                    if mode == "target":
                        u, tail = target(agent, state)
                    elif mode == "online":
                        u = agent.select_action(state, False)
                    if j == 0:
                        result["immediate"] = total
                        if mode == "target":
                            result["bellman"] = total + gamma * tail
                    if j == 1:
                        result.update(g2=total, e2=execution / scale,
                                      fill_cost=row["execution_loss"] / row["value_before"],
                                      fill_turnover=row["turnover"])
                    if j == 4:
                        result["g5"] = total
                result["g20"] = total
                if mode == "target":
                    result["td20"] = total + gamma ** HORIZON * tail
                output.append(result)
    return pd.DataFrame(output)


@torch.inference_mode()
def replay_probe(job):
    """Action and holdings sensitivity on the snapshot's own training replay states."""
    config, seed = job
    full = read(ROOT / "train" / run_id(config, seed) / "mid_episode.pt")
    cols = [c for c in full["replay"]]
    parts = 3 if full["architecture"].get("state") == "holdings" else 2
    pending, obs = cols[0], cols[1]
    held = cols[2] if parts == 3 else None
    rows = []
    for n in STAGES:
        agent = frozen(checkpoint(config, seed, n))
        active = torch.arange(len(pending)) < n
        active &= pending.sum(-1) > 0   # exclude all-cash reset states
        p, x = pending[active], obs[active].reshape(-1, 7, 10, 5)
        h = held[active] if held is not None else None
        ranges, actor_repeat, naive, swapped, actor_shift = [], [], [], [], []
        for k in range(0, len(p), 256):
            pb, xb = p[k:k + 256], x[k:k + 256]
            s = (pb, xb) if h is None else (pb, xb, h[k:k + 256])
            options = [pb, torch.full_like(pb, .1), torch.eye(10)[pb.argmax(1)],
                       .99 * torch.eye(10)[pb.argmin(1)] + .001, agent.policy(agent.actor(s))]
            q = torch.stack([agent.critics[0](s, a) for a in options])
            ranges.append(q.amax(0) - q.amin(0))
            actor_repeat.append(q[-1] - q[0])
            if h is not None:
                hb = h[k:k + 256]
                naive_s = (pb, xb, pb.clone())
                swap_s = (pb, xb, hb.roll(1, 0))
                naive.append(torch.stack([agent.critics[0](naive_s, a) for a in options]) - q)
                swapped.append(torch.stack([agent.critics[0](swap_s, a) for a in options]) - q)
                actor_shift.append((agent.policy(agent.actor(naive_s)) - options[-1]).abs().sum(1))
        r = torch.cat(ranges)
        row = dict(run=run_id(config, seed), config=config, seed=seed, stage=n, states=len(r),
                   mean_range=r.mean().item(), median_range=r.median().item(),
                   mean_abs_actor_repeat=torch.cat(actor_repeat).abs().mean().item())
        if naive:
            dn, ds = torch.cat(naive, 1), torch.cat(swapped, 1)
            row.update(mean_abs_q_naive_holdings=dn.abs().mean().item(),
                       mean_abs_q_swapped_holdings=ds.abs().mean().item(),
                       holdings_to_action_ratio=(dn.abs().mean(0) / r.clamp_min(1e-12)).median().item(),
                       actor_l1_naive_holdings=torch.cat(actor_shift).mean().item(),
                       mean_held_minus_pending=((h - p).abs().sum(1) / 2).mean().item())
        rows.append(row)
    return pd.DataFrame(rows)


@torch.inference_mode()
def alias_probe(job):
    """EXP-004 paired histories: identical window and pending, different holdings."""
    config, seed = job
    m, data = market()
    env = broker(m, data)
    out = []

    def weights(w):
        return np.array([w] + [(1 - w) / 9] * 9, dtype=np.float32)

    for n in STAGES:
        agent = frozen(checkpoint(config, seed, n))
        for shift in (0, 100, 250):
            for entry in (.03, .019):
                plan = [np.zeros(10, np.float32)] * shift + [weights(entry), weights(.015)]
                pending, obs = prefix(env, plan, len(plan))
                state = full_state(agent, pending, obs, env)
                cands = dict(repeat=pending, target=weights(.031), equal=np.full(10, .1, np.float32),
                             replace=(.99 * np.eye(10)[np.argmin(pending)] + .001).astype(np.float32))
                for name, a in cands.items():
                    q = values(agent, state, a)["q1"]
                    p2, o2 = prefix(env, plan, len(plan))
                    execution = 0.
                    s = (p2, o2)
                    for j in range(2):
                        s, row, _ = advance(env, s[0], a)
                        execution += agent.config.gamma ** j * np.log1p(-row["execution_loss"] / row["value_before"])
                    out.append(dict(run=run_id(config, seed), config=config, seed=seed, stage=n, shift=shift,
                                    entry=entry, candidate=name, q1=q,
                                    e2=execution / data["reward"]["scale"], held_ibm=float(state[2][0]) if agent.holdings_aware else np.nan))
    return pd.DataFrame(out)


def jobs():
    return [(c, s, n, kind) for c in CONFIGS for s in SEEDS for n in STAGES for kind in ("common", "own")]


def collect(workers=10):
    CRITIC.mkdir(parents=True, exist_ok=True)
    runs = [(c, s) for c in CONFIGS for s in SEEDS]
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        frames = list(pool.map(counterfactual, jobs()))
        replay = list(pool.map(replay_probe, runs))
        alias = list(pool.map(alias_probe, runs))
    pd.concat(frames).to_csv(CRITIC / "paths.csv.gz", index=False)
    pd.concat(replay).to_csv(CRITIC / "replay_sensitivity.csv", index=False)
    pd.concat(alias).to_csv(CRITIC / "alias.csv", index=False)


def _init():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)


def agreement(q, y):
    """Pairwise ordering agreement within date, excluding exact ties in either quantity."""
    pair = np.concatenate([np.sign(q[a] - q[b]) * np.sign(y[a] - y[b]) for a, b in combinations(q.columns, 2)])
    return (pair > 0).sum(), (pair < 0).sum()


def summarize():
    paths = pd.read_csv(CRITIC / "paths.csv.gz")
    rows, contrasts = [], []
    for (run, stage, kind), frame in paths.groupby(["run", "stage", "history"]):
        config, seed = run.split("-")
        online = frame[frame.continuation == "online"].set_index(["index", "candidate"])
        fixed = frame[frame.continuation == "fixed"].set_index(["index", "candidate"])
        tgt = frame[frame.continuation == "target"].groupby(["index", "candidate"]).mean(numeric_only=True)
        assert len(online) == len(fixed) == len(tgt) == len(DATES) * len(CANDIDATES)
        q = online.q1.unstack()
        row = dict(run=run, config=config, seed=int(seed), stage=stage, history=kind,
                   q1_range=(q.max(1) - q.min(1)).mean())
        for name, source, col in (("g20", online, "g20"), ("s5", fixed, "g5"), ("s20", fixed, "g20"),
                                  ("e2", online, "e2"), ("y20", tgt, "td20"), ("y1", tgt, "bellman")):
            y = source[col].unstack()
            wins, losses = agreement(q, y)
            row[f"agree_{name}"] = wins / (wins + losses)
            row[f"pairs_{name}"] = wins + losses
            row[f"range_{name}"] = (y.max(1) - y.min(1)).mean()
        row["range_ratio_y20"] = row["range_y20"] / row["q1_range"]
        if "q2" in online:
            row["disagreement"] = online.disagreement.mean()
        if "q1_naive_holdings" in online:
            row["holdings_sensitivity"] = (online.q1_naive_holdings - online.q1).abs().mean()
        base = online.xs("repeat", level=1)
        base_t, base_f = tgt.xs("repeat", level=1), fixed.xs("repeat", level=1)
        costly = worse_pref = 0
        for cand in CANDIDATES[1:]:
            c = online.xs(cand, level=1)
            ct, cf = tgt.xs(cand, level=1), fixed.xs(cand, level=1)
            prefer = c.q1 > base.q1
            costlier = c.fill_cost > base.fill_cost
            worse = c.g20 < base.g20
            costly += (prefer & costlier & worse).sum()
            worse_pref += (prefer & costlier).sum()
            contrasts.append(dict(run=run, config=config, seed=int(seed), stage=stage, history=kind,
                                  candidate=cand, delta_q1=(c.q1 - base.q1).mean(),
                                  delta_y1=(ct.bellman - base_t.bellman).mean(),
                                  delta_g2=(c.g2 - base.g2).mean(), delta_g20=(c.g20 - base.g20).mean(),
                                  delta_s5=(cf.g5 - base_f.g5).mean(), delta_e2=(c.e2 - base.e2).mean(),
                                  delta_y20=(ct.td20 - base_t.td20).mean(),
                                  fill_bp=1e4 * (c.fill_cost - base.fill_cost).mean(),
                                  q1_prefers=int(prefer.sum()), costlier=int(costlier.sum()),
                                  worse=int(worse.sum()), prefers_costlier_worse=int((prefer & costlier & worse).sum())))
        row["prefers_costlier_worse"] = costly / (len(DATES) * (len(CANDIDATES) - 1))
        row["prefers_costlier"] = worse_pref / (len(DATES) * (len(CANDIDATES) - 1))
        rows.append(row)
    pd.DataFrame(rows).to_csv(CRITIC / "summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(CRITIC / "contrasts.csv", index=False)
    # Pre-registered H1/H2 tests: holdings minus original, paired by seed.
    s = pd.DataFrame(rows).set_index(["config", "seed", "stage", "history"])
    paired = []
    for treated, control in (("B", "A"), ("D", "C")):
        for stage in STAGES:
            for kind in ("common", "own"):
                for seed in SEEDS:
                    a, b = s.loc[(treated, seed, stage, kind)], s.loc[(control, seed, stage, kind)]
                    paired.append(dict(pair=f"{treated}-{control}", stage=stage, history=kind, seed=seed,
                                       d_agree_g20=a.agree_g20 - b.agree_g20, d_agree_s5=a.agree_s5 - b.agree_s5,
                                       d_agree_e2=a.agree_e2 - b.agree_e2, d_q1_range=a.q1_range - b.q1_range,
                                       d_costly=a.prefers_costlier_worse - b.prefers_costlier_worse))
    pd.DataFrame(paired).to_csv(CRITIC / "paired.csv", index=False)


if __name__ == "__main__":
    _init()
    if sys.argv[1] == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    summarize()
