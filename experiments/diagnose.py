"""EXP-004. Offline replay only, with the EXP-003 broker and development prefix."""
import hashlib
import io
import json
import sys
import warnings
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.env2_adapter import preprocessing, verify_buy_and_hold
from experiments.execution import install, account
from experiments.pilot_report import financial, LABELS
from scripts.Env2 import Enviroment

ROOT = Path("../CM52074-EXP003")
OUT = Path("experiments/results/EXP-004")
TRAINED = list(LABELS)[:4]
SPREADS = [.01, 0., .0001, .0005, .001, .0025, .005]


def reference(key, train=False):
    folder = ROOT / "final" / ("pilot" if train else "validation")
    return folder / (key + ("-5000" if key in TRAINED and not train else ""))


def rows(key, train=False):
    return [json.loads(x) for x in (reference(key, train)/"steps.jsonl").read_text().splitlines()]


def development():
    data = json.loads((reference("ddpg")/"run.json").read_text())["data"]
    assert data["sha256"] == json.loads((ROOT/"manifest.json").read_text())["sha256"]
    # Read two headers and exactly 1,508 + 503 sessions. No holdout frame.
    with (ROOT/"ohlcv.csv").open("rb", buffering=0) as f:
        prefix = b"".join(islice(f, 2013))
    raw = pd.read_csv(io.BytesIO(prefix), header=[0, 1], index_col=0, parse_dates=[0])
    assert len(raw) == 2011 and str(raw.index[-1]) == data["split"]["validation"]["last"]
    market = Enviroment(**data["environment"]).prepare_data(raw=raw)
    scale = float(np.log(market.Y_splits[0]).diff().std().mean())
    assert scale == data["reward"]["scale"]
    return market, data


def broker(market, data, spread=.01):
    market.spread = spread
    env = market._make_env(market.X_splits[1], market.Y_splits[1])
    env._reward.scale = data["reward"]["scale"]
    for k, v in preprocessing(market, selected=(1, env)).items():
        assert v == data[k]
    return env


def reset(env, hold=False):
    obs = env.reset()
    install(env, hold=hold)
    return np.zeros(10), obs


def advance(env, pending, action, hold=False):
    before = float(env.broker.net_liquidation_value())
    obs, r, done, info = env.step(action)
    row = account(env, action, pending, info, hold)
    row.update(value_before=before, reward=float(r), date=str(env.now()))
    expected = np.clip(np.log(row["value"]/before)/env._reward.scale, -2, 2)
    assert abs(expected-r) < 1e-9
    return (action, obs), row, done


def actions(key, records):
    dtype = np.float32 if key in TRAINED + ["untrained"] else float
    return [np.array(r["target"], dtype=dtype) if r["target"] is not None else np.zeros(10)
            for r in records]


def spread_audit():
    market, data = development()
    results = []
    for spread in SPREADS:
        env = broker(market, data, spread)
        for key in LABELS:
            hold = key == "buy-hold"
            state = reset(env, hold)
            records = rows(key)
            history = []
            for ref, a in zip(records, actions(key, records), strict=True):
                state, row, done = advance(env, state[0], a, hold)
                assert row["date"] == ref["date"]
                if spread == .01:
                    for field, v in row.items():
                        assert ref[field] == v, (key, row["date"], field, ref[field], v)
                history.append(row)
            assert done and len(history) == 489
            if hold:
                verify_buy_and_hold(history)
            metrics = financial(pd.DataFrame(history))
            assert not metrics["violations"]
            results.append(dict(policy=key, spread=spread, **metrics))
        print("completed", spread, flush=True)
    pd.DataFrame(results).sort_values(["policy", "spread"]).to_csv(OUT/"spread.csv", index=False)


def frozen(key):
    from experiments.checkpoints import read
    from scripts.TD3 import AgentConfig, build_agent

    folder = reference(key, True)
    check = json.loads((reference(key)/"run.json").read_text())
    assert hashlib.sha256((folder/"actor.pt").read_bytes()).hexdigest() == check["checkpoint_sha256"]
    ck = read(folder/"mid_episode.pt")
    assert dict(ck["data"], active_split="validate") == check["data"]
    cfg = AgentConfig(**dict(ck["config"], device="cpu"))
    agent = build_agent(**ck["architecture"], config=cfg)
    agent.actor.load_state_dict(ck["actor"])
    for name in ("actor_target", "critics", "critic_targets"):
        getattr(agent, name).load_state_dict(ck["states"][name])
    for model in (agent.actor, agent.actor_target, agent.critics, agent.critic_targets):
        model.eval().requires_grad_(False)
    return agent, ck


def target(agent, state):
    x = agent.replay_buffer.state_to_tensor(state)
    a = agent.target_action(agent.actor_target(x))
    return a[0].numpy(), min(q(x, a).item() for q in agent.critic_targets)


def values(agent, state, a):
    x = agent.replay_buffer.state_to_tensor(state)
    u = torch.as_tensor(a, dtype=torch.float32)[None]
    q = [c(x, u).item() for c in agent.critics]
    result = dict(q1=q[0], qmin=min(q))
    if len(q) == 2:
        result.update(q2=q[1], disagreement=abs(q[1]-q[0]))
    return result


@torch.inference_mode()
def counterfactual(key):
    market, data = development()
    env = broker(market, data)
    agent, _ = frozen(key)
    gamma = agent.config.gamma
    ref = rows(key)
    trace = actions(key, ref)
    output = []
    for i in range(12, 460, 29):
        pending = trace[i-1]
        candidates = dict(repeat=pending, equal=np.full(10, .1),
                          concentrated=np.eye(10)[pending.argmax()],
                          replace=.99*np.eye(10)[pending.argmin()]+.001, actor=trace[i])
        for name, action in candidates.items():
            for draw in range(-1, 3 if agent.smoothing_active else 1):
                # Reconstruct the complete prefix, including skipped trades and cash.
                reset(env)
                for a in trace[:i]:
                    obs, _, _, _ = env.step(a)
                state = (pending, obs)
                assert str(env.now()) == ref[i-1]["date"]
                assert env.broker.net_liquidation_value() == ref[i]["value_before"]
                np.testing.assert_array_equal(agent.select_action(state, False), trace[i])
                result = dict(policy=key, index=i, date=str(env.now()), candidate=name,
                              continuation="online" if draw < 0 else "target", draw=draw,
                              **values(agent, state, action))
                # Matched innovations across branches. The candidate itself is never smoothed.
                agent.target_noise_generator.manual_seed(10000 + 10*i + draw)
                u = action
                total = costs = raw = 0.
                for j in range(20):
                    state, row, done = advance(env, state[0], u)
                    assert not done
                    if j == 0 or (name == "actor" and draw < 0):
                        assert row["value"] == ref[i+j]["value"] and row["reward"] == ref[i+j]["reward"]
                        assert row["quantities"] == ref[i+j]["quantities"]
                    total += gamma**j * row["reward"]
                    costs += row["execution_loss"]/row["value_before"]
                    raw += np.log(row["value"]/row["value_before"])
                    if draw >= 0:
                        u, tail = target(agent, state)
                    else:
                        u = agent.select_action(state, False)
                    if j == 0:
                        result["immediate"] = total
                        if draw >= 0:
                            result["bellman"] = total + gamma*tail
                    if j == 1:
                        result.update(g2=total, fill_cost=row["execution_loss"]/row["value_before"],
                                      fill_turnover=row["turnover"])
                    if j == 4:
                        result["g5"] = total
                result.update(g20=total, log20=raw, cost20=costs)
                if draw >= 0:
                    result["td20"] = total + gamma**20*tail
                output.append(result)
        print(key, i, flush=True)
    pd.DataFrame(output).to_csv(OUT/f"{key}.csv", index=False)


def reward_audit():
    market, data = development()
    scale = data["reward"]["scale"]
    env = broker(market, data)
    state = reset(env)
    ref = rows("ddpg")
    for u, record in zip(actions("ddpg", ref), ref, strict=True):
        now = env.now()
        np.testing.assert_array_equal(state[1], env.X.loc[:now].tail(7).values)
        prices = env.Y.loc[now]
        obs, r, done, info = env.step(u)
        req = info["_rebalancing"]
        assert req.time == now and str(env.now()) == record["date"]
        assert r == record["reward"] and req.context_pre.nlv == record["value_before"]
        np.testing.assert_array_equal(state[0], req.original)
        for trade in req.trades:
            mid = (trade.ask_price + trade.bid_price)/2
            assert abs(mid - prices[trade.contract]) < 1e-10
        state = (u, obs)
    assert done
    np.testing.assert_array_equal(obs, env.X.loc[:env.now()].tail(7).values)
    results = []
    for training in (True, False):
        for key in TRAINED if training else LABELS:
            d = pd.DataFrame(rows(key, training))
            raw = np.log(d.value/d.value_before)
            np.testing.assert_allclose(d.reward, np.clip(raw/scale, -2, 2), rtol=0, atol=1e-9)
            if training:
                agent, ck = frozen(key)
                pending, obs, a, reward, nxt, obs_next, terminal = [v.numpy() for v in ck["replay"]]
                np.testing.assert_array_equal(a, np.stack(d.target))
                np.testing.assert_array_equal(nxt, a)
                np.testing.assert_array_equal(reward, d.reward)
                assert not terminal.any()
                x = market.X_splits[0].clip(-5, 5)
                t = x.index.get_indexer(pd.to_datetime(d.date))
                assert min(t) >= 7
                windows = x.to_numpy(dtype=np.float32)
                np.testing.assert_array_equal(obs, windows[t[:, None]+np.arange(-7, 0)])
                np.testing.assert_array_equal(obs_next, windows[t[:, None]+np.arange(-6, 1)])
                starts = np.r_[True, d.data_end.values[:-1]]
                assert starts.sum() == 4 and not pending[starts].any()
                np.testing.assert_array_equal(pending[~starts], a[:-1][~starts[1:]])
                assert agent.config.gamma == .99
            for ep, z in d.groupby("episode"):
                r = raw.loc[z.index].to_numpy()
                weight = .99**np.arange(len(r))
                results.append(dict(policy=key, split="train" if training else "validation",
                                    episode=ep, steps=len(r), raw_log=r.sum(), scaled=r.sum()/scale,
                                    clipped=z.reward.sum(), discounted=weight @ z.reward,
                                    discounted_unclipped=weight @ (r/scale),
                                    lower=(r/scale < -2).sum(), upper=(r/scale > 2).sum()))
    pd.DataFrame(results).to_csv(OUT/"rewards.csv", index=False)


def alias_audit():
    market, data = development()
    env = broker(market, data)
    result = []
    for shift in (0, 100, 250):
        states = []
        def weights(w):
            return np.array([w] + [(1-w)/9]*9)
        for entry in (.03, .019):
            state = reset(env)
            for a in [np.zeros(10)]*shift + [weights(entry), weights(.015)]:
                state, past, _ = advance(env, state[0], a)
            states.append(state)
            date = str(env.now())
            state, common, _ = advance(env, state[0], weights(.031))
            _, fill, _ = advance(env, state[0], weights(.031))
            assert common["trades"] == 0
            result.append(dict(date=date, entry=entry, asset_weight=past["holdings"][0],
                               cash_weight=past["cash_weight"], cash=past["cash"],
                               trades=fill["trades"], execution_loss=fill["execution_loss"],
                               loss_bp=10000*fill["execution_loss"]/fill["value_before"],
                               turnover=fill["turnover"], error=fill["allocation_error"]))
        for v, w in zip(*states):
            np.testing.assert_array_equal(v, w)
        assert result[-2]["trades"] == 0 and result[-1]["execution_loss"] > 0
    pd.DataFrame(result).to_csv(OUT/"alias.csv", index=False)


def summarize():
    """Average matched target draws before comparing candidates within a date."""
    from itertools import combinations
    ranks, contrasts = [], []
    for key in TRAINED:
        frame = pd.read_csv(OUT/f"{key}.csv")
        assert frame.groupby("index").immediate.nunique().max() == 1
        for mode, raw in frame.groupby("continuation"):
            z = raw.groupby(["index", "candidate"]).mean(numeric_only=True)
            assert len(z) == 80
            diff = z.sub(z.xs("repeat", level=1), level="index")
            for choice, block in diff.groupby("candidate"):
                a = z.xs(choice, level=1)
                row = dict(policy=key, continuation=mode, candidate=choice, states=len(block),
                           higher_q1=(block.q1 > 0).sum(), costlier=(block.fill_cost > 0).sum(),
                           worse=(block.g20 < 0).sum(),
                           preferred_costlier_worse=((block.q1 > 0) & (block.fill_cost > 0) & (block.g20 < 0)).sum())
                for col in ["q1", "q2", "qmin", "fill_cost", "g2", "g5", "g20", "td20", "bellman"]:
                    if col in block and block[col].notna().any():
                        row["delta_"+col] = block[col].mean()
                if "disagreement" in a:
                    row["mean_disagreement"] = a.disagreement.mean()
                contrasts.append(row)
            for critic in ["q1", "q2", "qmin"]:
                if critic not in z:
                    continue
                q = z[critic].unstack()
                for col in (["g2", "g5", "g20"] if mode == "online" else ["g20", "bellman", "td20"]):
                    y = z[col].unstack()
                    pair = np.concatenate([np.sign(q[i]-q[j])*np.sign(y[i]-y[j])
                                           for i, j in combinations(q.columns, 2)])
                    row = dict(policy=key, continuation=mode, critic=critic, comparison=col,
                               wins=(pair>0).sum(), losses=(pair<0).sum(), ties=(pair==0).sum(),
                               concordance=(pair>0).sum()/(pair!=0).sum(),
                               q_range=(q.max(axis=1)-q.min(axis=1)).mean(),
                               outcome_range=(y.max(axis=1)-y.min(axis=1)).mean())
                    if col in ("bellman", "td20"):
                        row.update(mean_residual=(q-y).values.mean(),
                                   mae=np.abs(q-y).values.mean(),
                                   within_state_mae=np.abs((q-y).sub((q-y).mean(axis=1), axis=0)).values.mean())
                    ranks.append(row)
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT/"rankings.csv", index=False)
    s = pd.read_csv(OUT/"spread.csv")
    ref = pd.read_csv(OUT.parent/"EXP-003"/"validation.csv")
    for k in LABELS:
        x = s[(s.policy==k) & (s.spread==.01)]
        y = ref[(ref.policy==k) & ref.trained_steps.isin([0,5000])]
        np.testing.assert_array_equal(x.iloc[:,2:].values, y[x.columns[2:]].values)


@torch.inference_mode()
def replay_sensitivity():
    """Test whether weak Q separation is confined to held-out dates."""
    result = []
    for key in TRAINED:
        agent, ck = frozen(key)
        pending, obs, a, _, _, _, _ = ck["replay"]
        # Exclude all cash resets. No broker outcomes inferred from this probe.
        active = pending.sum(-1) > 0
        gaps = []
        for p, x, u in zip(*(v[active].split(128) for v in (pending, obs, a)), strict=True):
            s = p, x.reshape(-1, 7, 10, 5)
            actor = agent.policy(agent.actor(s))
            replace = .99*torch.eye(10)[p.argmin(dim=1)] + .001
            concentrated = torch.eye(10)[p.argmax(dim=1)]
            options = [p, torch.full_like(p, .1), concentrated, replace, actor]
            q = torch.stack([agent.critics[0](s, v) for v in options])
            gaps.append(torch.stack([q.amax(0)-q.amin(0), q[-1]-q[0],
                                     agent.critics[0](s, u)-q[0], q[0]], dim=1))
        g = torch.cat(gaps).numpy()
        result.append(dict(policy=key, states=len(g), mean_range=g[:,0].mean(),
                           mean_abs_actor_repeat=np.abs(g[:,1]).mean(),
                           mean_abs_recorded_repeat=np.abs(g[:,2]).mean(),
                           sd_repeat_across_states=g[:,3].std()))
    pd.DataFrame(result).to_csv(OUT/"replay_sensitivity.csv", index=False)


def figure():
    from experiments.pilot_report import COLORS
    import matplotlib.pyplot as plt

    data = pd.read_csv(OUT/"spread.csv")
    comp = pd.read_csv(OUT/"contrasts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    ax, right = axes
    for key in LABELS:
        d = data[data.policy == key]
        ax.plot(d.spread*10000, d.cumulative*100, marker=".", color=COLORS[key],
                label=LABELS[key], ls="--" if key in ("untrained", "buy-hold") else "-")
    ax.set(xlabel="Quoted spread (basis points)", ylabel="Validation return (%)",
           xticks=[0, 10, 25, 50, 100])
    ax.set_title("Frozen submissions over 489 steps", loc="left")
    ax.legend(fontsize=8, ncol=2, frameon=False, loc="lower left")
    x = np.arange(4)
    d = comp[(comp.candidate == "actor") & (comp.continuation == "target")].set_index("policy").loc[TRAINED]
    for off, col, name, color in [(-.24, "delta_q1", "Critic 1", "#2453b2"),
                                   (0, "delta_bellman", "One-step target", "#cc7a11"),
                                   (.24, "delta_td20", "20-step target", "#087c87")]:
        right.bar(x+off, d[col], .23, color=color, label=name)
    right.set_xticks(x, [LABELS[k] for k in TRAINED], fontsize=9)
    right.set(ylabel="Difference in discounted reward units", ylim=(-.5,.1))
    right.set_title("Actor minus repeat across 16 dates", loc="left")
    right.legend(loc="lower right", frameon=False, fontsize=9)
    for a in axes:
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y", alpha=.18)
        a.axhline(0, lw=.6, color="#52627b")
    fig.savefig(OUT/"diagnostics.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="The inplace keyword.*")
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "spread":
        spread_audit()
    elif sys.argv[1] in TRAINED:
        counterfactual(sys.argv[1])
    elif sys.argv[1] == "audit":
        reward_audit()
        alias_audit()
    elif sys.argv[1] == "summary":
        summarize()
        replay_sensitivity()
        figure()
    else:
        raise SystemExit("choose spread, audit, ddpg, twin, logit, projection or summary")
