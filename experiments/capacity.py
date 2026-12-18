"""EXP-005A: supervised representational-capacity diagnostic for the attention critic.

Provisional individual research. Generated prices only; no historical data, no RL.

Question: can Chris's critic architecture represent broker execution-cost differences
between candidate allocations, and does adding actual holdings (scripts/holdings.py)
improve that representation?

Histories. Every history starts from cash on a generated sub-window, submits a short
prefix of 1-6 targets through the EXP-003 broker rules (1% quoted spread, 2 bp
commission, 2% eligibility threshold, one-step delay, sales first, proportional
funding) and stops at a decision point t. The decision state is
(pending p_t, seven-session window, actual holdings h_t).

Target. One-step delay means the candidate a submitted at t executes at t+1, after the
pending target p_t executes at t. Each branch therefore takes two broker steps with the
candidate submitted at both (subsequent submissions held fixed):

    E2(s, a) = [log(post_t / pre_t) + gamma * log(post_t+1 / pre_t+1)] / scale

The first fill executes p_t (action independent, but dependent on h_t). The second
executes a against the holdings left by the first fill and one price move. Market
returns are excluded. E2 is a short-horizon execution-cost diagnostic in reward units,
not a Q-value and not an expected return.

Alias pairs share the sub-window, prefix length and the last prefix target (hence
identical window and pending vector) but differ in the target before it, so actual
holdings differ. The original representation receives bit-identical inputs.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.execution import account, install
from scripts.Env2 import Enviroment
from scripts.holdings import broker_holdings, models, parameter_count

PRIVATE = Path("../CM52074-EXP005/capacity")
OUT = Path("experiments/results/EXP-005A")
GAMMA = 0.99
O, FEATURES, W = 10, 5, 7
TRAIN_FAMILIES = ("repeat", "equal", "concentrated", "concentrated_random", "replacement",
                  "sub_threshold", "around_threshold", "medium", "dirichlet", "revert_holdings")
UNSEEN_FAMILIES = ("sparse_dirichlet", "two_asset", "mix_equal")
MODEL_KWARGS = dict(num_attention_layers=2)  # DDPG_NOTEBOOK_MODEL_KWARGS, all else default
SPLITS = dict(train=dict(states=3000, aliases=400, seed=11),
              heldout=dict(states=800, aliases=200, seed=22))


# -- generated market ------------------------------------------------------------------
def generated(seed=505, rows=1000):
    """Ten assets with a common factor, daily volatility near the real snapshot's."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2040-01-02", periods=rows)
    beta = rng.uniform(.6, 1.2, O)
    factor = rng.normal(0, .009, rows)
    log_returns = .0002 + factor[:, None] * beta + rng.normal(0, .011, (rows, O))
    close = 100 * np.exp(np.cumsum(log_returns, axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, .004, (rows, O)))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, .005, (rows, O))))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, .005, (rows, O))))
    volume = np.exp(rng.normal(14, .3, (rows, O)))
    tickers = [f"SIM{i:02d}" for i in range(O)] + ["^IRX"]
    frames = {name: pd.DataFrame(np.c_[v, np.full(rows, 1.)], index=dates, columns=tickers)
              for name, v in (("Close", close), ("High", high), ("Low", low), ("Open", open_),
                              ("Volume", volume))}
    raw = pd.concat(frames, axis=1)
    raw.columns.names = ["Price", "Ticker"]
    return raw


class Market:
    """Env2 preprocessing with training-only statistics. Brokers on short sub-windows."""
    LENGTH = W + 20  # TradingEnvXY warms up ~13 rows; leaves 13 steps for <= 8 used

    def __init__(self, raw):
        self.env2 = Enviroment(fractions=[.6, .4], train_split=0, coverage_threshold=0.,
                               margin=.02, markup=0.).prepare_data(raw=raw)
        self.scale = float(np.log(self.env2.Y_splits[0]).diff().std().mean())
        self.cache = {}

    def offsets(self, split):
        n = len(self.env2.X_splits[0 if split == "train" else 1])
        return n - self.LENGTH

    def env(self, split, offset):
        key = split, offset
        if key not in self.cache:
            i = 0 if split == "train" else 1
            x = self.env2.X_splits[i].iloc[offset:offset + self.LENGTH]
            y = self.env2.Y_splits[i].iloc[offset:offset + self.LENGTH]
            env = self.env2._make_env(x, y)
            env._reward.scale = self.scale
            self.cache[key] = env
        return self.cache[key]


# -- submissions -----------------------------------------------------------------------
def simplex(v):
    v = np.clip(np.asarray(v, dtype=float), 0, None)
    return (v / v.sum()).astype(np.float32)


def shift(rng, p, low, high):
    """Move a weight change delta ~ U(low, high) from one held asset to another."""
    p = np.asarray(p, dtype=float).copy()
    donors = np.flatnonzero(p >= low)
    if not len(donors):
        return simplex(np.full(O, 1 / O))
    i = rng.choice(donors)
    j = rng.choice([k for k in range(O) if k != i])
    delta = min(rng.uniform(low, high), p[i])
    p[i] -= delta
    p[j] += delta
    return simplex(p)


def prefix_target(rng, previous):
    if previous is None:
        kind = rng.choice(["dirichlet", "equal", "concentrated"], p=[.7, .15, .15])
    else:
        kind = rng.choice(["repeat", "sub", "around", "medium", "dirichlet", "equal",
                           "concentrated", "replacement"],
                          p=[.2, .15, .15, .1, .2, .05, .05, .1])
    if kind == "repeat":
        return previous.copy()
    if kind == "sub":
        return shift(rng, previous, .003, .015)
    if kind == "around":
        return shift(rng, previous, .015, .03)
    if kind == "medium":
        return shift(rng, previous, .05, .25)
    if kind == "equal":
        return simplex(np.ones(O))
    if kind == "concentrated":
        return simplex(np.eye(O)[rng.integers(O)] + 1e-3 * rng.random(O))
    if kind == "replacement":
        return simplex(.99 * np.eye(O)[np.argmin(previous)] + .001)
    return simplex(rng.dirichlet(np.full(O, rng.choice([.3, 1., 3.]))))


def candidate(rng, family, p, h):
    if family == "repeat":
        return p.copy()
    if family == "equal":
        return simplex(np.ones(O))
    if family == "concentrated":
        return np.eye(O, dtype=np.float32)[np.argmax(p)]
    if family == "concentrated_random":
        return np.eye(O, dtype=np.float32)[rng.integers(O)]
    if family == "replacement":
        return simplex(.991 * np.eye(O)[np.argmin(p)] + .001)
    if family == "sub_threshold":
        return shift(rng, p, .003, .015)
    if family == "around_threshold":
        return shift(rng, p, .015, .03)
    if family == "medium":
        return shift(rng, p, .05, .25)
    if family == "dirichlet":
        return simplex(rng.dirichlet(np.ones(O)))
    if family == "revert_holdings":   # return to actual holdings, cash spread equally
        return simplex(h + (1 - h.sum()) / O)
    if family == "sparse_dirichlet":
        return simplex(rng.dirichlet(np.full(O, .3)) + 1e-6)
    if family == "two_asset":
        i, j = rng.choice(O, 2, replace=False)
        return simplex(np.eye(O)[i] + np.eye(O)[j])
    if family == "mix_equal":
        return simplex(.5 * p + .05)
    raise ValueError(family)


# -- broker branches -------------------------------------------------------------------
def decision(env, prefix):
    obs = env.reset()
    install(env)
    pending = np.zeros(O, dtype=np.float32)
    for a in prefix:
        obs, _, done, info = env.step(a)
        account(env, a, pending, info)
        assert not done
        pending = a
    return pending, np.asarray(obs, dtype=np.float32), broker_holdings(env)


def fill(env, submitted, pending):
    pre = float(env.broker.net_liquidation_value())
    obs, reward, done, info = env.step(submitted)
    row = account(env, submitted, pending, info)
    req = info["_rebalancing"]
    assert abs(req.context_pre.nlv - pre) < 1e-6
    return math.log(req.context_post.nlv / req.context_pre.nlv), row


def branch(env, prefix, action, expected=None):
    state = decision(env, prefix)
    if expected is not None:
        for x, y in zip(state, expected, strict=True):
            np.testing.assert_array_equal(x, y)
    e1, first = fill(env, action, state[0])
    e2, second = fill(env, action, action)
    return state, dict(e1=e1, e2=e2, turnover1=first["turnover"], turnover2=second["turnover"],
                       trades2=second["trades"], buy_factor2=second["buy_factor"])


def build_split(market, split, families, rng, n_states, n_aliases, heldout_families=()):
    states, samples = [], []
    max_offset = market.offsets(split)

    def add_state(offset, prefix, alias=-1):
        env = market.env(split, offset)
        index = len(states)
        reference = None
        fams = list(families) + list(heldout_families)
        for fam in fams:
            if reference is None:
                pending, obs, held = decision(env, prefix)
                reference = pending, obs, held
                states.append(dict(offset=offset, k=len(prefix), alias=alias,
                                   state=reference, prefix=[a.tolist() for a in prefix]))
            pending, obs, held = reference
            a = candidate(rng, fam, pending, held)
            _, out = branch(env, prefix, a, expected=reference)
            out.update(state=index, family=fam, action=a,
                       target=(out["e1"] + GAMMA * out["e2"]) / market.scale,
                       unseen=fam in heldout_families)
            samples.append(out)
        return index

    for _ in range(n_states):
        offset = int(rng.integers(max_offset))
        k = int(rng.integers(1, 7))
        prefix, previous = [], None
        for _ in range(k):
            previous = prefix_target(rng, previous)
            prefix.append(previous)
        add_state(offset, prefix)
    for pair in range(n_aliases):
        # Identical window, prefix length and last target; different earlier target.
        offset = int(rng.integers(max_offset))
        k = int(rng.integers(2, 7))
        prefix, previous = [], None
        for _ in range(k):
            previous = prefix_target(rng, previous)
            prefix.append(previous)
        twin = list(prefix)
        twin[-2] = prefix_target(rng, prefix[-3] if k > 2 else None)
        a = add_state(offset, prefix, alias=pair)
        b = add_state(offset, twin, alias=pair)
        for x, y in zip(states[a]["state"][:2], states[b]["state"][:2]):
            np.testing.assert_array_equal(x, y)
    return states, samples


def generate():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    raw = generated()
    raw.to_csv(PRIVATE / "generated.csv", lineterminator="\n")
    market = Market(raw)
    for split, cfg in SPLITS.items():
        rng = np.random.default_rng(cfg["seed"])
        start = time.perf_counter()
        states, samples = build_split(market, split, TRAIN_FAMILIES, rng, cfg["states"],
                                      cfg["aliases"],
                                      UNSEEN_FAMILIES if split == "heldout" else ())
        arrays = dict(
            pending=np.stack([s["state"][0] for s in states]),
            obs=np.stack([s["state"][1] for s in states]),
            held=np.stack([s["state"][2] for s in states]),
            offset=np.array([s["offset"] for s in states]), k=np.array([s["k"] for s in states]),
            alias=np.array([s["alias"] for s in states]),
            sample_state=np.array([s["state"] for s in samples]),
            action=np.stack([s["action"] for s in samples]),
            target=np.array([s["target"] for s in samples]),
            e1=np.array([s["e1"] for s in samples]), e2=np.array([s["e2"] for s in samples]),
            turnover2=np.array([s["turnover2"] for s in samples]),
            trades2=np.array([s["trades2"] for s in samples]),
            family=np.array([s["family"] for s in samples]),
            unseen=np.array([s["unseen"] for s in samples]))
        np.savez_compressed(PRIVATE / f"{split}.npz", scale=market.scale, **arrays)
        (PRIVATE / f"{split}_prefixes.json").write_text(json.dumps([s["prefix"] for s in states]))
        print(split, len(states), "states", len(samples), "samples",
              f"{time.perf_counter() - start:.0f}s", flush=True)
    directions(market)


def directions(market, n=300, eps=.03, seed=33):
    """True central finite differences of E2 along feasible zero-sum simplex directions."""
    data = np.load(PRIVATE / "heldout.npz")
    rng = np.random.default_rng(seed)
    meta = []
    candidates = np.flatnonzero(data["alias"] < 0)
    prefixes = json.loads((PRIVATE / "heldout_prefixes.json").read_text())
    for index in rng.choice(candidates, n, replace=False):
        env = market.env("heldout", int(data["offset"][index]))
        prefix = [np.float32(a) for a in prefixes[index]]
        reference = data["pending"][index], data["obs"][index], data["held"][index]
        for base_name in ("equal", "dirichlet"):
            base = simplex(np.ones(O)) if base_name == "equal" else simplex(rng.dirichlet(np.ones(O)))
            # Both endpoints a +/- eps * (e_j - e_i) must stay inside the simplex.
            donors = np.flatnonzero(base >= eps + 1e-3)
            if len(donors) < 2:
                continue
            i, j = (int(x) for x in rng.choice(donors, 2, replace=False))
            d = np.zeros(O, dtype=np.float32)
            d[j], d[i] = 1, -1
            values = []
            for sign in (1, -1):
                _, out = branch(env, prefix, (base + sign * eps * d).astype(np.float32), reference)
                values.append((out["e1"] + GAMMA * out["e2"]) / market.scale)
            meta.append(dict(state=int(index), base=base_name, action=base.tolist(), i=i, j=j,
                             true_slope=(values[0] - values[1]) / (2 * eps)))
    (PRIVATE / "directions.json").write_text(json.dumps(meta))
    print("directions", len(meta), flush=True)


# -- supervised critics ----------------------------------------------------------------
def tensors(data, rep):
    s = data["sample_state"]
    state = [torch.as_tensor(data["pending"][s]),
             torch.as_tensor(data["obs"][s]).reshape(-1, W, O, FEATURES)]
    if rep == "holdings":
        state.append(torch.as_tensor(data["held"][s]))
    return tuple(state), torch.as_tensor(data["action"]), torch.as_tensor(data["target"], dtype=torch.float32)


def build(rep, seed):
    _, critic_cls, _ = models(rep)
    torch.manual_seed(seed)
    return critic_cls(F=FEATURES, num_stocks=O, **MODEL_KWARGS)


def fit(rep, seed, train, steps=6000, batch=64, lr=1e-3, log=None):
    model = build(rep, seed)
    state, action, target = tensors(train, rep)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    curve = []
    for step in range(1, steps + 1):
        idx = torch.as_tensor(rng.integers(len(target), size=batch))
        loss = F.mse_loss(model(tuple(x[idx] for x in state), action[idx]), target[idx])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if step % 250 == 0:
            curve.append(dict(rep=rep, seed=seed, step=step, loss=loss.item()))
    return model.eval(), curve


@torch.no_grad()
def predict(model, data, rep, chunk=2048):
    state, action, _ = tensors(data, rep)
    return torch.cat([model(tuple(x[i:i + chunk] for x in state), action[i:i + chunk])
                      for i in range(0, len(action), chunk)]).numpy()


def pairs_within(frame, tol=1e-4):
    """Pairwise ordering agreement among candidates of the same state."""
    wins = total = 0
    for _, g in frame.groupby("state"):
        y, q = g.target.to_numpy(), g.pred.to_numpy()
        dy = y[:, None] - y[None, :]
        dq = q[:, None] - q[None, :]
        mask = np.triu(np.abs(dy) > tol, 1)
        wins += (np.sign(dy[mask]) == np.sign(dq[mask])).sum()
        total += mask.sum()
    return wins / total if total else float("nan"), int(total)


def contrasts(frame):
    rep = frame[frame.family == "repeat"].set_index("state")[["target", "pred"]]
    other = frame[frame.family != "repeat"].join(rep, on="state", rsuffix="_repeat")
    dy = other.target - other.target_repeat
    dq = other.pred - other.pred_repeat
    r2 = 1 - ((dy - dq) ** 2).sum() / ((dy - dy.mean()) ** 2).sum()
    slope = (dq * dy).sum() / (dy * dy).sum()
    return dict(contrast_r=float(np.corrcoef(dy, dq)[0, 1]), contrast_r2=float(r2),
                contrast_slope=float(slope), contrast_mae=float(np.abs(dy - dq).mean()))


def ranges(frame):
    g = frame.groupby("state")
    true = g.target.max() - g.target.min()
    pred = g.pred.max() - g.pred.min()
    return dict(true_range=float(true.mean()), pred_range=float(pred.mean()),
                range_ratio=float((pred / true.where(true > 1e-6)).median()))


def summary(frame, prefix=""):
    err = frame.pred - frame.target
    acc, n = pairs_within(frame)
    out = dict(rmse=float(np.sqrt((err ** 2).mean())), mae=float(err.abs().mean()),
               r2=float(1 - (err ** 2).sum() / ((frame.target - frame.target.mean()) ** 2).sum()),
               ranking=acc, ranked_pairs=n, **contrasts(frame), **ranges(frame))
    return {prefix + k: v for k, v in out.items()}


def alias_metrics(frame, data):
    alias = data["alias"]
    rows = []
    for pair in np.unique(alias[alias >= 0]):
        a, b = np.flatnonzero(alias == pair)
        fa = frame[frame.state == a].reset_index(drop=True)
        fb = frame[frame.state == b].reset_index(drop=True)
        assert (fa.family.values == fb.family.values).all()
        # Identical candidate actions only (repeat, equal, concentrated, replacement, mix).
        keep = np.array([np.array_equal(x, y) for x, y in zip(fa.action, fb.action)])
        rows.append(pd.DataFrame(dict(pair=pair, family=fa.family[keep],
                                      true=fa.target[keep] - fb.target[keep],
                                      pred=fa.pred[keep] - fb.pred[keep])))
    d = pd.concat(rows)
    big = d.true.abs() > .01
    return dict(alias_pairs=int(d.pair.nunique()), alias_rows=len(d),
                alias_true_abs=float(d.true.abs().mean()),
                alias_rmse=float(np.sqrt(((d.true - d.pred) ** 2).mean())),
                alias_sign=float((np.sign(d.true[big]) == np.sign(d.pred[big])).mean()),
                alias_sign_rows=int(big.sum()),
                alias_state_ranking=pairs_within(frame[frame.state.isin(np.flatnonzero(alias >= 0))])[0])


def gradient_metrics(model, data, rep, meta, eps=.03):
    rows = []
    for m in meta:
        s = m["state"]
        state = [torch.as_tensor(data["pending"][s:s + 1]),
                 torch.as_tensor(data["obs"][s:s + 1]).reshape(1, W, O, FEATURES)]
        if rep == "holdings":
            state.append(torch.as_tensor(data["held"][s:s + 1]))
        a = torch.tensor([m["action"]], dtype=torch.float32, requires_grad=True)
        q = model(tuple(state), a)
        (grad,) = torch.autograd.grad(q.sum(), a)
        d = torch.zeros(O)
        d[m["j"]], d[m["i"]] = 1, -1
        with torch.no_grad():
            fd = (model(tuple(state), a + eps * d) - model(tuple(state), a - eps * d)).item() / (2 * eps)
        rows.append(dict(base=m["base"], true=m["true_slope"], autograd=float(grad[0] @ d), fd=fd))
    d = pd.DataFrame(rows)
    nz = d.true.abs() > .05
    return dict(direction_count=len(d), direction_true_abs=float(d.true.abs().mean()),
                direction_fd_abs=float(d.fd.abs().mean()), direction_grad_abs=float(d.autograd.abs().mean()),
                direction_fd_r=float(np.corrcoef(d.true, d.fd)[0, 1]),
                direction_sign=float((np.sign(d.true[nz]) == np.sign(d.fd[nz])).mean()),
                direction_magnitude_ratio=float((d.fd.abs()[nz] / d.true.abs()[nz]).median()))


def evaluate(seeds=(0, 1, 2), steps=6000):
    OUT.mkdir(parents=True, exist_ok=True)
    train = dict(np.load(PRIVATE / "train.npz"))
    held = dict(np.load(PRIVATE / "heldout.npz"))
    meta = json.loads((PRIVATE / "directions.json").read_text())
    results, curves, predictions = [], [], []
    for rep in ("original", "holdings"):
        for seed in seeds:
            start = time.perf_counter()
            model, curve = fit(rep, seed, train, steps=steps)
            curves += curve
            row = dict(rep=rep, seed=seed, parameters=parameter_count(model),
                       seconds=time.perf_counter() - start)
            for name, data in (("train", train), ("heldout", held)):
                frame = pd.DataFrame(dict(state=data["sample_state"], family=data["family"],
                                          target=data["target"], pred=predict(model, data, rep),
                                          unseen=data["unseen"]))
                frame["action"] = list(data["action"])
                row.update(summary(frame, f"{name}_"))
                row.update({f"{name}_{k}": v for k, v in alias_metrics(frame, data).items()})
                if name == "heldout":
                    row.update(summary(frame[~frame.unseen], "fresh_"))
                    row.update(summary(frame[frame.unseen | (frame.family == "repeat")], "unseen_"))
                    nonalias = np.flatnonzero(data["alias"] < 0)
                    row.update(summary(frame[frame.state.isin(nonalias)], "nonalias_"))
                    for fam, g in frame.groupby("family"):
                        predictions.append(dict(rep=rep, seed=seed, family=fam,
                                                rmse=float(np.sqrt(((g.pred - g.target) ** 2).mean())),
                                                mean_target=float(g.target.mean()),
                                                mean_pred=float(g.pred.mean())))
            row.update(gradient_metrics(model, held, rep, meta))
            results.append(row)
            print(rep, seed, f"heldout ranking {row['heldout_ranking']:.3f}",
                  f"alias rmse {row['heldout_alias_rmse']:.3f}", flush=True)
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "families.csv", index=False)
    describe(train, held)


def describe(train, held):
    rows = []
    for name, data in (("train", train), ("heldout", held)):
        d = pd.DataFrame(dict(family=data["family"], target=data["target"], e1=data["e1"],
                              e2=data["e2"], turnover2=data["turnover2"], trades2=data["trades2"]))
        for fam, g in d.groupby("family"):
            rows.append(dict(split=name, family=fam, samples=len(g), mean_target=g.target.mean(),
                             sd_target=g.target.std(), mean_e2_bp=-1e4 * g.e2.mean(),
                             zero_trade_share=(g.trades2 == 0).mean(), mean_turnover2=g.turnover2.mean()))
        held_minus_pending = np.abs(data["held"] - data["pending"]).sum(1) / 2
        rows.append(dict(split=name, family="(states)", samples=len(data["pending"]),
                         mean_target=float(held_minus_pending.mean()),
                         sd_target=float(held_minus_pending.std()),
                         alias_states=int((data["alias"] >= 0).sum())))
    pd.DataFrame(rows).to_csv(OUT / "dataset.csv", index=False)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["generate", "directions", "evaluate"])
    args = parser.parse_args()
    if args.task == "generate":
        generate()
    elif args.task == "directions":
        directions(Market(generated()))
    else:
        evaluate()
