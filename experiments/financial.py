"""Development-only Env2 runs from a local raw snapshot. See FINANCIAL.md."""
import argparse
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.checkpoints import Policy, revision, save
from experiments.env2_adapter import bind_policy, preprocessing, verify_buy_and_hold
from experiments.execution import account, install
from experiments.metrics import observe
from scripts.Env2 import Enviroment
from scripts.holdings import STATES, broker_holdings
from scripts.TD3 import (AgentConfig, UnexpectedBankruptcyError, build_agent,
                         check_finite, initial_pending_action, is_bankrupt)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    validate = modes.add_parser("validate")
    for sub in (train, validate):
        sub.add_argument("--data", required=True, type=Path)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--steps", required=True, type=int)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--reserve", action="store_true")
    train.add_argument("--save-every", type=int, default=1000)
    train.add_argument("--variant", choices=["ddpg", "twin", "logit", "projection"], required=True)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--log-every", type=int, default=1)
    train.add_argument("--state", choices=STATES, default="original",
                       help="EXP-005B: add actual pre-decision holdings to actor and critic inputs")
    train.add_argument("--network-snapshots", action="store_true",
                       help="EXP-005: keep critics and targets in intermediate snapshots")
    validate.add_argument("--policy", choices=["trained", "untrained", "equal-rebalance",
                                              "random", "buy-hold"], required=True)
    validate.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.seed < 0:
        parser.error("steps must be positive and seed nonnegative")
    if args.mode == "validate":
        if (args.policy in ("trained", "untrained")) != bool(args.checkpoint):
            parser.error("supply --checkpoint only and always for trained or untrained actors")
    elif args.log_every < 1 or args.batch_size < 1 or args.save_every < 1:
        parser.error("batch size and logging interval must be positive")
    return args


def prepare(path, mode, reserve=False):
    split = {"train": 0, "validate": 1}[mode]
    payload = path.read_bytes()
    raw = pd.read_csv(io.BytesIO(payload), header=[0, 1], index_col=0, parse_dates=[0])
    if (not isinstance(raw.index, pd.DatetimeIndex) or not raw.index.is_unique
            or not raw.index.is_monotonic_increasing):
        raise ValueError("expected unique chronological dates")
    n = len(raw)
    train_end, dev_end = round(.6*n), round(.8*n)
    # Never feed holdout rows into Env2. Preserve the original rounded offsets.
    fraction = train_end / dev_end
    market = Enviroment(fractions=[fraction, 1-fraction], train_split=0, coverage_threshold=0.,
                        margin=0. if reserve else .02, markup=0.)
    market.prepare_data(raw=raw.iloc[:dev_end])
    boundaries = {name: dict(first=str(x.index[0]), last=str(x.index[-1]), rows=len(x))
                  for name, x in zip(("train", "validation"), market.X_splits, strict=True)}
    boundaries["reserved_rows"] = n - dev_end
    # Use the shared factory only for the requested split. Do not build a test broker.
    x, y = market.X_splits[split], market.Y_splits[split]
    if not np.isfinite(y.to_numpy()).all() or (y <= 0).any().any():
        raise ValueError("invalid execution prices in selected split")
    env = market._make_env(x, y)
    data = preprocessing(market, selected=(split, env))
    if len(data["assets"]) != market.subset_size:
        raise ValueError("snapshot must retain the configured ten assets")
    reward = env._reward
    reward.scale = float(np.log(market.Y_splits[0]).diff().std().mean())
    if not np.isfinite(reward.scale) or reward.scale <= 0:
        raise ValueError("invalid Env2 reward scale")
    data.update(sha256=hashlib.sha256(payload).hexdigest(), split=boundaries,
                environment=asdict(market), active_split=mode,
                reward=dict(name="logret", scale=float(reward.scale),
                            clip=float(reward.clip), risk_aversion=float(reward.risk_aversion)))
    return market, env, data


def validation_action(args, market, env, data):
    size = len(data["assets"])
    if args.policy == "buy-hold":
        return lambda pending, obs: np.full(size, 1 / size) if env.now() == env.start else np.zeros(size)
    if args.policy == "equal-rebalance":
        return lambda pending, obs: np.full(size, 1 / size)
    if args.policy == "random":
        rng = np.random.default_rng(args.seed)
        return lambda pending, obs: rng.dirichlet(np.ones(size))
    policy = Policy(args.checkpoint, untrained=args.policy == "untrained")
    for key in ("sha256", "split", "environment", "reward"):
        if data[key] != policy.data.get(key):
            raise ValueError(f"checkpoint mismatch: {key}")
    return bind_policy(policy, market, selected=(1, env))


def run(args, *, prepared=None, preset=None):
    training = args.mode == "train"
    market, env, data = prepared if prepared is not None else prepare(args.data, args.mode, args.reserve)
    hold = not training and args.policy == "buy-hold"
    hold_rows = []
    n = len(data["assets"])
    agent = None
    if training:
        settings = dict(seed=args.seed, batch_size=args.batch_size, device=args.device)
        if preset is not None:
            config = preset
        elif args.variant in ("ddpg", "twin"):
            factory = AgentConfig.ddpg if args.variant == "ddpg" else AgentConfig.twin_ddpg
            config = factory(**settings)
        else:
            config = AgentConfig.td3(args.variant, **settings)
        agent = build_agent(n, len(data["features"]), config, state=args.state)
        holdings_aware = args.state == "holdings"
    else:
        act = validation_action(args, market, env, data)
        holdings_aware = getattr(getattr(act, "policy", None), "holdings_aware", False)

    run_info = dict(arguments=vars(args), git=revision(), data=data,
                    start=str(env.start), end=str(env.end))
    if training:
        run_info.update(config=asdict(config), architecture=agent.architecture)
    elif args.checkpoint:
        run_info["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(run_info, default=str, indent=2,
                                                  allow_nan=False), encoding="utf8")
    start = perf_counter()
    steps = episodes = 0
    with (args.out / "steps.jsonl").open("x", encoding="utf8") as log:
        while steps < args.steps:
            episodes += 1
            state = initial_pending_action(n), env.reset()
            install(env, reserve=args.reserve, hold=hold)
            if holdings_aware:
                # Actual broker state after reset: all cash, zero pending order.
                state = (*state, broker_holdings(env))
                if state[2].any():
                    raise RuntimeError("expected an all-cash broker after reset")
            total = 0.
            done = False
            while not done and steps < args.steps:
                before = float(env.broker.net_liquidation_value())
                with observe(agent, training and (steps + 1) % args.log_every == 0,
                             capture_weights=True) as metrics:
                    action = agent.select_action(state, noise=True) if training else act(*state)
                    obs, r, done, info = env.step(action)
                    if is_bankrupt(env):
                        raise UnexpectedBankruptcyError("broker insolvent")
                    check_finite("reward", float(r))
                    row = account(env, action, state[0], info, hold)
                    if hold:
                        hold_rows.append(row)
                    # Holdings are read after the step: the pre-decision state for t+1.
                    nxt = (action, obs, broker_holdings(env)) if holdings_aware else (action, obs)
                    if training:
                        agent.store(state, action, r, nxt, terminal=False)
                        row.update(agent.update() or {}, updates=agent.update_counts())
                if "clean_weights" in metrics:
                    change = np.abs(action - metrics.pop("clean_weights"))
                    row["exploration_l1"] = float(change.sum())
                    # EXP-005: noise large enough to matter at the 2% order threshold.
                    row.update(exploration_max=float(change.max()),
                               exploration_threshold_assets=int((change >= .02).sum()))
                state = nxt
                steps += 1
                total += float(r)
                row.update(metrics, step=steps, episode=episodes, date=str(env.now()),
                           reward=float(r), episode_reward=total, value_before=before,
                           data_end=bool(done))
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if training and steps % args.save_every == 0 and steps < args.steps:
                    log.flush()
                    save(args.out / f"actor-{steps}.pt", agent, data, dict(steps=steps),
                         networks=args.network_snapshots)
            if not training:
                break  # Never recycle validation dates to fill a larger budget.
    if hold:
        verify_buy_and_hold(hold_rows)
    progress = dict(steps=steps, episodes=episodes if done else episodes - 1,
                    seconds=perf_counter() - start,
                    ended_by="data_end" if done else "budget")
    if training:
        save(args.out / "actor.pt", agent, data, progress, networks=args.network_snapshots)
        save(args.out / ("training.pt" if done else "mid_episode.pt"), agent, data, progress, full=True)
    (args.out / "completed.json").write_text(json.dumps(progress), encoding="utf8")
    print(args.out, progress, flush=True)


if __name__ == "__main__":
    run(arguments())
