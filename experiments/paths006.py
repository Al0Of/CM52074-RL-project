"""Held-out, paired broker experiments. No training or test data reads."""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.critic005 import (DATES, advance, broker, checkpoint, frozen,
                                   full_state, history, market, prefix, target, values)

OUT = Path("experiments/results/EXP-006")
LONG = DATES[:6]


def physical(env, state, row):
    assert np.array_equal(env._queue_actions[0], state[0])
    return {k: v for k, v in row.items() if k != "target"}, np.array(state[1], copy=True)


def identical(a, b):
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])


@torch.no_grad()
def paths(job):
    torch.set_num_threads(1)
    seed, i = job
    agent = frozen(checkpoint("D", seed, 5000))
    g = agent.config.gamma
    env = broker(*market())
    ref, trace = history("common", "D", seed, 5000)
    p, x = prefix(env, trace, i)
    s = full_state(agent, p, x, env)
    assert ref[i]["value_before"] == env.broker.net_liquidation_value()
    actions = dict(repeat=p, equal=np.full(10, .1, np.float32),
                   concentrated=np.eye(10, dtype=np.float32)[p.argmax()],
                   replace=(.99*np.eye(10)[p.argmin()] + .001).astype(np.float32),
                   actor=agent.select_action(s, False))
    rows = []
    first = None
    for name, a in actions.items():
        q = values(agent, s, a)["q1"]
        for draw in range(2):
            p, x = prefix(env, trace, i)
            s1, r, done = advance(env, p, a)
            assert not done and r["reward"] == ref[i]["reward"]
            if first is None:
                first = physical(env, s1, r)
            identical(first, physical(env, s1, r))
            agent.target_noise_generator.manual_seed(10000 + 10*i + draw)
            u, tail = target(agent, full_state(agent, *s1, env))
            y1 = r["reward"] + g*tail
            rng = agent.target_noise_generator.get_state()
            sb, rb, done = advance(env, a, trace[i+1])
            assert not done
            observed = physical(env, sb, rb)
            _, boot = target(agent, full_state(agent, *sb, env))
            agent.target_noise_generator.set_state(rng)
            p, _ = prefix(env, trace, i)
            advance(env, p, a)
            sc, rc, done = advance(env, a, u)
            assert not done and not np.array_equal(u, sb[0])
            identical(observed, physical(env, sc, rc))
            u, corrected = target(agent, full_state(agent, *sc, env))
            total = r["reward"] + g*rb["reward"]
            row = dict(seed=seed, index=i, candidate=name, draw=draw, q=q,
                       r1=r["reward"], r2=rb["reward"], g2=total, one=y1,
                       two=total+g*g*boot, corrected=total+g*g*corrected,
                       turnover=rb["turnover"], cash=rb["cash_weight"])
            p = sc[0]
            for j in range(2, 330 if i in LONG else 20):
                (p, x), reward, done = advance(env, p, u)
                assert not done
                total += g**j * reward["reward"]
                if j in (4, 19, 329):
                    row[f"g{j+1}"] = total
                state = agent.replay_buffer.state_to_tensor(full_state(agent, p, x, env))
                u = agent.target_action(agent.actor_target(state))[0].numpy()
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "paths" / f"{seed}-{i}.csv", index=False)
    print(job, flush=True)


if __name__ == "__main__":
    (OUT / "paths").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("EXP006_WORKERS", 6))) as pool:
        list(pool.map(paths, [(s, i) for i in reversed(LONG if os.getenv("EXP006_LONG_ONLY") else DATES) for s in range(3)]))
