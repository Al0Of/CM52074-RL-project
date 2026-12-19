import numpy as np
import pandas as pd
import pytest
from tradingenv.broker.broker import EndOfEpisodeError

from experiments.delay006 import backup, links
from experiments.execution import account, install
from experiments.paths006 import identical, physical
from scripts.Env2 import Enviroment


def test_queue_and_exhaustion():
    raw = pd.read_csv("experiments/results/Env2-negative-cash/generated.csv",
                      header=[0, 1], index_col=0, parse_dates=[0])
    m = Enviroment(fractions=[.6, .2, .2], margin=.02, markup=0).prepare_data(raw=raw)
    env = m._make_env(m.X_splits[0], m.Y_splits[0])
    a, b = np.eye(10)[:2]
    equal = np.full(10, .1)

    def step(p, u):
        x, r, done, info = env.step(u)
        row = account(env, u, p, info)
        row.update(reward=r, done=done)
        assert row["minimum_fill_cash"] >= -1e-7
        return physical(env, (u, x), row)

    for action in (a, equal, equal + .001*(a-b), b):
        records = []
        for middle in (a, b):
            env.reset()
            install(env)
            step(np.zeros(10), equal)
            records.append([step(equal, action), step(action, middle)])
            assert records[-1][0][0]["buy_factor"] < 1
            if action.max() < .2:
                assert records[-1][1][0]["trades"] == 0
        for x, y in zip(*records):
            identical(x, y)
    with pytest.raises(RuntimeError, match="delay mismatch"):
        step(a, equal)  # pending is b
    env.reset()
    install(env)
    last = step(np.zeros(10), a)
    while not last[0]["done"]:
        last = step(a, a)
    assert np.isfinite(last[1]).all()
    with pytest.raises(EndOfEpisodeError):
        env.step(b)


def test_boundaries():
    a = dict(step=1, date="01", episode=1, split="train", run=1, data_end=False)
    b = dict(a, step=2, date="02")
    assert links([a, b], [0, 0]).tolist() == [True, False]
    for change in [dict(split="validation"), dict(run=2), dict(episode=2),
                   dict(step=3), dict(date="01")]:
        assert not links([a, dict(b, **change)], [0, 0]).any()
    assert not links([dict(a, data_end=True), b], [0, 0]).any()
    assert not links([a, b], [1, 0]).any()
    assert backup(1, 1, 2, 0, 0, 8, .5) == 1
    assert backup(1, 0, 2, 1, 1, 8, .5) == 2
    assert backup(1, 0, 2, 0, 1, 8, .5) == 4
    assert backup(1, 0, 2, 0, 0, 8, .5) == 5


def test_paired_smoothed_state_reconstruction():
    import torch
    from scripts.TD3 import AgentConfig, build_agent

    agent = build_agent(10, 5, AgentConfig.td3("projection"), state="holdings")
    agent.actor_target.eval()
    x = torch.zeros(1, 7, 10, 5)
    a = torch.eye(10)[:1]
    h = torch.full_like(a, .09)
    s1 = a, x, h
    s2 = a.roll(1, 1), x+1, h/2
    with torch.no_grad():
        before = agent.target_noise_generator.get_state()
        u = agent.target_action(agent.actor_target(s1))
        mid = agent.target_noise_generator.get_state()
        reconstructed = (u, *s2[1:])
        v = agent.target_action(agent.actor_target(reconstructed))
        assert not torch.equal(before, mid)
        assert not torch.equal(mid, agent.target_noise_generator.get_state())
        assert not torch.equal(u, s2[0])
        assert reconstructed[1] is s2[1] and reconstructed[2] is s2[2]
        for action in (u, v):
            assert action.min() >= 0
            torch.testing.assert_close(action.sum(), torch.tensor(1.))
        agent.target_noise_generator.set_state(mid)
        torch.testing.assert_close(v, agent.target_action(agent.actor_target((u, x+1, h/2))))
