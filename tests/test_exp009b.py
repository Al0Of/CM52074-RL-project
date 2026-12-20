"""EXP-009B: self-financing L4 variant, historical schedule and critic diagnostic helpers."""
import json

import numpy as np
import pytest
import torch

from experiments import exp009b, levels009 as lv, levels009b as l4, probe009b, synth008b as s8
from scripts.SAC import SACConfig
from scripts.TD3 import AgentConfig, build_agent


# -- L4SF -------------------------------------------------------------------------
def test_l4sf_keeps_level4_market_and_costs():
    old, new = lv.LEVELS[4], l4.LEVEL
    assert (new.delay, new.spread, new.fee, new.margin, new.boost, new.noise, new.on, new.off, new.eval_base) == \
        (old.delay, old.spread, old.fee, old.margin, old.boost, old.noise, old.on, old.off, old.eval_base)
    for task in lv.TASKS:
        a, b = l4.generate(3, 60, task), lv.generate(old, 3, 60, task)
        assert all(np.array_equal(a[k], b[k]) for k in a)


def test_l4sf_execution_matches_level4_when_affordable():
    path = l4.generate(10_001, 80, "signal")
    a, b = l4.broker(path), s8.Broker(path)
    a.reset(), b.reset()
    rng = np.random.default_rng(0)
    for _ in range(60):
        target = (rng.dirichlet(np.ones(lv.N)) * .9).astype(np.float32)   # 10% cash: always affordable
        ra, rb = a.step(target), b.step(target)
        assert ra[1] == pytest.approx(rb[1], abs=1e-12)
        assert np.allclose(ra[0][2], rb[0][2], atol=1e-12)


def test_l4sf_cash_never_negative_where_level4_goes_negative():
    path = l4.generate(10_002, 80, "signal")
    a, b = l4.broker(path), s8.Broker(path)
    a.reset(), b.reset()
    eye = np.eye(lv.N, dtype=np.float32)
    old_min = new_min = 1.
    for t in range(60):
        target = eye[t // 5 % lv.N]                     # fully invested rotations
        a.step(target), b.step(target)
        old_min, new_min = min(old_min, b.cash / b.value), min(new_min, a.cash / a.value)
    assert old_min < -1e-4 and new_min >= -1e-12


def test_l4sf_buy_and_hold_is_genuine():
    env = l4.broker(l4.generate(10_000, 100, "signal"), hold=True)
    s, done, turnover = env.reset(), False, []
    rng = np.random.default_rng(1)
    first = True
    while not done:
        action = lv.equal(l4.LEVEL)(s) if first else rng.dirichlet(np.ones(lv.N)).astype(np.float32)
        first = False
        s, _, done, info = env.step(action)
        turnover.append(info["turnover"])
    assert turnover[0] == 0 and turnover[1] > .9 and not any(turnover[2:])


def test_l4sf_reference_is_unchanged_rule():
    policies = l4.policies()
    s = (np.zeros(lv.N, np.float32), np.zeros((lv.W, lv.N * lv.F), np.float32), np.zeros(lv.N, np.float32))
    assert np.array_equal(policies["reference"](s), s8.reference(s))


# -- historical schedule ------------------------------------------------------------
def test_checkpoints_and_budget_fixed():
    assert exp009b.STEPS == 20_000 and exp009b.CHECKPOINTS[-1] == 20_000
    assert exp009b.CHECKPOINTS == (0, 1000, 2000, 3000, 4000, 5000, 7500, 10000, 12500, 15000, 17500, 20000)
    assert all(n % exp009b.SAVE_EVERY == 0 for n in exp009b.CHECKPOINTS)
    assert set(exp009b.TRAIN_CHECKPOINTS) <= set(exp009b.CHECKPOINTS)
    assert set(exp009b.CRITIC_CHECKPOINTS) == {5000, 10000, 20000}


def test_snapshot_paths():
    f = exp009b.train_folder
    assert exp009b.snapshot("B", 1, 20_000) == f("B", 1) / "actor.pt"
    assert exp009b.snapshot("B", 1, 0) == f("B", 1) / "actor.pt"          # untrained rebuilt from config
    assert exp009b.snapshot("C", 1, 0) == f("C", 1) / "actor-0.pt"
    assert exp009b.snapshot("A", 2, 7500) == f("A", 2) / "actor-7500.pt"


def test_configurations_are_the_unchanged_protocol():
    for seed in (0, 1, 2):
        assert exp009b.config("A", seed) == AgentConfig.ddpg(seed=seed)
        assert exp009b.config("B", seed) == AgentConfig.td3("logit", seed=seed)
        c = exp009b.config("C", seed)
        assert isinstance(c, SACConfig) and c.seed == seed
        assert c.initial_temperature == pytest.approx(1.00703e-3) and c.temperature_lr == pytest.approx(1e-3)
        for cfg in (exp009b.config("A", seed), exp009b.config("B", seed)):
            assert cfg.turnover_lambda == 0 and cfg.concentration_lambda == 0 and cfg.batch_size == 64


def test_replication_keys_cover_learning_quantities():
    assert {"reward", "target", "critic_loss", "actor_loss", "updates", "value_before"} <= set(exp009b.KEYS)


# -- critic diagnostics --------------------------------------------------------------
def test_projected_action_gradient_direction():
    agent = build_agent(10, 5, AgentConfig.td3("logit", seed=0), state="holdings")
    s = (torch.full((1, 10), .1), torch.randn(1, 7, 10, 5), torch.full((1, 10), .1))
    a = np.full(10, .1, np.float32)
    best = np.eye(10, dtype=np.float32)[3]
    cos, norm = probe009b.direction(agent, s, a, best)
    assert -1 <= cos <= 1 and norm >= 0
    nan, _ = probe009b.direction(agent, s, a, a.copy())                    # no direction to the best candidate
    assert np.isnan(nan)


def test_coverage_uses_replay_window(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    folder = tmp_path / "B-0"
    folder.mkdir()
    with (folder / "steps.jsonl").open("w") as f:
        for t in range(20_000):
            w = np.eye(10)[0] if t < 10_000 else rng.dirichlet(np.ones(10))
            f.write(json.dumps(dict(target=w.tolist(), exploration_threshold_assets=int(t % 2))) + "\n")
    monkeypatch.setattr(probe009b, "train_folder", lambda c, seed: folder)
    rows = {r["step"]: r for r in probe009b.coverage("B", 0)}
    assert rows[5000]["replay_size"] == 5000 and rows[5000]["replay_saturated"] == 1.
    assert rows[20000]["replay_size"] == 10_000 and rows[20000]["replay_saturated"] == 0.  # early actions discarded
    assert rows[10000]["explore_threshold"] == pytest.approx(.5)
