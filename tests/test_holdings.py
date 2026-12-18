"""EXP-005B: holdings-aware state construction, alignment, checkpointing and evaluation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from experiments.checkpoints import Policy, read, resume, save
from scripts.holdings import (HoldingsActor, HoldingsCritic, HoldingsReplayBuffer,
                              holdings_features, parameter_count)
from scripts.ModelsAttention import Actor, Critic
from scripts.TD3 import AgentConfig, build_agent

O, F, W = 10, 5, 7
VARIANTS = dict(ddpg=AgentConfig.ddpg, projection=lambda **kw: AgentConfig.td3("projection", **kw))


def batch(rng, n=6):
    pending = rng.dirichlet(np.ones(O), n).astype(np.float32)
    obs = rng.normal(size=(n, W, O * F)).astype(np.float32)
    held = (rng.dirichlet(np.ones(O + 1), n)[:, :O]).astype(np.float32)
    return pending, obs, held


def tensors(pending, obs, held=None):
    p = torch.as_tensor(pending)
    x = torch.as_tensor(obs).reshape(len(pending), W, O, F)
    return (p, x) if held is None else (p, x, torch.as_tensor(held))


@pytest.mark.parametrize("variant", VARIANTS)
def test_untrained_holdings_networks_equal_original_networks(variant):
    rng = np.random.default_rng(0)
    pending, obs, held = batch(rng)
    action = rng.dirichlet(np.ones(O), len(pending)).astype(np.float32)
    original = build_agent(O, F, VARIANTS[variant](seed=3))
    after_original = torch.get_rng_state()
    aware = build_agent(O, F, VARIANTS[variant](seed=3), state="holdings")
    # No extra random draws: later consumers of the global stream see the same state.
    assert torch.equal(after_original, torch.get_rng_state())
    assert isinstance(aware.actor, HoldingsActor) and isinstance(aware.critics[0], HoldingsCritic)
    assert isinstance(aware.replay_buffer, HoldingsReplayBuffer)
    assert aware.architecture["state"] == "holdings" and "state" not in original.architecture
    with torch.no_grad():
        for h in (held, np.zeros_like(held), np.full_like(held, .1)):
            assert torch.equal(original.actor(tensors(pending, obs)), aware.actor(tensors(pending, obs, h)))
            for a, b in zip(original.critics, aware.critics):
                assert torch.equal(a(tensors(pending, obs), torch.as_tensor(action)),
                                   b(tensors(pending, obs, h), torch.as_tensor(action)))
    # Same deterministic first action, and the same exploration draw.
    np.testing.assert_array_equal(original.select_action((pending[0], obs[0]), noise=True),
                                  aware.select_action((pending[0], obs[0], held[0]), noise=True))


def test_parameter_counts_and_widened_layers():
    kwargs = dict(num_attention_layers=2)
    actor, critic = Actor(F, O, **kwargs), Critic(F, O, **kwargs)
    hactor, hcritic = HoldingsActor(F, O, **kwargs), HoldingsCritic(F, O, **kwargs)
    hidden = actor.actor[0].out_features
    assert parameter_count(hactor) - parameter_count(actor) == 2 * hidden
    assert parameter_count(hcritic) - parameter_count(critic) == 2 * critic.phi[0].out_features
    assert hactor.actor[0].in_features == actor.actor[0].in_features + 2
    assert hcritic.phi[0].in_features == critic.phi[0].in_features + 2
    assert torch.count_nonzero(hcritic.phi[0].weight[:, -2:]) == 0


def test_cash_feature_and_aliasing():
    held = torch.tensor([[.3, .2] + [0.] * 8, [0.] * 10])
    f = holdings_features(held)
    torch.testing.assert_close(f[0, :, 1], torch.full((10,), .5))
    torch.testing.assert_close(f[1, :, 1], torch.ones(10))
    torch.testing.assert_close(f[..., 0], held)
    # States that differ only in actual holdings are aliased by the original critic.
    rng = np.random.default_rng(1)
    pending, obs, held = batch(rng, 2)
    pending[1], obs[1] = pending[0], obs[0]
    a = torch.as_tensor(np.repeat(pending[:1], 2, 0))
    agent = build_agent(O, F, AgentConfig.ddpg(seed=0), state="holdings")
    with torch.no_grad():
        agent.critics[0].phi[0].weight[:, -2:].normal_()
        q = agent.critics[0](tensors(pending, obs, held), a)
        base = build_agent(O, F, AgentConfig.ddpg(seed=0)).critics[0](tensors(pending, obs), a)
    assert base[0] == base[1] and q[0] != q[1]


def test_replay_copies_and_target_networks_receive_next_holdings():
    rng = np.random.default_rng(2)
    agent = build_agent(O, F, AgentConfig.td3("projection", seed=0, batch_size=4), state="holdings")
    pending, obs, held = batch(rng, 6)
    for i in range(5):
        state = [pending[i].copy(), obs[i].copy(), held[i].copy()]
        nxt = [pending[i + 1].copy(), obs[i + 1].copy(), held[i + 1].copy()]
        agent.store(state, pending[i + 1], 0.1 * i, nxt, terminal=False)
        state[2][:] = 9.  # later mutation of the caller's arrays must not reach replay
        nxt[2][:] = 9.
    stored = agent.replay_buffer.buffer
    assert all(len(s) == 3 and len(t) == 3 for s, _, _, t, _ in stored)
    for i, (s, a, r, t, d) in enumerate(stored):
        np.testing.assert_array_equal(s[2], held[i])
        np.testing.assert_array_equal(t[2], held[i + 1])
        assert not s[2].flags.writeable and not t[2].flags.writeable
    with pytest.raises(ValueError, match="same components"):
        agent.store((pending[0], obs[0], held[0]), pending[0], 0., (pending[0], obs[0]), False)
    seen = []
    handle = agent.critic_targets[0].register_forward_hook(lambda m, inp, out: seen.append(inp[0][2].clone()))
    agent.update()
    handle.remove()
    next_held = {tuple(t[2]) for _, _, _, t, _ in stored}
    assert seen and all(tuple(row.numpy()) in next_held for row in seen[0])
    # Extra columns learn from the holdings inputs.
    assert torch.count_nonzero(agent.critics[0].phi[0].weight[:, -2:]) > 0


def test_checkpoints_reconstruct_the_recorded_architecture(tmp_path):
    from experiments.synthetic import metadata
    data = metadata(0, 8)
    data.update(assets=[f"A{i}" for i in range(O)], features=list("abcde"))
    rng = np.random.default_rng(4)
    pending, obs, held = batch(rng, 8)
    agent = build_agent(O, F, AgentConfig.ddpg(seed=5, batch_size=4), state="holdings")
    for i in range(7):
        agent.store((pending[i], obs[i], held[i]), pending[i + 1], 0.01,
                    (pending[i + 1], obs[i + 1], held[i + 1]), False)
        agent.update()
    save(tmp_path / "actor.pt", agent, data, dict(steps=7), networks=True)
    snapshot = read(tmp_path / "actor.pt")
    assert snapshot["kind"] == "networks" and set(snapshot["states"]) == {"critics", "actor_target", "critic_targets"}
    policy = Policy(tmp_path / "actor.pt")
    assert policy.holdings_aware
    with pytest.raises(ValueError, match="holdings"):
        policy.preprocessed(pending[0], obs[0])
    np.testing.assert_array_equal(policy.preprocessed(pending[0], obs[0], held[0]),
                                  agent.select_action((pending[0], obs[0], held[0]), noise=False))
    # The untrained holdings policy equals the untrained original policy.
    original = build_agent(O, F, AgentConfig.ddpg(seed=5))
    save(tmp_path / "original.pt", original, data, dict(steps=0))
    np.testing.assert_array_equal(Policy(tmp_path / "actor.pt", untrained=True).preprocessed(pending[1], obs[1], held[1]),
                                  Policy(tmp_path / "original.pt").preprocessed(pending[1], obs[1]))
    with pytest.raises(ValueError, match="holdings"):
        Policy(tmp_path / "original.pt").preprocessed(pending[1], obs[1], held[1])
    # Full snapshots round-trip three-part replay states exactly.
    save(tmp_path / "full.pt", agent, data, dict(steps=56, episodes=7), full=True)
    restored, _, _ = resume(tmp_path / "full.pt")
    assert restored.architecture == agent.architecture
    for (s, a, r, t, d), (u, b, q, v, e) in zip(agent.replay_buffer.buffer, restored.replay_buffer.buffer, strict=True):
        for x, y in zip((*s, a, *t), (*u, b, *v), strict=True):
            np.testing.assert_array_equal(x, y)
        assert (r, d) == (q, e)
    for k in ("actor", "critics", "critic_targets", "actor_target"):
        for x, y in zip(getattr(agent, k).state_dict().values(), getattr(restored, k).state_dict().values()):
            assert torch.equal(x, y)


@pytest.fixture
def snapshot_csv():
    import pandas as pd
    with TemporaryDirectory() as tmp:
        dates = pd.bdate_range("2023-01-03", periods=160)
        rng = np.random.default_rng(11)
        close = 100 * np.exp(np.cumsum(rng.normal(0, .015, (160, 10)), axis=0))
        frames = {}
        for field, k in (("Open", 1.001), ("High", 1.01), ("Low", .99), ("Close", 1.)):
            frames[field] = np.c_[close * k, np.full(160, 4.)]
        frames["Volume"] = np.c_[rng.uniform(1e5, 2e5, (160, 10)), np.full(160, 1.)]
        tickers = [f"S{i}" for i in range(10)] + ["^IRX"]
        raw = pd.concat({f: pd.DataFrame(v, index=dates, columns=tickers) for f, v in frames.items()}, axis=1)
        path = Path(tmp) / "generated.csv"
        raw.to_csv(path)
        yield path


def test_financial_runner_alignment_and_deterministic_evaluation(snapshot_csv):
    pytest.importorskip("tradingenv")
    pytest.importorskip("yfinance")
    from experiments import financial
    root = snapshot_csv.parent
    train = root / "train"
    financial.run(financial.arguments(
        ["train", "--data", str(snapshot_csv), "--out", str(train), "--steps", "30", "--variant",
         "projection", "--batch-size", "8", "--save-every", "10", "--state", "holdings",
         "--network-snapshots"]))
    rows = [json.loads(s) for s in (train / "steps.jsonl").read_text().splitlines()]
    replay = read(train / "mid_episode.pt")["replay"]
    pending, obs, held, action, reward, next_pending, next_obs, next_held, terminal = (c.numpy() for c in replay)
    assert len(held) == 30 and not held[0].any() and not pending[0].any() and not terminal.any()
    for i, row in enumerate(rows):
        # Next-state holdings are the broker's weights recorded after that step...
        np.testing.assert_allclose(next_held[i], row["holdings"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(1 - next_held[i].sum(dtype=float), row["cash_weight"], atol=1e-6)
        np.testing.assert_array_equal(action[i], np.float32(row["target"]))
        assert reward[i] == row["reward"]
        if i:  # ...and they are the pre-decision holdings of the following transition.
            np.testing.assert_array_equal(held[i], next_held[i - 1])
            np.testing.assert_array_equal(pending[i], action[i - 1])
    assert rows[0]["trades"] == 0 and any(r["trades"] for r in rows[1:])
    assert read(train / "actor-10.pt")["kind"] == "networks"
    assert read(train / "actor.pt")["architecture"]["state"] == "holdings"

    def validate(name):
        out = root / name
        financial.run(financial.arguments(
            ["validate", "--data", str(snapshot_csv), "--out", str(out), "--steps", "20",
             "--policy", "trained", "--checkpoint", str(train / "actor.pt")]))
        return [json.loads(s) for s in (out / "steps.jsonl").read_text().splitlines()]

    first, second = validate("v1"), validate("v2")
    assert first == second
    # Recompute every submission from the logged pre-decision state.
    market, env, _ = financial.prepare(snapshot_csv, "validate")
    act = financial.bind_policy(Policy(train / "actor.pt"), market, selected=(1, env))
    obs = env.reset()
    from experiments.execution import install
    install(env)
    state = (np.zeros(10, np.float32), obs, np.zeros(10, np.float32))
    for row in first:
        np.testing.assert_array_equal(act(*state), np.float32(row["target"]))
        obs, _, _, _ = env.step(np.float32(row["target"]))
        from scripts.holdings import broker_holdings
        state = (np.float32(row["target"]), obs, broker_holdings(env))
        np.testing.assert_allclose(state[2], row["holdings"], atol=1e-7)
