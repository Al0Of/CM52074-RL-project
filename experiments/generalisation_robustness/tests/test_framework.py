"""Hand-computed metric checks, parity with the team's loop, and protocol guards."""
import hashlib
import json
import random
import re
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.generalisation_robustness import (agents, analysis, benchmarks, episode, evaluation, legacy, metrics,
                                                   notebook_env, surrogate, training)
from experiments.generalisation_robustness import protocol, study
from experiments.generalisation_robustness.config import UNIVERSE
from experiments.generalisation_robustness.config import reference as unresolved_reference
from experiments.generalisation_robustness.data import (REPO, HeldOutDataError, anchor_check, make_data, read_snapshot)
from scripts import TD3 as team


def reference(**kw):
    """Test configuration. gamma is a placeholder here; the study itself has no default."""
    return unresolved_reference(**{"gamma": .95, **kw})


pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    path = tmp_path_factory.mktemp("s") / "surrogate.csv"
    surrogate.main(["--out", str(path)])
    return path


@pytest.fixture(scope="module")
def data(snap):
    return make_data(reference(), snap)


# -- metrics: values worked out by hand ---------------------------------------
def test_performance_by_hand():
    m = metrics.performance([100, 110, 99, 118.8])            # returns +10%, -10%, +20%
    r = np.array([.1, -.1, .2])
    assert m["total_return"] == pytest.approx(.188)
    assert m["max_drawdown"] == pytest.approx(-.1)            # 110 -> 99
    assert m["log_growth"] == pytest.approx(np.log(1.188) * 84)
    assert m["sharpe"] == pytest.approx(.2 / 3 / np.sqrt(.07 / 3) * np.sqrt(252))   # mean 1/15, var .07/3
    assert m["sortino"] == pytest.approx(r.mean() / np.sqrt(.01 / 3) * np.sqrt(252))


def test_performance_rejects_bad_input():
    for bad in ([1, 2], [1, 0, 1], [1, np.nan, 1]):
        with pytest.raises(ValueError):
            metrics.performance(bad)
    assert np.isnan(metrics.performance([1, 1, 1, 1])["sharpe"])


def test_gap_by_hand():
    s = pd.DataFrame([("agent", "train", .50), ("agent", "validation", .05),
                      ("ew_rebalance", "train", .20), ("ew_rebalance", "validation", .10)],
                     columns=["policy", "split", "log_growth"])
    g = analysis.generalisation_gap(s).set_index("policy").loc["agent"]
    assert g.raw_gap == pytest.approx(.45)
    assert g.excess_gap == pytest.approx(.35)                 # (.5 - .2) - (.05 - .10)


def test_seed_summary_by_hand():
    t = pd.DataFrame(dict(algorithm="A", seed=[0, 1, 2], x=[1., 2., 3.]))
    r = analysis.seed_summary(t, ["algorithm"], ["x"]).iloc[0]
    assert (r["mean"], r.sd, r["min"], r["max"], r.n) == (2, 1, 1, 3, 3)
    assert r.ci_high - 2 == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)     # t(.975, df = 2)
    with pytest.raises(ValueError):
        analysis.seed_summary(pd.concat([t, t]), ["algorithm"], ["x"])


def test_regimes_are_causal():
    rng = np.random.default_rng(0)
    c = pd.DataFrame(np.exp(rng.normal(0, .01, (300, 3)).cumsum(0)), pd.bdate_range("2020", periods=300))
    a = analysis.regimes(c[:200], c)
    c2 = c.copy()
    c2.iloc[250:] *= 5
    pd.testing.assert_frame_equal(a[:250], analysis.regimes(c[:200], c2)[:250])


# -- team results reproduce through this code -----------------------------------
@pytest.mark.parametrize("algorithm", ["DDPG", "TD3-logit", "SAC"])
def test_legacy_seed_means_match_team_summary(algorithm):
    published = pd.read_csv(legacy.FOLDER / "summary.csv").set_index("algorithm").loc[algorithm]
    mine = legacy.seeds().set_index("algorithm").loc[algorithm]
    assert mine["mean"] == pytest.approx(published.log_wealth, abs=1e-12)
    assert (mine["min"], mine["max"]) == pytest.approx((published.lw_min, published.lw_max))


@pytest.mark.parametrize("algorithm", ["DDPG", "TD3-logit", "SAC"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_legacy_gap_matches_team_gap(algorithm, seed):
    team_gap = pd.read_csv(legacy.FOLDER / "train_validation_gap.csv")
    row = team_gap[(team_gap.algorithm == algorithm) & (team_gap.seed == seed)].sort_values("step").iloc[-1]
    t = legacy.summary(seed, algorithm)
    g = analysis.generalisation_gap(t).set_index("policy").loc["agent"]
    n = t.set_index(["policy", "split"]).steps
    assert g.train_excess * n["agent", "train"] / 252 == pytest.approx(row.train_vs_equal, abs=1e-9)
    assert g.validation_excess * n["agent", "validation"] / 252 == pytest.approx(row.validation_vs_equal, abs=1e-9)


# -- protocol guards --------------------------------------------------------------
def test_notebook_class_is_verbatim():
    text = Path(notebook_env.__file__).read_text(encoding="utf8")
    digest = re.search(r"SOURCE_SHA256 = (\w+)", text)[1]
    assert hashlib.sha256(text.split("# --- BEGIN VERBATIM ---\n")[1].encode()).hexdigest() == digest


def test_no_test_data(snap, tmp_path, data):
    data.build()
    assert data.test_env is None and data.X_test is None and data.Y_test is None
    assert max(data.train_env.end, data.val_env.end) < pd.Timestamp("2024-01-01")
    raw = read_snapshot(snap)
    leaked = pd.concat([raw, raw.iloc[[-1]].set_axis([pd.Timestamp("2024-01-02")])])
    leaked.to_csv(tmp_path / "leak.csv")
    with pytest.raises(HeldOutDataError):
        make_data(reference(), tmp_path / "leak.csv")


def test_universe_matches_the_synthetic_data():
    assert {p.name for p in (REPO / "data").iterdir() if len(list(p.glob("*.csv"))) == 100} == set(UNIVERSE)
    assert set(pd.read_csv(REPO / "data_joint" / "10" / "0.csv").Ticker) == set(UNIVERSE)


def test_anchor_check_detects_wrong_prices(snap):
    raw = read_snapshot(snap)
    assert anchor_check(raw, UNIVERSE, "2022-01-01").match.all()
    raw[("Close", "MMM")] *= .8                                 # e.g. a dividend- or spin-off-adjusted series
    assert not anchor_check(raw, UNIVERSE, "2022-01-01").set_index("ticker").match["MMM"]


def test_modes(data):
    real = data.sample_fakes(mode="real")
    assert data.indices is None and np.allclose(real.Y.to_numpy(), data.Y_train.loc[real.Y.index].to_numpy())
    p = data.sample_fakes(mode="permuted")
    assert len(data.indices) == 10 and not np.allclose(p.Y.to_numpy(), real.Y.to_numpy())
    data.build(mode="permuted")
    assert np.allclose(data.val_env.Y.to_numpy(), data.Y_val.loc[data.val_env.Y.index].to_numpy())


def test_path_sampling_is_seeded(snap):
    draw = lambda s: [make_data(reference(seed=s), snap).rng.randrange(100) for _ in range(1)]
    assert draw(0) == draw(0)
    a, b = make_data(reference(seed=0), snap), make_data(reference(seed=0), snap)
    assert [a._permuted_panel(None)[1] for _ in range(3)] == [b._permuted_panel(None)[1] for _ in range(3)]


# -- compatibility -------------------------------------------------------------------
def test_exploration_eps_incompatibility_and_adapter():
    with pytest.raises(TypeError, match="exploration_eps"):
        team.AgentConfig.ddpg(exploration_eps=1)
    assert "exploration_std" in {f.name for f in fields(team.AgentConfig)}
    for name in ("DDPG", "TD3"):
        cfg = reference(algorithm=name)
        agent = agents.build(cfg, 5)
        assert agent.exploration_eps == 1.0
        agents.anneal(agent, cfg)
        assert agent.exploration_eps == pytest.approx(.9)
        for _ in range(60):
            agents.anneal(agent, cfg)
        assert agent.exploration_eps == .01
    cfg = reference(algorithm="SAC")
    sac = agents.build(cfg, 5)
    agents.anneal(sac, cfg)
    assert not hasattr(sac, "exploration_eps")


# -- the episode loop -----------------------------------------------------------------
@pytest.mark.parametrize("algorithm", ["DDPG", "SAC"])
def test_loop_is_identical_to_the_team_loop(data, algorithm):
    """Same actions, rewards and final weights as scripts/TD3.py run_episode."""
    torch.set_num_threads(1)
    env, results = data.sample_fakes(mode="real"), []
    for mine in (True, False):
        agent = agents.build(reference(algorithm=algorithm), 5)
        if mine:
            total = episode.run(env, lambda s: agent.select_action(s, noise=True), agent=agent, max_steps=150).steps.reward.sum()
        else:
            total = team.run_episode(env, agent, train=True, max_steps=150).total_reward
        results.append((total, [p.clone() for p in agent.actor.parameters()]))
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-12)
    assert all(torch.equal(a, b) for a, b in zip(results[0][1], results[1][1]))


def test_accounting(data):
    rng = np.random.default_rng(0)
    ep = episode.run(data.eval_env("validation"), lambda s: rng.dirichlet(np.ones(10)).astype(np.float32))
    s = ep.steps
    assert np.allclose(s.cost, s.commission + s.buy_spread, atol=1e-9)         # NLV loss reconciles to its parts
    gross = s.log_return - np.log1p(s.interest)
    assert np.allclose(s.reward, np.clip(gross / ep.reward_scale, -2, 2), atol=1e-6)
    assert s.log_return.sum() == pytest.approx(np.log(s.nlv.iloc[-1] / ep.initial_nlv))
    assert not np.allclose(ep.proposed.iloc[5], ep.executed.iloc[5], atol=.05)  # delay: proposed is not held yet


def test_benchmark_turnover_known_answers(data):
    env, spec = data.eval_env("validation"), benchmarks.specs(data.Y_train)
    hold = benchmarks.run(env, spec["ew_hold"]).steps
    assert (hold.trades > 0).sum() == 1 and hold.turnover.sum() == pytest.approx(1, abs=1e-4)
    # buying at the ask (1.005 mid) and valuing at the bid (.995 mid) costs .01/1.005, plus commission
    assert hold.cost.iloc[1] == pytest.approx(.01 / 1.005 + .0002, abs=1e-5)
    cash = benchmarks.run(env, spec["cash"]).steps
    assert cash.turnover.sum() == 0 and (cash.log_return >= 0).all()
    free = benchmarks.run(data.eval_env("validation", spread=0, fee=0), spec["ew_rebalance"]).steps
    assert np.allclose(free.cost, 0, atol=1e-12)
    assert data.spread == .01                                    # the sweep leaves the shared setting alone


# -- training, resumption, evaluation ---------------------------------------------------
TIMING = ["build_seconds", "train_seconds", "val_seconds"]


@pytest.fixture
def short(monkeypatch):
    """90-step training episodes keep these tests fast; everything else is the real code."""
    monkeypatch.setattr(training.episode, "train", lambda env, agent: episode.run(
        env, lambda s: agent.select_action(s, noise=True), agent=agent, max_steps=90))


def scramble():
    random.seed(999), np.random.seed(999), torch.manual_seed(999)


def assert_same_run(a, b, epochs):
    x, y = (pd.read_csv(d / "epochs.csv").drop(columns=TIMING) for d in (a, b))
    pd.testing.assert_frame_equal(x, y)
    p, q = (torch.load(d / "policies" / f"epoch_{epochs:03d}.pt", weights_only=True)["actor"] for d in (a, b))
    assert all(torch.equal(p[k], q[k]) for k in p)


@pytest.mark.parametrize("algorithm", ["DDPG", "TD3", "SAC"])
def test_repeat_and_resume_are_exact(snap, tmp_path, algorithm, short):
    cfg = reference(algorithm=algorithm, epochs=3)
    a = training.train(cfg, snap, tmp_path / "a")
    scramble()
    training.train(cfg, snap, tmp_path / "b", stop_after=1)
    scramble()
    b = training.train(cfg, snap, tmp_path / "b")
    assert_same_run(a, b, 3)
    assert training.is_complete(b) and not (b / "resume.pt").exists() and (b / "final_state.pt").exists()
    before = (b / "epochs.csv").stat().st_mtime_ns
    training.train(cfg, snap, tmp_path / "b")                      # a finished run is left alone
    assert (b / "epochs.csv").stat().st_mtime_ns == before


def test_damaged_or_missing_saves(snap, tmp_path, short):
    cfg = reference(epochs=3)
    good = training.train(cfg, snap, tmp_path / "good")
    out = training.train(cfg, snap, tmp_path / "x", stop_after=2)
    whole = (out / "resume.pt").read_bytes()
    (out / "resume.pt").write_bytes(whole[: len(whole) // 2])     # interrupted upload: falls back to epoch 1
    assert_same_run(good, training.train(cfg, snap, tmp_path / "x"), 3)
    out = training.train(cfg, snap, tmp_path / "y", stop_after=1)
    (out / "resume.pt").unlink()                                  # stopped before the first save: starts again
    assert_same_run(good, training.train(cfg, snap, tmp_path / "y"), 3)


def test_resume_refuses_changed_code_or_data(snap, tmp_path, short):
    cfg = reference(epochs=2)
    out = training.train(cfg, snap, tmp_path, stop_after=1)
    info = json.loads((out / "run.json").read_text())
    for edit in (lambda i: i.update(training_code_sha256="x"), lambda i: i["data"].update(snapshot_sha256="x")):
        changed = json.loads(json.dumps(info))
        edit(changed)
        (out / "run.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="changed since"):
            training.train(cfg, snap, tmp_path)


def test_evaluation(snap, tmp_path, short):
    run = training.train(reference(epochs=1), snap, tmp_path)
    t = evaluation.evaluate_run(run, snap, spreads=(0, .01))
    pick = lambda name, **q: t[name].query(" and ".join(f"{k} == {v!r}" for k, v in q.items()))
    base = pick("summary", policy="agent", split="validation").log_growth.item()
    # the normal cost, and "daily" execution, must both equal the main evaluation exactly
    assert pick("costs", policy="agent", spread=.01).log_growth.item() == base
    assert pick("frequency", policy="agent", split="validation", frequency="daily").log_growth.item() == base
    # static mean: average of the agent's proposed weights over the TRAINING split, by independent calculation
    w = pick("weights", policy="agent", split="train").filter(like="proposed_").mean()
    assert np.allclose(w / w.sum(), t["static_mean"].weight, atol=1e-9)
    held = pick("weights", policy="agent_static_mean", split="validation").filter(like="proposed_")
    assert np.allclose(held, t["static_mean"].weight.to_numpy()[None], atol=1e-6)
    # selection + adaptation = total excess, and gross - cost = net
    a = t["adaptation"]
    assert np.allclose(a.selection + a.adaptation, a.total_excess)
    assert np.allclose(a.adaptation_gross - a.extra_cost, a.adaptation)


def test_execution_frequency(data):
    """Identical decisions; trades only on every n-th execution day."""
    agent = agents.build(reference(), 5)
    act = lambda s: agent.select_action(s, noise=False)
    rng = np.random.default_rng(0)
    order = rng.dirichlet(np.ones(10), 500).astype(np.float32)
    for days in (1, 5, 21):
        e = episode.run(data.eval_env("validation"), act, schedule=benchmarks.every(days))
        if days == 1:
            daily = e
        assert np.array_equal(e.proposed, daily.proposed)
        i = iter(order)
        e = episode.run(data.eval_env("validation"), lambda s: next(i), schedule=benchmarks.every(days))
        k = np.flatnonzero(e.steps.trades > 0)
        assert k[0] == 1 and ((k - 1) % days == 0).all() and len(k) >= .95 * len(range(1, len(e.steps), days))


# -- the study: gates and comparison checks ------------------------------------------------
def make_study(path, p):
    path.mkdir(parents=True, exist_ok=True)
    protocol.save(path, p)
    return path


def test_unresolved_settings_block(tmp_path):
    s = make_study(tmp_path / "s", protocol.default())
    assert unresolved_reference().gamma is None
    with pytest.raises(ValueError, match="gamma is unresolved"):
        agents.build(unresolved_reference(), 5)
    with pytest.raises(ValueError, match="gamma"):
        protocol.config(protocol.load(s), "DDPG", "permuted", 0)
    p = protocol.confirm(s, "gamma", .95, "test")
    assert protocol.config(p, "TD3", "real", 1).gamma == .95
    with pytest.raises(ValueError, match="sac_gamma"):
        protocol.config(p, "SAC", "real", 1)
    c = protocol.config(p, *protocol.REFERENCE)
    assert (c.epochs, c.batch_size, c.annealing, c.channels, c.embedding_dim, c.hidden_dim, c.num_heads,
            c.num_attention_layers) == (48, 64, .9, 16, 32, 32, 4, 0)


def test_matrix():
    m = protocol.matrix()
    assert len(m) == len(set(m)) == 18 and m[0] == ("DDPG", "permuted", 0)


def test_real_study_refuses_surrogate(snap, tmp_path):
    s = make_study(tmp_path / "s", protocol.default())
    protocol.confirm(s, "gamma", .95, "test")
    with pytest.raises(ValueError, match="surrogate"):
        study.reference(s, snap)
    assert not (s / "runs").exists()


def test_comparison_rejects_inconsistent_runs(snap, tmp_path, short):
    s = make_study(tmp_path / "s", protocol.rehearsal())
    with pytest.raises(ValueError, match="not been accepted"):
        study.run_all(s, snap)
    ref = study.reference(s, snap)
    p = protocol.load(s)
    other = study.run_one(s, p, ("DDPG", "real", 0), snap)
    check = lambda **kw: study.check_runs([ref, other], **{"allow_surrogate": True, **kw})
    assert len(check()) == 2
    for kw, message in ((dict(allow_surrogate=False), "surrogate data"), (dict(expected_epochs=48), "expected 48"),
                        (dict(require_matrix=True), "16 of 18 runs missing")):
        with pytest.raises(study.InconsistentRuns, match=message):
            check(**kw)
    with pytest.raises(study.InconsistentRuns, match="duplicate"):
        study.check_runs([ref, ref], allow_surrogate=True)

    def tampered(file, edit, message):
        f = other / file
        original = f.read_text()
        d = json.loads(original)
        edit(d)
        f.write_text(json.dumps(d))
        with pytest.raises(study.InconsistentRuns, match=message):
            check()
        f.write_text(original)
    e = "evaluation/epoch_001/settings.json"
    tampered("run.json", lambda d: d["data"].update(snapshot_sha256="x"), "price snapshot")
    tampered("run.json", lambda d: d["config"].update(spread=.02), "configuration")
    tampered("run.json", lambda d: d["config"].update(gamma=.99), "gamma")
    tampered("run.json", lambda d: d.update(training_code_sha256="x"), "training code")
    tampered("complete.json", lambda d: d.update(interactions=1), "training budget")
    tampered("complete.json", lambda d: d.update(final_policy_sha256="x"), "not the trained final policy")
    tampered(e, lambda d: d.update(spreads=[0]), "evaluation settings")
    tampered(e, lambda d: d.update(validation_last="2024-01-02"), "final test period")
    (other / "complete.json").rename(other / "c")
    with pytest.raises(study.InconsistentRuns, match="incomplete"):
        check()


def test_altered_snapshot_is_refused(snap, tmp_path):
    copy = tmp_path / "s.csv"
    copy.write_bytes(snap.read_bytes() + b"\n")
    copy.with_suffix(".manifest.json").write_bytes(snap.with_suffix(".manifest.json").read_bytes())
    with pytest.raises(ValueError, match="was changed"):
        study.check_snapshot(protocol.rehearsal(), copy)
