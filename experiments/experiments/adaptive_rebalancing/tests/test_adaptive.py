"""Study 2 tests. Surrogate prices and untrained fixture policies only. Several checks follow ideas in Arvin's
environment_validation (future shocks, reordered assets, flat prices); they test this package, not his."""
import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.adaptive_rebalancing import analysis, experiment, fixtures, overlay, portfolio, protocol, rules, simulate, study1
from experiments.generalisation_robustness import benchmarks, episode, metrics, surrogate
from experiments.generalisation_robustness.data import HeldOutDataError, read_snapshot

pytestmark = pytest.mark.filterwarnings("ignore")
COSTS = portfolio.Costs(spread=.01, fee=.0002, margin=.02)
EW = np.full(10, .1)


def one(*pairs):
    w = np.zeros(10)
    for i, x in pairs:
        w[i] = x
    return w


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Surrogate prices, nine fixture policies, and one complete calibrated, frozen and validated study."""
    root = tmp_path_factory.mktemp("s2")
    surrogate.main(["--out", str(root / "s.csv")])
    fixtures.study1_folder(root / "one", root / "s.csv")
    two = root / "two"
    two.mkdir()
    p = protocol.default(rehearsal=True)
    p["settings"]["random_days_draws"]["value"] = 2
    protocol.write(two / "protocol.json", p)
    experiment.calibrate(two, root / "one", root / "s.csv")
    experiment.freeze(two, "test")
    experiment.validate(two, root / "one", root / "s.csv")
    return dict(snapshot=root / "s.csv", one=root / "one", two=two)


@pytest.fixture(scope="session")
def ctx(world):
    return experiment.Context(world["two"], world["one"], world["snapshot"])


@pytest.fixture(scope="session")
def name(ctx):
    return next(iter(ctx.ensembles))


def params(**kw):
    return rules.Params(**{**dict(step=.25, high_disagreement=.5, high_risk=.2), **kw})


def today(current, ensemble, d=.1, vol=(.01,) * 10, index=5, **kw):
    cov = None if vol is None else np.diag(np.square(vol))
    return rules.Today(index, np.asarray(ensemble, float), d, np.asarray(current, float), cov, COSTS, **kw)


# -- Study 1 is untouched -----------------------------------------------------------------
def test_study1_files_match_the_frozen_commit():
    r = study1.verify_source()
    assert r["ok"], r
    assert r["training_code_sha256"] == json.loads(study1.LOCK.read_text())["training_code_sha256"]


# -- weights and disagreement ----------------------------------------------------------------
def test_disagreement_by_hand():
    a, b, c = one((0, 1)), one((1, 1)), one((2, 1))
    assert portfolio.disagreement([a, a, a]) == 0
    assert portfolio.disagreement([a, b, c]) == 1
    assert portfolio.disagreement([a, a, b]) == pytest.approx(2 / 3)                     # pairs 0, 1, 1
    assert portfolio.disagreement([one((0, .5), (1, .5)), a]) == pytest.approx(.5)
    with pytest.raises(ValueError):
        portfolio.disagreement([a])


def test_ensemble_mean_and_validity():
    assert np.allclose(portfolio.ensemble_mean([one((0, 1)), one((1, 1)), one((1, 1))]), one((0, 1 / 3), (1, 2 / 3)))
    for bad in (one((0, .9)), one((0, 1.2), (1, -.2)), one((0, np.nan)), np.full(10, .2)):
        with pytest.raises(ValueError):
            portfolio.on_simplex(bad)


def test_nominal_rejects_reordered_assets_and_other_days(ctx):
    a, b = (copy.deepcopy(ctx.individual(c, "validation")) for c in list(ctx.members)[:2])
    b.proposed = b.proposed[b.proposed.columns[::-1]]
    with pytest.raises(ValueError, match="asset order"):
        simulate.Nominal(["a", "b"], [a, b])
    b = copy.deepcopy(a)
    b.steps["decision"] = b.steps.decision + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="different days"):
        simulate.Nominal(["a", "b"], [a, b])


# -- risk -----------------------------------------------------------------------------------------
def test_risk_by_hand():
    cov = np.array([[.0004, .0001], [.0001, .0009]])           # w'Sw = .25*.0004 + .25*.0009 + 2*.25*.0001 = .000375
    assert portfolio.risk([.5, .5], cov) == pytest.approx(np.sqrt(252 * .000375))
    assert portfolio.risk([.25, .25], cov) == pytest.approx(.5 * portfolio.risk([.5, .5], cov))      # half in cash
    assert portfolio.risk([0, 0], cov) == 0


def test_covariance_window_is_strictly_causal():
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(np.exp(rng.normal(0, .01, (100, 3)).cumsum(0)), pd.bdate_range("2020", periods=100))
    c, day = portfolio.Covariance(prices, 20), prices.index[60]
    r = prices.pct_change()
    assert np.allclose(c.at(day), np.cov(r.iloc[40:60].to_numpy(), rowvar=False))        # 20 returns, last one is day 59
    shocked = prices.copy()
    shocked.iloc[60:] *= 7                                                                # the decision day itself and later
    assert np.array_equal(portfolio.Covariance(shocked, 20).at(day), c.at(day))
    assert c.at(prices.index[20]) is None and c.at(prices.index[21]) is not None          # 19 and 20 earlier returns
    with pytest.raises(ValueError):
        portfolio.Covariance(prices.mask(prices.index == day), 20)


def test_flat_prices_give_zero_risk_not_an_error():
    c = portfolio.Covariance(pd.DataFrame(100., pd.bdate_range("2020", periods=90), range(10)), 63)
    cov = c.at("2021-01-01")
    assert portfolio.risk(EW, cov) == 0 and np.allclose(portfolio.reference("inverse_vol", cov, 10), EW)
    assert experiment.data_quality(pd.DataFrame({"a": [1, 1, 1, 2], "b": [1, 2, 3, 3]}))["longest_unchanged_run"] == 2


# -- decision rules ----------------------------------------------------------------------------------
LOW, HIGH = .1, .9
CALM, WILD = (.01,) * 10, (.05,) + (.01,) * 9                    # asset 0 is much riskier than the others


def test_low_disagreement_low_risk_follows():
    t = today(EW, one((1, 1)), LOW, CALM)
    for rule in (rules.disagreement_rule, rules.disagreement_risk_rule):
        d = rule(t, params())
        assert d.execute and d.step == 1 and np.array_equal(d.target, one((1, 1))) and d.reason == "follow"


def test_high_disagreement_low_risk_reduces_or_skips():
    t = today(EW, one((1, 1)), HIGH, CALM)
    for rule in (rules.disagreement_rule, rules.disagreement_risk_rule):
        d = rule(t, params())
        assert d.execute and np.allclose(d.target, .75 * EW + .25 * one((1, 1)))
        assert not rule(t, params(step=0)).execute
    assert rules.disagreement_rule(today(EW, EW, .5), params()).step == 1                # exactly at the threshold: not high


def test_high_disagreement_high_risk_is_not_a_blind_freeze():
    risky = one((0, 1))                                            # everything in the wild asset
    t = today(risky, risky, HIGH, WILD)                            # the ensemble offers no improvement
    d = rules.disagreement_risk_rule(t, params())
    assert d.execute and d.direction == "reference" and d.high_risk and d.high_disagreement
    assert np.allclose(d.target, .75 * risky + .25 * EW)
    assert t.risk_after(d.target) < t.risk_now()
    t = today(risky, one((1, .5), (2, .5)), HIGH, WILD)            # here the ensemble is the lower-risk direction
    assert rules.disagreement_risk_rule(t, params()).direction == "ensemble"


def test_low_disagreement_high_risk_checks_the_target():
    risky = one((0, 1))
    d = rules.disagreement_risk_rule(today(risky, one((1, 1)), LOW, WILD), params())
    assert d.step == 1 and d.reason == "high_risk_follow_reduces_risk"
    current = one((0, .5), (1, .5))
    d = rules.disagreement_risk_rule(today(current, risky, LOW, WILD), params())          # agreed target is riskier
    assert d.direction == "reference" and d.step == .25


def test_no_candidate_reduces_risk_is_reported_and_holds():
    safest = 1 / np.square(WILD) / np.sum(1 / np.square(WILD))            # the minimum-variance portfolio cannot be improved
    d = rules.disagreement_risk_rule(today(safest, one((0, 1)), HIGH, WILD), params(high_risk=.01))
    assert not d.execute and d.reason == "high_risk_no_candidate_reduces_risk" and len(d.risks) == 3


def test_high_risk_orders_never_raise_estimated_risk():
    rng, seen = np.random.default_rng(0), set()
    for _ in range(400):
        t = today(rng.dirichlet(np.full(10, .3)), rng.dirichlet(np.full(10, .2)), rng.random(), rng.uniform(.005, .05, 10),
                  borrowing_limit=.02)
        d = rules.disagreement_risk_rule(t, params(high_risk=.1))
        seen.add(d.reason)
        if d.high_risk and d.execute:
            assert t.risk_after(d.target) < t.risk_now()
        portfolio.on_simplex(d.target)
    assert len([r for r in seen if r.startswith("high_risk")]) == 4                        # every branch was exercised


def test_conditions_3_and_4_differ_only_when_risk_is_high():
    rng = np.random.default_rng(1)
    for _ in range(200):
        t = today(rng.dirichlet(np.ones(10)), rng.dirichlet(np.ones(10)), rng.random(), rng.uniform(.005, .05, 10))
        a, b = (r(t, params(high_risk=.2)) for r in (rules.disagreement_rule, rules.disagreement_risk_rule))
        if t.risk_now() <= .2:
            assert np.array_equal(a.target, b.target) and a.step == b.step and a.reason == b.reason


def test_risk_only_is_condition_4_without_disagreement():
    """The ablation ignores disagreement completely, and equals Condition 4 whenever the members agree."""
    rng = np.random.default_rng(2)
    differs = 0
    for _ in range(300):
        c, e, vol = rng.dirichlet(np.ones(10)), rng.dirichlet(np.ones(10)), rng.uniform(.005, .05, 10)
        low, high = today(c, e, LOW, vol), today(c, e, HIGH, vol)
        a, b, full = rules.risk_only_rule(low, params()), rules.risk_only_rule(high, params()), rules.disagreement_risk_rule(low, params())
        assert np.array_equal(a.target, b.target) and a.reason == b.reason == full.reason and np.array_equal(a.target, full.target)
        differs += not np.array_equal(b.target, rules.disagreement_risk_rule(high, params()).target)
        if low.risk_now() <= .2:
            assert a.step == 1 and a.reason == "follow"
    assert differs > 50


def test_edge_states():
    p = params()
    for rule in (rules.follow, rules.disagreement_rule, rules.disagreement_risk_rule, rules.constant(.25), rules.every(5)):
        assert rule(today(np.zeros(10), EW, HIGH, WILD, index=0), p).reason == "entry"
        assert rule(today(np.zeros(10), EW, HIGH, WILD, index=7), p).step == 1             # still all cash later on
    overdrawn = EW * 1.03                                                                  # 3% borrowed after costs
    d = rules.disagreement_rule(today(overdrawn, one((1, 1)), HIGH), p)
    assert d.target.sum() == pytest.approx(1)
    d = rules.disagreement_risk_rule(today(EW, one((1, 1)), HIGH, None), p)                # too little history
    assert d.reason == "high_disagreement|risk_unavailable" and d.step == .25


# -- orders: agreement with the real broker ------------------------------------------------------------------
def test_after_order_matches_the_broker(ctx):
    """Predicted weights after each pending order equal the weights the broker reports after executing it."""
    rng = np.random.default_rng(0)
    env, held = ctx.data.eval_env("validation"), []

    def act(state):
        w = env.broker.holdings_weights()
        held.append([w.get(c, 0.) for c in env.action_space.contracts])
        x = rng.dirichlet(np.full(10, .5))
        x[rng.integers(10)] = 0                                    # an exact zero is sold even when it is below 2%
        return (x / x.sum()).astype(np.float32)
    ep = episode.run(env, act, max_steps=200)
    for k in range(1, 200):
        got = portfolio.after_order(held[k], ep.proposed.iloc[k - 1], ctx.costs)
        assert np.allclose(got, ep.executed.iloc[k], atol=2e-6), k


def test_borrowing_limit():
    """The limit applies to the estimate at decision time. The next two tests cover what is realised."""
    held, target = one(*[(i, .1) for i in range(10)]), one((0, .19), *[(i, .09) for i in range(1, 10)])
    assert portfolio.after_order(held, target, COSTS).sum() > 1.08                         # one purchase, nine skipped sales
    cut = portfolio.funded(held, target, COSTS, .02)
    assert portfolio.after_order(held, cut, COSTS).sum() <= 1.02 + 1e-6 and (cut >= 0).all() and cut.sum() <= 1
    assert np.array_equal(portfolio.funded(held, target, COSTS, 1), target)                # limit switched off


def test_matched_individuals(ctx):
    """With the limit off, following one member through our simulator IS its Study 1 evaluation. With it on, only borrowing differs."""
    cell = next(iter(ctx.members))
    original, old = ctx.individual(cell, "validation"), ctx.values["order_borrowing_limit"]
    try:
        ctx.values["order_borrowing_limit"] = 1.0
        ep, log = ctx.funded_individual(cell)
        pd.testing.assert_index_equal(ep.steps.index, original.steps.index)
        numbers = original.steps.drop(columns=["decision", "nlv"])
        assert np.allclose(ep.steps[numbers.columns], numbers, atol=1e-6)                    # float32 rounding of the weights only
        assert log.disagreement.isna().all() and not log.high_disagreement.any()
    finally:
        ctx.values["order_borrowing_limit"] = old
    ep, _ = ctx.funded_individual(cell)
    assert ep.steps.cash_weight.min() >= original.steps.cash_weight.min() - 1e-9


def test_estimated_and_realised_borrowing_are_different_quantities(ctx, name):
    ep, log = ctx.simulate(name, "validation", rules.constant(.25), params())
    s = experiment.summary(ep, log, ctx.values["order_borrowing_limit"])
    realised = np.clip(-ep.steps.cash_weight.to_numpy(), 0, None)
    assert s["realised_borrowing_max"] == realised.max()
    assert not np.allclose(log.order_borrowing_estimate.to_numpy()[:-1], realised[1:], atol=1e-4)      # prices moved in between
    assert np.allclose(np.clip(-log.cash_current, 0, None), realised, atol=2e-5)


def test_component_activity_is_measured_on_real_executions(ctx, name):
    p = params(high_disagreement=float(np.quantile(ctx.nominal(name, "validation").disagreement, .75)), high_risk=.15)
    ep, log = ctx.simulate(name, "validation", rules.disagreement_risk_rule, p, rules.WITHOUT["disagreement_risk"])
    assert log.risk_changed_trade.sum() > 0 and log.disagreement_changed_trade.sum() > 0
    assert log[log.risk_changed_decision].high_risk.all()                                  # risk acts only in its own state
    assert log[log.disagreement_changed_decision].high_disagreement.all()
    assert not (log.risk_changed_trade & ~log.risk_changed_decision).any()
    a = experiment.activity(log)
    assert a["risk_changed_trade_episodes"] <= a["risk_changed_trade_days"] <= a["risk_changed_decision_days"]
    # a component that is never triggered is reported as inactive
    _, log = ctx.simulate(name, "validation", rules.disagreement_risk_rule, params(high_risk=9.), rules.WITHOUT["disagreement_risk"])
    assert experiment.activity(log)["risk_changed_decision_days"] == 0


def test_skip_places_no_order_but_resubmitting_does(ctx, name):
    n = ctx.nominal(name, "validation")
    _, log = ctx.simulate(name, "validation", rules.every(10 ** 6), params())              # enter once, then always skip
    ep, _ = ctx.simulate(name, "validation", rules.every(10 ** 6), params())
    assert (ep.steps.trades > 0).sum() == 1 and ep.steps.trades.iloc[1] > 0                # the entry, one day after deciding
    assert not log.execute[1:].any()
    first = n.mean[0].astype(np.float32)
    again = episode.run(ctx.data.eval_env("validation"), lambda s: first)                  # "keep the old target" instead
    assert (again.steps.trades > 0).sum() > 1


def test_weekly_orders_execute_the_day_after(ctx, name):
    ep, log = ctx.simulate(name, "validation", rules.every(5), params())
    k = np.flatnonzero(ep.steps.trades > 0)
    assert ((k - 1) % 5 == 0).all() and (np.flatnonzero(log.execute) % 5 == 0).all()


def test_current_holdings_are_actual_not_proposed(ctx, name):
    ep, log = ctx.simulate(name, "validation", rules.constant(.25), params())
    a = ep.executed.columns
    assert np.allclose(log[[f"current_{x}" for x in a]], ep.executed, atol=2e-6)           # known before it happens
    assert not np.allclose(log[[f"current_{x}" for x in a]].iloc[50], log[[f"ensemble_{x}" for x in a]].iloc[49], atol=.02)
    assert log.cash_current[0] == 1 and log.risk_current[0] == 0 and log.risk_current[1] > 0


def test_accounting_reconciles(ctx, name):
    ep, _ = ctx.simulate(name, "validation", rules.disagreement_risk_rule, params(high_disagreement=.3, high_risk=.15))
    s = ep.steps
    assert np.allclose(s.cost, s.commission + s.buy_spread, atol=1e-9)
    assert s.log_return.sum() == pytest.approx(np.log(s.nlv.iloc[-1] / ep.initial_nlv))


# -- members: greedy, frozen, reproducible -------------------------------------------------------------------------
def test_members_are_frozen_and_deterministic(ctx):
    m = next(iter(ctx.members.values()))
    before = {k: v.clone() for k, v in m.agent.actor.state_dict().items()}
    a, b = m.evaluate(ctx.data, "validation"), m.evaluate(ctx.data, "validation")
    pd.testing.assert_frame_equal(a.steps, b.steps)
    pd.testing.assert_frame_equal(a.proposed, b.proposed)
    assert all(torch.equal(v, before[k]) for k, v in m.agent.actor.state_dict().items())
    assert not any(p.requires_grad for p in m.agent.actor.parameters())
    assert len(m.agent.replay_buffer.buffer) == 0 and m.agent.actor_updates == m.agent.critic_updates == 0


def test_parity_with_study1_is_checked(ctx):
    m = next(iter(ctx.members.values()))
    ep = m.evaluate(ctx.data, "validation")
    assert max(v for k, v in m.parity("validation", ep).items() if k in ("metrics", "proposed", "executed")) < 1e-6
    ep.proposed.iloc[3, 0] += .01
    assert m.parity("validation", ep)["proposed"] > experiment.PARITY


@pytest.mark.parametrize("which", [0, 1])                             # homogeneous, then DDPG + TD3 + SAC
def test_shadow_proposals_equal_live_inference(ctx, which):
    """Members queried live inside a condition that trades differently give the same proposals."""
    name = list(ctx.ensembles)[which]
    n, members = ctx.nominal(name, "validation"), [ctx.members[c] for c in ctx.ensembles[name]]
    env, k = ctx.data.eval_env("validation"), iter(range(10 ** 6))
    previous = [np.zeros(10, dtype=np.float32) for _ in members]

    def act(state):
        j = next(k)
        for i, m in enumerate(members):
            previous[i] = m.act((previous[i], state[1]))
            assert np.array_equal(previous[i], n.weights[j, i].astype(np.float32))
        return EW.astype(np.float32)
    episode.run(env, act, schedule=benchmarks.every(21), max_steps=120)


def test_future_prices_do_not_change_earlier_decisions(world, ctx, name):
    raw = read_snapshot(world["snapshot"])
    day = ctx.data.Y_val.index[250]
    p = params(high_disagreement=.3, high_risk=.15)
    cut = pd.concat([ctx.data.Y_train, ctx.data.Y_val])
    cut.loc[cut.index >= day] *= np.linspace(.5, 3, 10)
    logs = []
    for prices in (ctx.prices("validation"), cut):
        cov = portfolio.Covariance(prices, 63)
        logs.append(simulate.run(ctx.data.eval_env("validation"), ctx.nominal(name, "validation"), rules.disagreement_risk_rule, p,
                                 cov, ctx.costs)[1])
    early = logs[0].decision <= day
    pd.testing.assert_frame_equal(logs[0][early], logs[1][early])
    assert not logs[0].risk_current.equals(logs[1].risk_current) and raw.index.max() < pd.Timestamp("2024-01-01")


# -- checkpoints and data ----------------------------------------------------------------------------------------------
def test_ensemble_membership():
    e = study1.ensembles("TD3", "real")
    assert [study1.check_members(c) for c in e.values()] == ["homogeneous"] + ["heterogeneous"] * 3
    D = "DDPG"
    for bad in ([(D, "real", 0), (D, "permuted", 1), (D, "real", 2)], [(D, "real", 0)] * 3, [(D, "real", 0), (D, "real", 1)],
                [(D, "real", 0), ("TD3", "real", 1), ("SAC", "real", 2)], [(D, "real", 0), (D, "real", 1), ("SAC", "real", 2)]):
        with pytest.raises(ValueError):
            study1.check_members(bad)


def test_bad_checkpoints_are_found_and_refused(world, tmp_path):
    folder = tmp_path / "one"
    shutil.copytree(world["one"], folder)
    run = {tuple(json.loads((r / "run.json").read_text())["config"][k] for k in ("algorithm", "mode", "seed")): r
           for r in (folder / "runs").iterdir()}
    A = ("DDPG", "permuted")
    (run[*A, 0] / "complete.json").unlink()
    policy = run[*A, 1] / "policies" / "epoch_001.pt"
    policy.write_bytes(policy.read_bytes()[:-50])
    edit = lambda r, f: (r / "run.json").write_text(json.dumps(f(json.loads((r / "run.json").read_text()))))
    edit(run[*A, 2], lambda d: {**d, "training_code_sha256": "x"})
    shutil.rmtree(run["TD3", "permuted", 0])
    edit(run["TD3", "permuted", 1], lambda d: {**d, "config": {**d["config"], "gamma": .5}})
    (run["TD3", "permuted", 2] / "evaluation" / "epoch_001" / "settings.json").unlink()
    shutil.copytree(run["SAC", "permuted", 0], folder / "runs" / "copy")
    t = study1.discover(folder, rehearsal=True).query("mode == 'permuted'").set_index(["algorithm", "seed"]).state.to_dict()
    assert t == {("DDPG", 0): "incomplete", ("DDPG", 1): "corrupt", ("DDPG", 2): "incompatible", ("TD3", 0): "missing",
                 ("TD3", 1): "incompatible", ("TD3", 2): "not evaluated", ("SAC", 0): "incompatible", ("SAC", 1): "ok", ("SAC", 2): "ok"}
    with pytest.raises(ValueError, match="not ready"):
        study1.select(folder, [("DDPG", "permuted", 0)], rehearsal=True)


def test_real_study_refuses_surrogate_inputs(world, tmp_path):
    with pytest.raises(ValueError, match="rehearsal folder"):
        study1.discover(world["one"], rehearsal=False)
    run = next((world["one"] / "runs").iterdir())
    assert study1.inspect_run(run, rehearsal=False) == ("incompatible", "surrogate run in a real study")
    p = protocol.default()
    protocol.write(tmp_path / "protocol.json", p)
    for k, v in (("primary_algorithm", "DDPG"), ("primary_mode", "permuted")):
        protocol.approve(tmp_path, k, "test", v)
    with pytest.raises(ValueError):
        experiment.calibrate(tmp_path, world["one"], world["snapshot"])
    assert not (tmp_path / "calibration.json").exists()


def test_final_test_data_are_refused(world, ctx, tmp_path):
    raw = read_snapshot(world["snapshot"])
    pd.concat([raw, raw.iloc[[-1]].set_axis([pd.Timestamp("2024-01-02")])]).to_csv(tmp_path / "leak.csv")
    with pytest.raises(HeldOutDataError):
        study1.load_data(next(iter(ctx.members.values())), tmp_path / "leak.csv")
    assert ctx.data.X_test is None and ctx.data.test_env is None


# -- protocol, calibration, freezing ---------------------------------------------------------------------------------------
def test_calibration_uses_training_data_only(world, ctx, name):
    c = protocol.read(world["two"] / "calibration.json")["thresholds"][name]
    assert c["last"] < "2022-01-01"
    n = ctx.nominal(name, "train")
    assert c["high_disagreement"] == pytest.approx(np.quantile(n.disagreement, .75))
    assert c["matched_step"] == pytest.approx(1 - .75 * np.mean(n.disagreement > c["high_disagreement"]))
    assert ctx.prices("train").index.max() < pd.Timestamp("2022-01-01")


def test_random_days_use_training_frequency_and_fixed_seeds(world, ctx, name):
    share = protocol.read(world["two"] / "calibration.json")["thresholds"][name]["training_share_high_disagreement"]
    for i in range(2):
        log = pd.read_csv(world["two"] / "results" / name / f"random_days_{i:03d}" / "decisions.csv")
        flags = np.random.default_rng(protocol.RANDOM_DAYS_SEED + i).random(len(log)) < share    # needs no validation data
        assert ((log.reason == "random_day") == flags)[1:].all()
        assert abs(flags.mean() - share) < .1
    others = [e for e in ctx.ensembles if e != name]
    assert not any(list((world["two"] / "results" / e).glob("random_days*")) for e in others)    # primary ensemble only
    assert (world["two"] / "results" / name / "retrospective_000").exists()


def test_proposed_settings_are_not_approved():
    s = protocol.default()["settings"]
    assert {v["status"] for v in s.values()} == {"provisional"}
    want = dict(primary_algorithm="DDPG", primary_mode="permuted", disagreement_quantile=.75, risk_quantile=.75, adjustment_step=.25,
                risk_window=63, random_days_draws=20, retrospective_permutations=0, vivek_overlay="off")
    assert {k: s[k]["value"] for k in want} == want


def test_vivek_overlay_is_external_and_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(overlay, "PATH", tmp_path / "missing.py")
    with pytest.raises(ValueError, match="not present"):
        overlay.rule(.18)
    (tmp_path / "missing.py").write_text("x = 1")
    with pytest.raises(ValueError, match="differs"):
        overlay.rule(.18)


@pytest.mark.skipif(not overlay.PATH.exists(), reason="Vivek's file is optional and not part of this package")
def test_vivek_overlay_runs_unmodified(ctx, name):
    ep, log = ctx.simulate(name, "validation", overlay.rule(.18), params())
    assert log.reason[1:].str.startswith("vivek_").all() and log.reason.nunique() > 2
    ours = ctx.nominal(name, "validation")
    same = (log.reason == "vivek_unchanged") & (log.funding_cut < 1e-6)
    assert np.allclose(ep.proposed[same.to_numpy()], ours.mean[same], atol=1e-6)            # low-risk targets pass through


def test_protocol_gates(tmp_path):
    protocol.write(tmp_path / "protocol.json", protocol.default())
    with pytest.raises(ValueError, match="not approved yet"):
        experiment.freeze(tmp_path, "test")
    with pytest.raises(ValueError, match="not frozen"):
        experiment.validate(tmp_path, tmp_path, tmp_path)
    for bad in (dict(name="risk_window", value=6.5), dict(name="adjustment_step", value=2), dict(name="primary_mode", value="joint"),
                dict(name="nonsense", value=1), dict(name="primary_algorithm", value="PPO")):
        with pytest.raises(ValueError):
            protocol.approve(tmp_path, by="test", **bad)
    for k in protocol.default()["settings"]:
        p = protocol.approve(tmp_path, k, "test", {"primary_algorithm": "SAC", "primary_mode": "real"}.get(k))
    assert protocol.open_settings(p) == []
    with pytest.raises(ValueError, match="calibrate first"):
        experiment.freeze(tmp_path, "test")


def test_frozen_protocol_cannot_change(world, tmp_path):
    two = tmp_path / "two"
    shutil.copytree(world["two"], two)
    with pytest.raises(ValueError, match="frozen"):
        protocol.approve(two, "adjustment_step", "test", .5)
    f = protocol.read(two / "frozen.json")
    f["thresholds"][next(iter(f["thresholds"]))]["high_risk"] = .01
    protocol.write(two / "frozen.json", f)
    with pytest.raises(ValueError, match="edited"):
        experiment.load_frozen(two)


def test_validation_is_repeatable_and_resumable(world, name, tmp_path):
    two = tmp_path / "two"
    shutil.copytree(world["two"], two)
    folder = two / "results" / name / "disagreement_risk"
    kept = (two / "results" / name / "ensemble" / "summary.json").stat().st_mtime_ns
    old = {f: (folder / f).read_bytes() for f in ("steps.csv", "decisions.csv", "executed_weights.csv")}
    (folder / "summary.json").unlink()                                                     # as if interrupted here
    experiment.validate(two, world["one"], world["snapshot"])
    assert {f: (folder / f).read_bytes() for f in old} == old
    assert (two / "results" / name / "ensemble" / "summary.json").stat().st_mtime_ns == kept


# -- analysis ---------------------------------------------------------------------------------------------------------------------
def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    a = rng.normal(.001, .01, 400)
    r = analysis.paired_bootstrap(a, a, 21, 300)
    assert r["sharpe_difference"] == r["sharpe_ci_low"] == r["sharpe_ci_high"] == r["growth_ci_low"] == 0
    r = analysis.paired_bootstrap(a + .002, a, 21, 300)
    assert r["sharpe_ci_low"] > 0 and r["growth_difference"] > 0 and r["sharpe_difference"] == pytest.approx(.002 / a.std(ddof=1) * np.sqrt(252))
    b = rng.normal(0, .01, (3, 400))
    r = analysis.paired_bootstrap(a, b, 21, 300)                                            # mean of separate Sharpe ratios
    assert r["sharpe_difference"] == pytest.approx(analysis.sharpe(a) - np.mean([analysis.sharpe(x) for x in b]))
    with pytest.raises(ValueError):
        analysis.paired_bootstrap(a, a[1:], 21, 300)


def test_verdicts():
    rows = lambda h, lo, hi, s: dict(higher=h, ci_above_zero=lo, ci_below_zero=hi, supporting=s)
    v = lambda days, *x: analysis.verdict(days, 20, rows(*x)).split(":")[0]
    assert v(5, True, True, False, True) == v(5, False, False, True, False) == "inconclusive"     # too little activity comes first
    assert v(50, True, True, False, True) == "supported"
    assert v(50, True, False, False, True) == "suggestive"
    assert v(50, True, True, False, False) == "mixed"
    assert v(50, False, False, False, True) == "not supported"
    assert v(50, False, False, True, True) == "contradicted"


def near_zero_volatility(annual, n=444):
    """Daily returns with a positive mean and exactly this annualised volatility."""
    x = np.tile([1., -1.], n // 2)
    return 1e-4 + x / x.std(ddof=1) * annual / np.sqrt(252)


def test_sharpe_uses_study1_minimum_volatility():
    """Regression: the bootstrap once divided by any volatility, so a cash-like series gave a huge Sharpe ratio
    where Study 1 reports it as undefined."""
    for annual, defined in ((0, False), (5e-4, False), (9.99e-4, False), (1.01e-3, True), (.2, True)):
        r = near_zero_volatility(annual)
        theirs = metrics.performance(np.r_[1, np.cumprod(1 + r)])["sharpe"]
        assert np.isfinite(theirs) == defined
        assert analysis.sharpe(r) == pytest.approx(theirs, rel=1e-6, nan_ok=True)
    ok, flat = np.random.default_rng(0).normal(.001, .01, 444), near_zero_volatility(5e-4)
    assert np.isnan(analysis.sharpe(np.stack([ok, flat, np.where(np.arange(444) == 3, np.nan, ok)]))).tolist() == [False, True, True]
    for a, b in ((flat, ok), (ok, flat), (ok, [ok, flat])):                                 # also inside a mean of controls
        d = analysis.paired_bootstrap(a, b, 21, 200)
        assert np.isnan([d["sharpe_difference"], d["sharpe_ci_low"], d["sharpe_ci_high"]]).all() and d["undefined_draws"] == 200
        assert np.isfinite([d["growth_difference"], d["growth_ci_low"], d["growth_ci_high"]]).all()
    # defined over the whole period but undefined in some resampled draws: the point stays, the interval does not
    d = analysis.paired_bootstrap(np.r_[np.zeros(420), ok[:24]], ok, 21, 500)
    assert np.isfinite(d["sharpe_difference"]) and 0 < d["undefined_draws"] < 500 and np.isnan(d["sharpe_ci_low"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_undefined_metrics_are_inconclusive_not_negative(bad):
    v = protocol.values(protocol.default())
    base = dict(ensemble="homogeneous_DDPG_permuted", active_days=50, sharpe_difference=.2, sharpe_ci_low=.05, sharpe_ci_high=.4,
                growth_difference=.01, growth_ci_low=0., growth_ci_high=.02, drawdown_difference=.01, cost_difference=0., turnover_difference=0.)

    def run(risk=None, less=None):
        rows = [dict(base, contrast="risk awareness") | (risk or {}), dict(base, contrast="full method vs trading less") | (less or {})]
        c = analysis.criteria(dict(contrasts=pd.DataFrame(rows)), v)
        return c.criterion.iloc[-1], c.met.tolist()
    assert run()[0] == "supported"
    for key in ("sharpe_difference", "sharpe_ci_low", "sharpe_ci_high"):
        assert run({key: bad})[0] == "inconclusive: the primary Sharpe comparison is undefined"
    assert run({"sharpe_difference": bad, "drawdown_difference": -.1})[0].startswith("inconclusive")
    assert "undefined" in run({"sharpe_difference": bad})[1]
    assert run(less={"sharpe_difference": bad})[0] == "inconclusive: a supporting criterion is undefined"
    # real evidence is still reported when only a supporting number is undefined
    assert run({"drawdown_difference": -.1}, {"sharpe_difference": bad})[0].startswith("mixed")
    assert run({"sharpe_difference": -.2, "sharpe_ci_low": -.4, "sharpe_ci_high": -.1}, {"sharpe_difference": bad})[0].startswith("contradicted")


def ctx_ensembles(world):
    return protocol.read(world["two"] / "frozen.json")["inputs"]["ensembles"]


def test_tables(world, name):
    t = analysis.tables(world["two"])
    c = t["conditions"].set_index(["ensemble", "condition"])
    members = protocol.read(world["two"] / "frozen.json")["inputs"]["ensembles"][name]
    s = t["individuals"].set_index("member").loc[members]
    assert c.loc[(name, "individual_mean"), "sharpe"] == pytest.approx(s["sharpe"].mean())
    assert c.loc[(name, "individual_funded_mean"), "sharpe"] == pytest.approx(s["sharpe_funded"].mean())
    k = t["contrasts"].query("ensemble == @name").set_index("contrast")
    full = k.loc["disagreement awareness"].sharpe_difference + k.loc["risk awareness"].sharpe_difference
    assert k.loc["full method"].sharpe_difference == pytest.approx(full)
    other = k.loc["risk awareness alone"].sharpe_difference + k.loc["disagreement given risk"].sharpe_difference
    assert k.loc["full method"].sharpe_difference == pytest.approx(other)                   # both routes from 2 to 4 agree
    assert k.loc["ensembling"].sharpe_difference == pytest.approx(c.loc[(name, "ensemble"), "sharpe"] - s["sharpe_funded"].mean())
    informative = k.loc[["risk awareness", "disagreement given risk"]]
    assert ((informative.active_days >= 20) == (informative.reading == "informative")).all()
    assert set(t["reasons"].query("ensemble == @name").groupby("condition").days.sum()) == {444}     # every day but the entry
    assert t["criteria"].role.iloc[-1] == "VERDICT" and len(t["activity"]) == 4 * len(ctx_ensembles(world))
