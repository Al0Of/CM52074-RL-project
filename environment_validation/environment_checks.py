"""Run from the repository root. Only the supplied synthetic prices enter Env2."""

import csv
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from scripts.Env2 import Enviroment
from experiments.execution import install, account
from experiments.env2_adapter import preprocessing

raw = (
    pd.read_csv(
        ROOT / "experiments/results/Env2-negative-cash/generated.csv",
        header=[0, 1],
        index_col=0,
        parse_dates=[0],
    )
    .iloc[:160]
    .copy()
)
assets = [s for s in raw.Close if s != "^IRX"]
CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def run(out):
    reports = []
    for fn in CASES:
        try:
            result = fn(out) if fn is repeated_path else fn()
            row = dict(check=fn.__name__, status="PASS", result=result)
        except Exception:
            row = dict(check=fn.__name__, status="FAIL", error=traceback.format_exc())
        reports.append(row)
        print(fn.__name__, row["status"])
    (out / "checks.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    if any(r["status"] == "FAIL" for r in reports):
        raise RuntimeError("One or more diagnostics failed. See checks.json.")
    return reports


def prepare(data, coverage=0.0):
    return Enviroment(
        fractions=[0.75, 0.25], coverage_threshold=coverage, markup=0.0, margin=0.02
    ).prepare_data(raw=data)


def same_training(a, b):
    for x, y in [
        (a.mean, b.mean),
        (a.std, b.std),
        (a.X_splits[0], b.X_splits[0]),
        (a.Y_splits[0], b.Y_splits[0]),
    ]:
        np.testing.assert_array_equal(x.to_numpy(), y.to_numpy())
        assert x.index.equals(y.index)
        if hasattr(x, "columns"):
            assert x.columns.equals(y.columns)


@case
def independent_normalisation():
    m = prepare(raw)
    assert list(m.X_splits[0].index) == list(raw.index[:120])
    assert list(m.X_splits[1].index) == list(raw.index[120:])
    errors = {}
    for field in m.features:
        v = raw[field][assets].to_numpy(dtype=float)
        z = (
            np.log(v)
            if field == "Volume"
            else np.vstack([np.zeros(len(assets)), v[1:] / v[:-1] - 1])
        )
        avg, sd = z[:120].mean(), z[:120].std(ddof=1)
        expected = (z - avg) / (sd + 1e-8)
        actual = pd.concat(m.X_splits)[[(s, field) for s in assets]].to_numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        errors[field] = float(abs(actual - expected).max())
    return errors


@case
def future_shocks():
    m = prepare(raw)
    results = {}
    for name, fields in [
        ("prices", ["Open", "Close", "Low", "High"]),
        ("volume", ["Volume"]),
    ]:
        altered = raw.copy()
        for field in fields:
            altered.loc[raw.index[130] :, (field, assets[0])] *= 8.0
        b = prepare(altered)
        same_training(m, b)
        diff = abs(m.X_splits[1] - b.X_splits[1]).to_numpy()
        assert diff[:10].max() == 0 and diff[10:].max() > 0
        results[name] = dict(
            training_max_delta=0,
            earlier_validation_max_delta=0,
            shocked_max_delta=float(diff.max()),
        )
    return results


@case
def missing_future_and_selection():
    changed = raw.copy()
    changed.loc[raw.index[120] :, pd.IndexSlice[:, assets[0]]] = np.nan
    fixed = prepare(changed)
    same_training(prepare(raw), fixed)
    assert (fixed.Y_splits[1][assets[0]] == raw.Close[assets[0]].iloc[119]).all()
    before, after = prepare(raw, 0.95), prepare(changed, 0.95)
    dropped = sorted(set(before.tickers) - set(after.tickers))
    return dict(
        fixed_training_identical=True,
        carried_forward_rows=40,
        default_coverage_removed=dropped,
        warning="Inspect selection dependence and stale prices. Synthetic stress only.",
    )


@case
def reordered_input():
    shuffled = raw.iloc[:, ::-1]
    m = prepare(shuffled)
    x, y = m.X_splits[0], m.Y_splits[0]
    env = m._make_env(x, y)
    try:
        preprocessing(m, selected=(0, env))
    except ValueError as exc:
        if "order mismatch" not in str(exc):
            raise
        return dict(adapter_rejected=True, reason=str(exc))
    assert [a for a, f in x.columns if f == "Close"] == list(y.columns)
    return dict(aligned=True)


def replay(data, weight, steps=32):
    m = prepare(data)
    env = m._make_env(m.X_splits[0], m.Y_splits[0])
    preprocessing(m, selected=(0, env))
    env.reset()
    install(env, hold=True)
    pending = np.zeros(10)
    rows = []
    for step in range(steps):
        target = np.full(10, weight, dtype=float)
        # Constant prices deliberately exercise the raw zero-variance reward.
        with np.errstate(divide="ignore", invalid="ignore"):
            _, reward, done, info = env.step(target)
        assert not done
        r = account(env, target, pending, info, hold=True)
        rows.append(
            {
                key: r[key]
                for key in (
                    "value",
                    "cash",
                    "trades",
                    "commissions",
                    "execution_loss",
                    "minimum_fill_cash",
                    "turnover",
                )
            }
        )
        rows[-1]["finite_reward"] = bool(np.isfinite(reward))
        pending = target
    return rows


@case
def cash_only():
    rows = replay(raw, 0.0)
    assert all(r["finite_reward"] for r in rows)
    assert all(r["trades"] == 0 and abs(r["value"] - 1e6) < 1e-6 for r in rows)
    return rows[-1]


@case
def flat_execution():
    flat = raw.copy()
    for field in ["Open", "Close", "High", "Low"]:
        flat.loc[:, pd.IndexSlice[field, assets]] = 100.0
    rows = replay(flat, 0.075)
    assert rows[0]["trades"] == 0 and rows[1]["trades"] == 10
    assert sum(r["trades"] for r in rows) == 10
    assert rows[1]["commissions"] > 0 and rows[1]["execution_loss"] > 0
    # Fractional entry buys $750k at the ask, immediately marked at the bid.
    loss = 750000 * (0.01 / 1.005 + 0.0002)
    assert abs(loss - rows[1]["execution_loss"]) < 1e-6
    expected = 1e6 - loss
    assert all(abs(r["value"] - expected) < 1e-6 for r in rows[1:])
    return dict(
        nonfinite_raw_rewards=sum(not r["finite_reward"] for r in rows),
        entry_loss=rows[1]["execution_loss"],
        final=rows[-1]["value"],
    )


@case
def repeated_path(out):
    rows = replay(raw, 0.075)
    assert all(r["finite_reward"] for r in rows)
    assert rows == replay(raw, 0.075)
    with (out / "replay.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return dict(identical_steps=len(rows), final=rows[-1]["value"])


@case
def financial_pipeline_guard():
    import tempfile
    from experiments.financial import prepare as pipeline

    data = pd.read_csv(
        ROOT / "experiments/results/Env2-negative-cash/generated.csv",
        header=[0, 1],
        index_col=0,
        parse_dates=[0],
    )
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "synthetic.csv"
        data.to_csv(file)
        _, _, meta = pipeline(file, "validate")
        assert meta["split"]["reserved_rows"] == 40
        assert meta["reward"]["scale"] > 0
        for field in ["Open", "Close", "High", "Low"]:
            data.loc[:, pd.IndexSlice[field, assets]] = 100.0
        data.to_csv(file)
        try:
            pipeline(file, "validate")
        except ValueError as exc:
            if str(exc) != "invalid Env2 reward scale":
                raise
            return dict(flat_rejected=True, normal_scale=meta["reward"]["scale"])
        raise AssertionError("Flat scale accepted")
