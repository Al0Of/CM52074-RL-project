"""Offline execution gates for the provisional financial pilot."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tradingenv")
pytest.importorskip("yfinance")
from experiments.execution import account, install
from experiments.env2_adapter import verify_buy_and_hold
from scripts.Env2 import Enviroment

ROOT = Path(__file__).resolve().parents[1] / "experiments/results/Env2-negative-cash"


def replay(actions, reserve=False, shock=False, hold=False):
    raw = pd.read_csv(ROOT / "generated.csv", header=[0, 1], index_col=0, parse_dates=[0])
    if shock:
        raw.loc[raw.index[21:], ("Close", "SIM00")] *= .05
        raw.loc[raw.index[22:], ("Close", "SIM01")] *= 6
    m = Enviroment(fractions=[.6, .2, .2], margin=0 if reserve else .02,
                   markup=0).prepare_data(raw=raw)
    env = m._make_env(m.X_splits[0], m.Y_splits[0])
    env.reset()
    install(env, reserve=reserve, hold=hold)
    pending = np.zeros(10)
    rows = []
    for target in actions:
        _, _, done, info = env.step(target)
        assert not done
        row = account(env, target, pending, info, hold)
        assert row["minimum_fill_cash"] >= -1e-7
        assert row["cash"] >= -1e-7 and min(row["quantities"]) >= 0
        assert sum(row["holdings"]) <= 1 + 1e-12
        rows.append(row)
        pending = target
    assert rows[0]["trades"] == 0 and rows[1]["trades"] > 0
    return rows


@pytest.mark.parametrize("case", [json.loads(s) for s in (ROOT / "comparison.jsonl").read_text().splitlines()])
def test_frozen_execution(case):
    data = json.loads((ROOT / "actions.json").read_text())[case["policy"]]
    rows = replay(np.array(data["values"], dtype=data["dtype"]), case["rule"] == "reserve")
    assert sum(r["trades"] for r in rows) == case["trades"]
    assert rows[-1]["value"] == pytest.approx(case["final_nlv"], abs=1e-5)
    for key, ref in [("commissions", "fees"), ("spread", "spread"),
                     ("turnover", "turnover"), ("execution_loss", "execution_loss")]:
        assert sum(r[key] for r in rows) == pytest.approx(case[ref], abs=1e-5)


def test_replacements_and_no_trade():
    a, b = np.eye(10)[:2]
    rows = replay([a, b] * 15, shock=True)
    assert rows[2]["quantities"][0] == 0 and rows[2]["quantities"][1] > 0
    assert any(r["buy_factor"] < 1 for r in rows)
    held = replay([np.full(10, .1)] + [np.zeros(10)] * 29, hold=True, shock=True)
    verify_buy_and_hold(held)
    assert held[1]["holdings"] != held[-1]["holdings"]


def test_concentrated_float32_sales_and_broker_rounding():
    # The broker discards holdings under 1e-7 shares, including the remnant
    # of a large sale. The ledger must reconcile at the actual bid.
    a, b = np.eye(10, dtype=np.float32)[:2]
    b[0] = 1e-12
    rows = replay([a, b, a, b])
    assert 0 < rows[2]["broker_rounding"] < 1e-5
    assert rows[2]["quantities"][0] == 0
