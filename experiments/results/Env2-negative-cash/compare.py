"""Fixed-action execution audit. Run from the repository root, no training."""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from tradingenv.broker.trade import Trade

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.Env2 import Enviroment

TOL = 1e-7  # absolute cash units


def resize(trades, broker):
    # The broker builds the list before filling it. Project the sales using
    # exactly its cash debit order and check against live cash before buying.
    sells = [t for t in trades if t.quantity < 0]
    buys = [t for t in trades if t.quantity > 0]
    available = broker.holdings_quantity[broker.base_currency]
    for t in sells:
        available -= t.cost_of_commissions
        available -= t.cost_of_cash
    cost = sum(float(t.cost_of_cash) + float(t.cost_of_commissions) for t in buys)
    assert broker.fees.fixed == 0 and available >= -TOL
    factor = 1.
    if cost > available and cost:
        factor = float(available) / cost if available > TOL else 0.
    funded = [Trade(t.time, t.contract, float(t.quantity) * factor, t.bid_price,
                    t.ask_price, broker.fees) for t in buys] if factor else []
    assert sum(t.cost_of_cash + t.cost_of_commissions for t in funded) <= available + TOL
    return sells + funded, factor, available


def run(x, y, sequence, capped):
    market = Enviroment(fractions=[.6, .2, .2], margin=.02 if capped else 0.,
                        spread=.01, fee=.0002, fixed=0., markup=.005, steps_delay=1)
    env = market._make_env(x, y)
    env.reset()
    b = env.broker
    assets, cash = env.action_space.contracts, b.base_currency
    assert all(c.margin_requirement == 0 and c.cash_requirement == c.multiplier == 1 for c in assets)
    rebalance, transact = b.rebalance, b.transact
    balances = []
    delayed = np.zeros(len(assets))
    expected_cash = None

    def fill(t):
        nonlocal expected_cash
        if t.quantity > 0 and expected_cash is not None:
            assert abs(b.holdings_quantity[cash] - expected_cash) <= TOL
            expected_cash = None
        transact(t)
        balances.append(float(b.holdings_quantity[cash]))
        assert balances[-1] >= -TOL

    def execute(request):
        np.testing.assert_array_equal([request.allocation.get(c, 0.) for c in assets], delayed)
        if not capped:
            for c in request.allocation:
                request.allocation[c] = float(request.allocation[c]) * .999
        make = request.make_trades

        def plan(broker):
            nonlocal expected_cash
            assert broker.holdings_quantity[cash] >= -TOL
            trades = make(broker)  # native threshold applies once, before sizing
            if capped:
                trades, request.factor, expected_cash = resize(trades, broker)
            else:
                request.factor = 1.
                trades.sort(key=lambda t: t.quantity > 0)
            return trades

        request.make_trades = plan
        rebalance(request)

    # Instrument this isolated broker only.
    b.rebalance, b.transact = execute, fill
    rows = []
    for step, action in enumerate(sequence, 1):
        _, _, done, info = env.step(action.copy())
        assert not done
        req = info["_rebalancing"]
        pre, post = req.context_pre, req.context_post
        assert all(t.quantity <= 0 or u.quantity > 0 for t, u in zip(req.trades, req.trades[1:]))
        after = np.array([post.weights.get(c, 0.) for c in assets])
        target = delayed.astype(float)
        error = (np.abs(after - target).sum() + abs(post.weights[cash] - (1 - target.sum()))) / 2
        w = b.holdings_weights()
        gross = sum(abs(w.get(c, 0.)) for c in assets)
        assert gross <= 1 + 1e-12 and post.nr_contracts[cash] >= -TOL
        assert b.holdings_quantity[cash] >= -TOL
        assert not req.profit_on_idle_cash or abs(req.profit_on_idle_cash) < TOL
        rows.append(dict(step=step, trades=len(req.trades), factor=req.factor,
                         end_gross=gross, post_gross=np.abs(after).sum(), error=error,
                         turnover=sum(abs(t.notional) for t in req.trades) / pre.nlv,
                         commission=sum(t.cost_of_commissions for t in req.trades),
                         spread=sum(t.cost_of_spread for t in req.trades),
                         execution_loss=pre.nlv - post.nlv,
                         value=b.net_liquidation_value(), cash=b.holdings_quantity[cash]))
        delayed = action
    assert rows[0]["trades"] == 0 and rows[1]["trades"] > 0
    frame = pd.DataFrame(rows)
    assert np.isfinite(frame.to_numpy()).all() and len(balances) == frame.trades.sum()
    return dict(peak=frame.end_gross.max(), post=frame.post_gross.max(),
                min_fill_cash=min(balances), negative_beyond_tolerance=sum(v < -TOL for v in balances),
                min_end_cash=frame.cash.min(), trades=len(balances),
                scaled_steps=int((frame.factor < 1).sum()), turnover=frame.turnover.sum(),
                fees=frame.commission.sum(), spread=frame.spread.sum(),
                execution_loss=frame.execution_loss.sum(),
                mean_error=frame.error.iloc[1:].mean(), final_nlv=rows[-1]["value"])


if __name__ == "__main__":
    assert version("tradingenv") == "0.1.3"
    raw = pd.read_csv(HERE / "generated.csv", header=[0, 1], index_col=0, parse_dates=[0])
    m = Enviroment(fractions=[.6, .2, .2]).prepare_data(raw=raw)
    previous = [json.loads(line) for line in (HERE / "original/output.txt").read_text().splitlines()
                if line.startswith("{")]
    for name, data in json.loads((HERE / "actions.json").read_text()).items():
        sequence = np.array(data["values"], dtype=data["dtype"])
        assert sequence.shape == (64, 10)
        sequence.setflags(write=False)
        for rule in ("reserve", "threshold"):
            result = run(m.X_splits[0], m.Y_splits[0], sequence, rule == "threshold")
            if rule == "reserve":
                old = next(r for r in previous if r["policy"] == name and r["case"] == "proposed")
                for key in ("peak", "post", "min_fill_cash", "trades", "fees", "final_nlv"):
                    np.testing.assert_allclose(result[key], old[key], rtol=1e-12, atol=TOL)
            print(json.dumps(dict(policy=name, rule=rule, **result), allow_nan=False))
