"""Individual EXP-003 broker rules for tradingenv 0.1.3 fractional shares."""
import math

import numpy as np
from tradingenv.broker.trade import Trade

from experiments.env2_adapter import broker_row

CASH_TOL = 1e-7


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def install(env, *, reserve=False, hold=False):
    """Call after each reset. Keep TradingEnv's queue, quote timing and broker accounting."""
    b = env.broker
    assets = env.action_space.contracts
    cash = b.base_currency
    require(b.fees.fixed == 0 and all(c.cash_requirement == c.multiplier == 1
            and c.margin_requirement == 0 for c in assets), "unsupported contract")
    entered = False

    def execute(req):
        nonlocal entered
        req.profit_on_idle_cash = b.accrued_interest(req.time, True)
        require(req.profit_on_idle_cash == 0, "unexpected financing")
        req.context_pre = b.context()
        req.original = np.array([req.allocation.get(c, 0.) for c in assets], dtype=float)
        # NumPy float32 scalars can downcast the entire cash ledger on a sale.
        for c in req.allocation:
            req.allocation[c] = float(req.allocation[c]) * (.999 if reserve else 1.)
        require(req.margin == (0 if reserve else .02), "unexpected threshold")
        eligible = [] if hold and entered else req.make_trades(b)
        req.trades = []
        req.minimum_cash = float(b.holdings_quantity[cash])

        def fill(t):
            b.transact(t)
            q = b.holdings_quantity
            req.minimum_cash = min(req.minimum_cash, float(q[cash]))
            require(np.isfinite(q[cash]) and q[cash] >= -CASH_TOL and q[t.contract] >= 0,
                    "unfunded or short fill")
            req.trades.append(t)

        for t in eligible:
            if t.quantity < 0:
                fill(t)
        buys = [t for t in eligible if t.quantity > 0]
        available = float(b.holdings_quantity[cash])
        cost = sum(float(t.cost_of_cash) + float(t.cost_of_commissions) for t in buys)
        factor = 1.
        if cost and cost > available:
            require(not reserve, "reserve insufficient")
            factor = available / cost if available > CASH_TOL else 0.
        req.buy_factor = factor
        if factor:
            for t in buys:
                fill(Trade(t.time, t.contract, float(t.quantity) * factor,
                           t.bid_price, t.ask_price, b.fees))
        entered |= bool(req.trades)
        req.context_post = b.context()
        b.track_record._checkpoint(req)

    b.rebalance = execute


def account(env, action, pending, info, hold=False):
    row = broker_row(env, action, info)
    req = info["_rebalancing"]
    pre, post = req.context_pre, req.context_post
    require(np.array_equal(req.original, pending), "execution delay mismatch")
    for weights in (post.weights, env.broker.holdings_weights()):
        risky = np.array([weights.get(c, 0.) for c in env.action_space.contracts])
        require(risky.min() >= 0 and risky.sum() <= 1 + 1e-12 and
                abs(sum(weights.values()) - 1) <= 1e-10, "exposure violation")
    notional = sum(abs(t.notional) for t in req.trades)
    spread = sum(abs(t.quantity) * (t.ask_price - t.bid_price) for t in req.trades)
    require(math.isclose(row["commissions"], notional * env.broker.fees.proportional,
                         abs_tol=1e-8) and math.isclose(row["spread"], spread), "trade costs")
    loss = pre.nlv - post.nlv
    buy_spread = sum(t.cost_of_spread for t in req.trades if t.quantity > 0)
    # Broker.transact clears positions below its share epsilon. Reconcile
    # their exact bid value without altering units, cash or recorded NLV.
    rounding = 0.
    for t in req.trades:
        residual = (pre.nr_contracts.get(t.contract, 0.) + t.quantity
                    - post.nr_contracts[t.contract])
        require(abs(residual) < env.broker._epsilon, "unexplained quantity change")
        rounding += residual * t.bid_price
    require(abs(loss - row["commissions"] - buy_spread - rounding) < 1e-6, "NLV reconciliation")
    row["broker_rounding"] = float(rounding)
    cash = float(env.broker.holdings_quantity[env.broker.base_currency])
    require(cash >= -CASH_TOL and abs(post.nlv - sum(post.values.values())) < 1e-6,
            "broker balance")
    error = (np.abs(np.asarray(row["executed"]) - pending).sum() +
             abs(post.weights[env.broker.base_currency] - (1 - np.sum(pending, dtype=float)))) / 2
    w = np.array(row["holdings"])
    positive = w[w > 0]
    row.update(cash=cash, minimum_fill_cash=req.minimum_cash, buy_factor=req.buy_factor,
               execution_loss=float(loss), turnover=float(notional / pre.nlv),
               allocation_error=None if hold and not np.any(pending) else float(error),
               concentration=float(w @ w), entropy=float(-positive @ np.log(positive)))
    if hold and not np.any(action):
        row["target"] = None
    return row
