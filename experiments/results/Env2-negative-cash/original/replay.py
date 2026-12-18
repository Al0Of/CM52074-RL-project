"""Read-only offline comparison. Run from the project root with the accepted ZIP in its parent."""
import hashlib, json, io, zipfile
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from experiments.checkpoints import Policy
from experiments.env2_adapter import bind_policy
from scripts.Env2 import Enviroment

torch.set_num_threads(1)
assert version("tradingenv") == "0.1.3"
archive = Path("../Env2-smoke-e110ac5.zip")
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "a383bb24edcfc945af22e0484796053e9e71b488f4717f17a7a8784dfff84365"
with zipfile.ZipFile(archive) as z:
    raw = pd.read_csv(io.BytesIO(z.read("smoke/generated.csv")), header=[0,1], index_col=0, parse_dates=[0])
    logs = [json.loads(x) for x in z.read("smoke/train/steps.jsonl").splitlines()]
    policy = Policy(io.BytesIO(z.read("smoke/train/actor.pt")), untrained=True)
    for line in z.read("smoke/SHA256SUMS.txt").decode().splitlines():
        h,p = line.split("  ")
        assert hashlib.sha256(z.read(p)).hexdigest() == h
m = Enviroment(fractions=[.6,.2,.2]).prepare_data(raw=raw)
x,y = m.X_splits[0],m.Y_splits[0]
actions = np.array([r["target"] for r in logs],dtype=np.float32)
assert actions.shape==(64,10)
assert np.array_equal(actions,np.array([r["target"] for r in logs]))
def replay(name, seq, case, fee, spread, threshold, markup, reserve=0., sells_first=False):
    # All interventions are confined to a new local broker instance.
    market = Enviroment(fractions=[.6,.2,.2], fee=fee, spread=spread, margin=threshold, markup=markup)
    env = market._make_env(x,y)
    env.reset()
    b = env.broker
    cash = b.base_currency
    assets = env.action_space.contracts
    assert all(c.margin_requirement==0 and c.cash_requirement==c.multiplier==1 for c in assets)
    original = b.rebalance
    transact = b.transact
    fills = []
    def trace(t):
        transact(t)
        fills.append(float(b.holdings_quantity[cash]))
    b.transact=trace
    def execute(request):
        arrived=np.array([request.allocation.get(c,0.) for c in assets])
        np.testing.assert_array_equal(arrived, previous)
        if reserve:
            for c in request.allocation:
                request.allocation[c] = float(request.allocation[c])*(1-reserve)
        make=request.make_trades
        def inspect(broker):
            targets=request.allocation._to_nr_contracts(broker)
            trades=make(broker)
            filled={t.contract for t in trades}
            skipped=[]
            for c in assets:
                d=targets.get(c,0.)-broker.holdings_quantity.get(c,0.)
                if c not in filled and d:
                    amount=float(d*broker.exchange[c].acq_price(d))
                    assert abs(amount) < threshold*request.context_pre.nlv
                    skipped.append(amount)
            request.omitted=skipped
            if sells_first:
                trades.sort(key=lambda t:t.quantity>0)
            return trades
        request.make_trades=inspect
        original(request)
    b.rebalance=execute
    previous=np.zeros(10)
    rows=[]
    for i,a in enumerate(seq,1):
        _,_,done,info=env.step(a.copy())
        assert not done
        previous=a
        req=info["_rebalancing"]
        pre,post=req.context_pre,req.context_post
        balance=float(b.holdings_quantity[cash])
        commissions=sum(float(t.cost_of_commissions) for t in req.trades)
        assert np.isclose(balance,pre.nr_contracts[cash]-commissions-sum(t.cost_of_cash for t in req.trades),atol=.25,rtol=0)
        w=b.holdings_weights()
        lev=sum(abs(float(w.get(c,0))) for c in assets)
        postlev=sum(abs(float(post.weights.get(c,0))) for c in assets)
        assert abs(lev+float(w[cash])-1.)<1e-6
        rows.append(dict(step=i,cash=balance,leverage=lev,post=postlev,nlv=float(b.net_liquidation_value()),
            trades=len(req.trades),fees=commissions,interest=float(req.profit_on_idle_cash),
            missed_sales=-sum(v for v in req.omitted if v<0),missed_buys=sum(v for v in req.omitted if v>0),
            cash_if_all_before_fees=balance+commissions-sum(req.omitted)))
    if case=="current" and name=="recorded":
        np.testing.assert_array_equal([v["nlv"] for v in rows],[r["value"] for r in logs])
        np.testing.assert_array_equal([v["trades"] for v in rows],[r["trades"] for r in logs])
        print("REPRODUCED",json.dumps(rows[52]))
    peak=max(rows,key=lambda v:v["leverage"])
    summary=dict(policy=name,case=case,peak=peak["leverage"],step=peak["step"],post=max(v["post"] for v in rows),
        negative=sum(v["cash"]<0 for v in rows),min_cash=min(v["cash"] for v in rows),
        min_fill_cash=min(fills),interest=sum(v["interest"] for v in rows),fees=sum(v["fees"] for v in rows),
        trades=sum(v["trades"] for v in rows),final_nlv=rows[-1]["nlv"])
    print(json.dumps(summary,allow_nan=False))
    if sells_first:
        assert min(fills)>=0 and summary["negative"]==0 and summary["peak"]<=1 and summary["post"]<=1
    return rows

current=(.0002,.01,.02,.005)
proposed=(.0002,.01,0,.005,.001,True)
for case,params in [
    ("free",(0,0,0,0)),("commission",(.0002,0,0,0)),("spread",(0,.01,0,0)),
    ("threshold",(0,0,.02,0)),("current",current),("current_1pct",(*current,.01)),
    ("no_threshold",(.0002,.01,0,.005)),("buffer_only_order",proposed[:-1]),("proposed",proposed)]:
    replay("recorded",actions,case,*params)

# Freeze three additional sequences. Env2's observations are exogenous market windows.
probe=m._make_env(x,y)
act=bind_policy(policy,m,selected=(0,probe))
obs=probe.reset()
untrained=[]
prev=np.zeros(10,dtype=np.float32)
for _ in range(64):
    prev=act(prev,obs)
    untrained.append(prev)
    obs,_,_,_=probe.step(prev)
for label,seq in [("equal_rebalance",np.full((64,10),.1)),
                  ("random_0",np.random.default_rng(0).dirichlet(np.ones(10),64)),
                  ("untrained_0",untrained)]:
    replay(label,seq,"current",*current)
    replay(label,seq,"proposed",*proposed)
