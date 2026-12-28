"""Read-only CM52074 development diagnostics. Python 3.12+, no extra packages."""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
EXP = RESULTS / "EXP-009B"
SAMPLE = RESULTS / "Env2-negative-cash/generated.csv"
FIELDS = ("Open", "High", "Low", "Close", "Volume")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranks(values):
    # Average ranks for ties, centred by correlation() later.
    return [sum(y < x for y in values) + .5 * (sum(y == x for y in values) - 1)
            for x in values]


def signal(prices, start, end, window=20):
    # At t: trailing return. Allow one close before the following holding interval.
    scores = []
    skipped = 0
    for t in range(max(start, window), end - 2):
        a = ranks([x/y-1 for x, y in zip(prices[t], prices[t-window], strict=True)])
        b = ranks([x/y-1 for x, y in zip(prices[t+2], prices[t+1], strict=True)])
        if len(set(a)) < 2 or len(set(b)) < 2:
            skipped += 1
            continue
        scores.append(stats.correlation(a, b))
    return dict(days=len(scores), constant_days=skipped,
                mean_rank_correlation=stats.mean(scores) if scores else None)


def audit(path, boundary=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        pairs = list(zip(next(reader)[1:], next(reader)[1:], strict=True))
        check(len(set(pairs)) == len(pairs), "Duplicate field/ticker")
        assets = [s for k, s in pairs if k == "Close" and s != "^IRX"]
        check(len(assets) == 10 and ("Close", "^IRX") in pairs, "Need ten assets and ^IRX")
        check(all((k,s) in pairs for s in assets for k in FIELDS), "Incomplete OHLCV")
        days, prices = [], []
        for row in reader:
            if row and row[0] == "Date" and not any(row[1:]) and not days:
                continue
            check(len(row) == len(pairs)+1, "Wrong CSV row width")
            d = date.fromisoformat(row[0][:10])
            check(not days or d > days[-1], "Duplicate or out-of-order date")
            days.append(d)
            raw = dict(zip(pairs, row[1:], strict=True))
            for s in assets:
                o,h,l,c,v = (float(raw[k,s]) for k in FIELDS)
                check(all(map(math.isfinite, (o,h,l,c,v))) and
                      0 < l <= min(o,c) <= max(o,c) <= h and v > 0,
                      f"Inspect OHLCV on {d} for {s}. No repairs performed.")
            prices.append([float(raw["Close",s]) for s in assets])
    split = days.index(boundary)+1 if boundary else round(.6*len(days))
    end = len(days) if boundary else round(.8*len(days))
    check(split >= 23 and end-split >= 3, "Insufficient split lengths")
    info = dict(assets=assets, feature_and_price_order_match=assets == sorted(assets),
                train_rows=split, validation_rows=end-split, train_last=str(days[split-1]),
                validation_first=str(days[split]), validation_last=str(days[end-1]),
                train=signal(prices,0,split), validation=signal(prices,split,end))
    return info


def metrics(row):
    m,e,w,c = (float(row[k]) for k in ("market_log","execution_log","log_wealth","cumulative"))
    check(all(map(math.isfinite,(m,e,w,c))) and math.isclose(m+e,w,abs_tol=1e-9)
          and math.isclose(math.expm1(w),c,abs_tol=1e-9), "Inconsistent logged returns")
    return m,e


def compare(agent, baseline):
    market, cost = (x-y for x,y in zip(agent,baseline,strict=True))
    # Apply the same multiplier to BOTH recorded execution terms.
    root = -market/cost if abs(cost)>1e-12 else None
    return dict(market_gap=market, execution_gap=cost, observed_gap=market+cost,
                half_cost_gap=market+.5*cost,
                tie_multiplier=root if root is not None and 0 <= root <= 1 else None)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["period"]=="validation"]


def analyse(evaluations, benchmarks):
    reference = {}
    for r in benchmarks:
        k = r["policy"]
        if k in ("equal-rebalance","buy-hold"):
            check(k not in reference and int(r["steps"])==489, "Benchmark mismatch")
            reference[k] = metrics(r)
    check(len(reference)==2,"Missing benchmark")
    records, seen = [], set()
    for r in evaluations:
        algo, seed, step = r["algorithm"], int(r["seed"]), int(r["step"])
        key = algo,seed,step
        check(key not in seen and int(r["steps"])==489, "Duplicate or incompatible evaluation")
        seen.add(key)
        agent = metrics(r)
        for name, base in reference.items():
            records.append(dict(algorithm=algo,seed=seed,step=step,baseline=name,
                                **compare(agent,base)))
    names = sorted({a for a,s,t in seen})
    steps = {t for a,s,t in seen}
    check(set(names)=={"DDPG","TD3-logit","SAC","SAC-stochastic"} and
          len(steps)==12 and min(steps)==0 and max(steps)==20000 and
          seen=={(a,s,t) for a in names for s in range(3) for t in steps},
          "Unexpected EXP-009B grid. Check your revision.")
    summary = {}
    for base in reference:
        summary[base] = {}
        for a in names:
            group = [r for r in records if r["algorithm"]==a and r["step"]==20000
                     and r["baseline"]==base]
            summary[base][a] = {k:sum(r[k]>0 for r in group)
                                for k in ("market_gap","half_cost_gap","observed_gap")}
    return records, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev-only",type=Path,help="Approved train + validation CSV only, never full data")
    p.add_argument("--train-last",type=date.fromisoformat)
    p.add_argument("--validation-last",type=date.fromisoformat)
    args = p.parse_args()
    if any(vars(args).values()) and not all(vars(args).values()):
        p.error("Supply the development file and both final dates together")
    ev, bm = EXP/"evaluations.csv", EXP/"benchmarks.csv"
    files = [ev,bm,SAMPLE,Path(__file__)]
    rows, summary = analyse(load(ev), load(bm))
    report = dict(python=sys.version.split()[0],validation_runs=len(rows)//2,
                  wins_out_of_three_at_20000=summary,synthetic_only=audit(SAMPLE))
    if args.dev_only:
        # Verify the last date before processing values. Input must already exclude holdout.
        with args.dev_only.open(encoding="utf-8-sig", newline="") as f:
            last = None
            for row in csv.reader(f):
                if row:
                    last = row[0][:10]
        check(last==str(args.validation_last),"Unexpected final date. Check development export.")
        report["development"] = audit(args.dev_only,args.train_last)
        report["development_sha256"] = digest(args.dev_only)
    report["hashes"] = {x.name:digest(x) for x in files}
    out = Path(tempfile.mkdtemp(prefix="area1-",dir=ROOT.parent))
    with (out/"gaps.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(report,indent=2,allow_nan=False)
    (out/"summary.json").write_text(result,encoding="utf-8")
    print(result)
    print("Saved outside the repository:",out)


if __name__=="__main__":
    main()
