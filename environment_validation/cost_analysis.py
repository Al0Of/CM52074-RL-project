"""Compare validation returns and execution costs."""

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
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
    return [
        sum(y < x for y in values) + 0.5 * (sum(y == x for y in values) - 1)
        for x in values
    ]


def signal(prices, start, end, window=20):
    # At t: trailing return. Allow one close before the following holding interval.
    scores = []
    skipped = 0
    for t in range(max(start, window), end - 2):
        a = ranks(
            [x / y - 1 for x, y in zip(prices[t], prices[t - window], strict=True)]
        )
        b = ranks(
            [x / y - 1 for x, y in zip(prices[t + 2], prices[t + 1], strict=True)]
        )
        if len(set(a)) < 2 or len(set(b)) < 2:
            skipped += 1
            continue
        scores.append(stats.correlation(a, b))
    return dict(
        days=len(scores),
        constant_days=skipped,
        mean_rank_correlation=stats.mean(scores) if scores else None,
    )


def audit(path, boundary=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        pairs = list(zip(next(reader)[1:], next(reader)[1:], strict=True))
        check(len(set(pairs)) == len(pairs), "Duplicate field/ticker")
        assets = [s for k, s in pairs if k == "Close" and s != "^IRX"]
        check(
            len(assets) == 10 and ("Close", "^IRX") in pairs, "Need ten assets and ^IRX"
        )
        check(all((k, s) in pairs for s in assets for k in FIELDS), "Incomplete OHLCV")
        days, prices = [], []
        for row in reader:
            if row and row[0] == "Date" and not any(row[1:]) and not days:
                continue
            check(len(row) == len(pairs) + 1, "Wrong CSV row width")
            d = date.fromisoformat(row[0][:10])
            check(not days or d > days[-1], "Duplicate or out-of-order date")
            days.append(d)
            raw = dict(zip(pairs, row[1:], strict=True))
            for s in assets:
                o, h, l, c, v = (float(raw[k, s]) for k in FIELDS)
                check(
                    all(map(math.isfinite, (o, h, l, c, v)))
                    and 0 < l <= min(o, c) <= max(o, c) <= h
                    and v > 0,
                    f"Inspect OHLCV on {d} for {s}. No repairs performed.",
                )
            prices.append([float(raw["Close", s]) for s in assets])
    split = days.index(boundary) + 1 if boundary else round(0.6 * len(days))
    end = len(days) if boundary else round(0.8 * len(days))
    check(split >= 23 and end - split >= 3, "Insufficient split lengths")
    info = dict(
        assets=assets,
        feature_and_price_order_match=assets == sorted(assets),
        train_rows=split,
        validation_rows=end - split,
        train_last=str(days[split - 1]),
        validation_first=str(days[split]),
        validation_last=str(days[end - 1]),
        train=signal(prices, 0, split),
        validation=signal(prices, split, end),
    )
    return info


def metrics(row):
    m, e, w, c = (
        float(row[k])
        for k in ("market_log", "execution_log", "log_wealth", "cumulative")
    )
    check(
        all(map(math.isfinite, (m, e, w, c)))
        and math.isclose(m + e, w, abs_tol=1e-9)
        and math.isclose(math.expm1(w), c, abs_tol=1e-9),
        "Inconsistent logged returns",
    )
    return m, e


def compare(agent, baseline):
    market, cost = (x - y for x, y in zip(agent, baseline, strict=True))
    # Apply the same multiplier to BOTH recorded execution terms.
    root = -market / cost if abs(cost) > 1e-12 else None
    return dict(
        market_gap=market,
        execution_gap=cost,
        observed_gap=market + cost,
        half_cost_gap=market + 0.5 * cost,
        tie_multiplier=root if root is not None and 0 <= root <= 1 else None,
    )


RETURN_FIELDS = {
    "period",
    "steps",
    "market_log",
    "execution_log",
    "log_wealth",
    "cumulative",
}
REFERENCE_STEPS = {
    0,
    1000,
    2000,
    3000,
    4000,
    5000,
    7500,
    10000,
    12500,
    15000,
    17500,
    20000,
}


def load(path):
    extra = (
        {"algorithm", "seed", "step"} if path.name == "evaluations.csv" else {"policy"}
    )
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        missing = (RETURN_FIELDS | extra) - set(headers)
        check(not missing, f"{path.name} missing columns {sorted(missing)}")
        check(len(set(headers)) == len(headers), "Duplicate headings")
        rows = []
        for r in reader:
            if r["period"] == "validation":
                check(
                    None not in r and None not in r.values(),
                    f"Malformed row {reader.line_num}",
                )
                rows.append(r)
    check(rows, f"No validation records in {path.name}")
    return rows


def analyse(evaluations, benchmarks, *, strict=True, policies=None, endpoint=None):
    """Keep seed counts explicit. Never substitute a different endpoint for one model."""
    check(evaluations and benchmarks, "Missing validation records")
    horizon = int(evaluations[0]["steps"])
    check(horizon > 0 and (not strict or horizon == 489), "Invalid validation horizon")
    if strict:
        policies = ["equal-rebalance", "buy-hold"]
    reference = {}
    for row in benchmarks:
        k = row["policy"].strip()
        if policies and k not in policies:
            continue
        check(
            k and k not in reference and int(row["steps"]) == horizon,
            "Duplicate or incompatible baseline",
        )
        reference[k] = metrics(row)
    check(
        reference and (not policies or set(policies) == set(reference)),
        "Missing benchmark",
    )
    records, seen, grid = [], set(), {}
    for r in evaluations:
        a, s, t = r["algorithm"].strip(), int(r["seed"]), int(r["step"])
        key = a, s, t
        check(
            a and t >= 0 and key not in seen and int(r["steps"]) == horizon,
            f"Duplicate, missing name or incompatible evaluation: {key}",
        )
        seen.add(key)
        grid.setdefault(a, {}).setdefault(t, set()).add(s)
        agent = metrics(r)
        for name, base in reference.items():
            records.append(
                dict(algorithm=a, seed=s, step=t, baseline=name, **compare(agent, base))
            )
    if strict:
        check(
            seen
            == {
                (a, s, t)
                for a in ["DDPG", "SAC", "SAC-stochastic", "TD3-logit"]
                for s in range(3)
                for t in REFERENCE_STEPS
            },
            "Unexpected EXP-009B grid",
        )
    common = set.intersection(*(set(points) for points in grid.values()))
    if endpoint is None and common:
        endpoint = max(common)
    if endpoint is not None:
        check(endpoint in common, "Requested step missing for one or more algorithms")
    fields = ("market_gap", "half_cost_gap", "observed_gap")
    counts = {}
    for row in records:
        key = row["algorithm"], row["step"], row["baseline"]
        group = counts.setdefault(
            key,
            dict(
                algorithm=key[0],
                step=key[1],
                baseline=key[2],
                seeds=0,
                **{f + "_wins": 0 for f in fields},
            ),
        )
        group["seeds"] += 1
        for f in fields:
            group[f + "_wins"] += int(row[f] > 0)
    all_seeds = {s for _, s, _ in seen}
    steps = {t for _, _, t in seen}
    report = dict(
        validation_runs=len(seen),
        horizon=horizon,
        common_steps=sorted(common),
        selected_step=endpoint,
        all_steps=sorted(steps),
        baselines=list(reference),
        observed_grid_complete=len(seen) == len(grid) * len(steps) * len(all_seeds),
        seeds_by_step={
            a: {str(t): sorted(ss) for t, ss in sorted(points.items())}
            for a, points in grid.items()
        },
        selected=[d for d in counts.values() if d["step"] == endpoint],
    )
    return records, report, list(counts.values())


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, results=None, policies=None, endpoint=None):
    folder = results or EXP
    ev, bm = folder / "evaluations.csv", folder / "benchmarks.csv"
    rows, report, counts = analyse(
        load(ev), load(bm), strict=results is None, policies=policies, endpoint=endpoint
    )
    report["hashes"] = {p.name: digest(p) for p in (ev, bm)}
    if results is None:
        report["synthetic"] = audit(SAMPLE)
    write_table(out / "gaps.csv", rows)
    write_table(out / "wins.csv", counts)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results", type=Path, help="Directory with evaluations.csv and benchmarks.csv"
    )
    p.add_argument(
        "--baseline", action="append", help="Repeat to select benchmark policies"
    )
    p.add_argument("--step", type=int, help="One checkpoint shared by every algorithm")
    p.add_argument(
        "--dev-only", type=Path, help="Approved development-only market export"
    )
    p.add_argument("--train-last", type=date.fromisoformat)
    p.add_argument("--validation-last", type=date.fromisoformat)
    a = p.parse_args()
    if a.baseline and not a.results:
        p.error("Use --results with --baseline")
    dates = (a.dev_only, a.train_last, a.validation_last)
    if any(dates) and not all(dates):
        p.error("Supply the development export and both boundary dates")
    out = Path(tempfile.mkdtemp(dir=ROOT.parent, prefix="costs-"))
    try:
        report = run(out, a.results, a.baseline, a.step)
        if a.dev_only:
            with a.dev_only.open(encoding="utf-8-sig", newline="") as f:
                last = next(
                    (r[0][:10] for r in reversed(list(csv.reader(f))) if r), None
                )
            check(
                last == str(a.validation_last) and a.train_last < a.validation_last,
                "Check development dates",
            )
            report["development"] = audit(a.dev_only, a.train_last)
            report["development_sha256"] = digest(a.dev_only)
    except (OSError, ValueError, OverflowError) as exc:
        p.error(str(exc))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        report["validation_runs"],
        "evaluations. Summary checkpoint:",
        report["selected_step"],
    )
    if not report["observed_grid_complete"]:
        print(
            "Uneven seed or checkpoint coverage. Inspect seeds_by_step before comparing."
        )
    print("Results:", out)


if __name__ == "__main__":
    main()
