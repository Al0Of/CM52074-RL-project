import csv
import tempfile
import unittest
from pathlib import Path
from . import cost_analysis as r


class ReviewTests(unittest.TestCase):
    def test_relative_costs(self):
        result = r.compare((0.25, -0.55), (0.125, -0.05))
        self.assertAlmostEqual(result["tie_multiplier"], 0.25)
        self.assertAlmostEqual(result["observed_gap"], -0.375)
        self.assertAlmostEqual(result["half_cost_gap"], -0.125)

    def test_no_crossing(self):
        self.assertIsNone(r.compare((0.2, -0.1), (0.1, -0.1))["tie_multiplier"])
        self.assertIsNone(r.compare((0.2, -0.1), (0.1, -0.2))["tie_multiplier"])

    def test_returns(self):
        with self.assertRaises(ValueError):
            r.metrics(
                dict(market_log=1, execution_log=-1, log_wealth=0, cumulative=0.2)
            )

    def test_grid(self):
        ev = r.load(r.EXP / "evaluations.csv")
        bm = r.load(r.EXP / "benchmarks.csv")
        self.assertEqual(len(r.analyse(ev, bm)[0]), 288)
        for bad in [ev[1:], ev + ev[:1]]:
            with self.assertRaises(ValueError):
                r.analyse(bad, bm)

    def test_lag_and_end(self):
        prices = [[1, 1, 1], [1, 2, 3], [3, 2, 1], [3, 4, 3], [0, 0, 0]]
        self.assertAlmostEqual(r.signal(prices, 0, 4, 1)["mean_rank_correlation"], 1)

    def test_ties(self):
        self.assertEqual(r.ranks([2, 2, 1]), [1.5, 1.5, 0])
        self.assertEqual(r.signal([[1, 1]] * 25, 0, 25)["constant_days"], 3)

    def test_csv(self):
        with r.SAMPLE.open() as f:
            rows = list(csv.reader(f))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.csv"

            def write(data):
                with path.open("w", newline="") as f:
                    csv.writer(f).writerows(data)

            write(rows[:162])
            boundary = r.date.fromisoformat(rows[121][0])
            self.assertEqual(r.audit(path, boundary), r.audit(r.SAMPLE))
            write(rows[:10] + rows[9:])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                r.audit(path)
            rows[2][1] = "nan"
            write(rows)
            with self.assertRaisesRegex(ValueError, "OHLCV"):
                r.audit(path)


class NewResults(unittest.TestCase):
    def setUp(self):
        self.ev = r.load(r.EXP / "evaluations.csv")[:2]
        self.bm = r.load(r.EXP / "benchmarks.csv")[:1]

    def test_new_algorithm_seed_step_horizon_and_baseline(self):
        a = dict(self.ev[0], algorithm="new", seed=77, step=35000, steps=600)
        b = dict(self.bm[0], policy="rebalance-weekly", steps=600)
        rows, report, counts = r.analyse([a], [b], strict=False)
        self.assertEqual(report["selected_step"], 35000)
        self.assertEqual(rows[0]["baseline"], "rebalance-weekly")
        self.assertEqual(counts[0]["seeds"], 1)

    def test_unbalanced(self):
        ev = self.ev + [dict(self.ev[0], algorithm="new")]
        _, report, _ = r.analyse(ev, self.bm, strict=False)
        self.assertEqual(report["selected_step"], 0)
        self.assertFalse(report["observed_grid_complete"])
        with self.assertRaises(ValueError):
            r.analyse(ev, self.bm, strict=False, endpoint=1000)

    def test_disjoint(self):
        ev = [self.ev[0], dict(self.ev[1], algorithm="other")]
        _, report, _ = r.analyse(ev, self.bm, strict=False)
        self.assertIsNone(report["selected_step"])
        self.assertFalse(report["selected"])

    def test_bad_horizon_duplicate_and_missing_baseline(self):
        for bm in (self.bm * 2, [dict(self.bm[0], steps=488)], []):
            with self.assertRaises(ValueError):
                r.analyse(self.ev, bm, strict=False)
        with self.assertRaises(ValueError):
            r.analyse(self.ev, self.bm, strict=False, policies=["missing"])

    def test_bad_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "evaluations.csv"
            file.write_text("algorithm,seed\nnew,77\n")
            with self.assertRaisesRegex(ValueError, "missing columns"):
                r.load(file)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            r.metrics(dict(self.ev[0], market_log="nan"))

    def test_changed_reference_checkpoint(self):
        rows = r.load(r.EXP / "evaluations.csv")
        bm = r.load(r.EXP / "benchmarks.csv")
        for row in rows:
            if row["step"] == "1000":
                row["step"] = "1100"
        with self.assertRaises(ValueError):
            r.analyse(rows, bm)
