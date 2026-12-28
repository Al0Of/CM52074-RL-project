import csv
import tempfile
import unittest
from pathlib import Path
import review as r


class ReviewTests(unittest.TestCase):
    def test_relative_costs(self):
        result = r.compare((.25,-.55),(.125,-.05))
        self.assertAlmostEqual(result["tie_multiplier"],.25)
        self.assertAlmostEqual(result["observed_gap"],-.375)
        self.assertAlmostEqual(result["half_cost_gap"],-.125)

    def test_no_crossing(self):
        self.assertIsNone(r.compare((.2,-.1),(.1,-.1))["tie_multiplier"])
        self.assertIsNone(r.compare((.2,-.1),(.1,-.2))["tie_multiplier"])

    def test_returns(self):
        with self.assertRaises(ValueError):
            r.metrics(dict(market_log=1,execution_log=-1,log_wealth=0,cumulative=.2))

    def test_grid(self):
        ev = r.load(r.EXP/"evaluations.csv")
        bm = r.load(r.EXP/"benchmarks.csv")
        self.assertEqual(len(r.analyse(ev,bm)[0]),288)
        for bad in [ev[1:],ev+ev[:1]]:
            with self.assertRaises(ValueError):
                r.analyse(bad,bm)

    def test_lag_and_end(self):
        prices = [[1,1,1],[1,2,3],[3,2,1],[3,4,3],[0,0,0]]
        self.assertAlmostEqual(r.signal(prices,0,4,1)["mean_rank_correlation"],1)

    def test_ties(self):
        self.assertEqual(r.ranks([2,2,1]),[1.5,1.5,0])
        self.assertEqual(r.signal([[1,1]]*25,0,25)["constant_days"],3)

    def test_csv(self):
        with r.SAMPLE.open() as f:
            rows=list(csv.reader(f))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"dev.csv"
            def write(data):
                with path.open("w",newline="") as f:
                    csv.writer(f).writerows(data)
            write(rows[:162])
            boundary=r.date.fromisoformat(rows[121][0])
            self.assertEqual(r.audit(path,boundary),r.audit(r.SAMPLE))
            write(rows[:10]+rows[9:])
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                r.audit(path)
            rows[2][1]="nan"
            write(rows)
            with self.assertRaisesRegex(ValueError,"OHLCV"):
                r.audit(path)


if __name__=="__main__":
    unittest.main()
