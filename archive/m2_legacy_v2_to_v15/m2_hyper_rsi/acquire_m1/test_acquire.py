import unittest
from study import Trace, task, load, key, TRAIN, CHECK, TEST, SHIFT, select
from audit import analyse
from retention import compare


class Tests(unittest.TestCase):
    def test_archive(self) -> None:
        v = [1, 2]
        t = Trace([])
        t.record(v, 1.0)
        v[0] = 3
        t.record(v, 2.0)
        self.assertEqual((t.first, t.stamp), ([1, 2], 1.0))

    def test_splits(self) -> None:
        seeds = TRAIN + CHECK + TEST + SHIFT
        self.assertEqual(len({key(task(s)) for s in seeds}), len(seeds))

    def test_selection(self) -> None:
        r = {"v": {"feasible": True, "score": 40.0}, "first": True, "hit": 0.4}
        t = {"v": {"feasible": True, "score": 30.0}, "first": True, "hit": 0.1}
        self.assertEqual(select({"slow": [r], "fast": [t]}), ("fast", "slow"))

    def test_audit(self) -> None:
        r = analyse()
        self.assertEqual(r["final_checks"], 416)
        self.assertEqual(r["first_checks"], 198)

    def test_prefix(self) -> None:
        r = compare("shift", SHIFT)
        self.assertLessEqual(max(r["prefix_estimates"].values()), r["observed_union"])
