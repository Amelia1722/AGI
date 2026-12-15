from __future__ import annotations
import unittest
from copy import deepcopy
from review_fork import offline, live, route, rows, features, gains, read
from policy import train, predict
from forks import generate
from branch_driver import generate as compatible


class MatchedTests(unittest.TestCase):
    def test_prefix(self) -> None:
        for k in [0, 32, 64, 128, 256, 512]:
            self.assertEqual(generate("transfer", k), compatible("transfer", k))

    def test_horizon(self) -> None:
        v = [1, 50000, 40000, 4, 1, 1, 1000000000, 0] + [35000, 30000, 35000, 20000] * 4
        self.assertEqual(gains(v, 8), [0.2] * 4)
        self.assertEqual(gains(v, 32), [0.4] * 4)
        with self.assertRaises(ValueError):
            gains(v, 9)

    def test_hidden(self) -> None:
        a = rows("fit")
        b = deepcopy(a)
        for r in b:
            r["task"] = 118
            r["seed"] = 7
        self.assertEqual(train(a, 32), train(b, 32))
        v = a[0]["counts"]
        self.assertEqual(features(v), features(v[:8] + [0] * 16))

    def test_null(self) -> None:
        m = read("learner")["long"]
        v = rows("fit")[0]["counts"]
        z = deepcopy(m)
        for w in z["weights"]:
            w[:] = [0.0] * len(w)
        self.assertNotEqual(predict(z, v), predict(m, v))

    def test_offline(self) -> None:
        r = offline()
        self.assertEqual(r["smoke"], 8)
        for k in ["fit", "validation"]:
            self.assertLessEqual(r[k]["32"]["long"], r[k]["32"]["oracle"])

    def test_no_trace(self) -> None:
        for src in read("solvers").values():
            self.assertNotIn("TRACE=", src)
            self.assertLessEqual(len(src.splitlines()), 550)
            compile(src, "solver", "exec")

    def test_live(self) -> None:
        r = live()
        self.assertEqual(len(route()), 4)
        self.assertEqual(len(r["table"]), 7)
        self.assertEqual(r["passed"], all(v["passed"] for v in r["tests"].values()))
