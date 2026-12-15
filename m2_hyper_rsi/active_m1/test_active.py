import unittest
from policy import load, learn, trace, SAME, SHIFT, task, solve, force, constant
from study import digest
from diagnose import inspect


class TestActive(unittest.TestCase):
    def test_learning(self) -> None:
        self.assertEqual(digest(load("model")), digest(learn()))

    def test_attribution(self) -> None:
        self.assertEqual(digest(inspect()), digest(load("diagnosis")))

    def test_cap(self) -> None:
        for i in SAME + SHIFT:
            r = load(f"live_{i}")
            self.assertLessEqual(r["moves"], 2048)
            if r["done"] and r["when"] >= 0:
                branch = load(f"pair_{i}")["lr"[r["a"]]]
                self.assertEqual(r["when"], branch["when"] + r["h"])

    def test_rollback(self) -> None:
        for i in (112018, 112027, 113038):
            p = load(f"pair_{i}")
            for a, k in enumerate("lr"):
                r = solve(task(i), i, constant(32, 0), force(a))
                self.assertTrue(r["done"])
                self.assertEqual(r["sig"], p[k]["sig"])
                if p[k]["first"]:
                    self.assertEqual(r["x"], p[k]["x"])
                    self.assertEqual(r["when"], p[k]["when"] + 32)

    def test_zero(self) -> None:
        p = load("pair_112018")
        m = load("model")
        self.assertEqual(trace(p, m, 0, True), trace(p, m, 0))
