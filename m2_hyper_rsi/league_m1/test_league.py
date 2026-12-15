from __future__ import annotations
from bench import load, strip_for_solver, verify_and_score, make, key
from continuous import task, seq
from follow import FINAL, register
from select2 import pick
import candidate
import unittest


class Tests(unittest.TestCase):
    def test_frozen(self) -> None:
        self.assertEqual(load("preregister"), register())

    def test_routing(self) -> None:
        for i in FINAL:
            r = load(f"learned_{i}")
            self.assertEqual(candidate.choose(strip_for_solver(task(i))), r["g2"])

    def test_routes_other(self) -> None:
        d = load("survivor")
        for i in seq("fresh"):
            r = load(f"continuous_{i}")
            self.assertEqual(
                candidate.choose(strip_for_solver(task(i))),
                pick(d["model"], "local", r["z"]),
            )

    def test_fallback(self) -> None:
        p = strip_for_solver(task(221000))
        p["quad_obj"] = []
        self.assertEqual(candidate.choose(p), "parent")

    def test_disjoint(self) -> None:
        self.assertFalse(set(load("survivor")["model"]["ids"]) & set(FINAL))

    def test_live(self) -> None:
        for i in range(230000, 230004):
            q = task(i)
            x = candidate.solve(strip_for_solver(q), 1.5, i)
            v = verify_and_score(q, x)
            self.assertTrue(v["valid_format"])
            print(i, candidate.choose(strip_for_solver(q)), v["feasible"], v["score"])
