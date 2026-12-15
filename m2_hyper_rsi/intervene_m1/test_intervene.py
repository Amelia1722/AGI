from __future__ import annotations
import unittest
from study import Log, force, load, TRAIN, TEST, SHIFT, task, solve, digest
from learn import choose
from ranking import compare


class Checks(unittest.TestCase):
    def test_release(self) -> None:
        for a, n in enumerate([0, 1, 5]):
            u = Log(force(a), True)
            u.choose([], ())
            self.assertEqual(sum(u.release() for _ in range(5)), n)

    def test_no_intervention_tie(self) -> None:
        z = [0.0] * 12
        toy = dict(
            mu=z,
            sd=[1.0] * 12,
            coeff=[[0.0, 0.0]] * 12,
            x=[z],
            y=[[0.0, 0.0]],
            center=[0.0, 0.0],
        )
        self.assertEqual(choose(z, toy), 0)

    def test_split(self) -> None:
        self.assertEqual(len(set(TRAIN + TEST + SHIFT)), 216)

    def test_replay(self) -> None:
        for s in (102001, 102010, 102025):
            data = load(f"fork_{s}")["rs"]
            row = solve(task(s), s + 299, lambda z: choose(z, load("model")["real"]))
            control = data[str(row["a"])]
            for k in ("sig", "x", "first", "moves", "v", "z"):
                self.assertEqual(row[k], control[k])

    def test_ranking(self) -> None:
        self.assertEqual(
            digest(compare(TEST + SHIFT)), digest(load("ranking")["pooled"])
        )

    def test_once(self) -> None:
        for s in TEST + SHIFT:
            r = load(f"fork_{s}")["rs"]
            self.assertEqual(r["0"]["releases"], 0)
            self.assertEqual(r["1"]["releases"], int(bool(r["1"]["sig"])))
            self.assertEqual(r["2"]["releases"], r["2"]["opportunities"])
