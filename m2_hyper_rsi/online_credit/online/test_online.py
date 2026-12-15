from __future__ import annotations
import ast
import unittest
from verify import first, second, diagnostics
from meta import INIT, update, candidates, final, DIRECTIONS
from experiment import FIT, TEST, offspring
from source import Row
from rules import Rule, build, compact


class OnlineTests(unittest.TestCase):
    def test_compaction(self) -> None:
        x = "def simple():\n" + "".join("    x = 1\n" for _ in range(555))
        self.assertEqual(ast.dump(ast.parse(x)), ast.dump(ast.parse(compact(x))))

    def test_format(self) -> None:
        for c in [*candidates(INIT).values(), *final((1.0, 0.1, 0.0, 0.0)).values()]:
            self.assertLessEqual(len(c.splitlines()), 550)
            self.assertNotIn("TRACE=", c)
            compile(c, "solver", "exec")

    def test_ablation(self) -> None:
        self.assertEqual(
            build("training", Rule(True, True)).replace(
                "width, disabled = 8, False", "width, disabled = 8, True"
            ),
            build("training", Rule(True, True), True),
        )

    def test_gradient(self) -> None:
        rows: list[Row] = [
            dict(arm=f"{i}{j}", evidence=dict(score=sign * d[1]))
            for i, d in enumerate(DIRECTIONS)
            for j, sign in [("p", 1), ("m", -1)]
        ]
        self.assertEqual(update(INIT, rows)[0], (1.0, 0.35, 0.0, 0.0))
        for r in rows:
            r["evidence"]["score"] = 1.0
        self.assertEqual(update(INIT, rows)[0], INIT)

    def test_parent(self) -> None:
        rows: list[Row] = [
            dict(arm=a, evidence=dict(score=float(a == "delay")))
            for a in ["recency", "delay", "context"]
        ]
        self.assertTrue(offspring(rows)["peak"].delay)
        self.assertFalse(offspring(rows)["peak"].context)

    def test_traces(self) -> None:
        d = diagnostics()
        self.assertTrue(all(sum(r[2:4]) > 0 for r in d["probe_training"]))
        self.assertTrue(any(r[5] > 0 for r in d["trajectory_training"]))

    def test_coverage(self) -> None:
        self.assertFalse(set(FIT) & set(TEST))
        self.assertEqual(len(first()["table"]), 6)
        self.assertEqual(len(second()["table"]), 4)
