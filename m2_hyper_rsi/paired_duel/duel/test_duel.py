from __future__ import annotations
import unittest
from copy import deepcopy
from learn import choose, fit, grid, FIT, TEST, ARMS, features
from collect import generate, OUT
from arena import load
from replay import verify_model, compare, replay, Grid
from typing import ClassVar


class DuelTests(unittest.TestCase):
    g: ClassVar[Grid]

    @classmethod
    def setUpClass(cls) -> None:
        cls.g = grid("fit", FIT, generate(False))

    def test_negative_signal(self) -> None:
        with self.assertRaises(ValueError):
            features(dict(self.g[FIT[0], 0, "first"], violation_mag=-1.0))

    def test_no_label(self) -> None:
        m = fit(self.g)
        for e in self.g.values():
            self.assertEqual(
                choose(m, e), choose(m, dict(e, task=7, seed=99, expected=1e20))
            )

    def test_dual(self) -> None:
        m = fit(self.g)
        verify_model(self.g, m)
        m["weights"][0][1] += 0.001
        with self.assertRaises(ValueError):
            verify_model(self.g, m)

    def test_omission(self) -> None:
        g = deepcopy(self.g)
        for k, v in g.items():
            if k[1] == 2:
                v["score"] += 1000
        self.assertEqual(fit(self.g, 2), fit(g, 2))
        self.assertNotEqual(fit(self.g), fit(g))

    def test_equal(self) -> None:
        q = {
            (s, t, a): self.g[FIT[0], t, "first"]
            for s in TEST
            for t in range(4)
            for a in ["first", *ARMS]
        }
        r = compare(
            self.g, fit(self.g), q, {(s, t): "h2" for s in TEST for t in range(4)}
        )
        self.assertFalse(r["passed"])
        self.assertTrue(all(v["mean"] == 0 for v in r["table"].values()))

    def test_shared(self) -> None:
        r = replay()
        self.assertEqual(r, load(OUT / "report.json"))
        table = r["results"]["table"]
        for i in range(len(TEST) * 4):
            v = table["learned"]
            self.assertEqual(v["gains"][i], table[v["choices"][i]]["gains"][i])
            self.assertGreaterEqual(table["oracle"]["gains"][i], v["gains"][i])
            self.assertAlmostEqual(
                sum(table[a]["gains"][i] for a in ARMS) / len(ARMS),
                table["uniform"]["gains"][i],
            )
