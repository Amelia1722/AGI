from __future__ import annotations
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from policy import Node, Policy, choose, compile_dag, synthesize
from experiment import plan
from promotion import opportunity, impact
from arena import save, load


class GraphTests(unittest.TestCase):
    bank = ((0.0, 10.0, 12.0, 1.0), (0.0, -10.0, 1.0, 12.0), (0.0, 0.0, 2.0, 2.0))
    adaptive = Policy(Node("discount", (Node("gain"), Node("error"))), "mean")

    def test_intervention(self) -> None:
        # Only the second observation changes.
        positive = ((0, 0.0), (1, 10.0))
        negative = ((0, 0.0), (1, -10.0))
        self.assertEqual(choose(self.adaptive, self.bank, positive).chosen, 2)
        self.assertEqual(choose(self.adaptive, self.bank, negative).chosen, 3)
        self.assertEqual(
            plan("masked", self.adaptive, self.bank, positive),
            plan("masked", self.adaptive, self.bank, negative),
        )
        self.assertEqual(
            plan("fixed", self.adaptive, self.bank, positive),
            plan("fixed", self.adaptive, self.bank, negative),
        )

    def test_cancelled_feedback(self) -> None:
        fake = Policy(Node("sub", (Node("residual"), Node("contrast"))), "mean")
        self.assertFalse(impact(fake, self.bank).supported)
        self.assertEqual(sum(impact(fake, self.bank).changed), 0)

    def test_static_ceiling(self) -> None:
        bank = ((1.0, 2.0, 3.0, 4.0), (1.0, 2.0, 3.0, 4.0), (1.0, 3.0, 2.0, 4.0))
        self.assertTrue(all(c["headroom"] == 0.0 for c in opportunity(bank)))
        other = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0))
        self.assertEqual(opportunity(other)[0]["headroom"], 1.0)

    def test_graph_shared(self) -> None:
        n = Node("gain")
        self.assertEqual(len(compile_dag(Node("add", (n, n)))), 2)

    def test_reject(self) -> None:
        for bad in (Node("unused"), Node("add"), Node("gain", (Node("error"),))):
            with self.assertRaises(ValueError):
                compile_dag(bad)
        deep = Node("gain")
        for _ in range(7):
            deep = Node("sub", (deep, Node("gain")))
        with self.assertRaises(ValueError):
            compile_dag(deep)

    def test_invalid_observations(self) -> None:
        for hist in ((), ((0, 0.0), (0, 1.0)), ((4, 1.0),), ((1, float("nan")),)):
            with self.assertRaises(ValueError):
                choose(self.adaptive, self.bank, hist)

    def test_integrity(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            save(path, [1, 2])
            self.assertEqual(load(path), [1, 2])
            path.write_text(path.read_text().replace("    2", "    3"))
            with self.assertRaises(ValueError):
                load(path)

    def test_reproducible(self) -> None:
        winner, trace = synthesize(self.bank)
        self.assertEqual((winner, trace), synthesize(self.bank))
        self.assertEqual(len(trace), 6)


if __name__ == "__main__":
    unittest.main()
