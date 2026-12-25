import unittest
from evaluate import negative_checks, replay
from methods import State, Bank, view, graph, refute, mine


class Tests(unittest.TestCase):
    bank: Bank = (tuple(map(float, range(16))), tuple(map(float, reversed(range(16)))))
    s = State((("sub", 0, 1),), (), (0, 1, 2, 3, 0), (0.0,) * 8)

    def test_controls(self) -> None:
        self.assertTrue(all(negative_checks().values()))

    def test_duplicate(self) -> None:
        with self.assertRaises(ValueError):
            view(self.bank, ((1, 0.0), (1, 2.0)))

    def test_nan(self) -> None:
        with self.assertRaises(ValueError):
            view(self.bank, ((1, float("nan")),))

    def test_type(self) -> None:
        with self.assertRaises(ValueError):
            graph(view(self.bank, ((1, 2.0),)), (("sub", 0, 3),))

    def test_cycle(self) -> None:
        with self.assertRaises(ValueError):
            graph(view(self.bank, ((1, 2.0),)), (("sub", 4, 1),))

    def test_refute(self) -> None:
        self.assertNotEqual(
            refute(view(self.bank, ((0, 0.0), (15, 15.0))))[1],
            refute(view(self.bank, ((0, 0.0), (15, -15.0))))[1],
        )

    def test_mine(self) -> None:
        self.assertTrue(mine((self.bank[0],) * 4))

    def test_unseen(self) -> None:
        for arm in (
            "fixed",
            "disagreement",
            "sequential",
            "graph",
            "refute",
            "library",
            "evolve",
            "learned",
        ):
            row = self.bank[0]
            r = replay(arm, self.s, self.bank, row, False)
            self.assertEqual(len(set(r["ids"])), 4)
            altered = tuple(x if i in r["ids"] else 1e6 for i, x in enumerate(row))
            self.assertEqual(
                r["trace"], replay(arm, self.s, self.bank, altered, False)["trace"]
            )
