from __future__ import annotations
from unittest import TestCase
from search import Rule, execute, ceiling, space, validate, Table


class Tests(TestCase):
    table: Table = (((6.0,), (0.0,), (1.0,)), ((0.0,), (10.0,), (4.0,)))
    rule = Rule((0,), 1, "improvement")

    def test_reacts(self) -> None:
        self.assertEqual(
            execute(self.table, self.table[0].__getitem__, 2, self.rule).winner, 0
        )
        self.assertEqual(
            execute(self.table, self.table[1].__getitem__, 2, self.rule).winner, 1
        )

    def test_mask(self) -> None:
        paths = [
            execute(self.table, row.__getitem__, 2, self.rule, True).probes
            for row in self.table
        ]
        self.assertEqual(paths[0], paths[1])

    def test_reads_only_probes(self) -> None:
        reads: list[int] = []

        def get(i: int) -> tuple[float, ...]:
            reads.append(i)
            return self.table[0][i]

        path = execute(self.table, get, 2, self.rule)
        self.assertEqual(reads, list(path.probes))
        self.assertEqual(len(set(reads)), 2)

    def test_ceiling(self) -> None:
        self.assertEqual(ceiling(self.table, 2)["min_total_after_one_removed"], 0.0)
        self.assertEqual(ceiling(self.table, 3)["avg"], 0.0)

    def test_nonfinite(self) -> None:
        with self.assertRaises(ValueError):
            validate((((1.0,), (0.0,), (1.0,)), ((0.0,), (float("nan"),), (4.0,))))

    def test_unique(self) -> None:
        self.assertEqual(len(set(space(5))), 225)

    def test_no_repeat(self) -> None:
        self.assertEqual(
            len(
                set(execute(self.table, self.table[0].__getitem__, 3, self.rule).probes)
            ),
            3,
        )

    def test_fixed(self) -> None:
        for row in self.table:
            self.assertEqual(
                execute(self.table, row.__getitem__, 2, None).probes, (2, 1)
            )
