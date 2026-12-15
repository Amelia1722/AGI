from __future__ import annotations
import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from search import synth, select
from probe import ROOT, Site, discover, rewrite, instrument, persist, LIMIT
from arena import Arena, load


class Tests(unittest.TestCase):
    sites: list[Site]
    base: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Arena(ROOT, "azr").pool[-1]
        cls.sites = discover(cls.base)

    def test_renamed(self) -> None:
        alt = self.base.replace("run_tabu", "other").replace(
            "greedy_init", "start_from"
        )
        self.assertEqual(
            [s.parts for s in self.sites], [s.parts for s in discover(alt)]
        )

    def test_new_location(self) -> None:
        toy = "def f(xs):\n    return min(xs, key=lambda u: (u[1], u[0]))"
        self.assertEqual(discover(toy)[0].owner, "f")

    def test_identity(self) -> None:
        self.assertEqual(rewrite(self.base, self.sites, {}), self.base)

    def test_clock(self) -> None:
        full = instrument(self.base, LIMIT, len(self.sites))
        self.assertNotIn("time.perf_counter", full)
        self.assertLessEqual(len(full.splitlines()), 550)
        ast.parse(full)

    def test_simultaneous(self) -> None:
        edits = {i: synth(s, 0) for i, s in enumerate(self.sites)}
        modified = rewrite(self.base, self.sites, edits)
        ast.parse(modified)
        self.assertEqual(len(discover(modified)), len(self.sites))

    def test_observation(self) -> None:
        a = [{"task": i, "evidence": {"violation_mag": 10.0 * i}} for i in range(2)]
        x = [[1, 0], [0, 1]]
        self.assertEqual(select([0, 1], x, a, [], True), 1)
        self.assertEqual(select([0, 1], x, a, [], False), 0)
        self.assertEqual(select([0, 1], x[::-1], a, [], True), 0)

    def test_history(self) -> None:
        refs = [{"task": 0, "evidence": {"violation_mag": 1.0}}]

        def pick(s: float) -> int:
            return select(
                [0, 1],
                [[1, 1]],
                refs,
                [{"gain": s, "site": 0}, {"gain": -s, "site": 1}],
                True,
            )

        self.assertNotEqual(pick(0.2), pick(-0.2))

    def test_retry(self) -> None:
        from arena import save

        n = 0

        def flaky(p: Path, obj: object) -> None:
            nonlocal n
            n += 1
            if n == 1:
                raise PermissionError("test")
            save(p, obj)

        with TemporaryDirectory() as td, patch("probe.save", flaky):
            dest = Path(td) / "test.json"
            persist(dest, [1])
            self.assertEqual(load(dest), [1])
            self.assertEqual(n, 2)
