from __future__ import annotations
import ast
import unittest
from pathlib import Path
from trial_m1 import ROOT, ARMS, Edit, render, next_edit, freeze
from ablation import contrast
from arena import Arena
from tempfile import TemporaryDirectory


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Arena(ROOT, "azr").pool[-1]

    base: str

    def test_parent(self) -> None:
        self.assertEqual(self.base, render(self.base, Edit()))

    def test_bad(self) -> None:
        with self.assertRaises(ValueError):
            render(self.base, Edit(99))

    def test_invalid_site(self) -> None:
        with self.assertRaises(ValueError):
            render("", Edit(3))

    def test_no_future(self) -> None:
        for arm in ("flat", "feedback"):
            self.assertEqual(next_edit(arm, []), Edit(1))
            self.assertEqual(next_edit(arm, [(Edit(1), 4.0)]), Edit(0, 1))

    def test_intervention(self) -> None:
        a = [(Edit(1), 1.0), (Edit(0, 1), 0.0)]
        b = [(Edit(1), 0.0), (Edit(0, 1), 1.0)]
        self.assertNotEqual(next_edit("feedback", a), next_edit("feedback", b))
        self.assertEqual(next_edit("flat", a), next_edit("flat", b))

    def test_edits_confined(self) -> None:
        def functions(code: str) -> dict[str, str]:
            return {
                n.name: ast.dump(n)
                for n in ast.walk(ast.parse(code))
                if isinstance(n, ast.FunctionDef)
            }

        orig = functions(self.base)
        for arm in ARMS:
            h: list[tuple[Edit, float]] = []
            for k in range(4):
                g = next_edit(arm, h)
                code = render(self.base, g)
                self.assertLessEqual(len(code.splitlines()), 550)
                new = functions(code)
                self.assertEqual(
                    {n for n in orig if orig[n] != new[n]}, {"solve", "run_tabu"}
                )
                h.append((g, float(k)))

    def test_freeze(self) -> None:
        with TemporaryDirectory() as td:
            freeze(Path(td), "a", dict(x=1))
            with self.assertRaises(ValueError):
                freeze(Path(td), "a", dict(x=2))

    def test_interaction(self) -> None:
        self.assertEqual(contrast([1.0, 3.0, 4.0, 6.0])["interaction"], 0.0)
