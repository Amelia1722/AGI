from __future__ import annotations
import ast
from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import importlib
import unittest
from runner import screen, extract, hashed, FROZEN, ROOT
from trial_m1 import freeze
from interface import Input
from interface import compose, Part, Trial, Proposal
from arena import Arena


class EditorTest(unittest.TestCase):
    ctx: Input

    @classmethod
    def setUpClass(cls) -> None:
        base = Arena(ROOT, "azr").pool[-1]
        p = extract(base)
        pool = tuple(
            (Part(f"(dw[v]+{n}*dv[v], dc[v])", f"rng.randint(1, {n + 1})"), float(n))
            for n in range(1, 5)
        )
        cls.ctx = Input(base, p, pool, ())

    def test_identity(self) -> None:
        self.assertEqual(
            compose(self.ctx, self.ctx.original, "parent").code, self.ctx.base
        )

    def test_duplicate_site(self) -> None:
        with self.assertRaises(ValueError):
            compose(
                replace(self.ctx, base=self.ctx.base * 2),
                self.ctx.original,
                "duplicate",
            )

    def test_freeze(self) -> None:
        with TemporaryDirectory() as td:
            freeze(Path(td), "test", dict(x=1))
            with self.assertRaises(ValueError):
                freeze(Path(td), "test", dict(x=2))

    def test_rejection(self) -> None:
        r = dict(auc=0.0, valid=4.0, per_task=[1.0, 1.0], feasible=1)
        for key, v in [
            ("auc", 0.0),
            ("valid", 4.0),
            ("per_task", [-2.0, 5.0]),
            ("feasible", 0),
        ]:
            self.assertFalse(screen(dict(r, auc=2.0, valid=7.0) | {key: v}, r))
        self.assertTrue(screen(dict(r, auc=2.0, valid=7.0), r))

    def test_proposals(self) -> None:
        from r3e_evolve_retry1 import audit_genome_ast

        for mod in (*FROZEN, "h2", "h3"):
            self.assertEqual(len(hashed(mod)), 64)
            c = self.ctx
            for i in range(4):
                p: Proposal = importlib.import_module(mod).propose(c)
                self.assertNotIn(p.code, c.tried)
                ast.parse(p.code)
                self.assertTrue(audit_genome_ast(p.code, max_lines=550)[0])
                t = Trial(p, (float(i), -2.0), (1.0, 2.0), (3.0, 4.0))
                c = replace(c, history=c.history + (t,))

    def test_signal(self) -> None:
        from h3 import propose

        t = Trial(propose(self.ctx), (1.0, -2.0), (1.0, 2.0), (1.0, 1.0))
        x = propose(replace(self.ctx, history=(t,)))
        y = propose(replace(self.ctx, history=(replace(t, magnitudes=(10.0, 10.0)),)))
        self.assertNotEqual(x.code, y.code)

    def test_identifiable(self) -> None:
        from g0 import propose

        p = propose(self.ctx)
        self.assertEqual(extract(p.code), p.part)

    def test_rollback(self) -> None:
        from h2 import propose

        t = Trial(propose(self.ctx), (1.0, -2.0), (0.0, 0.0), (0.0, 0.0))
        self.assertEqual(propose(replace(self.ctx, history=(t,))).note, "archive")
