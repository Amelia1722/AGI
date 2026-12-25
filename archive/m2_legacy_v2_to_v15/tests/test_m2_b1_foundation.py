"""Offline tests for the B-1a boundary and typed interpreter."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace
from unittest import TestCase, mock

from scripts.m2_b1 import ir_spec as ir
from scripts.m2_b1 import host_r3h as host
from scripts.m2_b1.references import (
    REFERENCE_LIMITS,
    build_ref_classical_ir,
    build_ref_naive_det_ir,
    original,
)


class Foundation(TestCase):
    def test_contact(self) -> None:
        self.assertTrue(host.audit_b1_non_contact())

    def test_shared_structure(self) -> None:
        prog = build_ref_naive_det_ir()
        b = ir.Builder(14)
        idx = b("to_var_idx", 10, 11)
        x = b("add", 0, 1)
        self.assertEqual(x, b("add", 0, 1))
        step = b.finish(*range(10), idx, b("mul", x, x))
        modified = replace(prog, step_body=step)
        ir.validate_ir_program(modified)
        stats = ir.measure_ir_structure(modified)
        self.assertEqual(stats["step_body"], 3)
        self.assertGreater(stats["N_tree"], stats["N_uniq"])

    def test_reference_measurement_is_separate(self) -> None:
        prog = build_ref_classical_ir()
        ir.validate_ir_program(prog, REFERENCE_LIMITS)
        with self.assertRaisesRegex(ValueError, "structure limit"):
            ir.validate_ir_program(prog, ir.Limits(tree=1))

    def test_query_immutability(self) -> None:
        w = host.load_worlds()[0]
        p = host.Port(w, 0, ir.BudgetLedger())
        first = p.view.obs_init[0][0]
        w["obs_init"][0][0] += 1
        self.assertEqual(p.view.obs_init[0][0], first)
        for _ in range(w["budget"]):
            p.intervene(0, 0.0)
        p.close()
        query = p.queries().eval_queries[0]
        with self.assertRaises(TypeError):
            query["do"][0] = 1.0

    def test_safe(self) -> None:
        self.assertEqual(ir.safe_div(1, 0), 0)
        self.assertEqual(ir.safe_div(1, 1e-10), 0)
        self.assertEqual(ir.safe_div(2, 4), 0.5)
        self.assertEqual(ir.safe_sqrt(-1), 0)
        self.assertEqual(ir.safe_log(0), math.log(1e-9))
        self.assertEqual(ir.scalar(math.inf), 0)
        self.assertEqual(ir.scalar(math.nan), 0)
        self.assertEqual(ir.scalar(-1e9), -1e6)
        self.assertEqual(ir.to_var_idx(-7, 3), 1)
        v = (1.0, 2.0, 3.0)
        m = (v, v)
        self.assertEqual(ir.vec_get(v, -1), 0)
        self.assertEqual(ir.mat_get(m, 1, 3), 0)
        self.assertIs(ir.vec_set(v, 3, 1.0), v)
        self.assertIs(ir.mat_set(m, -1, 0, 1.0), m)

    def test_truncation(self) -> None:
        ledger = ir.BudgetLedger()
        data = tuple(ir.Event(1, k, 0.0, ()) for k in range(259))
        self.assertEqual(ir.bounded_log(data, ledger), data[:256])
        self.assertEqual(ledger.log_truncated_count, 3)

    def test_depth(self) -> None:
        b = ir.Builder(14)
        idx = b("to_var_idx", 10, 11)
        value = b.fold(
            11, 0, lambda f, i, a: f.fold(11, a, lambda g, j, x: g.fold(11, x, lambda h, k, y: y))
        )
        prog = replace(build_ref_naive_det_ir(), step_body=b.finish(*range(10), idx, value))
        with self.assertRaisesRegex(ValueError, "fold depth"):
            ir.validate_ir_program(prog)

    def test_type_and_order(self) -> None:
        prog = build_ref_naive_det_ir()
        for idx in (-1, 0, 10, 1000):
            with self.assertRaises(ValueError):
                ir.validate_ir_program(replace(prog, step_body=ir.Block((), (*range(10), idx, 0))))

    def test_cost(self) -> None:
        v = (0.0,) * 3
        for op, inputs, cost in [
            ("vec_set", (v, 1, 2.0), 3),
            ("vec_set", (v, 3, 2.0), 1),
            ("mat_set", ((v, v), 1, 2, 1.0), 6),
            ("mat_set", ((v, v), 0, 3, 1.0), 1),
            ("mat_zeros", (3, 4), 12),
            ("vec_zeros", (4,), 4),
        ]:
            meter = ir.CostModel(ir.BudgetLedger())
            b = ir.Builder(len(inputs))
            ir.execute(b.finish(b(op, *range(len(inputs)))), inputs, meter)
            self.assertEqual(meter.used, cost)

    def test_fold(self) -> None:
        b = ir.Builder(2)
        block = b.finish(b.fold(0, 1, lambda f, i, a: f("add", a, 1)))
        meter = ir.CostModel(ir.BudgetLedger())
        self.assertEqual(ir.execute(block, (4, 1.0), meter), (5.0,))
        self.assertEqual((meter.used, meter.ledger.total_fold_iters), (9, 4))
        b = ir.Builder(2)
        block = b.finish(b.fold(0, 1, lambda f, i, a: a))
        meter = ir.CostModel(ir.BudgetLedger())
        ir.execute(block, (2, ((0.0,) * 3,) * 2), meter)
        self.assertEqual(meter.used, 8)

    def test_budget_abort(self) -> None:
        ledger = ir.BudgetLedger()
        with mock.patch.object(host, "score_predictions") as judge:
            with self.assertRaises(ir.OpsLimitExceeded):
                host.evaluate(
                    build_ref_naive_det_ir(),
                    host.load_worlds()[0],
                    0,
                    ledger,
                    ir.Limits(B_ops_world=20),
                )
            judge.assert_not_called()
        self.assertEqual(ledger.actual_world_evals, 0)
        self.assertEqual(ledger.total_ir_ops, 20)

    def test_blind(self) -> None:
        w = host.load_worlds()[0]
        p = host.Port(w, 0, ir.BudgetLedger())
        for field in ("eval_queries", "scm", "ground_truth"):
            self.assertFalse(hasattr(p.view, field))
        with self.assertRaises(FrozenInstanceError):
            setattr(p.view, "budget", 1)
        with self.assertRaisesRegex(host.InvalidRun, "PROTOCOL_VIOLATION"):
            p.queries()
        for _ in range(w["budget"]):
            p.intervene(0, 4.0)
        p.close()
        self.assertEqual(p.history[0].val, 3.0)
        self.assertTrue(p.queries().eval_queries)
        with self.assertRaisesRegex(host.InvalidRun, "PROTOCOL_VIOLATION"):
            p.intervene(0, 0.0)

    def test_invalid(self) -> None:
        w = host.load_worlds()[0]
        for i, x in [
            (-1, 0.0),
            (w["n_vars"], 0.0),
            (True, 0.0),
            (0, True),
            (0, math.nan),
            (0, math.inf),
            (1.5, 0.0),
        ]:
            ledger = ir.BudgetLedger()
            p = host.Port(w, 0, ledger)
            with mock.patch.object(host, "simulate_scm_sample") as transition:
                with self.assertRaisesRegex(host.InvalidRun, "INVALID_INTERVENTION_TARGET"):
                    p.intervene(i, x)
                transition.assert_not_called()
            self.assertEqual(
                (ledger.attempted_interventions, ledger.succeeded_interventions), (1, 0)
            )
            with self.assertRaisesRegex(host.InvalidRun, "PROTOCOL_VIOLATION"):
                p.intervene(0, 0.0)

    def test_classical(self) -> None:
        prog = build_ref_classical_ir()
        for world in host.load_worlds():
            for seed in (0, 1):
                ledger = ir.BudgetLedger()
                actual = host.evaluate(prog, world, seed, ledger, REFERENCE_LIMITS)
                ref = original(world, seed)
                self.assertEqual(ledger.attempted_interventions, world["budget"])
                self.assertEqual(ledger.succeeded_interventions, world["budget"])
                self.assertTrue(actual.history == ref.history)
                self.assertLessEqual(
                    max(
                        abs(x - y)
                        for a, b in zip(actual.predictions, ref.predictions, strict=True)
                        for x, y in zip(a, b, strict=True)
                    ),
                    1e-4,
                )
                self.assertTrue(abs(actual.score - ref.score) <= 0.05)

    def test_integrity(self) -> None:
        hashes = host.integrity_hashes(("public",), (0, 1, 2))
        self.assertTrue(host.verify_integrity_hashes(hashes, dict(hashes)))
        with self.assertRaisesRegex(host.InvalidRun, "INTEGRITY_MISMATCH"):
            host.verify_integrity_hashes(hashes, hashes | {"split": "tampered"})
