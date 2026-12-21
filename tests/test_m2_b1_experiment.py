"""B-1b unit contracts. No official runner invocation."""

from __future__ import annotations

from dataclasses import replace
from random import Random
from unittest import TestCase, mock

from scripts.m2_b1 import host_r3h as host
from scripts.m2_b1 import ir_spec as ir
from scripts.m2_b1 import search_arms as arms
from scripts.m2_b1 import wiring_audit as wiring
from scripts.m2_b1 import run_b1b_experiment as runner
from scripts.m2_b1.references import build_ref_classical_ir, original


def simulated(arm: str, seed: int = 0, n: int = 16, d: str = "NORMAL") -> wiring.Trace:
    return wiring.search(
        arm, seed, n, lambda c: float(c.j + 1), ir.BudgetLedger(), arms.Pruning(), d
    )


def disconnected(snapshot: arms.Snapshot, signal: arms.Scores) -> arms.Decision:
    return arms.decide(snapshot, (0.0,) * len(signal))


def scores() -> runner.Report:
    return {
        a: dict(Q_mean=v, eligible=True, mean_sd=1.0, worst=0.0, total_ir_ops=100, N_uniq=5.0)
        for a, v in zip(arms.ARMS, (31.0, 34.0, 35.0, 35.0, 35.0, 80.0), strict=True)
    }


class Experiment(TestCase):
    def test_dag_literal_identity_and_redirect(self) -> None:
        idx = arms.Term("literal", data=2)
        scalar = arms.Term("literal", data=2.0)
        self.assertEqual((idx.kind, scalar.kind), ("I", "S"))
        self.assertNotEqual(idx, scalar)
        self.assertNotEqual(hash(idx), hash(scalar))
        self.assertEqual(len({idx, scalar}), 2)
        new = arms.Term("abs", (scalar,))
        self.assertEqual(arms.redirect(idx, scalar, new), idx)
        self.assertEqual(arms.redirect(idx, idx, new), idx)
        self.assertEqual(arms.redirect(scalar, scalar, new), new)
        rng = Random(42)
        base = arms.initial(rng)
        genes = ((idx, scalar, base[0][2], scalar), *base[1:])
        for _ in range(96):
            child = arms.edit(rng, genes, arms.DAG)
            self.assertEqual(child[0][0].kind, "I")
            arms.lower(child)
        self.assertEqual(arms._cost_bound(arms.Term("field")), 6)

    def test_cse_literal_types(self) -> None:
        b = ir.Builder(14)
        i, s, flag = b.const(0), b.const(0.0), b.const(False)
        idx = b("to_var_idx", i, 11)
        val = b("if_else", flag, s, b("float", i))
        step = b.finish(*range(10), idx, val)
        base = arms.lower(arms.initial(Random(0)))
        normalized = ir.normalize_ir_program(replace(base, step_body=step))
        ir.validate_ir_program(normalized, ir.B1B_FROZEN_LIMITS)
        self.assertEqual(normalized.step_body, ir._canonical_block(step, 14))
        literals = [(n.op, type(n.literal)) for n in normalized.step_body.nodes
                    if n.literal is not None]
        self.assertCountEqual(literals, [("I", int), ("S", float), ("B", bool)])

    def test_multigeneration_typed_fuzz(self) -> None:
        edits = 0
        for arm in arms.ARMS:
            for seed in range(8):
                rng = Random(seed)
                if arm not in arms.FEEDBACK:
                    stream = arms.proposals(arm, seed, ir.BudgetLedger(), arms.Pruning())
                    for _ in range(128):
                        ir.validate_ir_program(next(stream).program, ir.B1B_FROZEN_LIMITS)
                    continue
                genes = arms.initial(rng)
                for generation in range(96):
                    donor = arms.initial(rng) if arm == arms.AST and generation % 2 else None
                    genes = arms.edit(rng, genes, arm, donor)
                    self.assertEqual(genes[0][0].kind, "I")
                    ir.validate_ir_program(arms.lower(genes), ir.B1B_FROZEN_LIMITS)
                    edits += 1
        self.assertGreaterEqual(edits, 2000)

    def test_non_contact(self) -> None:
        self.assertTrue(host.audit_b1_non_contact())

    def test_cse_dead_let(self) -> None:
        base = simulated(arms.RANDOM).best.program
        nodes = (
            ir.Node("S", literal=1.0),
            ir.Node("abs", (0,)),
            ir.Node("abs", (0,)),
            ir.Node("let", (14,)),
            ir.Node("mul", (13, 15)),
        )
        output = replace(base, predict_query=ir.Block(nodes, (16, 15)))
        clean = arms.checked(output)
        self.assertEqual(len(clean.predict_query.nodes), 2)
        self.assertEqual(clean.predict_query.nodes[1].args, (12, 12))
        self.assertEqual(clean, arms.checked(clean))
        with self.assertRaisesRegex(ValueError, "GENERATOR_INVALID_CANDIDATE"):
            arms.checked(replace(base, predict_query=ir.Block((), (99, 0))))

    def test_shared_limits(self) -> None:
        limits = ir.B1B_FROZEN_LIMITS
        self.assertEqual(limits, ir.Limits((48, 144, 48), 32768, 200000))
        for arm in arms.ARMS:
            for c in simulated(arm).candidates:
                self.assertEqual(c.program, ir.normalize_ir_program(c.program))
                ir.validate_ir_program(c.program, limits)
                self.assertGreaterEqual(runner.structure(c.program)["sharing_ratio"], 1)

    def test_normalized_classical(self) -> None:
        p = arms.checked(build_ref_classical_ir())
        self.assertEqual(p, arms.checked(p))
        for world in runner.support_prefix()[:2]:
            for seed in (0, 1):
                a = host.evaluate(p, world, seed, limits=ir.B1B_FROZEN_LIMITS)
                b = original(world, seed)
                self.assertTrue(a.history == b.history)
                self.assertLessEqual(
                    max(
                        abs(i - j)
                        for x, y in zip(a.predictions, b.predictions, strict=True)
                        for i, j in zip(x, y, strict=True)
                    ),
                    1e-4,
                )
                self.assertTrue(abs(a.score - b.score) <= 0.05)

    def test_zero_external_wiring(self) -> None:
        with (
            mock.patch.object(host, "score_predictions") as judge,
            mock.patch.object(host, "simulate_scm_sample") as sim,
        ):
            for arm in arms.ARMS:
                t = simulated(arm)
                seq = tuple(c.sha for c in t.candidates)
                cells = wiring.inspect_trace(t, 0, sequences=(seq, seq, seq))
                self.assertEqual(wiring.aggregate_cells(cells), "WIRING_PASS", arm)
                if arm not in arms.FEEDBACK:
                    bad = wiring.inspect_trace(t, 0, sequences=(seq, seq, seq[::-1]))
                    self.assertEqual(wiring.aggregate_cells(bad), "WIRING_FAIL")
            judge.assert_not_called()
            sim.assert_not_called()

    def test_search_disconnected(self) -> None:
        for arm in arms.FEEDBACK:
            t = simulated(arm)
            cells = wiring.inspect_trace(t, 0, disconnected)
            self.assertTrue(
                all(c.status == "CELL_PASS" for c in cells if c.process == wiring.FINAL)
            )
            self.assertTrue(
                all(c.status == "CELL_FAIL" for c in cells if c.process == wiring.SEARCH)
            )
            self.assertEqual(wiring.aggregate_cells(cells), "WIRING_FAIL")

    def test_ties_and_precedence(self) -> None:
        t = wiring.search(arms.AST, 0, 16, lambda _: 1.0, ir.BudgetLedger(), arms.Pruning())
        cells = wiring.inspect_trace(t, 0)
        self.assertTrue(all(c.status == "CELL_INCONCLUSIVE" for c in cells))
        self.assertEqual(wiring.aggregate_cells(cells), "WIRING_INCONCLUSIVE")
        cells.append(wiring.Cell(1, "CONST", wiring.FINAL, 1, 0))
        self.assertEqual(wiring.aggregate_cells(cells), "WIRING_FAIL")
        self.assertEqual(wiring.transform((1.0, 0.0, 1.0), "SHUFFLE"), (0.0, 1.0, 1.0))
        self.assertEqual(wiring.select_id((0.0, 0.0, 0.0)), 0)

    def test_effect_rejects_only_final_improvement(self) -> None:
        # Same synthetic true scores at every generation in all three conditions.
        t = simulated(arms.AST, 0, 128)

        def trial(k: int, d: str) -> wiring.Trace:
            return replace(t, selected=wiring.select_id(wiring.transform(t.truth, d)))

        result = wiring.audit(arms.AST, trial)
        self.assertEqual(len(result.cells), 24)
        self.assertEqual(result.wiring, "WIRING_PASS")
        self.assertEqual(result.effect, "EFFECT_FAIL")

    def test_parity(self) -> None:
        worlds = [dict(budget=2)] * 4
        good = ir.BudgetLedger(
            synthesized_candidates=128,
            actual_world_evals=512,
            attempted_interventions=1024,
            succeeded_interventions=1024,
        )
        runner.verify_parity(good, worlds)
        for name in (
            "synthesized_candidates",
            "invalid_candidates",
            "skipped_or_cached_evals",
            "actual_world_evals",
            "attempted_interventions",
            "succeeded_interventions",
            "internal_probe_calls",
        ):
            with self.assertRaises(RuntimeError):
                runner.verify_parity(replace(good, **{name: getattr(good, name) + 1}), worlds)

    def test_partial_discard(self) -> None:
        c = simulated(arms.RANDOM).best
        ev = runner.Evaluation([{"budget": 1}] * 4, ir.BudgetLedger())

        def stub(*args: object) -> host.Result:
            if ev.ledger.actual_world_evals:
                raise ir.OpsLimitExceeded()
            ev.ledger.actual_world_evals += 1
            ev.ledger.attempted_interventions += 1
            ev.ledger.succeeded_interventions += 1
            return host.Result((), (), 0.0, 1)

        with mock.patch.object(host, "evaluate", side_effect=stub):
            with self.assertRaisesRegex(RuntimeError, "PARITY_BROKEN"):
                ev(c)
        self.assertEqual(ev.progress, [])
        with self.assertRaisesRegex(ValueError, "GENERATOR_INVALID_CANDIDATE"):
            ev(replace(c, sha="bad"))
        self.assertEqual(ev.ledger.invalid_candidates, 1)

    def test_oe(self) -> None:
        ledger = ir.BudgetLedger()
        pruned = arms.Pruning()
        with (
            mock.patch.object(host, "simulate_scm_sample") as sim,
            mock.patch.object(host, "score_predictions") as judge,
        ):
            stream = arms.enumerate_terms(2, True, ledger, pruned)
            for _ in range(48):
                next(stream)
            self.assertGreater(ledger.internal_probe_calls, 0)
            self.assertGreater(ledger.total_ir_ops, 0)
            self.assertGreater(pruned.removed, 0)
            self.assertLessEqual(len(pruned.pairs), 32)
            rate = arms.false_pruning_rate(pruned, ir.BudgetLedger())
            self.assertTrue(rate is not None and 0 <= rate <= 1)
            sim.assert_not_called()
            judge.assert_not_called()

    def test_aggregation(self) -> None:
        grid = [[[float(i * 10 + s + q) for q in range(3)] for s in range(3)] for i in range(8)]
        result = runner.aggregate(grid, 1, 1.0, True)
        self.assertEqual(result["Q_mean"], 37.0)
        self.assertEqual(result["Q_w"], [i * 10 + 2 for i in range(8)])
        self.assertAlmostEqual(result["mean_sd"], (2 / 3) ** 0.5)
        with self.assertRaises(ValueError):
            runner.aggregate(grid[:-1], 1, 1.0, True)

    def test_stops(self) -> None:
        data = scores()
        for a in arms.CANDIDATES:
            data[a]["eligible"] = False
        self.assertEqual(runner.select(data), "NO_SURVIVING_SYNTHESIS_ARM")
        data[arms.SA]["Q_mean"] = 31.9
        self.assertEqual(runner.select(data), "WEAK_BASELINE_INVALID")
        data = scores()
        data[arms.RANDOM]["eligible"] = False
        self.assertEqual(runner.select(data), "WEAK_BASELINE_INVALID")

    def test_tiebreaks(self) -> None:
        self.assertEqual(runner.select(scores()), arms.DAG)
        for key, better in (("mean_sd", 0.0), ("worst", 2.0), ("total_ir_ops", 99), ("N_uniq", 4)):
            data = scores()
            data[arms.ENUM][key] = better
            self.assertEqual(runner.select(data), arms.ENUM)
        data = scores()
        data[arms.ENUM]["Q_mean"] = 35.8
        data[arms.AST]["Q_mean"] = 35.4
        self.assertEqual(runner.select(data), arms.AST)
