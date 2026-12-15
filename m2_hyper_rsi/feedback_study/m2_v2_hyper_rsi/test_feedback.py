from __future__ import annotations
from dataclasses import replace
import unittest
from contracts import AppendOnlyLedger, ContractViolationError, ImmutableEnvAPI
from feedback import witness
from study_io import make, load, key
from experiment import learn
from graph import search


class Checks(unittest.TestCase):
    def test_alias(self) -> None:
        ledger = AppendOnlyLedger()
        x = {"a": [1]}
        ledger.append(x)
        x["a"][0] = 2
        ledger.snapshot()[0]["record"]["a"][0] = 3
        self.assertEqual(ledger.snapshot()[0]["record"]["a"], [1])

    def test_abstain(self) -> None:
        a = make("I", 0)
        p = a.evaluate(a.get_initial_pool()[2])
        self.assertEqual(p.disclosure.crash_count, 0)
        self.assertEqual(len(p.trajectory["cases"]), 8)

    def test_nonfinite(self) -> None:
        a = make("I", 0)
        p = a.evaluate(a.get_initial_pool()[0])
        with self.assertRaises(ContractViolationError):
            replace(p, trajectory={"bad": [float("inf")]}).validate()

    def test_assignment(self) -> None:
        raw = dict(
            n_vars=2,
            domains=[2, 2],
            linear_le_constraints=[dict(terms=[[0, 1]], rhs=0)],
            neq_edges=[[0, 1]],
            alldiff_groups=[[0, 1]],
        )
        self.assertTrue(witness(raw, [0, 1])["feasible"])
        self.assertEqual(witness(raw, [1, 1])["collisions"], 2)
        self.assertEqual(witness(raw, [1, 0])["linear"], 1)
        with self.assertRaises(ContractViolationError):
            witness(raw, [2, 0])

    def test_missing(self) -> None:
        a = make("E", 0)
        self.assertFalse(a.verify_formal(a.get_initial_pool()[0])["checked"])

    def test_edges(self) -> None:
        d = load("design")
        self.assertEqual(learn(d["data"], True), d["plans"][1])
        self.assertNotEqual(load("edits")["plans"]["edit2"], d["plans"][1])

    def test_replay(self) -> None:
        a = make("I", 311)
        env = ImmutableEnvAPI(a, 24, 60)
        out = search(env, 24, 311, load("edits")["plans"]["edit2"])
        r = load("next_I_311_edit2")
        self.assertEqual(out.best_candidate_id, r["output"]["best_candidate_id"])
        self.assertEqual(key(a._genomes), key(r["genomes"]))
        self.assertEqual(env.ledger_records(), r["ledger"])
