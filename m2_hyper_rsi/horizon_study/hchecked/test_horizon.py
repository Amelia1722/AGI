from __future__ import annotations
import unittest
import ast
from copy import deepcopy
from replay_h import stage_result, read, rows, verify_gate, routes, compare
from bridge import packet
from summarize_h import verify_pack


class HorizonTest(unittest.TestCase):
    def test_frozen(self) -> None:
        r = verify_gate()
        self.assertEqual(r["total"], 172)
        self.assertEqual(r["nonzero"], 47)

    def test_missing(self) -> None:
        q = rows("dev")[:4]
        with self.assertRaises(ValueError):
            packet("x", q[:-1], "x")

    def test_invalid(self) -> None:
        q = deepcopy(rows("dev")[:4])
        arm = q[0]["arm"]
        src = read("dev_code")[arm]
        cid = arm + "/" + str(q[0]["pair"])
        packet(cid, q, src).validate()
        with self.assertRaises(ValueError):
            packet(cid, q, src + " ")
        q[0]["evidence"]["score"] = float("nan")
        with self.assertRaises(ValueError):
            packet(cid, q, src)

    def test_ties(self) -> None:
        arm = stage_result("rep")["arms"]["short"]
        r = compare(arm, arm, 6)
        self.assertEqual(r["wins"], 0)
        self.assertFalse(r["passed"])

    def test_ledger(self) -> None:
        self.assertEqual(stage_result("dev")["ledger"], 36)
        self.assertEqual(stage_result("transfer")["ledger"], 48)

    def test_pack(self) -> None:
        p = verify_pack()
        self.assertTrue(p["step0"]["step0_all_passed"])
        self.assertEqual(sum(v["pairs"] for v in p["weakest"].values()), 48)

    def test_parity(self) -> None:
        def body(src: str) -> str:
            nodes = [
                n
                for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.While)
                and any(
                    isinstance(v, ast.Assign)
                    and ast.unparse(v) == "mode = duration = 0"
                    for v in n.body
                )
            ]
            self.assertEqual(len(nodes), 1)
            return ast.dump(ast.Module(body=nodes[0].body[1:3], type_ignores=[]))

        for a in ["decay", "gate", "adaptive", "uniform"]:
            d = read("dev_code")[a]
            t = read("transfer_code")[a]
            self.assertEqual(body(d), body(t))
            for s in [d, t]:
                self.assertNotIn("TRACE=", s)
                self.assertLessEqual(len(s.splitlines()), 550)

    def test_trace(self) -> None:
        for st, d in routes().items():
            self.assertEqual(d["stale"][1] + d["decay"][1], 0)
            self.assertEqual(d["gate"][6], 0)
            self.assertGreater(sum(d["adaptive"][:2]), 0)
