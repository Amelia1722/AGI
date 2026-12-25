"""Phase M3 Idle Autonomous Exploration Loop (SPEC_NEURO_RSI.md §0.5 & §6.2).

During idle cycles (when no user prompt is active), the partner:
1. Prioritizes unverified hypotheses / repair-pattern probes by epistemic uncertainty & falsification value.
2. Executes deterministic isolated verification (`run_hard_refutation` or `verify_factual_premise_claims`).
3. Irreversibly stores verified facts & empirically verified bug->repair priors into a sequentially
   SHA-256 hash-chained JSON knowledge store (`knowledge_store.json`), and records counterexamples
   for refuted hypotheses.
4. Actively feeds verified repair priors (`get_verified_repair_priors`) and verified premise cache
   (`lookup_verified_premise`) downstream into `AutonomousPartnerV1`.
5. Supports live zero-byte runtime execution verification against M2-v4 modality-free modules
   while honestly documenting M2's deferred status (AUDIT §5.78 NO-GO).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from m3_partner.ast_repair import diagnose_counterexamples, generate_ast_repair_candidates
from m3_partner.falsification_router import (
    run_hard_refutation,
    verify_factual_premise_claims,
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Default general-purpose Python invariant & repair-pattern self-probes executed during idle cycles.
# Note: These use tiny textbook synthetic probes completely disjoint from benchmark tasks; the explorer
# discovers and verifies which generic AST mutation families resolve which counterexample diagnostic tags.
DEFAULT_IDLE_HYPOTHESES: list[dict[str, Any]] = [
    {
        "hyp_id": "idle_probe_empty_guard_invariant",
        "kind": "repair_pattern_probe",
        "description": "Verify whether `empty_guard` AST mutation resolves empty-input IndexError crashes",
        "uncertainty": 0.95,
        "falsification_value": 1.4,
        "spec": {
            "entry_fn": "first_tagged",
            "buggy_code": "def first_tagged(xs, tag):\n    return [xs[0], tag]\n",
            "expected_family": "empty_guard",
            "test_cases": [
                {"args": [[7, 8], "ok"], "expected": [7, "ok"]},
                {"args": [[], "ok"], "expected": []},
            ],
        },
    },
    {
        "hyp_id": "idle_probe_sort_guard_invariant",
        "kind": "repair_pattern_probe",
        "description": "Verify whether `sort_guard` AST mutation resolves unsorted-input median selection failures",
        "uncertainty": 0.92,
        "falsification_value": 1.35,
        "spec": {
            "entry_fn": "middle_ranked",
            "buggy_code": (
                "def middle_ranked(xs):\n"
                "    return xs[len(xs) // 2]\n"
            ),
            "expected_family": "sort_guard",
            "test_cases": [
                {"args": [[9, 1, 5]], "expected": 5},
                {"args": [[20, 4, 12]], "expected": 12},
            ],
        },
    },
    {
        "hyp_id": "idle_probe_compare_op_boundary",
        "kind": "repair_pattern_probe",
        "description": "Verify whether `compare_op` AST mutation resolves strict-vs-inclusive upper-limit boundary mismatches",
        "uncertainty": 0.90,
        "falsification_value": 1.3,
        "spec": {
            "entry_fn": "count_at_most",
            "buggy_code": (
                "def count_at_most(xs, lim):\n"
                "    c = 0\n"
                "    for x in xs:\n"
                "        if x < lim:\n"
                "            c += 1\n"
                "    return c\n"
            ),
            "expected_family": "compare_op",
            "test_cases": [
                {"args": [[3, 6, 9], 6], "expected": 2},
                {"args": [[4, 4], 4], "expected": 2},
            ],
        },
    },
    {
        "hyp_id": "idle_probe_bool_const_polarity",
        "kind": "repair_pattern_probe",
        "description": "Verify whether `bool_const` AST mutation resolves inverted boolean return polarity",
        "uncertainty": 0.88,
        "falsification_value": 1.25,
        "spec": {
            "entry_fn": "all_positive",
            "buggy_code": (
                "def all_positive(xs):\n"
                "    for x in xs:\n"
                "        if x <= 0:\n"
                "            return True\n"
                "    return True\n"
            ),
            "expected_family": "bool_const",
            "test_cases": [
                {"args": [[1, 2, 3]], "expected": True},
                {"args": [[1, 0, 3]], "expected": False},
            ],
        },
    },
    {
        "hyp_id": "idle_probe_arith_off_by_one",
        "kind": "repair_pattern_probe",
        "description": "Verify whether `arith_const` AST mutation resolves off-by-one integer boundary errors",
        "uncertainty": 0.87,
        "falsification_value": 1.25,
        "spec": {
            "entry_fn": "count_pairs",
            "buggy_code": "def count_pairs(xs):\n    return max(0, len(xs) - 1) - 1\n",
            "expected_family": "arith_const",
            "test_cases": [
                {"args": [[10, 20, 30]], "expected": 2},
                {"args": [[5, 6]], "expected": 1},
            ],
        },
    },
    {
        "hyp_id": "idle_probe_builtin_swap_min_max",
        "kind": "repair_pattern_probe",
        "description": "Verify whether `builtin_swap` AST mutation resolves min/max floor-clamping polarity errors",
        "uncertainty": 0.86,
        "falsification_value": 1.2,
        "spec": {
            "entry_fn": "raise_floor",
            "buggy_code": "def raise_floor(xs, lo):\n    return [min(x, lo) for x in xs]\n",
            "expected_family": "builtin_swap",
            "test_cases": [
                {"args": [[-3, 2, 8], 0], "expected": [0, 2, 8]},
            ],
        },
    },
    {
        "hyp_id": "idle_probe_false_latency_claim",
        "kind": "constraint_check",
        "description": "Refute claim that cubic loop over N=80 stays under 50k ops",
        "uncertainty": 0.82,
        "falsification_value": 1.2,
        "spec": {
            "premise_checks": [
                {"kind": "le", "lhs": 80 * 80 * 80, "rhs": 50000, "label": "cubic_ops_budget"},
            ]
        },
    },
    {
        "hyp_id": "idle_probe_rpc_timeout_invariant",
        "kind": "constraint_check",
        "description": "Verify RPC latency 120 ms stays within 250 ms interactive budget",
        "uncertainty": 0.70,
        "falsification_value": 1.1,
        "spec": {
            "premise_checks": [
                {"kind": "le", "lhs": 120, "rhs": 250, "label": "interactive_rpc_budget_ms"},
            ]
        },
    },
]


class IdleAutonomousExplorer:
    """Deterministic idle-time epistemic explorer with SHA-256 chained knowledge persistence."""

    def __init__(self, store_path: str | Path | None = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        self.queue: list[dict[str, Any]] = []
        self.verified_knowledge: list[dict[str, Any]] = []
        self.refuted_counterexamples: list[dict[str, Any]] = []
        self.chain_head: str = "IDLE_GENESIS"
        self.cycles_executed: int = 0
        self._seen_ids: set[str] = set()
        self._premise_cache: dict[str, dict[str, Any]] = {}
        if self.store_path is not None and self.store_path.exists():
            self.load(self.store_path)

    def add_hypothesis(self, hypothesis: dict[str, Any]) -> bool:
        """Enqueue an unverified hypothesis if not already explored or queued."""
        hyp_id = str(hypothesis.get("hyp_id", "")).strip()
        if not hyp_id:
            raise ValueError("hypothesis must contain a non-empty 'hyp_id'")
        if hyp_id in self._seen_ids or any(q["hyp_id"] == hyp_id for q in self.queue):
            return False
        kind = str(hypothesis.get("kind", ""))
        if kind not in ("code_invariant", "constraint_check", "repair_pattern_probe"):
            raise ValueError(f"Unsupported hypothesis kind: {kind!r}")
        uncertainty = max(0.0, min(1.0, float(hypothesis.get("uncertainty", 0.5))))
        falsification_value = max(0.0, min(2.0, float(hypothesis.get("falsification_value", 1.0))))
        entry = {
            "hyp_id": hyp_id,
            "kind": kind,
            "description": str(hypothesis.get("description", "")),
            "uncertainty": uncertainty,
            "falsification_value": falsification_value,
            "spec": dict(hypothesis.get("spec") or {}),
        }
        self.queue.append(entry)
        return True

    def _select_next_index(self) -> int:
        best_idx = 0
        best_key: tuple[float, str] = (-1.0, "")
        for idx, item in enumerate(self.queue):
            score = float(item["uncertainty"]) * float(item["falsification_value"])
            if score > best_key[0] or (
                abs(score - best_key[0]) <= 1e-12 and (best_key[1] == "" or item["hyp_id"] < best_key[1])
            ):
                best_idx = idx
                best_key = (score, item["hyp_id"])
        return best_idx

    def _verify_hypothesis(self, hyp: dict[str, Any]) -> dict[str, Any]:
        kind = hyp["kind"]
        spec = hyp["spec"]
        if kind == "code_invariant":
            res = run_hard_refutation(
                str(spec.get("code", "")),
                str(spec.get("entry_fn", "")),
                list(spec.get("test_cases") or []),
                timeout_sec=float(spec.get("timeout_sec", 4.0)),
            )
            return {
                "verified": bool(res["all_passed"]),
                "mode": "EXACT_REFUTATION",
                "counterexamples": res["counterexamples"],
                "learned_repair_rules": [],
            }
        if kind == "repair_pattern_probe":
            # Empirically test: (1) buggy_code fails with counterexample diagnostic tags,
            # (2) a mutant in `expected_family` passes all test_cases -> promote verified (tag -> family) rule!
            code = str(spec["buggy_code"])
            entry_fn = str(spec["entry_fn"])
            cases = list(spec.get("test_cases") or [])
            exp_fam = str(spec["expected_family"])
            base_res = run_hard_refutation(code, entry_fn, cases)
            if base_res["all_passed"]:
                return {
                    "verified": False,
                    "mode": "EXACT_REFUTATION",
                    "counterexamples": ["base_probe_did_not_fail"],
                    "learned_repair_rules": [],
                }
            diag_tags = diagnose_counterexamples(base_res["counterexamples"], base_res["error"])
            mutants = [m for m in generate_ast_repair_candidates(code) if m["family"] == exp_fam]
            repaired = False
            for m in mutants:
                r = run_hard_refutation(m["code"], entry_fn, cases)
                if r["all_passed"]:
                    repaired = True
                    break
            rules = [{"diagnostic_tag": t, "mutation_family": exp_fam} for t in diag_tags] if repaired else []
            return {
                "verified": repaired and len(rules) > 0,
                "mode": "EXACT_REFUTATION",
                "counterexamples": [] if repaired else base_res["counterexamples"],
                "learned_repair_rules": rules,
            }
        # constraint_check
        res = verify_factual_premise_claims(list(spec.get("premise_checks") or []))
        return {
            "verified": not bool(res["premise_refuted"]),
            "mode": res["mode"],
            "counterexamples": res["contradictions"],
            "learned_repair_rules": [],
        }

    def run_idle_cycles(self, n_cycles: int = 1) -> list[dict[str, Any]]:
        """Execute up to n_cycles autonomous falsification probes during idle time."""
        if not isinstance(n_cycles, int) or isinstance(n_cycles, bool) or n_cycles < 0:
            raise ValueError("n_cycles must be non-negative int")
        outcomes: list[dict[str, Any]] = []
        for _ in range(n_cycles):
            if not self.queue:
                break
            idx = self._select_next_index()
            hyp = self.queue.pop(idx)
            self._seen_ids.add(hyp["hyp_id"])
            verdict = self._verify_hypothesis(hyp)
            self.cycles_executed += 1

            payload = {
                "hyp_id": hyp["hyp_id"],
                "kind": hyp["kind"],
                "description": hyp["description"],
                "prev_hash": self.chain_head,
                "verified": bool(verdict["verified"]),
                "mode": verdict["mode"],
                "counterexamples": verdict.get("counterexamples", []),
                "learned_repair_rules": verdict.get("learned_repair_rules", []),
            }
            rec_hash = _sha256_text(_canonical_json(payload))
            record = dict(payload, record_hash=rec_hash)
            self.chain_head = rec_hash

            if verdict["verified"]:
                self.verified_knowledge.append(record)
            else:
                self.refuted_counterexamples.append(record)
            outcomes.append(record)

        if self.store_path is not None:
            self.save(self.store_path)
        return outcomes

    def get_verified_repair_priors(self) -> dict[str, list[str]]:
        """Downstream query API for `AutonomousPartnerV1`: maps diagnostic_tag -> verified mutation families."""
        priors: dict[str, list[str]] = {}
        for rec in self.verified_knowledge:
            for rule in list(rec.get("learned_repair_rules") or []):
                tag = str(rule.get("diagnostic_tag", ""))
                fam = str(rule.get("mutation_family", ""))
                if tag and fam:
                    priors.setdefault(tag, [])
                    if fam not in priors[tag]:
                        priors[tag].append(fam)
        return priors

    def lookup_verified_premise(self, premise_text: str) -> dict[str, Any] | None:
        key = _sha256_text(str(premise_text or "").strip())
        cached = self._premise_cache.get(key)
        return dict(cached) if cached is not None else None

    def record_premise_result(self, premise_text: str, fact_result: dict[str, Any]) -> None:
        key = _sha256_text(str(premise_text or "").strip())
        self._premise_cache[key] = {
            "premise_refuted": bool(fact_result.get("premise_refuted", False)),
            "has_verifiable_evidence": bool(fact_result.get("has_verifiable_evidence", False)),
            "contradictions": list(fact_result.get("contradictions") or []),
            "verified_ok": list(fact_result.get("verified_ok") or []),
        }

    def verify_chain(self) -> bool:
        """Verify unbroken sequential SHA-256 hash chain over persisted knowledge & refutation records."""
        all_recs = self.verified_knowledge + self.refuted_counterexamples
        if not all_recs:
            return self.chain_head == "IDLE_GENESIS"
        by_prev: dict[str, dict[str, Any]] = {}
        for rec in all_recs:
            prev = str(rec.get("prev_hash", ""))
            if prev in by_prev:
                return False
            by_prev[prev] = rec
        head = "IDLE_GENESIS"
        visited = 0
        while head in by_prev:
            rec = by_prev[head]
            payload = {
                "hyp_id": rec["hyp_id"],
                "kind": rec["kind"],
                "description": rec["description"],
                "prev_hash": rec["prev_hash"],
                "verified": rec["verified"],
                "mode": rec["mode"],
                "counterexamples": rec["counterexamples"],
                "learned_repair_rules": rec.get("learned_repair_rules", []),
            }
            if _sha256_text(_canonical_json(payload)) != rec["record_hash"]:
                return False
            head = rec["record_hash"]
            visited += 1
        return visited == len(all_recs) and head == self.chain_head

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "chain_head": self.chain_head,
            "cycles_executed": self.cycles_executed,
            "verified_knowledge": self.verified_knowledge,
            "refuted_counterexamples": self.refuted_counterexamples,
            "premise_cache": self._premise_cache,
            "pending_queue_size": len(self.queue),
            "chain_valid": self.verify_chain(),
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(p))

    def load(self, path: str | Path) -> None:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        self.chain_head = str(data.get("chain_head", "IDLE_GENESIS"))
        self.cycles_executed = int(data.get("cycles_executed", 0))
        self.verified_knowledge = list(data.get("verified_knowledge") or [])
        self.refuted_counterexamples = list(data.get("refuted_counterexamples") or [])
        self._premise_cache = dict(data.get("premise_cache") or {})
        self._seen_ids = {
            str(r["hyp_id"]) for r in (self.verified_knowledge + self.refuted_counterexamples)
        }
        if not self.verify_chain():
            raise RuntimeError(f"Tampered or corrupted idle knowledge store: {p}")


def check_m2_v4_zero_byte_bridge(
    meta_path: str | Path,
    expected_sha256: str | None = None,
    *,
    run_live_smoke: bool = True,
) -> dict[str, Any]:
    """Zero-byte runtime interoperability check with M2-v4 modality-free MetaFalsifier.

    Executes a live 1-episode smoke via `M3ModalityFreeFalsificationBridge.run_episode()`
    while explicitly recording that Phase M2 G-M2-3 remains conditionally deferred
    (AUDIT §5.78 NO-GO, p=0.3023).
    """
    p = Path(meta_path)
    if not p.exists():
        return {"available": False, "path": str(p), "error": "file_not_found"}
    try:
        from m2_hyper_rsi.m3_partner_adapter import M3ModalityFreeFalsificationBridge
    except ModuleNotFoundError:
        legacy_root = Path(__file__).resolve().parents[1] / "archive" / "m2_legacy_v2_to_v15"
        if legacy_root.is_dir() and str(legacy_root) not in sys.path:
            sys.path.append(str(legacy_root))
        from m2_hyper_rsi.m3_partner_adapter import M3ModalityFreeFalsificationBridge

    bridge = M3ModalityFreeFalsificationBridge(p, expected_sha256=expected_sha256)
    res: dict[str, Any] = {
        "available": True,
        "path": str(p),
        "sha256": bridge.sha256,
        "m2_gate_status": "CONDITIONALLY_DEFERRED_NO_GO_AUDIT_5_78",
        "live_episode_executed": False,
    }
    if run_live_smoke:
        from m2_hyper_rsi.m2_v4_falsification_abi import ModalityFreeActiveEnv

        class _MinimalSmokeEnv(ModalityFreeActiveEnv):
            def __init__(self) -> None:
                self._n = 8
                self._budget = 4

            def world_id(self) -> str:
                return "m3_bridge_smoke"

            def task_meta(self) -> dict[str, Any]:
                return {"n_init_obs": 8, "n_bins": 2, "n_eval_queries": 4}

            def query_budget(self) -> int:
                return self._budget

            def reset(self, seed: int) -> None:
                _ = seed
                self._n = 8

            def synthesize_hypotheses(self, obs_weights: list[float] | None) -> list[dict[str, Any]]:
                _ = obs_weights
                return [
                    {"id": "h0", "complexity": 1.0, "preq_ll_trace": [-0.35] * self._n},
                    {"id": "h1", "complexity": 2.0, "preq_ll_trace": [-0.70] * self._n},
                ]

            def sample_candidate_dists(self, n_candidates: int) -> list[dict[str, Any]]:
                return [
                    {
                        "q_idx": i,
                        "dists_by_hyp": {
                            "h0": [0.8 - 0.05 * (i % 4), 0.2 + 0.05 * (i % 4)],
                            "h1": [0.3 + 0.05 * (i % 4), 0.7 - 0.05 * (i % 4)],
                        },
                    }
                    for i in range(max(1, n_candidates))
                ]

            def execute_active_query(self, q_idx: int) -> None:
                _ = q_idx
                self._n += 1

            def score_posterior_weights(self, hyp_weights: dict[str, float], uncertainty_inflation: float) -> float:
                _ = uncertainty_inflation
                return round(100.0 * float(hyp_weights.get("h0", 0.5)), 2)

        ep = bridge.run_episode(_MinimalSmokeEnv(), seed=0, n_candidates_per_step=4, refit_interval=2)
        res["live_episode_executed"] = True
        res["live_smoke_queries_executed"] = int(ep.get("queries_executed", 0))
        res["live_smoke_score"] = float(ep.get("score", 0.0))
        res["live_smoke_error"] = ";".join(ep.get("rpc_errors") or [])
    return res
