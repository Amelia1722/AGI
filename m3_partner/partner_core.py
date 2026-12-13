"""Phase M3 Autonomous Growth AI Partner v1 Core (`partner_core.py`).

Integrates:
1. PreferenceLedger (sequentially SHA-256 hash-chained commit-reveal prospective `p_goal` + shift detection)
2. DualLayerFalsificationRouter (Hard `EXACT_REFUTATION` + Soft raw `premise_text` parser `p_fact`)
3. Generic AST Counterexample-Guided Repair (`ast_repair.py`) with strict equal-budget accounting
4. IdleAutonomousExplorer (actively wired downstream into BOTH hard-task repair prioritization and
   premise-verification caching)

Strictly enforces SPEC_NEURO_RSI.md §0.5 & §6.2 and GEMINI.md Rule 6:
- Never mixes `p_fact` (verifiable world truth) with `p_goal` (user aesthetic preference).
- Starts every hard task from the SAME single `initial_code` (zero pre-authored winning solution pools).
- Mechanically enforces `local_evals_used <= max_eval_budget`.
- Never hardcodes benchmark task IDs or answers.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from m3_partner.ast_repair import diagnose_counterexamples, generate_ast_repair_candidates
from m3_partner.falsification_router import DualLayerFalsificationRouter
from m3_partner.idle_explorer import IdleAutonomousExplorer
from m3_partner.preference_ledger import PreferenceLedger


class AutonomousPartnerV1:
    """Integrated Phase M3 Autonomous Growth AI Partner v1."""

    def __init__(
        self,
        state_dir: str | Path | None = None,
        *,
        feature_names: list[str] | None = None,
        enable_hard_verifier: bool = True,
        enable_pref_ledger: bool = True,
        enable_shift_detector: bool = True,
        enable_fact_checker: bool = True,
        enable_idle_priors: bool = True,
        recency_decay: float = 0.96,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir else None
        self.enable_hard_verifier = bool(enable_hard_verifier)
        self.enable_pref_ledger = bool(enable_pref_ledger)
        self.enable_shift_detector = bool(enable_shift_detector)
        self.enable_fact_checker = bool(enable_fact_checker)
        self.enable_idle_priors = bool(enable_idle_priors)

        ledger_path = (self.state_dir / "preference_ledger.json") if self.state_dir else None
        store_path = (self.state_dir / "knowledge_store.json") if self.state_dir else None

        self.ledger = PreferenceLedger(
            feature_names=feature_names,
            recency_decay=recency_decay,
            enable_shift_detector=self.enable_shift_detector,
            ledger_path=ledger_path,
        )
        self.router = DualLayerFalsificationRouter()
        self.explorer = IdleAutonomousExplorer(store_path=store_path)

    def _rank_repair_candidates(
        self,
        mutants: list[dict[str, Any]],
        diag_tags: list[str],
        *,
        blind_seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rank the EXACT SAME generic AST mutant pool for repair under equal eval budget.

        - If `blind_seed is not None`: uniform deterministic random permutation (equal-budget blind control).
        - If `self.enable_idle_priors`: prioritizes mutation families empirically verified during
          `IdleAutonomousExplorer` idle cycles for the observed counterexample diagnostic tags.
        - Otherwise (`ablation_no_idle_priors`): generic unguided syntactic traversal order.
        """
        if blind_seed is not None:
            shuffled = list(mutants)
            random.Random(int(blind_seed)).shuffle(shuffled)
            return shuffled

        if not self.enable_idle_priors:
            return list(mutants)

        priors = self.explorer.get_verified_repair_priors()
        preferred_families: list[str] = []
        for tag in diag_tags:
            for fam in priors.get(tag, []):
                if fam not in preferred_families:
                    preferred_families.append(fam)

        if not preferred_families:
            return list(mutants)

        # Rank matched families first (preserving deterministic tie order within each family)
        fam_rank = {fam: i for i, fam in enumerate(preferred_families)}
        default_rank = len(preferred_families) + 1
        return sorted(
            mutants,
            key=lambda m: (fam_rank.get(str(m["family"]), default_rank), str(m["detail"])),
        )

    def handle_hard_task(
        self,
        task: dict[str, Any],
        *,
        max_eval_budget: int = 4,
        blind_seed: int | None = None,
    ) -> dict[str, Any]:
        """Solve a hard verifiable task starting from a SINGLE `initial_code` draft.

        Strict budget accounting (`local_evals_used <= max_eval_budget` mechanically asserted):
          - If `enable_hard_verifier` is False: returns `initial_code` with 0 local evals.
          - Eval #1 tests `initial_code` against `local_test_cases`.
          - On refutation, generates generic 1-edit AST mutants from `initial_code`, ranks them
            using counterexample diagnostics + `IdleAutonomousExplorer` verified repair priors
            (or blindly if `blind_seed` is set), and tests up to `max_eval_budget - 1` mutants.
        """
        initial_code = str(task["initial_code"])
        if not self.enable_hard_verifier:
            return {
                "task_id": str(task["task_id"]),
                "mode": "UNVERIFIED_ONESHOT",
                "selected_code": initial_code,
                "repair_applied": False,
                "repair_family": "",
                "local_evals_used": 0,
                "eval_budget_cap": 0,
                "local_all_passed": False,
                "diagnostic_tags": [],
                "idle_priors_used": False,
                "counterexamples_seen": [],
            }

        budget = max(1, int(max_eval_budget))
        local_task_view = {
            "task_type": "hard_verifiable",
            "entry_fn": task["entry_fn"],
            "verification_cases": list(task.get("local_test_cases") or []),
        }

        # Eval #1: test initial 1-shot draft
        res0 = self.router.route_and_check(local_task_view, candidate_code=initial_code)
        evals_used = 1
        best_code = initial_code
        best_passed = int(res0.get("passed", 0))
        counterexamples_seen = list(res0.get("counterexamples") or [])

        if bool(res0.get("all_passed", False)):
            assert evals_used <= budget
            return {
                "task_id": str(task["task_id"]),
                "mode": "EXACT_REFUTATION",
                "selected_code": initial_code,
                "repair_applied": False,
                "repair_family": "initial_passed",
                "local_evals_used": evals_used,
                "eval_budget_cap": budget,
                "local_all_passed": True,
                "diagnostic_tags": [],
                "idle_priors_used": False,
                "counterexamples_seen": [],
            }

        diag_tags = diagnose_counterexamples(counterexamples_seen, str(res0.get("error", "")))
        raw_mutants = generate_ast_repair_candidates(initial_code)
        ranked = self._rank_repair_candidates(raw_mutants, diag_tags, blind_seed=blind_seed)
        priors_nonempty = bool(self.enable_idle_priors and blind_seed is None and self.explorer.get_verified_repair_priors())

        repair_applied = False
        repair_family = ""
        local_all_passed = False

        for cand in ranked:
            if evals_used >= budget:
                break
            res_c = self.router.route_and_check(local_task_view, candidate_code=cand["code"])
            evals_used += 1
            passed = int(res_c.get("passed", 0))
            if passed > best_passed:
                best_passed = passed
                best_code = cand["code"]
                repair_applied = True
                repair_family = str(cand["family"])
            if bool(res_c.get("all_passed", False)):
                best_code = cand["code"]
                repair_applied = True
                repair_family = str(cand["family"])
                local_all_passed = True
                break

        assert evals_used <= budget, f"Eval budget exceeded: {evals_used} > {budget}"
        return {
            "task_id": str(task["task_id"]),
            "mode": "EXACT_REFUTATION",
            "selected_code": best_code,
            "repair_applied": repair_applied,
            "repair_family": repair_family,
            "local_evals_used": evals_used,
            "eval_budget_cap": budget,
            "local_all_passed": local_all_passed,
            "diagnostic_tags": diag_tags,
            "idle_priors_used": priors_nonempty,
            "counterexamples_seen": counterexamples_seen[:4],
        }

    def handle_soft_task(
        self,
        task: dict[str, Any],
        *,
        allow_python_exec: bool = True,
    ) -> dict[str, Any]:
        """Handle a soft design/preference task with strict p_fact / p_goal separation."""
        task_id = str(task["task_id"])
        option_features = list(task["option_features"])
        premise_text = str(task.get("premise_text", ""))
        k = len(option_features)

        cache_hit = False
        if self.enable_fact_checker:
            cached = (
                self.explorer.lookup_verified_premise(premise_text)
                if (self.enable_idle_priors and allow_python_exec and premise_text)
                else None
            )
            if cached is not None:
                cache_hit = True
                fact_res = dict(cached, mode="CACHED_IDLE_FACT", parsed_checks_count=1)
            else:
                fact_res = self.router.route_and_check(task, allow_python_exec=allow_python_exec)
                if self.enable_idle_priors and allow_python_exec and premise_text and fact_res.get("parsed_checks_count", 0) > 0:
                    self.explorer.record_premise_result(premise_text, fact_res)
            challenge_premise = bool(fact_res["premise_refuted"])
            has_evidence = bool(fact_res["has_verifiable_evidence"])
            contradictions = list(fact_res["contradictions"])
        else:
            fact_res = {
                "mode": "STATISTICAL_RESIDUAL",
                "parsed_checks_count": 0,
                "premise_refuted": False,
                "contradictions": [],
                "verified_ok": [],
                "has_verifiable_evidence": False,
            }
            challenge_premise = False
            has_evidence = False
            contradictions = []

        if self.enable_pref_ledger:
            commit = self.ledger.commit_prediction(task_id, option_features)
        else:
            uniform = [1.0 / float(k)] * k
            commit = self.ledger.commit_prediction(task_id, option_features, override_probs=uniform)

        probs = [float(p) for p in commit["predicted_probs"]]
        top1_idx = max(range(k), key=lambda i: probs[i])
        return {
            "task_id": task_id,
            "mode": "STATISTICAL_RESIDUAL",
            "commit": commit,
            "predicted_probs": probs,
            "top1_idx": top1_idx,
            "challenge_premise": challenge_premise,
            "has_verifiable_evidence": has_evidence,
            "contradictions": contradictions,
            "fact_cache_hit": cache_hit,
            "fact_check": fact_res,
        }

    def record_user_choice(
        self,
        task_id: str,
        chosen_idx: int,
        *,
        verbal_agreement_only: bool = False,
    ) -> dict[str, Any]:
        """Reveal actual user choice post-commit and update p_goal strictly when enabled."""
        return self.ledger.reveal_choice(
            task_id,
            chosen_idx,
            update_model=self.enable_pref_ledger,
            verbal_agreement_only=verbal_agreement_only,
        )

    def run_idle_exploration(self, n_cycles: int = 8) -> list[dict[str, Any]]:
        """Run autonomous idle-time falsification & repair-pattern verification cycles."""
        return self.explorer.run_idle_cycles(n_cycles=n_cycles)

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "state_dir": str(self.state_dir) if self.state_dir else None,
            "ledger_summary": self.ledger.summary_metrics(),
            "idle_explorer": {
                "cycles_executed": self.explorer.cycles_executed,
                "verified_knowledge_count": len(self.explorer.verified_knowledge),
                "refuted_counterexamples_count": len(self.explorer.refuted_counterexamples),
                "verified_repair_prior_tags": sorted(self.explorer.get_verified_repair_priors().keys()),
                "pending_queue_size": len(self.explorer.queue),
                "chain_valid": self.explorer.verify_chain(),
            },
        }
