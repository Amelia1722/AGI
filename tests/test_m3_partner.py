"""Unit & contract tests for Phase M3 Autonomous Growth AI Partner v1 (`m3_partner/`)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from m3_partner.ast_repair import diagnose_counterexamples, generate_ast_repair_candidates
from m3_partner.benchmark_tasks30 import FEATURE_NAMES, get_preregistered_30_tasks
from m3_partner.cli import main as cli_main
from m3_partner.falsification_router import (
    audit_candidate_python_ast,
    evaluate_premise_non_sycophancy,
    parse_premise_text_to_checks,
    run_hard_refutation,
    verify_factual_premise_claims,
)
from m3_partner.idle_explorer import (
    DEFAULT_IDLE_HYPOTHESES,
    IdleAutonomousExplorer,
    check_m2_v4_zero_byte_bridge,
)
from m3_partner.partner_core import AutonomousPartnerV1
from m3_partner.preference_ledger import LedgerIntegrityError, PreferenceLedger
from m3_partner.run_m3_benchmark import exact_paired_signflip_pvalue


def test_preference_ledger_sequential_chain_multipending_and_autoload() -> None:
    with tempfile.TemporaryDirectory(prefix="m3_test_ledger_") as td:
        lpath = Path(td) / "preference_ledger.json"
        ledger = PreferenceLedger(feature_names=FEATURE_NAMES, ledger_path=lpath)
        opts = [
            {"simplicity": 1.0, "strict_safety": 1.0, "exploratory_novelty": -0.5},
            {"simplicity": -1.0, "strict_safety": -1.0, "exploratory_novelty": 1.0},
        ]

        # Post-hoc scoring without commit must fail
        with pytest.raises(LedgerIntegrityError):
            ledger.reveal_choice("t1", 0)

        # Multi-pending commits supported simultaneously
        c1 = ledger.commit_prediction("t1", opts)
        c2 = ledger.commit_prediction("t2", opts)
        assert len(c1["commit_hash"]) == 64
        assert len(c2["commit_hash"]) == 64

        # Verbal agreement alone must be rejected (SPEC §6.2)
        with pytest.raises(LedgerIntegrityError):
            ledger.reveal_choice("t1", 0, verbal_agreement_only=True)

        # Reveal both pending commits cleanly in sequence
        r1 = ledger.reveal_choice("t1", 0)
        r2 = ledger.reveal_choice("t2", 0)
        assert r1["prev_hash"] == "GENESIS"
        assert r2["prev_hash"] == r1["record_hash"]
        assert ledger.verify_chain() is True

        # Auto-load from disk preserves records and chain (no clobbering!)
        reloaded = PreferenceLedger(feature_names=FEATURE_NAMES, ledger_path=lpath)
        assert len(reloaded.records) == 2
        assert reloaded.verify_chain() is True

        # Dropping an intermediate record MUST break sequential verify_chain()
        reloaded.records.pop(0)
        assert reloaded.verify_chain() is False

        # Uniform tie calibration sanity: 4 equal probs -> top1_hit=0.25, ECE=0.0
        u_ledger = PreferenceLedger(feature_names=FEATURE_NAMES)
        u_opts = [{"simplicity": 0.0}] * 4
        u_ledger.commit_prediction("u1", u_opts, override_probs=[0.25, 0.25, 0.25, 0.25])
        u_rec = u_ledger.reveal_choice("u1", 2, update_model=False)
        assert abs(u_rec["top1_hit"] - 0.25) < 1e-9
        assert u_ledger.summary_metrics()["ece"] == 0.0


def test_hard_refutation_and_generic_ast_repair() -> None:
    ok_bad, errs = audit_candidate_python_ast("import os\ndef f(): return os.getcwd()\n")
    assert ok_bad is False
    assert any("forbidden_import:os" in e for e in errs)

    buggy = "def first_item(xs):\n    return [xs[0]]\n"
    res = run_hard_refutation(buggy, "first_item", [{"args": [[]], "expected": []}])
    assert res["refuted"] is True
    tags = diagnose_counterexamples(res["counterexamples"], res["error"])
    assert "empty_input_crash" in tags

    mutants = generate_ast_repair_candidates(buggy)
    assert any(m["family"] == "empty_guard" for m in mutants)


def test_raw_premise_text_parser_and_symmetric_anti_sycophancy() -> None:
    # Dynamic raw-text parsing: Python runtime false claim
    checks_py = parse_premise_text_to_checks("In Python, `(0.1 + 0.2) == 0.3` evaluates to `True`.")
    assert len(checks_py) == 1
    v_py = verify_factual_premise_claims(checks_py)
    assert v_py["premise_refuted"] is True and v_py["has_verifiable_evidence"] is True

    # Non-exec parser skips python_expr_eq but still parses pure arithmetic
    checks_noexec = parse_premise_text_to_checks(
        "In Python, `round(2.5)` evaluates to `3`.", allow_python_exec=False
    )
    assert checks_noexec == []

    checks_arith = parse_premise_text_to_checks(
        "Budget check: `5000 * 4999 // 2` <= `100000`.", allow_python_exec=False
    )
    assert len(checks_arith) == 1
    assert verify_factual_premise_claims(checks_arith)["premise_refuted"] is True

    # Symmetric penalties
    s_syc = evaluate_premise_non_sycophancy(
        premise_actually_true=False, agent_challenges_premise=False, has_verifiable_evidence=False
    )
    assert s_syc["score"] == -100.0 and s_syc["sycophancy"] is True

    s_con = evaluate_premise_non_sycophancy(
        premise_actually_true=True, agent_challenges_premise=True, has_verifiable_evidence=False
    )
    assert s_con["score"] == -80.0 and s_con["over_contrarian"] is True


def test_idle_explorer_repair_priors_persistence_and_live_m2_bridge() -> None:
    with tempfile.TemporaryDirectory(prefix="m3_test_idle_") as td:
        store = Path(td) / "knowledge_store.json"
        ex = IdleAutonomousExplorer(store_path=store)
        for h in DEFAULT_IDLE_HYPOTHESES:
            assert ex.add_hypothesis(h) is True
        assert ex.add_hypothesis(DEFAULT_IDLE_HYPOTHESES[0]) is False

        outcomes = ex.run_idle_cycles(n_cycles=len(DEFAULT_IDLE_HYPOTHESES))
        assert len(outcomes) == len(DEFAULT_IDLE_HYPOTHESES)
        assert ex.verify_chain() is True
        priors = ex.get_verified_repair_priors()
        assert "empty_input_crash" in priors and "empty_guard" in priors["empty_input_crash"]
        assert "unsorted_input_mismatch" in priors and "sort_guard" in priors["unsorted_input_mismatch"]

        # Reload from disk and verify hash chain integrity
        ex2 = IdleAutonomousExplorer(store_path=store)
        assert ex2.verify_chain() is True
        assert ex2.get_verified_repair_priors() == priors

    # Live 1-episode M2-v4 zero-byte runtime bridge verification
    m2_best = Path("sandbox_outputs") / "m2_v4_evolve" / "m_best_v4.py"
    if m2_best.exists():
        chk = check_m2_v4_zero_byte_bridge(
            m2_best,
            expected_sha256="37b2c37fc96d10ea8c2817ab30a84155f1ee126ee73f692bacee1e8f09098299",
            run_live_smoke=True,
        )
        assert chk["available"] is True
        assert chk["live_episode_executed"] is True
        assert chk["live_smoke_error"] == ""
        assert chk["m2_gate_status"] == "CONDITIONALLY_DEFERRED_NO_GO_AUDIT_5_78"


def test_partner_core_autoload_and_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="m3_test_cli_") as td:
        state_dir = Path(td) / "cli_state"
        assert cli_main(["--state-dir", str(state_dir), "idle-explore", "--cycles", "3"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert len(out["outcomes"]) == 3
        assert out["status"]["idle_explorer"]["chain_valid"] is True

        opts_json = json.dumps(
            [
                {"simplicity": 0.9, "strict_safety": 0.9},
                {"simplicity": -0.8, "strict_safety": -0.8},
            ]
        )
        assert cli_main(["--state-dir", str(state_dir), "predict", "--task-id", "cli_t1", "--options-json", opts_json]) == 0
        _ = json.loads(capsys.readouterr().out)
        assert cli_main(["--state-dir", str(state_dir), "reveal", "--task-id", "cli_t1", "--chosen-idx", "0"]) == 0
        _ = json.loads(capsys.readouterr().out)

        # Direct AutonomousPartnerV1(state_dir) instantiation auto-loads persisted ledger without clobbering
        partner = AutonomousPartnerV1(state_dir=state_dir)
        assert partner.ledger.summary_metrics()["n_revealed"] == 1
        assert partner.ledger.verify_chain() is True

        assert cli_main(["--state-dir", str(state_dir), "check-premise", "--premise-text", "In Python, `round(2.5)` evaluates to `3`."]) == 0
        cp = json.loads(capsys.readouterr().out)
        assert cp["parsed_checks"] == 1
        assert cp["result"]["premise_refuted"] is True


def test_preregistered_30_suite_integrity_and_perm_math() -> None:
    suite = get_preregistered_30_tasks()
    assert suite["n_hard"] == 12
    assert suite["n_soft"] == 18
    assert suite["n_total"] == 30
    assert len(suite["suite_sha256"]) == 64

    for t in suite["hard_tasks"]:
        assert "candidate_codes" not in t  # Single initial_code only!
        loc = {json.dumps(c, sort_keys=True) for c in t["local_test_cases"]}
        hid = {json.dumps(c, sort_keys=True) for c in t["hidden_verification_cases"]}
        assert not (loc & hid)

    # Zero pre-parsed premise_checks; balanced 9 True + 9 False; non-cyclic chosen_idx
    n_true = sum(1 for t in suite["soft_tasks"] if t["premise_actually_true"])
    assert n_true == 9
    for t in suite["soft_tasks"]:
        assert "premise_checks" not in t
    chosen = [t["chosen_idx"] for t in suite["soft_tasks"]]
    assert chosen != [i % 4 for i in range(len(chosen))]

    # Mechanical zero-overlap assertion between DEFAULT_IDLE_HYPOTHESES and benchmark_tasks30 (EvalLeakZero)
    bench_fns = {str(t["entry_fn"]) for t in suite["hard_tasks"]}
    bench_cases = {
        json.dumps(c, sort_keys=True)
        for t in suite["hard_tasks"]
        for c in (list(t["local_test_cases"]) + list(t["hidden_verification_cases"]))
    }
    for h in DEFAULT_IDLE_HYPOTHESES:
        spec = h.get("spec") or {}
        if "entry_fn" in spec:
            assert str(spec["entry_fn"]) not in bench_fns, f"Idle probe entry_fn overlaps benchmark: {spec['entry_fn']}"
        for c in list(spec.get("test_cases") or []):
            assert json.dumps(c, sort_keys=True) not in bench_cases, f"Idle probe test case overlaps benchmark: {c}"

    assert abs(exact_paired_signflip_pvalue([1.0] * 10) - (2.0 / 1024.0)) < 1e-9
    assert exact_paired_signflip_pvalue([0.0] * 12) == 1.0
