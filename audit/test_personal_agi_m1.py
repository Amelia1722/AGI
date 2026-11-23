"""NEURO-AIF Personal AGI Milestone 1 Audit Suite (`audit/test_personal_agi_m1.py`).

Verifies Milestone 1 CLI & Unified Orchestrator without modifying any frozen Step 1-5B file:
1. SPEC_PERSONAL_AGI presence & zero `pickle` AST audit across all `app/` and `scripts/clio.py` files.
2. `ProposerRouter` backend discovery, Claude disabled-by-default policy, enable/disable toggle, offline fallback.
3. `WebKnowledgeFalsifier` provenance ranking, contradiction detection, and market-trend extraction (`p_trend`).
4. `DualPreferenceUXMemory` Design + UX/Game-Feel ToM A/B calibration, `p_user x p_trend` blending, D3 sleep,
   zero-pickle `safe_checkpoint` roundtrip, and 1-byte tamper rejection.
5. `PersonalAGIOrchestrator` end-to-end verification across ALL integrated engines (sandbox Python + AST dunder block,
   real OR-Tools optimization + Silent Wrong Objective repair, web RAG contradiction audit, WCAG slide SVG export,
   Flow-Band game playtest, and `scripts/clio.py -p` CLI smoke test!).
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.personal_agi_orchestrator import PersonalAGIOrchestrator
from app.preference_ux_memory import DualPreferenceUXMemory
from app.proposer_router import ProposerRouter
from app.web_knowledge_falsifier import ProvenanceWebDoc, WebKnowledgeFalsifier
from core.solver_dual_falsifier import ConstraintSpec

M1_FILES: tuple[str, ...] = (
    "app/proposer_router.py",
    "app/web_knowledge_falsifier.py",
    "app/preference_ux_memory.py",
    "app/personal_agi_orchestrator.py",
    "scripts/clio.py",
    "audit/test_personal_agi_m1.py",
)


def test_m1_spec_and_zero_pickle_ast() -> None:
    assert (REPO_ROOT / "SPEC_PERSONAL_AGI.md").is_file()
    for rel in M1_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle"


def test_m1_proposer_router_defaults_and_offline_fallback() -> None:
    router = ProposerRouter(offline_only=True)
    statuses = router.discover_backends()
    assert "ollama" in statuses and "codex" in statuses and "agy" in statuses and "claude" in statuses
    # Per user preference: claude MUST be disabled by default!
    assert statuses["claude"].enabled is False
    assert statuses["ollama"].enabled is True
    assert statuses["agy"].enabled is True
    assert statuses["codex"].enabled is True

    assert router.set_backend_enabled("claude", True) is True
    assert router.enabled_backends["claude"] is True
    assert router.set_backend_enabled("claude", False) is True

    res = router.generate("Hello test", tier="fast")
    assert res.ok is True and res.fallback_used is True


def test_m1_web_knowledge_falsifier_contradictions_and_trends() -> None:
    wf = WebKnowledgeFalsifier()
    mock_docs = [
        ProvenanceWebDoc(
            doc_id="old_blog",
            title="UI Design Guide 2021",
            snippet="Dark mode feature is deprecated and not recommended; adoption is 15%.",
            url="https://example-old.test/guide",
            source_domain="example-old.test",
            timestamp_iso="2021-01-10",
            reliability=0.55,
        ),
        ProvenanceWebDoc(
            doc_id="official_2026",
            title="UI Design Guide 2026",
            snippet="Dark mode minimal UI is recommended and active with snappy fast-paced UX; adoption is 82%.",
            url="https://developer.mozilla.org/ui-guide",
            source_domain="developer.mozilla.org",
            timestamp_iso="2026-10-01",
            reliability=0.94,
        ),
    ]
    rep = wf.search_and_audit("UI Design Guide dark mode", mock_docs=mock_docs)
    assert rep.docs[0].doc_id == "official_2026"
    assert len(rep.contradictions) >= 1
    assert rep.contradictions[0].recommended_doc_id == "official_2026"
    assert "theme=1" in rep.trend_signals or "density=0" in rep.trend_signals


def test_m1_dual_preference_ux_memory_sleep_and_safe_checkpoint() -> None:
    mem = DualPreferenceUXMemory(trend_alpha=0.25)
    # Answer 2 EFE A/B questions and verify entropy strictly drops!
    h0 = mem.design_filter.entropy() + mem.ux_filter.entropy()
    for _ in range(3):
        q = mem.propose_most_informative_ab()
        mem.record_ab_choice(q, "b")
    h1 = mem.design_filter.entropy() + mem.ux_filter.entropy()
    assert h1 < h0

    # Blend with market trend signals
    mem.ingest_trend_signals({"theme=1": 0.9, "control_feel=0": 0.8})
    sleep_rep = mem.run_mtca_sleep()
    assert sleep_rep["feedback_logs_cleared"] == 3
    snap0 = mem.snapshot_hash()

    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m1_cp_") as td:
        cp = Path(td) / "m1.safe.ckpt"
        mem.save_checkpoint(cp)
        mem2 = DualPreferenceUXMemory()
        mem2.load_checkpoint(cp)
        assert mem2.snapshot_hash() == snap0

        # 1-byte tamper must raise ValueError!
        raw = bytearray(cp.read_bytes())
        raw[-1] ^= 0xFF
        cp.write_bytes(bytes(raw))
        with pytest.raises(ValueError):
            DualPreferenceUXMemory().load_checkpoint(cp)


def test_m1_orchestrator_all_engines_and_cli_smoke() -> None:
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m1_state_") as td:
        orch = PersonalAGIOrchestrator(state_dir=Path(td), offline_only=True, auto_load_ckpt=False)

        # 1. OS-Isolated Python Sandbox: safe code succeeds, dunder escape is blocked!
        r_ok = orch.run_sandbox_python("print(sum(x*x for x in range(5)))")
        assert r_ok.trace.verified is True and "30" in r_ok.text
        r_bad = orch.run_sandbox_python("print(().__class__.__base__.__subclasses__())")
        assert r_bad.trace.verified is False and r_bad.trace.details.get("blocked_by_shield") is True

        # 2. Real OR-Tools Dual-Falsification (including Silent Wrong Objective repair!)
        spec = ConstraintSpec(
            problem_id="m1_opt_unit",
            problem_type="allocation",
            variables={"x0": (0, 1), "x1": (0, 1), "x2": (0, 1)},
            constraints=[
                {"id": "cap", "kind": "capacity", "group": ["x0", "x1", "x2"], "weights": [3, 3, 3], "max_sum": 6},
                {"id": "mux", "kind": "mutex", "u": "x0", "v": "x1"},
            ],
            objective={"sense": "max", "terms": [["x0", 5], ["x1", 4], ["x2", 6]]},
            solver_backend="ortools",
        )
        r_opt = orch.run_optimization_spec(
            spec,
            noisy_draft=[],
            noisy_objective={"sense": "min", "terms": [["x0", 5], ["x1", 4], ["x2", 6]]},
        )
        assert r_opt.trace.verified is True
        assert r_opt.trace.details["violation_repairs"] >= 1
        assert r_opt.trace.details["objective_value"] == 11

        # 3. Visual WCAG Slide Falsifier + Safe SVG Export + EFE A/B suggestion
        r_sl = orch.handle_message("スライドを作成して: NEURO-AIF 成果報告")
        assert r_sl.trace.route == "slide_falsify" and r_sl.trace.verified is True
        assert r_sl.trace.artifacts and Path(r_sl.trace.artifacts[0]).is_file()
        assert r_sl.suggested_ab is not None
        # Clean up generated test artifact
        Path(r_sl.trace.artifacts[0]).unlink(missing_ok=True)

        # 4. Automated Playtest Game Studio (Godot 4.6 + 60fps HTML5 + preview.png!)
        r_gm = orch.handle_message("ゲームレベルを自動プレイテストで作って")
        assert r_gm.trace.route == "game_studio_m2" and r_gm.trace.verified is True
        assert r_gm.trace.artifacts and Path(r_gm.trace.artifacts[1]).is_file()
        import shutil
        shutil.rmtree(Path(r_gm.trace.artifacts[1]).parent, ignore_errors=True)

        # 5. Sleep & checkpoint persistence
        sl_rep = orch.sleep_and_persist()
        assert Path(sl_rep["checkpoint_path"]).is_file()

    # 6. CLI One-Shot Subprocess Smoke Test (`scripts/clio.py --offline -p "/status"`)
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "scripts" / "clio.py"), "--offline", "-p", "/status"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"CLI smoke failed: {proc.stderr}"
    assert "Personal Memory" in proc.stdout or "ollama" in proc.stdout.lower()
