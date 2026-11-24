"""NEURO-AIF / CLIO D8② — Canonical One-Command Unified Audit Runner (`audit/run_all_audits.py`).

Unifies:
1. Frozen Step 1–5B immutability audit (`git diff v0.5-step5-pass` across all 39 frozen files).
2. Rapid development gate (`--mode fast`, alias `--mode smoke`): Step 5.5 + D8① + D8③ failure regression bank + fast Step 2a/3a/4a/5a/5b invariants (~60–90s).
3. Full single-process regression (`--mode full`): ALL 12 audit suites covering Step 2A..5B, Step 5.5, D8① ObstructedMaze, D1 Stochastic Noise, and D8③ Failure Regression Bank.
4. Optional machine-readable JSON audit report (`--json-report`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

FROZEN_STEP1_5B_FILES: tuple[str, ...] = (
    "neuro_aif_general_planner.py",
    "test_general_planner_invariants.py",
    "general_continual_c4.py",
    "envs/blackbox_step2_adapter.py",
    "core/checkpoint.py",
    "audit/test_step2a_adapter.py",
    "core/hierarchical_planner.py",
    "step2_benchmark.py",
    "audit/test_step2b_hierarchical.py",
    "world_model/factorized_rssm.py",
    "envs/rgb_minigrid_adapter.py",
    "audit/test_step3a_world_model.py",
    "train_step3_world_model.py",
    "core/rgb_latent_planner.py",
    "world_model/latent_efe_heads.py",
    "step3c_rgb_control_benchmark.py",
    "audit/test_step3c_rgb_control.py",
    "SPEC_STEP3.md",
    "SPEC_STEP4.md",
    "envs/semantic_hint_adapter.py",
    "core/clio_llm_prior.py",
    "step4a_llm_falsification_benchmark.py",
    "audit/test_step4a_llm_prior.py",
    "SPEC_STEP4B.md",
    "envs/continuous_physics_adapter.py",
    "world_model/continuous_mpc.py",
    "step4b_continuous_mpc_benchmark.py",
    "audit/test_step4b_continuous_mpc.py",
    "audit/test_step4b_p0_regression.py",
    "SPEC_STEP5A.md",
    "envs/compound_causal_adapter.py",
    "core/compound_causal_graph.py",
    "step5a_compound_causal_benchmark.py",
    "audit/test_step5a_compound_causal.py",
    "SPEC_STEP5B.md",
    "envs/knowledge_falsification_adapter.py",
    "core/provenance_rag_falsifier.py",
    "step5b_knowledge_falsification_benchmark.py",
    "audit/test_step5b_knowledge_falsification.py",
)

FAST_SUITES: tuple[str, ...] = (
    "audit/test_personal_agi_m3_10k.py",
    "audit/test_personal_agi_m3_kb.py",
    "audit/test_personal_agi_m2.py",
    "audit/test_personal_agi_m1.py",
    "audit/test_step6c_showcase.py",
    "audit/test_step7_law_discovery.py",
    "audit/test_step6b_tool_solver.py",
    "audit/test_step6a_tom_preference.py",
    "audit/test_failure_regression_bank.py",
    "audit/test_step55_unified_integration.py",
    "audit/test_step5b_knowledge_falsification.py",
    "audit/test_step5a_compound_causal.py",
    "audit/test_step4a_llm_prior.py",
    "audit/test_step3a_world_model.py",
    "audit/test_step2a_adapter.py",
)

EXTERNAL_SUITES: tuple[str, ...] = (
    "audit/test_crafter_benchmark.py",
)

FULL_SUITES: tuple[str, ...] = (
    "audit/test_personal_agi_m3_10k.py",
    "audit/test_personal_agi_m3_kb.py",
    "audit/test_personal_agi_m2.py",
    "audit/test_personal_agi_m1.py",
    "audit/test_step6c_showcase.py",
    "audit/test_step7_law_discovery.py",
    "audit/test_step6b_tool_solver.py",
    "audit/test_step6a_tom_preference.py",
    "audit/test_failure_regression_bank.py",
    "audit/test_step55_unified_integration.py",
    "audit/test_obstructed_maze_compound.py",
    "audit/test_step5b_knowledge_falsification.py",
    "audit/test_step5a_compound_causal.py",
    "audit/test_step4b_p0_regression.py",
    "audit/test_step4b_continuous_mpc.py",
    "audit/test_step4a_llm_prior.py",
    "audit/test_step3c_rgb_control.py",
    "audit/test_step3a_world_model.py",
    "audit/test_step2a_adapter.py",
    "audit/test_step2b_hierarchical.py",
)


def check_frozen_git_diff(tag: str = "v0.5-step5-pass") -> tuple[int, list[str]]:
    """Verify zero modifications to all 39 frozen Step 1-5B files relative to `tag`."""
    cmd = ["git", "diff", "--name-only", tag, "--", *FROZEN_STEP1_5B_FILES]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"[ERROR] git diff failed: {proc.stderr.strip()}", file=sys.stderr)
        return int(proc.returncode), []
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if changed:
        print(f"[FAIL] Frozen Step 1-5B files modified vs {tag}:", file=sys.stderr)
        for path in changed:
            print(f"  - {path}", file=sys.stderr)
        return 1, changed
    print(f"[PASS] All {len(FROZEN_STEP1_5B_FILES)} frozen Step 1-5B files are unmodified vs {tag}.")
    return 0, []


def _git_head_short() -> str:
    proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def run_pytest(suites: list[str]) -> tuple[int, float]:
    seen: set[str] = set()
    existing: list[str] = []
    for s in suites:
        norm = s.replace("\\", "/")
        if norm not in seen and (REPO_ROOT / norm).is_file():
            seen.add(norm)
            existing.append(norm)
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "pytest", "-v", "-p", "no:cacheprovider", *existing]
    print(f"[RUN] {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return int(proc.returncode), float(time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEURO-AIF / CLIO Unified One-Command Audit Runner (D8②).")
    parser.add_argument(
        "--mode",
        choices=("fast", "smoke", "full", "frozen"),
        default="fast",
        help="fast/smoke (rapid invariants + failure bank), full (all 12 suites), or frozen (git diff only).",
    )
    parser.add_argument(
        "--extra",
        nargs="*",
        default=[],
        help="Additional pytest paths to prepend.",
    )
    parser.add_argument(
        "--tag",
        default="v0.5-step5-pass",
        help="Git baseline tag for frozen-file immutability verification.",
    )
    parser.add_argument(
        "--include-external",
        action="store_true",
        help="Include third-party external benchmark suites (e.g. audit/test_crafter_benchmark.py).",
    )
    parser.add_argument(
        "--json-report",
        default=None,
        help="Optional output path for structured JSON audit report.",
    )
    args = parser.parse_args(argv)

    rc_frozen, changed = check_frozen_git_diff(args.tag)
    report: dict[str, Any] = {
        "mode": args.mode,
        "git_head": _git_head_short(),
        "frozen_tag": args.tag,
        "frozen_count": len(FROZEN_STEP1_5B_FILES),
        "frozen_modified": changed,
        "frozen_ok": rc_frozen == 0,
        "pytest_rc": None,
        "elapsed_sec": 0.0,
    }
    if rc_frozen != 0 or args.mode == "frozen":
        if args.json_report:
            Path(args.json_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return rc_frozen

    base = list(FAST_SUITES if args.mode in ("fast", "smoke") else FULL_SUITES)
    if args.include_external:
        base = list(EXTERNAL_SUITES) + base
    suites = list(args.extra) + base
    rc_test, elapsed = run_pytest(suites)
    report["suites"] = suites
    report["pytest_rc"] = rc_test
    report["elapsed_sec"] = round(elapsed, 2)
    if args.json_report:
        Path(args.json_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return rc_test


if __name__ == "__main__":
    raise SystemExit(main())
