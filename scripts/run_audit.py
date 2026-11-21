"""NEURO-AIF / CLIO Audit Runner (`scripts/run_audit.py`).

Separates rapid development smoke verification (`--mode smoke`, ~30-60s) from
full single-process regression (`--mode full`, all Step 2a..5B+ suites) and
automates frozen-file immutability checks against Git tag `v0.5-step5-pass`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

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

SMOKE_SUITES: tuple[str, ...] = (
    "audit/test_step5b_knowledge_falsification.py",
    "audit/test_step5a_compound_causal.py",
    "audit/test_step4a_llm_prior.py",
    "audit/test_step3a_world_model.py",
    "audit/test_step2a_adapter.py",
)

FULL_SUITES: tuple[str, ...] = (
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


def check_frozen_git_diff(tag: str = "v0.5-step5-pass") -> int:
    """Verify zero modifications to all 39 frozen Step 1-5B files relative to `tag`."""
    cmd = ["git", "diff", "--name-only", tag, "--", *FROZEN_STEP1_5B_FILES]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"[ERROR] git diff failed: {proc.stderr.strip()}", file=sys.stderr)
        return proc.returncode
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if changed:
        print(f"[FAIL] Frozen Step 1-5B files modified vs {tag}:", file=sys.stderr)
        for path in changed:
            print(f"  - {path}", file=sys.stderr)
        return 1
    print(f"[PASS] All {len(FROZEN_STEP1_5B_FILES)} frozen Step 1-5B files are unmodified vs {tag}.")
    return 0


def run_pytest(suites: list[str]) -> int:
    existing = [s for s in suites if (REPO_ROOT / s).is_file()]
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "pytest", "-v", "-p", "no:cacheprovider", *existing]
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEURO-AIF fast smoke vs full audit runner.")
    parser.add_argument(
        "--mode",
        choices=("smoke", "full", "frozen"),
        default="smoke",
        help="smoke (~30s rapid invariants), full (all suites), or frozen (git diff check only).",
    )
    parser.add_argument(
        "--extra",
        nargs="*",
        default=[],
        help="Additional pytest paths to prepend (e.g. audit/test_step55_unified_integration.py).",
    )
    parser.add_argument(
        "--tag",
        default="v0.5-step5-pass",
        help="Git baseline tag for frozen-file immutability verification.",
    )
    args = parser.parse_args(argv)

    rc = check_frozen_git_diff(args.tag)
    if rc != 0 or args.mode == "frozen":
        return rc

    base = list(SMOKE_SUITES if args.mode == "smoke" else FULL_SUITES)
    return run_pytest(list(args.extra) + base)


if __name__ == "__main__":
    raise SystemExit(main())
