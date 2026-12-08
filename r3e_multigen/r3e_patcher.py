"""Phase R3-E Strict AlphaEvolve-Style SEARCH/REPLACE Patcher & Step 0 Patch Break Tests.

Eliminates unified_diff line-number mismatch failures while strictly enforcing:
- Unique exact match of every SEARCH block (0 matches or >=2 matches -> reject & rollback)
- Net lines added <= 120 per generation
- Total lines <= 400 (identical in prompt & AST)
- Pure stdlib AST audit via immutable r3d_sandbox.audit_genome_ast
"""
from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_sandbox import audit_genome_ast  # noqa: E402

BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n>>>>>>> REPLACE",
    flags=re.DOTALL,
)


def parse_search_replace_blocks(raw_text: str) -> list[tuple[str, str]]:
    """Extract all (search_text, replace_text) blocks from model output."""
    norm = raw_text.replace("\r\n", "\n")
    return [(m.group(1), m.group(2)) for m in BLOCK_RE.finditer(norm)]


def apply_search_replace_strict(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int = 120,
    max_total_lines: int = 400,
) -> tuple[bool, str, dict[str, Any]]:
    """Apply SEARCH/REPLACE blocks strictly with automatic 1-step rollback on ANY error."""
    parent_lf = parent_code.replace("\r\n", "\n")
    blocks = parse_search_replace_blocks(raw_response_text)
    if not blocks:
        return False, parent_code, {"reason": "no_search_replace_blocks", "blocks_found": 0}

    cur = parent_lf
    for bi, (s_blk, r_blk) in enumerate(blocks, 1):
        if not s_blk.strip():
            return False, parent_code, {"reason": "empty_search_block", "block_idx": bi}
        cnt = cur.count(s_blk)
        if cnt == 0:
            return False, parent_code, {
                "reason": "search_block_not_found",
                "block_idx": bi,
                "search_head": s_blk.splitlines()[0][:120] if s_blk.splitlines() else "",
            }
        if cnt > 1:
            return False, parent_code, {
                "reason": "search_block_ambiguous",
                "block_idx": bi,
                "match_count": cnt,
                "search_head": s_blk.splitlines()[0][:120] if s_blk.splitlines() else "",
            }
        cur = cur.replace(s_blk, r_blk, 1)

    if not cur.endswith("\n"):
        cur += "\n"
    if cur.strip() == parent_lf.strip():
        return False, parent_code, {"reason": "no_op_patch", "blocks_found": len(blocks)}

    parent_lines = parent_lf.splitlines()
    new_lines = cur.splitlines()
    net_add = len(new_lines) - len(parent_lines)

    if net_add > max_net_add:
        return False, parent_code, {
            "reason": "net_add_exceeded",
            "net_add": net_add,
            "max_net_add": max_net_add,
            "blocks_found": len(blocks),
        }
    if len(new_lines) > max_total_lines:
        return False, parent_code, {
            "reason": "max_total_lines_exceeded",
            "total_lines": len(new_lines),
            "max_total_lines": max_total_lines,
            "blocks_found": len(blocks),
        }

    ok_ast, ast_errs = audit_genome_ast(cur, max_lines=max_total_lines)
    if not ok_ast:
        return False, parent_code, {
            "reason": "ast_audit_failed",
            "errors": ast_errs,
            "blocks_found": len(blocks),
        }

    canonical_diff = "".join(
        difflib.unified_diff(
            parent_lf.splitlines(keepends=True),
            cur.splitlines(keepends=True),
            fromfile="parent.py",
            tofile="candidate.py",
        )
    )
    return True, cur, {
        "blocks_applied": len(blocks),
        "parent_lines": len(parent_lines),
        "new_lines": len(new_lines),
        "net_add": net_add,
        "canonical_diff": canonical_diff,
    }


def run_step0_patch_break_tests(v1_code: str) -> dict[str, Any]:
    """4 mandatory Step 0 SEARCH/REPLACE break tests + 1 positive sanity check (0 API calls)."""
    v1_lf = v1_code.replace("\r\n", "\n")
    v1_lines = v1_lf.splitlines()
    tests: dict[str, Any] = {}

    # (1) Unmatched SEARCH block rejected & parent preserved
    p1 = "<<<<<<< SEARCH\nTHIS_LINE_DOES_NOT_EXIST_IN_V1()\n=======\nx = 1\n>>>>>>> REPLACE\n"
    ok1, out1, info1 = apply_search_replace_strict(v1_code, p1)
    tests["test1_unmatched_search_rejected"] = {
        "passed": (not ok1) and (out1 == v1_code) and (info1.get("reason") == "search_block_not_found"),
        "reason": info1.get("reason"),
        "parent_preserved": out1 == v1_code,
    }

    # (2) Ambiguous (multiple-match) SEARCH block rejected & parent preserved
    p2 = "<<<<<<< SEARCH\n    for i in range(n):\n=======\n    for i in range(n): pass\n>>>>>>> REPLACE\n"
    # Find a guaranteed multi-occurrence short line inside v1_lf
    dup_line = None
    for ln in v1_lines:
        if ln.strip() and v1_lf.count(ln) >= 2:
            dup_line = ln
            break
    assert dup_line is not None
    p2 = f"<<<<<<< SEARCH\n{dup_line}\n=======\n{dup_line}  # edited\n>>>>>>> REPLACE\n"
    ok2, out2, info2 = apply_search_replace_strict(v1_code, p2)
    tests["test2_ambiguous_multi_match_rejected"] = {
        "passed": (not ok2) and (out2 == v1_code) and (info2.get("reason") == "search_block_ambiguous"),
        "reason": info2.get("reason"),
        "match_count": info2.get("match_count"),
        "parent_preserved": out2 == v1_code,
    }

    # (3) Total lines > 400 rejected & parent preserved
    unique_head = "\n".join(v1_lines[:3])
    pad_200 = "\n".join(f"_pad_var_{k} = {k}" for k in range(200))
    p3 = f"<<<<<<< SEARCH\n{unique_head}\n=======\n{unique_head}\n{pad_200}\n>>>>>>> REPLACE\n"
    ok3, out3, info3 = apply_search_replace_strict(v1_code, p3, max_net_add=250, max_total_lines=400)
    tests["test3_over_400_lines_rejected"] = {
        "passed": (not ok3) and (out3 == v1_code) and (info3.get("reason") == "max_total_lines_exceeded"),
        "reason": info3.get("reason"),
        "total_lines": info3.get("total_lines"),
        "parent_preserved": out3 == v1_code,
    }

    # (4) AST forbidden import rejected & parent preserved
    p4 = f"<<<<<<< SEARCH\n{unique_head}\n=======\n{unique_head}\nimport os\n>>>>>>> REPLACE\n"
    ok4, out4, info4 = apply_search_replace_strict(v1_code, p4)
    tests["test4_forbidden_import_ast_rejected"] = {
        "passed": (not ok4) and (out4 == v1_code) and (info4.get("reason") == "ast_audit_failed"),
        "reason": info4.get("reason"),
        "errors": info4.get("errors"),
        "parent_preserved": out4 == v1_code,
    }

    # (5) Positive sanity check: valid exact SEARCH/REPLACE applies cleanly
    p5 = f"<<<<<<< SEARCH\n{unique_head}\n=======\n{unique_head}\n# valid_sanity_edit\n>>>>>>> REPLACE\n"
    ok5, out5, info5 = apply_search_replace_strict(v1_code, p5)
    tests["test5_valid_patch_sanity"] = {
        "passed": ok5 and ("# valid_sanity_edit" in out5) and (info5.get("net_add") == 1),
        "net_add": info5.get("net_add"),
    }

    return {"all_passed": all(t["passed"] for t in tests.values()), "tests": tests}
