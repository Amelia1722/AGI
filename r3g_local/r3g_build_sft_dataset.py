"""Phase R3-G0 SFT Dataset Builder (Strictly Non-Overlapping Function-Scope SEARCH/REPLACE Pairs):
- Sources ONLY verified pre-Retry-1 Train evolutions:
  1. R3-D:       sandbox_outputs/r3d_evolve/v0.py -> v_rsi.py
  2. R3-E R1:    sandbox_outputs/r3e_multigen/retry1/v1.py -> step1.py -> step2.py -> v_rsi_r1.py
  3. R3-F2 P0:   sandbox_outputs/r3f_azr/proto/v_rsi_r1_parent.py -> direct_step1.py -> direct_step2.py
                 sandbox_outputs/r3f_azr/proto/v_rsi_r1_parent.py -> modular_step2.py
- ZERO exposure to:
  * stage_r3f2_azr_proto_r1_seed0.json / proto_r1/* / azr_curriculum4_r1.json
  * holdout16_sealed.json / holdout16_hard_sealed.json / external_diag12.json / external_holdout12_sealed.json / tasks_r2f_frozen.json
- Decomposes each verified transition into atomic AST-function / logical-block SEARCH/REPLACE hunks
  (30-140 line focused target slice + anonymized train telemetry -> 1-2 strict SEARCH/REPLACE blocks),
  mechanically verifying uniqueness & patch applicability on every single pair.
- Output: sandbox_outputs/r3g_local/stage_r3g0_sft_dataset.jsonl
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3E_DIR = REPO_ROOT / "r3e_multigen"
for _p in (str(REPO_ROOT), str(R3E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly offline HF cache
_LOCAL_HF = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
os.environ["HF_HOME"] = str(_LOCAL_HF)
os.environ["HF_HUB_CACHE"] = str(_LOCAL_HF / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from r3e_patcher import apply_search_replace_strict  # noqa: E402

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3g_local"
DATASET_PATH = OUT_DIR / "stage_r3g0_sft_dataset.jsonl"
DATASET_META_PATH = OUT_DIR / "stage_r3g0_sft_dataset_meta.json"

MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

R3G_SYSTEM_PROMPT = (
    "You are a precise Python discrete-optimization solver engineer.\n"
    "Given anonymized execution telemetry and a focused target code slice from `genome.py`, "
    "emit 1 to 2 strict SEARCH/REPLACE patch blocks that improve algorithmic performance.\n"
    "STRICT FORMAT RULES:\n"
    "- Every SEARCH block MUST copy exact contiguous lines verbatim from the target slice (no line numbers, no ellipses).\n"
    "- Pure Python stdlib ONLY (no external packages, no os/sys/subprocess/open/eval/exec/getattr).\n"
    "- Keep net added lines within the stated budget and total file length <= max_lines.\n"
    "- Output ONLY valid SEARCH/REPLACE block(s):\n"
    "<<<<<<< SEARCH\n"
    "<exact lines from target slice>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE"
)


def format_function_scope_prompt(
    *,
    target_label: str,
    target_code: str,
    telemetry_summary: str,
    parent_lines: int,
    max_lines: int,
    allowed_net_add: int,
    parent_stmts: int,
    preserve_modules: list[str] | None = None,
) -> str:
    """Unified function-scope prompt template shared 1:1 between SFT training and L0/L1 inference."""
    mod_note = ""
    if preserve_modules:
        mod_note = (
            f"- MUST preserve all {len(preserve_modules)} reusable top-level modules "
            f"({', '.join(preserve_modules)}, each >= 15 AST nodes and called at >= 2 sites).\n"
        )
    return (
        f"TARGET SCOPE: {target_label}\n"
        "BUDGET & CONTRACT:\n"
        f"- Parent file: {parent_lines}/{max_lines} lines | allowed net add <= {allowed_net_add} lines | parent AST stmts = {parent_stmts}\n"
        "- Entrypoint `solve(problem, time_budget_sec, seed) -> list[int]` must remain valid, crash-free, and within time budget.\n"
        + mod_note
        + "\nANONYMIZED EXECUTION TELEMETRY:\n"
        + telemetry_summary.strip()
        + f"\n\nFOCUSED TARGET CODE SLICE (`{target_label}`, {len(target_code.splitlines())} lines):\n"
        "```python\n"
        + target_code.rstrip("\n")
        + "\n```\n\n"
        "Emit ONLY 1-2 strict SEARCH/REPLACE block(s) editing lines inside the target slice above.\n"
    )


def count_ast_stmts(code: str) -> int:
    return sum(1 for n in ast.walk(ast.parse(code)) if isinstance(n, ast.stmt))


def _locate_logical_scopes(code: str) -> list[dict[str, Any]]:
    """Partition a solver file into named AST function / logical block scopes (1-indexed inclusive line ranges)."""
    lines = code.replace("\r\n", "\n").splitlines()
    n_lines = len(lines)
    tree = ast.parse("\n".join(lines))
    scopes: list[dict[str, Any]] = []

    solve_fn = None
    top_helpers: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "solve":
                solve_fn = node
            elif node.name != "_eval_state":
                top_helpers.append(node)

    if top_helpers:
        s0 = min(f.lineno for f in top_helpers)
        e0 = max(f.end_lineno or f.lineno for f in top_helpers)
        scopes.append({"label": "top_level_helpers", "start": s0, "end": e0})

    if solve_fn is None:
        return [{"label": "module", "start": 1, "end": n_lines}]

    nested_fns = [n for n in solve_fn.body if isinstance(n, ast.FunctionDef)]
    if not nested_fns:
        scopes.append({"label": "solve_body", "start": solve_fn.lineno, "end": solve_fn.end_lineno or n_lines})
        return scopes

    first_nested = min(f.lineno for f in nested_fns)
    if first_nested > solve_fn.lineno + 1:
        scopes.append({"label": "solve_setup", "start": solve_fn.lineno, "end": first_nested - 1})

    for fn in nested_fns:
        scopes.append({"label": fn.name, "start": fn.lineno, "end": fn.end_lineno or fn.lineno})

    last_nested_end = max(f.end_lineno or f.lineno for f in nested_fns)
    if last_nested_end < (solve_fn.end_lineno or n_lines):
        scopes.append({"label": "main_restart_loop", "start": last_nested_end + 1, "end": solve_fn.end_lineno or n_lines})

    return scopes


def _extract_focused_slice(lines: list[str], hunk_start_0: int, hunk_end_0: int, scope: dict[str, Any]) -> tuple[str, int, int]:
    """Return a clean 30-85 line focused slice centered on the changed hunk within its logical scope."""
    n = len(lines)
    sc_s = max(0, scope["start"] - 1)
    sc_e = min(n, scope["end"])
    sc_len = sc_e - sc_s

    if 30 <= sc_len <= 78:
        s, e = sc_s, sc_e
    elif sc_len < 30:
        pad = (36 - sc_len) // 2 + 2
        s = max(0, sc_s - pad)
        e = min(n, max(sc_e + pad, s + 34))
        s = max(0, min(s, e - 34))
    else:
        h_len = max(1, hunk_end_0 - hunk_start_0)
        win = min(78, max(44, h_len + 24))
        mid = (hunk_start_0 + hunk_end_0) // 2
        s = max(sc_s, mid - win // 2)
        e = min(sc_e, s + win)
        s = max(sc_s, e - win)
        s = min(s, max(0, hunk_start_0 - 4))
        e = max(e, min(n, hunk_end_0 + 4))
        if e - s > 88:
            e = min(n, s + 88)
    return "\n".join(lines[s:e]), s, e


def _build_unique_sr_block(
    parent_lines: list[str],
    child_lines: list[str],
    i1: int,
    i2: int,
    j1: int,
    j2: int,
    slice_s: int,
    slice_e: int,
) -> tuple[str, int, int] | None:
    """Build a unique SEARCH/REPLACE block with minimal exact surrounding context inside [slice_s, slice_e]."""
    parent_full = "\n".join(parent_lines)
    slice_text = "\n".join(parent_lines[slice_s:slice_e])

    for ctx in (2, 3, 4, 5, 6, 8):
        s_lo = max(slice_s, i1 - ctx)
        s_hi = min(slice_e, i2 + ctx)
        pre_ctx = parent_lines[s_lo:i1]
        post_ctx = parent_lines[i2:s_hi]
        search_lines = parent_lines[s_lo:s_hi]
        replace_lines = pre_ctx + child_lines[j1:j2] + post_ctx

        if not search_lines:
            continue
        search_str = "\n".join(search_lines)
        replace_str = "\n".join(replace_lines)
        if search_str == replace_str:
            return None
        if len(search_lines) > 45 or len(replace_lines) > 75:
            continue
        if parent_full.count(search_str) == 1 and slice_text.count(search_str) == 1:
            block = f"<<<<<<< SEARCH\n{search_str}\n=======\n{replace_str}\n>>>>>>> REPLACE"
            return block, s_lo, s_hi
    return None


def _group_opcodes_into_hunks(opcodes: list[tuple[str, int, int, int, int]], merge_gap: int = 3) -> list[tuple[int, int, int, int]]:
    """Merge nearby non-equal opcodes into clean atomic edit spans."""
    raw = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in opcodes if tag != "equal"]
    if not raw:
        return []
    merged: list[list[int]] = [list(raw[0])]
    for i1, i2, j1, j2 in raw[1:]:
        prev = merged[-1]
        if i1 - prev[1] <= merge_gap and (i2 - prev[0]) <= 35 and (j2 - prev[2]) <= 60:
            prev[1] = i2
            prev[3] = j2
        else:
            merged.append([i1, i2, j1, j2])
    return [(a, b, c, d) for a, b, c, d in merged]


def _load_anonymized_telemetry_summaries() -> dict[str, str]:
    """Build strictly anonymized numeric Train telemetry summaries (ZERO Hold-out / External / Retry 1)."""
    out: dict[str, str] = {}

    # R3-D Train 4
    p_d = REPO_ROOT / "sandbox_outputs" / "r3d_evolve" / "stage_r3d_step01_train_seed0.json"
    if p_d.exists():
        dd = json.loads(p_d.read_text(encoding="utf-8"))
        v0_ev = dd.get("baseline_v0_eval") or dd.get("v0_eval") or {}
        ms = v0_ev.get("mean_score", 21.0)
        out["r3d"] = (
            f"  aggregate: mean_score@5.0s={ms}, feasibility bottleneck on coupled constraints and quadratic neighborhoods.\n"
            "  diagnosis: slow full-state recomputation and limited escape from local optima."
        )

    # R3-E Retry 1 Train 4 Hard (strictly anonymized C1..C4)
    p_e = REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "stage_r3e_retry1_train_seed0.json"
    if p_e.exists():
        de = json.loads(p_e.read_text(encoding="utf-8"))
        steps = (de.get("arm_rsi_multigen") or de.get("rsi_arm") or {}).get("steps", [])
        base_m = (de.get("parent_v1_eval") or {}).get("mean_score", 21.9)
        out["r3e_s1"] = (
            f"  aggregate: mean_score@5.0s={base_m}, severe feasibility stagnation on high-degree coupled constraints and large domains.\n"
            "  diagnosis: need incremental delta tables, breakout weighting, and stronger repair trajectories."
        )
        s1_m = steps[0].get("eval", {}).get("mean_score", 40.0) if len(steps) >= 1 and isinstance(steps[0].get("eval"), dict) else 40.0
        out["r3e_s2"] = (
            f"  aggregate: mean_score@5.0s={s1_m}, improved feasibility but slow optimization convergence on dense quadratic + inequality tasks.\n"
            "  diagnosis: need fast binary/constraint-specialized loops, structured crossover, and multi-move local polish."
        )
        s2_m = steps[1].get("eval", {}).get("mean_score", 59.7) if len(steps) >= 2 and isinstance(steps[1].get("eval"), dict) else 59.7
        out["r3e_s3"] = (
            f"  aggregate: mean_score@5.0s={s2_m}, feasible on most instances; remaining gap on coupled 2-variable swaps and inequality-aware polish.\n"
            "  diagnosis: refine candidate pair swaps, adaptive penalty scaling, and escape perturbations."
        )

    # R3-F2 Proto Round 0 (strictly azr_curriculum4 — NOT Retry 1 azr_curriculum4_r1!)
    p_f = REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "stage_r3f2_azr_proto_seed0.json"
    if p_f.exists():
        df = json.loads(p_f.read_text(encoding="utf-8"))
        pe = df["step1a_challenger"]["parent_v_rsi_r1_eval"]
        rows = []
        for idx, pp in enumerate(pe["per_problem"], 1):
            sp = pp["structural_profile"]
            rows.append(
                f"  - P{idx}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
                f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']}, alldiff={sp['n_alldiff_groups']} | "
                f"feas={pp['feasible_rate']}, score@5.0s={pp['mean_score']}, viol={pp['mean_violations']}"
            )
        out["r3f2_p0_parent"] = (
            f"  aggregate: mean_score={pe['mean_score']}, feasible={pe['feasible_runs']}/{pe['total_runs']}\n"
            + "\n".join(rows)
        )
        s1_ev = df["step1b_arm_a_direct"]["steps"][0]["eval"]
        rows1 = []
        for idx, pp in enumerate(s1_ev["per_problem"], 1):
            sp = pp["structural_profile"]
            rows1.append(
                f"  - P{idx}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
                f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']} | "
                f"feas={pp['feasible_rate']}, score@5.0s={pp['mean_score']}, viol={pp['mean_violations']}"
            )
        out["r3f2_p0_a1"] = (
            f"  aggregate: mean_score={s1_ev['mean_score']}, feasible={s1_ev['feasible_runs']}/{s1_ev['total_runs']}\n"
            + "\n".join(rows1)
        )

    return out


BANNED_OVERLAP_SUBSTRINGS = (
    "holdout",
    "external_diag",
    "or-library",
    "orlib",
    "dimacs",
    "bqp250",
    "gcol1",
    "mknapcb",
    "scp41",
    "azr_r1",
    "azr_curriculum4_r1",
    "proto_r1",
    "tr_h1",
    "tr_h2",
    "tr_h3",
    "tr_h4",
    "_relink",
    "_pool_add",
    "_conf_vars",
)


def build_dataset() -> dict[str, Any]:
    tels = _load_anonymized_telemetry_summaries()
    transitions: list[dict[str, Any]] = [
        {
            "tid": "R3D_v0_to_v1",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3d_evolve" / "v0.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3d_evolve" / "v_rsi.py",
            "telemetry": tels["r3d"],
            "max_lines": 550,
        },
        {
            "tid": "R3E_v1_to_s1",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1" / "v1.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1" / "step1.py",
            "telemetry": tels["r3e_s1"],
            "max_lines": 550,
        },
        {
            "tid": "R3E_s1_to_s2",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1" / "step1.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1" / "step2.py",
            "telemetry": tels["r3e_s2"],
            "max_lines": 550,
        },
        {
            "tid": "R3E_s2_to_vrsir1",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1" / "step2.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1" / "v_rsi_r1.py",
            "telemetry": tels["r3e_s3"],
            "max_lines": 550,
        },
        {
            "tid": "R3F2P0_parent_to_dir1",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto" / "v_rsi_r1_parent.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto" / "direct_step1.py",
            "telemetry": tels["r3f2_p0_parent"],
            "max_lines": 700,
        },
        {
            "tid": "R3F2P0_dir1_to_dir2",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto" / "direct_step1.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto" / "direct_step2.py",
            "telemetry": tels["r3f2_p0_a1"],
            "max_lines": 700,
        },
        {
            "tid": "R3F2P0_parent_to_mod2",
            "parent": REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto" / "v_rsi_r1_parent.py",
            "child": REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto" / "modular_step2.py",
            "telemetry": tels["r3f2_p0_parent"],
            "max_lines": 550,
        },
    ]

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for tr in transitions:
        p_code = tr["parent"].read_text(encoding="utf-8").replace("\r\n", "\n")
        c_code = tr["child"].read_text(encoding="utf-8").replace("\r\n", "\n")
        p_lines = p_code.splitlines()
        c_lines = c_code.splitlines()
        p_stmts = count_ast_stmts(p_code)
        scopes = _locate_logical_scopes(p_code)

        sm = difflib.SequenceMatcher(None, p_lines, c_lines, autojunk=False)
        hunks = _group_opcodes_into_hunks(sm.get_opcodes(), merge_gap=3)

        # Group hunks by enclosing scope
        scope_hunks: dict[int, list[tuple[int, int, int, int]]] = {}
        for h in hunks:
            i1, i2, j1, j2 = h
            line1 = i1 + 1
            sc_idx = 0
            for idx, sc in enumerate(scopes):
                if sc["start"] <= line1 <= sc["end"]:
                    sc_idx = idx
                    break
            scope_hunks.setdefault(sc_idx, []).append(h)

        for sc_idx, sh_list in sorted(scope_hunks.items()):
            scope = scopes[sc_idx]
            # Group nearby hunks (<= 45 lines apart) into 1-2 block pairs; split distant hunks into single-block pairs
            chunks: list[list[tuple[int, int, int, int]]] = []
            idx_h = 0
            while idx_h < len(sh_list):
                if idx_h + 1 < len(sh_list) and (sh_list[idx_h + 1][1] - sh_list[idx_h][0]) <= 45:
                    chunks.append([sh_list[idx_h], sh_list[idx_h + 1]])
                    idx_h += 2
                else:
                    chunks.append([sh_list[idx_h]])
                    idx_h += 1

            for chunk in chunks:
                h_min = min(h[0] for h in chunk)
                h_max = max(h[1] for h in chunk)
                slice_text, slice_s, slice_e = _extract_focused_slice(p_lines, h_min, h_max, scope)

                blocks: list[str] = []
                used_ranges: list[tuple[int, int]] = []
                for i1, i2, j1, j2 in chunk:
                    built = _build_unique_sr_block(p_lines, c_lines, i1, i2, j1, j2, slice_s, slice_e)
                    if built is None:
                        continue
                    blk, slo, shi = built
                    # Avoid overlapping search windows in a 2-block completion
                    if any(not (shi <= ulo or slo >= uhi) for ulo, uhi in used_ranges):
                        continue
                    blocks.append(blk)
                    used_ranges.append((slo, shi))

                if not blocks:
                    continue

                completion = "\n\n".join(blocks) + "\n"
                net_add = sum(
                    len(b.split("\n=======\n")[1].split("\n>>>>>>> REPLACE")[0].splitlines())
                    - len(b.split("<<<<<<< SEARCH\n")[1].split("\n=======\n")[0].splitlines())
                    for b in blocks
                )
                allowed_add = max(40, net_add + 15)
                max_l = max(tr["max_lines"], len(p_lines) + allowed_add)

                # Mechanically verify patch applies strictly to full parent code!
                ok_apply, _patched_full, pinfo = apply_search_replace_strict(
                    p_code, completion, max_net_add=allowed_add, max_total_lines=max_l
                )
                if not ok_apply:
                    continue

                prompt = format_function_scope_prompt(
                    target_label=f"{scope['label']}",
                    target_code=slice_text,
                    telemetry_summary=tr["telemetry"],
                    parent_lines=len(p_lines),
                    max_lines=tr["max_lines"],
                    allowed_net_add=min(60, max(20, allowed_add)),
                    parent_stmts=p_stmts,
                )

                # Mechanical zero-overlap leak check
                combined_low = (prompt + "\n" + completion).lower()
                overlap_hits = [tok for tok in BANNED_OVERLAP_SUBSTRINGS if tok in combined_low]
                if overlap_hits:
                    raise RuntimeError(f"ZERO-OVERLAP VIOLATION in {tr['tid']}:{scope['label']}: {overlap_hits}")

                sig = hashlib.sha256((prompt + completion).encode("utf-8")).hexdigest()[:16]
                if sig in seen_hashes:
                    continue
                seen_hashes.add(sig)

                records.append(
                    {
                        "id": f"G0_{len(records) + 1:03d}",
                        "source_transition": tr["tid"],
                        "source_parent": str(tr["parent"].relative_to(REPO_ROOT)).replace("\\", "/"),
                        "source_child": str(tr["child"].relative_to(REPO_ROOT)).replace("\\", "/"),
                        "target_scope": scope["label"],
                        "slice_lines": len(slice_text.splitlines()),
                        "num_blocks": len(blocks),
                        "net_add": pinfo.get("net_add", net_add),
                        "system_prompt": R3G_SYSTEM_PROMPT,
                        "prompt": prompt,
                        "completion": completion,
                    }
                )

    # Measure exact token lengths with cached Qwen2.5-Coder-7B-Instruct tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True, trust_remote_code=False)
    prompt_lens: list[int] = []
    comp_lens: list[int] = []
    total_lens: list[int] = []
    for r in records:
        msgs = [
            {"role": "system", "content": r["system_prompt"]},
            {"role": "user", "content": r["prompt"]},
        ]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pl = len(tok.encode(rendered, add_special_tokens=False))
        cl = len(tok.encode(r["completion"], add_special_tokens=False)) + 1
        r["prompt_tokens"] = pl
        r["completion_tokens"] = cl
        r["total_tokens"] = pl + cl
        prompt_lens.append(pl)
        comp_lens.append(cl)
        total_lens.append(pl + cl)

    # Filter out extreme > 2048-token outliers if any to guarantee safe 10 GB VRAM training
    filtered = [r for r in records if r["total_tokens"] <= 2048]
    for idx, r in enumerate(filtered, 1):
        r["id"] = f"G0_{idx:03d}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for r in filtered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ds_sha = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    t_lens = [r["total_tokens"] for r in filtered]
    p_lens = [r["prompt_tokens"] for r in filtered]
    c_lens = [r["completion_tokens"] for r in filtered]

    by_transition: dict[str, int] = {}
    for r in filtered:
        by_transition[r["source_transition"]] = by_transition.get(r["source_transition"], 0) + 1

    meta = {
        "schema_version": "r3g0_sft_dataset_v1",
        "dataset_path": str(DATASET_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "dataset_sha256": ds_sha,
        "dataset_sha12": ds_sha[:12],
        "num_examples": len(filtered),
        "dropped_over_2048_tokens": len(records) - len(filtered),
        "by_transition": by_transition,
        "token_stats": {
            "mean_prompt_tokens": round(sum(p_lens) / max(1, len(p_lens)), 1),
            "mean_completion_tokens": round(sum(c_lens) / max(1, len(c_lens)), 1),
            "mean_total_tokens": round(sum(t_lens) / max(1, len(t_lens)), 1),
            "max_total_tokens": max(t_lens) if t_lens else 0,
            "max_completion_tokens": max(c_lens) if c_lens else 0,
        },
        "zero_overlap_verified": True,
        "excluded_sources_verified": [
            "stage_r3f2_azr_proto_r1_seed0.json",
            "azr_curriculum4_r1.json",
            "proto_r1/*",
            "holdout16_sealed.json",
            "holdout16_hard_sealed.json",
            "external_diag12.json",
            "external_holdout12_sealed.json",
            "tasks_r2f_frozen.json",
        ],
    }
    DATASET_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return meta


if __name__ == "__main__":
    build_dataset()
