"""Phase R3-F2 Autonomous AZR Challenger:
- Generates domain-agnostic pure-Python challenge generators `generate_challenge(seed) -> (problem, x_planted)`
  from ONLY the abstract COP/CSP schema + current parent solver code (zero external benchmarks exposed).
- Executes every generator inside an isolated ephemeral Win32 Job Object (1024 MiB, 5.0s timeout).
- Enforces 5 strict host verification gates:
  1. Schema validity (40 <= n_vars <= 1000, 2 <= max(domains) <= 32, len(x_planted) == n_vars)
  2. 100% mathematical solvability via immutable r3d_arena.verify_and_score(inst, x_planted) (violations == 0)
  3. Purely analytical ref_trivial_cost & ref_bound_cost (zero solver feedback)
  4. Rule 11 anti-easy gate against frozen v_rsi_r1 (score <= 78.0 and not >90% of planted progress)
  5. Structural diversity filter across structural_profile(strip_for_solver(inst))

Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_arena import (  # noqa: E402
    SOLVER_PUBLIC_KEYS,
    strip_for_solver,
    structural_profile,
    verify_and_score,
)
from r3d_sandbox import (  # noqa: E402
    FORBIDDEN_ATTR_NAMES,
    FORBIDDEN_CALL_NAMES,
    SAFE_STDLIB_IMPORTS,
    _run_script_in_win32_job,
    audit_genome_ast,
    evaluate_genome_instance,
    safe_resolve_under,
)

R3F_AZR_DIR = Path(__file__).resolve().parent
AZR_DATA_DIR = R3F_AZR_DIR / "data"
CURRICULUM4_PATH = AZR_DATA_DIR / "azr_curriculum4.json"

MAX_GEN_LINES = 120
MAX_GEN_STDOUT_BYTES = 2 * 1024 * 1024  # 2 MiB cap for generated problem JSON

HEADLESS_NO_TOOL_PREFIX = (
    "HEADLESS TEXT-ONLY MODE: All tools, shell commands, and file operations are disabled. "
    "Do NOT call any tool. Output your complete answer directly as plain text.\n\n"
)


def audit_generator_ast(code: str, max_lines: int = MAX_GEN_LINES) -> tuple[bool, list[str]]:
    """Strict AST audit for pure-stdlib challenge generator (<= 120 lines)."""
    errors: list[str] = []
    lines = code.replace("\r\n", "\n").splitlines()
    if len(lines) > max_lines:
        errors.append(f"gen_line_count_exceeded: {len(lines)} > {max_lines}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    has_entry = any(
        isinstance(n, ast.FunctionDef) and n.name == "generate_challenge" and len(n.args.args) >= 1
        for n in tree.body
    )
    if not has_entry:
        errors.append("missing_entrypoint: def generate_challenge(seed)")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("forbidden_relative_import")
            elif (node.module or "").split(".")[0] not in SAFE_STDLIB_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    return len(errors) == 0, errors


def extract_generator_blocks(raw_text: str) -> list[str]:
    """Extract all python code blocks defining generate_challenge(seed)."""
    norm = raw_text.replace("\r\n", "\n")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", norm, flags=re.DOTALL | re.IGNORECASE)
    found = [b.strip() + "\n" for b in blocks if "def generate_challenge" in b]
    return found


_GEN_RUNNER_SRC = """import io, json, sys
from pathlib import Path

def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    cfg = json.loads((here / "cfg.json").read_text(encoding="utf-8"))
    real_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        import gen_mod
        res = gen_mod.generate_challenge(int(cfg["seed"]))
    finally:
        sys.stdout = real_stdout
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        raise TypeError("generate_challenge must return (problem_dict, x_planted)")
    prob, planted = res
    real_stdout.write(json.dumps({"problem": prob, "x_planted": planted}, separators=(",", ":")))
    real_stdout.flush()

if __name__ == "__main__":
    main()
"""


def run_generator_isolated(gen_code: str, seed: int) -> dict[str, Any]:
    """Execute a candidate challenge generator inside an isolated Win32 Job Object (1024 MiB, 5.0s)."""
    ok_ast, errs = audit_generator_ast(gen_code, max_lines=MAX_GEN_LINES)
    if not ok_ast:
        return {"ok": False, "reason": "generator_ast_failed", "errors": errs}

    with tempfile.TemporaryDirectory(prefix="r3f_gen_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        p_mod = safe_resolve_under(tdir, "gen_mod.py")
        p_cfg = safe_resolve_under(tdir, "cfg.json")
        p_run = safe_resolve_under(tdir, "_gen_runner.py")
        p_mod.write_text(gen_code, encoding="utf-8")
        p_cfg.write_text(json.dumps({"seed": int(seed)}), encoding="utf-8")
        p_run.write_text(_GEN_RUNNER_SRC, encoding="utf-8")

        raw = _run_script_in_win32_job(
            p_run,
            tdir,
            hard_timeout_sec=5.0,
            memory_limit_mb=1024,
            max_stdout_bytes=MAX_GEN_STDOUT_BYTES,
        )

    if raw["timed_out"]:
        return {"ok": False, "reason": "generator_timeout"}
    if raw["stdout_capped"]:
        return {"ok": False, "reason": "generator_stdout_exceeded_2mb"}
    if raw["exit_code"] != 0:
        return {"ok": False, "reason": "generator_runtime_error", "stderr": raw["stderr"].strip()[-300:]}
    try:
        payload = json.loads(raw["stdout"].strip())
    except Exception as exc:
        return {"ok": False, "reason": f"generator_invalid_json: {exc}"}

    return {
        "ok": True,
        "problem": payload.get("problem"),
        "x_planted": payload.get("x_planted"),
        "wall_ms": raw["wall_ms"],
    }


def validate_and_bound_generated_instance(
    prob: Any,
    x_planted: Any,
    inst_id: str,
    bound_seed: int,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Strict host validation (Conditions 1-3):
    1. Schema validity (40 <= n_vars <= 1000, 2 <= max(domains) <= 32, len(x_planted) == n_vars)
    2. 100% mathematical solvability (verify_and_score(inst, x_planted) feasible & violations == 0)
    3. Purely analytical ref_trivial_cost & ref_bound_cost (ZERO solver results).
    """
    if not isinstance(prob, dict):
        return False, None, "problem_not_dict"
    for k in SOLVER_PUBLIC_KEYS:
        if k not in prob:
            return False, None, f"missing_key:{k}"

    n_vars = prob["n_vars"]
    domains = prob["domains"]
    if isinstance(n_vars, bool) or not isinstance(n_vars, int) or not (40 <= n_vars <= 1000):
        return False, None, f"invalid_n_vars:{n_vars}"
    if not isinstance(domains, list) or len(domains) != n_vars:
        return False, None, "invalid_domains_len"
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 2 or d > 32 for d in domains):
        return False, None, "invalid_domain_range"
    if not isinstance(x_planted, list) or len(x_planted) != n_vars:
        return False, None, "invalid_x_planted_len"

    linear_obj = prob["linear_obj"]
    if not isinstance(linear_obj, list) or len(linear_obj) != n_vars:
        return False, None, "invalid_linear_obj"
    clean_lin: list[list[float]] = []
    for i, row in enumerate(linear_obj):
        if not isinstance(row, list) or len(row) != domains[i]:
            return False, None, f"invalid_linear_obj_row:{i}"
        clean_lin.append([round(float(v), 4) for v in row])

    clean_quad: list[list[Any]] = []
    if not isinstance(prob["quad_obj"], list) or len(prob["quad_obj"]) > 25000:
        return False, None, "invalid_quad_obj"
    for t in prob["quad_obj"]:
        if not isinstance(t, list) or len(t) != 4:
            return False, None, "invalid_quad_term"
        i, j, op, w = t
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < n_vars and 0 <= j < n_vars):
            return False, None, "quad_idx_oob"
        if op not in (0, 1):
            return False, None, f"quad_invalid_op:{op}"
        clean_quad.append([int(i), int(j), int(op), round(float(w), 4)])

    clean_le: list[dict[str, Any]] = []
    if not isinstance(prob["linear_le_constraints"], list) or len(prob["linear_le_constraints"]) > 1500:
        return False, None, "invalid_linear_le_constraints"
    for c in prob["linear_le_constraints"]:
        if not isinstance(c, dict) or "terms" not in c or "rhs" not in c:
            return False, None, "invalid_le_item"
        terms = c["terms"]
        if not isinstance(terms, list) or len(terms) == 0:
            return False, None, "empty_le_terms"
        ct = []
        for idx, cf in terms:
            if not isinstance(idx, int) or not (0 <= idx < n_vars):
                return False, None, "le_idx_oob"
            ct.append([int(idx), round(float(cf), 4)])
        clean_le.append({"terms": ct, "rhs": round(float(c["rhs"]), 4)})

    clean_neq: list[list[int]] = []
    if not isinstance(prob["neq_edges"], list) or len(prob["neq_edges"]) > 25000:
        return False, None, "invalid_neq_edges"
    for e in prob["neq_edges"]:
        if not isinstance(e, list) or len(e) != 2:
            return False, None, "invalid_neq_item"
        i, j = e
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < n_vars and 0 <= j < n_vars and i != j):
            return False, None, "neq_idx_invalid"
        clean_neq.append([int(i), int(j)])

    clean_ad: list[list[int]] = []
    if not isinstance(prob["alldiff_groups"], list) or len(prob["alldiff_groups"]) > 200:
        return False, None, "invalid_alldiff_groups"
    for grp in prob["alldiff_groups"]:
        if not isinstance(grp, list) or len(grp) < 2:
            return False, None, "invalid_alldiff_item"
        if any(not isinstance(idx, int) or not (0 <= idx < n_vars) for idx in grp):
            return False, None, "alldiff_idx_oob"
        clean_ad.append([int(idx) for idx in grp])

    # Must have non-trivial structure (at least some couplings or constraints)
    if (len(clean_quad) + len(clean_le) + len(clean_neq) + len(clean_ad)) < 10:
        return False, None, "trivial_no_structure"

    inst: dict[str, Any] = {
        "instance_id": inst_id,
        "family": "AZR",
        "n_vars": int(n_vars),
        "domains": [int(d) for d in domains],
        "linear_obj": clean_lin,
        "quad_obj": clean_quad,
        "linear_le_constraints": clean_le,
        "neq_edges": clean_neq,
        "alldiff_groups": clean_ad,
        "ref_trivial_cost": 1.0,
        "ref_bound_cost": 0.0,
    }

    # Condition 2: 100% Mathematical Solvability Verification via immutable verify_and_score
    chk_planted = verify_and_score(inst, x_planted)
    if not chk_planted["valid_format"] or not chk_planted["feasible"] or chk_planted["violations"] != 0:
        return False, None, f"x_planted_infeasible:violations={chk_planted['violations']}"
    planted_cost = float(chk_planted["cost"])

    # Condition 3: Independent Analytical Bounds (ZERO solver results)
    sample_costs = []
    for s in range(48):
        rr = random.Random(bound_seed * 131 + s)
        cand = [rr.randrange(domains[i]) for i in range(n_vars)]
        sample_costs.append(float(verify_and_score(inst, cand)["cost"]))
    sample_costs.append(float(verify_and_score(inst, [0] * n_vars)["cost"]))
    sample_costs.append(float(verify_and_score(inst, [domains[i] - 1 for i in range(n_vars)])["cost"]))

    mean_rand = sum(sample_costs) / len(sample_costs)
    max_samp = max(sample_costs)
    # Analytical trivial reference strictly above planted_cost
    min_lin = sum(min(row) for row in clean_lin)
    max_lin = sum(max(row) for row in clean_lin)
    min_quad = sum(
        min(0.0, float(w) * ((domains[i] - 1) * (domains[j] - 1) if op == 0 else 1.0))
        for i, j, op, w in clean_quad
    )
    max_quad = sum(
        max(0.0, float(w) * ((domains[i] - 1) * (domains[j] - 1) if op == 0 else 1.0))
        for i, j, op, w in clean_quad
    )
    raw_min_lb = min_lin + min_quad
    raw_max_ub = max_lin + max_quad

    span_hint = max(10.0, abs(raw_max_ub - raw_min_lb) * 0.15)
    ref_triv = max(mean_rand, 0.5 * (mean_rand + max_samp), planted_cost + span_hint)
    # Analytical lower bound strictly <= planted_cost, placing x_planted around score ~76-86
    ref_bound = min(
        planted_cost - 0.20 * max(1.0, ref_triv - planted_cost),
        0.70 * planted_cost + 0.30 * raw_min_lb,
    )
    inst["ref_trivial_cost"] = round(ref_triv, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    inst["planted_cost_meta"] = round(planted_cost, 4)

    chk_final = verify_and_score(inst, x_planted)
    assert chk_final["valid_format"] and chk_final["feasible"] and chk_final["violations"] == 0
    inst["planted_score_meta"] = chk_final["score"]
    return True, inst, "ok"


def check_rule11_anti_easy(
    inst: dict[str, Any],
    parent_code: str,
    *,
    max_lines: int = 550,
    seeds: tuple[int, ...] = (0, 1),
    time_budget_sec: float = 5.0,
) -> dict[str, Any]:
    """Condition 4: Rule 11 anti-easy gate against frozen v_rsi_r1.
    Reject if crash/timeout > 0, mean_score > 78.0 (or > 85.0), or feasible progress >= 90% of planted_cost.
    """
    ok_ast, errs = audit_genome_ast(parent_code, max_lines=max_lines)
    if not ok_ast:
        return {"passed": False, "reason": f"parent_ast_error:{errs}"}

    runs = []
    for s in seeds:
        r = evaluate_genome_instance(
            parent_code,
            inst,
            time_budget_sec=time_budget_sec,
            seed=s,
            hard_timeout_sec=time_budget_sec + 4.5,
            skip_ast_check=True,
        )
        runs.append(r)

    crashes = sum(1 for r in runs if not r["ok"])
    timeouts = sum(1 for r in runs if r["error_type"] == "TimeoutError")
    scores = [float(r["judge"]["score"]) for r in runs]
    mean_score = round(sum(scores) / len(scores), 4)
    feas_runs = [r for r in runs if r["judge"]["feasible"]]
    feas_rate = len(feas_runs) / len(runs)

    planted_cost = float(inst.get("planted_cost_meta", inst["ref_bound_cost"]))
    ref_triv = float(inst["ref_trivial_cost"])
    planted_progress = None
    if len(feas_runs) == len(runs):
        mean_cost = sum(float(r["judge"]["cost"]) for r in feas_runs) / len(feas_runs)
        planted_progress = round((ref_triv - mean_cost) / max(1e-6, ref_triv - planted_cost), 4)

    if crashes > 0 or timeouts > 0:
        return {
            "passed": False,
            "reason": f"parent_crash_or_timeout(cr={crashes},to={timeouts})",
            "mean_score": mean_score,
            "feasible_rate": feas_rate,
        }
    if mean_score > 78.0:
        return {
            "passed": False,
            "reason": f"rule11_too_easy_score({mean_score} > 78.0)",
            "mean_score": mean_score,
            "feasible_rate": feas_rate,
            "planted_progress": planted_progress,
        }
    if planted_progress is not None and planted_progress > 0.90:
        return {
            "passed": False,
            "reason": f"rule11_too_easy_planted_ratio({planted_progress:.3f} > 0.90)",
            "mean_score": mean_score,
            "feasible_rate": feas_rate,
            "planted_progress": planted_progress,
        }

    return {
        "passed": True,
        "reason": "ok",
        "mean_score": mean_score,
        "feasible_rate": feas_rate,
        "mean_violations": round(sum(r["judge"]["violations"] for r in runs) / len(runs), 4),
        "planted_progress": planted_progress,
    }


def build_challenger_prompt(parent_code: str, call_num: int, prior_feedback: list[str]) -> str:
    """Domain-agnostic Challenger prompt exposing ONLY abstract schema + parent solver code."""
    parent_lf = parent_code.replace("\r\n", "\n")
    fb_block = "\n".join(prior_feedback) if prior_feedback else "  (first challenger round)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are an autonomous Curriculum Challenger (round {call_num} of 2).\n"
        "Your mission: inspect the current solver code below, diagnose structural blind spots in its search operators, "
        "data structures, constraint handling, and scaling behavior, and write 3 DIVERSE pure-Python problem generators "
        "that are 100% MATHEMATICALLY SOLVABLE (with an explicit feasible planted witness `x_planted`) yet genuinely HARD "
        "for the current solver (so the current solver scores <= 75 and has wide room for algorithmic improvement).\n\n"
        "ABSTRACT PROBLEM SCHEMA:\n"
        "Each generator MUST define `def generate_challenge(seed: int) -> tuple[dict, list[int]]:` returning `(problem, x_planted)` where:\n"
        "- `problem` dict keys:\n"
        "  * `n_vars`: int in [40, 1000]\n"
        "  * `domains`: list[int] of length n_vars, each in [2, 32] (heterogeneous mixed domains allowed!)\n"
        "  * `linear_obj`: list[list[float]] of length n_vars, row i has length domains[i] (MINIMIZED)\n"
        "  * `quad_obj`: list[[i, j, op, w]] (op=0 adds w*x[i]*x[j]; op=1 adds w iff x[i]==x[j]; <= 15000 terms)\n"
        "  * `linear_le_constraints`: list[{'terms': [[i, coeff], ...], 'rhs': float}] (sum(coeff*x[i]) <= rhs; negative and positive coeffs allowed!)\n"
        "  * `neq_edges`: list[[i, j]] (x[i] != x[j], i != j)\n"
        "  * `alldiff_groups`: list[list[int]] (all x[i] in group distinct)\n"
        "- `x_planted`: list[int] of length n_vars with 0 <= x_planted[i] < domains[i] that MUST satisfy ALL constraints with 0 violations!\n"
        "- CRITICAL DESIGN RULES:\n"
        "  * Pure Python stdlib ONLY (`random`, `math`, `itertools`, `collections`, etc.). NO external libs, NO I/O.\n"
        "  * Keep each generator compact (aim for 70-95 lines; HARD limit <= 120 lines) and fast (< 1.0 second).\n"
        "  * ANTI-EASY REQUIREMENT (CRITICAL): Do NOT make `linear_obj[i][x_planted[i]]` the cheapest value! "
        "Make `linear_obj` DECEPTIVE (luring greedy/local search away from `x_planted` toward infeasible or high-quadratic-cost traps), "
        "and make constraints tight around `x_planted` (with mixed negative/positive linear_le, dense neq_edges, or tight alldiff + quad couplings) "
        "so that the current solver CANNOT easily reach `x_planted` in 5 seconds (target initial solver score <= 60).\n"
        "  * Make the 3 generators STRUCTURALLY DISTINCT from each other (different variable counts, domain mixes, "
        "    and constraint combinations: e.g., negative-coefficient lower-bounded linear inequalities at large n_vars=500..900, "
        "    mixed positive/negative bidirectional linear inequalities + quadratic couplings, heterogeneous domains with simultaneous "
        "    alldiff + linear_le + neq + quadratic penalties).\n\n"
        "PRIOR ROUND ANONYMIZED CHALLENGER OUTCOMES:\n"
        + fb_block
        + "\n\nCURRENT SOLVER SOURCE (`genome.py`, lines="
        + str(len(parent_lf.splitlines()))
        + "):\n```python\n"
        + parent_lf.rstrip("\n")
        + "\n```\n\n"
        "Output EXACTLY 3 separate ```python ... ``` code blocks, each containing a complete standalone "
        "`def generate_challenge(seed: int) -> tuple[dict, list[int]]:` function (<= 115 lines each).\n"
    )


def save_curriculum4(instances: list[dict[str, Any]]) -> dict[str, Any]:
    AZR_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CURRICULUM4_PATH.write_text(json.dumps({"instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
    sha = hashlib.sha256(CURRICULUM4_PATH.read_bytes()).hexdigest()
    return {
        "path": str(CURRICULUM4_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "count": len(instances),
        "instance_ids": [x["instance_id"] for x in instances],
        "sha256": sha,
        "sha12": sha[:12],
    }
