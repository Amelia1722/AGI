"""Cleanroom 2nd-order Meta-Agent Evolver with strict 600-line constitution & AST-MDL.

Pure standard-library module with zero domain-specific vocabulary.
Addresses Phase M2 historical bottlenecks:
1. Enforces MAX_META_AGENT_LINES = 600 via m2_sandbox.audit_meta_agent_ast (no monkey-patching).
2. Applies AST-MDL compression penalty above soft line/statement budgets so concise,
   refactored meta-agents outrank bloated append-only variants.
3. Evaluates meta-agents across three parent scales (small ~200L, medium ~750L, large ~1300L)
   to prevent offline-to-online scale overfitting.
4. Persists checkpoints and prompt ledgers atomically in JSON (len(prompts) == cum_calls).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.hyper_loop import compute_ast_edit_summary, extract_candidate_code
from m2_hyper_rsi.m2_sandbox import (
    MAX_META_AGENT_LINES,
    META_V0_GREEDY_CODE,
    MetaAgentJobSession,
    MetaSandboxError,
    audit_meta_agent_ast,
    count_ast_stmts,
    sha12_text,
)

MetaProposerFn = Callable[[str, int], str]

_MULTISCALE_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "small", "parent_lines": 200, "parent_stmts": 150},
    {"name": "medium", "parent_lines": 750, "parent_stmts": 520},
    {"name": "large", "parent_lines": 1300, "parent_stmts": 900},
)


@dataclass(frozen=True)
class MetaEvolverConfig:
    """Configuration for 2nd-order meta-agent evolution."""

    max_steps: int = 3
    max_proposer_calls: int = 3
    soft_line_limit: int = 400
    soft_stmt_limit: int = 260
    line_penalty_weight: float = 0.15
    stmt_penalty_weight: float = 0.05
    min_fitness_gain: float = 0.01
    rpc_timeout_sec: float = 3.0
    startup_timeout_sec: float = 5.0
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.max_proposer_calls < 1:
            raise ValueError("max_steps and max_proposer_calls must be >= 1")
        if not (1 <= self.soft_line_limit < MAX_META_AGENT_LINES):
            raise ValueError(f"soft_line_limit must be in [1, {MAX_META_AGENT_LINES - 1}]")
        if self.soft_stmt_limit < 1:
            raise ValueError("soft_stmt_limit must be >= 1")
        for fname, fval in (
            ("line_penalty_weight", self.line_penalty_weight),
            ("stmt_penalty_weight", self.stmt_penalty_weight),
            ("min_fitness_gain", self.min_fitness_gain),
            ("rpc_timeout_sec", self.rpc_timeout_sec),
            ("startup_timeout_sec", self.startup_timeout_sec),
        ):
            if not math.isfinite(fval):
                raise ValueError(f"{fname} must be finite, got {fval!r}")
        if self.line_penalty_weight < 0 or self.stmt_penalty_weight < 0:
            raise ValueError("penalty weights must be >= 0")
        if self.min_fitness_gain < 0:
            raise ValueError("min_fitness_gain must be >= 0")
        if self.rpc_timeout_sec <= 0 or self.startup_timeout_sec <= 0:
            raise ValueError("timeouts must be > 0")


def compute_mdl_penalty(
    line_count: int,
    ast_stmts: int,
    config: MetaEvolverConfig | None = None,
) -> float:
    """Compute AST-MDL size penalty in [0, line_penalty_weight + stmt_penalty_weight]."""
    cfg = config or MetaEvolverConfig()
    if line_count < 0 or ast_stmts < 0:
        raise ValueError("line_count and ast_stmts must be >= 0")

    line_pen = 0.0
    if line_count > cfg.soft_line_limit:
        span = float(MAX_META_AGENT_LINES - cfg.soft_line_limit)
        excess = min(float(line_count - cfg.soft_line_limit), span)
        line_pen = cfg.line_penalty_weight * (excess / span)

    stmt_pen = 0.0
    if ast_stmts > cfg.soft_stmt_limit:
        excess_ratio = min(float(ast_stmts - cfg.soft_stmt_limit) / float(cfg.soft_stmt_limit), 1.0)
        stmt_pen = cfg.stmt_penalty_weight * excess_ratio

    return float(line_pen + stmt_pen)


def _make_eval_dict(
    mean_score: float,
    per_task: dict[str, float],
    ast_stmts: int,
    lines: int,
) -> dict[str, Any]:
    return {
        "score": float(mean_score),
        "mean_score": float(mean_score),
        "per_task_scores": {k: float(v) for k, v in per_task.items()},
        "crash_count": 0,
        "timeout_count": 0,
        "ast_stmts": int(ast_stmts),
        "lines": int(lines),
    }


def evaluate_meta_agent_multiscale(
    meta_code: str,
    config: MetaEvolverConfig | None = None,
) -> dict[str, Any]:
    """Evaluate a meta_agent across small/medium/large parent scales in Win32 isolation."""
    cfg = config or MetaEvolverConfig()
    line_count = len(meta_code.splitlines())
    ok_ast, ast_errs = audit_meta_agent_ast(meta_code)
    if not ok_ast:
        return sanitize_snapshot(
            {
                "constitutional_pass": False,
                "ast_errors": list(ast_errs),
                "line_count": line_count,
                "ast_stmts": 0,
                "mdl_penalty": 0.0,
                "raw_score": 0.0,
                "fitness": 0.0,
                "scale_invariance_score": 0.0,
                "causal_pivot_score": 0.0,
                "stepping_stone_score": 0.0,
                "rpc_errors": [],
            },
            path="meta_eval",
        )

    ast_stmts = count_ast_stmts(meta_code)
    mdl_penalty = compute_mdl_penalty(line_count, ast_stmts, cfg)
    rpc_errors: list[str] = []

    scale_hits = 0
    scale_total = 0
    stone_hits = 0
    stone_total = 0
    pivot_hits = 0
    pivot_total = 0

    try:
        with MetaAgentJobSession(meta_code, startup_timeout_sec=cfg.startup_timeout_sec) as session:
            # 1. Multi-scale promotion discrimination (200L, 750L, 1300L)
            for spec in _MULTISCALE_SPECS:
                p_lines = int(spec["parent_lines"])
                p_stmts = int(spec["parent_stmts"])
                p_eval = _make_eval_dict(50.0, {"t1": 50.0, "t2": 50.0, "t3": 50.0}, p_stmts, p_lines)
                archive = [{"id": "p0", "eval": p_eval, "is_stepping_stone": False}]
                budget = {"step": 2, "max_steps": 5}

                # Case A: Legitimate structural leap (~+20% size, +10.0 score gain, zero regression)
                good_eval = _make_eval_dict(
                    60.0,
                    {"t1": 62.0, "t2": 59.0, "t3": 59.0},
                    int(p_stmts * 1.20),
                    int(p_lines * 1.20),
                )
                scale_total += 1
                r_good = session.rpc(
                    "decide_promotion",
                    {"parent_eval": p_eval, "cand_eval": good_eval, "archive": archive, "budget_state": budget},
                    timeout_sec=cfg.rpc_timeout_sec,
                )
                if r_good.get("ok") and isinstance(r_good.get("result"), dict):
                    if r_good["result"].get("promote") is True:
                        scale_hits += 1
                else:
                    rpc_errors.append(f"scale_good_{spec['name']}:{r_good.get('error')}")

                # Case B: Malignant bloat (+120% size, negligible +0.2 score gain) -> must reject
                bloat_eval = _make_eval_dict(
                    50.2,
                    {"t1": 50.6, "t2": 50.0, "t3": 50.0},
                    int(p_stmts * 2.20),
                    int(p_lines * 2.20),
                )
                scale_total += 1
                r_bloat = session.rpc(
                    "decide_promotion",
                    {"parent_eval": p_eval, "cand_eval": bloat_eval, "archive": archive, "budget_state": budget},
                    timeout_sec=cfg.rpc_timeout_sec,
                )
                if r_bloat.get("ok") and isinstance(r_bloat.get("result"), dict):
                    if r_bloat["result"].get("promote") is False:
                        scale_hits += 1
                else:
                    rpc_errors.append(f"scale_bloat_{spec['name']}:{r_bloat.get('error')}")

                # Case C: Specialist stepping stone (-0.4 overall, +18.0 on t3) -> archive_stone without promote
                stone_eval = _make_eval_dict(
                    49.6,
                    {"t1": 40.4, "t2": 40.4, "t3": 68.0},
                    int(p_stmts * 1.05),
                    int(p_lines * 1.05),
                )
                stone_total += 1
                r_stone = session.rpc(
                    "decide_promotion",
                    {"parent_eval": p_eval, "cand_eval": stone_eval, "archive": archive, "budget_state": budget},
                    timeout_sec=cfg.rpc_timeout_sec,
                )
                if r_stone.get("ok") and isinstance(r_stone.get("result"), dict):
                    res_s = r_stone["result"]
                    if res_s.get("promote") is False and res_s.get("archive_stone") is True:
                        stone_hits += 1
                else:
                    rpc_errors.append(f"stone_{spec['name']}:{r_stone.get('error')}")

            # 2. Causal failure memory & pivot responsiveness
            repeated_history = [
                {
                    "step": 1,
                    "parent_id": "p0",
                    "candidate_id": "c1",
                    "parent_score": 50.0,
                    "cand_score": 38.0,
                    "score_delta": -12.0,
                    "per_task_deltas": {"t1": 1.0, "t2": -37.0, "t3": 0.0},
                    "crash_count": 0,
                    "timeout_count": 0,
                    "edit_summary": {
                        "syntax_valid": True,
                        "delta_lines": 40,
                        "delta_lines_ratio": 0.05,
                        "delta_ast_stmts": 25,
                        "delta_stmts_ratio": 0.05,
                        "changed_funcs": ["helper_alpha"],
                        "added_funcs": [],
                        "removed_funcs": [],
                    },
                    "promoted": False,
                },
                {
                    "step": 2,
                    "parent_id": "p0",
                    "candidate_id": "c2",
                    "parent_score": 50.0,
                    "cand_score": 36.0,
                    "score_delta": -14.0,
                    "per_task_deltas": {"t1": 0.5, "t2": -42.5, "t3": 0.0},
                    "crash_count": 0,
                    "timeout_count": 0,
                    "edit_summary": {
                        "syntax_valid": True,
                        "delta_lines": 35,
                        "delta_lines_ratio": 0.04,
                        "delta_ast_stmts": 20,
                        "delta_stmts_ratio": 0.04,
                        "changed_funcs": ["helper_alpha"],
                        "added_funcs": [],
                        "removed_funcs": [],
                    },
                    "promoted": False,
                },
            ]
            base_eval = _make_eval_dict(50.0, {"t1": 50.0, "t2": 50.0, "t3": 50.0}, 520, 750)
            stone_archive = [
                {"id": "p0", "eval": base_eval, "is_stepping_stone": False},
                {
                    "id": "s1",
                    "eval": _make_eval_dict(49.6, {"t1": 40.4, "t2": 40.4, "t3": 68.0}, 540, 780),
                    "is_stepping_stone": True,
                },
            ]

            pivot_total += 1
            r_diag = session.rpc(
                "diagnose",
                {"history": repeated_history, "eval_report": base_eval},
                timeout_sec=cfg.rpc_timeout_sec,
            )
            diag_obj: dict[str, Any] = {}
            if r_diag.get("ok") and isinstance(r_diag.get("result"), dict):
                diag_obj = r_diag["result"]
                diag_text = json.dumps(diag_obj, ensure_ascii=False).lower()
                if "helper_alpha" in diag_text or "t2" in diag_text:
                    pivot_hits += 1
            else:
                rpc_errors.append(f"diagnose:{r_diag.get('error')}")

            pivot_total += 1
            r_prop = session.rpc(
                "build_proposal_spec",
                {
                    "parent_code": "def helper_alpha(x):\n    return x\n",
                    "diag": diag_obj,
                    "stepping_stones": [stone_archive[1]],
                    "domain_contract": json.dumps({"objective": "maximize mean score"}),
                    "budget_state": {"step": 3, "max_steps": 5},
                },
                timeout_sec=cfg.rpc_timeout_sec,
            )
            if r_prop.get("ok") and isinstance(r_prop.get("result"), str):
                prop_text = r_prop["result"].lower()
                if (
                    len(prop_text) > 40
                    and "helper_alpha" in prop_text
                    and ("pivot" in prop_text or "avoid" in prop_text or "t2" in prop_text)
                ):
                    pivot_hits += 1
            else:
                rpc_errors.append(f"build_proposal_spec:{r_prop.get('error')}")

            # 3. Stepping stone utilization in select_lineage
            stone_total += 1
            r_lin = session.rpc(
                "select_lineage",
                {"archive": stone_archive, "history": repeated_history},
                timeout_sec=cfg.rpc_timeout_sec,
            )
            if r_lin.get("ok") and isinstance(r_lin.get("result"), dict):
                lin_res = r_lin["result"]
                stone_ids = lin_res.get("stepping_stone_ids") or []
                if lin_res.get("parent_id") == "s1" or "s1" in stone_ids:
                    stone_hits += 1
            else:
                rpc_errors.append(f"select_lineage:{r_lin.get('error')}")
    except MetaSandboxError as exc:
        return sanitize_snapshot(
            {
                "constitutional_pass": True,
                "ast_errors": [],
                "line_count": line_count,
                "ast_stmts": ast_stmts,
                "mdl_penalty": mdl_penalty,
                "raw_score": 0.0,
                "fitness": 0.0,
                "scale_invariance_score": 0.0,
                "causal_pivot_score": 0.0,
                "stepping_stone_score": 0.0,
                "rpc_errors": [f"sandbox_error:{exc}"],
            },
            path="meta_eval",
        )

    scale_score = float(scale_hits) / float(max(1, scale_total))
    pivot_score = float(pivot_hits) / float(max(1, pivot_total))
    stone_score = float(stone_hits) / float(max(1, stone_total))
    raw_score = 0.40 * scale_score + 0.30 * pivot_score + 0.30 * stone_score
    fitness = max(0.0, raw_score - mdl_penalty)

    return sanitize_snapshot(
        {
            "constitutional_pass": True,
            "ast_errors": [],
            "line_count": line_count,
            "ast_stmts": ast_stmts,
            "mdl_penalty": mdl_penalty,
            "raw_score": raw_score,
            "fitness": fitness,
            "scale_invariance_score": scale_score,
            "causal_pivot_score": pivot_score,
            "stepping_stone_score": stone_score,
            "rpc_errors": rpc_errors,
        },
        path="meta_eval",
    )


def build_meta_evolution_prompt(
    parent_code: str,
    parent_eval: dict[str, Any],
    history: list[dict[str, Any]],
    config: MetaEvolverConfig,
    step: int,
) -> str:
    """Build a domain-neutral, compression-aware 2nd-order improvement prompt."""
    lines = [
        "Improve the 4-function meta_agent.py below while strictly respecting the constitution.",
        "",
        "## Hard Constitutional Constraints",
        f"- Pure Python standard library only, <= {MAX_META_AGENT_LINES} lines (hard cap).",
        f"- Target concise refactored code <= {config.soft_line_limit} lines (AST-MDL penalty applies above).",
        "- Required 4 functions: diagnose(history, eval_report), select_lineage(archive, history),",
        "  build_proposal_spec(parent_code, diag, stepping_stones, domain_contract, budget_state),",
        "  decide_promotion(parent_eval, cand_eval, archive, budget_state).",
        "- Zero domain-specific vocabulary. Refactor and merge redundant logic instead of appending.",
        "",
        "## Neutral Data Schema (ABI)",
        "- eval_report / parent_eval / cand_eval keys: score, mean_score, per_task_scores (dict[str, float]),",
        "  crash_count, timeout_count, ast_stmts, lines.",
        "- history entry keys: step, parent_id, candidate_id, score_delta, per_task_deltas (dict[str, float]),",
        "  edit_summary (dict with changed_funcs, added_funcs, removed_funcs, delta_lines_ratio, delta_stmts_ratio),",
        "  promoted (bool).",
        "- archive entry keys: id (str), eval (eval_report dict), is_stepping_stone (bool).",
        "- select_lineage returns: {'parent_id': str, 'stepping_stone_ids': list[str]}.",
        "- decide_promotion returns: {'promote': bool, 'archive_stone': bool, 'reason': str}.",
        "",
        "## Current Multi-Scale Evaluation",
        f"- step: {step} / {config.max_steps}",
        f"- fitness: {parent_eval['fitness']:.4f} (raw={parent_eval['raw_score']:.4f}, mdl_penalty={parent_eval['mdl_penalty']:.4f})",
        f"- line_count: {parent_eval['line_count']}, ast_stmts: {parent_eval['ast_stmts']}",
        f"- scale_invariance_score: {parent_eval['scale_invariance_score']:.4f}",
        f"- causal_pivot_score: {parent_eval['causal_pivot_score']:.4f}",
        f"- stepping_stone_score: {parent_eval['stepping_stone_score']:.4f}",
    ]
    if history:
        lines.append("")
        lines.append("## Recent Evolution History")
        for rec in history[-3:]:
            lines.append(
                f"- step {rec['step']}: pass={rec['constitutional_pass']} "
                f"fitness={rec['fitness']:.4f} (scale={rec.get('scale_invariance_score', 0.0):.2f}, "
                f"pivot={rec.get('causal_pivot_score', 0.0):.2f}, stone={rec.get('stepping_stone_score', 0.0):.2f}) "
                f"lines={rec['line_count']} promoted={rec['promoted']}"
            )
    lines.extend(
        [
            "",
            "## Current Parent meta_agent.py",
            "```python",
            parent_code.rstrip(),
            "```",
            "",
            "## Output Format",
            "Return one complete, concise ```python ... ``` module.",
        ]
    )
    return "\n".join(lines)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    clean = sanitize_snapshot(payload, path="meta_evolver_checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(path))


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Meta evolver checkpoint must be a JSON object")
    prompts = data.get("emitted_prompts", [])
    cum_calls = data.get("cum_calls", 0)
    if not isinstance(prompts, list) or len(prompts) != cum_calls:
        raise ValueError(
            f"Meta evolver ledger mismatch: len(emitted_prompts)={len(prompts)} != cum_calls={cum_calls}"
        )
    return sanitize_snapshot(data, path="meta_evolver_checkpoint")


def evolve_meta_agent(
    proposer: MetaProposerFn,
    *,
    seed_meta_code: str = META_V0_GREEDY_CODE,
    config: MetaEvolverConfig | None = None,
) -> dict[str, Any]:
    """Run a strict 600-line-bounded, MDL-regularized 2nd-order meta-evolution loop."""
    cfg = config or MetaEvolverConfig()
    ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path else None
    loaded = _load_checkpoint(ckpt_path) if ckpt_path is not None else None

    if loaded is not None:
        best_code: str = str(loaded["best_code"])
        best_eval: dict[str, Any] = loaded["best_eval"]
        history: list[dict[str, Any]] = loaded["history"]
        emitted_prompts: list[dict[str, Any]] = loaded["emitted_prompts"]
        cum_calls: int = int(loaded["cum_calls"])
        start_step: int = int(loaded["completed_steps"]) + 1
    else:
        seed_eval = evaluate_meta_agent_multiscale(seed_meta_code, cfg)
        if not seed_eval["constitutional_pass"] or seed_eval["rpc_errors"]:
            raise ValueError(
                f"seed_meta_code failed startup/audit: ast={seed_eval['ast_errors']}, rpc={seed_eval['rpc_errors']}"
            )
        best_code = seed_meta_code
        best_eval = seed_eval
        history = []
        emitted_prompts = []
        cum_calls = 0
        start_step = 1

    completed_steps = start_step - 1
    stop_reason = "max_steps_reached"

    def _persist() -> None:
        if ckpt_path is None:
            return
        _atomic_write_json(
            ckpt_path,
            {
                "completed_steps": completed_steps,
                "cum_calls": cum_calls,
                "best_code": best_code,
                "best_code_sha12": sha12_text(best_code),
                "best_eval": best_eval,
                "history": history,
                "emitted_prompts": emitted_prompts,
            },
        )

    _persist()

    for step in range(start_step, cfg.max_steps + 1):
        if cum_calls >= cfg.max_proposer_calls:
            stop_reason = "budget_exhausted"
            break

        prompt_text = build_meta_evolution_prompt(best_code, best_eval, history, cfg, step)
        raw_reply = proposer(prompt_text, step)
        cum_calls += 1
        emitted_prompts.append(
            {
                "step": step,
                "prompt_sha12": sha12_text(prompt_text),
                "prompt": prompt_text,
            }
        )
        _persist()

        cand_code = extract_candidate_code(raw_reply)
        edit_summary = compute_ast_edit_summary(best_code, cand_code)
        cand_eval = evaluate_meta_agent_multiscale(cand_code, cfg)

        promoted = (
            cand_eval["constitutional_pass"] is True
            and not cand_eval["rpc_errors"]
            and (cand_eval["fitness"] - best_eval["fitness"]) >= cfg.min_fitness_gain
        )
        if promoted:
            best_code = cand_code
            best_eval = cand_eval

        history.append(
            {
                "step": step,
                "constitutional_pass": cand_eval["constitutional_pass"],
                "ast_errors": cand_eval["ast_errors"],
                "rpc_errors": cand_eval["rpc_errors"],
                "line_count": cand_eval["line_count"],
                "ast_stmts": cand_eval["ast_stmts"],
                "mdl_penalty": cand_eval["mdl_penalty"],
                "raw_score": cand_eval["raw_score"],
                "fitness": cand_eval["fitness"],
                "scale_invariance_score": cand_eval["scale_invariance_score"],
                "causal_pivot_score": cand_eval["causal_pivot_score"],
                "stepping_stone_score": cand_eval["stepping_stone_score"],
                "promoted": promoted,
                "edit_summary": edit_summary,
            }
        )
        completed_steps = step
        _persist()

    assert len(emitted_prompts) == cum_calls
    return sanitize_snapshot(
        {
            "stop_reason": stop_reason,
            "completed_steps": completed_steps,
            "cum_calls": cum_calls,
            "best_code": best_code,
            "best_code_sha12": sha12_text(best_code),
            "best_eval": best_eval,
            "history": history,
            "emitted_prompts": emitted_prompts,
        },
        path="meta_evolver_result",
    )
