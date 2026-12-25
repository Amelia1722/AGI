"""Phase M2-v2 Outer Loop: True Search-Performance Meta-Evolver (Zero Proxy Tests).

Evaluates executable meta_agent.py candidates strictly by running real 0-API
inner search loops across heterogeneous Train SearchDomainAdapters:
- Objective: worst-domain-aware combination of search & validation performance
  minus AST-MDL compression penalty above soft_line_limit (hard cap 600 lines).
- Strict constitutional audit (audit_search_meta_ast) with zero monkey-patching.
- Atomic JSON checkpoint and prompt ledger persistence.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.hyper_loop import compute_ast_edit_summary, extract_candidate_code
from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES, MetaSandboxError, count_ast_stmts, sha12_text
from m2_hyper_rsi.meta_search_abi import (
    META_SEARCH_V0_GREEDY_CODE,
    SearchDomainAdapter,
    audit_search_meta_ast,
    run_meta_search,
)

SearchMetaProposerFn = Callable[[str, int], str]


@dataclass(frozen=True)
class SearchMetaEvolverConfig:
    """Configuration for M2-v2 real-search outer evolution."""

    inner_budget: int = 120
    seeds: tuple[int, ...] = (0, 1, 2)
    soft_line_limit: int = 360
    soft_stmt_limit: int = 240
    line_penalty_weight: float = 8.0
    stmt_penalty_weight: float = 4.0
    min_fitness_gain: float = 0.5
    max_steps: int = 3
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        if self.inner_budget < 10 or self.max_steps < 1:
            raise ValueError("inner_budget must be >= 10 and max_steps >= 1")
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        if not (1 <= self.soft_line_limit < MAX_META_AGENT_LINES):
            raise ValueError(f"soft_line_limit must be in [1, {MAX_META_AGENT_LINES - 1}]")
        if self.soft_stmt_limit < 1:
            raise ValueError("soft_stmt_limit must be >= 1")
        for fname, fval in (
            ("line_penalty_weight", self.line_penalty_weight),
            ("stmt_penalty_weight", self.stmt_penalty_weight),
            ("min_fitness_gain", self.min_fitness_gain),
        ):
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{fname} must be finite and >= 0")


def compute_search_mdl_penalty(
    line_count: int,
    ast_stmts: int,
    config: SearchMetaEvolverConfig | None = None,
) -> float:
    cfg = config or SearchMetaEvolverConfig()
    line_pen = 0.0
    if line_count > cfg.soft_line_limit:
        span = float(MAX_META_AGENT_LINES - cfg.soft_line_limit)
        excess = min(float(line_count - cfg.soft_line_limit), span)
        line_pen = cfg.line_penalty_weight * (excess / span)
    stmt_pen = 0.0
    if ast_stmts > cfg.soft_stmt_limit:
        ratio = min(float(ast_stmts - cfg.soft_stmt_limit) / float(cfg.soft_stmt_limit), 1.0)
        stmt_pen = cfg.stmt_penalty_weight * ratio
    return float(line_pen + stmt_pen)


def evaluate_search_meta_real(
    meta_code: str,
    adapters: dict[str, SearchDomainAdapter],
    config: SearchMetaEvolverConfig | None = None,
) -> dict[str, Any]:
    """Evaluate meta_code by executing real 0-API inner searches on all Train domains."""
    cfg = config or SearchMetaEvolverConfig()
    if not adapters:
        raise ValueError("adapters must be non-empty")

    line_count = len(meta_code.splitlines())
    ok_ast, ast_errs = audit_search_meta_ast(meta_code)
    if not ok_ast:
        return sanitize_snapshot(
            {
                "constitutional_pass": False,
                "ast_errors": list(ast_errs),
                "line_count": line_count,
                "ast_stmts": 0,
                "mdl_penalty": 0.0,
                "raw_score": -100.0,
                "fitness": -100.0,
                "domain_reports": {},
                "rpc_errors": [],
            },
            path="search_meta_eval",
        )

    ast_stmts = count_ast_stmts(meta_code)
    mdl_pen = compute_search_mdl_penalty(line_count, ast_stmts, cfg)
    domain_reports: dict[str, Any] = {}
    domain_composites: list[float] = []
    all_rpc_errors: list[str] = []

    for d_idx, (dname, adapter) in enumerate(adapters.items()):
        anon_domain = f"domain_{d_idx}"
        train_scores: list[float] = []
        val_scores: list[float] = []
        promos_list: list[int] = []
        stones_list: list[int] = []
        op_usage: dict[str, int] = {}
        init_score = 0.0

        for seed in cfg.seeds:
            try:
                res = run_meta_search(
                    adapter,
                    meta_code,
                    budget=cfg.inner_budget,
                    seed=seed,
                )
            except MetaSandboxError as exc:
                all_rpc_errors.append(f"{anon_domain}_s{seed}:{exc}")
                return sanitize_snapshot(
                    {
                        "constitutional_pass": True,
                        "ast_errors": [],
                        "line_count": line_count,
                        "ast_stmts": ast_stmts,
                        "mdl_penalty": mdl_pen,
                        "raw_score": -100.0,
                        "fitness": -100.0,
                        "domain_reports": domain_reports,
                        "rpc_errors": all_rpc_errors,
                    },
                    path="search_meta_eval",
                )
            init_score = float(res["initial_score"])
            train_scores.append(float(res["final_train_score"]))
            val_sc = res["final_val_score"]
            val_scores.append(float(val_sc) if val_sc is not None else float(res["final_train_score"]))
            promos_list.append(int(res["promotions"]))
            stones_list.append(int(res["stones_archived"]))
            for err in res["rpc_errors"]:
                all_rpc_errors.append(f"{anon_domain}_s{seed}:{err}")
            for h in res["history_tail"]:
                oid = str(h.get("op_id", ""))
                op_usage[oid] = op_usage.get(oid, 0) + 1

        tr_mean = statistics.mean(train_scores)
        va_mean = statistics.mean(val_scores)
        composite = 0.5 * tr_mean + 0.5 * va_mean
        domain_composites.append(composite)
        domain_reports[anon_domain] = {
            "init_score": round(init_score, 3),
            "train_mean": round(tr_mean, 3),
            "val_mean": round(va_mean, 3),
            "composite": round(composite, 3),
            "promotions_mean": round(statistics.mean(promos_list), 2),
            "stones_mean": round(statistics.mean(stones_list), 2),
            "recent_op_counts": op_usage,
        }

    mean_comp = statistics.mean(domain_composites)
    worst_comp = min(domain_composites)
    raw_score = 0.5 * mean_comp + 0.5 * worst_comp
    fitness = raw_score - mdl_pen if not all_rpc_errors else -100.0

    return sanitize_snapshot(
        {
            "constitutional_pass": True,
            "ast_errors": [],
            "line_count": line_count,
            "ast_stmts": ast_stmts,
            "mdl_penalty": round(mdl_pen, 4),
            "raw_score": round(raw_score, 4),
            "fitness": round(fitness, 4),
            "domain_reports": domain_reports,
            "rpc_errors": all_rpc_errors,
        },
        path="search_meta_eval",
    )


def build_search_meta_prompt(
    parent_code: str,
    parent_eval: dict[str, Any],
    history: list[dict[str, Any]],
    config: SearchMetaEvolverConfig,
    step: int,
) -> str:
    """Build a strictly domain-neutral prompt from anonymous real search telemetry."""
    lines = [
        "Improve the executable 0-API meta-search algorithm below to maximize real search & validation scores across anonymous domains.",
        "",
        "## Constitutional & ABI Constraints",
        f"- Pure Python standard library only, <= {MAX_META_AGENT_LINES} lines (target <= {config.soft_line_limit} lines for 0 MDL penalty).",
        "- Required 4 functions:",
        "  1. init_state(domain_meta, budget) -> dict",
        "  2. propose_step(state, archive, history, budget_left) -> {'action': 'mutate'|'crossover', 'parent_id': str, 'op_id'|'partner_id': str}",
        "  3. update_state(state, parent_eval, cand_eval, step_info, archive) -> {'state': dict, 'keep_in_archive': bool, 'is_stepping_stone': bool, 'promote_champion': bool}",
        "  4. select_final(archive, history, state) -> {'candidate_id': str}",
        "- Zero domain-specific vocabulary. Optimize general search efficiency and generalization.",
        "",
        f"## Step {step} / {config.max_steps} Parent Real-Search Telemetry",
        f"- fitness: {parent_eval['fitness']:.4f} (raw={parent_eval['raw_score']:.4f}, mdl_penalty={parent_eval['mdl_penalty']:.4f})",
        f"- size: {parent_eval['line_count']} lines, {parent_eval['ast_stmts']} ast_stmts",
    ]
    for dkey, rep in sorted((parent_eval.get("domain_reports") or {}).items()):
        lines.append(
            f"- {dkey}: init={rep['init_score']}, train_mean={rep['train_mean']}, "
            f"val_mean={rep['val_mean']}, composite={rep['composite']}, "
            f"promos={rep['promotions_mean']}, stones={rep['stones_mean']}"
        )
    if history:
        lines.append("")
        lines.append("## Recent Evolution Steps")
        for rec in history[-3:]:
            lines.append(
                f"- step {rec['step']}: pass={rec['constitutional_pass']} "
                f"fitness={rec['fitness']:.4f} lines={rec['line_count']} promoted={rec['promoted']}"
            )
    lines.extend(
        [
            "",
            "## Current Parent Code",
            "```python",
            parent_code.rstrip(),
            "```",
            "",
            "Return one concise complete ```python ... ``` module.",
        ]
    )
    return "\n".join(lines)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    clean = sanitize_snapshot(payload, path="search_evolver_ckpt")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def evolve_search_meta_agent(
    adapters: dict[str, SearchDomainAdapter],
    proposer: SearchMetaProposerFn,
    *,
    seed_meta_code: str = META_SEARCH_V0_GREEDY_CODE,
    config: SearchMetaEvolverConfig | None = None,
) -> dict[str, Any]:
    """Run true search-performance 2nd-order evolution across Train adapters."""
    cfg = config or SearchMetaEvolverConfig()
    ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path else None

    best_eval = evaluate_search_meta_real(seed_meta_code, adapters, cfg)
    if not best_eval["constitutional_pass"] or best_eval["rpc_errors"]:
        raise ValueError(f"seed_meta_code failed startup/audit: {best_eval}")
    best_code = seed_meta_code
    history: list[dict[str, Any]] = []
    emitted_prompts: list[dict[str, Any]] = []

    def _persist(completed: int) -> None:
        if ckpt_path is None:
            return
        _atomic_write_json(
            ckpt_path,
            {
                "completed_steps": completed,
                "cum_calls": len(emitted_prompts),
                "best_code": best_code,
                "best_code_sha12": sha12_text(best_code),
                "best_eval": best_eval,
                "history": history,
                "emitted_prompts": emitted_prompts,
            },
        )

    _persist(0)

    for step in range(1, cfg.max_steps + 1):
        prompt = build_search_meta_prompt(best_code, best_eval, history, cfg, step)
        raw_reply = proposer(prompt, step)
        emitted_prompts.append(
            {"step": step, "prompt_sha12": sha12_text(prompt), "prompt": prompt}
        )
        cand_code = extract_candidate_code(raw_reply)
        edit_summary = compute_ast_edit_summary(best_code, cand_code)
        cand_eval = evaluate_search_meta_real(cand_code, adapters, cfg)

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
                "domain_reports": cand_eval["domain_reports"],
                "promoted": promoted,
                "edit_summary": edit_summary,
            }
        )
        _persist(step)

    return sanitize_snapshot(
        {
            "cum_calls": len(emitted_prompts),
            "best_code": best_code,
            "best_code_sha12": sha12_text(best_code),
            "best_eval": best_eval,
            "history": history,
            "emitted_prompts": emitted_prompts,
        },
        path="search_evolver_result",
    )
