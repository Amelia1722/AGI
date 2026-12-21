"""Unified cleanroom 2nd-order Hyper-RSI evolution harness (Phase M2).

Standard-library-only, domain-neutral loop built strictly on:
- DomainAdapter ABI (m2_hyper_rsi.domain_adapter)
- Win32 Job Object isolated MetaAgentJobSession (m2_hyper_rsi.m2_sandbox)

Design guarantees:
- Zero monkey-patching of m2_sandbox constants or AST audit rules.
- Consistent parent_eval: both history per_task_deltas and decide_promotion
  receive the selected parent's eval_report (not an inconsistent champion eval).
- Real AST-based edit_summary (no synthetic diff placeholders).
- Atomic JSON checkpoint & prompt ledger persistence (len(prompts) == cum_calls).
- Hard budget lock and consecutive-failure circuit breaker.
"""
from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import (
    DomainAdapter,
    build_history_entry,
    sanitize_snapshot,
)
from m2_hyper_rsi.m2_sandbox import (
    MetaAgentJobSession,
    count_ast_stmts,
    sha12_text,
)

ProposerFn = Callable[[str, int], str]

_CODE_FENCE_OPEN_RE = re.compile(r"```(?:python)?[ \t]*\r?\n", re.IGNORECASE)


@dataclass(frozen=True)
class HyperLoopConfig:
    """Configuration for a single unified M2 evolution run."""

    max_steps: int = 3
    max_proposer_calls: int = 3
    max_consecutive_failures: int = 3
    rpc_timeout_sec: float = 3.0
    startup_timeout_sec: float = 5.0
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_proposer_calls < 1:
            raise ValueError("max_proposer_calls must be >= 1")
        if self.max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        if self.rpc_timeout_sec <= 0 or self.startup_timeout_sec <= 0:
            raise ValueError("timeouts must be > 0")


def extract_candidate_code(raw_response: str) -> str:
    """Extract Python code from a fenced block (handling inner triple-backtick literals)."""
    if not isinstance(raw_response, str):
        return ""
    text = raw_response.strip()
    if not text:
        return ""
    open_match = _CODE_FENCE_OPEN_RE.search(text)
    if open_match:
        body_start = open_match.end()
        # Use the last closing fence so embedded ``` literals inside Python strings stay intact.
        close_idx = text.rfind("\n```")
        if close_idx >= body_start:
            return text[body_start:close_idx].strip() + "\n"
        close_idx = text.rfind("```")
        if close_idx > body_start:
            return text[body_start:close_idx].strip() + "\n"
    return text + "\n"


def apply_candidate_edit(parent_code: str, raw_reply: str) -> tuple[str, str]:
    markers = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
    parts = re.split(r"^(<<<<<<< SEARCH|=======|>>>>>>> REPLACE)[ \t]*\r?$",
                     raw_reply or "", flags=re.MULTILINE)
    if markers[0] not in parts[1::2]:
        return extract_candidate_code(raw_reply), "full_code"
    mismatch = ("", "search_replace_mismatch")
    code = parent_code
    for i in range(1, len(parts), 6):
        if tuple(parts[i:i + 6:2]) != markers:
            return mismatch
        search, replacement = (
            body.removeprefix("\n").removesuffix("\n").removesuffix("\r")
            for body in (parts[i + 1], parts[i + 3])
        )
        if not search or search not in code or code.find(search) != code.rfind(search):
            return mismatch
        code = code.replace(search, replacement, 1)
    return code, "search_replace"


def compute_ast_edit_summary(parent_code: str, cand_code: str) -> dict[str, Any]:
    """Compute a real AST-based structural diff summary between parent and candidate."""
    parent_lines = parent_code.splitlines()
    cand_lines = cand_code.splitlines()
    p_line_count = len(parent_lines)
    delta_lines = len(cand_lines) - p_line_count
    delta_lines_ratio = float(delta_lines) / float(max(1, p_line_count))

    try:
        p_tree = ast.parse(parent_code)
    except SyntaxError:
        p_tree = None
    try:
        c_tree = ast.parse(cand_code)
    except SyntaxError:
        c_tree = None

    if p_tree is None or c_tree is None:
        return {
            "syntax_valid": c_tree is not None,
            "parent_lines": p_line_count,
            "delta_lines": delta_lines,
            "delta_lines_ratio": delta_lines_ratio,
            "parent_ast_stmts": 0,
            "delta_ast_stmts": 0,
            "delta_stmts_ratio": 0.0,
            "added_funcs": [],
            "removed_funcs": [],
            "changed_funcs": [],
        }

    def _func_dumps(tree: ast.AST) -> dict[str, str]:
        out: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[node.name] = ast.dump(node, include_attributes=False)
        return out

    p_funcs = _func_dumps(p_tree)
    c_funcs = _func_dumps(c_tree)
    p_names = set(p_funcs.keys())
    c_names = set(c_funcs.keys())

    added = sorted(c_names - p_names)
    removed = sorted(p_names - c_names)
    changed = sorted(name for name in (p_names & c_names) if p_funcs[name] != c_funcs[name])

    p_stmts = count_ast_stmts(parent_code)
    c_stmts = count_ast_stmts(cand_code)
    delta_stmts = c_stmts - p_stmts
    delta_stmts_ratio = float(delta_stmts) / float(max(1, p_stmts))
    return {
        "syntax_valid": True,
        "parent_lines": p_line_count,
        "delta_lines": delta_lines,
        "delta_lines_ratio": delta_lines_ratio,
        "parent_ast_stmts": p_stmts,
        "delta_ast_stmts": delta_stmts,
        "delta_stmts_ratio": delta_stmts_ratio,
        "added_funcs": added,
        "removed_funcs": removed,
        "changed_funcs": changed,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist a validated JSON snapshot using temp file + os.replace."""
    clean = sanitize_snapshot(payload, path="checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(clean, ensure_ascii=False, indent=2)
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(str(tmp_path), str(path))


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Checkpoint root must be a JSON object")
    prompts = data.get("emitted_prompts", [])
    cum_calls = data.get("cum_calls", 0)
    if not isinstance(prompts, list) or len(prompts) != cum_calls:
        raise ValueError(
            f"Checkpoint ledger mismatch: len(emitted_prompts)={len(prompts)} != cum_calls={cum_calls}"
        )
    return sanitize_snapshot(data, path="checkpoint")


def _select_parent_entry(
    archive: list[dict[str, Any]],
    champion_id: str,
    requested_parent_id: str,
) -> dict[str, Any]:
    for entry in archive:
        if entry["id"] == requested_parent_id:
            return entry
    for entry in archive:
        if entry["id"] == champion_id:
            return entry
    return archive[0]


def run_hyper_loop(
    adapter: DomainAdapter,
    meta_agent_code: str,
    proposer: ProposerFn,
    config: HyperLoopConfig | None = None,
) -> dict[str, Any]:
    """Execute a unified, resumable, domain-neutral M2 evolution loop."""
    cfg = config or HyperLoopConfig()
    contract = adapter.safe_domain_contract()
    contract_json = json.dumps(contract, ensure_ascii=False, sort_keys=True)

    ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path else None
    loaded = _load_checkpoint(ckpt_path) if ckpt_path is not None else None

    if loaded is not None:
        archive: list[dict[str, Any]] = loaded["archive"]
        history: list[dict[str, Any]] = loaded["history"]
        emitted_prompts: list[dict[str, Any]] = loaded["emitted_prompts"]
        champion_id: str = str(loaded["champion_id"])
        cum_calls: int = int(loaded["cum_calls"])
        start_step: int = int(loaded["completed_steps"]) + 1
        consecutive_failures: int = int(loaded["consecutive_failures"])
    else:
        init_code = adapter.initial_candidate()
        init_eval = adapter.safe_evaluate(init_code, {"step": 0, "max_steps": cfg.max_steps})
        init_eval.setdefault("mean_score", init_eval["score"])
        init_eval.setdefault("ast_stmts", count_ast_stmts(init_code))
        archive = [
            {
                "id": "cand_0",
                "code": init_code,
                "code_sha12": sha12_text(init_code),
                "eval": init_eval,
                "is_stepping_stone": False,
            }
        ]
        history = []
        emitted_prompts = []
        champion_id = "cand_0"
        cum_calls = 0
        start_step = 1
        consecutive_failures = 0

    stop_reason = "max_steps_reached"
    completed_steps = start_step - 1

    def _persist_state() -> None:
        if ckpt_path is None:
            return
        _atomic_write_json(
            ckpt_path,
            {
                "completed_steps": completed_steps,
                "champion_id": champion_id,
                "cum_calls": cum_calls,
                "consecutive_failures": consecutive_failures,
                "archive": archive,
                "history": history,
                "emitted_prompts": emitted_prompts,
            },
        )

    _persist_state()

    with MetaAgentJobSession(
        meta_agent_code,
        startup_timeout_sec=cfg.startup_timeout_sec,
    ) as session:
        for step in range(start_step, cfg.max_steps + 1):
            if cum_calls >= cfg.max_proposer_calls:
                stop_reason = "budget_exhausted"
                break
            if consecutive_failures >= cfg.max_consecutive_failures:
                stop_reason = "circuit_breaker_tripped"
                break

            budget_state = {
                "step": step,
                "max_steps": cfg.max_steps,
                "cum_calls": cum_calls,
                "max_proposer_calls": cfg.max_proposer_calls,
            }
            champ_entry = _select_parent_entry(archive, champion_id, champion_id)

            r_diag = session.rpc(
                "diagnose",
                {"history": history, "eval_report": champ_entry["eval"]},
                timeout_sec=cfg.rpc_timeout_sec,
            )
            if not r_diag.get("ok") or not isinstance(r_diag.get("result"), dict):
                consecutive_failures += 1
                completed_steps = step
                _persist_state()
                continue
            diag = sanitize_snapshot(r_diag["result"], path="diag")

            archive_view = [
                {
                    "id": item["id"],
                    "eval": item["eval"],
                    "is_stepping_stone": item.get("is_stepping_stone", False),
                }
                for item in archive
            ]
            r_lin = session.rpc(
                "select_lineage",
                {"archive": archive_view, "history": history},
                timeout_sec=cfg.rpc_timeout_sec,
            )
            req_parent_id = champion_id
            stone_ids: list[str] = []
            legacy_lineage = False
            if r_lin.get("ok") and isinstance(r_lin.get("result"), dict):
                legacy_lineage = "stepping_stone_ids" not in r_lin["result"]
                req_parent_id = str(r_lin["result"].get("parent_id", champion_id))
                requested = r_lin["result"].get("stepping_stone_ids")
                if isinstance(requested, list):
                    stone_ids = [sid for sid in requested if isinstance(sid, str)]
            parent_entry = _select_parent_entry(archive, champion_id, req_parent_id)
            parent_eval = sanitize_snapshot(parent_entry["eval"], path="parent_eval")

            by_id = {item["id"]: item for item in archive}
            selected = [by_id[sid] for sid in stone_ids if sid in by_id]
            stones = adapter.safe_stepping_stones(archive if legacy_lineage else selected)
            r_prop = session.rpc(
                "build_proposal_spec",
                {
                    "parent_code": parent_entry["code"],
                    "diag": diag,
                    "stepping_stones": stones,
                    "domain_contract": contract_json,
                    "budget_state": budget_state,
                },
                timeout_sec=cfg.rpc_timeout_sec,
            )
            if not r_prop.get("ok") or not isinstance(r_prop.get("result"), str):
                consecutive_failures += 1
                completed_steps = step
                _persist_state()
                continue
            prompt_text = r_prop["result"]

            # Call proposer and atomically record prompt + call count together
            raw_reply = proposer(prompt_text, step)
            cum_calls += 1
            emitted_prompts.append(
                {
                    "step": step,
                    "parent_id": parent_entry["id"],
                    "prompt_sha12": sha12_text(prompt_text),
                    "prompt": prompt_text,
                }
            )
            _persist_state()

            cand_code, edit_mode = apply_candidate_edit(parent_entry["code"], raw_reply)
            edit_meta = {
                "edit_mode": edit_mode,
                "selected_stepping_stone_ids": [item["id"] for item in selected],
            }
            edit_summary = compute_ast_edit_summary(parent_entry["code"], cand_code)
            cand_id = f"cand_s{step}"

            if not cand_code or not edit_summary["syntax_valid"]:
                fail_eval = {
                    "score": parent_eval["score"],
                    "mean_score": parent_eval["score"],
                    "per_task_scores": dict(parent_eval["per_task_scores"]),
                    "crash_count": 1,
                    "timeout_count": 0,
                    "ast_stmts": 0,
                }
                history.append(
                    build_history_entry(
                        step=step,
                        parent_eval=parent_eval,
                        cand_eval=fail_eval,
                        edit_summary=edit_summary,
                        promoted=False,
                        parent_id=parent_entry["id"],
                        candidate_id=cand_id,
                        meta={**edit_meta, "reject_reason": "invalid_candidate_syntax"},
                    )
                )
                consecutive_failures += 1
                completed_steps = step
                _persist_state()
                continue

            cand_eval = adapter.safe_evaluate(cand_code, budget_state)
            cand_eval.setdefault("mean_score", cand_eval["score"])
            cand_eval.setdefault("ast_stmts", count_ast_stmts(cand_code))

            # Constitutional hard safety gate before consulting meta_agent
            hard_safe = cand_eval["crash_count"] == 0 and cand_eval["timeout_count"] == 0

            # Always pass the SELECTED parent's eval_report to decide_promotion
            r_prom = session.rpc(
                "decide_promotion",
                {
                    "parent_eval": parent_eval,
                    "cand_eval": cand_eval,
                    "archive": archive_view,
                    "budget_state": budget_state,
                },
                timeout_sec=cfg.rpc_timeout_sec,
            )
            prom_result = r_prom.get("result") if r_prom.get("ok") and isinstance(r_prom.get("result"), dict) else {}
            want_promote = bool(prom_result.get("promote", False))
            want_stone = bool(prom_result.get("archive_stone", False))
            reason = str(prom_result.get("reason", "rpc_failed" if not r_prom.get("ok") else ""))

            promoted = hard_safe and want_promote
            archived_stone = hard_safe and (not promoted) and want_stone

            if promoted:
                archive.append(
                    {
                        "id": cand_id,
                        "code": cand_code,
                        "code_sha12": sha12_text(cand_code),
                        "eval": cand_eval,
                        "is_stepping_stone": False,
                    }
                )
                champion_id = cand_id
                consecutive_failures = 0
            elif archived_stone:
                archive.append(
                    {
                        "id": cand_id,
                        "code": cand_code,
                        "code_sha12": sha12_text(cand_code),
                        "eval": cand_eval,
                        "is_stepping_stone": True,
                    }
                )
                consecutive_failures = 0
            else:
                consecutive_failures += 1

            history.append(
                build_history_entry(
                    step=step,
                    parent_eval=parent_eval,
                    cand_eval=cand_eval,
                    edit_summary=edit_summary,
                    promoted=promoted,
                    parent_id=parent_entry["id"],
                    candidate_id=cand_id,
                    meta={
                        **edit_meta,
                        "archived_stone": archived_stone,
                        "decision_reason": reason,
                        "hard_safe": hard_safe,
                    },
                )
            )
            completed_steps = step
            _persist_state()

    final_champion = _select_parent_entry(archive, champion_id, champion_id)
    assert len(emitted_prompts) == cum_calls
    return sanitize_snapshot(
        {
            "stop_reason": stop_reason,
            "completed_steps": completed_steps,
            "cum_calls": cum_calls,
            "champion_id": champion_id,
            "champion_score": final_champion["eval"]["score"],
            "champion_eval": final_champion["eval"],
            "champion_code_sha12": final_champion["code_sha12"],
            "archive_size": len(archive),
            "history": history,
            "emitted_prompts": emitted_prompts,
        },
        path="hyper_loop_result",
    )
