"""Initial unified 2nd-order computation graph G_0 (TaskFlow + MetaFlow).

This entire module is pure-stdlib and passes `check_meta_ast` without exception.
"""

import copy
import hashlib
import json
import math
import statistics
from typing import Any, Mapping


def t1_diagnose_trace(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """T1_DiagnoseTrace: inspect task specification and prior failure trace."""
    state = blackboard.state
    task = state.get("task", {})
    prior_errors = list(state.get("prior_errors", []))
    signature_payload = json.dumps(
        {"task_id": task.get("task_id", "unknown"), "errors": prior_errors},
        sort_keys=True,
    )
    diagnosis_hash = hashlib.sha256(signature_payload.encode("utf-8")).hexdigest()[:12]
    diagnosis = {
        "task_id": task.get("task_id", "unknown"),
        "error_count": len(prior_errors),
        "failure_mode": prior_errors[-1] if prior_errors else "initial_attempt",
        "diagnosis_hash": diagnosis_hash,
    }
    return {
        "updates": {"diagnosis": diagnosis},
        "metrics": {"t1_error_count": float(len(prior_errors))},
        "events": [f"diagnosed:{diagnosis['failure_mode']}"],
    }


def t2_archive_select(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """T2_ArchiveSelect: pick the highest-scoring parent candidate from archive."""
    archive = list(blackboard.state.get("archive", []))
    if archive:
        best_parent = max(
            archive,
            key=lambda item: (float(item.get("score", 0.0)), -int(item.get("mdl", 0))),
        )
        parent_copy = copy.deepcopy(best_parent)
    else:
        parent_copy = {
            "candidate_id": "seed_empty",
            "solution": blackboard.state.get("seed_solution", ""),
            "score": 0.0,
            "mdl": 0,
        }
    return {
        "updates": {"selected_parent": parent_copy},
        "metrics": {"t2_parent_score": float(parent_copy.get("score", 0.0))},
        "events": [f"selected_parent:{parent_copy.get('candidate_id', 'unknown')}"],
    }


def t3_hypothesize(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """T3_Hypothesize: propose a candidate solution from parent + diagnosis."""
    parent = blackboard.state.get("selected_parent", {})
    diagnosis = blackboard.state.get("diagnosis", {})
    proposer = context.get("proposer")
    if callable(proposer):
        proposed = proposer(blackboard.state, diagnosis, parent)
    else:
        proposed = {
            "candidate_id": f"hyp_{diagnosis.get('diagnosis_hash', '0')}",
            "solution": parent.get("solution", ""),
            "rationale": f"preserve_and_refine:{diagnosis.get('failure_mode', 'none')}",
        }
    return {
        "updates": {"candidate": proposed},
        "events": [f"hypothesized:{proposed.get('candidate_id', 'cand')}"],
    }


def t4_falsify_verify(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """T4_FalsifyVerify: evaluate candidate via adapter/evaluator if supplied."""
    candidate = blackboard.state.get("candidate", {})
    task = blackboard.state.get("task", {})
    adapter = context.get("adapter")
    ledger = context.get("ledger")
    if adapter is not None and ledger is not None:
        raw_eval = adapter.evaluate_candidate(task, candidate, ledger)
        feedback = adapter.format_feedback(raw_eval)
        passed = bool(raw_eval.get("passed", False))
        score = float(raw_eval.get("score", 1.0 if passed else 0.0))
    else:
        passed = bool(candidate.get("solution"))
        score = 1.0 if passed else 0.0
        feedback = {
            "passed": passed,
            "score": score,
            "summary": "default_offline_check",
        }
    return {
        "updates": {
            "verification": {
                "passed": passed,
                "score": score,
                "feedback": dict(feedback),
            }
        },
        "metrics": {"t4_score": score},
        "events": [f"verified:passed={passed}:score={score:.3f}"],
    }


def t5_task_commit(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """T5_TaskCommit: commit verified candidate to archive and halt TaskFlow."""
    verification = blackboard.state.get("verification", {})
    candidate = blackboard.state.get("candidate", {})
    parent = blackboard.state.get("selected_parent", {})
    archive = list(blackboard.state.get("archive", []))

    cand_score = float(verification.get("score", 0.0))
    parent_score = float(parent.get("score", 0.0))
    accepted = bool(verification.get("passed", False)) or cand_score >= parent_score

    committed_entry = {
        "candidate_id": candidate.get("candidate_id", "cand"),
        "solution": candidate.get("solution", ""),
        "score": cand_score,
        "accepted": accepted,
    }
    if accepted:
        archive.append(committed_entry)

    return {
        "updates": {
            "archive": archive,
            "committed": committed_entry,
            "task_passed": bool(verification.get("passed", False)),
        },
        "metrics": {"t5_committed_score": cand_score},
        "events": [f"committed:accepted={accepted}"],
        "halt": True,
    }


def m1_meta_diagnose(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """M1_MetaDiagnose: summarize task-run telemetry to locate bottlenecks."""
    history = list(blackboard.state.get("task_history", []))
    scores = [float(item.get("score", 0.0)) for item in history]
    mean_score = statistics.fmean(scores) if scores else 0.0
    fail_count = sum(1 for item in history if not item.get("passed", False))
    bottleneck = "verification_gap" if fail_count > 0 else "mdl_compression"
    mode_counts: dict[str, int] = {}
    for item in history:
        if not item.get("passed", False):
            mode = str(item.get("failure_mode", "unknown"))
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
    top_failure_modes = [
        {"failure_mode": mode, "count": count}
        for mode, count in sorted(
            mode_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )[:5]
    ]
    meta_diagnosis = {
        "episodes": len(history),
        "mean_score": mean_score,
        "fail_count": fail_count,
        "bottleneck": bottleneck,
        "top_failure_modes": top_failure_modes,
    }
    return {
        "updates": {"meta_diagnosis": meta_diagnosis},
        "metrics": {"m1_mean_score": mean_score},
        "events": [f"meta_diagnosed:{bottleneck}"],
    }


def m2_lineage_select(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """M2_LineageSelect: choose parent graph revision from lineage archive."""
    lineage = list(blackboard.state.get("graph_lineage", []))
    if lineage:
        parent_graph = max(
            lineage,
            key=lambda g: (float(g.get("val_score", 0.0)), -int(g.get("mdl", 0))),
        )
        selected = copy.deepcopy(parent_graph)
    else:
        selected = {
            "graph_id": "G_0",
            "version": "0.1.0",
            "val_score": 0.0,
            "mdl": 0,
        }
    return {
        "updates": {"selected_graph": selected},
        "metrics": {"m2_parent_val_score": float(selected.get("val_score", 0.0))},
        "events": [f"lineage_selected:{selected.get('graph_id', 'G_0')}"],
    }


def m3_graph_mutator(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """M3_GraphMutator: emit a structured mutation proposal for the selected graph."""
    selected = blackboard.state.get("selected_graph", {})
    diagnosis = blackboard.state.get("meta_diagnosis", {})
    mutator = context.get("meta_mutator")
    if callable(mutator):
        proposal = mutator(blackboard.state, selected, diagnosis)
    else:
        base_version = str(selected.get("version", "0.1.0"))
        proposal = {
            "parent_graph_id": selected.get("graph_id", "G_0"),
            "candidate_graph_id": f"{selected.get('graph_id', 'G_0')}_mut",
            "target_bottleneck": diagnosis.get("bottleneck", "mdl_compression"),
            "base_version": base_version,
            "ast_valid": True,
            "mdl_delta": 0,
        }
    return {
        "updates": {"mutation_proposal": proposal},
        "events": [f"mutated:{proposal.get('candidate_graph_id', 'mut')}"],
    }


def m4_shadow_validate(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """M4_ShadowValidate: validate mutation proposal on shadow metrics and AST/MDL."""
    proposal = blackboard.state.get("mutation_proposal", {})
    selected = blackboard.state.get("selected_graph", {})
    validator = context.get("shadow_validator")
    if callable(validator):
        shadow = dict(validator(proposal, selected))
    else:
        parent_val = float(selected.get("val_score", 0.0))
        shadow = {
            "ast_ok": bool(proposal.get("ast_valid", True)),
            "budget_violations": 0,
            "shadow_score": parent_val,
            "parent_score": parent_val,
            "mdl_delta": int(proposal.get("mdl_delta", 0)),
        }
    return {
        "updates": {"shadow_result": shadow},
        "metrics": {"m4_shadow_score": float(shadow.get("shadow_score", 0.0))},
        "events": [f"shadow_validated:ast_ok={shadow.get('ast_ok', False)}"],
    }


def m5_promote_gate(
    blackboard: Any, context: Mapping[str, Any]
) -> dict[str, Any]:
    """M5_PromoteGate: decide whether to promote the mutated graph and halt MetaFlow."""
    shadow = blackboard.state.get("shadow_result", {})
    proposal = blackboard.state.get("mutation_proposal", {})
    ast_ok = bool(shadow.get("ast_ok", False))
    zero_violations = int(shadow.get("budget_violations", 1)) == 0
    zero_eval_leaks = int(shadow.get("eval_leak_count", 0)) == 0
    shadow_score = float(shadow.get("shadow_score", 0.0))
    parent_score = float(shadow.get("parent_score", 0.0))
    scores_finite = math.isfinite(shadow_score) and math.isfinite(parent_score)
    mdl_delta = int(shadow.get("mdl_delta", 0))

    improved = scores_finite and (
        shadow_score > parent_score
        or (shadow_score == parent_score and mdl_delta < 0)
    )
    promote = (
        ast_ok
        and zero_violations
        and zero_eval_leaks
        and scores_finite
        and improved
    )
    decision = {
        "promote": promote,
        "candidate_graph_id": proposal.get("candidate_graph_id", "mut"),
        "reason": "promoted" if promote else "rejected_by_gate",
    }
    return {
        "updates": {"promotion_decision": decision},
        "metrics": {"m5_promoted": 1.0 if promote else 0.0},
        "events": [f"promote_gate:{decision['reason']}"],
        "halt": True,
    }


def get_graph_v0_spec() -> dict[str, Any]:
    """Return the pure-stdlib specification for the initial unified graph G_0."""
    return {
        "graph_id": "G_0",
        "version": "0.1.0",
        "entry_task": "T1_DiagnoseTrace",
        "entry_meta": "M1_MetaDiagnose",
        "nodes": [
            {
                "node_id": "T1_DiagnoseTrace",
                "flow": "task",
                "role": "Diagnose task input and prior failure trace",
                "handler": t1_diagnose_trace,
            },
            {
                "node_id": "T2_ArchiveSelect",
                "flow": "task",
                "role": "Select parent candidate from archive",
                "handler": t2_archive_select,
            },
            {
                "node_id": "T3_Hypothesize",
                "flow": "task",
                "role": "Generate candidate hypothesis",
                "handler": t3_hypothesize,
            },
            {
                "node_id": "T4_FalsifyVerify",
                "flow": "task",
                "role": "Verify and falsify candidate",
                "handler": t4_falsify_verify,
            },
            {
                "node_id": "T5_TaskCommit",
                "flow": "task",
                "role": "Commit verified result to archive",
                "handler": t5_task_commit,
            },
            {
                "node_id": "M1_MetaDiagnose",
                "flow": "meta",
                "role": "Diagnose meta-level performance bottlenecks",
                "handler": m1_meta_diagnose,
            },
            {
                "node_id": "M2_LineageSelect",
                "flow": "meta",
                "role": "Select parent graph from lineage",
                "handler": m2_lineage_select,
            },
            {
                "node_id": "M3_GraphMutator",
                "flow": "meta",
                "role": "Propose graph structure/node mutation",
                "handler": m3_graph_mutator,
            },
            {
                "node_id": "M4_ShadowValidate",
                "flow": "meta",
                "role": "Shadow validate mutated graph",
                "handler": m4_shadow_validate,
            },
            {
                "node_id": "M5_PromoteGate",
                "flow": "meta",
                "role": "Gate promotion based on shadow and MDL checks",
                "handler": m5_promote_gate,
            },
        ],
        "edges": [
            {"source": "T1_DiagnoseTrace", "target": "T2_ArchiveSelect", "label": "next"},
            {"source": "T2_ArchiveSelect", "target": "T3_Hypothesize", "label": "next"},
            {"source": "T3_Hypothesize", "target": "T4_FalsifyVerify", "label": "next"},
            {"source": "T4_FalsifyVerify", "target": "T5_TaskCommit", "label": "next"},
            {"source": "M1_MetaDiagnose", "target": "M2_LineageSelect", "label": "next"},
            {"source": "M2_LineageSelect", "target": "M3_GraphMutator", "label": "next"},
            {"source": "M3_GraphMutator", "target": "M4_ShadowValidate", "label": "next"},
            {"source": "M4_ShadowValidate", "target": "M5_PromoteGate", "label": "next"},
        ],
        "metadata": {
            "rfc": "RFC_M2_CG_UNIFIED_GRAPH",
            "stage": 0,
        },
    }
