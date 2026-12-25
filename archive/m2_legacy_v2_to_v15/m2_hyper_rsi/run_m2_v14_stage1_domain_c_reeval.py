"""Stage 1 diagnostic re-evaluation of M2-v14 domain_c (MBPP+ 100) hidden tests.

NON_OFFICIAL_DIAGNOSTIC_ADDENDUM:
Reads frozen final selected candidate codes and injected helpers from
`sandbox_outputs/m2_v14_sealed_confirm_ctx32768/` (report + WAL), verifies exact
SHA-256 matches for `evaluated_code_sha256` and `injected_helpers_sha256` across
all 4 arms x 100 tasks (400 evaluations), and re-runs ONLY hidden-test evaluation
using `eval_v14_hidden_with_user_site`. Does NOT modify any existing outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m2_hyper_rsi.eval_v14_hidden_fix import eval_v14_hidden_with_user_site
from m2_hyper_rsi.m2_v10_factorial_abi import _extract_v10_code, audit_helper_snippet_ast

ROOT = Path(__file__).resolve().parents[1]
ARMS: tuple[str, ...] = ("0000", "0110", "0010", "0100")
BLOCK_SIZE_C = 4
EVALPLUS_MBPPPLUS_PATH = ROOT / "data/external_benchmarks/m2_v10_algo/evalplus_mbppplus_sealed.json"
EVALPLUS_MBPPPLUS_SHA256 = "d748752f7467b015c03989e1ded1bfa7d7d55f6b77fd17f8a81953deb855306a"
DEFAULT_SOURCE_DIR = ROOT / "sandbox_outputs/m2_v14_sealed_confirm_ctx32768"
DEFAULT_OUTPUT_DIR = ROOT / "sandbox_outputs/m2_v14_stage1_domain_c_reeval"
DIAGNOSTIC_CLASSIFICATION = "NON_OFFICIAL_DIAGNOSTIC_ADDENDUM"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exact_paired_signflip_int_p(diffs: list[int]) -> dict[str, Any]:
    counts: Counter[int] = Counter({0: 1})
    den = 1
    for v in diffs:
        if not v:
            continue
        nxt: Counter[int] = Counter()
        for x, c in counts.items():
            nxt[x + v] += c
            nxt[x - v] += c
        counts = nxt
        den *= 2
    threshold = abs(sum(diffs))
    num = sum(c for x, c in counts.items() if abs(x) >= threshold)
    return {"exact_p_numerator": num, "exact_p_denominator": den, "exact_p": num / den}


def _load_block_wal(wal_path: Path) -> tuple[dict[str, str], dict[tuple[str, str, str], dict[str, Any]]]:
    """Return (cache_key -> response_text, (arm, task_id, rpc_name) -> rpc_result)."""
    responses: dict[str, str] = {}
    rpcs: dict[tuple[str, str, str], dict[str, Any]] = {}
    with wal_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            op = rec.get("op")
            payload = rec.get("payload") or {}
            if op == "LLM_COMPLETE":
                entry = payload.get("entry") or {}
                ck = entry.get("cache_key")
                if ck is not None and "response_text" in entry:
                    responses[str(ck)] = str(entry["response_text"])
            elif op == "RPC_EVENT" and payload.get("ok") is True:
                rpc_name = str(payload.get("rpc_name", ""))
                if rpc_name in ("select_helpers", "on_task_finished"):
                    key = (str(payload["arm"]), str(payload["task_id"]), rpc_name)
                    rpcs[key] = dict(payload.get("result") or {})
    return responses, rpcs


def extract_verified_arm_inputs(
    report: dict[str, Any],
    wal_dir: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Reconstruct and SHA-256-verify final candidate code & helpers for all 4 arms x 100 tasks."""
    block_cache: dict[int, tuple[dict[str, str], dict[tuple[str, str, str], dict[str, Any]]]] = {}
    extracted: dict[str, list[dict[str, Any]]] = {}

    for arm in ARMS:
        lib_enabled = arm[1] == "1"
        rows = list(report["arms"][arm]["per_task"])
        by_block: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            by_block.setdefault(int(row["block_id"]), []).append(row)

        arm_items: list[dict[str, Any]] = []
        for block_id in sorted(by_block):
            if block_id not in block_cache:
                block_cache[block_id] = _load_block_wal(wal_dir / f"block_{block_id:02d}_wal.jsonl")
            responses, rpcs = block_cache[block_id]
            registry: dict[str, dict[str, Any]] = {}

            for row in by_block[block_id]:
                tid = str(row["task_id"])
                idx = int(row["selected_attempt_idx"])
                attempt = row["attempts"][idx]
                orig_hidden = row["hidden_eval"]

                chosen: list[dict[str, Any]] = []
                if registry:
                    sel_res = rpcs.get((arm, tid, "select_helpers"), {})
                    chosen = [
                        registry[hid]
                        for hid in sel_res.get("helper_ids", [])
                        if hid in registry
                    ][:3]
                helpers = "\n\n".join(x["code"] for x in chosen) + ("\n" if chosen else "")

                cache_key = str(attempt["cache_key"])
                if cache_key not in responses:
                    raise ValueError(f"MISSING_WAL_RESPONSE arm={arm} task={tid} cache_key={cache_key}")
                solution = _extract_v10_code(responses[cache_key])

                actual_code_sha = _sha256_text(solution)
                expected_code_sha = str(orig_hidden["evaluated_code_sha256"])
                if actual_code_sha != expected_code_sha or actual_code_sha != str(attempt["code_sha256"]):
                    raise ValueError(
                        f"CODE_SHA256_MISMATCH arm={arm} task={tid} "
                        f"actual={actual_code_sha} expected={expected_code_sha}"
                    )

                actual_helpers_sha = _sha256_text(helpers)
                expected_helpers_sha = str(orig_hidden["injected_helpers_sha256"])
                if (
                    actual_helpers_sha != expected_helpers_sha
                    or actual_helpers_sha != str(row["injected_helpers_sha256"])
                    or actual_helpers_sha != str(attempt["injected_helpers_sha256"])
                ):
                    raise ValueError(
                        f"HELPERS_SHA256_MISMATCH arm={arm} task={tid} "
                        f"actual={actual_helpers_sha} expected={expected_helpers_sha}"
                    )

                if lib_enabled and attempt.get("passed_all_public"):
                    fin_res = rpcs.get((arm, tid, "on_task_finished"), {})
                    for helper in fin_res.get("extracted_helpers", [])[:2]:
                        name = str(helper.get("name", "")).strip()
                        sig = str(helper.get("signature", "")).strip()
                        src = str(helper.get("code", "")).strip()
                        if name and sig and audit_helper_snippet_ast(src, name):
                            hid = "h_" + _sha256_text(src)[:6]
                            if hid in registry:
                                registry[hid]["hits"] += 1
                            elif len(registry) < 16:
                                registry[hid] = {"name": name, "signature": sig, "code": src, "hits": 1}

                arm_items.append(
                    {
                        "task_id": tid,
                        "block_id": block_id,
                        "difficulty": str(row["difficulty"]),
                        "selected_attempt_idx": idx,
                        "evaluated_code_sha256": actual_code_sha,
                        "injected_helpers_sha256": actual_helpers_sha,
                        "timeout_sec": float(orig_hidden.get("timeout_sec", 4.0)),
                        "orig_hidden_eval": orig_hidden,
                        "solution": solution,
                        "helpers": helpers,
                    }
                )
        extracted[arm] = arm_items
    return extracted


def run_stage1_reeval(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_path: Path = EVALPLUS_MBPPPLUS_PATH,
    evaluator: Any = eval_v14_hidden_with_user_site,
) -> dict[str, Any]:
    """Execute Stage 1 domain_c hidden-test re-evaluation and write addendum artifacts."""
    ds_sha = _sha256_file(dataset_path)
    if ds_sha != EVALPLUS_MBPPPLUS_SHA256:
        raise ValueError(f"DATASET_SHA256_MISMATCH actual={ds_sha} expected={EVALPLUS_MBPPPLUS_SHA256}")

    tasks = json.loads(dataset_path.read_text(encoding="utf-8"))[:100]
    task_by_id = {str(t["task_id"]): t for t in tasks}

    report_path = source_dir / "m2_v14_domain_c_mbppplus100_report.json"
    source_report_sha = _sha256_file(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    extracted = extract_verified_arm_inputs(report, source_dir / "wal/domain_c")

    arms_out: dict[str, Any] = {}
    total_evaluated = 0
    total_mnf = 0
    total_subproc_rc = 0

    for arm in ARMS:
        per_task: list[dict[str, Any]] = []
        for item in extracted[arm]:
            task = task_by_id[item["task_id"]]
            h = evaluator(
                item["solution"],
                task,
                item["helpers"],
                timeout_sec=item["timeout_sec"],
            )
            err = str(h.get("error", ""))
            passed = bool(h.get("passed_all"))
            timeout = bool(h.get("timeout"))
            total_evaluated += 1
            if "ModuleNotFoundError" in err:
                total_mnf += 1
            if err.startswith("subproc_rc="):
                total_subproc_rc += 1
            per_task.append(
                {
                    "task_id": item["task_id"],
                    "block_id": item["block_id"],
                    "difficulty": item["difficulty"],
                    "selected_attempt_idx": item["selected_attempt_idx"],
                    "evaluated_code_sha256": item["evaluated_code_sha256"],
                    "injected_helpers_sha256": item["injected_helpers_sha256"],
                    "orig_hidden_eval": item["orig_hidden_eval"],
                    "reeval_hidden_eval": {
                        "evaluated_code_sha256": item["evaluated_code_sha256"],
                        "injected_helpers_sha256": item["injected_helpers_sha256"],
                        "timeout_sec": item["timeout_sec"],
                        "passed_all": passed,
                        "error": err,
                        "timeout": timeout,
                    },
                    "eval_exact_solve": passed,
                    "eval_pass_rate": 100.0 if passed else 0.0,
                    "hidden_timeout": timeout,
                }
            )
        n_tasks = len(per_task)
        n_passed = sum(1 for r in per_task if r["eval_exact_solve"])
        n_mnf = sum(1 for r in per_task if "ModuleNotFoundError" in r["reeval_hidden_eval"]["error"])
        n_rc = sum(1 for r in per_task if r["reeval_hidden_eval"]["error"].startswith("subproc_rc="))
        n_to = sum(1 for r in per_task if r["hidden_timeout"])
        arms_out[arm] = {
            "n_tasks": n_tasks,
            "n_passed": n_passed,
            "mean_eval_acc": 100.0 * n_passed / max(1, n_tasks),
            "module_not_found_errors": n_mnf,
            "subproc_rc_nonzero_errors": n_rc,
            "hidden_timeouts": n_to,
            "per_task": per_task,
        }

    comparisons: dict[str, Any] = {}
    main_rows = arms_out["0110"]["per_task"]
    for ctrl in ("0000", "0010", "0100"):
        ctrl_rows = arms_out[ctrl]["per_task"]
        deltas = [
            int(m["eval_exact_solve"]) - int(c["eval_exact_solve"])
            for m, c in zip(main_rows, ctrl_rows, strict=True)
        ]
        blocks = [sum(deltas[i : i + BLOCK_SIZE_C]) for i in range(0, len(deltas), BLOCK_SIZE_C)]
        strata: dict[str, float] = {}
        for diff_name in sorted({r["difficulty"] for r in main_rows}):
            grp = [d for d, r in zip(deltas, main_rows) if r["difficulty"] == diff_name]
            strata[diff_name] = 100.0 * sum(grp) / len(grp)
        comparisons[ctrl] = {
            "delta_eval_acc_pt": 100.0 * sum(deltas) / len(deltas),
            "task_wins": deltas.count(1),
            "task_losses": deltas.count(-1),
            "task_ties": deltas.count(0),
            "strata": strata,
            "blocks": blocks,
            **_exact_paired_signflip_int_p(blocks),
        }

    env_health_pass = (
        total_evaluated == 400
        and total_mnf == 0
        and total_subproc_rc == 0
        and all(arms_out[a]["hidden_timeouts"] < 10 for a in ARMS)
    )
    transfer_health_pass = comparisons["0000"]["delta_eval_acc_pt"] >= -2.0

    summary_arms = {
        arm: {k: v for k, v in data.items() if k != "per_task"}
        for arm, data in arms_out.items()
    }
    header = {
        "classification": DIAGNOSTIC_CLASSIFICATION,
        "diagnostic_note": (
            "NON_OFFICIAL_DIAGNOSTIC_ADDENDUM: Post-hoc Stage 1 hidden-test re-evaluation of "
            "frozen domain_c (MBPP+ 100) candidates with post-candidate user-site resolution for numpy. "
            "Not an official M2-v14 sealed confirmation result."
        ),
        "domain": "domain_c",
        "source_dir": str(source_dir),
        "source_report_sha256": source_report_sha,
        "dataset_sha256": ds_sha,
        "hash_verification": {
            "verified_rows": total_evaluated,
            "evaluated_code_sha256_all_matched": True,
            "injected_helpers_sha256_all_matched": True,
        },
        "criteria": {
            "total_evaluated": total_evaluated,
            "total_module_not_found_errors": total_mnf,
            "total_subproc_rc_nonzero_errors": total_subproc_rc,
            "max_arm_hidden_timeouts": max(arms_out[a]["hidden_timeouts"] for a in ARMS),
            "delta_0110_vs_0000_pt": comparisons["0000"]["delta_eval_acc_pt"],
            "env_health_pass": env_health_pass,
            "transfer_health_pass": transfer_health_pass,
            "stage1_pass": env_health_pass and transfer_health_pass,
        },
        "comparisons": comparisons,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    full_report = {**header, "arms": arms_out}
    compact_summary = {**header, "arms": summary_arms}
    (output_dir / "m2_v14_stage1_domain_c_reeval_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "m2_v14_stage1_domain_c_reeval_summary.json").write_text(
        json.dumps(compact_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return compact_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="M2-v14 Stage 1 domain_c hidden-test re-evaluation")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = run_stage1_reeval(source_dir=args.source_dir, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
