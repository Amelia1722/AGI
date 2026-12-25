"""Phase M2-v15 Stage 2 Level 2 Micro-Smoke Runner (`0010` vs `0110` on LeetCode Train).

Runs a bounded 2-arm paired micro-smoke (`0010` tree-only vs `0110` tree + Factor B
`m2_v15_lib_abi.py` `extract_pure_helpers` / `select_helpers_probe`) strictly on the
non-sealed training split `data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json`.

Never touches sealed holdout datasets (`leetcode_test_mh_sealed.json`,
`evalplus_mbppplus_sealed.json`). Supports `--dry-run` (deterministic mock LLM +
real MetaGraphV11JobSession + real `m2_v15_lib_abi` + real AST checks) without
invoking Ollama.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_sandbox import MetaSandboxError
from m2_hyper_rsi.m2_v5_local_llm import VRAM_CAP_MIB, VRAMCapExceededError, query_gpu_vram_mib
from m2_hyper_rsi.m2_v10_factorial_abi import (
    _extract_v10_code,
    audit_helper_snippet_ast,
    audit_v10_first_order_ast,
    eval_v10_hidden,
    eval_v10_public,
)
from m2_hyper_rsi.m2_v11_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    MetaGraphV11JobSession,
    _greedy_best_idx_v11,
    audit_graph_v11_ast,
    build_fixed_v11_solve_prompt,
    canon_ast_code,
)
from m2_hyper_rsi.m2_v15_lib_abi import (
    build_sanitized_spec_tokens,
    extract_pure_helpers,
    select_helpers_probe,
    sha256_text,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = ROOT / "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json"
DEFAULT_META_GRAPH_PATH = ROOT / "sandbox_outputs/m2_v12_evolve/m_best_v12.py"
DEFAULT_OUTPUT_DIR = ROOT / "sandbox_outputs/m2_v15_stage2_level2_smoke"
STAGE_SCOPE = "human_bugfix_probe_train_smoke"
ARMS: tuple[str, ...] = ("0010", "0110")
DEFAULT_STOP = ("\n```\n", "\n```\r\n", "<|im_end|>")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_non_sealed_dataset(path: Path) -> None:
    low = str(path).lower()
    if "sealed" in low or "leetcode_test_mh" in low or "mbppplus" in low:
        raise PermissionError(
            f"Stage 2 Level 2 smoke is strictly restricted to non-sealed train data; refused: {path}"
        )


def _extract_task_param_names(task: dict[str, Any]) -> list[str]:
    starter = str(task.get("starter_code") or "").strip()
    method_name = str(task.get("method_name") or "").strip()
    if starter:
        for suffix in ("", "\n        pass\n", "\n    pass\n"):
            try:
                tree = ast.parse(starter + suffix)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and (not method_name or node.name == method_name):
                        return [
                            str(a.arg)
                            for a in (
                                list(node.args.posonlyargs)
                                + list(node.args.args)
                                + list(node.args.kwonlyargs)
                            )
                            if str(a.arg) != "self"
                        ]
            except SyntaxError:
                continue
        pat = rf"def\s+{re.escape(method_name) if method_name else r'[A-Za-z_][A-Za-z0-9_]*'}\s*\(([^)]*)\)"
        m = re.search(pat, starter)
        if m:
            out: list[str] = []
            for seg in m.group(1).split(","):
                p = seg.split(":")[0].split("=")[0].strip().lstrip("*")
                if p and p != "self":
                    out.append(p)
            return out
    return []


def detect_called_helpers_in_ast(code: str, injected_helper_names: set[str]) -> list[str]:
    """Return sorted names of injected global helpers genuinely called inside candidate AST."""
    if not isinstance(code, str) or not code.strip() or not injected_helper_names:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    defined_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname in injected_helper_names and fname not in defined_names:
                called.add(fname)
    return sorted(called)


class SmokeOllamaClient:
    """Minimal VRAM-guarded Ollama HTTP client with explicit HTTP & truncation error counters."""

    def __init__(
        self,
        model: str = "qwen3.5:9b",
        *,
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        temperature: float = 0.0,
        num_predict: int = 768,
        num_ctx: int = 32768,
        num_gpu: int | None = 99,
        timeout_sec: float = 120.0,
        vram_cap_mib: int = VRAM_CAP_MIB,
        think: bool = False,
        keep_alive: str = "15m",
        stop: tuple[str, ...] = DEFAULT_STOP,
        max_prompt_chars: int = 24000,
    ) -> None:
        self.model = str(model)
        self.endpoint = str(endpoint)
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.num_gpu = num_gpu
        self.timeout_sec = float(timeout_sec)
        self.vram_cap_mib = int(vram_cap_mib)
        self.think = bool(think)
        self.keep_alive = str(keep_alive)
        self.stop = list(stop)
        self.max_prompt_chars = int(max_prompt_chars)
        self.peak_vram_mib = 0
        self.total_calls = 0
        self.http_errors = 0
        self.truncation_errors = 0

    def _check_vram(self, phase: str) -> None:
        used = query_gpu_vram_mib()
        if used is not None:
            if used > self.peak_vram_mib:
                self.peak_vram_mib = used
            if used > self.vram_cap_mib:
                raise VRAMCapExceededError(
                    f"GPU VRAM cap exceeded ({phase}): {used} MiB > {self.vram_cap_mib} MiB"
                )

    def generate(
        self,
        prompt: str,
        step_idx: int,
        seed: int,
        *,
        temperature_override: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        _ = step_idx
        self._check_vram("pre_call")
        clean_prompt = str(prompt).encode("utf-8", errors="ignore").decode("utf-8")
        truncated_input = False
        if len(clean_prompt) > self.max_prompt_chars:
            clean_prompt = clean_prompt[: self.max_prompt_chars]
            truncated_input = True
            self.truncation_errors += 1

        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        options: dict[str, Any] = {
            "temperature": eff_temp,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "seed": int(seed),
            "stop": self.stop,
        }
        if self.num_gpu is not None:
            options["num_gpu"] = int(self.num_gpu)

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": clean_prompt,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        http_err = ""
        body: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            self.http_errors += 1
            http_err = f"{type(exc).__name__}:{str(exc)[:140]}"
            body = {"response": f"# http_error:{http_err}"}

        self.total_calls += 1
        self._check_vram("post_call")
        done_reason = str(body.get("done_reason") or "")
        truncated_output = done_reason == "length"
        if truncated_output:
            self.truncation_errors += 1
        text = str(body.get("response") or "")
        meta = {
            "http_error": http_err,
            "truncated_input": truncated_input,
            "truncated_output": truncated_output,
            "eval_count": int(body.get("eval_count") or 0),
        }
        return text, meta


class DryRunMockProposer:
    """Deterministic offline mock proposer for `--dry-run` pipeline verification."""

    def __init__(self) -> None:
        self.peak_vram_mib = 0
        self.total_calls = 0
        self.http_errors = 0
        self.truncation_errors = 0

    @staticmethod
    def _parse_injected_helpers(prompt: str) -> list[tuple[str, int]]:
        found: list[tuple[str, int]] = []
        for line in prompt.splitlines():
            m = re.match(r"^\s*-\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", line)
            if m:
                name = m.group(1)
                raw_args = [s.strip() for s in m.group(2).split(",") if s.strip()]
                found.append((name, len(raw_args)))
        return found

    @staticmethod
    def _parse_method_and_params(prompt: str) -> tuple[str, list[str]]:
        m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(self(?:,\s*([^)]*))?\)", prompt)
        if not m:
            return "solve", ["nums"]
        method = m.group(1)
        raw = m.group(2) or ""
        params: list[str] = []
        for seg in raw.split(","):
            p = seg.split(":")[0].split("=")[0].strip().lstrip("*")
            if p and p != "self":
                params.append(p)
        return method, (params or ["nums"])

    def generate(
        self,
        prompt: str,
        step_idx: int,
        seed: int,
        *,
        temperature_override: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        _ = temperature_override
        self.total_calls += 1
        method, params = self._parse_method_and_params(prompt)
        injected = self._parse_injected_helpers(prompt)
        param_sig = ", ".join(params)
        tokens = build_sanitized_spec_tokens(prompt, max_tokens=4)
        tag = tokens[0] if tokens else "values"
        helper_suffix = f"{seed % 997:03d}"

        if step_idx == 0:
            code = (
                "class Solution:\n"
                f"    def {method}(self, {param_sig}):\n"
                "        acc = 0\n"
                "        return acc\n"
            )
            return f"```python\n{code}```\n", {
                "http_error": "",
                "truncated_input": False,
                "truncated_output": False,
                "eval_count": 24,
            }

        # Step >= 1: emit a pure, AST-audited helper (ast_stmts >= 5) and, when an injected
        # helper is available, invoke it directly inside Solution.<method>.
        h_name = f"aggregate_{tag}_{helper_suffix}"
        h_param = params[0] if params else "items"
        helper_def = (
            f"def {h_name}({h_param}, limit=0):\n"
            "    total = 0\n"
            "    if limit < 0:\n"
            "        limit = 0\n"
            "    if isinstance(" + h_param + ", (list, tuple)):\n"
            "        for item in " + h_param + ":\n"
            "            if isinstance(item, int):\n"
            "                total += item\n"
            "    return total + limit\n\n"
        )
        if injected:
            inj_name, inj_argc = injected[0]
            call_args = ", ".join(["0"] * inj_argc) if inj_argc > 0 else ""
            body_line = f"        base = {inj_name}({call_args})\n        return base + {h_name}({h_param}, 1)\n"
        else:
            body_line = f"        return {h_name}({h_param}, 1)\n"

        code = (
            helper_def
            + "class Solution:\n"
            + f"    def {method}(self, {param_sig}):\n"
            + body_line
        )
        return f"```python\n{code}```\n", {
            "http_error": "",
            "truncated_input": False,
            "truncated_output": False,
            "eval_count": 64,
        }


def _dry_run_eval_public(
    code: str,
    task: dict[str, Any],
    helpers_code: str,
    step_idx: int,
) -> dict[str, Any]:
    """AST-audit + compile check for `--dry-run`, simulating pass on step >= 1."""
    ep = str(task["entry_point"])
    method = str(task.get("method_name") or ep)
    ok_ast, ast_err, ast_stats = audit_v10_first_order_ast(code, ep, method)
    n_pub = max(1, len(list(task.get("public_asserts") or [])))
    if not ok_ast:
        return {
            "ast_ok": False,
            "ast_stats": ast_stats,
            "passed": 0,
            "total": n_pub,
            "pass_rate": 0.0,
            "crashes": 1,
            "timeout": False,
            "error": str(ast_err),
            "traces": [{"ok": False, "assert_src": "", "error_type": "ASTReject", "error_msg": str(ast_err)}],
        }
    try:
        ns: dict[str, Any] = {"__builtins__": __builtins__}
        if helpers_code.strip():
            exec(compile(helpers_code, "<helpers>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        return {
            "ast_ok": True,
            "ast_stats": ast_stats,
            "passed": 0,
            "total": n_pub,
            "pass_rate": 0.0,
            "crashes": 1,
            "timeout": False,
            "error": f"exec:{type(exc).__name__}:{exc}",
            "traces": [{"ok": False, "assert_src": "", "error_type": type(exc).__name__, "error_msg": str(exc)}],
        }

    passed_all = step_idx >= 1
    passed = n_pub if passed_all else 0
    traces = (
        [{"ok": True, "assert_src": a, "error_type": "", "error_msg": ""} for a in list(task.get("public_asserts") or [])]
        if passed_all
        else [
            {
                "ok": False,
                "assert_src": a,
                "error_type": "AssertionError",
                "error_msg": "dry_run_step0_fail",
            }
            for a in list(task.get("public_asserts") or [])
        ]
    )
    return {
        "ast_ok": True,
        "ast_stats": ast_stats,
        "passed": passed,
        "total": n_pub,
        "pass_rate": 100.0 if passed_all else 0.0,
        "crashes": 0,
        "timeout": False,
        "error": "",
        "traces": traces,
    }


def _dry_run_eval_hidden(
    code: str,
    task: dict[str, Any],
    helpers_code: str,
    passed_public: bool,
    has_helper_call: bool,
) -> dict[str, Any]:
    _ = (code, task, helpers_code)
    passed_all = bool(passed_public or has_helper_call)
    return {
        "passed_all": passed_all,
        "error": "" if passed_all else "dry_run_hidden_fail",
        "timeout": False,
    }


def _load_meta_graph_code(meta_graph_path: Path) -> tuple[str, str]:
    if meta_graph_path.exists():
        code = meta_graph_path.read_text(encoding="utf-8")
        ok, errs = audit_graph_v11_ast(code)
        if not ok:
            raise ValueError(f"meta_graph AST audit failed ({meta_graph_path}): {errs}")
        return code, sha256_text(code)
    return META_GRAPH_V11_FAIR_BASELINE_CODE, sha256_text(META_GRAPH_V11_FAIR_BASELINE_CODE)


def _run_arm_block(
    *,
    arm: str,
    block_id: int,
    block_tasks: list[dict[str, Any]],
    block_start_idx: int,
    meta_code: str,
    proposer: SmokeOllamaClient | DryRunMockProposer,
    registry: dict[str, dict[str, Any]],
    unique_registered_helpers: dict[str, dict[str, Any]],
    budget_llm: int,
    base_seed: int,
    explore_temperature: float,
    min_helper_stmts: int,
    rpc_timeout_sec: float,
    public_timeout_sec: float,
    hidden_timeout_sec: float,
    dry_run: bool,
) -> list[dict[str, Any]]:
    lib_enabled = arm[1] == "1"
    tree_enabled = arm[2] == "1"
    meta_cfg = {
        "budget_llm": int(budget_llm),
        "budget_eval": int(budget_llm),
        "n_tasks": len(block_tasks),
        "factor_a": False,
        "factor_b": bool(lib_enabled),
        "factor_c": bool(tree_enabled),
        "factor_d": False,
    }

    sess = MetaGraphV11JobSession(meta_code)
    rows: list[dict[str, Any]] = []
    try:
        sess.start()
        r_init = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_episode failed for arm={arm} block={block_id}: {r_init}")
        ep_state = sanitize_snapshot(r_init["result"], path="ep_state")

        for offset, task in enumerate(block_tasks):
            global_idx = block_start_idx + offset
            tid = str(task["task_id"])
            ep = str(task["entry_point"])
            method_name = str(task.get("method_name") or ep)
            pub_asserts = list(task.get("public_asserts") or [])
            spec_prompt = str(task.get("spec_prompt") or task.get("prompt") or "")
            spec_tokens = build_sanitized_spec_tokens(spec_prompt, max_tokens=48)
            param_names = _extract_task_param_names(task)

            rpc_calls = 1 if offset == 0 else 0
            rpc_errors = 0
            http_errors_task = 0
            trunc_errors_task = 0

            if offset > 0 and not lib_enabled:
                registry.clear()
                rpc_calls += 1
                r_re = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
                if r_re.get("ok") and isinstance(r_re.get("result"), dict):
                    ep_state = sanitize_snapshot(r_re["result"], path="ep_state")
                else:
                    rpc_errors += 1

            available_helpers = [
                {
                    "id": hid,
                    "name": h["name"],
                    "signature": h["signature"],
                    "arg_count": h["arg_count"],
                    "ast_stmts": h["ast_stmts"],
                    "param_names": list(h["param_names"]),
                    "hits": h["hits"],
                }
                for hid, h in registry.items()
            ]
            task_view = {
                "entry_point": ep,
                "method_name": method_name,
                "spec_tokens": spec_tokens,
                "param_names": param_names,
                "public_asserts": pub_asserts,
                "n_public": len(pub_asserts),
                "available_helpers": available_helpers,
            }

            select_helpers_callable = bool(lib_enabled and len(registry) > 0)
            chosen_ids: list[str] = []
            selected_helper_sigs: list[str] = []
            injected_helper_names: set[str] = set()
            injected_helpers_code = ""
            if select_helpers_callable:
                raw_ids = select_helpers_probe(task_view, available_helpers, max_k=3)
                chosen_ids = [hid for hid in raw_ids if hid in registry][:3]
                if chosen_ids:
                    selected_helper_sigs = [registry[hid]["signature"] for hid in chosen_ids]
                    injected_helper_names = {registry[hid]["name"] for hid in chosen_ids}
                    injected_helpers_code = (
                        "\n\n".join(registry[hid]["code"].rstrip() for hid in chosen_ids) + "\n"
                    )

            archive: list[dict[str, Any]] = []
            called_helpers_any: set[str] = set()
            called_helpers_by_attempt: list[list[str]] = []

            for llm_step in range(int(budget_llm)):
                parent_idx: int | None = None
                explore = False
                if llm_step > 0:
                    if tree_enabled:
                        rpc_calls += 1
                        r_act = sess.rpc(
                            "select_next_action",
                            {
                                "state": ep_state,
                                "task_view": task_view,
                                "archive": archive,
                                "gen_tests": [],
                                "llm_step": llm_step,
                                "budget_llm": int(budget_llm),
                            },
                            timeout_sec=rpc_timeout_sec,
                        )
                        if r_act.get("ok") and isinstance(r_act.get("result"), dict):
                            if isinstance(r_act["result"].get("state"), dict):
                                ep_state = sanitize_snapshot(r_act["result"]["state"], path="ep_state")
                            if str(r_act["result"].get("action", "solve")) == "stop":
                                break
                            p_raw = r_act["result"].get("parent_idx")
                            parent_idx = (
                                p_raw if (isinstance(p_raw, int) and 0 <= p_raw < len(archive)) else None
                            )
                            explore = bool(r_act["result"].get("explore", False))
                        else:
                            rpc_errors += 1
                            parent_idx = _greedy_best_idx_v11(archive)
                    else:
                        parent_idx = _greedy_best_idx_v11(archive)

                parent = archive[parent_idx] if parent_idx is not None else None
                prompt = build_fixed_v11_solve_prompt(task, parent, selected_helper_sigs)
                seed = int(base_seed) + global_idx * 1009 + llm_step * 97
                temp_override = explore_temperature if (explore or (llm_step > 0 and parent is None)) else None
                raw_resp, call_meta = proposer.generate(
                    prompt,
                    llm_step,
                    seed,
                    temperature_override=temp_override,
                )
                if call_meta.get("http_error"):
                    http_errors_task += 1
                if call_meta.get("truncated_input") or call_meta.get("truncated_output"):
                    trunc_errors_task += 1

                cand_code = _extract_v10_code(raw_resp)
                called_now = detect_called_helpers_in_ast(cand_code, injected_helper_names)
                called_helpers_by_attempt.append(called_now)
                called_helpers_any.update(called_now)

                if dry_run:
                    ev = _dry_run_eval_public(cand_code, task, injected_helpers_code, llm_step)
                else:
                    ev = eval_v10_public(cand_code, task, injected_helpers_code, timeout_sec=public_timeout_sec)

                c_ast = canon_ast_code(cand_code) if ev["ast_ok"] else ""
                archive.append(
                    {
                        "attempt_idx": llm_step,
                        "source": f"llm_step_{llm_step}",
                        "code": cand_code,
                        "code_sha12": sha256_text(cand_code)[:12],
                        "canon_sha12": sha256_text(c_ast)[:12] if c_ast else "",
                        "ast_ok": bool(ev["ast_ok"]),
                        "ast_stats": dict(ev["ast_stats"]),
                        "public_passed": int(ev["passed"]),
                        "public_total": int(ev["total"]),
                        "public_pass_rate": float(ev["pass_rate"]),
                        "crashes": int(ev["crashes"]),
                        "timeout": bool(ev["timeout"]),
                        "error": str(ev["error"]),
                        "traces": list(ev["traces"]),
                        "gen_test_results": None,
                    }
                )
                if ev["ast_ok"] and ev["total"] > 0 and ev["passed"] == ev["total"]:
                    break

            rpc_calls += 1
            r_fin = sess.rpc(
                "on_task_finished",
                {"state": ep_state, "task_view": task_view, "archive": archive, "diff_matrix": None},
                timeout_sec=rpc_timeout_sec,
            )
            sel_idx = _greedy_best_idx_v11(archive) if archive else 0
            if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
                if isinstance(r_fin["result"].get("state"), dict):
                    ep_state = sanitize_snapshot(r_fin["result"]["state"], path="ep_state")
                si = r_fin["result"].get("selected_idx")
                if isinstance(si, int) and 0 <= si < len(archive):
                    sel_idx = si
            else:
                rpc_errors += 1

            chosen_entry = archive[sel_idx] if archive else None
            passed_public = bool(
                chosen_entry is not None
                and chosen_entry.get("ast_ok")
                and chosen_entry.get("public_total", 0) > 0
                and chosen_entry.get("public_passed") == chosen_entry.get("public_total")
            )
            selected_code = str(chosen_entry["code"]) if chosen_entry is not None else ""
            called_helpers_selected = (
                called_helpers_by_attempt[sel_idx]
                if (0 <= sel_idx < len(called_helpers_by_attempt))
                else []
            )

            newly_registered_ids: list[str] = []
            if lib_enabled and passed_public and selected_code.strip():
                extracted = extract_pure_helpers(
                    selected_code,
                    method_name=method_name,
                    min_ast_stmts=int(min_helper_stmts),
                    max_helpers=2,
                )
                for h in extracted:
                    if not audit_helper_snippet_ast(str(h["code"]), str(h["name"])):
                        continue
                    if int(h["ast_stmts"]) < int(min_helper_stmts):
                        continue
                    hid = str(h["id"])
                    if hid in registry:
                        registry[hid]["hits"] += 1
                    elif len(registry) < 16:
                        registry[hid] = dict(h)
                    if hid not in unique_registered_helpers:
                        unique_registered_helpers[hid] = {
                            "id": hid,
                            "name": str(h["name"]),
                            "signature": str(h["signature"]),
                            "arg_count": int(h["arg_count"]),
                            "ast_stmts": int(h["ast_stmts"]),
                            "param_names": list(h["param_names"]),
                            "source_task_id": tid,
                        }
                        newly_registered_ids.append(hid)

            if chosen_entry is not None:
                if dry_run:
                    h_ev = _dry_run_eval_hidden(
                        selected_code,
                        task,
                        injected_helpers_code,
                        passed_public,
                        bool(called_helpers_selected),
                    )
                else:
                    h_ev = eval_v10_hidden(
                        selected_code,
                        task,
                        injected_helpers_code,
                        timeout_sec=hidden_timeout_sec,
                    )
            else:
                h_ev = {"passed_all": False, "error": "empty_archive", "timeout": False}

            rows.append(
                {
                    "task_id": tid,
                    "block_id": block_id,
                    "difficulty": str(task.get("difficulty", "")),
                    "llm_calls_used": len(archive),
                    "public_evals_used": len(archive),
                    "passed_public": passed_public,
                    "passed_hidden": bool(h_ev.get("passed_all", False)),
                    "hidden_timeout": bool(h_ev.get("timeout", False)),
                    "hidden_error": str(h_ev.get("error", ""))[:140],
                    "select_helpers_callable": select_helpers_callable,
                    "injected_helper_ids": chosen_ids,
                    "called_helpers_any_attempt": sorted(called_helpers_any),
                    "called_helpers_selected": list(called_helpers_selected),
                    "newly_registered_helper_ids": newly_registered_ids,
                    "rpc_calls": rpc_calls,
                    "rpc_errors": rpc_errors,
                    "http_errors": http_errors_task,
                    "truncation_errors": trunc_errors_task,
                }
            )
    finally:
        sess.close()
    return rows


def run_stage2_level2_smoke(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    meta_graph_path: Path = DEFAULT_META_GRAPH_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_tasks: int = 16,
    block_size: int = 4,
    registry_scope: str = "block",
    budget_llm: int = 8,
    base_seed: int = 300000,
    explore_temperature: float = 0.55,
    min_helper_stmts: int = 5,
    model: str = "qwen3.5:9b",
    num_ctx: int = 32768,
    num_predict: int = 768,
    num_gpu: int | None = 99,
    vram_cap_mib: int = VRAM_CAP_MIB,
    rpc_timeout_sec: float = 4.0,
    public_timeout_sec: float = 2.0,
    hidden_timeout_sec: float = 4.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    _guard_non_sealed_dataset(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if int(n_tasks) <= 0:
        raise ValueError("n_tasks must be > 0")
    if int(block_size) <= 0:
        raise ValueError("block_size must be > 0")
    if registry_scope not in ("block", "stream"):
        raise ValueError(f"Invalid registry_scope: {registry_scope}")

    dataset_sha256 = _sha256_file(dataset_path)
    all_tasks = json.loads(dataset_path.read_text(encoding="utf-8"))
    tasks = list(all_tasks[: int(n_tasks)])
    meta_code, meta_sha256 = _load_meta_graph_code(meta_graph_path)

    proposer: SmokeOllamaClient | DryRunMockProposer
    if dry_run:
        proposer = DryRunMockProposer()
    else:
        proposer = SmokeOllamaClient(
            model=model,
            temperature=0.0,
            num_predict=num_predict,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            vram_cap_mib=vram_cap_mib,
        )

    blocks: list[tuple[int, int, list[dict[str, Any]]]] = []
    for start in range(0, len(tasks), int(block_size)):
        blocks.append((len(blocks), start, tasks[start : start + int(block_size)]))

    arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    arm_registries: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in ARMS}
    arm_unique_helpers: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in ARMS}

    for block_id, start_idx, block_tasks in blocks:
        for arm in ARMS:
            if registry_scope == "block" or arm[1] != "1":
                arm_registries[arm].clear()
            rows = _run_arm_block(
                arm=arm,
                block_id=block_id,
                block_tasks=block_tasks,
                block_start_idx=start_idx,
                meta_code=meta_code,
                proposer=proposer,
                registry=arm_registries[arm],
                unique_registered_helpers=arm_unique_helpers[arm],
                budget_llm=budget_llm,
                base_seed=base_seed,
                explore_temperature=explore_temperature,
                min_helper_stmts=min_helper_stmts,
                rpc_timeout_sec=rpc_timeout_sec,
                public_timeout_sec=public_timeout_sec,
                hidden_timeout_sec=hidden_timeout_sec,
                dry_run=dry_run,
            )
            arm_rows[arm].extend(rows)

    arms_summary: dict[str, Any] = {}
    for arm in ARMS:
        rows = arm_rows[arm]
        n = max(1, len(rows))
        n_hidden = sum(1 for r in rows if r["passed_hidden"])
        n_public = sum(1 for r in rows if r["passed_public"])
        callable_tasks = sum(1 for r in rows if r["select_helpers_callable"])
        injected_tasks = sum(1 for r in rows if r["injected_helper_ids"])
        inj_rate = (injected_tasks / float(callable_tasks)) if callable_tasks > 0 else 0.0
        call_any = sum(1 for r in rows if r["called_helpers_any_attempt"])
        call_sel = sum(1 for r in rows if r["called_helpers_selected"])
        uniq_helpers = arm_unique_helpers[arm]
        arms_summary[arm] = {
            "arm": arm,
            "factors": {"A": False, "B": arm[1] == "1", "C": arm[2] == "1", "D": False},
            "n_tasks": len(rows),
            "n_passed_public": n_public,
            "n_passed_hidden": n_hidden,
            "hidden_pass_rate": round(100.0 * n_hidden / float(n), 4),
            "total_llm_calls": sum(int(r["llm_calls_used"]) for r in rows),
            "total_public_evals": sum(int(r["public_evals_used"]) for r in rows),
            "total_rpc_calls": sum(int(r["rpc_calls"]) for r in rows),
            "total_rpc_errors": sum(int(r["rpc_errors"]) for r in rows),
            "total_http_errors": sum(int(r["http_errors"]) for r in rows),
            "total_truncation_errors": sum(int(r["truncation_errors"]) for r in rows),
            "registered_helpers_total": len(uniq_helpers),
            "registered_helpers": list(uniq_helpers.values()),
            "select_helpers_callable_tasks": callable_tasks,
            "helper_injected_tasks": injected_tasks,
            "helper_injection_rate": round(inj_rate, 4),
            "tasks_with_helper_call_any_attempt": call_any,
            "tasks_with_helper_call_selected": call_sel,
            "per_task": rows,
        }

    s0010 = arms_summary["0010"]
    s0110 = arms_summary["0110"]
    block_diffs: list[int] = []
    for block_id, _, _ in blocks:
        p0 = sum(1 for r in arm_rows["0010"] if r["block_id"] == block_id and r["passed_hidden"])
        p1 = sum(1 for r in arm_rows["0110"] if r["block_id"] == block_id and r["passed_hidden"])
        block_diffs.append(p1 - p0)

    total_rpc_errors = int(s0010["total_rpc_errors"]) + int(s0110["total_rpc_errors"])
    total_http_errors = int(s0010["total_http_errors"]) + int(s0110["total_http_errors"])
    total_trunc_errors = int(s0010["total_truncation_errors"]) + int(s0110["total_truncation_errors"])

    g1_ok = int(s0110["registered_helpers_total"]) >= 3
    g2_ok = int(s0110["select_helpers_callable_tasks"]) > 0 and float(s0110["helper_injection_rate"]) >= 0.25
    g3_ok = int(s0110["tasks_with_helper_call_any_attempt"]) >= 1
    g4_ok = (
        int(s0110["n_passed_hidden"]) >= int(s0010["n_passed_hidden"])
        and total_rpc_errors == 0
        and total_http_errors == 0
        and total_trunc_errors == 0
    )

    summary: dict[str, Any] = {
        "stage_scope": STAGE_SCOPE,
        "dry_run": bool(dry_run),
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "meta_graph_path": str(meta_graph_path),
        "meta_graph_sha256": meta_sha256,
        "model": "dry_run_mock" if dry_run else str(model),
        "n_tasks": len(tasks),
        "block_size": int(block_size),
        "n_blocks": len(blocks),
        "registry_scope": registry_scope,
        "budget_llm_per_task": int(budget_llm),
        "min_helper_stmts": int(min_helper_stmts),
        "peak_vram_mib": int(proposer.peak_vram_mib),
        "arms": arms_summary,
        "comparison": {
            "hidden_pass_0010": int(s0010["n_passed_hidden"]),
            "hidden_pass_0110": int(s0110["n_passed_hidden"]),
            "hidden_pass_rate_0010": float(s0010["hidden_pass_rate"]),
            "hidden_pass_rate_0110": float(s0110["hidden_pass_rate"]),
            "delta_hidden_pass": int(s0110["n_passed_hidden"]) - int(s0010["n_passed_hidden"]),
            "delta_hidden_pass_rate_pt": round(
                float(s0110["hidden_pass_rate"]) - float(s0010["hidden_pass_rate"]), 4
            ),
            "block_diffs": block_diffs,
        },
        "gate_evaluation": {
            "gate_1_registered_helpers_ge_3": {
                "passed": g1_ok,
                "actual": int(s0110["registered_helpers_total"]),
                "threshold": 3,
                "min_ast_stmts": int(min_helper_stmts),
            },
            "gate_2_injection_rate_ge_25pct": {
                "passed": g2_ok,
                "actual": float(s0110["helper_injection_rate"]),
                "threshold": 0.25,
                "injected_tasks": int(s0110["helper_injected_tasks"]),
                "callable_tasks": int(s0110["select_helpers_callable_tasks"]),
            },
            "gate_3_helper_ast_call_ge_1_task": {
                "passed": g3_ok,
                "actual": int(s0110["tasks_with_helper_call_any_attempt"]),
                "selected_actual": int(s0110["tasks_with_helper_call_selected"]),
                "threshold": 1,
            },
            "gate_4_train_non_inferior_and_zero_errors": {
                "passed": g4_ok,
                "hidden_pass_0110": int(s0110["n_passed_hidden"]),
                "hidden_pass_0010": int(s0010["n_passed_hidden"]),
                "rpc_errors": total_rpc_errors,
                "http_errors": total_http_errors,
                "truncation_errors": total_trunc_errors,
            },
            "all_gates_passed": bool(g1_ok and g2_ok and g3_ok and g4_ok),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="M2-v15 Stage 2 Level 2 Micro-Smoke (leetcode_train_mh.json, 0010 vs 0110)"
    )
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    p.add_argument("--meta-graph", type=Path, default=DEFAULT_META_GRAPH_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--n-tasks", type=int, default=16)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--registry-scope", choices=("block", "stream"), default="block")
    p.add_argument("--budget-llm", type=int, default=8)
    p.add_argument("--base-seed", type=int, default=300000)
    p.add_argument("--explore-temperature", type=float, default=0.55)
    p.add_argument("--min-helper-stmts", type=int, default=5)
    p.add_argument("--model", type=str, default="qwen3.5:9b")
    p.add_argument("--num-ctx", type=int, default=32768)
    p.add_argument("--num-predict", type=int, default=768)
    p.add_argument("--num-gpu", type=int, default=99)
    p.add_argument("--vram-cap-mib", type=int, default=VRAM_CAP_MIB)
    p.add_argument("--dry-run", action="store_true", help="Run with offline mock LLM (no Ollama calls)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_stage2_level2_smoke(
        dataset_path=args.dataset,
        meta_graph_path=args.meta_graph,
        output_dir=args.output_dir,
        n_tasks=args.n_tasks,
        block_size=args.block_size,
        registry_scope=args.registry_scope,
        budget_llm=args.budget_llm,
        base_seed=args.base_seed,
        explore_temperature=args.explore_temperature,
        min_helper_stmts=args.min_helper_stmts,
        model=args.model,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        num_gpu=args.num_gpu,
        vram_cap_mib=args.vram_cap_mib,
        dry_run=args.dry_run,
    )
    gates = summary["gate_evaluation"]
    comp = summary["comparison"]
    print(
        json.dumps(
            {
                "stage_scope": summary["stage_scope"],
                "dry_run": summary["dry_run"],
                "n_tasks": summary["n_tasks"],
                "comparison": comp,
                "gate_evaluation": gates,
                "output": str(args.output_dir / "summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
