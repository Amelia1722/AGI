"""Phase M2-v8: Pure-CPU 2nd-Order Program-Synthesis Meta-Evolver ABI (Win32 Job Object Isolated).

All arms share the EXACT SAME host-owned universal combinator library (`PRIMITIVE_SPECS`)
and strict metered primitive evaluation budget (`budget_evals`, default 240 per task):
- 2nd-order editable pure-stdlib module `meta_synth_v8.py` (<= 600 lines, zero domain vocab, Win32 Job isolated):
    1. `init_episode(meta_cfg: dict) -> dict`
    2. `propose_batch(state: dict, train_pairs: list, archive: list[dict], max_batch: int) -> dict`
         -> {'state': dict, 'candidates': [prog_ast, ...]}
    3. `on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict`
         -> {'state': dict, 'selected_idx': int, 'reason': str}
- Includes TWO strong zero-handicap baselines sharing the EXACT SAME `PRIMITIVE_SPECS` and `budget_evals`:
    1. `META_V8_FAIR_BASELINE_CODE` (`M_0_FAIR`): Classical Breadth-First + Greedy Partial-Match Hill-Climbing.
    2. `META_V8_UNIFORM_GP_CODE` (`M_0_UNIFORM_GP`): Seeded Genetic Programming (random depth 1-3 + tournament + mutation + crossover).
"""
from __future__ import annotations

import ast
import ctypes
import json
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_sandbox import (
    CREATE_NO_WINDOW,
    CREATE_SUSPENDED,
    FORBIDDEN_ATTR_NAMES,
    FORBIDDEN_CALL_NAMES,
    HANDLE_FLAG_INHERIT,
    JOB_MEMORY_MB_DEFAULT,
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_JOB_MEMORY,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation,
    MAX_META_AGENT_LINES,
    PROCESS_INFORMATION,
    SAFE_STDLIB_IMPORTS,
    SECURITY_ATTRIBUTES,
    STARTF_USESTDHANDLES,
    STARTUPINFOW,
    MetaSandboxError,
    _close_handle,
    _write_all,
    count_ast_stmts,
    kernel32,
    scan_banned_domain_vocab,
    sha12_text,
)
from m2_hyper_rsi.m2_v5_synth_abi import BANNED_SYNTH_DOMAIN_VOCAB
from m2_hyper_rsi.m2_v8_prog_dsl import (
    MAX_PIPELINE_LEN,
    PRIMITIVE_SPECS,
    eval_dsl_program,
    normalize_program,
    program_key,
)

REQUIRED_META_V8_ABI: dict[str, int] = {
    "init_episode": 1,
    "propose_batch": 4,
    "on_task_finished": 3,
}


def audit_meta_v8_ast(code: str) -> tuple[bool, list[str]]:
    """Strict constitutional AST audit for pure-stdlib 2nd-order `meta_synth_v8.py`."""
    errors: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"]
    lines = code.splitlines()
    if len(lines) > MAX_META_AGENT_LINES:
        errors.append(f"line_count={len(lines)} > {MAX_META_AGENT_LINES}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc}"]

    func_args: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            func_args[node.name] = len(node.args.args)

    for fname, req_argc in REQUIRED_META_V8_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function: {fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in SAFE_STDLIB_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    errors.extend(scan_banned_domain_vocab(code))
    low = code.lower()
    for term in sorted(BANNED_SYNTH_DOMAIN_VOCAB):
        if term in low:
            errors.append(f"banned_synth_domain_vocab: {term}")
    return len(errors) == 0, errors


# ---------------- Win32 Job Object Isolated 2nd-Order Worker ----------------

_META_V8_WORKER = r'''
import importlib.util
import json
import sys

def main() -> int:
    mod_path = sys.argv[1]
    spec = importlib.util.spec_from_file_location("meta_synth_v8", mod_path)
    if spec is None or spec.loader is None:
        sys.stdout.write(json.dumps({"ok": False, "error": "load_failed"}) + "\n")
        sys.stdout.flush()
        return 1
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"import_error:{type(exc).__name__}:{exc}"}) + "\n")
        sys.stdout.flush()
        return 1
    fns = {}
    for name in ("init_episode", "propose_batch", "on_task_finished"):
        fn = getattr(mod, name, None)
        if not callable(fn):
            sys.stdout.write(json.dumps({"ok": False, "error": f"missing_callable:{name}"}) + "\n")
            sys.stdout.flush()
            return 1
        fns[name] = fn
    sys.stdout.write(json.dumps({"ok": True, "ready": True}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"bad_json:{exc}"}) + "\n")
            sys.stdout.flush()
            continue
        op = req.get("op")
        if op == "__shutdown__":
            break
        args = req.get("args") or {}
        try:
            if op == "init_episode":
                res = fns["init_episode"](args["meta_cfg"])
            elif op == "propose_batch":
                res = fns["propose_batch"](
                    args["state"], args["train_pairs"], args["archive"], args["max_batch"]
                )
            elif op == "on_task_finished":
                res = fns["on_task_finished"](args["state"], args["train_pairs"], args["archive"])
            else:
                sys.stdout.write(json.dumps({"ok": False, "error": f"unknown_op:{op}"}) + "\n")
                sys.stdout.flush()
                continue
            sys.stdout.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False, allow_nan=False) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"runtime_error:{type(exc).__name__}:{exc}"}) + "\n")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class MetaSynthV8JobSession:
    """Win32 Job Object OS-isolated RPC session for executing 2nd-order `meta_synth_v8.py`."""

    def __init__(
        self,
        meta_code: str,
        *,
        memory_mb: int = JOB_MEMORY_MB_DEFAULT,
        startup_timeout_sec: float = 5.0,
    ) -> None:
        ok, errs = audit_meta_v8_ast(meta_code)
        if not ok:
            raise MetaSandboxError(f"meta_synth_v8 failed AST audit: {errs}")
        self.meta_code = meta_code
        self.memory_mb = int(memory_mb)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._job_handle: Any = None
        self._proc_handle: Any = None
        self._stdin_w: Any = None
        self._stdout_r: Any = None
        self._closed = False

    def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v8_synth_job_")
        tp = Path(self._tmpdir.name)
        worker = tp / "_worker.py"
        meta_file = tp / "meta_synth_v8.py"
        worker.write_text(_META_V8_WORKER, encoding="utf-8")
        meta_file.write_text(self.meta_code, encoding="utf-8")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        in_r, in_w = ctypes.c_void_p(), ctypes.c_void_p()
        out_r, out_w = ctypes.c_void_p(), ctypes.c_void_p()
        if not kernel32.CreatePipe(ctypes.byref(in_r), ctypes.byref(in_w), ctypes.byref(sa), 0):
            raise MetaSandboxError("CreatePipe stdin failed")
        if not kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), ctypes.byref(sa), 0):
            _close_handle(in_r)
            _close_handle(in_w)
            raise MetaSandboxError("CreatePipe stdout failed")

        kernel32.SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise MetaSandboxError("CreateJobObjectW failed")
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = self.memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            _close_handle(job)
            raise MetaSandboxError("SetInformationJobObject failed")

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = out_w

        pi = PROCESS_INFORMATION()
        cmd = f'"{sys.executable}" -B -X utf8 -I "{worker}" "{meta_file}"'
        ok_proc = kernel32.CreateProcessW(
            None, cmd, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(tp), ctypes.byref(si), ctypes.byref(pi)
        )
        _close_handle(in_r)
        _close_handle(out_w)
        if not ok_proc:
            _close_handle(in_w)
            _close_handle(out_r)
            _close_handle(job)
            raise MetaSandboxError("CreateProcessW failed")

        if not kernel32.AssignProcessToJobObject(job, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            _close_handle(pi.hThread)
            _close_handle(pi.hProcess)
            _close_handle(in_w)
            _close_handle(out_r)
            _close_handle(job)
            raise MetaSandboxError("AssignProcessToJobObject failed")

        kernel32.ResumeThread(pi.hThread)
        _close_handle(pi.hThread)

        self._job_handle = job
        self._proc_handle = pi.hProcess
        self._stdin_w = in_w
        self._stdout_r = out_r

        ready = self._read_line_timeout(self.startup_timeout_sec)
        if not ready:
            self.close()
            raise MetaSandboxError("Worker failed ready handshake")
        msg = json.loads(ready)
        if not msg.get("ok"):
            self.close()
            raise MetaSandboxError(f"Worker startup error: {msg}")

    def _read_line_timeout(self, timeout_sec: float) -> str:
        buf: list[bytes] = []
        done = threading.Event()

        def _reader() -> None:
            ch = ctypes.create_string_buffer(1)
            nread = ctypes.c_uint32(0)
            while True:
                ok = kernel32.ReadFile(self._stdout_r, ch, 1, ctypes.byref(nread), None)
                if not ok or nread.value == 0:
                    break
                b = ch.raw[:1]
                buf.append(b)
                if b == b"\n":
                    break
            done.set()

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        if not done.wait(timeout_sec):
            return ""
        return b"".join(buf).decode("utf-8", errors="replace").strip()

    def rpc(self, op: str, args: dict[str, Any], *, timeout_sec: float = 4.0) -> dict[str, Any]:
        payload = (json.dumps({"op": op, "args": args}, ensure_ascii=False) + "\n").encode("utf-8")
        _write_all(self._stdin_w, payload)
        line = self._read_line_timeout(timeout_sec)
        if not line:
            raise MetaSandboxError(f"RPC timeout or EOF on op={op!r}")
        return json.loads(line)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._stdin_w:
                _write_all(self._stdin_w, b'{"op":"__shutdown__"}\n')
        except Exception:
            pass
        _close_handle(self._stdin_w)
        _close_handle(self._stdout_r)
        _close_handle(self._proc_handle)
        _close_handle(self._job_handle)
        self._stdin_w = None
        self._stdout_r = None
        self._proc_handle = None
        self._job_handle = None
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except Exception:
                pass
            self._tmpdir = None


# ---------------- Strong Zero-Handicap Baselines ----------------

META_V8_FAIR_BASELINE_CODE = r'''"""Strong Classical Baseline M_0_FAIR: Breadth-First + Greedy Partial-Match Hill-Climbing."""
from __future__ import annotations

import collections


def init_episode(meta_cfg: dict) -> dict:
    return {
        "budget_evals": int(meta_cfg.get("budget_evals", 240)),
        "primitives": dict(meta_cfg.get("primitives") or {}),
    }


def _extract_vals(train_pairs: list) -> tuple[int, list[int], list[int]]:
    ic: collections.Counter = collections.Counter()
    oc: collections.Counter = collections.Counter()
    for a, b in train_pairs:
        ic.update(a)
        oc.update(b)
    bg = int(ic.most_common(1)[0][0]) if ic else 0
    in_vals = [int(v) for v, _ in ic.most_common(4)]
    out_vals = [int(v) for v, _ in oc.most_common(4)]
    return bg, in_vals, out_vals


def _atomic_steps(primitives: dict, train_pairs: list) -> list[dict]:
    bg, in_vals, out_vals = _extract_vals(train_pairs)
    all_vals = list(dict.fromkeys([bg] + in_vals[:3] + out_vals[:2]))
    steps: list[dict] = []
    for op, spec in primitives.items():
        ar = int(spec.get("arity", 0))
        at = str(spec.get("arg_type", ""))
        if ar == 0:
            steps.append({"op": op, "args": []})
        elif at == "pos_k":
            for k in (1, 2, 3, 4):
                steps.append({"op": op, "args": [k]})
        elif at == "signed_idx":
            for idx in (0, 1, 2, -1, -2):
                steps.append({"op": op, "args": [idx]})
        elif at == "signed_k":
            for k in (1, -1, 2, -2, 3, -3):
                steps.append({"op": op, "args": [k]})
        elif at == "small_k":
            for k in (2, 3):
                steps.append({"op": op, "args": [k]})
        elif at == "flag":
            for fl in (0, 1):
                steps.append({"op": op, "args": [fl]})
        elif at == "stat_id":
            for sid in (0, 1, 2, 3, 4):
                steps.append({"op": op, "args": [sid]})
        elif at == "val":
            for v in all_vals[:3]:
                steps.append({"op": op, "args": [v]})
        elif at == "start_step":
            for st, sp in ((0, 2), (1, 2), (0, 3)):
                steps.append({"op": op, "args": [st, sp]})
        elif at == "signed_k_val":
            for k in (1, -1, 2, -2, 3, -3):
                steps.append({"op": op, "args": [k, bg]})
        elif at == "val_flag":
            for fl in (0, 1):
                steps.append({"op": op, "args": [bg, fl]})
        elif at == "val_optval":
            steps.append({"op": op, "args": [bg, -1]})
            for v in out_vals[:2]:
                if v != bg:
                    steps.append({"op": op, "args": [bg, v]})
        elif at == "val_small_k":
            for k in (2, 3):
                steps.append({"op": op, "args": [bg, k]})
        elif at == "val_val":
            for a in in_vals[:2]:
                for b in out_vals[:2]:
                    if a != b:
                        steps.append({"op": op, "args": [a, b]})
    return steps


def _pkey(prog: list[dict]) -> str:
    return ";".join(f"{s['op']}({','.join(str(a) for a in s['args'])})" for s in prog)


def propose_batch(state: dict, train_pairs: list, archive: list[dict], max_batch: int) -> dict:
    if max_batch <= 0:
        return {"state": dict(state), "candidates": []}
    prims = dict(state.get("primitives") or {})
    atoms = _atomic_steps(prims, train_pairs)
    seen = {str(it.get("prog_key", "")) for it in archive}
    cands: list[list[dict]] = []

    def _add(p: list[dict]) -> None:
        k = _pkey(p)
        if k not in seen and len(cands) < max_batch:
            seen.add(k)
            cands.append(p)

    # Phase 1: Depth-1 breadth-first scan
    for st in atoms:
        if len(cands) >= max_batch:
            break
        _add([st])

    # Phase 2: Greedy partial-match hill-climbing (extend top archive programs by 1 step)
    if len(cands) < max_batch and archive:
        ranked = sorted(
            [it for it in archive if it.get("valid") and int(it.get("depth", 9)) < 4],
            key=lambda it: (float(it.get("train_pass_rate", 0.0)), float(it.get("elem_sim", 0.0)), -int(it.get("depth", 9))),
            reverse=True,
        )
        for parent in ranked[:8]:
            if len(cands) >= max_batch:
                break
            p_ast = list(parent.get("prog") or [])
            for st in atoms:
                if len(cands) >= max_batch:
                    break
                _add(p_ast + [st])

    return {"state": dict(state), "candidates": cands[:max_batch]}


def on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict:
    _ = train_pairs
    if not archive:
        return {"state": dict(state), "selected_idx": 0, "reason": "empty"}
    best_i = 0
    best_k = (-1, -1.0, -1.0, -99)
    for i, it in enumerate(archive):
        v = 1 if it.get("valid") else 0
        pr = float(it.get("train_pass_rate", 0.0))
        sim = float(it.get("elem_sim", 0.0))
        d = int(it.get("depth", 99))
        k = (v, pr, sim, -d)
        if k > best_k:
            best_k = k
            best_i = i
    return {"state": dict(state), "selected_idx": best_i, "reason": "m0_fair_best_mdl"}
'''

META_V8_UNIFORM_GP_CODE = r'''"""Strong Anti-Cheat Control M_0_UNIFORM_GP: Seeded Genetic Programming Over Same Combinators."""
from __future__ import annotations

import collections
import random


def init_episode(meta_cfg: dict) -> dict:
    return {
        "budget_evals": int(meta_cfg.get("budget_evals", 240)),
        "primitives": dict(meta_cfg.get("primitives") or {}),
        "call_n": 0,
    }


def _atomic_steps(primitives: dict, train_pairs: list) -> list[dict]:
    ic: collections.Counter = collections.Counter()
    oc: collections.Counter = collections.Counter()
    for a, b in train_pairs:
        ic.update(a)
        oc.update(b)
    bg = int(ic.most_common(1)[0][0]) if ic else 0
    in_vals = [int(v) for v, _ in ic.most_common(4)]
    out_vals = [int(v) for v, _ in oc.most_common(4)]
    all_vals = list(dict.fromkeys([bg] + in_vals[:3] + out_vals[:2]))
    steps: list[dict] = []
    for op, spec in primitives.items():
        ar = int(spec.get("arity", 0))
        at = str(spec.get("arg_type", ""))
        if ar == 0:
            steps.append({"op": op, "args": []})
        elif at == "pos_k":
            for k in (1, 2, 3, 4):
                steps.append({"op": op, "args": [k]})
        elif at == "signed_idx":
            for idx in (0, 1, 2, -1, -2):
                steps.append({"op": op, "args": [idx]})
        elif at == "signed_k":
            for k in (1, -1, 2, -2, 3, -3):
                steps.append({"op": op, "args": [k]})
        elif at == "small_k":
            for k in (2, 3):
                steps.append({"op": op, "args": [k]})
        elif at == "flag":
            for fl in (0, 1):
                steps.append({"op": op, "args": [fl]})
        elif at == "stat_id":
            for sid in (0, 1, 2, 3, 4):
                steps.append({"op": op, "args": [sid]})
        elif at == "val":
            for v in all_vals[:3]:
                steps.append({"op": op, "args": [v]})
        elif at == "start_step":
            for st, sp in ((0, 2), (1, 2), (0, 3)):
                steps.append({"op": op, "args": [st, sp]})
        elif at == "signed_k_val":
            for k in (1, -1, 2, -2, 3, -3):
                steps.append({"op": op, "args": [k, bg]})
        elif at == "val_flag":
            for fl in (0, 1):
                steps.append({"op": op, "args": [bg, fl]})
        elif at == "val_optval":
            steps.append({"op": op, "args": [bg, -1]})
            for v in out_vals[:2]:
                if v != bg:
                    steps.append({"op": op, "args": [bg, v]})
        elif at == "val_small_k":
            for k in (2, 3):
                steps.append({"op": op, "args": [bg, k]})
        elif at == "val_val":
            for a in in_vals[:2]:
                for b in out_vals[:2]:
                    if a != b:
                        steps.append({"op": op, "args": [a, b]})
    return steps


def _pkey(prog: list[dict]) -> str:
    return ";".join(f"{s['op']}({','.join(str(a) for a in s['args'])})" for s in prog)


def propose_batch(state: dict, train_pairs: list, archive: list[dict], max_batch: int) -> dict:
    ns = dict(state)
    cn = int(ns.get("call_n", 0))
    ns["call_n"] = cn + 1
    if max_batch <= 0:
        return {"state": ns, "candidates": []}
    rng = random.Random(20261 + cn * 6971)
    atoms = _atomic_steps(dict(ns.get("primitives") or {}), train_pairs)
    seen = {str(it.get("prog_key", "")) for it in archive}
    cands: list[list[dict]] = []

    def _add(p: list[dict]) -> None:
        if not (1 <= len(p) <= 4):
            return
        k = _pkey(p)
        if k not in seen and len(cands) < max_batch:
            seen.add(k)
            cands.append(p)

    valid_arch = [it for it in archive if it.get("valid")]
    tries = 0
    while len(cands) < max_batch and tries < max_batch * 12:
        tries += 1
        if len(valid_arch) < 20 or rng.random() < 0.35:
            d = rng.choice((1, 1, 2, 2, 3))
            _add([rng.choice(atoms) for _ in range(d)])
        else:
            # Tournament selection + point mutation or crossover
            pool = rng.sample(valid_arch, min(4, len(valid_arch)))
            p1 = max(pool, key=lambda it: (float(it.get("train_pass_rate", 0.0)), float(it.get("elem_sim", 0.0)), -int(it.get("depth", 9))))
            ast1 = list(p1.get("prog") or [])
            r = rng.random()
            if r < 0.45 and len(ast1) < 4:
                _add(ast1 + [rng.choice(atoms)])
            elif r < 0.75:
                idx = rng.randrange(len(ast1))
                ast2 = list(ast1)
                ast2[idx] = rng.choice(atoms)
                _add(ast2)
            else:
                pool2 = rng.sample(valid_arch, min(4, len(valid_arch)))
                p2 = max(pool2, key=lambda it: (float(it.get("train_pass_rate", 0.0)), float(it.get("elem_sim", 0.0))))
                ast2 = list(p2.get("prog") or [])
                child = (ast1[:1] + ast2[-1:])[:4]
                _add(child)

    return {"state": ns, "candidates": cands[:max_batch]}


def on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict:
    _ = train_pairs
    if not archive:
        return {"state": dict(state), "selected_idx": 0, "reason": "empty"}
    best_i = 0
    best_k = (-1, -1.0, -1.0, -99)
    for i, it in enumerate(archive):
        v = 1 if it.get("valid") else 0
        pr = float(it.get("train_pass_rate", 0.0))
        sim = float(it.get("elem_sim", 0.0))
        d = int(it.get("depth", 99))
        k = (v, pr, sim, -d)
        if k > best_k:
            best_k = k
            best_i = i
    return {"state": dict(state), "selected_idx": best_i, "reason": "gp_best_mdl"}
'''


def run_v8_synth_stream(
    tasks: list[dict[str, Any]],
    meta_code: str,
    *,
    budget_evals: int = 240,
    batch_size: int = 32,
    enable_skill_library: bool = True,
    rpc_timeout_sec: float = 4.0,
) -> dict[str, Any]:
    """Execute a 2nd-order pure-CPU program synthesizer over a causal task stream under STRICT equal budget."""
    ok_ast, errs = audit_meta_v8_ast(meta_code)
    if not ok_ast:
        raise ValueError(f"meta_synth_v8 failed AST audit: {errs}")

    lines = len(meta_code.splitlines())
    stmts = count_ast_stmts(meta_code)
    mdl = 0.0
    if lines > 360:
        mdl += 2.5 * min(1.0, (lines - 360) / 240.0)
    if stmts > 260:
        mdl += 2.0 * min(1.0, (stmts - 260) / 220.0)
    mdl = round(mdl, 4)

    meta_cfg = {
        "budget_evals": int(budget_evals),
        "batch_size": int(batch_size),
        "max_pipeline_len": MAX_PIPELINE_LEN,
        "primitives": PRIMITIVE_SPECS,
        "n_tasks": len(tasks),
    }

    sess = MetaSynthV8JobSession(meta_code)
    per_task: list[dict[str, Any]] = []
    per_task_anon: dict[str, float] = {}
    total_evals = 0
    total_rpc_errors = 0

    try:
        sess.start()
        r_init = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_episode failed: {r_init}")
        ep_state = sanitize_snapshot(r_init["result"], path="ep_state")

        for idx, task in enumerate(tasks):
            if not enable_skill_library:
                r_re = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
                if r_re.get("ok") and isinstance(r_re.get("result"), dict):
                    ep_state = sanitize_snapshot(r_re["result"], path="ep_state")

            train_pairs = [(list(a), list(b)) for a, b in task["train_pairs"]]
            eval_pairs = [(list(a), list(b)) for a, b in task["eval_pairs"]]
            train_json = [[a, b] for a, b in train_pairs]

            archive: list[dict[str, Any]] = []
            seen_keys: set[str] = set()
            evals_used = 0
            solved_train = False
            empty_rounds = 0

            while evals_used < int(budget_evals) and not solved_train:
                rem = int(budget_evals) - evals_used
                ask = min(int(batch_size), rem)
                r_b = sess.rpc(
                    "propose_batch",
                    {
                        "state": ep_state,
                        "train_pairs": train_json,
                        "archive": archive,
                        "max_batch": ask,
                    },
                    timeout_sec=rpc_timeout_sec,
                )
                if r_b.get("ok") and isinstance(r_b.get("result"), dict):
                    if isinstance(r_b["result"].get("state"), dict):
                        ep_state = sanitize_snapshot(r_b["result"]["state"], path="ep_state")
                    cands = list(r_b["result"].get("candidates") or [])[:ask]
                else:
                    total_rpc_errors += 1
                    break

                progressed = False
                for cand in cands:
                    if evals_used >= int(budget_evals):
                        break
                    norm = normalize_program(cand)
                    if norm is not None:
                        pk = program_key(norm)
                        if pk in seen_keys:
                            continue
                        seen_keys.add(pk)
                    ev = eval_dsl_program(cand, train_pairs)
                    evals_used += 1
                    progressed = True
                    entry = {
                        "idx": len(archive),
                        "valid": bool(ev["valid"]),
                        "prog": ev.get("prog"),
                        "prog_key": str(ev["prog_key"]),
                        "depth": int(ev["depth"]),
                        "train_passed": int(ev["passed"]),
                        "train_total": int(ev["total"]),
                        "train_pass_rate": float(ev["pass_rate"]),
                        "elem_sim": float(ev["elem_sim"]),
                        "error": str(ev["error"]),
                        "traces": list(ev["traces"]),
                    }
                    archive.append(entry)
                    if ev["valid"] and ev["total"] > 0 and ev["passed"] == ev["total"]:
                        solved_train = True
                        break

                if not progressed:
                    empty_rounds += 1
                    if empty_rounds >= 2:
                        break

            # Mechanical Rule-6 primitive compute assertion!
            assert evals_used <= int(budget_evals), f"Eval budget exceeded: {evals_used} > {budget_evals}"
            total_evals += evals_used

            selected_idx = 0
            sel_reason = "fallback_0"
            r_fin = sess.rpc(
                "on_task_finished",
                {"state": ep_state, "train_pairs": train_json, "archive": archive},
                timeout_sec=rpc_timeout_sec,
            )
            if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
                if isinstance(r_fin["result"].get("state"), dict):
                    ep_state = sanitize_snapshot(r_fin["result"]["state"], path="ep_state")
                ci = int(r_fin["result"].get("selected_idx", 0))
                if 0 <= ci < len(archive):
                    selected_idx = ci
                sel_reason = str(r_fin["result"].get("reason", ""))
            else:
                total_rpc_errors += 1

            sel_prog = archive[selected_idx].get("prog") if archive else [{"op": "id", "args": []}]
            sel_key = str(archive[selected_idx].get("prog_key", "")) if archive else "id()"
            sel_train_pr = float(archive[selected_idx].get("train_pass_rate", 0.0)) if archive else 0.0

            # External blind evaluation on held-out `eval_pairs` (NEVER visible to meta_synth_v8!)
            heldout = eval_dsl_program(sel_prog, eval_pairs)
            exact_ok = 100.0 if (heldout["total"] > 0 and heldout["passed"] == heldout["total"]) else 0.0

            per_task.append(
                {
                    "task_id": str(task["task_id"]),
                    "domain": str(task.get("domain", "")),
                    "category": str(task.get("category", "")),
                    "eval_pass_rate": float(heldout["pass_rate"]),
                    "eval_exact_solve": exact_ok,
                    "selected_train_pass_rate": sel_train_pr,
                    "selected_prog_key": sel_key,
                    "selected_reason": sel_reason,
                    "evals_used": evals_used,
                }
            )
            per_task_anon[f"t{idx:02d}"] = round(float(heldout["pass_rate"]), 2)
    finally:
        sess.close()

    n = max(1, len(per_task))
    mean_eval_acc = sum(t["eval_pass_rate"] for t in per_task) / float(n)
    exact_solve_rate = sum(t["eval_exact_solve"] for t in per_task) / float(n)
    lib_size = len(ep_state.get("skills") or []) if isinstance(ep_state, dict) else 0

    return {
        "meta_sha12": sha12_text(meta_code),
        "line_count": lines,
        "ast_stmts": stmts,
        "mdl_penalty": mdl,
        "fitness": round(exact_solve_rate - mdl, 4),
        "exact_solve_rate": round(exact_solve_rate, 4),
        "mean_eval_acc": round(mean_eval_acc, 4),
        "exact_solved_count": sum(1 for t in per_task if t["eval_exact_solve"] >= 99.99),
        "total_tasks": len(per_task),
        "total_evals": total_evals,
        "avg_evals_per_task": round(total_evals / float(n), 2),
        "budget_evals_per_task": int(budget_evals),
        "final_skill_library_size": lib_size,
        "total_rpc_errors": total_rpc_errors,
        "per_task_anon": per_task_anon,
        "per_task": per_task,
    }


def build_v8_zero_hint_prompt(
    parent_code: str,
    parent_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    step: int,
    max_steps: int,
) -> str:
    """Strictly zero-hint outer prompt for pure-CPU 2nd-order program-synthesis meta-evolution."""
    hist_lines = [
        f"  step={h.get('step')} promoted={h.get('promoted')} fitness={h.get('fitness', 0.0):.3f} "
        f"exact={h.get('exact_solve_rate', 0.0):.2f}% ({h.get('exact_solved_count', 0)}/{h.get('total_tasks', 0)}) "
        f"mean_acc={h.get('mean_eval_acc', 0.0):.2f}% avg_evals={h.get('avg_evals_per_task', 0.0):.1f} "
        f"lib={h.get('final_skill_library_size', 0)}"
        for h in history[-5:]
    ]
    anon = parent_metrics.get("per_task_anon") or {}
    solved_n = sum(1 for v in anon.values() if float(v) >= 99.99)
    weak = ", ".join(f"{k}={v:.0f}" for k, v in sorted(anon.items(), key=lambda kv: float(kv[1]))[:12])
    return (
        f"Outer step {step}/{max_steps}: improve the 2nd-order pure-CPU program-synthesis meta-engine `meta_synth_v8.py`.\n"
        "Contract (pure stdlib, <= 600 lines, zero domain names, exact 3 functions):\n"
        "  - init_episode(meta_cfg: dict) -> dict\n"
        "  - propose_batch(state: dict, train_pairs: list, archive: list[dict], max_batch: int) -> dict\n"
        "  - on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict\n\n"
        "All candidate programs MUST be valid pipelines over `meta_cfg['primitives']` (depth 1..5).\n"
        "Every evaluated candidate costs 1 metered eval up to `meta_cfg['budget_evals']`.\n"
        "Current parent anonymous telemetry:\n"
        f"  fitness={parent_metrics.get('fitness', 0.0):.3f} | exact_solve={parent_metrics.get('exact_solve_rate', 0.0):.2f}% "
        f"({solved_n}/{len(anon)}) | mean_eval_acc={parent_metrics.get('mean_eval_acc', 0.0):.2f}% | "
        f"avg_evals={parent_metrics.get('avg_evals_per_task', 0.0):.1f} | lib={parent_metrics.get('final_skill_library_size', 0)} | "
        f"lines={parent_metrics.get('line_count', 0)}\n"
        f"  sample_unsolved_anon: {weak}\n\n"
        "Recent outer history:\n"
        + ("\n".join(hist_lines) if hist_lines else "  (none yet)")
        + f"\n\nCurrent parent source:\n```python\n{parent_code}```\n\n"
        "Return ONLY one complete ```python``` code block implementing the improved 2nd-order meta-synthesizer."
    )
