"""Stage 1 diagnostic hidden-test evaluator with post-candidate user-site resolution.

NON_OFFICIAL_DIAGNOSTIC_ADDENDUM:
Maintains `-I` isolation and `audit_v10_first_order_ast` while loading candidate code,
and appends `site.getusersitepackages()` to `sys.path` ONLY after `exec(<candidate>)`
and immediately before `exec(<hidden_test_code>)` so immutable trusted harnesses
(e.g., MBPP+ / EvalPlus `import numpy`) resolve without weakening candidate isolation.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_v10_factorial_abi import audit_v10_first_order_ast

_V14_HIDDEN_USER_SITE_DRIVER = r'''import json
import site
import sys
from pathlib import Path


def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
    try:
        if cfg.get("prelude"):
            exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        if cfg.get("helpers_code"):
            exec(compile(str(cfg["helpers_code"]), "<helpers>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
        usp = site.getusersitepackages()
        paths = [usp] if isinstance(usp, str) else list(usp or [])
        for p in paths:
            if p and p not in sys.path:
                sys.path.append(p)
        exec(compile(str(cfg.get("hidden_test_code") or ""), "<hidden>", "exec"), ns)
        print(json.dumps({"passed_all": True, "error": ""}, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"passed_all": False, "error": f"{type(exc).__name__}:{str(exc)[:180]}"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_v14_hidden_with_user_site(
    code: str,
    task: dict[str, Any],
    helpers_code: str = "",
    *,
    timeout_sec: float = 4.0,
) -> dict[str, Any]:
    """Evaluate candidate against hidden_test_code in `-I` subprocess with post-candidate user-site."""
    ep = str(task["entry_point"])
    mname = str(task.get("method_name") or ep)
    ok_ast, ast_errs, _ = audit_v10_first_order_ast(code, ep, mname)
    if not ok_ast:
        return {"passed_all": False, "error": "; ".join(ast_errs[:3]), "timeout": False}
    with tempfile.TemporaryDirectory(prefix="m2v14_hid_") as tdir:
        tp = Path(tdir)
        drv, mod, cfg = tp / "_drv.py", tp / "cand.py", tp / "cfg.json"
        drv.write_text(_V14_HIDDEN_USER_SITE_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        cfg.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude", "")),
                    "test_imports": list(task.get("test_imports") or []),
                    "helpers_code": helpers_code,
                    "hidden_test_code": str(task.get("hidden_test_code") or ""),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(cfg)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"passed_all": False, "error": f"timeout:{timeout_sec}s", "timeout": True}
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return {"passed_all": False, "error": f"subproc_rc={proc.returncode}", "timeout": False}
        try:
            res = json.loads(raw.splitlines()[-1])
            return {
                "passed_all": bool(res.get("passed_all")),
                "error": str(res.get("error", "")),
                "timeout": False,
            }
        except Exception as exc:
            return {"passed_all": False, "error": f"json_error:{exc}", "timeout": False}
