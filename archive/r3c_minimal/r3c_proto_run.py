"""Cleanroom Phase R3-C minimal prototype runner (3 files total <= 600 lines, zero repo imports)."""
from __future__ import annotations

import argparse, ast, collections, hashlib, json, math, random, re, subprocess, sys, time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None

from agy_client import AgyClient, DEFAULT_MODEL, MAX_TOTAL_CALLS, validate_model_id
from sandbox_exec import run_fail_close_self_tests, run_pytest_sandbox

TASKS_PATH, DEFAULT_OUT = HERE / "tasks_r3c_proto4.json", REPO_ROOT / "sandbox_outputs" / "r3c_proto" / "stage_r3c_proto_4tasks_seed0.json"
BLIND_ROOT = REPO_ROOT / "sandbox_outputs" / "r3c_proto" / "blind_outputs"
SAFE_MODS = frozenset({"math", "re", "json", "heapq", "bisect", "collections", "itertools", "functools", "datetime", "pathlib", "typing", "decimal", "hashlib", "dataclasses", "fractions"})
IO_OPS = frozenset({"open", "write_text", "write_bytes", "mkdir", "makedirs", "unlink", "remove", "rename", "replace", "rmdir", "rmtree", "copy", "copy2", "copyfile", "move", "chmod", "touch", "symlink"})

_sha12 = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:12]

def _gpu_py_procs() -> int:
    try:
        return sum(1 for ln in (subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True, timeout=6).stdout or "").splitlines() if "python" in ln.lower())
    except Exception:
        return 0

def _ngrams_types(text: str) -> list[str]:
    norm = re.sub(r"\s+", "", str(text or "").lower())
    return [norm[i : i + n] for n in (2, 3) for i in range(max(0, len(norm) - n + 1))] + [f"T:{t}" for t in re.findall(r"\b(list|str|int|tuple|set|bool|float|bytes|path|dict|decimal)\b", str(text or "").lower())]

def _tfidf_top(query: str, docs: list[tuple[str, str]], k: int = 3, min_sim: float = 0.08) -> list[tuple[str, float]]:
    if not docs: return []
    qt, dls = _ngrams_types(query), [_ngrams_types(txt) for _, txt in docs]
    df, nd = collections.Counter(w for tl in dls + [qt] for w in set(tl)), len(docs) + 1
    vec = lambda tl: {w: (1.0 + math.log(c)) * (math.log((nd + 1.0) / (df[w] + 1.0)) + 1.0) for w, c in collections.Counter(tl).items()}
    qv = vec(qt)
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    out = []
    for (did, _), tl in zip(docs, dls):
        dv = vec(tl)
        sim = sum(qv[w] * dv[w] for w in qv if w in dv) / (qn * (math.sqrt(sum(v * v for v in dv.values())) or 1.0))
        if sim >= min_sim: out.append((did, round(sim, 4)))
    return sorted(out, key=lambda x: (-x[1], x[0]))[:k]


class SkillStore:
    """Unicode-indexed pure-function skill store with real I/O unit regression & Ratchet GC."""

    def __init__(self) -> None:
        self.skills: dict[str, dict[str, Any]] = {}
        self.promotion_log: list[dict[str, Any]] = []
        self.gc_log: list[dict[str, Any]] = []

    def module_code(self) -> str:
        if not self.skills:
            return ""
        imps = sorted({im for s in self.skills.values() for im in s["imports"]})
        return "\n".join(imps) + "\n\n" + "\n\n".join(s["source"] for s in self.skills.values()) + "\n"

    def search(self, spec_ja: str, starter_files: dict[str, str]) -> list[dict[str, Any]]:
        docs = [(nm, f"{nm} {s['signature']} {s['doc']}") for nm, s in self.skills.items()]
        return [{**self.skills[nm], "sim": sim} for nm, sim in _tfidf_top(spec_ja + "\n" + "\n".join(starter_files.values()), docs, k=3)]

    def format_block(self, hits: list[dict[str, Any]]) -> str:
        if not hits:
            return ""
        return "\n".join(["## 検証済み再利用可能スキル (`import r3c_skills` で直接呼出可能)"] + [f"- `r3c_skills.{h['signature']}` (sim={h['sim']}): {h['doc']}" for h in hits])

    def extract_and_promote(self, src_files: dict[str, str], public_tests: dict[str, str]) -> list[str]:
        promoted: list[str] = []
        for fname, code in sorted(src_files.items()):
            if not fname.endswith(".py"):
                continue
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            mod_name = Path(fname).stem
            imps = [ast.unparse(n) for n in tree.body if (isinstance(n, ast.Import) and all(a.name.split(".")[0] in SAFE_MODS for a in n.names)) or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in SAFE_MODS)]
            top_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            for n in tree.body:
                if not isinstance(n, ast.FunctionDef):
                    continue
                clean = n.name.lstrip("_")
                if not clean or clean in self.skills or sum(1 for _ in ast.walk(n)) < 15:
                    continue
                args = n.args.args
                if not args or (len(args) == 1 and (args[0].arg in ("x", "data", "payload") or (args[0].annotation and "dict" in ast.unparse(args[0].annotation).lower()))):
                    continue
                if any(isinstance(sub, ast.Call) and ((isinstance(sub.func, ast.Name) and (sub.func.id in (top_names - {n.name}) or sub.func.id in IO_OPS)) or (isinstance(sub.func, ast.Attribute) and sub.func.attr in IO_OPS)) for sub in ast.walk(n)):
                    continue
                fn_copy = ast.parse(ast.unparse(n)).body[0]
                assert isinstance(fn_copy, ast.FunctionDef)
                fn_copy.name = clean
                doc = ast.get_docstring(fn_copy) or f"Pure helper from {fname}"
                cand_src, sig = ast.unparse(fn_copy), f"{clean}({ast.unparse(fn_copy.args)})"
                probe_t = (
                    f"import {mod_name}, r3c_skills\n_o, _s, _c = getattr({mod_name}, {n.name!r}), getattr(r3c_skills, {clean!r}), [0]\n"
                    f"def _chk(*a, **kw):\n    r1, r2 = _o(*a, **kw), _s(*a, **kw)\n    assert r1 == r2 and type(r1) is type(r2)\n    _c[0] += 1\n    return r1\n"
                    f"setattr({mod_name}, {n.name!r}, _chk)\n" + next(iter(public_tests.values())) + "\ndef test_sk_hit(): assert _c[0] >= 1\n"
                )
                vr = run_pytest_sandbox({**src_files, "r3c_skills.py": "\n".join(imps) + "\n\n" + cand_src + "\n"}, {"test_skill_reg.py": probe_t}, timeout_sec=6.0)
                if vr["all_passed"]:
                    nodes = sum(1 for _ in ast.walk(fn_copy))
                    self.skills[clean] = {"name": clean, "signature": sig, "doc": doc[:220], "imports": imps, "source": cand_src, "ast_nodes": nodes}
                    promoted.append(clean)
                    self.promotion_log.append({"skill": clean, "signature": sig, "ast_nodes": nodes, "unit_pass": True, "unit_cases": f"{vr['passed']}/{vr['total']}"})
        return promoted

    def ratchet_gc(self, called_skills: list[str], reason: str) -> list[str]:
        removed = []
        for nm in called_skills:
            if nm in self.skills:
                del self.skills[nm]
                removed.append(nm)
                self.gc_log.append({"skill": nm, "action": "demoted_and_deleted", "reason": reason[:200]})
        return removed


def _parse_files(text: str, allowed: set[str]) -> dict[str, str]:
    pat = re.compile(r"===\s*FILE:\s*([A-Za-z0-9_./-]+)\s*===\s*\n```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
    return {m.group(1).strip(): m.group(2).strip() + "\n" for m in pat.finditer(text or "") if m.group(1).strip() in allowed}


def _detect_skill_calls(src_files: dict[str, str], names: set[str]) -> list[str]:
    called: set[str] = set()
    for code in src_files.values():
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        mod_aliases, direct_map = set(), {}
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Import):
                for a in nd.names:
                    if a.name == "r3c_skills": mod_aliases.add(a.asname or "r3c_skills")
            elif isinstance(nd, ast.ImportFrom) and nd.module == "r3c_skills":
                for a in nd.names:
                    if a.name in names: direct_map[a.asname or a.name] = a.name
        if not mod_aliases and not direct_map: continue
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Call):
                f = nd.func
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in mod_aliases and f.attr in names: called.add(f.attr)
                elif isinstance(f, ast.Name) and f.id in direct_map: called.add(direct_map[f.id])
    return sorted(called)


def _build_prompt(task: dict[str, Any], *, is_b: bool, sk_blk: str, fb: str, cur: dict[str, str], edge_t: str) -> str:
    ed = ", ".join(task["editable_files"] + (["test_edge_probe.py"] if is_b else []))
    f_dump = "\n\n".join(f"### {k}\n```python\n{v.strip()}\n```" for k, v in sorted(cur.items()))
    p_dump = "\n\n".join(f"### {k}\n```python\n{v.strip()}\n```" for k, v in sorted(task["public_tests"].items()))
    extra = "公開仕様の境界・異常系・性能条件を厳しく突く自己境界テスト `test_edge_probe.py`（6〜9 件の独立 `pytest` 関数）も同時に出力せよ。\n" if is_b else ""
    e_sec = f"\n## 直前の自己境界テスト (test_edge_probe.py)\n```python\n{edge_t.strip()}\n```\n" if (is_b and edge_t) else ""
    fb_sec = f"\n## 直前実行の失敗トレースバック（原因を根本修正せよ）\n```\n{fb[:2200]}\n```\n" if fb else ""
    return (
        "あなたは熟練した Python ソフトウェアエンジニアである。外部ツールやファイル操作は一切使わず、指定フォーマットのコードブロックのみ直接応答せよ。\n\n"
        f"{task['spec_ja']}\n\n## 現在のソースファイル\n{f_dump}\n\n## 公開 pytest（不変）\n{p_dump}\n\n{sk_blk}\n{e_sec}{fb_sec}\n"
        f"{extra}出力形式: 各ファイルごとに必ず `=== FILE: <ファイル名> ===` の直後に ```python ... ``` ブロックを記述（対象: {ed}）。\n"
    )


def _run_arm(task: dict[str, Any], *, arm: str, client: AgyClient, budget: int, sk: SkillStore | None) -> dict[str, Any]:
    is_b = arm == "Arm B"
    cur, edge_t = dict(task["starter_files"]), ""
    allowed = set(task["editable_files"]) | ({"test_edge_probe.py"} if is_b else set())
    hits = sk.search(task["spec_ja"], task["starter_files"]) if (is_b and sk) else []
    sk_blk, use_sk = (sk.format_block(hits) if (is_b and sk) else ""), bool(is_b and sk and hits)
    sk_names = set(sk.skills) if (is_b and sk) else set()
    fb, calls, edge_log, sk_off, gc_rm, last_pub, last_sha = "", 0, [], False, [], {}, ""

    for step in range(1, budget + 1):
        if step > 1 and client.cumulative_calls >= client.max_total_calls:
            break
        prompt = _build_prompt(task, is_b=is_b, sk_blk=(sk_blk if use_sk else ""), fb=fb, cur=cur, edge_t=edge_t)
        resp, rec = client.generate(prompt, tag=f"{task['task_id']}_{arm.replace(' ', '')}_c{step}")
        calls, last_sha = calls + 1, rec["prompt_sha12"]
        parsed = _parse_files(resp, allowed)
        for ef in task["editable_files"]:
            if ef in parsed:
                cur[ef] = parsed[ef]
        if is_b and "test_edge_probe.py" in parsed:
            edge_t = parsed["test_edge_probe.py"]
        run_src = {**cur, **({"r3c_skills.py": sk.module_code()} if (use_sk and sk and sk.module_code()) else {})}
        called_sk = _detect_skill_calls(cur, sk_names) if use_sk else []
        last_pub = run_pytest_sandbox(run_src, task["public_tests"], timeout_sec=10.0)
        if not last_pub["all_passed"]:
            if is_b and use_sk and called_sk and step == 1:
                use_sk, sk_off = False, True
                gc_rm = sk.ratchet_gc(called_sk, f"public_fail:{last_pub['details'][:1]}") if sk else []
                fb = f"[Skill-Off切替] スキル利用で公開テスト失敗。r3c_skills を使わず自前実装せよ。\n{last_pub['stdout_tail']}\n{last_pub['details']}"
            else:
                fb = f"[公開 pytest 失敗 {last_pub['passed']}/{last_pub['total']}]\n{last_pub['stdout_tail']}\n{last_pub['details']}"
            continue
        if not is_b or not edge_t.strip():
            break
        er = run_pytest_sandbox(run_src, {"test_edge_probe.py": edge_t}, timeout_sec=10.0)
        edge_log.append({"call": step, "passed": er["passed"], "total": er["total"], "all_passed": er["all_passed"], "counterexamples": er["details"][:3]})
        if er["all_passed"]:
            break
        fb = f"[自己境界 pytest 反例検出 {er['passed']}/{er['total']}]\n{er['stdout_tail']}\n{er['details']}"

    eval_src = {**cur, **({"r3c_skills.py": sk.module_code()} if (use_sk and sk and sk.module_code()) else {})}
    priv = run_pytest_sandbox(eval_src, task["private_tests"], timeout_sec=10.0)
    called_fin = _detect_skill_calls(cur, sk_names) if use_sk else []
    prom = sk.extract_and_promote(cur, task["public_tests"]) if (is_b and sk and last_pub.get("all_passed") and (not edge_log or edge_log[-1]["all_passed"])) else []
    return {
        "task_id": task["task_id"], "arm": arm, "calls_used": calls, "last_prompt_sha12": last_sha,
        "public_passed": last_pub.get("passed", 0), "public_total": last_pub.get("total", 0), "public_all_passed": last_pub.get("all_passed", False),
        "private_passed": priv["passed"], "private_total": priv["total"], "private_all_passed": priv["all_passed"],
        "private_pass_rate": round(priv["passed"] / max(1, priv["total"]), 4),
        "private_pure_exec_ms": priv["pure_exec_ms"], "private_wall_ms": priv["wall_ms"], "private_details": priv["details"],
        "edge_probes": edge_log, "retrieved_skills": [h["name"] for h in hits], "called_skills_final": called_fin,
        "skill_off_switched": sk_off, "ratchet_gc_removed": gc_rm, "promoted_skills": prom, "final_files": cur, "final_edge_test": edge_t,
    }


def _audit_leak(prompts: list[dict[str, Any]], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    joined = "\n".join(p["prompt_text"] for p in prompts)
    leaks = [f"task_id:{t['task_id']}" for t in tasks if t["task_id"] in joined] + [f"priv:{mk}" for t in tasks for mk in t.get("private_leak_markers", []) if mk in joined]
    return {"eval_leak_zero": len(leaks) == 0, "total_prompts": len(prompts), "leaks": leaks}


def _write_blind(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], seed: int, blind_root: Path) -> dict[str, dict[str, str]]:
    rng, bk = random.Random(int(seed)), {}
    for ra, rb in zip(rows_a, rows_b):
        mp = {"X": "Arm A", "Y": "Arm B"} if rng.random() < 0.5 else {"X": "Arm B", "Y": "Arm A"}
        bk[ra["task_id"]] = mp
        for lbl, anm in mp.items():
            d = blind_root / ra["task_id"] / lbl
            d.mkdir(parents=True, exist_ok=True)
            for fn, txt in (ra["final_files"] if anm == "Arm A" else rb["final_files"]).items():
                (d / fn).write_text(txt, encoding="utf-8")
    return bk


def main() -> None:
    ap = argparse.ArgumentParser()
    for fl, kw in (("--model", {"default": DEFAULT_MODEL}), ("--seed", {"type": int, "default": 0}), ("--budget", {"type": int, "default": 3}), ("--tasks", {"default": str(TASKS_PATH)}), ("--ledger", {"default": ""}), ("--blind-dir", {"default": ""}), ("--ceiling-tasks", {"type": int, "default": 2}), ("--out", {"default": str(DEFAULT_OUT)}), ("--smoke-only", {"action": "store_true"}), ("--ceiling-check", {"action": "store_true"}), ("--reset-ledger", {"action": "store_true"})):
        ap.add_argument(fl, **kw)
    args = ap.parse_args()

    t0, tasks_p = time.perf_counter(), Path(args.tasks).resolve()
    ledger_p = Path(args.ledger).resolve() if args.ledger else None
    blind_p = Path(args.blind_dir).resolve() if args.blind_dir else BLIND_ROOT
    validate_model_id(args.model)
    lcnts = {p.name: len(p.read_text("utf-8").splitlines()) for p in (HERE / "sandbox_exec.py", HERE / "agy_client.py", HERE / "r3c_proto_run.py")}
    assert sum(lcnts.values()) <= 600, f"Cleanroom 600-line cap exceeded: {lcnts}"
    tasks = json.loads(tasks_p.read_text("utf-8"))["tasks"]
    fc_rep = run_fail_close_self_tests()
    assert fc_rep["pass"], f"Fail-Close test failed: {fc_rep}"
    fr = subprocess.run([sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "audit" / "run_all_audits.py"), "--mode", "frozen"], capture_output=True, text=True)
    assert fr.returncode == 0, f"Frozen 39 audit failed: {fr.stdout} {fr.stderr}"
    gpu_start = _gpu_py_procs()
    assert gpu_start == 0, f"GPU python procs must be 0: {gpu_start}"

    if args.ceiling_check or args.smoke_only:
        bad_rej = False
        try:
            validate_model_id("gemini-4-neon-high")
        except ValueError:
            bad_rej = True
        assert bad_rej
        client = AgyClient(model=args.model, max_total_calls=MAX_TOTAL_CALLS, ledger_path=ledger_p, reset_ledger=args.reset_ledger)
        prec = client.generate("Reply with exactly OK_R3C_PING and nothing else.", tag="smoke_ping")[1] if args.smoke_only else {"skipped": True}
        if args.smoke_only:
            assert prec["ok"]
        sk, sub = SkillStore(), (tasks[:1] if args.smoke_only else tasks[: max(1, min(len(tasks), args.ceiling_tasks))])
        ras = [_run_arm(t, arm="Arm A", client=client, budget=1, sk=None) for t in sub]
        rb = _run_arm(tasks[0], arm="Arm B", client=client, budget=2, sk=sk) if args.smoke_only else None
        leak = _audit_leak(client.prompts, tasks)
        assert leak["eval_leak_zero"], f"Leak detected: {leak}"
        p_ok, p_tot = sum(r["private_passed"] for r in ras), sum(r["private_total"] for r in ras)
        p_rate, all_cnt = round(100.0 * p_ok / max(1, p_tot), 2), sum(1 for r in ras if r["private_all_passed"])
        sat = bool(p_rate >= 85.0 or (len(ras) >= 4 and all_cnt >= 3) or (len(ras) < 4 and all_cnt == len(ras)))
        print(json.dumps({
            "smoke_pass": True, "mode": "ceiling_check" if args.ceiling_check else "smoke_only", "line_counts": lcnts, "total_lines": sum(lcnts.values()),
            "fail_close": fc_rep, "bad_model_rejected": bad_rej, "ping": prec, "eval_leak_zero": leak["eval_leak_zero"], "frozen_audit_pass": True,
            "ceiling_summary": {"tasks_checked": len(ras), "private_passed": f"{p_ok}/{p_tot}", "private_pass_rate_pct": p_rate, "all_passed_tasks": all_cnt, "ceiling_saturated": sat},
            "per_task_arm_a": [{"task_id": r["task_id"], "pub": f"{r['public_passed']}/{r['public_total']}", "priv": f"{r['private_passed']}/{r['private_total']}", "failed": [d["nodeid"] for d in r["private_details"]]} for r in ras],
            "smoke_arm_b": ({"calls": rb["calls_used"], "pub": f"{rb['public_passed']}/{rb['public_total']}", "priv": f"{rb['private_passed']}/{rb['private_total']}", "edge_probes": rb["edge_probes"], "promoted": rb["promoted_skills"]} if rb else None),
            "call_records": client.records, "cumulative_agy_calls": client.cumulative_calls, "gpu_procs": _gpu_py_procs(),
        }, ensure_ascii=False, indent=2), flush=True)
        return

    client, sk, rows_a, rows_b = AgyClient(model=args.model, max_total_calls=MAX_TOTAL_CALLS, ledger_path=ledger_p, reset_ledger=args.reset_ledger), SkillStore(), [], []
    for i, task in enumerate(tasks, start=1):
        ra = _run_arm(task, arm="Arm A", client=client, budget=min(3, args.budget), sk=None)
        rb = _run_arm(task, arm="Arm B", client=client, budget=min(3, args.budget), sk=sk)
        rows_a.append(ra); rows_b.append(rb)
        el = round(time.perf_counter() - t0, 1)
        print(f"[Task {i}/{len(tasks)} {task['task_id']}] ArmA priv={ra['private_passed']}/{ra['private_total']}({ra['calls_used']}c) | ArmB priv={rb['private_passed']}/{rb['private_total']}({rb['calls_used']}c, skills={rb['called_skills_final']}, gc={rb['ratchet_gc_removed']}, prom={rb['promoted_skills']}) | elapsed={el}s rem~{round((el/i)*(len(tasks)-i),1)}s | cum_agy_calls={client.cumulative_calls}/{MAX_TOTAL_CALLS}", flush=True)

    leak, bk = _audit_leak(client.prompts, tasks), _write_blind(rows_a, rows_b, args.seed, blind_p)
    sum_arm = lambda rows: {
        "tasks_all_private_passed": sum(1 for r in rows if r["private_all_passed"]),
        "private_tests_passed": sum(r["private_passed"] for r in rows), "private_tests_total": sum(r["private_total"] for r in rows),
        "private_pass_rate_pct": round(100.0 * sum(r["private_passed"] for r in rows) / max(1, sum(r["private_total"] for r in rows)), 2),
        "total_calls_used": sum(r["calls_used"] for r in rows), "mean_pure_exec_ms": round(sum(r["private_pure_exec_ms"] for r in rows) / max(1, len(rows)), 2),
    }
    failed = [{"arm": r["arm"], "task_id": r["task_id"], "priv": f"{r['private_passed']}/{r['private_total']}", "prompt_sha12": r["last_prompt_sha12"], "details": r["private_details"][:3], "files": r["final_files"]} for r in (rows_a + rows_b) if not r["private_all_passed"]][:6]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": f"R3C_CLEANROOM_{tasks_p.stem.upper()}", "model": args.model, "seed": args.seed, "tasks_file": tasks_p.name,
        "cleanroom_line_counts": lcnts, "cleanroom_total_lines": sum(lcnts.values()),
        "artifact_sha12": {p.name: _sha12(p) for p in (HERE / "sandbox_exec.py", HERE / "agy_client.py", HERE / "r3c_proto_run.py", tasks_p)},
        "cumulative_agy_calls": client.cumulative_calls, "max_total_calls": MAX_TOTAL_CALLS,
        "fail_close_verification": fc_rep, "frozen_39_audit_pass": True, "gpu_python_procs_start": gpu_start, "gpu_python_procs_end": _gpu_py_procs(),
        "eval_leak_audit": leak, "summary_by_arm": {"arm_a": sum_arm(rows_a), "arm_b": sum_arm(rows_b)},
        "rsi_mechanisms": {"edge_repair_tasks": sum(1 for r in rows_b if r["calls_used"] > 1), "skill_reuse_tasks": sum(1 for r in rows_b if r["called_skills_final"]), "skill_off_tasks": sum(1 for r in rows_b if r["skill_off_switched"]), "ratchet_gc_removals": len(sk.gc_log)},
        "skill_store": {"active_skills": list(sk.skills), "promotion_log": sk.promotion_log, "ratchet_gc_log": sk.gc_log},
        "per_task_arm_a": rows_a, "per_task_arm_b": rows_b, "rule10_failed_anatomy": failed,
        "agy_call_records": client.records, "all_emitted_prompts": client.prompts, "blind_key": bk,
    }
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {round(time.perf_counter() - t0, 1)}s | Output={out_p} (SHA12={_sha12(out_p)}) | cum_calls={client.cumulative_calls}/{MAX_TOTAL_CALLS} | EvalLeakZero={leak['eval_leak_zero']}", flush=True)


if __name__ == "__main__":
    main()
