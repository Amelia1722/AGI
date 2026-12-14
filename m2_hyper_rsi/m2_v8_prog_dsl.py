"""Phase M2-v8: Host-Owned Universal Sequence Combinator Interpreter & Metered Evaluator.

Shared identically by ALL arms (`M_0_FAIR`, `M_0_UNIFORM_GP`, `M_best_v8`, and ablations):
- No arm can smuggle hidden domain primitives; every program is a JSON composition pipeline
  of `1..5` steps over the universal `PRIMITIVE_SPECS` sequence/integer combinators.
- Strictly enforces output bounds (list length <= 512) and zero side effects.
- Every call to `eval_dsl_program` costs exactly 1 metered primitive evaluation in the host harness.
"""
from __future__ import annotations

import collections
from typing import Any

MAX_PIPELINE_LEN = 5
MAX_LIST_LEN = 512

# Universal domain-agnostic sequence & integer combinators shared identically across ALL arms.
# Each entry defines parameter arity and small finite default parameter ranges for generic search.
PRIMITIVE_SPECS: dict[str, dict[str, Any]] = {
    "id": {"arity": 0, "effect": "eq"},
    "rev": {"arity": 0, "effect": "eq"},
    "sort_asc": {"arity": 0, "effect": "eq"},
    "sort_desc": {"arity": 0, "effect": "eq"},
    "swap_ends": {"arity": 0, "effect": "eq"},
    "dedup_order": {"arity": 0, "effect": "shrink"},
    "dedup_adj": {"arity": 0, "effect": "shrink"},
    "take": {"arity": 1, "arg_type": "pos_k", "effect": "shrink"},
    "drop": {"arity": 1, "arg_type": "pos_k", "effect": "shrink"},
    "take_last": {"arity": 1, "arg_type": "pos_k", "effect": "shrink"},
    "drop_last": {"arity": 1, "arg_type": "pos_k", "effect": "shrink"},
    "slice_step": {"arity": 2, "arg_type": "start_step", "effect": "shrink"},
    "get_idx": {"arity": 1, "arg_type": "signed_idx", "effect": "shrink"},
    "rotate": {"arity": 1, "arg_type": "signed_k", "effect": "eq"},
    "shift_pad": {"arity": 2, "arg_type": "signed_k_val", "effect": "eq"},
    "filter_neq": {"arity": 1, "arg_type": "val", "effect": "shrink"},
    "filter_eq": {"arity": 1, "arg_type": "val", "effect": "shrink"},
    "filter_gt": {"arity": 1, "arg_type": "val", "effect": "shrink"},
    "filter_lt": {"arity": 1, "arg_type": "val", "effect": "shrink"},
    "filter_mode": {"arity": 1, "arg_type": "flag", "effect": "shrink"},
    "replace_val": {"arity": 2, "arg_type": "val_val", "effect": "eq"},
    "map_add": {"arity": 1, "arg_type": "signed_k", "effect": "eq"},
    "repeat_each": {"arity": 1, "arg_type": "small_k", "effect": "grow"},
    "append_val": {"arity": 1, "arg_type": "val", "effect": "grow"},
    "prepend_val": {"arity": 1, "arg_type": "val", "effect": "grow"},
    "pack_side": {"arity": 2, "arg_type": "val_flag", "effect": "eq"},
    "trim_val": {"arity": 1, "arg_type": "val", "effect": "shrink"},
    "keep_run": {"arity": 2, "arg_type": "val_flag", "effect": "eq"},
    "fill_span": {"arity": 2, "arg_type": "val_optval", "effect": "eq"},
    "concat_rev": {"arity": 0, "effect": "grow"},
    "summary_stat": {"arity": 1, "arg_type": "stat_id", "effect": "shrink"},
    "keep_if_len_ge": {"arity": 2, "arg_type": "val_small_k", "effect": "eq"},
    "reflect_around_val": {"arity": 1, "arg_type": "val", "effect": "eq"},
}


def _apply_step(x: list[int], op: str, args: list[Any]) -> list[int]:
    n = len(x)
    if op == "id":
        return list(x)
    if op == "rev":
        return list(reversed(x))
    if op == "sort_asc":
        return sorted(x)
    if op == "sort_desc":
        return sorted(x, reverse=True)
    if op == "swap_ends":
        if n < 2:
            return list(x)
        out = list(x)
        out[0], out[-1] = out[-1], out[0]
        return out
    if op == "dedup_order":
        seen: set[int] = set()
        out = []
        for v in x:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out
    if op == "dedup_adj":
        out = []
        for v in x:
            if not out or out[-1] != v:
                out.append(v)
        return out
    if op == "take":
        k = max(0, min(MAX_LIST_LEN, int(args[0])))
        return x[:k]
    if op == "drop":
        k = max(0, min(MAX_LIST_LEN, int(args[0])))
        return x[k:]
    if op == "take_last":
        k = max(0, min(MAX_LIST_LEN, int(args[0])))
        return x[-k:] if k > 0 else []
    if op == "drop_last":
        k = max(0, min(MAX_LIST_LEN, int(args[0])))
        return x[:-k] if k > 0 else list(x)
    if op == "slice_step":
        st = max(0, min(MAX_LIST_LEN, int(args[0])))
        sp = max(1, min(16, int(args[1])))
        return x[st::sp]
    if op == "get_idx":
        idx = int(args[0])
        if -n <= idx < n:
            return [x[idx]]
        return []
    if op == "rotate":
        if n == 0:
            return []
        k = int(args[0]) % n
        return x[-k:] + x[:-k] if k != 0 else list(x)
    if op == "shift_pad":
        k = int(args[0])
        fill = int(args[1])
        if n == 0 or k == 0:
            return list(x)
        if k > 0:
            k = min(k, n)
            return [fill] * k + x[:-k]
        k = min(-k, n)
        return x[k:] + [fill] * k
    if op == "filter_neq":
        val = int(args[0])
        return [v for v in x if v != val]
    if op == "filter_eq":
        val = int(args[0])
        return [v for v in x if v == val]
    if op == "filter_gt":
        val = int(args[0])
        return [v for v in x if v > val]
    if op == "filter_lt":
        val = int(args[0])
        return [v for v in x if v < val]
    if op == "filter_mode":
        if not x:
            return []
        keep = int(args[0]) != 0
        mode_v = collections.Counter(x).most_common(1)[0][0]
        return [v for v in x if (v == mode_v if keep else v != mode_v)]
    if op == "replace_val":
        a, b = int(args[0]), int(args[1])
        return [b if v == a else v for v in x]
    if op == "map_add":
        k = int(args[0])
        return [v + k for v in x]
    if op == "repeat_each":
        k = max(1, min(6, int(args[0])))
        if n * k > MAX_LIST_LEN:
            raise ValueError("list_len_exceeded")
        out = []
        for v in x:
            out.extend([v] * k)
        return out
    if op == "append_val":
        return x + [int(args[0])]
    if op == "prepend_val":
        return [int(args[0])] + x
    if op == "pack_side":
        bg = int(args[0])
        right = int(args[1]) != 0
        non_bg = [v for v in x if v != bg]
        pad = [bg] * (n - len(non_bg))
        return (pad + non_bg) if right else (non_bg + pad)
    if op == "trim_val":
        bg = int(args[0])
        lo, hi = 0, n
        while lo < hi and x[lo] == bg:
            lo += 1
        while hi > lo and x[hi - 1] == bg:
            hi -= 1
        return x[lo:hi]
    if op == "keep_run":
        bg = int(args[0])
        longest = int(args[1]) != 0
        runs: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if x[i] != bg:
                j = i
                while j < n and x[j] != bg:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1
        if not runs:
            return list(x)
        target = max(runs, key=lambda r: r[1] - r[0]) if longest else min(runs, key=lambda r: r[1] - r[0])
        out = [bg] * n
        for k in range(target[0], target[1]):
            out[k] = x[k]
        return out
    if op == "fill_span":
        bg = int(args[0])
        fill_arg = int(args[1])
        idxs = [i for i, v in enumerate(x) if v != bg]
        if len(idxs) < 2:
            return list(x)
        out = list(x)
        fill_v = x[idxs[0]] if fill_arg < 0 else fill_arg
        for i in range(idxs[0] + 1, idxs[-1]):
            if out[i] == bg:
                out[i] = fill_v
        return out
    if op == "concat_rev":
        if n * 2 > MAX_LIST_LEN:
            raise ValueError("list_len_exceeded")
        return x + list(reversed(x))
    if op == "summary_stat":
        sid = int(args[0])
        if sid == 0:
            return [n]
        if not x:
            return []
        if sid == 1:
            return [min(x)]
        if sid == 2:
            return [max(x)]
        if sid == 3:
            return [sum(x)]
        return [collections.Counter(x).most_common(1)[0][0]]
    if op == "keep_if_len_ge":
        bg = int(args[0])
        min_l = max(1, int(args[1]))
        out = [bg] * n
        i = 0
        while i < n:
            if x[i] != bg:
                j = i
                while j < n and x[j] != bg:
                    j += 1
                if j - i >= min_l:
                    for k in range(i, j):
                        out[k] = x[k]
                i = j
            else:
                i += 1
        return out
    if op == "reflect_around_val":
        pivot = int(args[0])
        idxs = [i for i, v in enumerate(x) if v == pivot]
        if not idxs:
            return list(x)
        p = idxs[0]
        out = list(x)
        for i, v in enumerate(x):
            if v != 0 and i != p:
                j = 2 * p - i
                if 0 <= j < n and out[j] == 0:
                    out[j] = v
        return out
    raise ValueError(f"unknown_op:{op}")


def normalize_program(prog: Any) -> list[dict[str, Any]] | None:
    """Validate and canonicalize a candidate DSL pipeline."""
    if not isinstance(prog, list) or not (1 <= len(prog) <= MAX_PIPELINE_LEN):
        return None
    out: list[dict[str, Any]] = []
    for st in prog:
        if not isinstance(st, dict):
            return None
        op = str(st.get("op", ""))
        spec = PRIMITIVE_SPECS.get(op)
        if spec is None:
            return None
        args = list(st.get("args") or [])
        if len(args) != int(spec["arity"]):
            return None
        clean_args = [int(a) for a in args]
        out.append({"op": op, "args": clean_args})
    return out


def program_key(prog: list[dict[str, Any]]) -> str:
    return ";".join(f"{st['op']}({','.join(str(a) for a in st['args'])})" for st in prog)


def run_dsl_program(prog: list[dict[str, Any]], inp: list[int]) -> list[int]:
    cur = [int(v) for v in inp]
    for st in prog:
        cur = _apply_step(cur, st["op"], st["args"])
        if len(cur) > MAX_LIST_LEN:
            raise ValueError("list_len_exceeded")
    return cur


def eval_dsl_program(
    prog_raw: Any,
    pairs: list[tuple[list[int], list[int]]],
) -> dict[str, Any]:
    """Host-owned metered evaluator for a DSL pipeline on input-output pairs."""
    prog = normalize_program(prog_raw)
    if prog is None:
        return {
            "valid": False,
            "prog_key": "",
            "depth": 99,
            "passed": 0,
            "total": len(pairs),
            "pass_rate": 0.0,
            "elem_sim": 0.0,
            "error": "invalid_program_ast",
            "traces": [],
        }

    passed = 0
    sim_sum = 0.0
    traces: list[dict[str, Any]] = []
    err_str = ""
    for inp, exp in pairs:
        try:
            got = run_dsl_program(prog, inp)
            ok = got == exp
            if ok:
                passed += 1
                sim_sum += 1.0
            else:
                if exp and got:
                    if len(exp) == len(got):
                        sim_sum += sum(1 for a, b in zip(exp, got) if a == b) / float(len(exp))
                    else:
                        m = min(len(exp), len(got))
                        sim_sum += 0.5 * (
                            sum(1 for a, b in zip(exp[:m], got[:m]) if a == b) / float(max(len(exp), len(got)))
                        )
            traces.append({"inp": inp, "exp": exp, "got": got, "ok": ok, "error": ""})
        except Exception as exc:
            err_str = f"{type(exc).__name__}:{exc}"
            traces.append({"inp": inp, "exp": exp, "got": None, "ok": False, "error": err_str})

    n = max(1, len(pairs))
    return {
        "valid": True,
        "prog": prog,
        "prog_key": program_key(prog),
        "depth": len(prog),
        "passed": passed,
        "total": len(pairs),
        "pass_rate": round(100.0 * passed / float(n), 4),
        "elem_sim": round(sim_sum / float(n), 4),
        "error": err_str,
        "traces": traces,
    }
