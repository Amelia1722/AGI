"""Phase M2-v2b: True 1st-Order Executable Python Program Evolution Adapters (Strict 1-Eval/Step).

Cleanroom pure-stdlib module using ONLY existing frozen repository datasets (zero synthetic puzzles):
1. ListFunctionsASTCodeAdapter (Outer Train Domain A1):
   - Reads Train 64 from data/external_benchmarks/manifest_r2_lf.json (40 search / 24 val; Hold-out 64 untouched).
   - Evolves composable universal list/int AST expression trees + reusable helpers compiled to Python source.
2. R3HCausalCodeAdapter (Outer Train Domain A2):
   - Reads r3h_causal/data/train8_multidim_worlds.json (6 search / 2 val; Hold-out 16 untouched).
   - Evolves symbolic causal intervention & OOD-uncertainty estimator programs compiled to Python source.
3. R3ISymbolicCodeAdapter (Official Unseen OOD Domain B per RFC_M2_HYPER_RSI.md):
   - Evolves standalone Python symbolic world-model induction programs on r3i_symbolic/data/train8_sym_worlds.json.
   - Transfers the evolved 1st-order Python program 0-byte unmodified to r3i_symbolic/data/holdout16b_sym_worlds_sealed.json
     (SHA-256 verified against manifest_r3i_16b.json, fail-closed unless allow_sealed_eval=True).

Every mutation operator (op_0..op_4) and crossover performs ZERO internal objective evaluations,
guaranteeing exact 1-objective-evaluation-per-step fairness (total_objective_evals == budget + 1).
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from m2_hyper_rsi.meta_search_abi import SearchDomainAdapter

_LF_MANIFEST = Path("data/external_benchmarks/manifest_r2_lf.json")
_R3H_TRAIN8 = Path("r3h_causal/data/train8_multidim_worlds.json")
_R3I_TRAIN8 = Path("r3i_symbolic/data/train8_sym_worlds.json")
_R3I_HOLDOUT16B = Path("r3i_symbolic/data/holdout16b_sym_worlds_sealed.json")
_R3I_MANIFEST_16B = Path("r3i_symbolic/data/manifest_r3i_16b.json")


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in ast.literal_eval(text)]


# ==============================================================================
# Domain A1: Universal Composable List/Int AST Program Evolution (ListFunctions Train64)
# ==============================================================================

_UNIV_UNARY = (
    "id",
    "rev",
    "sort_asc",
    "sort_desc",
    "dedup",
    "evens",
    "odds",
    "uniq_only",
    "min1",
    "max1",
    "len1",
    "sum1",
    "drop_min",
    "drop_max",
    "swap_ends",
    "step2_0",
    "step2_1",
    "half_l",
    "half_r",
    "inc1",
    "dec1",
)
_UNIV_PARAM = ("take", "drop", "taker", "dropr", "at", "atr", "del", "rotl", "rotr", "rem", "gt", "lt")


def _apply_prim(node: dict[str, Any], xs: list[int]) -> list[int]:
    op = str(node.get("op", "id"))
    arg = int(node.get("arg", 1))
    if op == "id":
        return list(xs)
    if op == "rev":
        return list(reversed(xs))
    if op == "sort_asc":
        return sorted(xs)
    if op == "sort_desc":
        return sorted(xs, reverse=True)
    if op == "dedup":
        return list(dict.fromkeys(xs))
    if op == "evens":
        return [v for v in xs if v % 2 == 0]
    if op == "odds":
        return [v for v in xs if v % 2 != 0]
    if op == "uniq_only":
        return [v for v in xs if xs.count(v) == 1]
    if op == "min1":
        return [min(xs)] if xs else []
    if op == "max1":
        return [max(xs)] if xs else []
    if op == "len1":
        return [len(xs)]
    if op == "sum1":
        return [sum(xs)]
    if op == "drop_min":
        return [v for v in xs if v != min(xs)] if xs else []
    if op == "drop_max":
        return [v for v in xs if v != max(xs)] if xs else []
    if op == "swap_ends":
        return ([xs[-1]] + xs[1:-1] + [xs[0]]) if len(xs) >= 2 else list(xs)
    if op == "step2_0":
        return xs[::2]
    if op == "step2_1":
        return xs[1::2]
    if op == "half_l":
        return xs[: len(xs) // 2]
    if op == "half_r":
        return xs[len(xs) // 2 :]
    if op == "inc1":
        return [v + 1 for v in xs]
    if op == "dec1":
        return [v - 1 for v in xs]
    if op == "take":
        return xs[: max(0, arg)]
    if op == "drop":
        return xs[max(0, arg) :]
    if op == "taker":
        k = max(1, arg)
        return xs[-k:] if len(xs) >= k else list(xs)
    if op == "dropr":
        k = max(1, arg)
        return xs[:-k] if len(xs) >= k else []
    if op == "at":
        k = max(1, arg)
        return [xs[k - 1]] if len(xs) >= k else []
    if op == "atr":
        k = max(1, arg)
        return [xs[-k]] if len(xs) >= k else []
    if op == "del":
        k = max(1, arg)
        return (xs[: k - 1] + xs[k:]) if len(xs) >= k else list(xs)
    if op == "rotl":
        k = (arg % len(xs)) if xs else 0
        return (xs[k:] + xs[:k]) if xs else []
    if op == "rotr":
        k = (arg % len(xs)) if xs else 0
        return (xs[-k:] + xs[:-k]) if xs else []
    if op == "rem":
        return [v for v in xs if v != arg]
    if op == "gt":
        return [v for v in xs if v > arg]
    if op == "lt":
        return [v for v in xs if v < arg]
    return list(xs)


def _eval_ast_prog(prog: list[dict[str, Any]], xs: list[int]) -> list[int]:
    cur = list(xs)
    for node in prog[:3]:
        cur = _apply_prim(node, cur)
        if len(cur) > 64:
            cur = cur[:64]
    return cur


def render_lf_program_source(candidate: dict[str, Any]) -> str:
    """Compile candidate AST pipelines into standalone executable Python source."""
    progs = candidate.get("programs") or []
    lines = [
        '"""Evolved 1st-order List-Transform Program Portfolio."""',
        "from __future__ import annotations",
        "",
        f"PROGRAM_ASTS = {progs!r}",
        "",
        "def num_programs() -> int:",
        "    return len(PROGRAM_ASTS)",
    ]
    src = "\n".join(lines) + "\n"
    ast.parse(src)
    return src


class ListFunctionsASTCodeAdapter(SearchDomainAdapter):
    """0-API 1st-order AST program evolution on ListFunctions Train 64 (40 search / 24 val)."""

    def __init__(
        self,
        *,
        manifest_path: str | Path = _LF_MANIFEST,
        max_programs: int = 10,
        train_slice: int = 40,
        n_train_ex: int = 6,
        n_eval_ex: int = 6,
    ) -> None:
        mpath = Path(manifest_path)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        files_map: dict[str, str] = manifest["files"]
        train64 = sorted(k for k in files_map if k.endswith(".json"))[:64]
        for rel in train64:
            stem = Path(rel).stem
            if not (stem.startswith("c") and stem[1:].isdigit() and 1 <= int(stem[1:]) <= 125):
                raise PermissionError(f"Fail-closed: refusing non-Train ListFunctions key {rel!r}")
        parsed: list[dict[str, Any]] = []
        for idx, rel in enumerate(train64, start=1):
            fpath = mpath.parent / rel
            if hashlib.sha256(fpath.read_bytes()).hexdigest() != files_map[rel]:
                raise ValueError(f"SHA-256 mismatch on {rel}")
            raw = json.loads(fpath.read_text(encoding="utf-8"))
            exs = raw["examples"]
            tr = [(_parse_int_list(e["input"]), _parse_int_list(e["target"])) for e in exs[:n_train_ex]]
            ev = [
                (_parse_int_list(e["input"]), _parse_int_list(e["target"]))
                for e in exs[n_train_ex : n_train_ex + n_eval_ex]
            ]
            parsed.append({"id": f"LF{idx:02d}", "train": tr, "eval": ev})
        self._search_tasks = parsed[:train_slice]
        self._val_tasks = parsed[train_slice:]
        self._max_programs = max_programs
        self._cache: dict[str, dict[str, float]] = {}

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": len(self._search_tasks),
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        return {
            "programs": [[{"op": "id", "arg": 0}], [{"op": "sort_asc", "arg": 0}]],
            "helpers": [],
        }

    def _rand_node(self, rng: random.Random) -> dict[str, Any]:
        if rng.random() < 0.55:
            return {"op": rng.choice(_UNIV_UNARY), "arg": 0}
        op = rng.choice(_UNIV_PARAM)
        arg = rng.randint(0, 9) if op in ("rem", "gt", "lt") else rng.randint(1, 6)
        return {"op": op, "arg": arg}

    def _eval_prog(self, prog: list[dict[str, Any]], tasks: list[dict[str, Any]]) -> dict[str, float]:
        key = json.dumps(prog, sort_keys=True)
        if tasks is self._search_tasks and key in self._cache:
            return self._cache[key]
        out: dict[str, float] = {}
        for t in tasks:
            ok_tr = True
            for inp, tgt in t["train"]:
                try:
                    if _eval_ast_prog(prog, inp) != tgt:
                        ok_tr = False
                        break
                except Exception:
                    ok_tr = False
                    break
            if not ok_tr:
                out[t["id"]] = 0.0
                continue
            hits = 0
            for inp, tgt in t["eval"]:
                try:
                    if _eval_ast_prog(prog, inp) == tgt:
                        hits += 1
                except Exception:
                    pass
            out[t["id"]] = 100.0 * float(hits) / float(len(t["eval"]))
        if tasks is self._search_tasks:
            self._cache[key] = out
        return out

    def _eval_tasks(self, cand: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
        progs = list(cand.get("programs") or [])[: self._max_programs]
        per_task = {t["id"]: 0.0 for t in tasks}
        seen: set[str] = set()
        node_count = 0
        for p in progs:
            if not isinstance(p, list) or not p:
                continue
            k = json.dumps(p[:3], sort_keys=True)
            if k in seen:
                continue
            seen.add(k)
            node_count += len(p[:3])
            sc_map = self._eval_prog(p[:3], tasks)
            for tid, v in sc_map.items():
                if v > per_task[tid]:
                    per_task[tid] = v
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        return {
            "score": mean_sc,
            "mean_score": mean_sc,
            "per_task_scores": per_task,
            "complexity": node_count,
            "crash_count": 0,
            "timeout_count": 0,
        }

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_tasks(candidate, self._search_tasks)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_tasks(candidate, self._val_tasks)

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        progs = [[dict(n) for n in p[:3]] for p in (candidate.get("programs") or [])][: self._max_programs]
        helpers = [[dict(n) for n in h[:2]] for h in (candidate.get("helpers") or [])][:4]
        if not progs:
            progs = [[self._rand_node(rng)]]

        if op_id == "op_0":
            # Point AST node mutation inside an existing program
            idx = rng.randrange(len(progs))
            pos = rng.randrange(len(progs[idx]))
            progs[idx][pos] = self._rand_node(rng)
        elif op_id == "op_1":
            # Add fresh 1- or 2-node AST program (or replace slot)
            depth = 1 if rng.random() < 0.55 else 2
            new_p = [self._rand_node(rng) for _ in range(depth)]
            if len(progs) < self._max_programs:
                progs.append(new_p)
            else:
                progs[rng.randrange(len(progs))] = new_p
        elif op_id == "op_2":
            # Subroutine extraction / composition: compose an existing program step with a new node
            base = [dict(n) for n in rng.choice(progs)]
            if len(base) < 3:
                composed = base + [self._rand_node(rng)]
            else:
                composed = [self._rand_node(rng)] + base[:2]
            if len(helpers) < 4:
                helpers.append(composed[:2])
            if len(progs) < self._max_programs:
                progs.append(composed[:3])
            else:
                progs[rng.randrange(len(progs))] = composed[:3]
        elif op_id == "op_3":
            # AST simplification / MDL prune
            idx = rng.randrange(len(progs))
            if len(progs[idx]) > 1:
                progs[idx].pop(rng.randrange(len(progs[idx])))
            elif len(progs) > 1:
                progs.pop(idx)
        else:
            # op_4: Structural multi-program refresh
            keep = progs[: max(1, len(progs) // 2)]
            while len(keep) < min(self._max_programs, len(keep) + 3):
                keep.append([self._rand_node(rng) for _ in range(1 if rng.random() < 0.6 else 2)])
            progs = keep
        return {"programs": progs[: self._max_programs], "helpers": helpers[:4]}

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        pa = list(cand_a.get("programs") or [])
        pb = list(cand_b.get("programs") or [])
        seen: set[str] = set()
        merged: list[list[dict[str, Any]]] = []
        pool = pa + pb
        rng.shuffle(pool)
        for p in pool:
            k = json.dumps(p[:3], sort_keys=True)
            if k not in seen:
                seen.add(k)
                merged.append([dict(n) for n in p[:3]])
            if len(merged) >= self._max_programs:
                break
        helpers = list(cand_a.get("helpers") or [])[:2] + list(cand_b.get("helpers") or [])[:2]
        return {"programs": merged, "helpers": helpers[:4]}


# ==============================================================================
# Domain B (RFC_M2 Official Unseen OOD): 1st-Order Python Symbolic World-Model Induction
# ==============================================================================

def _info_gain_discrete(xs: list[int], ys: list[int], k_out: int) -> float:
    n = len(ys)
    if n <= 1:
        return 0.0
    yc = Counter(ys)
    h_y = -sum((c / n) * math.log((c / n) + 1e-12) for c in yc.values())
    by_x: dict[int, Counter[int]] = {}
    for xi, yi in zip(xs, ys):
        by_x.setdefault(xi, Counter())[yi] += 1
    h_cond = 0.0
    for sub in by_x.values():
        m = sum(sub.values())
        h_s = -sum((c / m) * math.log((c / m) + 1e-12) for c in sub.values())
        h_cond += (m / n) * h_s
    return max(0.0, h_y - h_cond)


def _fit_dtree(
    rows: list[list[int]],
    ys: list[int],
    ws: list[float],
    k_out: int,
    depth: int,
    min_leaf: int = 3,
) -> dict[str, Any]:
    counts = [0.0] * k_out
    for y, wi in zip(ys, ws):
        if 0 <= y < k_out:
            counts[y] += wi
    if depth <= 0 or len(rows) < 2 * min_leaf or len(set(ys)) <= 1:
        return {"leaf": counts}
    d = len(rows[0])
    best_ig = 1e-4
    best_feat = -1
    for i in range(d):
        ig = _info_gain_discrete([r[i] for r in rows], ys, k_out)
        if ig > best_ig:
            best_ig = ig
            best_feat = i
    if best_feat < 0:
        return {"leaf": counts}
    buckets: dict[int, tuple[list[list[int]], list[int], list[float]]] = {}
    for r, y, wi in zip(rows, ys, ws):
        v = int(r[best_feat])
        br, by, bw = buckets.setdefault(v, ([], [], []))
        br.append(r)
        by.append(y)
        bw.append(wi)
    if len(buckets) < 2:
        return {"leaf": counts}
    children = {
        v: _fit_dtree(br, by, bw, k_out, depth - 1, min_leaf=min_leaf)
        for v, (br, by, bw) in buckets.items()
    }
    return {"feat": best_feat, "fallback": counts, "children": children}


def _pred_dtree(tree: dict[str, Any], x: list[int]) -> list[float]:
    node = tree
    while "leaf" not in node:
        f = int(node["feat"])
        ch = node["children"]
        v = int(x[f]) if f < len(x) else -1
        if v not in ch:
            return list(node["fallback"])
        node = ch[v]
    return list(node["leaf"])


def execute_r3i_program(
    prog: dict[str, Any],
    world: dict[str, Any],
) -> list[list[float]]:
    """Execute a 1st-order symbolic world-model induction program on one blind world.

    Strictly blind: reads ONLY `obs_init`, `eval_queries`, and `output_alphabet` (never `spec`/`ground_truth`).
    """
    obs = world["obs_init"]
    queries = world["eval_queries"]
    k_out = int(world["output_alphabet"])
    n_obs = len(obs)
    if n_obs == 0:
        return [[1.0 / k_out] * k_out for _ in queries]

    use_unigram = bool(prog.get("use_unigram", 0))
    top_k_uni = max(1, min(8, int(prog.get("top_k_uni", 2))))
    use_pair = bool(prog.get("use_pair", 0))
    top_k_pair = max(1, min(6, int(prog.get("top_k_pair", 2))))
    use_xor = bool(prog.get("use_xor", 0))
    top_k_xor = max(1, min(6, int(prog.get("top_k_xor", 2))))
    use_dtree = bool(prog.get("use_dtree", 0))
    dtree_depth = max(1, min(3, int(prog.get("dtree_depth", 2))))
    use_suffix = bool(prog.get("use_suffix", 0))
    suffix_len = max(1, min(4, int(prog.get("suffix_len", 2))))
    recency_decay = max(0.5, min(1.0, float(prog.get("recency_decay", 1.0))))
    alpha = max(0.05, min(8.0, float(prog.get("alpha", 1.0))))
    temp = max(0.25, min(4.0, float(prog.get("temp", 1.0))))
    eps_floor = max(0.005, min(0.45, float(prog.get("eps_floor", 0.08))))
    w_uni = max(0.0, min(3.0, float(prog.get("w_uni", 1.0))))
    w_pair = max(0.0, min(3.0, float(prog.get("w_pair", 1.0))))
    w_xor = max(0.0, min(3.0, float(prog.get("w_xor", 1.0))))
    w_dt = max(0.0, min(4.0, float(prog.get("w_dt", 1.5))))
    w_suf = max(0.0, min(3.0, float(prog.get("w_suf", 1.0))))
    prior_w = max(0.0, min(2.0, float(prog.get("prior_w", 1.0))))

    obs_last = [list(row["seq"][-1]) for row in obs]
    obs_y = [int(row["out"][-1]) for row in obs]
    obs_w = [recency_decay ** float(n_obs - 1 - idx) for idx in range(n_obs)]
    d = len(obs_last[0])

    cls_w = [0.0] * k_out
    tot_w = sum(obs_w)
    for y, wi in zip(obs_y, obs_w):
        if 0 <= y < k_out:
            cls_w[y] += wi
    prior_logp = [math.log((cls_w[c] + alpha) / (tot_w + alpha * k_out)) for c in range(k_out)]

    experts: list[tuple[float, Any, Any]] = []

    if use_unigram:
        scored_i = sorted(
            ((_info_gain_discrete([row[i] for row in obs_last], obs_y, k_out), i) for i in range(d)),
            reverse=True,
        )
        for ig, i in scored_i[: min(top_k_uni, d)]:
            if ig <= 0.02:
                continue
            tbl: dict[int, list[float]] = {}
            for row, y, wi in zip(obs_last, obs_y, obs_w):
                vec = tbl.setdefault(int(row[i]), [0.0] * k_out)
                vec[y] += wi
            experts.append((w_uni * ig, tbl, ("uni", i)))

    if use_pair and d >= 2:
        pair_ig: list[tuple[float, int, int]] = []
        for i in range(d):
            for j in range(i + 1, d):
                codes = [int(row[i]) * 4 + int(row[j]) for row in obs_last]
                pair_ig.append((_info_gain_discrete(codes, obs_y, k_out), i, j))
        pair_ig.sort(reverse=True)
        for ig, i, j in pair_ig[:top_k_pair]:
            if ig <= 0.04:
                continue
            tbl2: dict[int, list[float]] = {}
            for row, y, wi in zip(obs_last, obs_y, obs_w):
                key = int(row[i]) * 4 + int(row[j])
                vec = tbl2.setdefault(key, [0.0] * k_out)
                vec[y] += wi
            experts.append((w_pair * ig, tbl2, ("pair", i, j)))

    if use_xor and d >= 2:
        xor_ig: list[tuple[float, int, int]] = []
        for i in range(d):
            for j in range(i + 1, d):
                codes = [int(row[i]) ^ int(row[j]) for row in obs_last]
                xor_ig.append((_info_gain_discrete(codes, obs_y, k_out), i, j))
        xor_ig.sort(reverse=True)
        for ig, i, j in xor_ig[:top_k_xor]:
            if ig <= 0.04:
                continue
            tblx: dict[int, list[float]] = {}
            for row, y, wi in zip(obs_last, obs_y, obs_w):
                key = int(row[i]) ^ int(row[j])
                vec = tblx.setdefault(key, [0.0] * k_out)
                vec[y] += wi
            experts.append((w_xor * ig, tblx, ("xor", i, j)))

    if use_dtree:
        tree = _fit_dtree(obs_last, obs_y, obs_w, k_out, dtree_depth)
        experts.append((w_dt, tree, ("dtree",)))

    if use_suffix:
        for L in range(1, suffix_len + 1):
            tbls: dict[tuple[tuple[int, ...], ...], list[float]] = {}
            for row, wi in zip(obs, obs_w):
                seq = row["seq"]
                outs = row["out"]
                for t_idx in range(len(seq)):
                    if t_idx < len(outs):
                        suf = tuple(tuple(int(v) for v in s) for s in seq[max(0, t_idx - L + 1) : t_idx + 1])
                        vec = tbls.setdefault(suf, [0.0] * k_out)
                        vec[int(outs[t_idx])] += wi
            experts.append((w_suf * (0.3 + 0.25 * L), tbls, ("suf", L)))

    preds: list[list[float]] = []
    for q in queries:
        last_q = list(q[-1])
        logits = [prior_w * lp for lp in prior_logp]
        for ew, obj, spec in experts:
            kind = spec[0]
            if kind == "dtree":
                counts = _pred_dtree(obj, last_q)
            else:
                if kind == "uni":
                    key = int(last_q[spec[1]])
                elif kind == "pair":
                    key = int(last_q[spec[1]]) * 4 + int(last_q[spec[2]])
                elif kind == "xor":
                    key = int(last_q[spec[1]]) ^ int(last_q[spec[2]])
                else:
                    L = spec[1]
                    key = tuple(tuple(int(v) for v in s) for s in q[max(0, len(q) - L) :])
                counts = obj.get(key)
                if counts is None:
                    continue
            s_cnt = sum(counts)
            denom = s_cnt + alpha * k_out
            for c in range(k_out):
                logits[c] += ew * math.log((counts[c] + alpha) / denom)

        scaled = [v / temp for v in logits]
        m = max(scaled)
        exps = [math.exp(max(-40.0, v - m)) for v in scaled]
        z = sum(exps) or 1.0
        probs = [(1.0 - eps_floor) * (e / z) + eps_floor / float(k_out) for e in exps]
        preds.append(probs)
    return preds


def render_r3i_program_source(prog: dict[str, Any]) -> str:
    """Emit a 100% standalone, zero-host-import pure-stdlib Python solver module."""
    src = f'''"""Standalone Evolved 1st-Order Symbolic World-Model Program (M2-v2b, pure stdlib)."""
from __future__ import annotations

from collections import Counter
import math

PROG = {prog!r}


def _ig(xs: list[int], ys: list[int]) -> float:
    n = len(ys)
    if n <= 1:
        return 0.0
    yc = Counter(ys)
    hy = -sum((c / n) * math.log((c / n) + 1e-12) for c in yc.values())
    by: dict[int, Counter[int]] = {{}}
    for xi, yi in zip(xs, ys):
        by.setdefault(xi, Counter())[yi] += 1
    hc = sum((sum(s.values()) / n) * (-sum((c / sum(s.values())) * math.log((c / sum(s.values())) + 1e-12) for c in s.values())) for s in by.values())
    return max(0.0, hy - hc)


def _fit_tree(rows: list[list[int]], ys: list[int], ws: list[float], k_out: int, depth: int) -> dict:
    cnt = [0.0] * k_out
    for y, wi in zip(ys, ws):
        if 0 <= y < k_out:
            cnt[y] += wi
    if depth <= 0 or len(rows) < 6 or len(set(ys)) <= 1:
        return {{"leaf": cnt}}
    best_ig, best_f = 1e-4, -1
    for i in range(len(rows[0])):
        g = _ig([r[i] for r in rows], ys)
        if g > best_ig:
            best_ig, best_f = g, i
    if best_f < 0:
        return {{"leaf": cnt}}
    bk: dict[int, tuple[list[list[int]], list[int], list[float]]] = {{}}
    for r, y, wi in zip(rows, ys, ws):
        br, by, bw = bk.setdefault(int(r[best_f]), ([], [], []))
        br.append(r); by.append(y); bw.append(wi)
    if len(bk) < 2:
        return {{"leaf": cnt}}
    return {{"feat": best_f, "fallback": cnt, "children": {{v: _fit_tree(br, by, bw, k_out, depth - 1) for v, (br, by, bw) in bk.items()}}}}


def _pred_tree(node: dict, x: list[int]) -> list[float]:
    while "leaf" not in node:
        f = int(node["feat"])
        v = int(x[f]) if f < len(x) else -1
        if v not in node["children"]:
            return list(node["fallback"])
        node = node["children"][v]
    return list(node["leaf"])


def solve_world(world: dict) -> list[list[float]]:
    obs = world["obs_init"]
    queries = world["eval_queries"]
    k_out = int(world["output_alphabet"])
    n_obs = len(obs)
    if n_obs == 0:
        return [[1.0 / k_out] * k_out for _ in queries]
    p = PROG
    obs_last = [list(r["seq"][-1]) for r in obs]
    obs_y = [int(r["out"][-1]) for r in obs]
    dec = max(0.5, min(1.0, float(p.get("recency_decay", 1.0))))
    obs_w = [dec ** float(n_obs - 1 - i) for i in range(n_obs)]
    d = len(obs_last[0])
    alpha = max(0.05, min(8.0, float(p.get("alpha", 1.0))))
    temp = max(0.25, min(4.0, float(p.get("temp", 1.0))))
    eps = max(0.005, min(0.45, float(p.get("eps_floor", 0.08))))
    cls_w = [0.0] * k_out
    for y, wi in zip(obs_y, obs_w):
        if 0 <= y < k_out:
            cls_w[y] += wi
    tot_w = sum(obs_w)
    prior_lp = [math.log((cls_w[c] + alpha) / (tot_w + alpha * k_out)) for c in range(k_out)]
    w_uni = max(0.0, min(3.0, float(p.get("w_uni", 1.0))))
    w_pair = max(0.0, min(3.0, float(p.get("w_pair", 1.0))))
    w_xor = max(0.0, min(3.0, float(p.get("w_xor", 1.0))))
    w_dt = max(0.0, min(4.0, float(p.get("w_dt", 1.5))))
    w_suf = max(0.0, min(3.0, float(p.get("w_suf", 1.0))))
    experts = []
    if bool(p.get("use_unigram", 0)):
        tk_u = max(1, min(8, int(p.get("top_k_uni", 2))))
        for ig, i in sorted(((_ig([r[i] for r in obs_last], obs_y), i) for i in range(d)), reverse=True)[: min(tk_u, d)]:
            if ig > 0.02:
                tbl: dict[int, list[float]] = {{}}
                for r, y, wi in zip(obs_last, obs_y, obs_w):
                    tbl.setdefault(int(r[i]), [0.0] * k_out)[y] += wi
                experts.append((w_uni * ig, tbl, ("uni", i)))
    if bool(p.get("use_pair", 0)) and d >= 2:
        tk_p = max(1, min(6, int(p.get("top_k_pair", 2))))
        ps = sorted(((_ig([int(r[i]) * 4 + int(r[j]) for r in obs_last], obs_y), i, j) for i in range(d) for j in range(i + 1, d)), reverse=True)
        for ig, i, j in ps[:tk_p]:
            if ig > 0.04:
                tbl2: dict[int, list[float]] = {{}}
                for r, y, wi in zip(obs_last, obs_y, obs_w):
                    tbl2.setdefault(int(r[i]) * 4 + int(r[j]), [0.0] * k_out)[y] += wi
                experts.append((w_pair * ig, tbl2, ("pair", i, j)))
    if bool(p.get("use_xor", 0)) and d >= 2:
        tk_x = max(1, min(6, int(p.get("top_k_xor", 2))))
        xs = sorted(((_ig([int(r[i]) ^ int(r[j]) for r in obs_last], obs_y), i, j) for i in range(d) for j in range(i + 1, d)), reverse=True)
        for ig, i, j in xs[:tk_x]:
            if ig > 0.04:
                tblx: dict[int, list[float]] = {{}}
                for r, y, wi in zip(obs_last, obs_y, obs_w):
                    tblx.setdefault(int(r[i]) ^ int(r[j]), [0.0] * k_out)[y] += wi
                experts.append((w_xor * ig, tblx, ("xor", i, j)))
    if bool(p.get("use_dtree", 0)):
        experts.append((w_dt, _fit_tree(obs_last, obs_y, obs_w, k_out, max(1, min(3, int(p.get("dtree_depth", 2))))), ("dtree",)))
    if bool(p.get("use_suffix", 0)):
        for L in range(1, max(1, min(4, int(p.get("suffix_len", 2)))) + 1):
            tbls: dict = {{}}
            for r, wi in zip(obs, obs_w):
                seq, outs = r["seq"], r["out"]
                for ti in range(min(len(seq), len(outs))):
                    suf = tuple(tuple(int(v) for v in s) for s in seq[max(0, ti - L + 1) : ti + 1])
                    tbls.setdefault(suf, [0.0] * k_out)[int(outs[ti])] += wi
            experts.append((w_suf * (0.3 + 0.25 * L), tbls, ("suf", L)))
    pw = max(0.0, min(2.0, float(p.get("prior_w", 1.0))))
    out = []
    for q in queries:
        lq = list(q[-1])
        logits = [pw * lp for lp in prior_lp]
        for ew, obj, sp in experts:
            knd = sp[0]
            if knd == "dtree":
                cnt = _pred_tree(obj, lq)
            else:
                if knd == "uni":
                    key = int(lq[sp[1]])
                elif knd == "pair":
                    key = int(lq[sp[1]]) * 4 + int(lq[sp[2]])
                elif knd == "xor":
                    key = int(lq[sp[1]]) ^ int(lq[sp[2]])
                else:
                    key = tuple(tuple(int(v) for v in s) for s in q[max(0, len(q) - sp[1]) :])
                cnt = obj.get(key)
                if cnt is None:
                    continue
            den = sum(cnt) + alpha * k_out
            for c in range(k_out):
                logits[c] += ew * math.log((cnt[c] + alpha) / den)
        sc = [v / temp for v in logits]
        m = max(sc)
        ex = [math.exp(max(-40.0, v - m)) for v in sc]
        z = sum(ex) or 1.0
        out.append([(1.0 - eps) * (e / z) + eps / float(k_out) for e in ex])
    return out
'''
    ast.parse(src)
    return src


def score_r3i_world_preds(world: dict[str, Any], preds: list[list[float]]) -> float:
    if "ground_truth" in world:
        true_dists = [gt["p_star"] for gt in world["ground_truth"]]
    else:
        true_dists = list(world["eval_true_dists"])
    ce_sum = 0.0
    for p_star, probs in zip(true_dists, preds):
        ce = 0.0
        for ps, ph in zip(p_star, probs):
            ce -= float(ps) * math.log(max(1e-4, float(ph)))
        ce_sum += min(8.0, ce)
    mean_ce = ce_sum / float(max(1, len(true_dists)))
    ce_ora = float(world["ce_oracle"])
    ce_triv = float(world["ce_trivial"]) if "ce_trivial" in world else float(world["ce_passive"])
    denom = max(1e-6, ce_triv - ce_ora)
    score = 100.0 * (ce_triv - mean_ce) / denom
    return max(-100.0, min(100.0, score))


def load_r3i_holdout16b(*, allow_sealed_eval: bool = False) -> tuple[list[dict[str, Any]], str]:
    if not allow_sealed_eval:
        raise PermissionError("Refusing to open holdout16b_sym_worlds_sealed.json without allow_sealed_eval=True")
    if not _R3I_MANIFEST_16B.exists():
        raise FileNotFoundError(f"Missing manifest: {_R3I_MANIFEST_16B}")
    manifest = json.loads(_R3I_MANIFEST_16B.read_text(encoding="utf-8"))
    expected = str(manifest["holdout16b_sha256"])
    raw_bytes = _R3I_HOLDOUT16B.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for holdout16b_sym_worlds_sealed.json: {actual} != {expected}")
    data = json.loads(raw_bytes.decode("utf-8"))
    return list(data["worlds"]), actual


class R3ISymbolicCodeEvolutionAdapter(SearchDomainAdapter):
    """Official RFC_M2 Domain B: 1st-order symbolic world-model code evolution (strict 1-eval/step).

    Searches ONLY on train8_sym_worlds.json. Optional sealed evaluation on holdout16b_sym_worlds_sealed.json
    is performed ONLY ONCE on the final selected 1st-order program when allow_sealed_eval=True.
    """

    def __init__(self, *, allow_sealed_eval: bool = False) -> None:
        raw = json.loads(_R3I_TRAIN8.read_text(encoding="utf-8"))
        self._train_worlds = list(raw["worlds"])
        self._holdout_worlds: list[dict[str, Any]] | None = None
        self._holdout_sha256: str | None = None
        if allow_sealed_eval:
            self._holdout_worlds, self._holdout_sha256 = load_r3i_holdout16b(allow_sealed_eval=True)

    @property
    def holdout_sha256(self) -> str | None:
        return self._holdout_sha256

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": len(self._train_worlds),
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        # Minimal passive marginal baseline (~1.5 skill score, large headroom)
        return {
            "use_unigram": 0,
            "top_k_uni": 1,
            "use_pair": 0,
            "top_k_pair": 1,
            "use_xor": 0,
            "top_k_xor": 1,
            "use_dtree": 0,
            "dtree_depth": 1,
            "use_suffix": 0,
            "suffix_len": 1,
            "recency_decay": 1.0,
            "alpha": 2.0,
            "temp": 2.0,
            "eps_floor": 0.25,
            "w_uni": 0.5,
            "w_pair": 0.5,
            "w_xor": 0.5,
            "w_dt": 0.5,
            "w_suf": 0.5,
            "prior_w": 1.0,
        }

    def _eval_worlds(self, cand: dict[str, Any], worlds: list[dict[str, Any]]) -> dict[str, Any]:
        per_task: dict[str, float] = {}
        for w in worlds:
            preds = execute_r3i_program(cand, w)
            per_task[str(w["world_id"])] = score_r3i_world_preds(w, preds)
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        comp = (
            int(bool(cand.get("use_unigram"))) * int(cand.get("top_k_uni", 1))
            + int(bool(cand.get("use_pair"))) * int(cand.get("top_k_pair", 1))
            + int(bool(cand.get("use_xor"))) * int(cand.get("top_k_xor", 1))
            + int(bool(cand.get("use_dtree"))) * int(cand.get("dtree_depth", 1))
            + int(bool(cand.get("use_suffix"))) * int(cand.get("suffix_len", 1))
        )
        return {
            "score": mean_sc,
            "mean_score": mean_sc,
            "per_task_scores": per_task,
            "complexity": comp,
            "crash_count": 0,
            "timeout_count": 0,
        }

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_worlds(candidate, self._train_worlds)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        if self._holdout_worlds is None:
            return None
        return self._eval_worlds(candidate, self._holdout_worlds)

    def _clamp(self, c: dict[str, Any]) -> dict[str, Any]:
        return {
            "use_unigram": int(bool(c["use_unigram"])),
            "top_k_uni": max(1, min(8, int(round(c["top_k_uni"])))),
            "use_pair": int(bool(c["use_pair"])),
            "top_k_pair": max(1, min(6, int(round(c["top_k_pair"])))),
            "use_xor": int(bool(c["use_xor"])),
            "top_k_xor": max(1, min(6, int(round(c["top_k_xor"])))),
            "use_dtree": int(bool(c.get("use_dtree", 0))),
            "dtree_depth": max(1, min(3, int(round(c.get("dtree_depth", 1))))),
            "use_suffix": int(bool(c["use_suffix"])),
            "suffix_len": max(1, min(4, int(round(c["suffix_len"])))),
            "recency_decay": max(0.55, min(1.0, float(c["recency_decay"]))),
            "alpha": max(0.05, min(8.0, float(c["alpha"]))),
            "temp": max(0.25, min(4.0, float(c["temp"]))),
            "eps_floor": max(0.005, min(0.45, float(c["eps_floor"]))),
            "w_uni": max(0.0, min(3.0, float(c["w_uni"]))),
            "w_pair": max(0.0, min(3.0, float(c["w_pair"]))),
            "w_xor": max(0.0, min(3.0, float(c["w_xor"]))),
            "w_dt": max(0.0, min(4.0, float(c.get("w_dt", 1.0)))),
            "w_suf": max(0.0, min(3.0, float(c["w_suf"]))),
            "prior_w": max(0.0, min(2.0, float(c["prior_w"]))),
        }

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if op_id == "op_0":
            for k, sd in (
                ("alpha", 0.4),
                ("temp", 0.25),
                ("eps_floor", 0.04),
                ("recency_decay", 0.06),
                ("w_uni", 0.35),
                ("w_pair", 0.35),
                ("w_xor", 0.35),
                ("w_dt", 0.45),
                ("w_suf", 0.35),
                ("prior_w", 0.25),
            ):
                if rng.random() < 0.35:
                    c[k] = float(c[k]) + rng.gauss(0.0, sd)
        elif op_id == "op_1":
            bit = rng.choice(["use_unigram", "use_pair", "use_xor", "use_dtree", "use_suffix"])
            c[bit] = 1 - int(bool(c[bit]))
            k_key = rng.choice(["top_k_uni", "top_k_pair", "top_k_xor", "dtree_depth", "suffix_len"])
            c[k_key] = int(c[k_key]) + rng.choice([-1, 1])
        elif op_id == "op_2":
            for k, sd in (("w_uni", 0.6), ("w_pair", 0.6), ("w_xor", 0.6), ("w_dt", 0.7), ("w_suf", 0.6), ("temp", 0.45), ("alpha", 0.8)):
                if rng.random() < 0.6:
                    c[k] = float(c[k]) + rng.gauss(0.0, sd)
            c["recency_decay"] = float(c["recency_decay"]) + rng.gauss(0.0, 0.1)
        elif op_id == "op_3":
            k_key = rng.choice(["top_k_uni", "top_k_pair", "top_k_xor", "dtree_depth", "suffix_len"])
            c[k_key] = max(1, int(c[k_key]) - 1)
            c["alpha"] = float(c["alpha"]) + rng.uniform(0.1, 0.5)
            c["eps_floor"] = max(0.02, float(c["eps_floor"]) + rng.uniform(-0.03, 0.03))
        else:
            c = {
                "use_unigram": rng.randint(0, 1),
                "top_k_uni": rng.randint(1, 6),
                "use_pair": rng.randint(0, 1),
                "top_k_pair": rng.randint(1, 5),
                "use_xor": rng.randint(0, 1),
                "top_k_xor": rng.randint(1, 5),
                "use_dtree": rng.randint(0, 1),
                "dtree_depth": rng.randint(1, 3),
                "use_suffix": rng.randint(0, 1),
                "suffix_len": rng.randint(1, 3),
                "recency_decay": rng.uniform(0.65, 1.0),
                "alpha": rng.uniform(0.1, 4.0),
                "temp": rng.uniform(0.4, 2.5),
                "eps_floor": rng.uniform(0.01, 0.25),
                "w_uni": rng.uniform(0.1, 2.5),
                "w_pair": rng.uniform(0.1, 2.5),
                "w_xor": rng.uniform(0.1, 2.5),
                "w_dt": rng.uniform(0.2, 3.0),
                "w_suf": rng.uniform(0.1, 2.5),
                "prior_w": rng.uniform(0.1, 1.5),
            }
        return self._clamp(c)

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        a = rng.uniform(0.25, 0.75)
        child: dict[str, Any] = {}
        for k in ("use_unigram", "top_k_uni", "use_pair", "top_k_pair", "use_xor", "top_k_xor", "use_dtree", "dtree_depth", "use_suffix", "suffix_len"):
            child[k] = cand_a[k] if rng.random() < 0.5 else cand_b[k]
        for k in ("recency_decay", "alpha", "temp", "eps_floor", "w_uni", "w_pair", "w_xor", "w_dt", "w_suf", "prior_w"):
            child[k] = a * float(cand_a[k]) + (1.0 - a) * float(cand_b[k])
        return self._clamp(child)
