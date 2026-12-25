"""Existing-asset heterogeneous Train SearchDomainAdapters for Phase M2-v2.

Zero synthetic mini-puzzles created. Uses ONLY existing frozen repository datasets:
1. ListFunctionsDSLSearchAdapter (Discrete Program Synthesis):
   - Reads ONLY Train 64 tasks from data/external_benchmarks/manifest_r2_lf.json
     (split into 40 inner-search tasks + 24 inner-validation tasks; Hold-out 64 untouched).
   - Searches an ordered compact DSL rule portfolio (<= 10 rules) over ~400 atomic +
     2-step compositional list transforms.
2. R3HCausalModelSearchAdapter (Continuous/Discrete Causal Intervention Prediction):
   - Reads ONLY r3h_causal/data/train8_multidim_worlds.json (8 multidimensional SCM worlds;
     Hold-out 16/16B untouched).
   - Searches a mixed discrete/continuous ridge+interaction+calibration predictor per world
     and scores normalized intervention NLL (0..100 against nll_oracle / nll_trivial).
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.meta_search_abi import SearchDomainAdapter

# ==============================================================================
# Domain 1: List-Functions Train 64 Discrete DSL Program Portfolio Search
# ==============================================================================

_LF_MANIFEST = Path("data/external_benchmarks/manifest_r2_lf.json")


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in ast.literal_eval(text)]


def _build_lf_atomic_library() -> list[tuple[str, Callable[[list[int]], list[int]]]]:
    ops: list[tuple[str, Callable[[list[int]], list[int]]]] = [
        ("id", lambda x: list(x)),
        ("rev", lambda x: list(reversed(x))),
        ("sort", lambda x: sorted(x)),
        ("sort_desc", lambda x: sorted(x, reverse=True)),
        ("dedup", lambda x: list(dict.fromkeys(x))),
        ("dedup_adj", lambda x: [x[i] for i in range(len(x)) if i == 0 or x[i] != x[i - 1]]),
        ("evens", lambda x: [v for v in x if v % 2 == 0]),
        ("odds", lambda x: [v for v in x if v % 2 != 0]),
        ("even_odd", lambda x: [v for v in x if v % 2 == 0] + [v for v in x if v % 2 != 0]),
        ("odd_even", lambda x: [v for v in x if v % 2 != 0] + [v for v in x if v % 2 == 0]),
        ("uniq_only", lambda x: [v for v in x if x.count(v) == 1]),
        ("dups_only", lambda x: [v for v in x if x.count(v) > 1]),
        ("min1", lambda x: [min(x)] if x else []),
        ("max1", lambda x: [max(x)] if x else []),
        ("len1", lambda x: [len(x)]),
        ("sum1", lambda x: [sum(x)]),
        ("nuniq1", lambda x: [len(set(x))]),
        ("mode1", lambda x: [Counter(x).most_common(1)[0][0]] if x else []),
        ("least1", lambda x: [Counter(x).most_common()[-1][0]] if x else []),
        ("drop_min", lambda x: [v for v in x if v != min(x)] if x else []),
        ("drop_max", lambda x: [v for v in x if v != max(x)] if x else []),
        ("first_last", lambda x: [x[0], x[-1]] if len(x) >= 2 else list(x)),
        ("last_first", lambda x: [x[-1], x[0]] if len(x) >= 2 else list(x)),
        ("swap_ends", lambda x: [x[-1]] + x[1:-1] + [x[0]] if len(x) >= 2 else list(x)),
        ("step2_0", lambda x: x[::2]),
        ("step2_1", lambda x: x[1::2]),
        ("step2_cat", lambda x: x[::2] + x[1::2]),
        ("half_l", lambda x: x[: len(x) // 2]),
        ("half_r", lambda x: x[len(x) // 2 :]),
        ("mid1", lambda x: [x[len(x) // 2]] if x else []),
        ("adj_diff", lambda x: [x[i + 1] - x[i] for i in range(len(x) - 1)]),
        ("cumsum", lambda x: [sum(x[: i + 1]) for i in range(len(x))]),
        ("palin", lambda x: x + list(reversed(x))),
        ("double_cat", lambda x: x + x),
        ("idx_x0", lambda x: [x[x[0]]] if x and 0 <= x[0] < len(x) else []),
        ("idx_x0_1", lambda x: [x[x[0] - 1]] if x and 1 <= x[0] <= len(x) else []),
        ("take_x0", lambda x: x[: x[0]] if x and x[0] >= 0 else []),
        ("drop_x0", lambda x: x[x[0] :] if x and x[0] >= 0 else []),
        ("inc1", lambda x: [v + 1 for v in x]),
        ("dec1", lambda x: [v - 1 for v in x]),
        ("mul2", lambda x: [v * 2 for v in x]),
    ]
    for k in range(1, 7):
        ops.append((f"take_{k}", lambda x, k=k: x[:k]))
        ops.append((f"drop_{k}", lambda x, k=k: x[k:]))
        ops.append((f"dropr_{k}", lambda x, k=k: x[:-k] if len(x) >= k else []))
        ops.append((f"taker_{k}", lambda x, k=k: x[-k:] if len(x) >= k else list(x)))
        ops.append((f"at_{k}", lambda x, k=k: [x[k - 1]] if len(x) >= k else []))
        ops.append((f"atr_{k}", lambda x, k=k: [x[-k]] if len(x) >= k else []))
        ops.append((f"del_{k}", lambda x, k=k: x[: k - 1] + x[k:] if len(x) >= k else list(x)))
        ops.append((f"rotl_{k}", lambda x, k=k: x[k:] + x[:k] if x else []))
        ops.append((f"rotr_{k}", lambda x, k=k: x[-k:] + x[:-k] if x else []))
        ops.append((f"rep_{k}", lambda x, k=k: [e for e in x for _ in range(k)]))
    for v in range(0, 10):
        ops.append((f"rem_{v}", lambda x, v=v: [e for e in x if e != v]))
        ops.append((f"gt_{v}", lambda x, v=v: [e for e in x if e > v]))
        ops.append((f"lt_{v}", lambda x, v=v: [e for e in x if e < v]))
        ops.append((f"cnt_{v}", lambda x, v=v: [x.count(v)]))
        ops.append((f"before_{v}", lambda x, v=v: x[: x.index(v)] if v in x else list(x)))
        ops.append((f"after_{v}", lambda x, v=v: x[x.index(v) + 1 :] if v in x else []))
    for a in range(0, 5):
        for b in range(a + 1, 7):
            ops.append((f"sl_{a}_{b}", lambda x, a=a, b=b: x[a:b]))
    return ops


_LF_OPS_LIST = _build_lf_atomic_library()
_LF_OPS_MAP = dict(_LF_OPS_LIST)
_LF_OP_NAMES = [name for name, _ in _LF_OPS_LIST]
_LF_CORE_NAMES = _LF_OP_NAMES[:48]


class ListFunctionsDSLSearchAdapter(SearchDomainAdapter):
    """0-API search over a bounded portfolio of compositional list-transform rules."""

    def __init__(
        self,
        *,
        manifest_path: str | Path = _LF_MANIFEST,
        max_rules: int = 12,
        train_slice: int = 40,
        n_train_ex: int = 6,
        n_eval_ex: int = 6,
    ) -> None:
        mpath = Path(manifest_path)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        files_map: dict[str, str] = manifest["files"]
        all_jsons = sorted(k for k in files_map if k.endswith(".json"))
        # Strictly Train 64 only (never touches Hold-out 64)
        train64 = all_jsons[:64]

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
        self._max_rules = max_rules
        self._rule_cache: dict[tuple[str, str], dict[str, float]] = {}

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": len(self._search_tasks),
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        # Minimal 2-rule seed (identity + sort) with large headroom
        return {"rules": [["id", ""], ["sort", ""]]}

    def _eval_single_rule(self, r1: str, r2: str, tasks: list[dict[str, Any]]) -> dict[str, float]:
        key = (r1, r2)
        if tasks is self._search_tasks and key in self._rule_cache:
            return self._rule_cache[key]
        f1 = _LF_OPS_MAP.get(r1)
        f2 = _LF_OPS_MAP.get(r2) if r2 else None
        out_scores: dict[str, float] = {}
        if f1 is None or (r2 and f2 is None):
            return {t["id"]: 0.0 for t in tasks}

        for t in tasks:
            fits = True
            for inp, tgt in t["train"]:
                try:
                    mid = f1(list(inp))
                    pred = f2(list(mid)) if f2 is not None else mid
                    if pred != tgt:
                        fits = False
                        break
                except Exception:
                    fits = False
                    break
            if not fits:
                out_scores[t["id"]] = 0.0
                continue
            hits = 0
            for inp, tgt in t["eval"]:
                try:
                    mid = f1(list(inp))
                    pred = f2(list(mid)) if f2 is not None else mid
                    if pred == tgt:
                        hits += 1
                except Exception:
                    pass
            out_scores[t["id"]] = 100.0 * float(hits) / float(len(t["eval"]))

        if tasks is self._search_tasks:
            self._rule_cache[key] = out_scores
        return out_scores

    def _eval_on_tasks(self, candidate: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
        rules = candidate.get("rules") or []
        per_task = {t["id"]: 0.0 for t in tasks}
        seen: set[tuple[str, str]] = set()
        valid_rules = 0
        for pair in rules[: self._max_rules]:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            r1, r2 = str(pair[0]), str(pair[1])
            if (r1, r2) in seen:
                continue
            seen.add((r1, r2))
            valid_rules += 1
            r_scores = self._eval_single_rule(r1, r2, tasks)
            for tid, sc in r_scores.items():
                if sc > per_task[tid]:
                    per_task[tid] = sc
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        return {
            "score": mean_sc,
            "mean_score": mean_sc,
            "per_task_scores": per_task,
            "complexity": valid_rules,
            "crash_count": 0,
            "timeout_count": 0,
        }

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_on_tasks(candidate, self._search_tasks)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_on_tasks(candidate, self._val_tasks)

    def _rand_atomic(self, rng: random.Random) -> list[str]:
        return [rng.choice(_LF_OP_NAMES), ""]

    def _rand_composed(self, rng: random.Random) -> list[str]:
        return [rng.choice(_LF_CORE_NAMES), rng.choice(_LF_CORE_NAMES)]

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        rules = [list(r) for r in (candidate.get("rules") or [])][: self._max_rules]
        if op_id == "op_0":
            # Add or replace 1 atomic rule
            new_r = self._rand_atomic(rng)
            if len(rules) < self._max_rules and rng.random() < 0.65:
                rules.append(new_r)
            elif rules:
                rules[rng.randrange(len(rules))] = new_r
            else:
                rules = [new_r]
        elif op_id == "op_1":
            # Add or replace 1 compositional 2-step rule
            new_r = self._rand_composed(rng)
            if len(rules) < self._max_rules and rng.random() < 0.65:
                rules.append(new_r)
            elif rules:
                rules[rng.randrange(len(rules))] = new_r
            else:
                rules = [new_r]
        elif op_id == "op_2":
            # Multi-slot mutation (2 slots changed)
            for _ in range(2):
                new_r = self._rand_atomic(rng) if rng.random() < 0.7 else self._rand_composed(rng)
                if len(rules) < self._max_rules and rng.random() < 0.5:
                    rules.append(new_r)
                elif rules:
                    rules[rng.randrange(len(rules))] = new_r
        elif op_id == "op_3":
            # Prune / simplify 1 rule and insert fresh atomic
            if len(rules) > 1:
                rules.pop(rng.randrange(len(rules)))
            if rng.random() < 0.5 and len(rules) < self._max_rules:
                rules.append(self._rand_atomic(rng))
        else:
            # op_4: Broad restart of half the portfolio
            k = max(2, self._max_rules // 2)
            keep = rules[: max(1, len(rules) // 2)]
            while len(keep) < min(self._max_rules, k + 2):
                keep.append(self._rand_atomic(rng) if rng.random() < 0.7 else self._rand_composed(rng))
            rules = keep
        return {"rules": rules[: self._max_rules]}

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        ra = [tuple(r) for r in (cand_a.get("rules") or [])]
        rb = [tuple(r) for r in (cand_b.get("rules") or [])]
        pool = list(dict.fromkeys(ra + rb))
        rng.shuffle(pool)
        # Prefer keeping rules that already cover distinct tasks by taking union up to max_rules
        chosen = [list(r) for r in pool[: self._max_rules]]
        return {"rules": chosen}


# ==============================================================================
# Domain 2: R3-H Multidimensional Causal Intervention Model Search (Pure Stdlib)
# ==============================================================================

_R3H_TRAIN8 = Path("r3h_causal/data/train8_multidim_worlds.json")


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with partial pivoting."""
    n = len(b_vec)
    a = [row[:] for row in a_mat]
    b = b_vec[:]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            continue
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        diag = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / diag
            if factor == 0.0:
                continue
            for c in range(col, n):
                a[r][c] -= factor * a[col][c]
            b[r] -= factor * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        diag = a[r][r]
        if abs(diag) < 1e-12:
            x[r] = 0.0
            continue
        s = b[r] - sum(a[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / diag
    return x


def _fit_ridge(x_rows: list[list[float]], y: list[float], lam: float) -> list[float]:
    d = len(x_rows[0])
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for row, yi in zip(x_rows, y):
        for i in range(d):
            ri = row[i]
            xty[i] += ri * yi
            for j in range(i, d):
                xtx[i][j] += ri * row[j]
    for i in range(d):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        # Do not penalize intercept (index 0)
        if i > 0:
            xtx[i][i] += lam
    return _solve_linear_system(xtx, xty)


class R3HCausalModelSearchAdapter(SearchDomainAdapter):
    """0-API search over continuous/discrete causal intervention predictor structure."""

    def __init__(
        self,
        *,
        data_path: str | Path = _R3H_TRAIN8,
        train_worlds: int = 6,
    ) -> None:
        raw = json.loads(Path(data_path).read_text(encoding="utf-8"))
        worlds = raw["worlds"]
        self._search_worlds = worlds[:train_worlds]
        self._val_worlds = worlds[train_worlds:]

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": len(self._search_worlds),
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        # Intentionally weak/uncalibrated linear baseline (high headroom)
        return {
            "log_ridge": 3.5,
            "use_quad": 0,
            "use_tanh": 0,
            "sigma_scale": 2.4,
            "sigma_floor": 1.2,
            "prior_shrink": 0.75,
            "clip_z": 1.0,
            "use_robust_trim": 0,
        }

    def _feat(self, val: float, use_quad: int, use_tanh: int, clip_z: float) -> list[float]:
        v = max(-clip_z, min(clip_z, val))
        feats = [1.0, v]
        if use_quad:
            feats.append(v * v)
        if use_tanh:
            feats.append(math.tanh(v))
        return feats

    def _score_world(self, world: dict[str, Any], cand: dict[str, Any]) -> float:
        obs = world["obs_init"]
        queries = world["eval_queries"]
        gts = world["ground_truth"]
        lam = math.exp(max(-6.0, min(6.0, float(cand["log_ridge"]))))
        use_quad = int(bool(cand["use_quad"]))
        use_tanh = int(bool(cand["use_tanh"]))
        sigma_scale = max(0.15, min(5.0, float(cand["sigma_scale"])))
        sigma_floor = max(0.05, min(3.0, float(cand["sigma_floor"])))
        prior_shrink = max(0.0, min(0.95, float(cand["prior_shrink"])))
        clip_z = max(0.5, min(10.0, float(cand["clip_z"])))
        use_trim = int(bool(cand["use_robust_trim"]))

        # Cache per-(src, tgt) regression within world
        models: dict[tuple[int, int], tuple[list[float], float, float]] = {}
        nll_sum = 0.0
        for q, gt in zip(queries, gts):
            do_map = q["do"]
            tgt = int(q["target"])
            src_str, do_val_raw = next(iter(do_map.items()))
            src = int(src_str)
            do_val = float(do_val_raw)

            key = (src, tgt)
            if key not in models:
                pairs = [(float(row[src]), float(row[tgt])) for row in obs]
                if use_trim and len(pairs) >= 10:
                    ys_sorted = sorted(p[1] for p in pairs)
                    lo_y, hi_y = ys_sorted[2], ys_sorted[-3]
                    pairs = [(a, b) for a, b in pairs if lo_y <= b <= hi_y] or pairs
                xs = [self._feat(a, use_quad, use_tanh, clip_z) for a, _ in pairs]
                ys = [b for _, b in pairs]
                y_mean = sum(ys) / float(len(ys))
                w = _fit_ridge(xs, ys, lam)
                res_sq = []
                for x_row, yi in zip(xs, ys):
                    pred_i = sum(wi * xi for wi, xi in zip(w, x_row))
                    res_sq.append((yi - pred_i) ** 2)
                resid_std = math.sqrt(sum(res_sq) / float(max(1, len(res_sq))))
                models[key] = (w, resid_std, y_mean)

            w, resid_std, y_mean = models[key]
            qf = self._feat(do_val, use_quad, use_tanh, clip_z)
            raw_mu = sum(wi * xi for wi, xi in zip(w, qf))
            mu_hat = (1.0 - prior_shrink) * raw_mu + prior_shrink * y_mean
            sig_hat = max(sigma_floor, sigma_scale * resid_std)

            mu_true = float(gt["mu_true"])
            sig_true = float(gt["sigma_true"])
            # Exact expected Gaussian NLL: E_{Y ~ N(mu_true, sig_true^2)}[-log N(Y; mu_hat, sig_hat^2)]
            nll = 0.5 * math.log(2.0 * math.pi * sig_hat * sig_hat) + (
                (sig_true * sig_true + (mu_true - mu_hat) ** 2) / (2.0 * sig_hat * sig_hat)
            )
            nll_sum += min(50.0, nll)

        mean_nll = nll_sum / float(max(1, len(queries)))
        nll_ora = float(world["nll_oracle"])
        nll_triv = float(world["nll_trivial"])
        denom = max(1e-6, nll_triv - nll_ora)
        score = 100.0 * (nll_triv - mean_nll) / denom
        return max(-50.0, min(100.0, score))

    def _eval_worlds(self, cand: dict[str, Any], worlds: list[dict[str, Any]]) -> dict[str, Any]:
        per_task = {str(w["world_id"]): self._score_world(w, cand) for w in worlds}
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        comp = 1 + int(bool(cand["use_quad"])) + int(bool(cand["use_tanh"])) + int(bool(cand["use_robust_trim"]))
        return {
            "score": mean_sc,
            "mean_score": mean_sc,
            "per_task_scores": per_task,
            "complexity": comp,
            "crash_count": 0,
            "timeout_count": 0,
        }

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_worlds(candidate, self._search_worlds)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_worlds(candidate, self._val_worlds)

    def _clamp(self, c: dict[str, Any]) -> dict[str, Any]:
        return {
            "log_ridge": max(-5.0, min(5.0, float(c["log_ridge"]))),
            "use_quad": int(bool(c["use_quad"])),
            "use_tanh": int(bool(c["use_tanh"])),
            "sigma_scale": max(0.2, min(4.0, float(c["sigma_scale"]))),
            "sigma_floor": max(0.05, min(2.5, float(c["sigma_floor"]))),
            "prior_shrink": max(0.0, min(0.95, float(c["prior_shrink"]))),
            "clip_z": max(0.5, min(8.0, float(c["clip_z"]))),
            "use_robust_trim": int(bool(c["use_robust_trim"])),
        }

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if op_id == "op_0":
            # Fine local Gaussian step on 1-2 continuous params
            for key, sd in (("log_ridge", 0.6), ("sigma_scale", 0.25), ("sigma_floor", 0.15), ("prior_shrink", 0.12), ("clip_z", 0.8)):
                if rng.random() < 0.4:
                    c[key] = float(c[key]) + rng.gauss(0.0, sd)
        elif op_id == "op_1":
            # Discrete structural bit flip
            bit = rng.choice(["use_quad", "use_tanh", "use_robust_trim"])
            c[bit] = 1 - int(bool(c[bit]))
        elif op_id == "op_2":
            # Medium correlated multi-parameter jump
            c["log_ridge"] = float(c["log_ridge"]) + rng.gauss(0.0, 1.4)
            c["sigma_scale"] = float(c["sigma_scale"]) + rng.gauss(0.0, 0.5)
            c["prior_shrink"] = float(c["prior_shrink"]) + rng.gauss(0.0, 0.25)
            c["clip_z"] = float(c["clip_z"]) + rng.gauss(0.0, 1.5)
        elif op_id == "op_3":
            # Regularization / simplification move
            c["use_quad"] = 0
            c["use_tanh"] = 0
            c["prior_shrink"] = max(0.0, float(c["prior_shrink"]) - rng.uniform(0.05, 0.2))
            c["sigma_floor"] = max(0.05, float(c["sigma_floor"]) - rng.uniform(0.05, 0.2))
        else:
            # op_4: Global random restart
            c = {
                "log_ridge": rng.uniform(-4.0, 4.0),
                "use_quad": rng.randint(0, 1),
                "use_tanh": rng.randint(0, 1),
                "sigma_scale": rng.uniform(0.4, 2.5),
                "sigma_floor": rng.uniform(0.05, 1.5),
                "prior_shrink": rng.uniform(0.0, 0.8),
                "clip_z": rng.uniform(1.0, 8.0),
                "use_robust_trim": rng.randint(0, 1),
            }
        return self._clamp(c)

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        alpha = rng.uniform(0.25, 0.75)
        child: dict[str, Any] = {}
        for k in ("log_ridge", "sigma_scale", "sigma_floor", "prior_shrink", "clip_z"):
            child[k] = alpha * float(cand_a[k]) + (1.0 - alpha) * float(cand_b[k])
        for k in ("use_quad", "use_tanh", "use_robust_trim"):
            child[k] = int(bool(cand_a[k] if rng.random() < 0.5 else cand_b[k]))
        return self._clamp(child)
