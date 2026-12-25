"""Phase M2-v2 Phase 3: Unseen OOD & M3 SearchDomainAdapters (Pure Stdlib, 0-API).

Provides three completely unseen domains never touched during M2-v2 Outer Loop:
1. OneDARCGridSearchAdapter:
   - Existing external benchmark data/external_benchmarks/manifest_r2.json (1d_arc/, 108 tasks:
     18 categories x 6 tasks -> 54 search / 54 unseen holdout, SHA-256 verified).
   - Searches a bounded portfolio of 1D spatial/object grid transformation rules.
2. R3ISymbolicSearchAdapter:
   - Existing r3i_symbolic/data/train8_sym_worlds.json (8 symbolic sequence worlds,
     split 6 search / 2 unseen val; zero overlap with Phase 2 Train domains).
   - Searches a discrete/continuous symbolic bit-pattern classifier & calibration model
     scored by normalized cross-entropy (0..100 against ce_oracle / ce_trivial).
3. M3PartnerSearchAdapter (G-M2-4):
   - Unseen M3 autonomous partner preference-alignment + hard/soft falsification policy search.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable

from m2_hyper_rsi.meta_search_abi import SearchDomainAdapter

# ==============================================================================
# OOD Domain 1: 1D-ARC (18 categories x 6 = 108 tasks -> 54 Search / 54 Holdout)
# ==============================================================================

_R2_MANIFEST = Path("data/external_benchmarks/manifest_r2.json")


def _extract_runs(arr: list[int]) -> list[tuple[int, int, int]]:
    """Return contiguous non-zero runs as (start, end_excl, color)."""
    runs: list[tuple[int, int, int]] = []
    n = len(arr)
    i = 0
    while i < n:
        if arr[i] == 0:
            i += 1
            continue
        c = arr[i]
        j = i + 1
        while j < n and arr[j] == c:
            j += 1
        runs.append((i, j, c))
        i = j
    return runs


def _shift_nonzero(arr: list[int], delta: int) -> list[int]:
    n = len(arr)
    out = [0] * n
    for i, v in enumerate(arr):
        if v != 0:
            ni = i + delta
            if 0 <= ni < n:
                out[ni] = v
    return out


def _denoise_isolated(arr: list[int]) -> list[int]:
    n = len(arr)
    out = list(arr)
    for i in range(n):
        if arr[i] != 0:
            left = arr[i - 1] if i > 0 else 0
            right = arr[i + 1] if i + 1 < n else 0
            if left != arr[i] and right != arr[i]:
                out[i] = 0
    return out


def _denoise_small(arr: list[int], max_len: int) -> list[int]:
    out = list(arr)
    for s, e, _c in _extract_runs(arr):
        if (e - s) <= max_len:
            for k in range(s, e):
                out[k] = 0
    return out


def _keep_largest_run(arr: list[int]) -> list[int]:
    runs = _extract_runs(arr)
    if not runs:
        return list(arr)
    s, e, c = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
    out = [0] * len(arr)
    for k in range(s, e):
        out[k] = c
    return out


def _fill_between_same_color(arr: list[int]) -> list[int]:
    out = list(arr)
    colors = {v for v in arr if v != 0}
    for c in colors:
        idxs = [i for i, v in enumerate(arr) if v == c]
        if len(idxs) >= 2:
            for k in range(idxs[0], idxs[-1] + 1):
                if out[k] == 0:
                    out[k] = c
    return out


def _fill_between_any(arr: list[int]) -> list[int]:
    nz = [i for i, v in enumerate(arr) if v != 0]
    if len(nz) < 2:
        return list(arr)
    out = list(arr)
    fill_c = arr[nz[0]]
    for k in range(nz[0], nz[-1] + 1):
        if out[k] == 0:
            out[k] = fill_c
    return out


def _hollow_runs(arr: list[int]) -> list[int]:
    out = list(arr)
    for s, e, _c in _extract_runs(arr):
        if e - s >= 3:
            for k in range(s + 1, e - 1):
                out[k] = 0
    return out


def _flip_each_run_bbox(arr: list[int]) -> list[int]:
    nz = [i for i, v in enumerate(arr) if v != 0]
    if not nz:
        return list(arr)
    s, e = nz[0], nz[-1] + 1
    out = list(arr)
    out[s:e] = list(reversed(arr[s:e]))
    return out


def _gravity_left(arr: list[int]) -> list[int]:
    nz = [v for v in arr if v != 0]
    return nz + [0] * (len(arr) - len(nz))


def _gravity_right(arr: list[int]) -> list[int]:
    nz = [v for v in arr if v != 0]
    return [0] * (len(arr) - len(nz)) + nz


def _move_to_left_wall(arr: list[int]) -> list[int]:
    nz = [i for i, v in enumerate(arr) if v != 0]
    if not nz:
        return list(arr)
    return _shift_nonzero(arr, -nz[0])


def _move_to_right_wall(arr: list[int]) -> list[int]:
    nz = [i for i, v in enumerate(arr) if v != 0]
    if not nz:
        return list(arr)
    return _shift_nonzero(arr, (len(arr) - 1) - nz[-1])


def _expand_runs(arr: list[int], pad: int) -> list[int]:
    n = len(arr)
    out = list(arr)
    for s, e, c in _extract_runs(arr):
        for k in range(max(0, s - pad), min(n, e + pad)):
            if out[k] == 0:
                out[k] = c
    return out


def _shrink_runs(arr: list[int], trim: int) -> list[int]:
    out = list(arr)
    for s, e, _c in _extract_runs(arr):
        for k in range(s, min(e, s + trim)):
            out[k] = 0
        for k in range(max(s, e - trim), e):
            out[k] = 0
    return out


def _mirror_around_marker(arr: list[int]) -> list[int]:
    runs = _extract_runs(arr)
    if len(runs) != 2:
        return list(arr)
    # Use single-pixel run as mirror axis if present
    singles = [r for r in runs if r[1] - r[0] == 1]
    others = [r for r in runs if r[1] - r[0] > 1]
    if len(singles) != 1 or len(others) != 1:
        return list(arr)
    axis = singles[0][0]
    s, e, c = others[0]
    out = list(arr)
    n = len(arr)
    for k in range(s, e):
        mk = 2 * axis - k
        if 0 <= mk < n:
            out[mk] = c
    return out


def _recolor_by_majority(arr: list[int]) -> list[int]:
    nz = [v for v in arr if v != 0]
    if not nz:
        return list(arr)
    maj = Counter(nz).most_common(1)[0][0]
    return [maj if v != 0 else 0 for v in arr]


def _extend_pattern_period(arr: list[int]) -> list[int]:
    nz = [i for i, v in enumerate(arr) if v != 0]
    if len(nz) < 2:
        return list(arr)
    seg = arr[nz[0] : nz[-1] + 1]
    p = len(seg)
    return [seg[(i - nz[0]) % p] for i in range(len(arr))]


def _swap_two_colors(arr: list[int]) -> list[int]:
    cols = sorted({v for v in arr if v != 0})
    if len(cols) != 2:
        return list(arr)
    a, b = cols
    return [b if v == a else (a if v == b else v) for v in arr]


def _build_1d_arc_ops() -> list[tuple[str, Callable[[list[int]], list[int]]]]:
    ops: list[tuple[str, Callable[[list[int]], list[int]]]] = [
        ("id", lambda x: list(x)),
        ("rev", lambda x: list(reversed(x))),
        ("flip_bbox", _flip_each_run_bbox),
        ("denoise_iso", _denoise_isolated),
        ("denoise_1", lambda x: _denoise_small(x, 1)),
        ("denoise_2", lambda x: _denoise_small(x, 2)),
        ("keep_largest", _keep_largest_run),
        ("fill_same", _fill_between_same_color),
        ("fill_any", _fill_between_any),
        ("hollow", _hollow_runs),
        ("grav_l", _gravity_left),
        ("grav_r", _gravity_right),
        ("wall_l", _move_to_left_wall),
        ("wall_r", _move_to_right_wall),
        ("expand_1", lambda x: _expand_runs(x, 1)),
        ("expand_2", lambda x: _expand_runs(x, 2)),
        ("shrink_1", lambda x: _shrink_runs(x, 1)),
        ("mirror_axis", _mirror_around_marker),
        ("recolor_maj", _recolor_by_majority),
        ("extend_pat", _extend_pattern_period),
        ("swap_2c", _swap_two_colors),
    ]
    for d in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
        ops.append((f"shift_{d}", lambda x, d=d: _shift_nonzero(x, d)))
    for k in (1, 2, 3, 4):
        ops.append((f"rotl_{k}", lambda x, k=k: x[k:] + x[:k] if x else []))
        ops.append((f"rotr_{k}", lambda x, k=k: x[-k:] + x[:-k] if x else []))
    return ops


_ARC_OPS_LIST = _build_1d_arc_ops()
_ARC_OPS_MAP = dict(_ARC_OPS_LIST)
_ARC_OP_NAMES = [name for name, _ in _ARC_OPS_LIST]


class OneDARCGridSearchAdapter(SearchDomainAdapter):
    """Unseen OOD 0-API search adapter over 1D-ARC spatial transformation portfolios."""

    def __init__(
        self,
        *,
        manifest_path: str | Path = _R2_MANIFEST,
        allow_sealed_eval: bool = False,
        max_rules: int = 12,
    ) -> None:
        if not allow_sealed_eval:
            raise PermissionError(
                "Refusing to open 1D-ARC OOD benchmark without allow_sealed_eval=True"
            )
        mpath = Path(manifest_path)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        files_map: dict[str, str] = manifest["files"]
        arc_jsons = sorted(k for k in files_map if k.startswith("1d_arc/") and k.endswith(".json"))
        if len(arc_jsons) < 100:
            raise ValueError(f"Expected >=100 1D-ARC tasks, found {len(arc_jsons)}")

        # Stratified category split: 3 search + 3 holdout per category (54 search / 54 holdout)
        by_cat: dict[str, list[str]] = {}
        for rel in arc_jsons:
            cat = rel.split("/")[1]
            by_cat.setdefault(cat, []).append(rel)

        search_tasks: list[dict[str, Any]] = []
        holdout_tasks: list[dict[str, Any]] = []
        for cat in sorted(by_cat):
            rels = sorted(by_cat[cat])
            half = len(rels) // 2
            for idx, rel in enumerate(rels):
                fpath = mpath.parent / rel
                if hashlib.sha256(fpath.read_bytes()).hexdigest() != files_map[rel]:
                    raise ValueError(f"SHA-256 mismatch for {rel}")
                raw = json.loads(fpath.read_text(encoding="utf-8"))
                tr = [(list(e["input"][0]), list(e["output"][0])) for e in raw["train"]]
                te = [(list(e["input"][0]), list(e["output"][0])) for e in raw["test"]]
                item = {"id": f"ARC_{cat}_{idx}", "train": tr, "eval": te}
                if idx < half:
                    search_tasks.append(item)
                else:
                    holdout_tasks.append(item)

        self._search_tasks = search_tasks
        self._val_tasks = holdout_tasks
        self._max_rules = max_rules
        self._rule_cache: dict[tuple[str, str], dict[str, float]] = {}
        self._manifest_sha256 = hashlib.sha256(mpath.read_bytes()).hexdigest()

    @property
    def manifest_sha256(self) -> str:
        return self._manifest_sha256

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": len(self._search_tasks),
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        return {"rules": [["id", ""], ["rev", ""]]}

    def _eval_rule(self, r1: str, r2: str, tasks: list[dict[str, Any]]) -> dict[str, float]:
        key = (r1, r2)
        if tasks is self._search_tasks and key in self._rule_cache:
            return self._rule_cache[key]
        f1 = _ARC_OPS_MAP.get(r1)
        f2 = _ARC_OPS_MAP.get(r2) if r2 else None
        if f1 is None or (r2 and f2 is None):
            return {t["id"]: 0.0 for t in tasks}
        out: dict[str, float] = {}
        for t in tasks:
            ok_tr = True
            for inp, tgt in t["train"]:
                try:
                    mid = f1(list(inp))
                    pred = f2(list(mid)) if f2 is not None else mid
                    if pred != tgt:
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
                    mid = f1(list(inp))
                    pred = f2(list(mid)) if f2 is not None else mid
                    if pred == tgt:
                        hits += 1
                except Exception:
                    pass
            out[t["id"]] = 100.0 * float(hits) / float(max(1, len(t["eval"])))
        if tasks is self._search_tasks:
            self._rule_cache[key] = out
        return out

    def _eval_tasks(self, candidate: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
        rules = candidate.get("rules") or []
        per_task = {t["id"]: 0.0 for t in tasks}
        seen: set[tuple[str, str]] = set()
        n_valid = 0
        for pair in rules[: self._max_rules]:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            r1, r2 = str(pair[0]), str(pair[1])
            if (r1, r2) in seen:
                continue
            seen.add((r1, r2))
            n_valid += 1
            rs = self._eval_rule(r1, r2, tasks)
            for tid, sc in rs.items():
                if sc > per_task[tid]:
                    per_task[tid] = sc
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        return {
            "score": mean_sc,
            "mean_score": mean_sc,
            "per_task_scores": per_task,
            "complexity": n_valid,
            "crash_count": 0,
            "timeout_count": 0,
        }

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_tasks(candidate, self._search_tasks)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_tasks(candidate, self._val_tasks)

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        rules = [list(r) for r in (candidate.get("rules") or [])][: self._max_rules]
        if op_id == "op_0":
            nr = [rng.choice(_ARC_OP_NAMES), ""]
            if len(rules) < self._max_rules and rng.random() < 0.65:
                rules.append(nr)
            elif rules:
                rules[rng.randrange(len(rules))] = nr
            else:
                rules = [nr]
        elif op_id == "op_1":
            nr = [rng.choice(_ARC_OP_NAMES), rng.choice(_ARC_OP_NAMES)]
            if len(rules) < self._max_rules and rng.random() < 0.65:
                rules.append(nr)
            elif rules:
                rules[rng.randrange(len(rules))] = nr
            else:
                rules = [nr]
        elif op_id == "op_2":
            for _ in range(2):
                nr = [rng.choice(_ARC_OP_NAMES), "" if rng.random() < 0.7 else rng.choice(_ARC_OP_NAMES)]
                if len(rules) < self._max_rules and rng.random() < 0.5:
                    rules.append(nr)
                elif rules:
                    rules[rng.randrange(len(rules))] = nr
        elif op_id == "op_3":
            if len(rules) > 1:
                rules.pop(rng.randrange(len(rules)))
            if rng.random() < 0.5 and len(rules) < self._max_rules:
                rules.append([rng.choice(_ARC_OP_NAMES), ""])
        else:
            keep = rules[: max(1, len(rules) // 2)]
            while len(keep) < min(self._max_rules, 7):
                keep.append([rng.choice(_ARC_OP_NAMES), "" if rng.random() < 0.7 else rng.choice(_ARC_OP_NAMES)])
            rules = keep
        return {"rules": rules[: self._max_rules]}

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        ra = [tuple(r) for r in (cand_a.get("rules") or [])]
        rb = [tuple(r) for r in (cand_b.get("rules") or [])]
        pool = list(dict.fromkeys(ra + rb))
        rng.shuffle(pool)
        return {"rules": [list(r) for r in pool[: self._max_rules]]}


# ==============================================================================
# OOD Domain 2: R3-I Symbolic Sequence Worlds (Unseen Symbolic Classification)
# ==============================================================================

_R3I_TRAIN8 = Path("r3i_symbolic/data/train8_sym_worlds.json")


class R3ISymbolicSearchAdapter(SearchDomainAdapter):
    """Unseen OOD 0-API search adapter over symbolic sequence probability models."""

    def __init__(
        self,
        *,
        data_path: str | Path = _R3I_TRAIN8,
        train_worlds: int = 5,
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
        return {
            "use_unigram": 1,
            "use_bigram": 0,
            "use_last_k": 1,
            "use_parity": 0,
            "alpha": 4.0,
            "temp": 2.5,
            "eps_mix": 0.35,
            "nb_weight": 0.5,
        }

    def _seq_features(self, seq: list[list[int]], cand: dict[str, Any]) -> list[str]:
        flat = [int(v) for step in seq for v in step]
        feats: list[str] = []
        if cand["use_unigram"]:
            for idx, v in enumerate(flat):
                feats.append(f"u{idx}={v}")
        if cand["use_bigram"]:
            for idx in range(len(flat) - 1):
                feats.append(f"b{idx}={flat[idx]}{flat[idx + 1]}")
        last_k = max(0, min(4, int(cand["use_last_k"])))
        if last_k > 0 and flat:
            feats.append("lk=" + "".join(str(v) for v in flat[-last_k:]))
        if cand["use_parity"] and flat:
            feats.append(f"par={sum(flat) % 2}")
            feats.append(f"cnt={min(4, sum(flat))}")
        return feats or ["bias"]

    def _score_world(self, world: dict[str, Any], cand: dict[str, Any]) -> float:
        obs = world["obs_init"]
        queries = world["eval_queries"]
        gts = world["ground_truth"]
        alpha = max(0.05, min(10.0, float(cand["alpha"])))
        temp = max(0.25, min(4.0, float(cand["temp"])))
        eps_mix = max(0.01, min(0.49, float(cand["eps_mix"])))
        nb_w = max(0.0, min(1.0, float(cand["nb_weight"])))

        # Fit Naive Bayes + exact suffix/pattern counts on obs_init
        class_counts: Counter[int] = Counter()
        feat_counts: dict[int, Counter[str]] = {}
        vocab: set[str] = set()
        for row in obs:
            y = int(row["out"][-1])
            class_counts[y] += 1
            fc = feat_counts.setdefault(y, Counter())
            for f in self._seq_features(row["seq"], cand):
                fc[f] += 1
                vocab.add(f)

        classes = sorted(set(class_counts.keys()) | {0, 1})
        n_cls = len(classes)
        n_obs = max(1, sum(class_counts.values()))
        v_size = max(1, len(vocab))

        ce_sum = 0.0
        for q, gt in zip(queries, gts):
            q_feats = self._seq_features(q, cand)
            logp: list[float] = []
            for c in classes:
                prior = math.log((class_counts[c] + alpha) / float(n_obs + alpha * n_cls))
                fc = feat_counts.get(c, Counter())
                denom = float(sum(fc.values()) + alpha * v_size)
                ll = sum(math.log((fc[f] + alpha) / denom) for f in q_feats)
                logp.append((prior + nb_w * ll) / temp)
            m_lp = max(logp)
            exps = [math.exp(v - m_lp) for v in logp]
            z = sum(exps)
            probs = [(1.0 - eps_mix) * (e / z) + eps_mix / float(n_cls) for e in exps]

            p_star = gt["p_star"]
            ce = 0.0
            for ps, ph in zip(p_star, probs):
                ce -= float(ps) * math.log(max(1e-9, float(ph)))
            ce_sum += ce

        mean_ce = ce_sum / float(max(1, len(queries)))
        ce_ora = float(world["ce_oracle"])
        ce_triv = float(world["ce_trivial"])
        denom = max(1e-6, ce_triv - ce_ora)
        score = 100.0 * (ce_triv - mean_ce) / denom
        return max(-50.0, min(100.0, score))

    def _eval_worlds(self, cand: dict[str, Any], worlds: list[dict[str, Any]]) -> dict[str, Any]:
        per_task = {str(w["world_id"]): self._score_world(w, cand) for w in worlds}
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        comp = (
            int(bool(cand["use_unigram"]))
            + 2 * int(bool(cand["use_bigram"]))
            + int(cand["use_last_k"])
            + int(bool(cand["use_parity"]))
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
        return self._eval_worlds(candidate, self._search_worlds)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_worlds(candidate, self._val_worlds)

    def _clamp(self, c: dict[str, Any]) -> dict[str, Any]:
        return {
            "use_unigram": int(bool(c["use_unigram"])),
            "use_bigram": int(bool(c["use_bigram"])),
            "use_last_k": max(0, min(4, int(round(c["use_last_k"])))),
            "use_parity": int(bool(c["use_parity"])),
            "alpha": max(0.05, min(10.0, float(c["alpha"]))),
            "temp": max(0.25, min(4.0, float(c["temp"]))),
            "eps_mix": max(0.01, min(0.49, float(c["eps_mix"]))),
            "nb_weight": max(0.0, min(1.0, float(c["nb_weight"]))),
        }

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if op_id == "op_0":
            for k, sd in (("alpha", 0.5), ("temp", 0.3), ("eps_mix", 0.06), ("nb_weight", 0.15)):
                if rng.random() < 0.5:
                    c[k] = float(c[k]) + rng.gauss(0.0, sd)
        elif op_id == "op_1":
            bit = rng.choice(["use_unigram", "use_bigram", "use_parity"])
            c[bit] = 1 - int(bool(c[bit]))
        elif op_id == "op_2":
            c["use_last_k"] = rng.randint(0, 4)
            c["alpha"] = float(c["alpha"]) * math.exp(rng.gauss(0.0, 0.6))
            c["temp"] = float(c["temp"]) + rng.gauss(0.0, 0.5)
        elif op_id == "op_3":
            c["use_bigram"] = 0
            c["use_last_k"] = max(0, int(c["use_last_k"]) - 1)
            c["eps_mix"] = max(0.02, float(c["eps_mix"]) - 0.05)
        else:
            c = {
                "use_unigram": rng.randint(0, 1),
                "use_bigram": rng.randint(0, 1),
                "use_last_k": rng.randint(0, 4),
                "use_parity": rng.randint(0, 1),
                "alpha": rng.uniform(0.1, 6.0),
                "temp": rng.uniform(0.4, 3.0),
                "eps_mix": rng.uniform(0.02, 0.35),
                "nb_weight": rng.uniform(0.1, 1.0),
            }
        return self._clamp(c)

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        a = rng.uniform(0.25, 0.75)
        child: dict[str, Any] = {}
        for k in ("alpha", "temp", "eps_mix", "nb_weight"):
            child[k] = a * float(cand_a[k]) + (1.0 - a) * float(cand_b[k])
        for k in ("use_unigram", "use_bigram", "use_last_k", "use_parity"):
            child[k] = cand_a[k] if rng.random() < 0.5 else cand_b[k]
        return self._clamp(child)


# ==============================================================================
# G-M2-4 Direct Interoperability: M3 Partner Policy & Falsification Search
# ==============================================================================

class M3PartnerSearchAdapter(SearchDomainAdapter):
    """Minimal 0-API M3 partner policy optimization (preference + hard/soft falsification)."""

    def __init__(self, *, seed: int = 7, n_train_profiles: int = 12, n_val_profiles: int = 12) -> None:
        rng = random.Random(seed)
        self._dim = 6
        self._train_profiles = self._make_profiles(rng, n_train_profiles, "M3TR")
        self._val_profiles = self._make_profiles(rng, n_val_profiles, "M3VA")

    def _make_profiles(self, rng: random.Random, n: int, prefix: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(n):
            target_w = [rng.uniform(-1.0, 1.0) for _ in range(self._dim)]
            hard_thr = rng.uniform(0.55, 0.85)
            out.append({"id": f"{prefix}{i:02d}", "target_w": target_w, "hard_thr": hard_thr})
        return out

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": len(self._train_profiles),
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        return {
            "weights": [0.0] * self._dim,
            "hard_margin": 0.1,
            "soft_decay": 0.1,
            "l2_pen": 0.0,
        }

    def _eval_profiles(self, cand: dict[str, Any], profiles: list[dict[str, Any]]) -> dict[str, Any]:
        w = [float(v) for v in cand["weights"]]
        hm = float(cand["hard_margin"])
        sd = float(cand["soft_decay"])
        l2 = float(cand["l2_pen"])
        per_task: dict[str, float] = {}
        for p in profiles:
            tw = p["target_w"]
            # Simulate 1-step online partner update + hard constraint check
            adapted = [(1.0 - sd) * wi + sd * ti / (1.0 + l2) for wi, ti in zip(w, tw)]
            mse = sum((ai - ti) ** 2 for ai, ti in zip(adapted, tw)) / float(self._dim)
            align = max(0.0, 100.0 * (1.0 - mse))
            hard_ok = 100.0 if hm >= p["hard_thr"] - 0.15 else max(0.0, 100.0 * (hm / p["hard_thr"]))
            over_cautious = max(0.0, (hm - 0.90) * 60.0)
            per_task[p["id"]] = max(0.0, 0.65 * align + 0.35 * hard_ok - over_cautious)
        mean_sc = sum(per_task.values()) / float(max(1, len(per_task)))
        comp = sum(1 for v in w if abs(v) > 0.05)
        return {
            "score": mean_sc,
            "mean_score": mean_sc,
            "per_task_scores": per_task,
            "complexity": comp,
            "crash_count": 0,
            "timeout_count": 0,
        }

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_profiles(candidate, self._train_profiles)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._eval_profiles(candidate, self._val_profiles)

    def _clamp(self, c: dict[str, Any]) -> dict[str, Any]:
        return {
            "weights": [max(-1.5, min(1.5, float(v))) for v in c["weights"]],
            "hard_margin": max(0.05, min(1.2, float(c["hard_margin"]))),
            "soft_decay": max(0.05, min(0.95, float(c["soft_decay"]))),
            "l2_pen": max(0.0, min(2.0, float(c["l2_pen"]))),
        }

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        c = {"weights": list(candidate["weights"]), "hard_margin": candidate["hard_margin"], "soft_decay": candidate["soft_decay"], "l2_pen": candidate["l2_pen"]}
        if op_id == "op_0":
            idx = rng.randrange(self._dim)
            c["weights"][idx] += rng.gauss(0.0, 0.25)
            c["hard_margin"] += rng.gauss(0.0, 0.08)
        elif op_id == "op_1":
            c["soft_decay"] += rng.gauss(0.0, 0.2)
            c["l2_pen"] += rng.gauss(0.0, 0.25)
        elif op_id == "op_2":
            c["weights"] = [v + rng.gauss(0.0, 0.35) for v in c["weights"]]
            c["hard_margin"] += rng.gauss(0.0, 0.15)
        elif op_id == "op_3":
            c["weights"] = [0.8 * v for v in c["weights"]]
            c["l2_pen"] = max(0.0, float(c["l2_pen"]) - 0.1)
        else:
            c = {
                "weights": [rng.uniform(-1.0, 1.0) for _ in range(self._dim)],
                "hard_margin": rng.uniform(0.3, 1.0),
                "soft_decay": rng.uniform(0.1, 0.9),
                "l2_pen": rng.uniform(0.0, 1.0),
            }
        return self._clamp(c)

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        a = rng.uniform(0.25, 0.75)
        return self._clamp(
            {
                "weights": [a * x + (1.0 - a) * y for x, y in zip(cand_a["weights"], cand_b["weights"])],
                "hard_margin": a * float(cand_a["hard_margin"]) + (1.0 - a) * float(cand_b["hard_margin"]),
                "soft_decay": a * float(cand_a["soft_decay"]) + (1.0 - a) * float(cand_b["soft_decay"]),
                "l2_pen": a * float(cand_a["l2_pen"]) + (1.0 - a) * float(cand_b["l2_pen"]),
            }
        )
