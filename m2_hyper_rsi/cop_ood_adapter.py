"""Cleanroom OOD Combinatorial Optimization (COP/CSP) SearchDomainAdapter for Phase M2-v2.

Pure standard-library adapter reading existing immutable COP/CSP instances
(r3d_minimal/data/train4.json & holdout16_sealed.json) with SHA-256 verification
and sealed-eval lock. Implements the exact same host scoring formula as r3d_arena
with zero imports from r3d_minimal/.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from m2_hyper_rsi.meta_search_abi import SearchDomainAdapter

DEFAULT_COP_MANIFEST = Path("r3d_minimal/data/manifest_r3d.json")
DEFAULT_COP_TRAIN4 = Path("r3d_minimal/data/train4.json")
DEFAULT_COP_HOLDOUT16 = Path("r3d_minimal/data/holdout16_sealed.json")


def score_cop_assignment(instance: dict[str, Any], x: list[int]) -> dict[str, Any]:
    """Exact immutable continuous COP/CSP scoring function."""
    n_vars = int(instance["n_vars"])
    domains = instance["domains"]
    lin = instance["linear_obj"]

    cost = 0.0
    var_cost = [0.0] * n_vars
    for i in range(n_vars):
        c_i = float(lin[i][x[i]])
        cost += c_i
        var_cost[i] += c_i

    for term in instance["quad_obj"]:
        i, j, op, w = term
        val = 0.0
        if op == 0:
            val = float(w) * (x[i] * x[j])
        elif op == 1 and x[i] == x[j]:
            val = float(w)
        if val != 0.0:
            cost += val
            var_cost[i] += 0.5 * val
            var_cost[j] += 0.5 * val

    violations = 0
    violation_mag = 0.0
    var_viol = [0.0] * n_vars

    for c in instance["linear_le_constraints"]:
        lhs = sum(float(coeff) * x[idx] for idx, coeff in c["terms"])
        rhs = float(c["rhs"])
        if lhs > rhs + 1e-9:
            violations += 1
            mag = (lhs - rhs) / max(1.0, abs(rhs))
            violation_mag += mag
            for idx, coeff in c["terms"]:
                if coeff * x[idx] > 0:
                    var_viol[idx] += mag

    for i, j in instance["neq_edges"]:
        if x[i] == x[j]:
            violations += 1
            violation_mag += 1.0
            var_viol[i] += 1.0
            var_viol[j] += 1.0

    for grp in instance["alldiff_groups"]:
        counts: dict[int, int] = {}
        for idx in grp:
            counts[x[idx]] = counts.get(x[idx], 0) + 1
        dup = len(grp) - len(counts)
        if dup > 0:
            violations += dup
            violation_mag += float(dup)
            for idx in grp:
                if counts[x[idx]] > 1:
                    var_viol[idx] += 1.0

    feasible = violations == 0
    ref_triv = float(instance["ref_trivial_cost"])
    ref_bound = float(instance["ref_bound_cost"])
    denom = max(1e-6, ref_triv - ref_bound)

    if feasible:
        raw = 10.0 + 90.0 * (ref_triv - cost) / denom
        score = max(1.0, min(120.0, raw))
    else:
        score = -100.0 * (1.0 - math.exp(-0.06 * (violations + violation_mag)))

    # 4 anonymous variable-partition sub-scores for multi-criteria stepping stones
    n_blk = 4
    blk_size = max(1, (n_vars + n_blk - 1) // n_blk)
    per_task: dict[str, float] = {}
    for b in range(n_blk):
        lo = b * blk_size
        hi = min(n_vars, lo + blk_size)
        if lo >= hi:
            per_task[f"blk_{b}"] = score
            continue
        b_viol = sum(var_viol[lo:hi])
        b_cost = sum(var_cost[lo:hi])
        if b_viol > 1e-9:
            per_task[f"blk_{b}"] = -100.0 * (1.0 - math.exp(-0.15 * b_viol))
        else:
            # Normalized negated block cost scaled smoothly by global denom
            per_task[f"blk_{b}"] = max(-100.0, min(120.0, 50.0 - 90.0 * b_cost / denom))

    return {
        "score": float(score),
        "mean_score": float(score),
        "per_task_scores": per_task,
        "feasible": feasible,
        "violations": int(violations),
        "cost": float(cost),
        "complexity": sum(1 for v in x if v != 0),
        "crash_count": 0,
        "timeout_count": 0,
    }


def load_cop_instances(
    split: str = "train4",
    *,
    allow_sealed_eval: bool = False,
    manifest_path: str | Path = DEFAULT_COP_MANIFEST,
) -> tuple[list[dict[str, Any]], str]:
    """Load read-only COP/CSP instances with fail-closed SHA-256 verification against manifest_r3d.json."""
    if split == "train4":
        path = DEFAULT_COP_TRAIN4
        manifest_key = "train4"
    elif split == "holdout16":
        if not allow_sealed_eval:
            raise PermissionError(
                "Refusing to open holdout16_sealed.json without allow_sealed_eval=True"
            )
        path = DEFAULT_COP_HOLDOUT16
        manifest_key = "holdout16_sealed"
    else:
        raise ValueError(f"Unknown COP split: {split!r}")

    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Fail-closed: missing required manifest at {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest_key not in manifest:
        raise ValueError(f"Fail-closed: missing manifest key {manifest_key!r} in {mpath}")
    entry = manifest[manifest_key]
    expected = entry.get("sha256") if isinstance(entry, dict) else None
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"Fail-closed: missing sha256 for {manifest_key!r} in {mpath}")

    raw_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual_sha} != {expected}")

    data = json.loads(raw_bytes.decode("utf-8"))
    return list(data["instances"]), actual_sha


class COPInstanceSearchAdapter(SearchDomainAdapter):
    """0-API SearchDomainAdapter for a single 100-variable NP-hard COP/CSP instance."""

    def __init__(self, instance: dict[str, Any]) -> None:
        self._inst = instance
        self._n_vars = int(instance["n_vars"])
        self._domains = [int(d) for d in instance["domains"]]
        self._extra_evals = 0

    def consume_extra_eval_cost(self) -> int:
        val = self._extra_evals
        self._extra_evals = 0
        return val

    def domain_meta(self) -> dict[str, Any]:
        return {
            "n_tasks": 4,
            "operator_ids": ["op_0", "op_1", "op_2", "op_3", "op_4"],
            "supports_crossover": True,
        }

    def initial_candidate(self) -> dict[str, Any]:
        return {"x": [0] * self._n_vars}

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        x = [int(v) % self._domains[i] for i, v in enumerate(candidate["x"][: self._n_vars])]
        return score_cop_assignment(self._inst, x)

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any]:
        # Single-instance exact objective evaluation
        return self.evaluate(candidate)

    def _swap_or_pair_move(self, x: list[int], rng: random.Random) -> list[int]:
        """Strictly 0-extra-eval structural 2-variable swap or paired value flip."""
        cand = list(x)
        if self._n_vars < 2:
            return cand
        i, j = rng.sample(range(self._n_vars), k=2)
        di, dj = self._domains[i], self._domains[j]
        if cand[i] != cand[j] and cand[j] < di and cand[i] < dj and rng.random() < 0.6:
            cand[i], cand[j] = cand[j], cand[i]
        else:
            for idx, dom in ((i, di), (j, dj)):
                if dom > 1:
                    cur = cand[idx]
                    nxt = rng.randrange(dom - 1)
                    if nxt >= cur:
                        nxt += 1
                    cand[idx] = nxt
        return cand

    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        x = list(candidate["x"])
        if op_id == "op_0":
            # Random 1-var flip (strictly 0 extra objective evals)
            idx = rng.randrange(self._n_vars)
            dom = self._domains[idx]
            if dom > 1:
                cur = x[idx]
                nxt = rng.randrange(dom - 1)
                if nxt >= cur:
                    nxt += 1
                x[idx] = nxt
        elif op_id == "op_1":
            # Strictly 0-extra-eval 2-var swap / paired flip (fair 1-eval/step cost)
            x = self._swap_or_pair_move(x, rng)
        elif op_id == "op_2":
            # Medium 3-var simultaneous flip
            for idx in rng.sample(range(self._n_vars), k=min(3, self._n_vars)):
                x[idx] = rng.randrange(self._domains[idx])
        elif op_id == "op_3":
            # Contiguous block LNS perturbation (~10 vars)
            blk = min(10, self._n_vars)
            start = rng.randrange(max(1, self._n_vars - blk + 1))
            for idx in range(start, start + blk):
                x[idx] = rng.randrange(self._domains[idx])
        else:
            # op_4: Broad 25% variable restart
            k = max(1, self._n_vars // 4)
            for idx in rng.sample(range(self._n_vars), k=k):
                x[idx] = rng.randrange(self._domains[idx])
        return {"x": x}

    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        xa, xb = cand_a["x"], cand_b["x"]
        if rng.random() < 0.5:
            # 2-point block crossover
            p1, p2 = sorted(rng.sample(range(self._n_vars), k=2))
            child = xa[:p1] + xb[p1:p2] + xa[p2:]
        else:
            # Uniform crossover
            child = [xa[i] if rng.random() < 0.5 else xb[i] for i in range(self._n_vars)]
        return {"x": child}
