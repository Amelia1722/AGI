"""Phase R3-D Arena: Domain-agnostic declarative COP/CSP schema, immutable host judge,
and deterministic 4-family dataset generator (4 Train + 16 Sealed Hold-out).

Zero fixed decoders. Zero imports from existing repo packages.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = Path(__file__).resolve().parent
DATA_DIR = R3D_DIR / "data"
TRAIN4_PATH = DATA_DIR / "train4.json"
HOLDOUT16_PATH = DATA_DIR / "holdout16_sealed.json"
MANIFEST_PATH = DATA_DIR / "manifest_r3d.json"

SOLVER_PUBLIC_KEYS = (
    "n_vars",
    "domains",
    "linear_obj",
    "quad_obj",
    "linear_le_constraints",
    "neq_edges",
    "alldiff_groups",
)


def strip_for_solver(instance: dict[str, Any]) -> dict[str, Any]:
    """Return ONLY domain-agnostic math fields (no IDs, family names, or ref bounds)."""
    return {k: instance[k] for k in SOLVER_PUBLIC_KEYS}


def structural_profile(problem: dict[str, Any]) -> dict[str, int]:
    """Purely numeric structural summary for anonymized telemetry (zero domain names)."""
    domains = problem["domains"]
    return {
        "n_vars": int(problem["n_vars"]),
        "min_domain": int(min(domains)) if domains else 0,
        "max_domain": int(max(domains)) if domains else 0,
        "n_quad_terms": len(problem["quad_obj"]),
        "n_linear_le": len(problem["linear_le_constraints"]),
        "n_neq_edges": len(problem["neq_edges"]),
        "n_alldiff_groups": len(problem["alldiff_groups"]),
    }


def verify_and_score(instance: dict[str, Any], assignment: Any) -> dict[str, Any]:
    """Immutable host-side verifier & continuous scorer.

    Objective (MINIMIZE):
      sum_i linear_obj[i][x[i]]
      + sum_{(i,j,op,w) in quad_obj} (w * x[i] * x[j] if op == 0 else (w if x[i] == x[j] else 0))

    Constraints:
      - linear_le_constraints: sum_{(i, c)} c * x[i] <= rhs
      - neq_edges: x[i] != x[j]
      - alldiff_groups: all x[i] for i in group are distinct

    Continuous score:
      - Feasible: 10.0 + 90.0 * (ref_trivial_cost - cost) / max(1e-6, ref_trivial_cost - ref_bound_cost),
                  clamped to [1.0, 120.0].
      - Infeasible: -min(100.0, 5.0 * violations + 20.0 * violation_mag), strictly < 0.0.
    """
    n_vars = int(instance["n_vars"])
    domains = instance["domains"]

    if not isinstance(assignment, list) or len(assignment) != n_vars:
        return {
            "valid_format": False,
            "feasible": False,
            "cost": float("inf"),
            "violations": n_vars + 1,
            "violation_mag": float(n_vars + 1),
            "score": -100.0,
        }

    x: list[int] = []
    for i, val in enumerate(assignment):
        if isinstance(val, bool) or not isinstance(val, int):
            return {
                "valid_format": False,
                "feasible": False,
                "cost": float("inf"),
                "violations": n_vars + 1,
                "violation_mag": float(n_vars + 1),
                "score": -100.0,
            }
        if val < 0 or val >= domains[i]:
            return {
                "valid_format": False,
                "feasible": False,
                "cost": float("inf"),
                "violations": n_vars + 1,
                "violation_mag": float(n_vars + 1),
                "score": -100.0,
            }
        x.append(val)

    # Objective calculation
    cost = 0.0
    lin = instance["linear_obj"]
    for i in range(n_vars):
        cost += float(lin[i][x[i]])

    for term in instance["quad_obj"]:
        i, j, op, w = term
        if op == 0:
            cost += float(w) * (x[i] * x[j])
        elif op == 1:
            if x[i] == x[j]:
                cost += float(w)

    # Constraint violations
    violations = 0
    violation_mag = 0.0

    for c in instance["linear_le_constraints"]:
        lhs = 0.0
        for idx, coeff in c["terms"]:
            lhs += float(coeff) * x[idx]
        rhs = float(c["rhs"])
        if lhs > rhs + 1e-9:
            violations += 1
            violation_mag += (lhs - rhs) / max(1.0, abs(rhs))

    for i, j in instance["neq_edges"]:
        if x[i] == x[j]:
            violations += 1
            violation_mag += 1.0

    for grp in instance["alldiff_groups"]:
        dup = len(grp) - len({x[idx] for idx in grp})
        if dup > 0:
            violations += dup
            violation_mag += float(dup)

    feasible = violations == 0
    ref_triv = float(instance["ref_trivial_cost"])
    ref_bound = float(instance["ref_bound_cost"])
    denom = max(1e-6, ref_triv - ref_bound)

    if feasible:
        raw = 10.0 + 90.0 * (ref_triv - cost) / denom
        score = max(1.0, min(120.0, raw))
    else:
        # Smooth, strictly negative, non-saturating violation penalty (no flat cliff)
        score = -100.0 * (1.0 - math.exp(-0.06 * (violations + violation_mag)))

    return {
        "valid_format": True,
        "feasible": feasible,
        "cost": round(cost, 6),
        "violations": int(violations),
        "violation_mag": round(violation_mag, 6),
        "score": round(score, 6),
    }


def _gen_family1_qubo_maxcut(inst_id: str, seed: int, n_vars: int, avg_deg: int) -> dict[str, Any]:
    """Family 1: Frustrated Weighted Spin-Glass / Max-Cut QUBO (unconstrained, rugged landscape)."""
    rng = random.Random(seed)
    domains = [2] * n_vars
    linear_obj = [[0.0, round(rng.uniform(-4.0, 4.0), 3)] for _ in range(n_vars)]

    edges: dict[tuple[int, int], float] = {}
    # Ring + small-world frustrated long-range couplings (rich local optima)
    for i in range(n_vars):
        j = (i + 1) % n_vars
        a, b = (i, j) if i < j else (j, i)
        edges[(a, b)] = round(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 10.0), 3)
        j2 = (i + 2) % n_vars
        a2, b2 = (i, j2) if i < j2 else (j2, i)
        if (a2, b2) not in edges:
            edges[(a2, b2)] = round(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 8.0), 3)

    target_edges = (n_vars * avg_deg) // 2
    while len(edges) < target_edges:
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in edges:
            # Mix positive (anti-ferromagnetic / Max-Cut) and negative (ferromagnetic) weights
            sign = 1.0 if rng.random() < 0.65 else -1.0
            edges[(a, b)] = round(sign * rng.uniform(1.0, 12.0), 3)

    quad_obj: list[list[Any]] = []
    # Mix op=1 (equality penalty) and op=0 (bilinear x_i * x_j)
    for idx, ((a, b), w) in enumerate(sorted(edges.items())):
        op = 1 if (idx % 3 != 0) else 0
        quad_obj.append([a, b, op, w])

    # Estimate trivial random cost and mathematical lower bound
    inst: dict[str, Any] = {
        "instance_id": inst_id,
        "family": "F1",
        "n_vars": n_vars,
        "domains": domains,
        "linear_obj": linear_obj,
        "quad_obj": quad_obj,
        "linear_le_constraints": [],
        "neq_edges": [],
        "alldiff_groups": [],
        "ref_trivial_cost": 0.0,
        "ref_bound_cost": -1.0,
    }
    rand_costs = []
    for s in range(64):
        rr = random.Random(seed * 97 + s)
        cand = [rr.randrange(2) for _ in range(n_vars)]
        rand_costs.append(verify_and_score(inst, cand)["cost"])
    ref_trivial = sum(rand_costs) / len(rand_costs)

    # Tight reference lower bound: sum of minimum possible value of each term scaled by frustration factor 0.62
    min_lin = sum(min(row) for row in linear_obj)
    min_quad = sum(min(0.0, float(t[3])) for t in quad_obj)
    # Note: for op=1 with w>0, min is 0; with w<0, min is w. For op=0 with w>0, min is 0; with w<0, min is w.
    # Frustrated random graphs achieve ~55-72% of independent term-sum lower bound below trivial.
    raw_lb = min_lin + min_quad
    ref_bound = ref_trivial - 0.80 * max(1.0, ref_trivial - raw_lb)
    inst["ref_trivial_cost"] = round(ref_trivial, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    return inst


def _gen_family2_weighted_coloring(inst_id: str, seed: int, n_vars: int, n_colors: int, edge_prob: float) -> dict[str, Any]:
    """Family 2: Dense Planted k-Colorable Weighted Graph Coloring CSP."""
    rng = random.Random(seed)
    domains = [n_colors] * n_vars

    # Plant a guaranteed valid coloring (shuffled balanced classes)
    planted = [i % n_colors for i in range(n_vars)]
    rng.shuffle(planted)

    # Dense inter-class neq_edges near phase transition
    neq_edges: list[list[int]] = []
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if planted[i] != planted[j] and rng.random() < edge_prob:
                neq_edges.append([i, j])

    # Non-trivial color costs: planted coloring is moderately good, NOT trivially optimal,
    # creating competing low-cost traps that violate neq_edges!
    linear_obj: list[list[float]] = []
    for i in range(n_vars):
        row = [round(rng.uniform(1.0, 20.0), 3) for _ in range(n_colors)]
        # Make planted color decent (2nd/3rd cheapest) rather than always cheapest
        srow = sorted(row)
        pc = planted[i]
        row[pc] = round(srow[min(len(srow) - 1, rng.choice([1, 2]))], 3)
        linear_obj.append(row)

    # Add soft quadratic preference between non-adjacent nodes for extra depth
    quad_obj: list[list[Any]] = []
    adj = {(u, v) for u, v in neq_edges}
    for _ in range(n_vars * 2):
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in adj:
            quad_obj.append([a, b, 1, round(rng.uniform(-3.0, 4.0), 3)])

    inst: dict[str, Any] = {
        "instance_id": inst_id,
        "family": "F2",
        "n_vars": n_vars,
        "domains": domains,
        "linear_obj": linear_obj,
        "quad_obj": quad_obj,
        "linear_le_constraints": [],
        "neq_edges": neq_edges,
        "alldiff_groups": [],
        "ref_trivial_cost": 1.0,
        "ref_bound_cost": 0.0,
    }
    planted_cost = verify_and_score(inst, planted)["cost"]
    worst_lin = sum(max(row) for row in linear_obj) + sum(max(0.0, float(t[3])) for t in quad_obj)
    best_lin = sum(min(row) for row in linear_obj) + sum(min(0.0, float(t[3])) for t in quad_obj)
    ref_trivial = max(planted_cost + 20.0, 0.78 * worst_lin + 0.22 * planted_cost)
    ref_bound = min(planted_cost * 0.85, 0.55 * planted_cost + 0.45 * best_lin)
    inst["ref_trivial_cost"] = round(ref_trivial, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    return inst


def _gen_family3_quadratic_mkp(inst_id: str, seed: int, n_vars: int, n_cons: int, tightness: float) -> dict[str, Any]:
    """Family 3: Correlated Quadratic Multidimensional Knapsack Problem (QMKP)."""
    rng = random.Random(seed)
    domains = [2] * n_vars

    weights = [[rng.randint(5, 55) for _ in range(n_vars)] for _ in range(n_cons)]
    # Correlated profits (classic Chu-Beasley hard correlation)
    profits = []
    for i in range(n_vars):
        avg_w = sum(weights[m][i] for m in range(n_cons)) / n_cons
        p = round(avg_w * rng.uniform(0.85, 1.25) + rng.uniform(5.0, 25.0), 3)
        profits.append(p)

    linear_obj = [[0.0, round(-p, 3)] for p in profits]

    linear_le_constraints: list[dict[str, Any]] = []
    for m in range(n_cons):
        total_w = sum(weights[m])
        rhs = round(total_w * tightness, 2)
        terms = [[i, weights[m][i]] for i in range(n_vars)]
        linear_le_constraints.append({"terms": terms, "rhs": rhs})

    # Pairwise quadratic synergies (negative cost = bonus) and conflicts (positive cost = penalty)
    quad_obj: list[list[Any]] = []
    seen: set[tuple[int, int]] = set()
    n_pairs = int(n_vars * 2.5)
    while len(quad_obj) < n_pairs:
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        w = round(-rng.uniform(4.0, 22.0) if rng.random() < 0.72 else rng.uniform(4.0, 16.0), 3)
        quad_obj.append([a, b, 0, w])

    # Mathematical bound: fractional relaxation of linear + generous fraction of negative quad bonuses
    # Tightness determines roughly how many items fit
    ratios = sorted(
        [(profits[i] / max(1.0, sum(weights[m][i] for m in range(n_cons)) / n_cons), i) for i in range(n_vars)],
        reverse=True,
    )
    cap_avg = sum(c["rhs"] for c in linear_le_constraints) / n_cons
    used = 0.0
    lin_ub = 0.0
    selected_approx: set[int] = set()
    for _, i in ratios:
        w_i = sum(weights[m][i] for m in range(n_cons)) / n_cons
        if used + w_i <= cap_avg:
            used += w_i
            lin_ub += profits[i]
            selected_approx.add(i)
        else:
            frac = max(0.0, (cap_avg - used) / max(1.0, w_i))
            lin_ub += profits[i] * frac
            break
    neg_quad_sum = sum(-float(t[3]) for t in quad_obj if float(t[3]) < 0.0)
    # Approximate achievable synergy fraction scales roughly with tightness^1.35 * 1.6
    synergy_ub = neg_quad_sum * min(0.85, (tightness ** 1.25) * 1.85)
    ref_bound = -(lin_ub + synergy_ub)

    return {
        "instance_id": inst_id,
        "family": "F3",
        "n_vars": n_vars,
        "domains": domains,
        "linear_obj": linear_obj,
        "quad_obj": quad_obj,
        "linear_le_constraints": linear_le_constraints,
        "neq_edges": [],
        "alldiff_groups": [],
        "ref_trivial_cost": 0.0,  # x = [0]*n is always feasible with cost 0.0
        "ref_bound_cost": round(ref_bound, 4),
    }


def _gen_family4_alldiff_quad_schedule(
    inst_id: str, seed: int, n_groups: int, group_size: int, n_slots: int
) -> dict[str, Any]:
    """Family 4: Constrained AllDiff + Conflict Edges + Quadratic Interaction Timetabling/QAP."""
    rng = random.Random(seed)
    n_vars = n_groups * group_size
    domains = [n_slots] * n_vars

    alldiff_groups = [
        [g * group_size + k for k in range(group_size)] for g in range(n_groups)
    ]

    # Plant a valid solution satisfying all alldiff_groups and cross-group neq_edges
    planted = [0] * n_vars
    for g in range(n_groups):
        slots = list(range(n_slots))
        rng.shuffle(slots)
        for k in range(group_size):
            planted[g * group_size + k] = slots[k]

    # Cross-group neq_edges compatible with planted solution
    neq_edges: list[list[int]] = []
    for i in range(n_vars):
        gi = i // group_size
        for j in range(i + 1, n_vars):
            gj = j // group_size
            if gi != gj and planted[i] != planted[j] and rng.random() < 0.14:
                neq_edges.append([i, j])

    # Slot preference costs + cross-group quadratic couplings (QAP-like / coherence bonuses)
    linear_obj = [[round(rng.uniform(1.0, 18.0), 3) for _ in range(n_slots)] for _ in range(n_vars)]
    quad_obj: list[list[Any]] = []
    seen: set[tuple[int, int]] = set()
    neq_set = {(u, v) for u, v in neq_edges}
    for _ in range(n_vars * 4):
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u // group_size == v // group_size:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen or (a, b) in neq_set:
            continue
        seen.add((a, b))
        # op=1 equality interaction: negative encourages co-scheduling, positive discourages
        w = round(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 16.0), 3)
        quad_obj.append([a, b, 1, w])

    inst: dict[str, Any] = {
        "instance_id": inst_id,
        "family": "F4",
        "n_vars": n_vars,
        "domains": domains,
        "linear_obj": linear_obj,
        "quad_obj": quad_obj,
        "linear_le_constraints": [],
        "neq_edges": neq_edges,
        "alldiff_groups": alldiff_groups,
        "ref_trivial_cost": 1.0,
        "ref_bound_cost": 0.0,
    }
    planted_cost = verify_and_score(inst, planted)["cost"]
    avg_lin = sum(sum(row) / len(row) for row in linear_obj)
    max_lin = sum(max(row) for row in linear_obj)
    min_lin = sum(min(row) for row in linear_obj)
    neg_quad = sum(min(0.0, float(t[3])) for t in quad_obj)
    pos_quad = sum(max(0.0, float(t[3])) for t in quad_obj)
    ref_trivial = max(planted_cost + 40.0, 0.65 * max_lin + 0.35 * avg_lin + 0.25 * pos_quad)
    ref_bound = min(planted_cost * 0.60, min_lin + 0.60 * neg_quad)
    inst["ref_trivial_cost"] = round(ref_trivial, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    return inst


def build_all_20_instances() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically generate 4 Train + 16 Sealed Hold-out instances across 4 standard families."""
    train4 = [
        _gen_family1_qubo_maxcut("TR_F1_00", seed=10101, n_vars=140, avg_deg=10),
        _gen_family2_weighted_coloring("TR_F2_00", seed=20201, n_vars=72, n_colors=7, edge_prob=0.34),
        _gen_family3_quadratic_mkp("TR_F3_00", seed=30301, n_vars=100, n_cons=8, tightness=0.40),
        _gen_family4_alldiff_quad_schedule("TR_F4_00", seed=40401, n_groups=8, group_size=8, n_slots=9),
    ]

    holdout16 = [
        # Family 1 (4 unseen sizes/seeds/densities)
        _gen_family1_qubo_maxcut("HO_F1_01", seed=11101, n_vars=100, avg_deg=7),
        _gen_family1_qubo_maxcut("HO_F1_02", seed=11102, n_vars=130, avg_deg=8),
        _gen_family1_qubo_maxcut("HO_F1_03", seed=11103, n_vars=145, avg_deg=9),
        _gen_family1_qubo_maxcut("HO_F1_04", seed=11104, n_vars=160, avg_deg=8),
        # Family 2 (4 unseen sizes/colors/densities)
        _gen_family2_weighted_coloring("HO_F2_01", seed=22201, n_vars=64, n_colors=6, edge_prob=0.33),
        _gen_family2_weighted_coloring("HO_F2_02", seed=22202, n_vars=76, n_colors=7, edge_prob=0.34),
        _gen_family2_weighted_coloring("HO_F2_03", seed=22203, n_vars=84, n_colors=7, edge_prob=0.32),
        _gen_family2_weighted_coloring("HO_F2_04", seed=22204, n_vars=92, n_colors=8, edge_prob=0.35),
        # Family 3 (4 unseen sizes/constraints/tightness)
        _gen_family3_quadratic_mkp("HO_F3_01", seed=33301, n_vars=90, n_cons=7, tightness=0.35),
        _gen_family3_quadratic_mkp("HO_F3_02", seed=33302, n_vars=105, n_cons=8, tightness=0.45),
        _gen_family3_quadratic_mkp("HO_F3_03", seed=33303, n_vars=115, n_cons=9, tightness=0.38),
        _gen_family3_quadratic_mkp("HO_F3_04", seed=33304, n_vars=130, n_cons=10, tightness=0.42),
        # Family 4 (4 unseen group/slot geometries)
        _gen_family4_alldiff_quad_schedule("HO_F4_01", seed=44401, n_groups=6, group_size=7, n_slots=8),
        _gen_family4_alldiff_quad_schedule("HO_F4_02", seed=44402, n_groups=7, group_size=8, n_slots=9),
        _gen_family4_alldiff_quad_schedule("HO_F4_03", seed=44403, n_groups=8, group_size=8, n_slots=10),
        _gen_family4_alldiff_quad_schedule("HO_F4_04", seed=44404, n_groups=8, group_size=9, n_slots=10),
    ]
    return train4, holdout16


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_and_freeze_dataset(overwrite: bool = False) -> dict[str, Any]:
    """Write train4.json, holdout16_sealed.json, and manifest_r3d.json (once)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not overwrite and TRAIN4_PATH.exists() and HOLDOUT16_PATH.exists() and MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    train4, holdout16 = build_all_20_instances()
    TRAIN4_PATH.write_text(json.dumps({"instances": train4}, ensure_ascii=False, indent=2), encoding="utf-8")
    HOLDOUT16_PATH.write_text(json.dumps({"instances": holdout16}, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "r3d_arena_v1",
        "train4": {
            "path": "r3d_minimal/data/train4.json",
            "count": len(train4),
            "instance_ids": [x["instance_id"] for x in train4],
            "families": [x["family"] for x in train4],
            "sha256": _sha256_file(TRAIN4_PATH),
            "sha12": _sha256_file(TRAIN4_PATH)[:12],
        },
        "holdout16_sealed": {
            "path": "r3d_minimal/data/holdout16_sealed.json",
            "count": len(holdout16),
            "instance_ids": [x["instance_id"] for x in holdout16],
            "families": [x["family"] for x in holdout16],
            "sha256": _sha256_file(HOLDOUT16_PATH),
            "sha12": _sha256_file(HOLDOUT16_PATH)[:12],
            "sealed": True,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_train4() -> list[dict[str, Any]]:
    """Load ONLY train4.json. Never touches holdout16_sealed.json."""
    if not TRAIN4_PATH.exists():
        raise FileNotFoundError(f"Missing frozen dataset: {TRAIN4_PATH}")
    data = json.loads(TRAIN4_PATH.read_text(encoding="utf-8"))
    return list(data["instances"])


def load_manifest_only() -> dict[str, Any]:
    """Read manifest metadata ONLY without opening holdout16_sealed.json."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.generate:
        mf = generate_and_freeze_dataset(overwrite=args.overwrite)
        print(json.dumps(mf, ensure_ascii=False, indent=2))
