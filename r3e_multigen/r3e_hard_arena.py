"""Phase R3-E Large-Scale Hard 4-Family Arena (4 Train Hard + 16 Sealed Hold-out Hard).

Reuses immutable declarative COP/CSP schema & host verifier `verify_and_score` from
`r3d_minimal/r3d_arena.py` (read-only import; zero edits to r3d_minimal).
Zero fixed decoders.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_arena import strip_for_solver, structural_profile, verify_and_score  # noqa: E402

R3E_DIR = Path(__file__).resolve().parent
DATA_DIR = R3E_DIR / "data"
TRAIN4_HARD_PATH = DATA_DIR / "train4_hard.json"
HOLDOUT16_HARD_PATH = DATA_DIR / "holdout16_hard_sealed.json"
MANIFEST_R3E_PATH = DATA_DIR / "manifest_r3e.json"


def _gen_hard_f1_qubo(inst_id: str, seed: int, n_vars: int, avg_deg: int) -> dict[str, Any]:
    """Hard F1: Large-scale dense frustrated spin-glass / QUBO (n=260..360, high degree)."""
    rng = random.Random(seed)
    domains = [2] * n_vars
    linear_obj = [[0.0, round(rng.uniform(-5.0, 5.0), 3)] for _ in range(n_vars)]

    edges: dict[tuple[int, int], float] = {}
    for i in range(n_vars):
        for step in (1, 2, 3):
            j = (i + step) % n_vars
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in edges:
                edges[(a, b)] = round(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 12.0), 3)

    target_edges = (n_vars * avg_deg) // 2
    while len(edges) < target_edges:
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in edges:
            sign = 1.0 if rng.random() < 0.62 else -1.0
            edges[(a, b)] = round(sign * rng.uniform(1.0, 14.0), 3)

    quad_obj: list[list[Any]] = []
    for idx, ((a, b), w) in enumerate(sorted(edges.items())):
        op = 1 if (idx % 3 != 0) else 0
        quad_obj.append([a, b, op, w])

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
    for s in range(48):
        rr = random.Random(seed * 97 + s)
        cand = [rr.randrange(2) for _ in range(n_vars)]
        rand_costs.append(verify_and_score(inst, cand)["cost"])
    ref_trivial = sum(rand_costs) / len(rand_costs)
    min_lin = sum(min(row) for row in linear_obj)
    min_quad = sum(min(0.0, float(t[3])) for t in quad_obj)
    raw_lb = min_lin + min_quad
    ref_bound = ref_trivial - 0.85 * max(1.0, ref_trivial - raw_lb)
    inst["ref_trivial_cost"] = round(ref_trivial, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    return inst


def _gen_hard_f2_coloring(
    inst_id: str, seed: int, n_vars: int, n_colors: int, edge_prob: float
) -> dict[str, Any]:
    """Hard F2: Large high-density planted k-colorable weighted graph coloring (n=130..170)."""
    rng = random.Random(seed)
    domains = [n_colors] * n_vars
    planted = [i % n_colors for i in range(n_vars)]
    rng.shuffle(planted)

    neq_edges: list[list[int]] = []
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if planted[i] != planted[j] and rng.random() < edge_prob:
                neq_edges.append([i, j])

    linear_obj: list[list[float]] = []
    for i in range(n_vars):
        row = [round(rng.uniform(1.0, 25.0), 3) for _ in range(n_colors)]
        srow = sorted(row)
        row[planted[i]] = round(srow[min(len(srow) - 1, rng.choice([2, 3]))], 3)
        linear_obj.append(row)

    quad_obj: list[list[Any]] = []
    adj = {(u, v) for u, v in neq_edges}
    for _ in range(n_vars * 3):
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in adj:
            quad_obj.append([a, b, 1, round(rng.uniform(-4.0, 5.0), 3)])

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
    ref_trivial = max(planted_cost + 40.0, 0.78 * worst_lin + 0.22 * planted_cost)
    ref_bound = min(planted_cost * 0.80, 0.50 * planted_cost + 0.50 * best_lin)
    inst["ref_trivial_cost"] = round(ref_trivial, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    return inst


def _gen_hard_f3_qmkp(
    inst_id: str, seed: int, n_vars: int, n_cons: int, tightness: float
) -> dict[str, Any]:
    """Hard F3: Large tightly-correlated quadratic multidimensional knapsack (n=220..300, M=14..18)."""
    rng = random.Random(seed)
    domains = [2] * n_vars

    weights = [[rng.randint(5, 60) for _ in range(n_vars)] for _ in range(n_cons)]
    profits = []
    for i in range(n_vars):
        avg_w = sum(weights[m][i] for m in range(n_cons)) / n_cons
        p = round(avg_w * rng.uniform(0.88, 1.18) + rng.uniform(3.0, 18.0), 3)
        profits.append(p)
    linear_obj = [[0.0, round(-p, 3)] for p in profits]

    linear_le_constraints: list[dict[str, Any]] = []
    for m in range(n_cons):
        rhs = round(sum(weights[m]) * tightness, 2)
        terms = [[i, weights[m][i]] for i in range(n_vars)]
        linear_le_constraints.append({"terms": terms, "rhs": rhs})

    quad_obj: list[list[Any]] = []
    seen: set[tuple[int, int]] = set()
    n_pairs = int(n_vars * 4.0)
    while len(quad_obj) < n_pairs:
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        w = round(-rng.uniform(5.0, 28.0) if rng.random() < 0.75 else rng.uniform(5.0, 18.0), 3)
        quad_obj.append([a, b, 0, w])

    ratios = sorted(
        [(profits[i] / max(1.0, sum(weights[m][i] for m in range(n_cons)) / n_cons), i) for i in range(n_vars)],
        reverse=True,
    )
    cap_avg = sum(c["rhs"] for c in linear_le_constraints) / n_cons
    used = 0.0
    lin_ub = 0.0
    for _, i in ratios:
        w_i = sum(weights[m][i] for m in range(n_cons)) / n_cons
        if used + w_i <= cap_avg:
            used += w_i
            lin_ub += profits[i]
        else:
            lin_ub += profits[i] * max(0.0, (cap_avg - used) / max(1.0, w_i))
            break
    neg_quad_sum = sum(-float(t[3]) for t in quad_obj if float(t[3]) < 0.0)
    synergy_ub = neg_quad_sum * min(0.90, (tightness ** 1.15) * 2.1)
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
        "ref_trivial_cost": 0.0,
        "ref_bound_cost": round(ref_bound, 4),
    }


def _gen_hard_f4_alldiff_quad(
    inst_id: str, seed: int, n_groups: int, group_size: int, n_slots: int, neq_prob: float
) -> dict[str, Any]:
    """Hard F4: Large tight AllDiff + dense cross-group neq_edges + strong quadratic couplings."""
    rng = random.Random(seed)
    n_vars = n_groups * group_size
    domains = [n_slots] * n_vars

    alldiff_groups = [[g * group_size + k for k in range(group_size)] for g in range(n_groups)]

    planted = [0] * n_vars
    for g in range(n_groups):
        slots = list(range(n_slots))
        rng.shuffle(slots)
        for k in range(group_size):
            planted[g * group_size + k] = slots[k]

    neq_edges: list[list[int]] = []
    for i in range(n_vars):
        gi = i // group_size
        for j in range(i + 1, n_vars):
            gj = j // group_size
            if gi != gj and planted[i] != planted[j] and rng.random() < neq_prob:
                neq_edges.append([i, j])

    linear_obj = [[round(rng.uniform(1.0, 22.0), 3) for _ in range(n_slots)] for _ in range(n_vars)]
    quad_obj: list[list[Any]] = []
    seen: set[tuple[int, int]] = set()
    neq_set = {(u, v) for u, v in neq_edges}
    for _ in range(n_vars * 5):
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u // group_size == v // group_size:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen or (a, b) in neq_set:
            continue
        seen.add((a, b))
        w = round(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 18.0), 3)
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
    ref_trivial = max(planted_cost + 80.0, 0.65 * max_lin + 0.35 * avg_lin + 0.25 * pos_quad)
    ref_bound = min(planted_cost * 0.55, min_lin + 0.65 * neg_quad)
    inst["ref_trivial_cost"] = round(ref_trivial, 4)
    inst["ref_bound_cost"] = round(ref_bound, 4)
    return inst


def build_hard_20_instances() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically build 4 Hard Train + 16 Sealed Hard Hold-out instances."""
    train4_hard = [
        _gen_hard_f1_qubo("TR_H1_00", seed=51001, n_vars=300, avg_deg=16),
        _gen_hard_f2_coloring("TR_H2_00", seed=52001, n_vars=140, n_colors=10, edge_prob=0.33),
        _gen_hard_f3_qmkp("TR_H3_00", seed=53001, n_vars=260, n_cons=16, tightness=0.40),
        _gen_hard_f4_alldiff_quad("TR_H4_00", seed=54001, n_groups=14, group_size=10, n_slots=11, neq_prob=0.14),
    ]

    holdout16_hard = [
        # Hard F1 (n=260..360)
        _gen_hard_f1_qubo("HO_H1_01", seed=61101, n_vars=260, avg_deg=14),
        _gen_hard_f1_qubo("HO_H1_02", seed=61102, n_vars=290, avg_deg=16),
        _gen_hard_f1_qubo("HO_H1_03", seed=61103, n_vars=330, avg_deg=16),
        _gen_hard_f1_qubo("HO_H1_04", seed=61104, n_vars=360, avg_deg=18),
        # Hard F2 (n=125..160)
        _gen_hard_f2_coloring("HO_H2_01", seed=62201, n_vars=125, n_colors=9, edge_prob=0.32),
        _gen_hard_f2_coloring("HO_H2_02", seed=62202, n_vars=135, n_colors=10, edge_prob=0.33),
        _gen_hard_f2_coloring("HO_H2_03", seed=62203, n_vars=148, n_colors=10, edge_prob=0.32),
        _gen_hard_f2_coloring("HO_H2_04", seed=62204, n_vars=160, n_colors=11, edge_prob=0.33),
        # Hard F3 (n=220..300)
        _gen_hard_f3_qmkp("HO_H3_01", seed=63301, n_vars=220, n_cons=14, tightness=0.36),
        _gen_hard_f3_qmkp("HO_H3_02", seed=63302, n_vars=245, n_cons=15, tightness=0.42),
        _gen_hard_f3_qmkp("HO_H3_03", seed=63303, n_vars=275, n_cons=16, tightness=0.38),
        _gen_hard_f3_qmkp("HO_H3_04", seed=63304, n_vars=300, n_cons=18, tightness=0.40),
        # Hard F4 (n=110..176)
        _gen_hard_f4_alldiff_quad("HO_H4_01", seed=64401, n_groups=12, group_size=9, n_slots=10, neq_prob=0.14),
        _gen_hard_f4_alldiff_quad("HO_H4_02", seed=64402, n_groups=13, group_size=10, n_slots=11, neq_prob=0.14),
        _gen_hard_f4_alldiff_quad("HO_H4_03", seed=64403, n_groups=15, group_size=10, n_slots=11, neq_prob=0.13),
        _gen_hard_f4_alldiff_quad("HO_H4_04", seed=64404, n_groups=16, group_size=11, n_slots=12, neq_prob=0.13),
    ]
    return train4_hard, holdout16_hard


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generate_and_freeze_r3e_dataset(overwrite: bool = False) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not overwrite and TRAIN4_HARD_PATH.exists() and HOLDOUT16_HARD_PATH.exists() and MANIFEST_R3E_PATH.exists():
        return json.loads(MANIFEST_R3E_PATH.read_text(encoding="utf-8"))

    train4_h, holdout16_h = build_hard_20_instances()
    TRAIN4_HARD_PATH.write_text(json.dumps({"instances": train4_h}, ensure_ascii=False, indent=2), encoding="utf-8")
    HOLDOUT16_HARD_PATH.write_text(
        json.dumps({"instances": holdout16_h}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    t_sha = _sha256_file(TRAIN4_HARD_PATH)
    h_sha = _sha256_file(HOLDOUT16_HARD_PATH)
    manifest = {
        "schema_version": "r3e_hard_arena_v1",
        "train4_hard": {
            "path": "r3e_multigen/data/train4_hard.json",
            "count": len(train4_h),
            "instance_ids": [x["instance_id"] for x in train4_h],
            "families": [x["family"] for x in train4_h],
            "sha256": t_sha,
            "sha12": t_sha[:12],
        },
        "holdout16_hard_sealed": {
            "path": "r3e_multigen/data/holdout16_hard_sealed.json",
            "count": len(holdout16_h),
            "instance_ids": [x["instance_id"] for x in holdout16_h],
            "families": [x["family"] for x in holdout16_h],
            "sha256": h_sha,
            "sha12": h_sha[:12],
            "sealed": True,
        },
    }
    MANIFEST_R3E_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_train4_hard() -> list[dict[str, Any]]:
    """Load ONLY train4_hard.json. Never touches holdout16_hard_sealed.json."""
    return list(json.loads(TRAIN4_HARD_PATH.read_text(encoding="utf-8"))["instances"])


def load_manifest_r3e_only() -> dict[str, Any]:
    """Read manifest_r3e.json metadata ONLY without opening holdout16_hard_sealed.json."""
    return json.loads(MANIFEST_R3E_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.generate:
        mf = generate_and_freeze_r3e_dataset(overwrite=args.overwrite)
        print(json.dumps(mf, ensure_ascii=False, indent=2))
