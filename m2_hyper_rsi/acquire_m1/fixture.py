from typing import Any
import random
from r3d_arena import verify_and_score
def _gen_hard_f2_coloring(inst_id: str, seed: int, n_vars: int, n_colors: int, edge_prob: float) -> dict[str, Any]:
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
    inst: dict[str, Any] = {'instance_id': inst_id, 'family': 'F2', 'n_vars': n_vars, 'domains': domains, 'linear_obj': linear_obj, 'quad_obj': quad_obj, 'linear_le_constraints': [], 'neq_edges': neq_edges, 'alldiff_groups': [], 'ref_trivial_cost': 1.0, 'ref_bound_cost': 0.0}
    planted_cost = verify_and_score(inst, planted)['cost']
    worst_lin = sum((max(row) for row in linear_obj)) + sum((max(0.0, float(t[3])) for t in quad_obj))
    best_lin = sum((min(row) for row in linear_obj)) + sum((min(0.0, float(t[3])) for t in quad_obj))
    ref_trivial = max(planted_cost + 40.0, 0.78 * worst_lin + 0.22 * planted_cost)
    ref_bound = min(planted_cost * 0.8, 0.5 * planted_cost + 0.5 * best_lin)
    inst['ref_trivial_cost'] = round(ref_trivial, 4)
    inst['ref_bound_cost'] = round(ref_bound, 4)
    return inst
