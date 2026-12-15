from typing import Any
import random
from r3d_arena import verify_and_score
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
                edges[a, b] = round(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 12.0), 3)
    target_edges = n_vars * avg_deg // 2
    while len(edges) < target_edges:
        u = rng.randrange(n_vars)
        v = rng.randrange(n_vars)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in edges:
            sign = 1.0 if rng.random() < 0.62 else -1.0
            edges[a, b] = round(sign * rng.uniform(1.0, 14.0), 3)
    quad_obj: list[list[Any]] = []
    for idx, ((a, b), w) in enumerate(sorted(edges.items())):
        op = 1 if idx % 3 != 0 else 0
        quad_obj.append([a, b, op, w])
    inst: dict[str, Any] = {'instance_id': inst_id, 'family': 'F1', 'n_vars': n_vars, 'domains': domains, 'linear_obj': linear_obj, 'quad_obj': quad_obj, 'linear_le_constraints': [], 'neq_edges': [], 'alldiff_groups': [], 'ref_trivial_cost': 0.0, 'ref_bound_cost': -1.0}
    rand_costs = []
    for s in range(48):
        rr = random.Random(seed * 97 + s)
        cand = [rr.randrange(2) for _ in range(n_vars)]
        rand_costs.append(verify_and_score(inst, cand)['cost'])
    ref_trivial = sum(rand_costs) / len(rand_costs)
    min_lin = sum((min(row) for row in linear_obj))
    min_quad = sum((min(0.0, float(t[3])) for t in quad_obj))
    raw_lb = min_lin + min_quad
    ref_bound = ref_trivial - 0.85 * max(1.0, ref_trivial - raw_lb)
    inst['ref_trivial_cost'] = round(ref_trivial, 4)
    inst['ref_bound_cost'] = round(ref_bound, 4)
    return inst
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
def _gen_hard_f3_qmkp(inst_id: str, seed: int, n_vars: int, n_cons: int, tightness: float) -> dict[str, Any]:
    """Hard F3: Large tightly-correlated quadratic multidimensional knapsack (n=220..300, M=14..18)."""
    rng = random.Random(seed)
    domains = [2] * n_vars
    weights = [[rng.randint(5, 60) for _ in range(n_vars)] for _ in range(n_cons)]
    profits = []
    for i in range(n_vars):
        avg_w = sum((weights[m][i] for m in range(n_cons))) / n_cons
        p = round(avg_w * rng.uniform(0.88, 1.18) + rng.uniform(3.0, 18.0), 3)
        profits.append(p)
    linear_obj = [[0.0, round(-p, 3)] for p in profits]
    linear_le_constraints: list[dict[str, Any]] = []
    for m in range(n_cons):
        rhs = round(sum(weights[m]) * tightness, 2)
        terms = [[i, weights[m][i]] for i in range(n_vars)]
        linear_le_constraints.append({'terms': terms, 'rhs': rhs})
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
    ratios = sorted([(profits[i] / max(1.0, sum((weights[m][i] for m in range(n_cons))) / n_cons), i) for i in range(n_vars)], reverse=True)
    cap_avg = sum((c['rhs'] for c in linear_le_constraints)) / n_cons
    used = 0.0
    lin_ub = 0.0
    for _, i in ratios:
        w_i = sum((weights[m][i] for m in range(n_cons))) / n_cons
        if used + w_i <= cap_avg:
            used += w_i
            lin_ub += profits[i]
        else:
            lin_ub += profits[i] * max(0.0, (cap_avg - used) / max(1.0, w_i))
            break
    neg_quad_sum = sum((-float(t[3]) for t in quad_obj if float(t[3]) < 0.0))
    synergy_ub = neg_quad_sum * min(0.9, tightness ** 1.15 * 2.1)
    ref_bound = -(lin_ub + synergy_ub)
    return {'instance_id': inst_id, 'family': 'F3', 'n_vars': n_vars, 'domains': domains, 'linear_obj': linear_obj, 'quad_obj': quad_obj, 'linear_le_constraints': linear_le_constraints, 'neq_edges': [], 'alldiff_groups': [], 'ref_trivial_cost': 0.0, 'ref_bound_cost': round(ref_bound, 4)}
def _gen_hard_f4_alldiff_quad(inst_id: str, seed: int, n_groups: int, group_size: int, n_slots: int, neq_prob: float) -> dict[str, Any]:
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
            if gi != gj and planted[i] != planted[j] and (rng.random() < neq_prob):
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
    inst: dict[str, Any] = {'instance_id': inst_id, 'family': 'F4', 'n_vars': n_vars, 'domains': domains, 'linear_obj': linear_obj, 'quad_obj': quad_obj, 'linear_le_constraints': [], 'neq_edges': neq_edges, 'alldiff_groups': alldiff_groups, 'ref_trivial_cost': 1.0, 'ref_bound_cost': 0.0}
    planted_cost = verify_and_score(inst, planted)['cost']
    avg_lin = sum((sum(row) / len(row) for row in linear_obj))
    max_lin = sum((max(row) for row in linear_obj))
    min_lin = sum((min(row) for row in linear_obj))
    neg_quad = sum((min(0.0, float(t[3])) for t in quad_obj))
    pos_quad = sum((max(0.0, float(t[3])) for t in quad_obj))
    ref_trivial = max(planted_cost + 80.0, 0.65 * max_lin + 0.35 * avg_lin + 0.25 * pos_quad)
    ref_bound = min(planted_cost * 0.55, min_lin + 0.65 * neg_quad)
    inst['ref_trivial_cost'] = round(ref_trivial, 4)
    inst['ref_bound_cost'] = round(ref_bound, 4)
    return inst
