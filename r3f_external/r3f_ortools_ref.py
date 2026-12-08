"""Phase R3-F1: Real OR-Tools CP-SAT Reference Solver Worker (Single CPU Core, 5.0s).

Invoked as an isolated subprocess under D:\AI\AGI\.venv_solvers\Scripts\python.exe.
Reads domain-agnostic strip_for_solver(instance) JSON + cfg.json from working dir,
models ALL declarative constructs generically in CpModel, solves with num_search_workers=1,
and writes ONLY raw JSON integer assignment list to stdout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from ortools.sat.python import cp_model


def _is_int_like(val: float) -> bool:
    return abs(val - round(val)) < 1e-7


def solve_with_cpsat(prob: dict, time_budget_sec: float, seed: int) -> tuple[list[int], str]:
    n = int(prob["n_vars"])
    domains = [int(d) for d in prob["domains"]]
    linear_obj = prob["linear_obj"]
    quad_obj = prob["quad_obj"]
    lin_le = prob["linear_le_constraints"]
    neq_edges = prob["neq_edges"]
    alldiff_groups = prob["alldiff_groups"]

    # Determine integer scaling factor (1 if all coefficients are integers, else 1000)
    all_int = True
    for row in linear_obj:
        for v in row:
            if not _is_int_like(float(v)):
                all_int = False
                break
        if not all_int:
            break
    if all_int:
        for _, _, _, w in quad_obj:
            if not _is_int_like(float(w)):
                all_int = False
                break
    if all_int:
        for c in lin_le:
            if not _is_int_like(float(c["rhs"])):
                all_int = False
                break
            for _, cf in c["terms"]:
                if not _is_int_like(float(cf)):
                    all_int = False
                    break
            if not all_int:
                break
    scale = 1 if all_int else 1000

    model = cp_model.CpModel()
    x = []
    b_ind: list[list[cp_model.IntVar] | None] = [None] * n
    for i in range(n):
        d = domains[i]
        if d == 2:
            x.append(model.new_bool_var(f"x_{i}"))
        else:
            x.append(model.new_int_var(0, d - 1, f"x_{i}"))

    obj_vars: list[cp_model.IntVar] = []
    obj_coeffs: list[int] = []

    # Linear objective
    for i in range(n):
        d = domains[i]
        row = [int(round(float(v) * scale)) for v in linear_obj[i]]
        if d == 2:
            diff = row[1] - row[0]
            if diff != 0:
                obj_vars.append(x[i])
                obj_coeffs.append(diff)
        else:
            # Check if linear_obj[i][v] == a * v + b (e.g. GCOL minimum-sum coloring linear_obj[i][v] = v)
            step = row[1] - row[0] if d > 1 else 0
            if all(row[v] == row[0] + step * v for v in range(d)):
                if step != 0:
                    obj_vars.append(x[i])
                    obj_coeffs.append(step)
            else:
                bv = [model.new_bool_var(f"b_{i}_{v}") for v in range(d)]
                model.add_exactly_one(bv)
                model.add(x[i] == cp_model.LinearExpr.WeightedSum(bv, list(range(d))))
                b_ind[i] = bv
                for v in range(d):
                    if row[v] != 0:
                        obj_vars.append(bv[v])
                        obj_coeffs.append(row[v])

    # Quadratic objective
    for idx_q, (i, j, op, w_raw) in enumerate(quad_obj):
        w = int(round(float(w_raw) * scale))
        if w == 0:
            continue
        if op == 0:
            if domains[i] == 2 and domains[j] == 2:
                # Exact binary McCormick linearization for minimization
                z = model.new_bool_var(f"q_{idx_q}")
                if w < 0:
                    # Minimizing w*z prefers z=1 -> cap z <= x[i] and z <= x[j]
                    model.add(z <= x[i])
                    model.add(z <= x[j])
                else:
                    # Minimizing w*z prefers z=0 -> force z >= x[i] + x[j] - 1
                    model.add(z >= x[i] + x[j] - 1)
                obj_vars.append(z)
                obj_coeffs.append(w)
            else:
                z = model.new_int_var(0, (domains[i] - 1) * (domains[j] - 1), f"q_{idx_q}")
                model.add_multiplication_equality(z, [x[i], x[j]])
                obj_vars.append(z)
                obj_coeffs.append(w)
        elif op == 1:
            eq = model.new_bool_var(f"eq_{idx_q}")
            model.add(x[i] == x[j]).only_enforce_if(eq)
            model.add(x[i] != x[j]).only_enforce_if(eq.Not())
            obj_vars.append(eq)
            obj_coeffs.append(w)

    # Linear <= constraints
    for c in lin_le:
        rhs = int(round(float(c["rhs"]) * scale))
        c_vars = [x[idx] for idx, _ in c["terms"]]
        c_coeffs = [int(round(float(cf) * scale)) for _, cf in c["terms"]]
        model.add(cp_model.LinearExpr.WeightedSum(c_vars, c_coeffs) <= rhs)

    # Not-equal edges
    for i, j in neq_edges:
        model.add(x[i] != x[j])

    # AllDifferent groups
    for grp in alldiff_groups:
        model.add_all_different([x[idx] for idx in grp])

    if obj_vars:
        model.minimize(cp_model.LinearExpr.WeightedSum(obj_vars, obj_coeffs))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.1, float(time_budget_sec) * 0.90)
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = int(seed)

    status = solver.solve(model)
    status_name = solver.status_name(status)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        ans = [int(solver.value(x[i])) for i in range(n)]
    else:
        ans = [0] * n
    return ans, status_name


def main() -> None:
    here = Path(__file__).resolve().parent if len(sys.argv) < 2 else Path(sys.argv[1]).resolve()
    prob = json.loads((here / "problem.json").read_text(encoding="utf-8"))
    cfg = json.loads((here / "cfg.json").read_text(encoding="utf-8"))
    ans, status_name = solve_with_cpsat(prob, float(cfg["time_budget_sec"]), int(cfg["seed"]))
    sys.stderr.write(f"CPSAT_STATUS={status_name}\n")
    sys.stdout.write(json.dumps(ans))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
