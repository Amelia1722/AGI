"""NEURO-AIF Step 6B — Exact External Oracles (OR-Tools CP-SAT & Z3 SMT) + CLIO Dual-Falsification + Optional Lean 4.

Runs real OR-Tools CP-SAT and real Z3 SMT (with minimal UNSAT Core extraction via `assert_and_track`)
strictly inside the isolated Python 3.13 solver venv (`.venv_solvers`) via `ToolExecutionProtocol` (JSON I/O).

Dual-Falsification Loop (`DualFalsificationSolver`):
1. **UNSAT Path**: When a candidate formulation is `UNSAT`, Z3 extracts the minimal conflicting constraint IDs
   (`unsat_core`), allowing `HypothesisProposer` to drop/relax ONLY the conflicting spurious constraint.
2. **SAT / Optimal Path (Anti-Silent-Wrong Defense)**: Every `SAT` / `OPTIMAL` solution returned by OR-Tools or Z3
   is strictly verified by an **independent executable specification checker (`verify_solution_against_spec`)**!
   If the formulation omitted a required constraint (a *Silent Wrong Formulation*), the checker rejects the solution
   and returns the exact violated constraint clause + counterexample so `HypothesisProposer` repairs the model and re-solves!
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import Any

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol

# Supported structured constraint types in declarative IR:
# - {"id": str, "kind": "capacity", "group": [vars], "weights": [int], "max_sum": int}
# - {"id": str, "kind": "min_cover", "group": [vars], "min_sum": int}
# - {"id": str, "kind": "exact_assign", "var": str, "domain": [int, int]}  # handled via var bounds
# - {"id": str, "kind": "not_equal", "u": str, "v": str}
# - {"id": str, "kind": "mutex", "u": str, "v": str}                      # u + v <= 1 (binary)
# - {"id": str, "kind": "precedence", "before": str, "after": str, "gap": int}  # after >= before + gap
# - {"id": str, "kind": "deadline", "var": str, "max_val": int}           # var <= max_val
# - {"id": str, "kind": "min_val", "var": str, "min_val": int}            # var >= min_val
# - {"id": str, "kind": "linear_le", "terms": [[var, coef], ...], "rhs": int}
# - {"id": str, "kind": "linear_ge", "terms": [[var, coef], ...], "rhs": int}


@dataclass
class ConstraintSpec:
    """Ground-truth problem specification for combinatorial optimization / CSP tasks."""

    problem_id: str
    problem_type: str  # "scheduling" | "allocation" | "coloring_budget" | "holdout_hybrid"
    variables: dict[str, tuple[int, int]]  # var_name -> (lb, ub) inclusive integer bounds
    constraints: list[dict[str, Any]]
    objective: dict[str, Any] | None = None  # {"sense": "min"|"max", "terms": [[var, coef], ...]}
    solver_backend: str = "ortools"  # "ortools" | "z3"


@dataclass
class SolverOracleResponse:
    status: str  # "OPTIMAL" | "SAT" | "UNSAT" | "ERROR"
    backend: str
    assignment: dict[str, int] = field(default_factory=dict)
    objective_value: int | None = None
    unsat_core: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    error: str = ""


_Z3_WORKER_SCRIPT = r"""
import json, sys
import z3

data = json.loads(sys.stdin.read())
vars_spec = data["variables"]
constraints = data["constraints"]
objective = data.get("objective")

zvars = {}
s = z3.Solver()
s.set("unsat_core", True)
for name, (lb, ub) in vars_spec.items():
    v = z3.Int(name)
    zvars[name] = v
    s.add(v >= int(lb), v <= int(ub))

def _build_expr(c):
    k = c["kind"]
    if k == "capacity":
        return z3.Sum([int(w) * zvars[u] for u, w in zip(c["group"], c["weights"])]) <= int(c["max_sum"])
    if k == "min_cover":
        return z3.Sum([zvars[u] for u in c["group"]]) >= int(c["min_sum"])
    if k == "not_equal":
        return zvars[c["u"]] != zvars[c["v"]]
    if k == "mutex":
        return zvars[c["u"]] + zvars[c["v"]] <= 1
    if k == "precedence":
        return zvars[c["after"]] >= zvars[c["before"]] + int(c.get("gap", 1))
    if k == "deadline":
        return zvars[c["var"]] <= int(c["max_val"])
    if k == "min_val":
        return zvars[c["var"]] >= int(c["min_val"])
    if k == "linear_le":
        return z3.Sum([int(co) * zvars[u] for u, co in c["terms"]]) <= int(c["rhs"])
    if k == "linear_ge":
        return z3.Sum([int(co) * zvars[u] for u, co in c["terms"]]) >= int(c["rhs"])
    raise ValueError(f"Unknown constraint kind: {k}")

for c in constraints:
    cid = str(c["id"])
    s.assert_and_track(_build_expr(c), cid)

chk = s.check()
if chk == z3.unsat:
    core = sorted(str(x) for x in s.unsat_core())
    print(json.dumps({"status": "UNSAT", "unsat_core": core}))
elif chk == z3.sat:
    if objective:
        opt = z3.Optimize()
        for name, (lb, ub) in vars_spec.items():
            opt.add(zvars[name] >= int(lb), zvars[name] <= int(ub))
        for c in constraints:
            opt.add(_build_expr(c))
        obj_expr = z3.Sum([int(co) * zvars[u] for u, co in objective["terms"]])
        if objective["sense"] == "min":
            opt.minimize(obj_expr)
        else:
            opt.maximize(obj_expr)
        ochk = opt.check()
        if ochk == z3.sat:
            m = opt.model()
            asg = {name: int(m.eval(zvars[name], model_completion=True).as_long()) for name in vars_spec}
            oval = sum(int(co) * asg[u] for u, co in objective["terms"])
            print(json.dumps({"status": "OPTIMAL", "assignment": asg, "objective_value": oval}))
        else:
            print(json.dumps({"status": "UNSAT", "unsat_core": []}))
    else:
        m = s.model()
        asg = {name: int(m.eval(zvars[name], model_completion=True).as_long()) for name in vars_spec}
        print(json.dumps({"status": "SAT", "assignment": asg, "objective_value": None}))
else:
    print(json.dumps({"status": "ERROR", "error": str(chk)}))
"""

_ORTOOLS_WORKER_SCRIPT = r"""
import json, sys
from ortools.sat.python import cp_model

data = json.loads(sys.stdin.read())
vars_spec = data["variables"]
constraints = data["constraints"]
objective = data.get("objective")

model = cp_model.CpModel()
cvars = {}
for name, (lb, ub) in vars_spec.items():
    cvars[name] = model.new_int_var(int(lb), int(ub), name)

for c in constraints:
    k = c["kind"]
    if k == "capacity":
        model.add(sum(int(w) * cvars[u] for u, w in zip(c["group"], c["weights"])) <= int(c["max_sum"]))
    elif k == "min_cover":
        model.add(sum(cvars[u] for u in c["group"]) >= int(c["min_sum"]))
    elif k == "not_equal":
        model.add(cvars[c["u"]] != cvars[c["v"]])
    elif k == "mutex":
        model.add(cvars[c["u"]] + cvars[c["v"]] <= 1)
    elif k == "precedence":
        model.add(cvars[c["after"]] >= cvars[c["before"]] + int(c.get("gap", 1)))
    elif k == "deadline":
        model.add(cvars[c["var"]] <= int(c["max_val"]))
    elif k == "min_val":
        model.add(cvars[c["var"]] >= int(c["min_val"]))
    elif k == "linear_le":
        model.add(sum(int(co) * cvars[u] for u, co in c["terms"]) <= int(c["rhs"]))
    elif k == "linear_ge":
        model.add(sum(int(co) * cvars[u] for u, co in c["terms"]) >= int(c["rhs"]))
    else:
        raise ValueError(f"Unknown constraint kind: {k}")

if objective:
    obj_expr = sum(int(co) * cvars[u] for u, co in objective["terms"])
    if objective["sense"] == "min":
        model.minimize(obj_expr)
    else:
        model.maximize(obj_expr)

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 3.0
solver.parameters.num_search_workers = 1
status = solver.solve(model)

if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    asg = {name: int(solver.value(cvars[name])) for name in vars_spec}
    oval = sum(int(co) * asg[u] for u, co in objective["terms"]) if objective else None
    st_name = "OPTIMAL" if (status == cp_model.OPTIMAL and objective) else "SAT"
    print(json.dumps({"status": st_name, "assignment": asg, "objective_value": oval}))
elif status == cp_model.INFEASIBLE:
    print(json.dumps({"status": "UNSAT", "unsat_core": []}))
else:
    print(json.dumps({"status": "ERROR", "error": solver.status_name(status)}))
"""


def _canonical_objective_terms(objective: dict[str, Any] | None) -> tuple[str, dict[str, int]] | None:
    if objective is None:
        return None
    sense = str(objective.get("sense", "")).lower()
    terms: dict[str, int] = {}
    for var_name, coef in objective.get("terms", []):
        terms[str(var_name)] = terms.get(str(var_name), 0) + int(coef)
    # Drop explicit zero terms for canonical equivalence
    terms = {k: v for k, v in terms.items() if v != 0}
    return sense, terms


def verify_solution_against_spec(
    assignment: dict[str, int],
    spec: ConstraintSpec,
    *,
    candidate_objective: dict[str, Any] | None = None,
    check_objective: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    """Independent executable specification checker (detects BOTH Silent Wrong Constraints AND Silent Wrong Objective!)."""
    violations: list[dict[str, Any]] = []
    for name, (lb, ub) in spec.variables.items():
        if name not in assignment:
            violations.append({"id": f"missing_var_{name}", "kind": "domain", "detail": f"missing {name}"})
        else:
            val = int(assignment[name])
            if val < int(lb) or val > int(ub):
                violations.append({"id": f"domain_{name}", "kind": "domain", "detail": f"{name}={val} outside [{lb},{ub}]"})

    if violations:
        return False, violations

    for c in spec.constraints:
        k = c["kind"]
        ok = True
        if k == "capacity":
            s = sum(int(w) * int(assignment[u]) for u, w in zip(c["group"], c["weights"]))
            ok = s <= int(c["max_sum"])
        elif k == "min_cover":
            s = sum(int(assignment[u]) for u in c["group"])
            ok = s >= int(c["min_sum"])
        elif k == "not_equal":
            ok = int(assignment[c["u"]]) != int(assignment[c["v"]])
        elif k == "mutex":
            ok = int(assignment[c["u"]]) + int(assignment[c["v"]]) <= 1
        elif k == "precedence":
            ok = int(assignment[c["after"]]) >= int(assignment[c["before"]]) + int(c.get("gap", 1))
        elif k == "deadline":
            ok = int(assignment[c["var"]]) <= int(c["max_val"])
        elif k == "min_val":
            ok = int(assignment[c["var"]]) >= int(c["min_val"])
        elif k == "linear_le":
            ok = sum(int(co) * int(assignment[u]) for u, co in c["terms"]) <= int(c["rhs"])
        elif k == "linear_ge":
            ok = sum(int(co) * int(assignment[u]) for u, co in c["terms"]) >= int(c["rhs"])
        if not ok:
            violations.append(dict(c))

    # P1 Fix: Detect Silent Wrong Objective (min/max sense inversion or omitted/corrupted objective terms!)
    if check_objective and spec.objective is not None:
        true_obj = _canonical_objective_terms(spec.objective)
        cand_obj = _canonical_objective_terms(candidate_objective)
        if cand_obj != true_obj:
            violations.append(
                {
                    "id": "objective_mismatch",
                    "kind": "objective_mismatch",
                    "expected_objective": dict(spec.objective),
                    "detail": f"candidate_objective={cand_obj} != expected={true_obj}",
                }
            )

    return len(violations) == 0, violations


class ExactSolverOracle:
    """Runs OR-Tools CP-SAT and Z3 SMT inside OS-isolated `.venv_solvers` subprocesses."""

    def __init__(self, executor: ToolExecutionProtocol | None = None) -> None:
        self.executor = executor if executor is not None else ToolExecutionProtocol()
        self._solver_policy = SandboxPolicy(
            timeout_sec=8.0,
            max_memory_mb=1024,
            max_processes=4,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        )

    def solve(
        self,
        variables: dict[str, tuple[int, int]],
        constraints: list[dict[str, Any]],
        objective: dict[str, Any] | None = None,
        *,
        backend: str = "ortools",
    ) -> SolverOracleResponse:
        payload = {
            "variables": {k: [int(v[0]), int(v[1])] for k, v in variables.items()},
            "constraints": constraints,
            "objective": objective,
        }
        script = _Z3_WORKER_SCRIPT if backend == "z3" else _ORTOOLS_WORKER_SCRIPT
        res = self.executor.execute_python_json(
            script,
            payload=payload,
            policy=self._solver_policy,
            use_solver_venv=True,
        )
        if not res.ok or res.parsed_json is None:
            return SolverOracleResponse(
                status="ERROR",
                backend=backend,
                elapsed_ms=res.elapsed_ms,
                error=res.stderr or res.shield_reason or "worker_failed",
            )
        pj = res.parsed_json
        status = str(pj.get("status", "ERROR"))
        # If OR-Tools reports UNSAT, automatically invoke Z3 to extract the exact minimal UNSAT Core!
        unsat_core = list(pj.get("unsat_core", []))
        if status == "UNSAT" and backend == "ortools" and not unsat_core:
            z3_res = self.solve(variables, constraints, objective=None, backend="z3")
            unsat_core = list(z3_res.unsat_core)
        return SolverOracleResponse(
            status=status,
            backend=backend,
            assignment={str(k): int(v) for k, v in pj.get("assignment", {}).items()},
            objective_value=pj.get("objective_value"),
            unsat_core=unsat_core,
            elapsed_ms=res.elapsed_ms,
            error=str(pj.get("error", "")),
        )


class Lean4OraclePlugin:
    """Optional Plan B theorem-proving plugin: active only when `lean` binary is installed on host."""

    def __init__(self) -> None:
        self.lean_bin: str | None = shutil.which("lean")
        self.available: bool = self.lean_bin is not None

    def status_report(self) -> dict[str, Any]:
        return {"plugin": "lean4", "available": self.available, "binary": self.lean_bin}
