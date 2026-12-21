"""Train-only bridges from the M2 ABI to the existing isolated evaluators."""
from __future__ import annotations

import json
import sys
from math import isfinite
from pathlib import Path
from statistics import fmean
from typing import Any

from m2_hyper_rsi.domain_adapter import DomainAdapter, validate_eval_report
from m2_hyper_rsi.m2_sandbox import count_ast_stmts

ROOT = Path(__file__).resolve().parents[1]
# The legacy evaluators use sibling imports.
for folder in ("r3d_minimal", "r3h_causal"):
    if str(ROOT / folder) not in sys.path:
        sys.path.append(str(ROOT / folder))

import r3d_sandbox
import r3h_sandbox_v2
from r3e_multigen import r3e_hard_arena
from r3h_causal.r3h_proto_v2 import V0_NAIVE_V2_CODE, V_CLASSICAL_V2_CODE

Record = dict[str, Any]
TRAIN8 = ROOT / "r3h_causal/data/train8_multidim_worlds.json"


def _guard(path: Path, allow_sealed_eval: bool) -> None:
    if not allow_sealed_eval and ("sealed" in str(path).lower() or "sealed" in str(path.resolve()).lower()):
        raise PermissionError("Sealed data access denied")


def _load(source: list[Record] | Path | str, key: str, allow_sealed_eval: bool) -> list[Record]:
    if isinstance(source, list):
        return source
    path = Path(source)
    _guard(path, allow_sealed_eval)
    return list(json.loads(path.read_text(encoding="utf-8"))[key])


class _CodeAdapter(DomainAdapter):
    def __init__(self, tasks: list[Record], eval_seeds: tuple[int, ...],
                 time_budget_sec: float, max_lines: int) -> None:
        if not tasks or not eval_seeds or not isfinite(time_budget_sec) or time_budget_sec <= 0 or max_lines < 1:
            raise ValueError("Expected tasks, seeds and positive limits")
        self.tasks = tasks
        self.eval_seeds = eval_seeds
        self.time_budget_sec = time_budget_sec
        self.max_lines = max_lines

    def build_stepping_stones(self, archive: list[Record]) -> list[Record]:
        stones = []
        for entry in archive:
            scores = entry["eval"]["per_task_scores"]
            stones.append({
                "id": entry["id"], "score": entry["eval"]["score"],
                "top_tasks": sorted(scores, key=scores.__getitem__, reverse=True)[:3],
                "code_excerpt": "\n".join(entry["code"].splitlines()[:60])[:2200],
            })
        return stones

    def _audit(self, code: str) -> bool:
        raise NotImplementedError

    def _run(self, code: str, task: Record, seed: int) -> Record:
        raise NotImplementedError

    def _diagnostics(self, task: Record, runs: list[Record]) -> Record:
        raise NotImplementedError

    failure_score: float

    def evaluate(self, candidate_code: str, budget_state: Record) -> Record:
        valid = self._audit(candidate_code)
        scores: dict[str, float] = {}
        diagnostics: dict[str, Record] = {}
        crashes = timeouts = 0
        for index, task in enumerate(self.tasks, 1):
            key = f"T{index:02d}"
            runs = [self._run(candidate_code, task, s) for s in self.eval_seeds] if valid else []
            scores[key] = fmean(r["judge"]["score"] for r in runs) if runs else self.failure_score
            if not valid:
                crashes += len(self.eval_seeds)
            for run in runs:
                if run["error_type"] == "TimeoutError":
                    timeouts += 1
                elif not run["ok"]:
                    crashes += 1
            error = next((r["error_type"] for r in runs if r["error_type"]), None)
            diagnostics[key] = {
                "error_type": error if valid else "ASTAuditError",
                **self._diagnostics(task, runs),
            }
        mean = fmean(scores.values())
        return validate_eval_report({
            "score": mean, "mean_score": mean, "per_task_scores": scores,
            "crash_count": crashes, "timeout_count": timeouts,
            "ast_stmts": count_ast_stmts(candidate_code) if valid else 0,
            "anon_diagnostics": diagnostics,
        })


class R3HCodeDomainAdapter(_CodeAdapter):
    failure_score = -100.0

    def __init__(self, init_mode: str = "naive", *, worlds: list[Record] | Path | str | None = None,
                 eval_seeds: tuple[int, ...] = (0,), time_budget_sec: float = 5.0,
                 max_lines: int = 400, allow_sealed_eval: bool = False) -> None:
        if init_mode not in ("naive", "classical"):
            raise ValueError(init_mode)
        self.init_mode = init_mode
        tasks = _load(TRAIN8 if worlds is None else worlds, "worlds", allow_sealed_eval)
        super().__init__(tasks, eval_seeds, time_budget_sec, max_lines)

    def initial_candidate(self) -> str:
        return V0_NAIVE_V2_CODE if self.init_mode == "naive" else V_CLASSICAL_V2_CODE

    def domain_contract(self) -> Record:
        return {
            "explore(env, seed) -> dict": (
                "env exposes n_vars, bounds, obs_init, prior_claim, budget_remaining, "
                "time_budget_sec, intervene(do_map: dict[int,float]) -> list[float]. "
                "Return model_state before seeing queries."
            ),
            "predict(model_state, eval_queries) -> list[tuple[float, float]]": (
                "Each query has do (index to value) and target. Return one (mean, positive std) "
                "per query, in order. No interventions during prediction."
            ),
            "stdlib_only": True, "max_lines": self.max_lines,
        }

    def _audit(self, code: str) -> bool:
        return r3h_sandbox_v2.audit_agent_ast_v2(code, max_lines=self.max_lines)[0]

    def _run(self, code: str, task: Record, seed: int) -> Record:
        return r3h_sandbox_v2.evaluate_agent_world_v2(
            code, task, seed=seed, time_budget_sec=self.time_budget_sec,
            max_lines=self.max_lines, skip_ast_check=True,
        )

    def _diagnostics(self, task: Record, runs: list[Record]) -> Record:
        return {
            "mean_abs_z": fmean(r["judge"]["mean_abs_z"] for r in runs) if runs else 0.0,
            "overconf_rate": fmean(r["judge"]["overconf_rate"] for r in runs) if runs else 0.0,
            "budget_used_ratio": fmean(r["budget_used"] for r in runs) / max(1, task["budget"]) if runs else 0.0,
        }


_GREEDY = '''def solve(problem, time_budget_sec, seed) -> list[int]:
    n = problem["n_vars"]
    neighbors = [set() for _ in range(n)]
    for i, j in problem["neq_edges"]:
        neighbors[i].add(j)
        neighbors[j].add(i)
    for group in problem["alldiff_groups"]:
        for i in group:
            neighbors[i].update(group)

    pairs = [[] for _ in range(n)]
    for i, j, op, weight in problem["quad_obj"]:
        pairs[i].append((j, op, weight))
        pairs[j].append((i, op, weight))
    constraints = problem["linear_le_constraints"]
    slack = [c["rhs"] for c in constraints]
    impacts = [[] for _ in range(n)]
    for k, c in enumerate(constraints):
        for i, coef in c["terms"]:
            impacts[i].append((k, coef))

    x = [-1] * n
    for i in range(n):
        def rank(v):
            violations = sum(x[j] == v for j in neighbors[i])
            violations += sum(coef * v > slack[k] for k, coef in impacts[i])
            cost = problem["linear_obj"][i][v]
            for j, op, w in pairs[i]:
                if x[j] >= 0:
                    cost += w * (v * x[j] if op == 0 else int(v == x[j]))
            return violations, cost

        x[i] = min(range(problem["domains"][i]), key=rank)
        for k, coef in impacts[i]:
            slack[k] -= coef * x[i]
    return x
'''


class R3ECodeDomainAdapter(_CodeAdapter):
    failure_score = 0.0

    def __init__(self, *, instances: list[Record] | Path | str | None = None,
                 eval_seeds: tuple[int, ...] = (0,), time_budget_sec: float = 1.0,
                 allow_sealed_eval: bool = False) -> None:
        if instances is None:
            _guard(r3e_hard_arena.TRAIN4_HARD_PATH, allow_sealed_eval)
            instances = r3e_hard_arena.load_train4_hard()
        super().__init__(_load(instances, "instances", allow_sealed_eval), eval_seeds, time_budget_sec, 400)

    def initial_candidate(self) -> str:
        return _GREEDY

    def domain_contract(self) -> Record:
        return {
            "entrypoint": "solve(problem, time_budget_sec, seed) -> list[int]",
            "problem": {
                "n_vars": "number of variables and required output length",
                "domains": "list[int], 0 <= x[i] < domains[i]",
                "linear_obj": "cost table, add linear_obj[i][x[i]]",
                "quad_obj": "[i,j,op,w] terms, add w*x[i]*x[j] if op=0 else w*int(x[i]==x[j])",
                "linear_le_constraints": "each dict has terms [[i,c],...] and rhs, sum(c*x[i]) <= rhs",
                "neq_edges": "[i,j] pairs requiring x[i] != x[j]",
                "alldiff_groups": "groups of indices requiring distinct values",
            },
            "objective": "Minimize total cost subject to all constraints.",
            "stdlib_only": True, "max_lines": self.max_lines,
        }

    def _audit(self, code: str) -> bool:
        return r3d_sandbox.audit_genome_ast(code, max_lines=self.max_lines)[0]

    def _run(self, code: str, task: Record, seed: int) -> Record:
        return r3d_sandbox.evaluate_genome_instance(
            code, task, time_budget_sec=self.time_budget_sec, seed=seed, skip_ast_check=True,
        )

    def _diagnostics(self, task: Record, runs: list[Record]) -> Record:
        return {
            "feasible": bool(runs) and all(r["judge"]["feasible"] for r in runs),
            "wall_ms": fmean(r["wall_ms"] for r in runs) if runs else 0.0,
        }
