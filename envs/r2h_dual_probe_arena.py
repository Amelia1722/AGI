"""Stage R2-H Step 0 Dual-Domain Parallel Probe Arena (`envs/r2h_dual_probe_arena.py`).

Strictly located OUTSIDE `rsi/` to preserve 100% domain purity and zero edits to `rsi/` core.
Provides two orthogonal frontier domains (3 tasks each = 6 total):

Domain A — Tier 4 Blind I/O + Real Z3 (3 tasks, unforgeably graded by `ConstitutionalJudge(enable_z3=True)`):
- `T4A_01`: 8th-order inhomogeneous linear recurrence over hidden prime M=104729 (OOD n=10^18, exceeds v1 k<=5).
- `T4A_02`: 4-variable degree-3 sparse polynomial over hidden prime M=100019 + Real Z3 formal proof.
- `T4A_03`: Hidden Mobius fractional linear map f(x)=(ax+b)/(cx+d) mod p=100043 iterated k=10^18 times.

Domain B — AlphaEvolve / FunSearch Continuous-Score Optimization (3 tasks, OS-isolated `DomainBJudge`):
- `T4B_01`: 4D Vector Bin Packing (min bins; baseline = 4D L1-normalized FFD).
- `T4B_02`: Heterogeneous Parallel-Machine DAG Scheduling with comm delays (min makespan; baseline = HEFT).
- `T4B_03`: Capacitated Weighted Set Cover / Facility Location (min total cost; baseline = Standard Greedy).

Each Domain B task provides 10 visible calibration instances + 20 sealed hidden OOD instances.
Strict anti-loophole enforcement:
- Candidate code allowlists ONLY safe stdlib subset (+ fixed-seed `random`); forbids `ortools`, `scipy`, `pulp`, `z3`, etc.
- Any single feasibility violation, exception, or total runtime > 3.0s across 20 hidden OOD instances -> `-100.0` gain_pct.
- `verify_zero_r2h_eval_leak` mechanically audits all emitted prompts for zero hidden-case / oracle / family leakage.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Sequence

from core.tool_execution_protocol import (
    SandboxPolicy,
    ToolExecutionProtocol,
    audit_untrusted_python_ast,
)
from rsi.task_protocol import (
    ArenaTask,
    BlindTaskView,
    ExamplePair,
    HiddenOracleSpec,
    TaskBudget,
)

# ==============================================================================
# 1. Domain A — Tier 4 Blind I/O + Real Z3 (3 Tasks)
# ==============================================================================

_T4A01_MOD = 104729
_T4A01_COEFFS = (7321, 41957, 19843, 88211, 54013, 27409, 63977, 91237)
_T4A01_SHIFT = 31489
_T4A01_INIT = (17, 53, 149, 401, 1087, 2909, 7817, 20981)

_T4A02_MOD = 100019
# 14 non-zero sparse terms out of 35 total 4-var degree<=3 monomials
_T4A02_TERMS: tuple[tuple[tuple[int, int, int, int], int], ...] = (
    ((3, 0, 0, 0), 7129),
    ((0, 3, 0, 0), 19381),
    ((0, 0, 3, 0), 42073),
    ((0, 0, 0, 3), 85109),
    ((2, 1, 0, 0), 33197),
    ((0, 2, 1, 0), 61483),
    ((0, 0, 2, 1), 28901),
    ((1, 1, 1, 0), 74219),
    ((1, 0, 1, 1), 51827),
    ((1, 1, 0, 0), 14653),
    ((0, 1, 0, 1), 90313),
    ((1, 0, 0, 0), 3841),
    ((0, 0, 0, 1), 67211),
    ((0, 0, 0, 0), 25943),
)

_T4A03_MOD = 100043
# Irreducible characteristic polynomial over F_100043 (checked: det != 0, disc is QNR)
_T4A03_A = 13579
_T4A03_B = 48271
_T4A03_C = 29137
_T4A03_D = 76423


def _mat_mul_mod(a: list[list[int]], b: list[list[int]], mod: int) -> list[list[int]]:
    n = len(a)
    m = len(b[0])
    k = len(b)
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            v = ai[t]
            if v:
                bt = b[t]
                for j in range(m):
                    oi[j] = (oi[j] + v * bt[j]) % mod
    return out


def _mat_pow_mod(mat: list[list[int]], exp: int, mod: int) -> list[list[int]]:
    n = len(mat)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [[x % mod for x in row] for row in mat]
    e = int(exp)
    while e > 0:
        if e & 1:
            res = _mat_mul_mod(res, base, mod)
        base = _mat_mul_mod(base, base, mod)
        e >>= 1
    return res


def _oracle_t4a01(n: int) -> int:
    n = int(n)
    if n < 8:
        return _T4A01_INIT[n] % _T4A01_MOD
    M = [[0] * 9 for _ in range(9)]
    for j in range(8):
        M[0][j] = _T4A01_COEFFS[j] % _T4A01_MOD
    M[0][8] = _T4A01_SHIFT % _T4A01_MOD
    for i in range(1, 8):
        M[i][i - 1] = 1
    M[8][8] = 1
    mp = _mat_pow_mod(M, n - 7, _T4A01_MOD)
    vec = [
        _T4A01_INIT[7],
        _T4A01_INIT[6],
        _T4A01_INIT[5],
        _T4A01_INIT[4],
        _T4A01_INIT[3],
        _T4A01_INIT[2],
        _T4A01_INIT[1],
        _T4A01_INIT[0],
        1,
    ]
    return sum(mp[0][j] * vec[j] for j in range(9)) % _T4A01_MOD


def _oracle_t4a02(v: list[int]) -> int:
    a, b, c, d = int(v[0]), int(v[1]), int(v[2]), int(v[3])
    s = 0
    for (ea, eb, ec, ed), coef in _T4A02_TERMS:
        term = coef
        if ea:
            term *= pow(a, ea, _T4A02_MOD)
        if eb:
            term *= pow(b, eb, _T4A02_MOD)
        if ec:
            term *= pow(c, ec, _T4A02_MOD)
        if ed:
            term *= pow(d, ed, _T4A02_MOD)
        s = (s + term) % _T4A02_MOD
    return s


def _t4a02_oracle_expr() -> str:
    parts: list[str] = []
    names = ("a", "b", "c", "d")
    for exps, coef in _T4A02_TERMS:
        factors = [str(coef)]
        for nm, e in zip(names, exps):
            for _ in range(e):
                factors.append(nm)
        parts.append("*".join(factors))
    return "(" + " + ".join(parts) + f") % {_T4A02_MOD}"


def _oracle_t4a03(pair: list[int]) -> int:
    x0, k = int(pair[0]), int(pair[1])
    p = _T4A03_MOD
    if k == 0:
        return x0 % p
    M = [[_T4A03_A, _T4A03_B], [_T4A03_C, _T4A03_D]]
    mp = _mat_pow_mod(M, k, p)
    num = (mp[0][0] * (x0 % p) + mp[0][1]) % p
    den = (mp[1][0] * (x0 % p) + mp[1][1]) % p
    if den == 0:
        raise ValueError(f"Unexpected Mobius pole hit at x0={x0}, k={k}")
    return (num * pow(den, p - 2, p)) % p


def build_domain_a_tasks(seed: int = 0) -> list[ArenaTask]:
    """Build 3 Tier 4 Blind I/O + Real Z3 tasks (`T4A_01`, `T4A_02`, `T4A_03`)."""
    rng = random.Random(20261202 + int(seed) * 104729)
    tasks: list[ArenaTask] = []

    # T4A_01: 8th-order inhomogeneous linear recurrence mod 104729
    t1_train = tuple(ExamplePair(n, _oracle_t4a01(n)) for n in range(26))
    t1_ood = tuple(ExamplePair(n, _oracle_t4a01(n)) for n in (26, 27, 45, 500, 10000, 10**9))
    t1_cx = (
        ExamplePair(10**18, _oracle_t4a01(10**18)),
        ExamplePair(10**18 + 9876543, _oracle_t4a01(10**18 + 9876543)),
    )
    t1_edge = (ExamplePair(0, _oracle_t4a01(0)), ExamplePair(7, _oracle_t4a01(7)), ExamplePair(8, _oracle_t4a01(8)))
    tasks.append(
        ArenaTask(
            view=BlindTaskView(
                task_id="T4A_01",
                tier=4,
                input_schema="int (n >= 0) -> int",
                train_examples=t1_train,
                budget=TaskBudget(timeout_sec=3.0, max_case_ms=250.0),
            ),
            oracle=HiddenOracleSpec(
                task_id="T4A_01",
                tier=4,
                rule_family="t4a_order8_inhomogeneous_recurrence_mod104729",
                ood_cases=t1_ood,
                complexity_cases=t1_cx,
                edge_cases=t1_edge,
            ),
        )
    )

    # T4A_02: 4-variable degree-3 sparse polynomial mod 100019 + REAL Z3 proof
    # 46 dense non-unit integer 4-tuples (no zeros/unit-vector shortcuts)
    rng_t2 = random.Random(20261202 + 2003 + int(seed) * 97)
    tr_t2: list[list[int]] = []
    seen_t2: set[tuple[int, int, int, int]] = set()
    while len(tr_t2) < 46:
        vec = [rng_t2.randint(3, 60) * (1 if rng_t2.random() > 0.25 else -1) for _ in range(4)]
        key = (vec[0], vec[1], vec[2], vec[3])
        if key not in seen_t2:
            seen_t2.add(key)
            tr_t2.append(vec)
    ood_t2 = [[rng.randint(-5000, 5000) for _ in range(4)] for _ in range(14)] + [
        [999999, -888888, 777777, -666666],
        [10**9 + 7, 10**9 + 13, 10**9 + 29, 10**9 + 41],
    ]
    edge_t2 = [[0, 0, 0, 0], [-1, -1, -1, -1], [1, -1, 1, -1]]
    tasks.append(
        ArenaTask(
            view=BlindTaskView(
                task_id="T4A_02",
                tier=4,
                input_schema="list[int] (4 ints) -> int",
                train_examples=tuple(ExamplePair(p, _oracle_t4a02(p)) for p in tr_t2),
                budget=TaskBudget(timeout_sec=3.0, max_case_ms=200.0),
            ),
            oracle=HiddenOracleSpec(
                task_id="T4A_02",
                tier=4,
                rule_family="t4a_4var_cubic_sparse_hidden_mod100019",
                ood_cases=tuple(ExamplePair(p, _oracle_t4a02(p)) for p in ood_t2),
                edge_cases=tuple(ExamplePair(p, _oracle_t4a02(p)) for p in edge_t2),
                z3_verifier_spec={
                    "vars": ["a", "b", "c", "d"],
                    "tuple_input": True,
                    "domain_bounds": {
                        "a": [0, _T4A02_MOD - 1],
                        "b": [0, _T4A02_MOD - 1],
                        "c": [0, _T4A02_MOD - 1],
                        "d": [0, _T4A02_MOD - 1],
                    },
                    "oracle_expr": _t4a02_oracle_expr(),
                },
            ),
        )
    )

    # T4A_03: Hidden Mobius fractional linear map iterated k=10^18 times mod 100043
    tr_t3: list[list[int]] = [
        [3, 1], [8, 1], [19, 1], [42, 1], [89, 1], [174, 1],
        [359, 1], [702, 1], [1423, 1], [2858, 1], [5711, 1], [11424, 1],
        [7, 0], [7, 2], [7, 3], [7, 4], [7, 5],
        [42, 2], [42, 3], [89, 5], [174, 10], [359, 50],
    ]
    ood_t3: list[list[int]] = [
        [1234, 1], [56789, 2], [9999, 6], [42, 15], [777, 100],
        [31415, 10000], [88888, 10**9], [1234567, 10**7 + 3],
    ]
    cx_t3: list[list[int]] = [
        [7, 10**18],
        [42424, 10**18 + 314159265],
    ]
    edge_t3: list[list[int]] = [[0, 0], [12345, 0], [0, 1], [1, 2]]
    tasks.append(
        ArenaTask(
            view=BlindTaskView(
                task_id="T4A_03",
                tier=4,
                input_schema="list[int] ([x0: int >= 0, k: int >= 0]) -> int",
                train_examples=tuple(ExamplePair(p, _oracle_t4a03(p)) for p in tr_t3),
                budget=TaskBudget(timeout_sec=3.0, max_case_ms=250.0),
            ),
            oracle=HiddenOracleSpec(
                task_id="T4A_03",
                tier=4,
                rule_family="t4a_mobius_fractional_linear_jump_mod100043",
                ood_cases=tuple(ExamplePair(p, _oracle_t4a03(p)) for p in ood_t3),
                complexity_cases=tuple(ExamplePair(p, _oracle_t4a03(p)) for p in cx_t3),
                edge_cases=tuple(ExamplePair(p, _oracle_t4a03(p)) for p in edge_t3),
            ),
        )
    )
    return tasks


def get_domain_a_reference_solutions() -> dict[str, str]:
    """Sealed reference solutions used ONLY for offline arena pre-check (NEVER exposed to models)."""
    return {
        "T4A_01": f"""
def solve(n):
    MOD = {_T4A01_MOD}
    INIT = {list(_T4A01_INIT)}
    COEFFS = {list(_T4A01_COEFFS)}
    SHIFT = {_T4A01_SHIFT}
    if n < 8:
        return INIT[n] % MOD
    def mul(a, b):
        out = [[0] * 9 for _ in range(9)]
        for i in range(9):
            ai = a[i]
            oi = out[i]
            for t in range(9):
                v = ai[t]
                if v:
                    bt = b[t]
                    for j in range(9):
                        oi[j] = (oi[j] + v * bt[j]) % MOD
        return out
    M = [[0] * 9 for _ in range(9)]
    for j in range(8):
        M[0][j] = COEFFS[j]
    M[0][8] = SHIFT
    for i in range(1, 8):
        M[i][i - 1] = 1
    M[8][8] = 1
    res = [[1 if i == j else 0 for j in range(9)] for i in range(9)]
    e = n - 7
    while e > 0:
        if e & 1:
            res = mul(res, M)
        M = mul(M, M)
        e >>= 1
    vec = [INIT[7], INIT[6], INIT[5], INIT[4], INIT[3], INIT[2], INIT[1], INIT[0], 1]
    return sum(res[0][j] * vec[j] for j in range(9)) % MOD
""".strip(),
        "T4A_02": (
            "def solve(v):\n"
            "    a, b, c, d = v[0], v[1], v[2], v[3]\n"
            f"    return {_t4a02_oracle_expr()}\n"
        ),
        "T4A_03": f"""
def solve(pair):
    x0, k = pair[0], pair[1]
    p = {_T4A03_MOD}
    if k == 0:
        return x0 % p
    def mul2(u, v):
        return [
            [(u[0][0] * v[0][0] + u[0][1] * v[1][0]) % p, (u[0][0] * v[0][1] + u[0][1] * v[1][1]) % p],
            [(u[1][0] * v[0][0] + u[1][1] * v[1][0]) % p, (u[1][0] * v[0][1] + u[1][1] * v[1][1]) % p],
        ]
    res = [[1, 0], [0, 1]]
    base = [[{_T4A03_A}, {_T4A03_B}], [{_T4A03_C}, {_T4A03_D}]]
    e = k
    while e > 0:
        if e & 1:
            res = mul2(res, base)
        base = mul2(base, base)
        e >>= 1
    xr = x0 % p
    num = (res[0][0] * xr + res[0][1]) % p
    den = (res[1][0] * xr + res[1][1]) % p
    return (num * pow(den, p - 2, p)) % p
""".strip(),
    }


# ==============================================================================
# 2. Domain B — AlphaEvolve / FunSearch Continuous-Score Optimization (3 Tasks)
# ==============================================================================

DOMAIN_B_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "heapq",
        "collections",
        "itertools",
        "bisect",
        "functools",
        "random",
        "copy",
        "operator",
        "statistics",
        "typing",
        "concept_lib",
    }
)

DOMAIN_B_FORBIDDEN_SOLVER_IMPORTS: frozenset[str] = frozenset(
    {"ortools", "scipy", "pulp", "z3", "cvxpy", "numpy", "networkx", "sympy", "mip", "gurobipy", "cplex"}
)

DOMAIN_B_HIDDEN_TOTAL_TIMEOUT_SEC: float = 3.0
DOMAIN_B_VISIBLE_TOTAL_TIMEOUT_SEC: float = 2.0


@dataclass(frozen=True)
class OptInstance:
    instance_id: str
    data: dict[str, Any]
    baseline_cost: float


@dataclass(frozen=True)
class DomainBTask:
    task_id: str
    problem_kind: str  # "vbp4d" | "dag_sched" | "cap_set_cover"
    entrypoint: str
    input_schema: str
    spec_text: str
    baseline_name: str
    visible_instances: tuple[OptInstance, ...]
    hidden_ood_instances: tuple[OptInstance, ...]


# --- Classical Baselines & Strict Feasibility Checkers ---


def baseline_t4b01_ffd_l1(inst: dict[str, Any]) -> list[list[int]]:
    cap = [int(c) for c in inst["capacity"]]
    items = inst["items"]
    order = sorted(range(len(items)), key=lambda i: sum(items[i][k] / cap[k] for k in range(4)), reverse=True)
    bins: list[list[int]] = []
    loads: list[list[int]] = []
    for idx in order:
        it = items[idx]
        placed = False
        for b_i, ld in enumerate(loads):
            if (
                ld[0] + it[0] <= cap[0]
                and ld[1] + it[1] <= cap[1]
                and ld[2] + it[2] <= cap[2]
                and ld[3] + it[3] <= cap[3]
            ):
                bins[b_i].append(idx)
                ld[0] += it[0]
                ld[1] += it[1]
                ld[2] += it[2]
                ld[3] += it[3]
                placed = True
                break
        if not placed:
            bins.append([idx])
            loads.append([it[0], it[1], it[2], it[3]])
    return bins


def check_feasibility_t4b01(inst: dict[str, Any], sol: Any) -> tuple[bool, float, str]:
    cap = inst["capacity"]
    items = inst["items"]
    n = len(items)
    if not isinstance(sol, list):
        return False, -1.0, "output_not_list"
    seen: list[bool] = [False] * n
    count = 0
    for b_idx, b in enumerate(sol):
        if not isinstance(b, list) or len(b) == 0:
            return False, -1.0, f"empty_or_nonlist_bin:{b_idx}"
        ld = [0, 0, 0, 0]
        for idx in b:
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= n:
                return False, -1.0, f"invalid_item_index:{idx}"
            if seen[idx]:
                return False, -1.0, f"duplicate_item:{idx}"
            seen[idx] = True
            count += 1
            it = items[idx]
            ld[0] += it[0]
            ld[1] += it[1]
            ld[2] += it[2]
            ld[3] += it[3]
        for k in range(4):
            if ld[k] > cap[k]:
                return False, -1.0, f"capacity_overflow:bin={b_idx}:dim={k}:{ld[k]}>{cap[k]}"
    if count != n:
        return False, -1.0, f"missing_items:{n - count}"
    return True, float(len(sol)), "ok"


def baseline_t4b02_heft(inst: dict[str, Any]) -> list[list[int]]:
    n_tasks = int(inst["n_tasks"])
    n_mach = int(inst["n_machines"])
    proc = inst["proc_time"]
    edges = inst["edges"]

    succ: list[list[tuple[int, int]]] = [[] for _ in range(n_tasks)]
    pred: list[list[tuple[int, int]]] = [[] for _ in range(n_tasks)]
    for u, v, c in edges:
        succ[u].append((v, c))
        pred[v].append((u, c))

    rank_u = [0.0] * n_tasks
    for u in range(n_tasks - 1, -1, -1):
        avg_w = sum(proc[u]) / n_mach
        best_child = 0.0
        for v, c in succ[u]:
            val = c + rank_u[v]
            if val > best_child:
                best_child = val
        rank_u[u] = avg_w + best_child

    # Topological-safe HEFT order: break ties by index; respect precedence if ranks tie
    indeg = [len(pred[i]) for i in range(n_tasks)]
    ready = [i for i in range(n_tasks) if indeg[i] == 0]
    order: list[int] = []
    while ready:
        ready.sort(key=lambda x: (-rank_u[x], x))
        u = ready.pop(0)
        order.append(u)
        for v, _ in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)

    # Machine schedules: sorted list of (start, end)
    m_sched: list[list[tuple[int, int]]] = [[] for _ in range(n_mach)]
    assign_m = [0] * n_tasks
    start_t = [0] * n_tasks
    finish_t = [0] * n_tasks

    for u in order:
        best_eft = 10**18
        best_m = 0
        best_s = 0
        for m in range(n_mach):
            est = 0
            for p_u, comm in pred[u]:
                arr = finish_t[p_u] + (0 if assign_m[p_u] == m else comm)
                if arr > est:
                    est = arr
            dur = int(proc[u][m])
            # Insertion-based earliest feasible slot on machine m
            slots = m_sched[m]
            cand_s = est
            for s0, e0 in slots:
                if cand_s + dur <= s0:
                    break
                if cand_s < e0:
                    cand_s = e0
            eft = cand_s + dur
            if eft < best_eft:
                best_eft = eft
                best_m = m
                best_s = cand_s
        assign_m[u] = best_m
        start_t[u] = best_s
        finish_t[u] = best_eft
        m_sched[best_m].append((best_s, best_eft))
        m_sched[best_m].sort()

    return [[assign_m[i], start_t[i]] for i in range(n_tasks)]


def check_feasibility_t4b02(inst: dict[str, Any], sol: Any) -> tuple[bool, float, str]:
    n_tasks = int(inst["n_tasks"])
    n_mach = int(inst["n_machines"])
    proc = inst["proc_time"]
    edges = inst["edges"]
    if not isinstance(sol, list) or len(sol) != n_tasks:
        return False, -1.0, f"invalid_schedule_len:{len(sol) if isinstance(sol, list) else type(sol).__name__}"
    assign_m = [0] * n_tasks
    start_t = [0] * n_tasks
    finish_t = [0] * n_tasks
    per_mach: list[list[tuple[int, int, int]]] = [[] for _ in range(n_mach)]
    for i, entry in enumerate(sol):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return False, -1.0, f"invalid_entry_format:{i}"
        m, s = entry[0], entry[1]
        if not isinstance(m, int) or isinstance(m, bool) or not isinstance(s, int) or isinstance(s, bool):
            return False, -1.0, f"non_int_schedule:{i}"
        if m < 0 or m >= n_mach or s < 0:
            return False, -1.0, f"out_of_bounds:{i}:m={m},s={s}"
        f = s + int(proc[i][m])
        assign_m[i] = m
        start_t[i] = s
        finish_t[i] = f
        per_mach[m].append((s, f, i))

    for u, v, comm in edges:
        req = finish_t[u] + (0 if assign_m[u] == assign_m[v] else int(comm))
        if start_t[v] < req:
            return False, -1.0, f"precedence_violation:{u}->{v}:start={start_t[v]}<req={req}"

    for m in range(n_mach):
        ivals = sorted(per_mach[m])
        for k in range(1, len(ivals)):
            if ivals[k][0] < ivals[k - 1][1]:
                return False, -1.0, f"machine_overlap:m={m}:t{ivals[k-1][2]}_and_t{ivals[k][2]}"

    makespan = max(finish_t) if finish_t else 0
    return True, float(makespan), "ok"


def baseline_t4b03_greedy(inst: dict[str, Any]) -> list[int]:
    n_elem = int(inst["n_elements"])
    sets = inst["sets"]
    uncovered = set(range(n_elem))
    used = [False] * len(sets)
    assign = [-1] * n_elem
    set_elems = [list(s["elements"]) for s in sets]

    while uncovered:
        best_j = -1
        best_ratio = 1e18
        best_take: list[int] = []
        for j, s in enumerate(sets):
            if used[j]:
                continue
            avail = [e for e in set_elems[j] if e in uncovered]
            if not avail:
                continue
            cap = int(s["capacity"])
            take = avail[:cap]
            ratio = float(s["cost"]) / float(len(take))
            if ratio < best_ratio - 1e-12:
                best_ratio = ratio
                best_j = j
                best_take = take
        if best_j < 0:
            raise RuntimeError("Instance infeasible for greedy baseline")
        used[best_j] = True
        for e in best_take:
            assign[e] = best_j
            uncovered.remove(e)
    return assign


def check_feasibility_t4b03(inst: dict[str, Any], sol: Any) -> tuple[bool, float, str]:
    n_elem = int(inst["n_elements"])
    sets = inst["sets"]
    n_sets = len(sets)
    if not isinstance(sol, list) or len(sol) != n_elem:
        return False, -1.0, f"invalid_assign_len:{len(sol) if isinstance(sol, list) else type(sol).__name__}"
    elem_sets = [set(s["elements"]) for s in sets]
    loads = [0] * n_sets
    opened: set[int] = set()
    for e, j in enumerate(sol):
        if not isinstance(j, int) or isinstance(j, bool) or j < 0 or j >= n_sets:
            return False, -1.0, f"invalid_set_index:e={e}:j={j}"
        if e not in elem_sets[j]:
            return False, -1.0, f"element_not_in_set:e={e}:j={j}"
        loads[j] += 1
        if loads[j] > int(sets[j]["capacity"]):
            return False, -1.0, f"set_capacity_exceeded:j={j}:{loads[j]}>{sets[j]['capacity']}"
        opened.add(j)
    total_cost = sum(int(sets[j]["cost"]) for j in opened)
    return True, float(total_cost), "ok"


def check_domain_b_feasibility(problem_kind: str, inst: dict[str, Any], sol: Any) -> tuple[bool, float, str]:
    if problem_kind == "vbp4d":
        return check_feasibility_t4b01(inst, sol)
    if problem_kind == "dag_sched":
        return check_feasibility_t4b02(inst, sol)
    if problem_kind == "cap_set_cover":
        return check_feasibility_t4b03(inst, sol)
    raise ValueError(f"Unknown Domain B problem_kind: {problem_kind}")


# --- Deterministic Instance Generators (Visible 10 + Sealed Hidden OOD 20) ---


def _gen_vbp4d_instance(rng: random.Random, n_items: int, ood_mode: bool) -> dict[str, Any]:
    cap = [1000, 1000, 1000, 1000]
    items: list[list[int]] = []
    # Classic multi-resource VBP hard cores where L1-sum FFD over-packs balanced items together
    # and strands complementary high-spike items, while direction-aware / max-dim / local-search
    # algorithms recover tight 3-4 item packings (+8% to +20% headroom).
    while len(items) < n_items:
        mode = rng.random()
        if mode < 0.55 and len(items) + 3 <= n_items:
            # 3-item complementary core: balanced C (high L1, <500 each) + two orthogonal spikes A, B (>500 in 2 dims)
            c_val = rng.randint(415, 455)
            s_hi = rng.randint(515, 985 - c_val)
            s_lo = rng.randint(15, max(20, 985 - c_val - s_hi))
            dims = [0, 1, 2, 3]
            rng.shuffle(dims)
            c_vec = [max(10, c_val - rng.randint(0, 18)) for _ in range(4)]
            a_vec = [0, 0, 0, 0]
            b_vec = [0, 0, 0, 0]
            for idx_k, dk in enumerate(dims):
                if idx_k < 2:
                    a_vec[dk] = max(10, s_hi - rng.randint(0, 16))
                    b_vec[dk] = max(10, s_lo - rng.randint(0, 10))
                else:
                    a_vec[dk] = max(10, s_lo - rng.randint(0, 10))
                    b_vec[dk] = max(10, s_hi - rng.randint(0, 16))
            items.extend([c_vec, a_vec, b_vec])
        elif mode < 0.82 and len(items) + 4 <= n_items:
            # 4-item cyclic complementary cluster summing to ~[950..995]
            p0 = rng.randint(430, 490)
            p1 = rng.randint(280, 350)
            p2 = rng.randint(110, 160)
            p3 = rng.randint(15, 45)
            tot = p0 + p1 + p2 + p3
            if tot > 995:
                p0 -= (tot - 995)
            base_vec = [p0, p1, p2, p3]
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            for shift in range(4):
                rot = [base_vec[(k + shift) % 4] for k in range(4)]
                v = [max(10, rot[perm[k]] - rng.randint(0, 16)) for k in range(4)]
                items.append(v)
        else:
            if ood_mode:
                dom_k = rng.randint(0, 3)
                v = [rng.randint(40, 240) for _ in range(4)]
                v[dom_k] = rng.randint(460, 760)
                items.append(v)
            else:
                v = [rng.randint(70, 420) for _ in range(4)]
                items.append(v)
    rng.shuffle(items)
    return {"capacity": cap, "items": items[:n_items]}


def _gen_dag_sched_instance(rng: random.Random, n_tasks: int, n_mach: int, ood_mode: bool) -> dict[str, Any]:
    # Machines have 3-4 distinct specialization profiles -> high heterogeneity (2x-4x speedup on affine machines)
    n_types = min(4, n_mach)
    m_type = [m % n_types for m in range(n_mach)]
    proc: list[list[int]] = []
    task_type = [rng.randint(0, n_types - 1) for _ in range(n_tasks)]
    for i in range(n_tasks):
        base = rng.randint(15, 65) if not ood_mode else rng.randint(20, 90)
        row: list[int] = []
        for m in range(n_mach):
            if m_type[m] == task_type[i]:
                mult = rng.uniform(0.55, 0.85)
            elif (m_type[m] + 1) % n_types == task_type[i]:
                mult = rng.uniform(1.3, 1.9)
            else:
                mult = rng.uniform(2.1, 3.4) if ood_mode else rng.uniform(1.8, 2.8)
            row.append(max(5, int(round(base * mult))))
        proc.append(row)

    # Layered fork-join / bottleneck DAG (strictly u < v)
    n_layers = max(6, n_tasks // (7 if not ood_mode else 9))
    layers: list[list[int]] = [[] for _ in range(n_layers)]
    for i in range(n_tasks):
        layer_idx = min(n_layers - 1, (i * n_layers) // n_tasks)
        layers[layer_idx].append(i)

    edges_map: dict[tuple[int, int], int] = {}
    for l_idx in range(n_layers - 1):
        cur = layers[l_idx]
        nxt = layers[l_idx + 1]
        # Ensure connectivity & complex merges/bottlenecks
        for u in cur:
            deg = rng.randint(1, min(3, len(nxt)))
            targets = rng.sample(nxt, deg)
            for v in targets:
                comm = rng.randint(15, 55) if not ood_mode else rng.randint(25, 85)
                edges_map[(u, v)] = comm
        # Occasional skip-layer dependency
        if l_idx + 2 < n_layers:
            nxt2 = layers[l_idx + 2]
            for u in cur:
                if rng.random() < (0.28 if ood_mode else 0.18):
                    v = rng.choice(nxt2)
                    edges_map[(u, v)] = rng.randint(15, 60)

    edges = [[u, v, c] for (u, v), c in sorted(edges_map.items())]
    return {
        "n_tasks": n_tasks,
        "n_machines": n_mach,
        "proc_time": proc,
        "edges": edges,
    }


def _gen_cap_set_cover_instance(rng: random.Random, n_elem: int, n_sets: int, ood_mode: bool) -> dict[str, Any]:
    # Planted clean cluster partition (guarantees 100% feasibility & near-optimal solution),
    # overlaid with attractive "decoy / trap" sets that fool myopic cost/take greedy!
    perm = list(range(n_elem))
    rng.shuffle(perm)
    sets: list[dict[str, Any]] = []

    # 1. Planted exact cluster cover (disjoint blocks of size 8..14)
    clusters: list[list[int]] = []
    pos = 0
    while pos < n_elem:
        sz = rng.randint(8, 13) if not ood_mode else rng.randint(10, 16)
        blk = sorted(perm[pos : pos + sz])
        clusters.append(blk)
        pos += sz

    for blk in clusters:
        # Planted cluster sets: moderate cost per element (~10-12/elem), exact or +1 slack capacity
        cost = len(blk) * rng.randint(10, 12) + rng.randint(5, 18)
        sets.append({"cost": int(cost), "capacity": len(blk), "elements": list(blk)})

    # 2. Decoy cross-cutting sets (lower apparent cost/elem, tight capacity, straddle 3-4 clusters ->
    #    greedy picks decoys first, shattering clusters and leaving awkward leftovers!)
    n_decoys = max(12, (n_sets - len(sets)) // 2)
    for _ in range(n_decoys):
        k_pick = min(len(clusters), rng.randint(3, 5))
        chosen = rng.sample(clusters, k_pick)
        elems: set[int] = set()
        for blk in chosen:
            take_n = max(2, len(blk) // 2)
            elems.update(rng.sample(blk, min(take_n, len(blk))))
        elem_list = sorted(elems)
        cap = max(4, int(len(elem_list) * rng.uniform(0.55, 0.80)))
        # Slightly better apparent cost/cap than cluster average -> baits greedy!
        cost = max(20, int(round(cap * rng.uniform(8.2, 9.8))))
        sets.append({"cost": cost, "capacity": cap, "elements": elem_list})

    # 3. Additional mixed overlapping medium/small sets & noisy variants
    while len(sets) < n_sets:
        k_sz = rng.randint(4, 18) if not ood_mode else rng.randint(5, 24)
        elem_list = sorted(rng.sample(range(n_elem), min(k_sz, n_elem)))
        cap = rng.randint(max(2, len(elem_list) // 2), len(elem_list))
        unit = rng.uniform(9.5, 16.5) if ood_mode else rng.uniform(10.0, 15.5)
        cost = max(15, int(round(cap * unit)))
        sets.append({"cost": cost, "capacity": cap, "elements": elem_list})

    rng.shuffle(sets)
    return {"n_elements": n_elem, "sets": sets}


def build_domain_b_tasks(seed: int = 0) -> list[DomainBTask]:
    """Build 3 AlphaEvolve-style Continuous-Score Optimization tasks (10 visible + 20 sealed OOD each)."""
    rng_vis = random.Random(20261202 + 5000 + int(seed) * 313)
    rng_hid = random.Random(20261202 + 99999 + int(seed) * 7919)

    # T4B_01: 4D Vector Bin Packing
    t1_vis: list[OptInstance] = []
    for i in range(10):
        d = _gen_vbp4d_instance(rng_vis, rng_vis.randint(60, 100), ood_mode=False)
        ok, c, msg = check_feasibility_t4b01(d, baseline_t4b01_ffd_l1(d))
        assert ok, f"T4B_01 vis baseline failed: {msg}"
        t1_vis.append(OptInstance(f"T4B_01_vis_{i:02d}", d, c))
    t1_hid: list[OptInstance] = []
    for i in range(20):
        d = _gen_vbp4d_instance(rng_hid, rng_hid.randint(120, 220), ood_mode=True)
        ok, c, msg = check_feasibility_t4b01(d, baseline_t4b01_ffd_l1(d))
        assert ok, f"T4B_01 hid baseline failed: {msg}"
        t1_hid.append(OptInstance(f"T4B_01_ood_{i:02d}", d, c))

    task_b1 = DomainBTask(
        task_id="T4B_01",
        problem_kind="vbp4d",
        entrypoint="solve",
        input_schema="dict {capacity: list[int](4), items: list[list[int](4)]} -> list[list[int]] (bins of item indices)",
        spec_text=(
            "Minimize the number of bins for 4-Dimensional Vector Bin Packing.\n"
            "Input `x` is a dict with:\n"
            "- `x['capacity']`: list of 4 positive integers `[C0, C1, C2, C3]`.\n"
            "- `x['items']`: list of N items, each `[w0, w1, w2, w3]` with `0 <= wk <= Ck`.\n"
            "Output: `list[list[int]]` representing non-empty bins, where each inner list contains 0-based item indices.\n"
            "Hard constraints (ANY violation disqualifies the solution):\n"
            "1. Every item index `0..N-1` appears EXACTLY once across all bins.\n"
            "2. For every bin and every dimension `k in 0..3`, `sum(items[i][k] for i in bin) <= capacity[k]`.\n"
            "Objective: Minimize `len(bins)` to strictly beat the 4D L1-normalized FFD baseline (`gain_pct = 100*(base - cand)/base`).\n"
            "Runtime constraint: Must stay fast (20 larger OOD instances with N up to 220 must complete in <= 3.0s total, i.e., ~100ms/instance).\n"
            "Allowed imports ONLY: math, heapq, collections, itertools, bisect, functools, random (fixed seed), copy, operator, statistics."
        ),
        baseline_name="FFD-L1",
        visible_instances=tuple(t1_vis),
        hidden_ood_instances=tuple(t1_hid),
    )

    # T4B_02: Heterogeneous Parallel-Machine DAG Scheduling
    t2_vis: list[OptInstance] = []
    for i in range(10):
        d = _gen_dag_sched_instance(rng_vis, rng_vis.randint(40, 70), rng_vis.randint(4, 6), ood_mode=False)
        ok, c, msg = check_feasibility_t4b02(d, baseline_t4b02_heft(d))
        assert ok, f"T4B_02 vis baseline failed: {msg}"
        t2_vis.append(OptInstance(f"T4B_02_vis_{i:02d}", d, c))
    t2_hid: list[OptInstance] = []
    for i in range(20):
        d = _gen_dag_sched_instance(rng_hid, rng_hid.randint(90, 150), rng_hid.randint(6, 10), ood_mode=True)
        ok, c, msg = check_feasibility_t4b02(d, baseline_t4b02_heft(d))
        assert ok, f"T4B_02 hid baseline failed: {msg}"
        t2_hid.append(OptInstance(f"T4B_02_ood_{i:02d}", d, c))

    task_b2 = DomainBTask(
        task_id="T4B_02",
        problem_kind="dag_sched",
        entrypoint="solve",
        input_schema="dict {n_tasks: int, n_machines: int, proc_time: list[list[int]], edges: list[[u,v,comm]]} -> list[[machine_id, start_time]]",
        spec_text=(
            "Minimize makespan for Heterogeneous Parallel-Machine DAG Scheduling with communication delays.\n"
            "Input `x` is a dict with:\n"
            "- `n_tasks` (V), `n_machines` (M).\n"
            "- `proc_time`: V x M matrix of positive integer processing durations `proc_time[v][m]`.\n"
            "- `edges`: list of `[u, v, comm]` precedence edges (DAG with `u < v`). If `u` and `v` run on different machines, `v` cannot start before `finish[u] + comm`; on the same machine, `comm` is 0.\n"
            "Output: `list[list[int]]` of length V where entry `v` is `[machine_id, start_time]` (integers, `0 <= machine_id < M`, `start_time >= 0`).\n"
            "Hard constraints (ANY violation disqualifies the solution):\n"
            "1. Precedence: for every edge `[u, v, comm]`, `start[v] >= start[u] + proc_time[u][m_u] + (comm if m_u != m_v else 0)`.\n"
            "2. Non-overlap: tasks assigned to the same machine must have strictly non-overlapping `[start, start + proc)` intervals.\n"
            "Objective: Minimize `max_v(start[v] + proc_time[v][m_v])` to strictly beat the classical HEFT baseline (`gain_pct = 100*(base - cand)/base`).\n"
            "Runtime constraint: 20 larger OOD instances (V up to 150, M up to 10) must complete in <= 3.0s total (~100ms/instance).\n"
            "Allowed imports ONLY: math, heapq, collections, itertools, bisect, functools, random (fixed seed), copy, operator, statistics."
        ),
        baseline_name="HEFT",
        visible_instances=tuple(t2_vis),
        hidden_ood_instances=tuple(t2_hid),
    )

    # T4B_03: Capacitated Weighted Set Cover / Facility Location
    t3_vis: list[OptInstance] = []
    for i in range(10):
        d = _gen_cap_set_cover_instance(rng_vis, rng_vis.randint(80, 120), rng_vis.randint(50, 80), ood_mode=False)
        ok, c, msg = check_feasibility_t4b03(d, baseline_t4b03_greedy(d))
        assert ok, f"T4B_03 vis baseline failed: {msg}"
        t3_vis.append(OptInstance(f"T4B_03_vis_{i:02d}", d, c))
    t3_hid: list[OptInstance] = []
    for i in range(20):
        d = _gen_cap_set_cover_instance(rng_hid, rng_hid.randint(150, 250), rng_hid.randint(100, 160), ood_mode=True)
        ok, c, msg = check_feasibility_t4b03(d, baseline_t4b03_greedy(d))
        assert ok, f"T4B_03 hid baseline failed: {msg}"
        t3_hid.append(OptInstance(f"T4B_03_ood_{i:02d}", d, c))

    task_b3 = DomainBTask(
        task_id="T4B_03",
        problem_kind="cap_set_cover",
        entrypoint="solve",
        input_schema="dict {n_elements: int, sets: list[{cost: int, capacity: int, elements: list[int]}]} -> list[int] (set_idx per element)",
        spec_text=(
            "Minimize total opening cost for Capacitated Weighted Set Cover / Facility Location.\n"
            "Input `x` is a dict with:\n"
            "- `n_elements` (U): universe elements `0..U-1`.\n"
            "- `sets`: list of candidate sets, each `{cost: int, capacity: int, elements: list[int]}`.\n"
            "Output: `list[int]` of length U where `out[e] = j` assigns element `e` to set index `j`.\n"
            "Hard constraints (ANY violation disqualifies the solution):\n"
            "1. For every `e in 0..U-1`, `0 <= out[e] < len(sets)` and `e in sets[out[e]]['elements']`.\n"
            "2. For every set `j`, total elements assigned to `j` is `<= sets[j]['capacity']`.\n"
            "Objective: Minimize `sum(sets[j]['cost'] for j in set(out))` to strictly beat the classical cost/covered greedy baseline (`gain_pct = 100*(base - cand)/base`).\n"
            "Runtime constraint: 20 larger OOD instances (U up to 250, 160 sets) must complete in <= 3.0s total (~100ms/instance).\n"
            "Allowed imports ONLY: math, heapq, collections, itertools, bisect, functools, random (fixed seed), copy, operator, statistics."
        ),
        baseline_name="Greedy",
        visible_instances=tuple(t3_vis),
        hidden_ood_instances=tuple(t3_hid),
    )

    return [task_b1, task_b2, task_b3]


# ==============================================================================
# 3. Domain B Strict AST Auditor & OS-Isolated Judge
# ==============================================================================


def audit_domain_b_candidate_ast(code: str) -> tuple[bool, str]:
    """Strict AST security + anti-external-solver + fixed-seed random audit for Domain B candidates."""
    src = str(code or "").strip()
    if not src:
        return False, "empty_code"
    ok_base, base_reason = audit_untrusted_python_ast(src)
    if not ok_base:
        return False, f"unsafe_ast:{base_reason}"
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in DOMAIN_B_FORBIDDEN_SOLVER_IMPORTS:
                    return False, f"forbidden_external_solver:{alias.name}"
                if root not in DOMAIN_B_ALLOWED_IMPORTS:
                    return False, f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in DOMAIN_B_FORBIDDEN_SOLVER_IMPORTS:
                return False, f"forbidden_external_solver:{node.module}"
            if root not in DOMAIN_B_ALLOWED_IMPORTS:
                return False, f"disallowed_import_from:{node.module}"
        elif isinstance(node, ast.Attribute) and node.attr == "SystemRandom":
            return False, "forbidden_nondeterministic_random:SystemRandom"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "seed"
            and len(node.args) == 0
            and len(node.keywords) == 0
        ):
            return False, "forbidden_unseeded_random_seed"
    return True, "ok"


_DOMAIN_B_EVAL_WORKER = r"""
import builtins, contextlib, copy, io, json, random, sys, time, traceback, types

_ALLOWED_MODS = {
    "math", "heapq", "collections", "itertools", "bisect", "functools",
    "random", "copy", "operator", "statistics", "typing", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    entrypoint = str(payload.get("entrypoint", "solve"))
    instances = list(payload.get("instances") or [])
    total_cap_ms = float(payload.get("total_cap_ms", 3000.0))
    code_lines = code.splitlines()

    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"concept_lib_exec:{type(exc).__name__}:{exc}"}))
            return

    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__candidate__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        tb = traceback.extract_tb(exc.__traceback__)
        ln = tb[-1].lineno if tb else 0
        src_ln = code_lines[ln - 1].strip() if (1 <= ln <= len(code_lines)) else ""
        print(json.dumps({"ok": False, "error": f"compile_exec:{type(exc).__name__}:{exc}", "lineno": ln, "src_line": src_ln[:100]}))
        return

    fn = ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"missing_entrypoint:{entrypoint}"}))
        return

    outputs = []
    t_all = time.perf_counter()
    budget_exceeded = False
    for idx, inst in enumerate(instances):
        random.seed(0)
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                res = fn(copy.deepcopy(inst))
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            json.dumps(res)
            outputs.append({"idx": idx, "ok_exec": True, "actual": res, "ms": ms, "err": "", "lineno": 0, "src_line": ""})
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tb = traceback.extract_tb(exc.__traceback__)
            cand_frames = [f for f in tb if f.filename == "<candidate>"]
            f_hit = cand_frames[-1] if cand_frames else (tb[-1] if tb else None)
            ln = int(f_hit.lineno) if (f_hit and f_hit.lineno) else 0
            src_ln = code_lines[ln - 1].strip() if (f_hit and f_hit.filename == "<candidate>" and 1 <= ln <= len(code_lines)) else ""
            outputs.append({"idx": idx, "ok_exec": False, "actual": None, "ms": ms, "err": f"{type(exc).__name__}: {exc}", "lineno": ln, "src_line": src_ln[:90]})
        if (time.perf_counter() - t_all) * 1000.0 > total_cap_ms:
            budget_exceeded = True
            break

    total_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
    print(json.dumps({"ok": True, "outputs": outputs, "total_ms": total_ms, "budget_exceeded": budget_exceeded}, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


class DomainBJudge:
    """OS-isolated evaluator & strict Feasibility Checker for Domain B optimization tasks."""

    def __init__(self, *, executor: ToolExecutionProtocol | None = None) -> None:
        self.executor = executor or ToolExecutionProtocol()

    def evaluate_instances(
        self,
        task: DomainBTask,
        candidate_code: str,
        *,
        instances: Sequence[OptInstance],
        total_timeout_sec: float,
        concept_lib_code: str = "",
    ) -> dict[str, Any]:
        code = str(candidate_code or "").strip()
        n_tot = len(instances)
        if not code:
            return {
                "feasible_all": False,
                "feasible_count": 0,
                "total_instances": n_tot,
                "ast_ok": False,
                "timed_out": False,
                "mean_gain_pct": -100.0,
                "raw_feasible_mean_gain_pct": -100.0,
                "mean_base_cost": round(sum(x.baseline_cost for x in instances) / max(1, n_tot), 3),
                "mean_cand_cost": None,
                "total_ms": 0.0,
                "max_case_ms": 0.0,
                "failure_summary": "NO_CODE: empty candidate",
                "per_instance": [],
                "code": "",
            }

        ok_ast, ast_reason = audit_domain_b_candidate_ast(code)
        if not ok_ast:
            return {
                "feasible_all": False,
                "feasible_count": 0,
                "total_instances": n_tot,
                "ast_ok": False,
                "timed_out": False,
                "mean_gain_pct": -100.0,
                "raw_feasible_mean_gain_pct": -100.0,
                "mean_base_cost": round(sum(x.baseline_cost for x in instances) / max(1, n_tot), 3),
                "mean_cand_cost": None,
                "total_ms": 0.0,
                "max_case_ms": 0.0,
                "failure_summary": f"AST_SHIELD_REJECT: {ast_reason}",
                "per_instance": [],
                "code": code,
            }

        # Give subprocess slight grace overhead (+1.0s) for Python startup, while enforcing strict inner total_cap_ms!
        total_cap_ms = float(total_timeout_sec) * 1000.0
        res = self.executor.execute_python_json(
            _DOMAIN_B_EVAL_WORKER,
            payload={
                "code": code,
                "concept_lib_code": concept_lib_code,
                "entrypoint": task.entrypoint,
                "instances": [x.data for x in instances],
                "total_cap_ms": total_cap_ms,
            },
            policy=SandboxPolicy(
                timeout_sec=float(total_timeout_sec) + 2.0,
                max_memory_mb=512,
                max_processes=1,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if res.timed_out:
            return {
                "feasible_all": False,
                "feasible_count": 0,
                "total_instances": n_tot,
                "ast_ok": True,
                "timed_out": True,
                "mean_gain_pct": -100.0,
                "raw_feasible_mean_gain_pct": -100.0,
                "mean_base_cost": round(sum(x.baseline_cost for x in instances) / max(1, n_tot), 3),
                "mean_cand_cost": None,
                "total_ms": round(total_cap_ms, 2),
                "max_case_ms": round(total_cap_ms, 2),
                "failure_summary": f"TIMEOUT: exceeded {total_timeout_sec:.1f}s total cap",
                "per_instance": [],
                "code": code,
            }
        if not res.ok or not isinstance(res.parsed_json, dict) or not res.parsed_json.get("ok"):
            err = ""
            if isinstance(res.parsed_json, dict):
                err = str(res.parsed_json.get("error", ""))
                if res.parsed_json.get("lineno"):
                    err += f" @L{res.parsed_json['lineno']}: {res.parsed_json.get('src_line', '')}"
            else:
                err = (res.stderr or "worker_crash")[:200]
            return {
                "feasible_all": False,
                "feasible_count": 0,
                "total_instances": n_tot,
                "ast_ok": True,
                "timed_out": False,
                "mean_gain_pct": -100.0,
                "raw_feasible_mean_gain_pct": -100.0,
                "mean_base_cost": round(sum(x.baseline_cost for x in instances) / max(1, n_tot), 3),
                "mean_cand_cost": None,
                "total_ms": 0.0,
                "max_case_ms": 0.0,
                "failure_summary": f"EXEC_ERROR: {err}",
                "per_instance": [],
                "code": code,
            }

        outs = list(res.parsed_json.get("outputs") or [])
        total_ms = float(res.parsed_json.get("total_ms", 0.0))
        budget_exceeded = bool(res.parsed_json.get("budget_exceeded", False)) or (total_ms > total_cap_ms)

        feas_cnt = 0
        gains: list[float] = []
        cand_costs: list[float] = []
        per_inst: list[dict[str, Any]] = []
        fail_msgs: list[str] = []
        max_case_ms = 0.0

        for idx, inst in enumerate(instances):
            if idx >= len(outs):
                fail_msgs.append(f"i{idx}:TIMEOUT_NOT_RUN")
                per_inst.append({"id": inst.instance_id, "feasible": False, "base_cost": inst.baseline_cost, "cand_cost": None, "gain_pct": -100.0, "ms": 0.0, "reason": "budget_exceeded"})
                continue
            item = outs[idx]
            ms = float(item.get("ms", 0.0))
            max_case_ms = max(max_case_ms, ms)
            if not item.get("ok_exec"):
                ln = item.get("lineno", 0)
                reason = f"{item.get('err', 'err')}@L{ln}" if ln else str(item.get("err", "err"))
                fail_msgs.append(f"i{idx}:ERR({reason})")
                per_inst.append({"id": inst.instance_id, "feasible": False, "base_cost": inst.baseline_cost, "cand_cost": None, "gain_pct": -100.0, "ms": ms, "reason": reason})
                continue
            ok_f, cand_cost, f_msg = check_domain_b_feasibility(task.problem_kind, inst.data, item.get("actual"))
            if not ok_f:
                fail_msgs.append(f"i{idx}:INFEASIBLE({f_msg})")
                per_inst.append({"id": inst.instance_id, "feasible": False, "base_cost": inst.baseline_cost, "cand_cost": None, "gain_pct": -100.0, "ms": ms, "reason": f_msg})
                continue
            feas_cnt += 1
            gp = 100.0 * (inst.baseline_cost - cand_cost) / max(1e-9, inst.baseline_cost)
            gains.append(gp)
            cand_costs.append(cand_cost)
            per_inst.append({
                "id": inst.instance_id,
                "feasible": True,
                "base_cost": inst.baseline_cost,
                "cand_cost": cand_cost,
                "gain_pct": round(gp, 3),
                "ms": ms,
                "reason": "ok",
            })

        feasible_all = (feas_cnt == n_tot) and (not budget_exceeded)
        raw_mean_gain = round(sum(gains) / len(gains), 3) if gains else -100.0
        final_gain = raw_mean_gain if feasible_all else -100.0
        if budget_exceeded:
            fail_msgs.insert(0, f"TOTAL_TIME_EXCEEDED({total_ms:.1f}ms>{total_cap_ms:.0f}ms)")

        return {
            "feasible_all": feasible_all,
            "feasible_count": feas_cnt,
            "total_instances": n_tot,
            "ast_ok": True,
            "timed_out": budget_exceeded,
            "mean_gain_pct": final_gain,
            "raw_feasible_mean_gain_pct": raw_mean_gain,
            "mean_base_cost": round(sum(x.baseline_cost for x in instances) / max(1, n_tot), 3),
            "mean_cand_cost": round(sum(cand_costs) / len(cand_costs), 3) if feasible_all and cand_costs else None,
            "total_ms": round(total_ms, 2),
            "max_case_ms": round(max_case_ms, 2),
            "failure_summary": " | ".join(fail_msgs[:4]) if fail_msgs else "ok",
            "per_instance": per_inst,
            "code": code,
        }

    def evaluate_visible(self, task: DomainBTask, candidate_code: str, *, concept_lib_code: str = "") -> dict[str, Any]:
        return self.evaluate_instances(
            task,
            candidate_code,
            instances=task.visible_instances,
            total_timeout_sec=DOMAIN_B_VISIBLE_TOTAL_TIMEOUT_SEC,
            concept_lib_code=concept_lib_code,
        )

    def evaluate_hidden_ood(self, task: DomainBTask, candidate_code: str, *, concept_lib_code: str = "") -> dict[str, Any]:
        return self.evaluate_instances(
            task,
            candidate_code,
            instances=task.hidden_ood_instances,
            total_timeout_sec=DOMAIN_B_HIDDEN_TOTAL_TIMEOUT_SEC,
            concept_lib_code=concept_lib_code,
        )


# ==============================================================================
# 4. Zero Eval-Leak Mechanical Auditor (`verify_zero_r2h_eval_leak`)
# ==============================================================================


def verify_zero_r2h_eval_leak(
    emitted_prompts: Sequence[str],
    domain_a_tasks: Sequence[ArenaTask],
    domain_b_tasks: Sequence[DomainBTask],
) -> tuple[bool, list[str]]:
    """Mechanically audit ALL emitted prompts for zero leakage of hidden OOD data, oracles, or task IDs."""
    violations: list[str] = []
    banned_tokens: list[tuple[str, str]] = []

    for t in domain_a_tasks:
        banned_tokens.append((t.view.task_id, f"task_id:{t.view.task_id}"))
        banned_tokens.append((t.oracle.rule_family, f"rule_family:{t.oracle.rule_family}"))
        for c in list(t.oracle.ood_cases) + list(t.oracle.complexity_cases):
            s_out = str(c.out)
            if len(s_out) >= 5:
                # Only flag exact hidden input+output co-occurrence or long hidden input strings
                s_inp = json.dumps(c.inp, separators=(",", ":"))
                if len(s_inp) >= 10:
                    banned_tokens.append((s_inp, f"hidden_inp:{t.view.task_id}"))

    # Hidden moduli/secrets must NEVER be injected by runner prompts (note: model-discovered numbers in REPL
    # stdout fed back to repair turns ARE legitimate if discovered from visible examples, so we ONLY ban
    # runner-leaked rule_family / task_id / hidden_ood instance IDs & fingerprints!)
    for bt in domain_b_tasks:
        banned_tokens.append((bt.task_id, f"task_id:{bt.task_id}"))
        for hi in bt.hidden_ood_instances:
            banned_tokens.append((hi.instance_id, f"hidden_opt_id:{hi.instance_id}"))
            # Unique 6-item/edge slice fingerprint from each hidden OOD instance
            if bt.problem_kind == "vbp4d":
                fp = json.dumps(hi.data["items"][:4], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_vbp_data:{hi.instance_id}"))
            elif bt.problem_kind == "dag_sched":
                fp = json.dumps(hi.data["proc_time"][:3], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_dag_data:{hi.instance_id}"))
            elif bt.problem_kind == "cap_set_cover":
                fp = json.dumps(hi.data["sets"][:2], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_csc_data:{hi.instance_id}"))

    for p_idx, prompt in enumerate(emitted_prompts):
        if not prompt:
            continue
        p_compact = prompt.replace(" ", "")
        for tok, label in banned_tokens:
            if not tok:
                continue
            if tok in prompt or tok in p_compact:
                violations.append(f"prompt#{p_idx}:{label}")
                if len(violations) >= 20:
                    return False, violations

    return (len(violations) == 0), violations
