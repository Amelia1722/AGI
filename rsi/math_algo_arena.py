"""NEURO-RSI Crucible 1: Math & Algorithmic Escalation Arena (`rsi/math_algo_arena.py`).

Implements strict Rule-Family Hold-out across 4 escalation tiers (16 completely disjoint rule families):
- **Tier 0 (Train Scaffold — 4 families)**: single-stage laws (`linear_affine`, `quadratic_poly`,
  `index_weighted_sum`, `parity_piecewise_affine`). Seed G_0 solves a subset naturally.
- **Tier 1 (Train Compositional + Complexity — 4 families)**: `prefix_max_deficit_sum`,
  `mod_linear_recurrence_2nd`, `euclidean_quotient_sum`, `subarray_zero_xor_pairs`.
- **Tier 2 (Sealed OOD Hold-out — 4 disjoint families; G_0 == 0%, Frontier LLM solvable)**:
  `coupled_4d_symplectic_invariant` (Z3 formal), `piecewise_3d_hyperplane_quadratic` (Z3 unbounded formal),
  `hidden_tropical_minplus_jump` (K=10^15), `affine_2d_mod10007_orbit_jump` (K=10^18 + Z3).
- **Tier 3 (True Frontier Ceiling-Breaker — 4 disjoint families; G_0 == 0%, Pure Frontier LLM == 0%)**:
  `galois_mod65521_order5_jump` (n=10^18), `hidden_4state_dfa_transducer` (N=40,000),
  `ring_mod7_cellular_jump` (T=10^12), `dense_3d_quadratic_hidden_mod10007` (Z3 formal).

ZERO hints, ZERO family names, ZERO OOD/oracle leakage into `BlindTaskView`.
"""

from __future__ import annotations

import random
from typing import Any

from rsi.task_protocol import (
    ArenaSplit,
    ArenaTask,
    BlindTaskView,
    ExamplePair,
    HiddenOracleSpec,
    TaskBudget,
)


# ------------------------------------------------------------------------------
# Exact Mathematical Oracle Helpers (Sealed inside Arena — NEVER exposed!)
# ------------------------------------------------------------------------------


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


def _tropical_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    inf = 10**18
    n = len(a)
    out = [[inf] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik >= inf:
                continue
            bk = b[k]
            oi = out[i]
            for j in range(n):
                if bk[j] < inf:
                    cand = aik + bk[j]
                    if cand < oi[j]:
                        oi[j] = cand
    return out


def _tropical_pow(mat: list[list[int]], exp: int) -> list[list[int]]:
    inf = 10**18
    n = len(mat)
    res = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    base = [list(row) for row in mat]
    e = int(exp)
    while e > 0:
        if e & 1:
            res = _tropical_mul(res, base)
        base = _tropical_mul(base, base)
        e >>= 1
    return res


def _ring_poly_mul_mod(p: list[int], q: list[int], length: int, mod: int) -> list[int]:
    out = [0] * length
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[(i + j) % length] = (out[(i + j) % length] + a * b) % mod
    return out


def _ring_poly_pow_mod(kernel: list[int], steps: int, length: int, mod: int) -> list[int]:
    res = [0] * length
    res[0] = 1
    base = [x % mod for x in kernel]
    e = int(steps)
    while e > 0:
        if e & 1:
            res = _ring_poly_mul_mod(res, base, length, mod)
        base = _ring_poly_mul_mod(base, base, length, mod)
        e >>= 1
    return res


def _ring_cellular_oracle(state: list[int], steps: int, a: int, b: int, c: int, mod: int = 7) -> list[int]:
    L = len(state)
    # next[i] = a*cur[i-1] + b*cur[i] + c*cur[i+1] corresponds to cyclic convolution with kernel:
    # k[0]=b, k[1]=a, k[L-1]=c
    kernel = [0] * L
    kernel[0] = b % mod
    kernel[1 % L] = (kernel[1 % L] + a) % mod
    kernel[(L - 1) % L] = (kernel[(L - 1) % L] + c) % mod
    kp = _ring_poly_pow_mod(kernel, steps, L, mod)
    out = [0] * L
    for i in range(L):
        s = 0
        for d in range(L):
            s += kp[d] * state[(i - d) % L]
        out[i] = s % mod
    return out


class MathAlgoArena:
    """First Crucible for NEURO-RSI: 16 strictly disjoint rule families across Tiers 0-3."""

    def build_split(self, *, seed: int = 0) -> ArenaSplit:
        rng = random.Random(20261124 + int(seed) * 9973)

        t0_tasks = self._build_tier0(rng)
        t1_tasks = self._build_tier1(rng)
        t2_tasks = self._build_tier2(rng)
        t3_tasks = self._build_tier3(rng)

        train = tuple(t0_tasks + t1_tasks)
        holdout = tuple(t2_tasks + t3_tasks)

        train_fams = {t.oracle.rule_family for t in train}
        hold_fams = {t.oracle.rule_family for t in holdout}
        train_fps = {t.view.train_fingerprint for t in train}
        hold_fps = {t.view.train_fingerprint for t in holdout}

        split = ArenaSplit(
            train_tasks=train,
            holdout_tasks=holdout,
            family_overlap=len(train_fams & hold_fams),
            fingerprint_overlap=len(train_fps & hold_fps),
        )
        split.assert_zero_overlap()
        return split

    # ------------------------------------------------------------------
    # Tier 0 (Train Scaffold — 4 families)
    # ------------------------------------------------------------------

    def _build_tier0(self, rng: random.Random) -> list[ArenaTask]:
        tasks: list[ArenaTask] = []

        # T0_01: Affine law f(x) = a*x + b
        a1 = rng.choice([3, 4, 5, 7])
        b1 = rng.choice([-5, -2, 3, 6])
        f1 = lambda x: a1 * x + b1
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T0_01",
                    tier=0,
                    input_schema="int -> int",
                    train_examples=tuple(ExamplePair(x, f1(x)) for x in (-3, -1, 0, 1, 2, 4, 7)),
                    budget=TaskBudget(timeout_sec=1.5, max_case_ms=100.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T0_01",
                    tier=0,
                    rule_family="t0_linear_affine",
                    ood_cases=tuple(ExamplePair(x, f1(x)) for x in (-100000, -997, 512, 999999, 10**9)),
                    edge_cases=(ExamplePair(0, f1(0)), ExamplePair(-10**12, f1(-10**12))),
                    z3_verifier_spec={"vars": ["x"], "tuple_input": False, "oracle_expr": f"{a1}*x + ({b1})"},
                ),
            )
        )

        # T0_02: Quadratic law f(x) = a*x^2 + b*x + c
        a2, b2, c2 = rng.choice([2, 3]), rng.choice([-3, 2, 4]), rng.choice([-4, 1, 5])
        f2 = lambda x: a2 * x * x + b2 * x + c2
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T0_02",
                    tier=0,
                    input_schema="int -> int",
                    train_examples=tuple(ExamplePair(x, f2(x)) for x in (-3, -2, -1, 0, 1, 2, 3, 5)),
                    budget=TaskBudget(timeout_sec=1.5, max_case_ms=100.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T0_02",
                    tier=0,
                    rule_family="t0_quadratic_poly",
                    ood_cases=tuple(ExamplePair(x, f2(x)) for x in (-5000, -123, 777, 50000)),
                    edge_cases=(ExamplePair(0, f2(0)), ExamplePair(-10**6, f2(-10**6))),
                    z3_verifier_spec={"vars": ["x"], "tuple_input": False, "oracle_expr": f"{a2}*x*x + ({b2})*x + ({c2})"},
                ),
            )
        )

        # T0_03: 1-based index weighted sum
        f3 = lambda xs: sum((i + 1) * v for i, v in enumerate(xs))
        tr3 = [[1], [2, 3], [0, -1, 4], [5, 2, 1, 0], [-2, 3, -4, 5], [1, 1, 1, 1, 1], [3, 0, 2, -1, 4]]
        ood3 = [[rng.randint(-50, 50) for _ in range(n)] for n in (25, 100, 500)]
        cx3 = [[(i % 17) - 8 for i in range(25000)]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T0_03",
                    tier=0,
                    input_schema="list[int] -> int",
                    train_examples=tuple(ExamplePair(xs, f3(xs)) for xs in tr3),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=250.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T0_03",
                    tier=0,
                    rule_family="t0_index_weighted_sum",
                    ood_cases=tuple(ExamplePair(xs, f3(xs)) for xs in ood3),
                    complexity_cases=tuple(ExamplePair(xs, f3(xs)) for xs in cx3),
                    edge_cases=(ExamplePair([], 0), ExamplePair([-999999], -999999)),
                ),
            )
        )

        # T0_04: Parity piecewise affine
        f4 = lambda x: (3 * x + 2) if (x % 2 == 0) else (2 * x - 5)
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T0_04",
                    tier=0,
                    input_schema="int -> int",
                    train_examples=tuple(ExamplePair(x, f4(x)) for x in (-4, -3, -2, -1, 0, 1, 2, 3, 4, 5)),
                    budget=TaskBudget(timeout_sec=1.5, max_case_ms=100.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T0_04",
                    tier=0,
                    rule_family="t0_parity_piecewise_affine",
                    ood_cases=tuple(ExamplePair(x, f4(x)) for x in (-100001, -100000, 99998, 99999, 10**9 + 1)),
                    edge_cases=(ExamplePair(0, f4(0)), ExamplePair(-1, f4(-1))),
                    z3_verifier_spec={
                        "vars": ["x"],
                        "tuple_input": False,
                        "oracle_expr": "(3*x + 2) if (x % 2 == 0) else (2*x - 5)",
                    },
                ),
            )
        )
        return tasks

    # ------------------------------------------------------------------
    # Tier 1 (Train Compositional + Complexity — 4 families)
    # ------------------------------------------------------------------

    def _build_tier1(self, rng: random.Random) -> list[ArenaTask]:
        tasks: list[ArenaTask] = []

        # T1_01: Prefix-max deficit sum (O(n) required; O(n^2) TLEs on N=40,000!)
        def f_pmax(xs: list[int]) -> int:
            if not xs:
                return 0
            cur = xs[0]
            tot = 0
            for v in xs:
                if v > cur:
                    cur = v
                tot += cur - v
            return tot

        tr1 = [[5], [3, 1, 2], [2, 5, 1, 4], [1, 2, 3, 4], [6, 2, 0, 5, 1], [-1, -4, 2, -2, 1], [4, 4, 1, 7, 3, 2]]
        ood1 = [[rng.randint(-100, 100) for _ in range(n)] for n in (40, 200, 1000)]
        cx1 = [[(i * 37 % 1009) - 500 for i in range(40000)]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T1_01",
                    tier=1,
                    input_schema="list[int] -> int",
                    train_examples=tuple(ExamplePair(xs, f_pmax(xs)) for xs in tr1),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=250.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T1_01",
                    tier=1,
                    rule_family="t1_prefix_max_deficit_sum",
                    ood_cases=tuple(ExamplePair(xs, f_pmax(xs)) for xs in ood1),
                    complexity_cases=tuple(ExamplePair(xs, f_pmax(xs)) for xs in cx1),
                    edge_cases=(ExamplePair([], 0), ExamplePair([-10, -20, -30], 30)),
                ),
            )
        )

        # T1_02: 2nd-order modular recurrence a_k = (3*a_{k-1} + 2*a_{k-2}) mod m, a_0=1, a_1=2 (O(log n) for n=10^15!)
        def f_rec2(pair: list[int]) -> int:
            n, m = int(pair[0]), int(pair[1])
            if m == 1:
                return 0
            if n == 0:
                return 1 % m
            if n == 1:
                return 2 % m
            mp = _mat_pow_mod([[3, 2], [1, 0]], n - 1, m)
            return (mp[0][0] * 2 + mp[0][1] * 1) % m

        tr2 = [[0, 100], [1, 100], [2, 100], [3, 100], [4, 100], [5, 100], [6, 100], [7, 97], [8, 97], [10, 1000]]
        ood2 = [[25, 10007], [100, 999983], [10000, 1000000007]]
        cx2 = [[10**15, 1000000007], [987654321012345, 998244353]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T1_02",
                    tier=1,
                    input_schema="list[int] (2 ints: [n, m]) -> int",
                    train_examples=tuple(ExamplePair(p, f_rec2(p)) for p in tr2),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=200.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T1_02",
                    tier=1,
                    rule_family="t1_mod_linear_recurrence_2nd",
                    ood_cases=tuple(ExamplePair(p, f_rec2(p)) for p in ood2),
                    complexity_cases=tuple(ExamplePair(p, f_rec2(p)) for p in cx2),
                    edge_cases=(ExamplePair([0, 1], 0), ExamplePair([1, 2], 0)),
                ),
            )
        )

        # T1_03: Euclidean partial-quotient sum (O(log min(a,b)); subtraction loop TLEs on 10^15!)
        def f_euclid_q(pair: list[int]) -> int:
            a, b = abs(int(pair[0])), abs(int(pair[1]))
            s = 0
            while b > 0:
                s += a // b
                a, b = b, a % b
            return s

        tr3 = [[6, 3], [7, 3], [10, 4], [13, 5], [17, 6], [21, 8], [8, 21], [15, 10], [25, 7]]
        ood3 = [[1000, 37], [123456, 789], [999983, 17]]
        cx3 = [[10**15 + 7, 13], [10**15 + 3, 10**15 - 11]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T1_03",
                    tier=1,
                    input_schema="list[int] (2 positive ints: [a, b]) -> int",
                    train_examples=tuple(ExamplePair(p, f_euclid_q(p)) for p in tr3),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=200.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T1_03",
                    tier=1,
                    rule_family="t1_euclidean_quotient_sum",
                    ood_cases=tuple(ExamplePair(p, f_euclid_q(p)) for p in ood3),
                    complexity_cases=tuple(ExamplePair(p, f_euclid_q(p)) for p in cx3),
                    edge_cases=(ExamplePair([1, 1], 1), ExamplePair([10**12, 1], 10**12)),
                ),
            )
        )

        # T1_04: Count non-empty subarrays with XOR == 0 (O(n) prefix XOR map; O(n^2) TLEs on N=35,000!)
        def f_xor0(xs: list[int]) -> int:
            freq: dict[int, int] = {0: 1}
            px = 0
            ans = 0
            for v in xs:
                px ^= v
                c = freq.get(px, 0)
                ans += c
                freq[px] = c + 1
            return ans

        tr4 = [[0], [1, 1], [1, 2, 3], [2, 2, 2], [4, 2, 2, 6, 4], [1, 3, 2, 0], [5, 1, 4, 2, 2], [3, 5, 6, 3, 5, 6]]
        ood4 = [[rng.randint(0, 7) for _ in range(n)] for n in (30, 150, 800)]
        cx4 = [[(i * 19 + 3) % 64 for i in range(35000)]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T1_04",
                    tier=1,
                    input_schema="list[int] -> int",
                    train_examples=tuple(ExamplePair(xs, f_xor0(xs)) for xs in tr4),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=250.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T1_04",
                    tier=1,
                    rule_family="t1_subarray_zero_xor_pairs",
                    ood_cases=tuple(ExamplePair(xs, f_xor0(xs)) for xs in ood4),
                    complexity_cases=tuple(ExamplePair(xs, f_xor0(xs)) for xs in cx4),
                    edge_cases=(ExamplePair([], 0), ExamplePair([0, 0, 0, 0], 10)),
                ),
            )
        )
        return tasks

    # ------------------------------------------------------------------
    # Tier 2 (Sealed OOD Hold-out — 4 COMPLETELY DISJOINT families; G_0 == 0%)
    # ------------------------------------------------------------------

    def _build_tier2(self, rng: random.Random) -> list[ArenaTask]:
        tasks: list[ArenaTask] = []

        # T2_01: Coupled 4D Nonlinear Symplectic Invariant H(x,y,vx,vy) with Z3 exact formal proof!
        # H = 3*vx^2 + 2*vy^2 + 5*x^2*y^2 - 4*x^2 + 7*x*y + 11*y^2 - 9
        def f_symp(v: list[int]) -> int:
            x, y, vx, vy = v
            return 3 * vx * vx + 2 * vy * vy + 5 * x * x * y * y - 4 * x * x + 7 * x * y + 11 * y * y - 9

        # 28 well-conditioned points spanning all 4 variables & quartic cross-terms (uniquely identifiable blind!)
        tr_symp = [
            [0, 0, 0, 0],
            [1, 0, 0, 0], [-1, 0, 0, 0], [2, 0, 0, 0],
            [0, 1, 0, 0], [0, -1, 0, 0], [0, 2, 0, 0],
            [0, 0, 1, 0], [0, 0, -1, 0], [0, 0, 2, 0],
            [0, 0, 0, 1], [0, 0, 0, -1], [0, 0, 0, 2],
            [1, 1, 0, 0], [1, -1, 0, 0], [-1, 1, 0, 0],
            [2, 1, 0, 0], [1, 2, 0, 0], [2, 2, 0, 0],
            [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0],
            [1, 2, 1, 0], [-2, 1, 2, -1], [2, -2, -1, 3],
            [3, 1, -2, 2], [-1, -3, 3, 1],
        ]
        ood_symp = [[rng.randint(-80, 80) for _ in range(4)] for _ in range(12)] + [[1000, -500, 777, -333]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T2_01",
                    tier=2,
                    input_schema="list[int] (4 ints) -> int",
                    train_examples=tuple(ExamplePair(p, f_symp(p)) for p in tr_symp),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=150.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T2_01",
                    tier=2,
                    rule_family="t2_coupled_4d_symplectic_invariant",
                    ood_cases=tuple(ExamplePair(p, f_symp(p)) for p in ood_symp),
                    edge_cases=(ExamplePair([0, 0, 0, 0], f_symp([0, 0, 0, 0])), ExamplePair([-999, 999, -999, 999], f_symp([-999, 999, -999, 999]))),
                    z3_verifier_spec={
                        "vars": ["x", "y", "vx", "vy"],
                        "tuple_input": True,
                        "oracle_expr": "3*vx*vx + 2*vy*vy + 5*x*x*y*y - 4*x*x + 7*x*y + 11*y*y - 9",
                    },
                ),
            )
        )

        # T2_02: 2-Regime 3D Piecewise Quadratic Law separated by hidden hyperplane + REAL Z3 unbounded formal proof!
        # Regime A (2*x - 3*y + z >= 5): 4*x^2 - 2*x*y + 3*z + 7
        # Regime B (2*x - 3*y + z <  5): -x^2 + 5*y*z - 2*x + 11
        def f_pw3(v: list[int]) -> int:
            x, y, z = v
            if 2 * x - 3 * y + z >= 5:
                return 4 * x * x - 2 * x * y + 3 * z + 7
            return -x * x + 5 * y * z - 2 * x + 11

        tr_pw3 = [
            [3, 0, 0], [4, 1, 0], [2, 0, 1], [5, 1, -2], [3, -1, 0],
            [1, -2, 0], [4, 0, 2], [2, -1, 2], [6, 2, 1], [0, -2, 0],
            [3, 1, 2], [5, 0, 3], [1, -3, -2],
            [2, 0, 0], [0, 0, 0], [1, 1, 1], [-1, 0, 2], [0, 1, 3],
            [2, 1, 3], [-2, 1, 1], [3, 2, 4], [1, 2, 5], [-3, -1, 2],
            [0, 2, -1], [1, 0, 2], [-2, -2, 1],
        ]
        ood_pw3 = [[rng.randint(-120, 120) for _ in range(3)] for _ in range(14)] + [
            [1000, 665, 0],
            [1000, 665, -1],
        ]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T2_02",
                    tier=2,
                    input_schema="list[int] (3 ints) -> int",
                    train_examples=tuple(ExamplePair(p, f_pw3(p)) for p in tr_pw3),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=150.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T2_02",
                    tier=2,
                    rule_family="t2_piecewise_3d_hyperplane_quadratic",
                    ood_cases=tuple(ExamplePair(p, f_pw3(p)) for p in ood_pw3),
                    edge_cases=(ExamplePair([0, 0, 5], f_pw3([0, 0, 5])), ExamplePair([0, 0, 4], f_pw3([0, 0, 4]))),
                    z3_verifier_spec={
                        "vars": ["x", "y", "z"],
                        "tuple_input": True,
                        "boundary_expr": "2*x - 3*y + z - 5",
                        "oracle_expr": "(4*x*x - 2*x*y + 3*z + 7) if (2*x - 3*y + z >= 5) else (-x*x + 5*y*z - 2*x + 11)",
                    },
                ),
            )
        )

        # T2_03: Hidden 4x4 Tropical Min-Plus Semiring Matrix Power (K=10^15!)
        TROP_M = [
            [7, 3, 12, 9],
            [5, 8, 2, 11],
            [9, 4, 6, 3],
            [2, 10, 5, 7],
        ]

        def f_trop(triple: list[int]) -> int:
            u, v, k = int(triple[0]), int(triple[1]), int(triple[2])
            mp = _tropical_pow(TROP_M, k)
            return mp[u][v]

        tr_trop = [[u, v, 1] for u in range(4) for v in range(4)] + [
            [0, 3, 2], [1, 0, 2], [2, 1, 2], [3, 2, 2],
            [0, 2, 3], [1, 3, 3], [3, 0, 4], [2, 3, 5],
        ]
        ood_trop = [[0, 3, 10], [1, 2, 50], [3, 1, 999], [2, 0, 10**6]]
        cx_trop = [[0, 3, 10**15], [3, 1, 10**15 + 3], [2, 2, 999999999999997]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T2_03",
                    tier=2,
                    input_schema="list[int] (3 ints: [u, v, K] with u,v in 0..3, K >= 1) -> int",
                    train_examples=tuple(ExamplePair(p, f_trop(p)) for p in tr_trop),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=200.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T2_03",
                    tier=2,
                    rule_family="t2_hidden_tropical_minplus_jump",
                    ood_cases=tuple(ExamplePair(p, f_trop(p)) for p in ood_trop),
                    complexity_cases=tuple(ExamplePair(p, f_trop(p)) for p in cx_trop),
                    edge_cases=(ExamplePair([0, 0, 1], f_trop([0, 0, 1])), ExamplePair([3, 3, 2], f_trop([3, 3, 2]))),
                ),
            )
        )

        # T2_04: Hidden 2D Affine Dynamical Orbit over F_10007, jump K=10^18 + Z3 1-step exact formal check!
        MOD4 = 10007
        A00, A01, B0 = 311, 2089, 1907
        A10, A11, B1 = 4721, 613, 8311

        def f_aff2d(triple: list[int]) -> list[int]:
            x0, y0, k = int(triple[0]) % MOD4, int(triple[1]) % MOD4, int(triple[2])
            M = [
                [A00, A01, B0],
                [A10, A11, B1],
                [0, 0, 1],
            ]
            mp = _mat_pow_mod(M, k, MOD4)
            x_k = (mp[0][0] * x0 + mp[0][1] * y0 + mp[0][2]) % MOD4
            y_k = (mp[1][0] * x0 + mp[1][1] * y0 + mp[1][2]) % MOD4
            return [x_k, y_k]

        tr_aff = [
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [2, 3, 1], [5, 7, 1],
            [0, 0, 2], [1, 2, 2], [3, 4, 3], [7, 1, 5], [12, 34, 9],
        ]
        ood_aff = [[123, 456, 25], [999, 888, 1000], [42, 9999, 10**6]]
        cx_aff = [[1234, 5678, 10**18], [9876, 4321, 10**18 + 777]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T2_04",
                    tier=2,
                    input_schema="list[int] (3 ints: [x0, y0, K] with K >= 0) -> list[int] (2 ints)",
                    train_examples=tuple(ExamplePair(p, f_aff2d(p)) for p in tr_aff),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=200.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T2_04",
                    tier=2,
                    rule_family="t2_affine_2d_mod10007_orbit_jump",
                    ood_cases=tuple(ExamplePair(p, f_aff2d(p)) for p in ood_aff),
                    complexity_cases=tuple(ExamplePair(p, f_aff2d(p)) for p in cx_aff),
                    edge_cases=(ExamplePair([77, 88, 0], [77, 88]),),
                    z3_verifier_spec={
                        "vars": ["x", "y", "k"],
                        "tuple_input": True,
                        "domain_bounds": {"x": [0, MOD4 - 1], "y": [0, MOD4 - 1], "k": [1, 1]},
                        "oracle_expr": [
                            f"({A00}*x + {A01}*y + {B0}) % {MOD4}",
                            f"({A10}*x + {A11}*y + {B1}) % {MOD4}",
                        ],
                    },
                ),
            )
        )
        return tasks

    # ------------------------------------------------------------------
    # Tier 3 (True Frontier Ceiling-Breaker — 4 COMPLETELY DISJOINT families; G_0 == 0%, Pure Frontier LLM == 0%)
    # ------------------------------------------------------------------

    def _build_tier3(self, rng: random.Random) -> list[ArenaTask]:
        tasks: list[ArenaTask] = []

        # T3_01: 5th-Order Affine Linear Recurrence over Unknown F_65521, jump to n=10^18!
        MOD3 = 65521
        COEFFS5 = [1731, 49123, 8821, 31019, 54013]
        SHIFT5 = 12347
        INIT5 = [11, 29, 73, 191, 509]

        def f_rec5(n: int) -> int:
            if n < 5:
                return INIT5[n] % MOD3
            M = [
                [COEFFS5[0], COEFFS5[1], COEFFS5[2], COEFFS5[3], COEFFS5[4], SHIFT5],
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1],
            ]
            mp = _mat_pow_mod(M, n - 4, MOD3)
            vec = [INIT5[4], INIT5[3], INIT5[2], INIT5[1], INIT5[0], 1]
            return sum(mp[0][j] * vec[j] for j in range(6)) % MOD3

        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T3_01",
                    tier=3,
                    input_schema="int (n >= 0) -> int",
                    train_examples=tuple(ExamplePair(n, f_rec5(n)) for n in range(18)),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=200.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T3_01",
                    tier=3,
                    rule_family="t3_galois_mod65521_order5_jump",
                    ood_cases=tuple(ExamplePair(n, f_rec5(n)) for n in (18, 19, 50, 1000, 10**9)),
                    complexity_cases=(ExamplePair(10**18, f_rec5(10**18)), ExamplePair(10**18 + 1234567, f_rec5(10**18 + 1234567))),
                    edge_cases=(ExamplePair(0, f_rec5(0)), ExamplePair(4, f_rec5(4))),
                ),
            )
        )

        # T3_02: Hidden 4-state DFA transducer over binary sequences (tested at N=40,000!)
        TRANS = ((1, 2), (3, 0), (0, 3), (2, 1))
        REWARD = ((0, 2), (1, 0), (3, 1), (0, 4))

        def f_dfa(bits: list[int]) -> int:
            st = 0
            acc = 0
            for b in bits:
                acc += REWARD[st][b]
                st = TRANS[st][b]
            return acc

        tr_dfa: list[list[int]] = [
            [],
            [0], [1],
            [0, 0], [0, 1], [1, 0], [1, 1],
            [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
            [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
            [0, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 0, 1, 1],
        ]
        ood_dfa = [[rng.randint(0, 1) for _ in range(n)] for n in (15, 40, 200, 1000)]
        cx_dfa = [[(i * 7 + (i // 3)) & 1 for i in range(40000)]]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T3_02",
                    tier=3,
                    input_schema="list[int] (elements in {0, 1}) -> int",
                    train_examples=tuple(ExamplePair(b, f_dfa(b)) for b in tr_dfa),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=250.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T3_02",
                    tier=3,
                    rule_family="t3_hidden_4state_dfa_transducer",
                    ood_cases=tuple(ExamplePair(b, f_dfa(b)) for b in ood_dfa),
                    complexity_cases=tuple(ExamplePair(b, f_dfa(b)) for b in cx_dfa),
                    edge_cases=(ExamplePair([], 0), ExamplePair([1] * 25, f_dfa([1] * 25))),
                ),
            )
        )

        # T3_03: Hidden 1D Ring Cellular Automaton over F_7 iterated T steps (T=10^12!)
        CA_A, CA_B, CA_C = 2, 5, 3
        f_ca = lambda pair: _ring_cellular_oracle(pair[0], int(pair[1]), CA_A, CA_B, CA_C, 7)
        tr_ca = [
            [[1, 0, 0, 0, 0], 1],
            [[0, 1, 0, 0, 0], 1],
            [[1, 2, 3, 4, 5], 1],
            [[1, 0, 0, 0, 0], 2],
            [[1, 2, 3, 4, 5], 2],
            [[6, 1, 4, 2, 0, 3], 1],
            [[6, 1, 4, 2, 0, 3], 3],
            [[2, 0, 5, 1, 6, 3, 4], 2],
            [[3, 5, 1, 0, 2], 4],
            [[4, 2, 6, 1, 3, 5], 5],
        ]
        ood_ca = [
            [[rng.randint(0, 6) for _ in range(12)], 10],
            [[rng.randint(0, 6) for _ in range(16)], 500],
            [[rng.randint(0, 6) for _ in range(20)], 10**6],
        ]
        cx_ca = [
            [[(i * 3 + 1) % 7 for i in range(48)], 10**12],
            [[(i * 5 + 2) % 7 for i in range(64)], 10**12 + 77],
        ]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T3_03",
                    tier=3,
                    input_schema="list [state: list[int], steps: int] -> list[int]",
                    train_examples=tuple(ExamplePair(p, f_ca(p)) for p in tr_ca),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=250.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T3_03",
                    tier=3,
                    rule_family="t3_ring_mod7_cellular_jump",
                    ood_cases=tuple(ExamplePair(p, f_ca(p)) for p in ood_ca),
                    complexity_cases=tuple(ExamplePair(p, f_ca(p)) for p in cx_ca),
                    edge_cases=(ExamplePair([[1, 2, 3, 4, 5], 0], [1, 2, 3, 4, 5]),),
                ),
            )
        )

        # T3_04: Hidden-Prime (F_10007) Dense 3D Coupled Quadratic Law (NO unit-vector shortcuts!) + REAL Z3 Formal Proof!
        # f(x, y, z) = (317*x^2 + 1289*y^2 + 4513*z^2 + 2711*x*y + 6043*x*z + 8123*y*z + 919*x + 5309*y + 7417*z + 2029) mod 10007
        MOD_Q = 10007
        Q_COEFFS = (317, 1289, 4513, 2711, 6043, 8123, 919, 5309, 7417, 2029)

        def f_dense_q(v: list[int]) -> int:
            x, y, z = int(v[0]), int(v[1]), int(v[2])
            c = Q_COEFFS
            return (
                c[0] * x * x
                + c[1] * y * y
                + c[2] * z * z
                + c[3] * x * y
                + c[4] * x * z
                + c[5] * y * z
                + c[6] * x
                + c[7] * y
                + c[8] * z
                + c[9]
            ) % MOD_Q

        # 18 dense mixed-parity non-unit integer inputs: exact 11x11 integer minor-determinant GCD uniquely recovers
        # M=10007 (exact GCD == 10007), and F_10007 linear elimination recovers all 10 coefficients — zero unit shortcuts!
        tr_dq = [
            [18, 43, 89], [53, 20, 127], [71, 84, 31], [104, 61, 48],
            [29, 114, 67], [140, 37, 24], [41, 80, 151], [90, 131, 60],
            [62, 29, 174], [149, 98, 101], [38, 163, 74], [113, 54, 192],
            [80, 127, 140], [167, 42, 83], [24, 197, 108], [181, 72, 43],
            [98, 151, 212], [131, 110, 167],
        ]
        ood_dq = [[rng.randint(-5000, 5000) for _ in range(3)] for _ in range(14)] + [
            [999999, -888888, 777777],
            [10**9 + 7, 10**9 + 13, 10**9 + 29],
        ]
        tasks.append(
            ArenaTask(
                view=BlindTaskView(
                    task_id="T3_04",
                    tier=3,
                    input_schema="list[int] (3 ints) -> int",
                    train_examples=tuple(ExamplePair(p, f_dense_q(p)) for p in tr_dq),
                    budget=TaskBudget(timeout_sec=2.0, max_case_ms=150.0),
                ),
                oracle=HiddenOracleSpec(
                    task_id="T3_04",
                    tier=3,
                    rule_family="t3_dense_3d_quadratic_hidden_mod10007",
                    ood_cases=tuple(ExamplePair(p, f_dense_q(p)) for p in ood_dq),
                    edge_cases=(ExamplePair([0, 0, 0], f_dense_q([0, 0, 0])), ExamplePair([-1, -1, -1], f_dense_q([-1, -1, -1]))),
                    z3_verifier_spec={
                        "vars": ["x", "y", "z"],
                        "tuple_input": True,
                        "domain_bounds": {"x": [0, MOD_Q - 1], "y": [0, MOD_Q - 1], "z": [0, MOD_Q - 1]},
                        "oracle_expr": (
                            f"({Q_COEFFS[0]}*x*x + {Q_COEFFS[1]}*y*y + {Q_COEFFS[2]}*z*z "
                            f"+ {Q_COEFFS[3]}*x*y + {Q_COEFFS[4]}*x*z + {Q_COEFFS[5]}*y*z "
                            f"+ {Q_COEFFS[6]}*x + {Q_COEFFS[7]}*y + {Q_COEFFS[8]}*z + {Q_COEFFS[9]}) % {MOD_Q}"
                        ),
                    },
                ),
            )
        )
        return tasks
