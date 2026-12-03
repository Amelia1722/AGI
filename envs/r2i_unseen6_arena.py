"""Stage R2-I Step 2 Complete-Unseen 6-Task Optimization Arena (`envs/r2i_unseen6_arena.py`).

Strictly implements `specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md` (FROZEN v1.2, SHA-256 `27125bedd143`) §3.2:
- Located OUTSIDE `rsi/` to keep 100% domain purity and zero edits to `rsi/` core or `envs/r2h_dual_probe_arena.py`.
- Provides 6 structurally independent combinatorial optimization tasks (`U4B_01..U4B_06`), each with
  10 visible calibration instances + 20 sealed hidden OOD instances (~2x scale, shifted distribution),
  strict deterministic feasibility checkers, classical baselines, and minimal 2-function priority hooks
  (`score_a`, `score_b`) verified to match classical baselines at EXACT `0.000000%` (`abs(gain_pct) < 1e-6`):

  Part 1 (Step 2a target):
  - `U4B_01` (`mkp4d`, maximize): 4D 0-1 Multidimensional Knapsack vs Normalized-Density Greedy
  - `U4B_02` (`sdst_twt`, minimize): Single-Machine Scheduling with Weights, Due Dates & Sequence-Dependent
             Setup Times (Total Weighted Tardiness, strictly `base > 0`) vs WSPT
  - `U4B_03` (`graph_color`, minimize): Biased-Density / Random Geometric Graph Coloring vs Welsh-Powell

  Part 2 (Frozen simultaneously before Step 2a; STRICTLY UNTOUCHED during Step 2a):
  - `U4B_04` (`strip2d`, minimize): 2D Rectangular Strip Packing vs Height-Decreasing BLD
  - `U4B_05` (`cvrp`, minimize): Capacitated Vehicle Routing Problem vs Nearest-Neighbor Capacity Greedy
  - `U4B_06` (`mckp`, maximize): Multiple-Choice Knapsack Problem vs Incremental-Density Greedy

- Supports deterministic one-shot SHA-256 freezing to `data/r2i_unseen6/manifest_r2i_unseen6.json` and
  loading/verifying the frozen manifest prior to Step 2a / Step 2b evaluation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from envs.r2h_dual_probe_arena import (
    DOMAIN_B_HIDDEN_TOTAL_TIMEOUT_SEC,
    DOMAIN_B_VISIBLE_TOTAL_TIMEOUT_SEC,
    OptInstance,
    _DOMAIN_B_EVAL_WORKER,
    audit_domain_b_candidate_ast,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH: Path = REPO_ROOT / "data" / "r2i_unseen6" / "manifest_r2i_unseen6.json"
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data" / "r2i_unseen6"

PART1_TASK_IDS: tuple[str, ...] = ("U4B_01", "U4B_02", "U4B_03")
PART2_TASK_IDS: tuple[str, ...] = ("U4B_04", "U4B_05", "U4B_06")
ALL_UNSEEN6_IDS: tuple[str, ...] = PART1_TASK_IDS + PART2_TASK_IDS


@dataclass(frozen=True)
class Unseen6Task:
    task_id: str
    part: int  # 1 (Step 2a) or 2 (Step 2b)
    problem_kind: str
    objective_sense: str  # "maximize" or "minimize"
    entrypoint: str
    input_schema: str
    baseline_name: str
    visible_instances: tuple[OptInstance, ...]
    hidden_ood_instances: tuple[OptInstance, ...]


@dataclass(frozen=True)
class UnseenPriorityHookSpec:
    problem_kind: str
    fn_spec_text: str
    default_priority_code: str
    decoder_tail_code: str


# ==============================================================================
# 1. Strict Feasibility Checkers (All 6 Tasks)
# ==============================================================================


def check_feasibility_u4b01(data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    """U4B_01: 4D 0-1 Knapsack (maximize total profit)."""
    caps = data["capacities"]
    profits = data["profits"]
    weights = data["weights"]
    n = len(profits)
    if not isinstance(out, list):
        return False, 0.0, "output_not_list"
    seen: set[int] = set()
    used = [0, 0, 0, 0]
    tot_p = 0
    for idx in out:
        if not isinstance(idx, int) or isinstance(idx, bool):
            return False, 0.0, "non_int_index"
        if idx < 0 or idx >= n:
            return False, 0.0, f"index_oob:{idx}"
        if idx in seen:
            return False, 0.0, f"duplicate_item:{idx}"
        seen.add(idx)
        w = weights[idx]
        for k in range(4):
            used[k] += int(w[k])
        tot_p += int(profits[idx])
    for k in range(4):
        if used[k] > int(caps[k]):
            return False, 0.0, f"capacity_exceeded_dim{k}:{used[k]}>{caps[k]}"
    return True, float(tot_p), "ok"


def check_feasibility_u4b02(data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    """U4B_02: Single-Machine SDST Total Weighted Tardiness (minimize)."""
    n = int(data["n_jobs"])
    proc = data["proc"]
    weight = data["weight"]
    due = data["due"]
    setup = data["setup"]
    if not isinstance(out, list) or len(out) != n:
        return False, 0.0, f"expected_perm_len_{n}"
    seen: set[int] = set()
    t = 0
    twt = 0
    prev = -1
    for j in out:
        if not isinstance(j, int) or isinstance(j, bool) or j < 0 or j >= n:
            return False, 0.0, f"invalid_job:{j}"
        if j in seen:
            return False, 0.0, f"duplicate_job:{j}"
        seen.add(j)
        if prev >= 0:
            t += int(setup[prev][j])
        t += int(proc[j])
        if t > int(due[j]):
            twt += int(weight[j]) * (t - int(due[j]))
        prev = j
    if len(seen) != n:
        return False, 0.0, "incomplete_permutation"
    return True, float(twt), "ok"


def check_feasibility_u4b03(data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    """U4B_03: Graph Coloring (minimize number of distinct colors)."""
    n = int(data["n_nodes"])
    edges = data["edges"]
    if not isinstance(out, list) or len(out) != n:
        return False, 0.0, f"expected_color_list_len_{n}"
    colors: set[int] = set()
    for i, c in enumerate(out):
        if not isinstance(c, int) or isinstance(c, bool) or c < 0 or c >= n:
            return False, 0.0, f"invalid_color_node_{i}:{c}"
        colors.add(c)
    for u, v in edges:
        if out[u] == out[v]:
            return False, 0.0, f"adjacent_same_color:{u}-{v}={out[u]}"
    return True, float(len(colors)), "ok"


def check_feasibility_u4b04(data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    """U4B_04: 2D Strip Packing without rotation (minimize strip height)."""
    sw = int(data["strip_width"])
    rects = data["rects"]
    n = len(rects)
    if not isinstance(out, list) or len(out) != n:
        return False, 0.0, f"expected_coords_len_{n}"
    boxes: list[tuple[int, int, int, int]] = []
    max_h = 0
    for i, pos in enumerate(out):
        if not isinstance(pos, (list, tuple)) or len(pos) != 2:
            return False, 0.0, f"bad_coord_entry_{i}"
        x, y = pos[0], pos[1]
        if not isinstance(x, int) or isinstance(x, bool) or not isinstance(y, int) or isinstance(y, bool):
            return False, 0.0, f"non_int_coord_{i}"
        w, h = int(rects[i][0]), int(rects[i][1])
        if x < 0 or y < 0 or x + w > sw:
            return False, 0.0, f"strip_bound_violation_{i}:x={x},w={w},sw={sw}"
        boxes.append((x, y, x + w, y + h))
        if y + h > max_h:
            max_h = y + h
    # Pairwise non-overlap check
    for i in range(n):
        x1, y1, x2, y2 = boxes[i]
        for j in range(i + 1, n):
            ax1, ay1, ax2, ay2 = boxes[j]
            if x1 < ax2 and ax1 < x2 and y1 < ay2 and ay1 < y2:
                return False, 0.0, f"rect_overlap:{i}_{j}"
    return True, float(max_h), "ok"


def check_feasibility_u4b05(data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    """U4B_05: Capacitated Vehicle Routing Problem (minimize total Euclidean route distance)."""
    cap = int(data["capacity"])
    dx, dy = float(data["depot"][0]), float(data["depot"][1])
    custs = data["customers"]
    n = len(custs)
    if not isinstance(out, list) or not out:
        return False, 0.0, "empty_routes"
    seen: set[int] = set()
    tot_dist = 0.0
    for r_idx, route in enumerate(out):
        if not isinstance(route, list) or not route:
            return False, 0.0, f"empty_or_bad_route_{r_idx}"
        load = 0
        px, py = dx, dy
        for c in route:
            if not isinstance(c, int) or isinstance(c, bool) or c < 0 or c >= n:
                return False, 0.0, f"invalid_customer:{c}"
            if c in seen:
                return False, 0.0, f"duplicate_customer:{c}"
            seen.add(c)
            cx, cy, dem = float(custs[c][0]), float(custs[c][1]), int(custs[c][2])
            load += dem
            if load > cap:
                return False, 0.0, f"route_cap_exceeded_{r_idx}:{load}>{cap}"
            tot_dist += math.hypot(cx - px, cy - py)
            px, py = cx, cy
        tot_dist += math.hypot(dx - px, dy - py)
    if len(seen) != n:
        return False, 0.0, f"unvisited_customers:{n - len(seen)}"
    return True, round(tot_dist, 4), "ok"


def check_feasibility_u4b06(data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    """U4B_06: Multiple-Choice Knapsack Problem (maximize total value subject to budget)."""
    budget = int(data["budget"])
    groups = data["groups"]
    g_cnt = len(groups)
    if not isinstance(out, list) or len(out) != g_cnt:
        return False, 0.0, f"expected_choices_len_{g_cnt}"
    tot_c = 0
    tot_v = 0
    for g_idx, ch in enumerate(out):
        if not isinstance(ch, int) or isinstance(ch, bool) or ch < 0 or ch >= len(groups[g_idx]):
            return False, 0.0, f"invalid_choice_group_{g_idx}:{ch}"
        c, v = int(groups[g_idx][ch][0]), int(groups[g_idx][ch][1])
        tot_c += c
        tot_v += v
    if tot_c > budget:
        return False, 0.0, f"budget_exceeded:{tot_c}>{budget}"
    return True, float(tot_v), "ok"


def check_unseen6_feasibility(problem_kind: str, data: dict[str, Any], out: Any) -> tuple[bool, float, str]:
    if problem_kind == "mkp4d":
        return check_feasibility_u4b01(data, out)
    if problem_kind == "sdst_twt":
        return check_feasibility_u4b02(data, out)
    if problem_kind == "graph_color":
        return check_feasibility_u4b03(data, out)
    if problem_kind == "strip2d":
        return check_feasibility_u4b04(data, out)
    if problem_kind == "cvrp":
        return check_feasibility_u4b05(data, out)
    if problem_kind == "mckp":
        return check_feasibility_u4b06(data, out)
    raise ValueError(f"Unknown unseen6 problem_kind: {problem_kind}")


# ==============================================================================
# 2. Exact Classical Baselines (Reference Ground Truth)
# ==============================================================================


def baseline_u4b01_norm_density_greedy(data: dict[str, Any]) -> list[int]:
    caps = data["capacities"]
    profits = data["profits"]
    weights = data["weights"]
    n = len(profits)
    ratios = []
    for i in range(n):
        w = weights[i]
        denom = sum(w[k] / caps[k] for k in range(4))
        ratios.append(profits[i] / max(1e-9, denom))
    order = sorted(range(n), key=lambda i: (-ratios[i], i))
    rem = list(caps)
    chosen: list[int] = []
    for i in order:
        w = weights[i]
        if w[0] <= rem[0] and w[1] <= rem[1] and w[2] <= rem[2] and w[3] <= rem[3]:
            chosen.append(i)
            rem[0] -= w[0]
            rem[1] -= w[1]
            rem[2] -= w[2]
            rem[3] -= w[3]
    return chosen


def baseline_u4b02_wspt(data: dict[str, Any]) -> list[int]:
    n = int(data["n_jobs"])
    proc = data["proc"]
    weight = data["weight"]
    return sorted(range(n), key=lambda j: (-(float(weight[j]) / float(proc[j])), j))


def baseline_u4b03_welsh_powell(data: dict[str, Any]) -> list[int]:
    n = int(data["n_nodes"])
    adj = [set() for _ in range(n)]
    for u, v in data["edges"]:
        adj[u].add(v)
        adj[v].add(u)
    order = sorted(range(n), key=lambda u: (-len(adj[u]), u))
    colors = [-1] * n
    for u in order:
        used = {colors[v] for v in adj[u] if colors[v] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[u] = c
    return colors


def baseline_u4b04_bld_height(data: dict[str, Any]) -> list[list[int]]:
    sw = int(data["strip_width"])
    rects = data["rects"]
    n = len(rects)
    order = sorted(range(n), key=lambda i: (-int(rects[i][1]), i))
    placed: list[tuple[int, int, int, int]] = []  # (x1, y1, x2, y2)
    coords: list[list[int]] = [[0, 0] for _ in range(n)]
    cand_xs: list[int] = [0]
    seen_xs: set[int] = {0}
    for idx in order:
        w, h = int(rects[idx][0]), int(rects[idx][1])
        best_x = 0
        best_y = 10**12
        for x in cand_xs:
            if x + w > sw:
                continue
            y = 0
            x2 = x + w
            for p0, p1, p2, p3 in placed:
                if p0 < x2 and x < p2:
                    if y + h <= p1:
                        break
                    if y < p3:
                        y = p3
            if y < best_y or (y == best_y and x < best_x):
                best_y = y
                best_x = x
        coords[idx] = [best_x, best_y]
        placed.append((best_x, best_y, best_x + w, best_y + h))
        placed.sort(key=lambda p: p[1])
        nx = best_x + w
        if nx < sw and nx not in seen_xs:
            seen_xs.add(nx)
            cand_xs.append(nx)
            cand_xs.sort()
    return coords


def baseline_u4b05_nearest_neighbor(data: dict[str, Any]) -> list[list[int]]:
    cap = int(data["capacity"])
    dx, dy = float(data["depot"][0]), float(data["depot"][1])
    custs = data["customers"]
    n = len(custs)
    unvisited = [True] * n
    rem_cnt = n
    routes: list[list[int]] = []
    while rem_cnt > 0:
        # Pick nearest unvisited to depot to start route
        best_first = -1
        best_d = 1e30
        for j in range(n):
            if unvisited[j]:
                d = math.hypot(custs[j][0] - dx, custs[j][1] - dy)
                if d < best_d - 1e-12:
                    best_d = d
                    best_first = j
        route = [best_first]
        unvisited[best_first] = False
        rem_cnt -= 1
        rem_cap = cap - int(custs[best_first][2])
        cx, cy = float(custs[best_first][0]), float(custs[best_first][1])
        while rem_cnt > 0:
            best_nxt = -1
            best_dn = 1e30
            for j in range(n):
                if unvisited[j] and int(custs[j][2]) <= rem_cap:
                    d = math.hypot(custs[j][0] - cx, custs[j][1] - cy)
                    if d < best_dn - 1e-12:
                        best_dn = d
                        best_nxt = j
            if best_nxt < 0:
                break
            route.append(best_nxt)
            unvisited[best_nxt] = False
            rem_cnt -= 1
            rem_cap -= int(custs[best_nxt][2])
            cx, cy = float(custs[best_nxt][0]), float(custs[best_nxt][1])
        routes.append(route)
    return routes


def baseline_u4b06_inc_density_greedy(data: dict[str, Any]) -> list[int]:
    budget = int(data["budget"])
    groups = data["groups"]
    g_cnt = len(groups)
    choice = []
    cur_cost = 0
    for g in range(g_cnt):
        best_k = min(range(len(groups[g])), key=lambda k: (int(groups[g][k][0]), -int(groups[g][k][1]), k))
        choice.append(best_k)
        cur_cost += int(groups[g][best_k][0])
    rem_b = budget - cur_cost
    while True:
        best_g = -1
        best_k = -1
        best_sc = -1e30
        for g in range(g_cnt):
            ck = choice[g]
            c0, v0 = int(groups[g][ck][0]), int(groups[g][ck][1])
            for k, (c1, v1) in enumerate(groups[g]):
                if k == ck:
                    continue
                dc = int(c1) - c0
                dv = int(v1) - v0
                if dv > 0 and dc <= rem_b:
                    sc = float(dv) / float(dc) if dc > 0 else 1e15 + float(dv)
                    if sc > best_sc + 1e-12:
                        best_sc = sc
                        best_g = g
                        best_k = k
        if best_g < 0:
            break
        old_c = int(groups[best_g][choice[best_g]][0])
        new_c = int(groups[best_g][best_k][0])
        choice[best_g] = best_k
        rem_b -= (new_c - old_c)
    return choice


# ==============================================================================
# 3. Minimal Zero-Hint 2-Function Priority Hooks (EXACT 0.000000% Identity)
# ==============================================================================


UNSEEN6_HOOK_SPECS: dict[str, UnseenPriorityHookSpec] = {
    # U4B_01: 4D 0-1 Knapsack (maximize profit)
    "mkp4d": UnseenPriorityHookSpec(
        problem_kind="mkp4d",
        fn_spec_text=(
            "Objective: Maximize total profit of selected items subject to 4-dimensional resource capacities.\n"
            "Fixed feasibility decoder iteratively adds one feasible unselected item at a time using two functions:\n"
            "1. `def score_a(profit, w, cap): -> float`\n"
            "   - Called once per item to compute a static base score `base_a`.\n"
            "   - `profit`: positive int; `w`: list of 4 non-negative ints `[w0, w1, w2, w3]`; `cap`: list of 4 positive ints `[C0, C1, C2, C3]`.\n"
            "2. `def score_b(profit, w, rem, cap, base_a): -> float`\n"
            "   - Called at each step ONLY on unselected items satisfying `w[k] <= rem[k]` for all `k in 0..3`.\n"
            "   - `rem`: list of 4 ints `[r0, r1, r2, r3]` (remaining capacities); `base_a`: float returned by `score_a`.\n"
            "   - The feasible unselected item with the HIGHEST `score_b(...)` is added (ties broken by highest `base_a`, then smallest index); stops when no remaining item fits."
        ),
        default_priority_code=(
            "def score_a(profit, w, cap):\n"
            "    denom = sum(w[k] / cap[k] for k in range(4))\n"
            "    return float(profit) / max(1e-9, denom)\n\n"
            "def score_b(profit, w, rem, cap, base_a):\n"
            "    return float(base_a)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    cap = x["capacities"]
    profits = x["profits"]
    weights = x["weights"]
    n = len(profits)
    base_a = [float(score_a(profits[i], weights[i], cap)) for i in range(n)]
    rem = [cap[0], cap[1], cap[2], cap[3]]
    active = list(range(n))
    chosen = []
    while active:
        next_active = []
        best_i = -1
        best_sc = -1e30
        best_ba = -1e30
        r0, r1, r2, r3 = rem[0], rem[1], rem[2], rem[3]
        for i in active:
            w = weights[i]
            if w[0] <= r0 and w[1] <= r1 and w[2] <= r2 and w[3] <= r3:
                next_active.append(i)
                ba = base_a[i]
                sc = float(score_b(profits[i], w, rem, cap, ba))
                if sc > best_sc + 1e-12 or (abs(sc - best_sc) <= 1e-12 and ba > best_ba + 1e-12):
                    best_sc = sc
                    best_ba = ba
                    best_i = i
        if best_i < 0:
            break
        chosen.append(best_i)
        wb = weights[best_i]
        rem[0] -= wb[0]
        rem[1] -= wb[1]
        rem[2] -= wb[2]
        rem[3] -= wb[3]
        active = [i for i in next_active if i != best_i]
    return chosen
'''.strip(),
    ),
    # U4B_02: Single-Machine SDST Total Weighted Tardiness (minimize)
    "sdst_twt": UnseenPriorityHookSpec(
        problem_kind="sdst_twt",
        fn_spec_text=(
            "Objective: Minimize total weighted tardiness `sum(weight[j] * max(0, finish_time[j] - due[j]))` for single-machine job sequencing with sequence-dependent setup times.\n"
            "Fixed feasibility decoder builds a complete job permutation step-by-step using two functions:\n"
            "1. `def score_a(proc, weight, due, mean_setup): -> float`\n"
            "   - Called once per job `j` to compute a static score `base_a` (also picks the first job with highest `score_a`).\n"
            "   - `proc`: positive int processing time; `weight`: positive int priority weight; `due`: positive int due date; `mean_setup`: float average incoming setup time.\n"
            "2. `def score_b(proc, weight, due, setup_from_prev, cur_time, base_a, rem_jobs): -> float`\n"
            "   - Called at each subsequent step on every unscheduled job `j`.\n"
            "   - `setup_from_prev`: non-negative int setup time from previous job to `j`; `cur_time`: int current machine clock; `base_a`: float from `score_a`; `rem_jobs`: int count of unscheduled jobs.\n"
            "   - The unscheduled job with the HIGHEST `score_b(...)` is scheduled next (ties broken by highest `base_a`, then smallest index)."
        ),
        default_priority_code=(
            "def score_a(proc, weight, due, mean_setup):\n"
            "    return float(weight) / float(proc)\n\n"
            "def score_b(proc, weight, due, setup_from_prev, cur_time, base_a, rem_jobs):\n"
            "    return float(base_a)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    n = int(x["n_jobs"])
    proc = x["proc"]
    weight = x["weight"]
    due = x["due"]
    setup = x["setup"]
    denom = max(1, n - 1)
    mean_s = [sum(setup[i][j] for i in range(n) if i != j) / denom for j in range(n)]
    base_a = [float(score_a(proc[j], weight[j], due[j], mean_s[j])) for j in range(n)]
    unsched = list(range(n))
    first = max(unsched, key=lambda j: (base_a[j], -j))
    order = [first]
    unsched = [j for j in unsched if j != first]
    cur_t = int(proc[first])
    prev = first
    while unsched:
        rem_cnt = len(unsched)
        s_row = setup[prev]
        best_j = unsched[0]
        best_sc = -1e30
        best_ba = -1e30
        for j in unsched:
            ba = base_a[j]
            sc = float(score_b(proc[j], weight[j], due[j], s_row[j], cur_t, ba, rem_cnt))
            if sc > best_sc + 1e-12 or (abs(sc - best_sc) <= 1e-12 and ba > best_ba + 1e-12):
                best_sc = sc
                best_ba = ba
                best_j = j
        cur_t += int(s_row[best_j]) + int(proc[best_j])
        order.append(best_j)
        prev = best_j
        unsched = [j for j in unsched if j != best_j]
    return order
'''.strip(),
    ),
    # U4B_03: Graph Coloring (minimize number of colors)
    "graph_color": UnseenPriorityHookSpec(
        problem_kind="graph_color",
        fn_spec_text=(
            "Objective: Minimize the number of distinct non-negative integer colors used to properly color all vertices of an undirected graph (adjacent vertices must have different colors).\n"
            "Fixed feasibility decoder colors one uncolored vertex per step with the smallest valid non-negative color using two functions:\n"
            "1. `def score_a(deg, nbr_deg_sum, n_nodes): -> float`\n"
            "   - Called once per vertex `u` to compute a static score `base_a`.\n"
            "   - `deg`: int degree of `u`; `nbr_deg_sum`: int sum of degrees of `u`'s neighbors; `n_nodes`: int total vertices.\n"
            "2. `def score_b(deg, sat_deg, uncolored_deg, nbr_deg_sum, base_a, step, n_nodes): -> float`\n"
            "   - Called at each step on every uncolored vertex `u`.\n"
            "   - `sat_deg`: int number of distinct colors currently used among `u`'s neighbors; `uncolored_deg`: int count of uncolored neighbors of `u`; `base_a`: float from `score_a`; `step`: int current step `0..n_nodes-1`.\n"
            "   - The uncolored vertex with the HIGHEST `score_b(...)` is colored next (ties broken by highest `base_a`, then smallest index)."
        ),
        default_priority_code=(
            "def score_a(deg, nbr_deg_sum, n_nodes):\n"
            "    return float(deg)\n\n"
            "def score_b(deg, sat_deg, uncolored_deg, nbr_deg_sum, base_a, step, n_nodes):\n"
            "    return float(base_a)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    n = int(x["n_nodes"])
    adj = [[] for _ in range(n)]
    for u, v in x["edges"]:
        adj[u].append(v)
        adj[v].append(u)
    degs = [len(adj[u]) for u in range(n)]
    nbr_deg_sum = [sum(degs[v] for v in adj[u]) for u in range(n)]
    base_a = [float(score_a(degs[u], nbr_deg_sum[u], n)) for u in range(n)]
    colors = [-1] * n
    nbr_cols = [set() for _ in range(n)]
    uncol_deg = list(degs)
    uncolored = list(range(n))
    for step in range(n):
        best_u = uncolored[0]
        best_sc = -1e30
        best_ba = -1e30
        for u in uncolored:
            ba = base_a[u]
            sc = float(score_b(degs[u], len(nbr_cols[u]), uncol_deg[u], nbr_deg_sum[u], ba, step, n))
            if sc > best_sc + 1e-12 or (abs(sc - best_sc) <= 1e-12 and ba > best_ba + 1e-12):
                best_sc = sc
                best_ba = ba
                best_u = u
        used = nbr_cols[best_u]
        c = 0
        while c in used:
            c += 1
        colors[best_u] = c
        for v in adj[best_u]:
            if colors[v] < 0:
                nbr_cols[v].add(c)
                uncol_deg[v] -= 1
        uncolored = [u for u in uncolored if u != best_u]
    return colors
'''.strip(),
    ),
    # U4B_04: 2D Rectangular Strip Packing (minimize height)
    "strip2d": UnseenPriorityHookSpec(
        problem_kind="strip2d",
        fn_spec_text=(
            "Objective: Minimize total strip height for 2D non-overlapping axis-aligned rectangular strip packing (no rotation) inside fixed width `strip_w`.\n"
            "Fixed feasibility decoder sorts rectangles and places each at a valid non-overlapping candidate corner `(x, y)` using two functions:\n"
            "1. `def score_a(w, h, strip_w): -> float`\n"
            "   - Rectangles are placed in DESCENDING order of `score_a(w, h, strip_w)` (ties broken by smallest index).\n"
            "2. `def score_b(x, y, w, h, strip_w, cur_max_h): -> float`\n"
            "   - Called on each valid non-overlapping candidate placement `(x, y)` for the current rectangle.\n"
            "   - Placed at the candidate `(x, y)` with the HIGHEST `score_b(...)`."
        ),
        default_priority_code=(
            "def score_a(w, h, strip_w):\n"
            "    return float(h)\n\n"
            "def score_b(x, y, w, h, strip_w, cur_max_h):\n"
            "    return -float(y) * float(strip_w + 1) - float(x)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    sw = int(x["strip_width"])
    rects = x["rects"]
    n = len(rects)
    order = sorted(range(n), key=lambda i: (-float(score_a(rects[i][0], rects[i][1], sw)), i))
    placed = []
    coords = [[0, 0] for _ in range(n)]
    cand_xs = [0]
    seen_xs = {0}
    cur_max_h = 0
    for idx in order:
        w, h = int(rects[idx][0]), int(rects[idx][1])
        best_x = 0
        best_y = 0
        best_sc = -1e30
        for cx in cand_xs:
            if cx + w > sw:
                continue
            y = 0
            cx2 = cx + w
            for p0, p1, p2, p3 in placed:
                if p0 < cx2 and cx < p2:
                    if y + h <= p1:
                        break
                    if y < p3:
                        y = p3
            sc = float(score_b(cx, y, w, h, sw, cur_max_h))
            if sc > best_sc + 1e-12:
                best_sc = sc
                best_x = cx
                best_y = y
        coords[idx] = [best_x, best_y]
        placed.append((best_x, best_y, best_x + w, best_y + h))
        placed.sort(key=lambda p: p[1])
        if best_y + h > cur_max_h:
            cur_max_h = best_y + h
        nx = best_x + w
        if nx < sw and nx not in seen_xs:
            seen_xs.add(nx)
            cand_xs.append(nx)
            cand_xs.sort()
    return coords
'''.strip(),
    ),
    # U4B_05: Capacitated Vehicle Routing Problem CVRP (minimize total distance)
    "cvrp": UnseenPriorityHookSpec(
        problem_kind="cvrp",
        fn_spec_text=(
            "Objective: Minimize total Euclidean travel distance of capacity-constrained vehicle routes starting and ending at the depot and visiting every customer exactly once.\n"
            "Fixed feasibility decoder constructs routes sequentially using two functions:\n"
            "1. `def score_a(dist_depot, demand, cap): -> float`\n"
            "   - Called on unvisited customers when starting a new empty vehicle route; selects the customer with HIGHEST `score_a(...)`.\n"
            "2. `def score_b(dist_cur, dist_depot, cur_dist_depot, demand, rem_cap, cap): -> float`\n"
            "   - Called on unvisited customers fitting within remaining vehicle capacity `demand <= rem_cap`.\n"
            "   - Appends the feasible customer with HIGHEST `score_b(...)`; returns to depot when none fits."
        ),
        default_priority_code=(
            "def score_a(dist_depot, demand, cap):\n"
            "    return -float(dist_depot)\n\n"
            "def score_b(dist_cur, dist_depot, cur_dist_depot, demand, rem_cap, cap):\n"
            "    return -float(dist_cur)\n"
        ),
        decoder_tail_code=r'''
import math as _m

def solve(x):
    cap = int(x["capacity"])
    dx, dy = float(x["depot"][0]), float(x["depot"][1])
    custs = x["customers"]
    n = len(custs)
    d_dep = [_m.hypot(custs[i][0] - dx, custs[i][1] - dy) for i in range(n)]
    dems = [int(custs[i][2]) for i in range(n)]
    unvis = list(range(n))
    routes = []
    while unvis:
        best_f = unvis[0]
        best_sc = -1e30
        for j in unvis:
            sc = float(score_a(d_dep[j], dems[j], cap))
            if sc > best_sc + 1e-12:
                best_sc = sc
                best_f = j
        route = [best_f]
        unvis = [j for j in unvis if j != best_f]
        rem_cap = cap - dems[best_f]
        cx, cy = float(custs[best_f][0]), float(custs[best_f][1])
        cur_dd = d_dep[best_f]
        while unvis:
            best_nxt = -1
            best_ns = -1e30
            for j in unvis:
                if dems[j] <= rem_cap:
                    dc = _m.hypot(custs[j][0] - cx, custs[j][1] - cy)
                    sc = float(score_b(dc, d_dep[j], cur_dd, dems[j], rem_cap, cap))
                    if sc > best_ns + 1e-12:
                        best_ns = sc
                        best_nxt = j
            if best_nxt < 0:
                break
            route.append(best_nxt)
            unvis = [j for j in unvis if j != best_nxt]
            rem_cap -= dems[best_nxt]
            cx, cy = float(custs[best_nxt][0]), float(custs[best_nxt][1])
            cur_dd = d_dep[best_nxt]
        routes.append(route)
    return routes
'''.strip(),
    ),
    # U4B_06: Multiple-Choice Knapsack Problem (maximize total value)
    "mckp": UnseenPriorityHookSpec(
        problem_kind="mckp",
        fn_spec_text=(
            "Objective: Maximize total value by choosing exactly one item from each group subject to a total cost budget.\n"
            "Fixed feasibility decoder starts from the minimum-cost option per group and iteratively upgrades one group at a time using two functions:\n"
            "1. `def score_a(d_val, d_cost, cur_val, new_val, group_cost_span): -> float`\n"
            "   - Computes a base upgrade score `base_a` for moving a group from current option to a higher-value option (`d_val > 0`, `d_cost <= rem_budget`).\n"
            "2. `def score_b(d_val, d_cost, rem_budget, budget, base_a, cur_val, new_val): -> float`\n"
            "   - Scores each feasible positive-value upgrade at the current budget state; applies the upgrade with HIGHEST `score_b(...)` until none fits."
        ),
        default_priority_code=(
            "def score_a(d_val, d_cost, cur_val, new_val, group_cost_span):\n"
            "    return float(d_val) / float(d_cost) if d_cost > 0 else 1e15 + float(d_val)\n\n"
            "def score_b(d_val, d_cost, rem_budget, budget, base_a, cur_val, new_val):\n"
            "    return float(base_a)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    budget = int(x["budget"])
    groups = x["groups"]
    g_cnt = len(groups)
    choice = []
    cur_cost = 0
    spans = []
    for g in range(g_cnt):
        cs = [int(it[0]) for it in groups[g]]
        spans.append(max(1, max(cs) - min(cs)))
        bk = min(range(len(groups[g])), key=lambda k: (int(groups[g][k][0]), -int(groups[g][k][1]), k))
        choice.append(bk)
        cur_cost += int(groups[g][bk][0])
    rem_b = budget - cur_cost
    # Precompute current upgrade candidates (k, dc, dv, v0, v1, ba) per group; only refresh upgraded group!
    grp_cands = []
    def _build_grp_cands(g_i):
        ck = choice[g_i]
        c0, v0 = int(groups[g_i][ck][0]), int(groups[g_i][ck][1])
        sp = spans[g_i]
        res = []
        for k, (c1, v1) in enumerate(groups[g_i]):
            if k == ck:
                continue
            dc = int(c1) - c0
            dv = int(v1) - v0
            if dv > 0:
                ba = float(score_a(dv, dc, v0, int(v1), sp))
                res.append((k, dc, dv, v0, int(v1), ba))
        return res
    for g in range(g_cnt):
        grp_cands.append(_build_grp_cands(g))
    while True:
        best_g = -1
        best_k = -1
        best_sc = -1e30
        for g in range(g_cnt):
            for k, dc, dv, v0, v1, ba in grp_cands[g]:
                if dc <= rem_b:
                    sc = float(score_b(dv, dc, rem_b, budget, ba, v0, v1))
                    if sc > best_sc + 1e-12:
                        best_sc = sc
                        best_g = g
                        best_k = k
        if best_g < 0:
            break
        rem_b -= int(groups[best_g][best_k][0]) - int(groups[best_g][choice[best_g]][0])
        choice[best_g] = best_k
        grp_cands[best_g] = _build_grp_cands(best_g)
    return choice
'''.strip(),
    ),
}


def wrap_unseen6_priority_code(task: Unseen6Task, priority_code: str) -> str:
    src = str(priority_code or "").strip()
    if not src or "def score_a(" not in src or "def score_b(" not in src:
        return ""
    if "\ndef solve(" in src or src.startswith("def solve("):
        src = src.split("def solve(")[0].rstrip()
    hook = UNSEEN6_HOOK_SPECS[task.problem_kind]
    return src + "\n\n" + hook.decoder_tail_code + "\n"


# ==============================================================================
# 4. Deterministic Instance Generators (10 Visible + 20 ~2x OOD Shifted Each)
# ==============================================================================


def _gen_u4b01_mkp4d(rng: random.Random, n: int, ood: bool) -> dict[str, Any]:
    """4D 0-1 Knapsack with asymmetric bottleneck dimensions & decoy items."""
    weights: list[list[int]] = []
    profits: list[int] = []
    # Pick 1-2 tight bottleneck dims in each instance
    tight_dims = rng.sample([0, 1, 2, 3], 2 if ood else 1)
    for i in range(n):
        mode = rng.random()
        if mode < 0.30:
            # Decoy items: heavy on tight dim(s), light on slack dims -> look attractive under uniform L1 density!
            w = [rng.randint(8, 28) for _ in range(4)]
            for td in tight_dims:
                w[td] = rng.randint(55, 115) if not ood else rng.randint(65, 130)
            p = int(round(sum(w) * rng.uniform(1.35, 1.75)))
        elif mode < 0.72:
            # Complementary balanced items: moderate on tight dims, heavier on slack dims, strong true profit/bottleneck
            w = [rng.randint(35, 95) for _ in range(4)]
            for td in tight_dims:
                w[td] = rng.randint(15, 42)
            p = int(round(sum(w) * rng.uniform(1.18, 1.52)))
        else:
            # General correlated random items
            w = [rng.randint(12, 95) for _ in range(4)]
            p = int(round(sum(w) * rng.uniform(0.85, 1.45) + rng.randint(20, 90)))
        weights.append(w)
        profits.append(max(10, p))

    col_sums = [sum(w[k] for w in weights) for k in range(4)]
    caps: list[int] = []
    for k in range(4):
        if k in tight_dims:
            ratio = rng.uniform(0.28, 0.38) if ood else rng.uniform(0.32, 0.42)
        else:
            ratio = rng.uniform(0.58, 0.75)
        caps.append(max(max(w[k] for w in weights) + 5, int(round(col_sums[k] * ratio))))
    return {"capacities": caps, "profits": profits, "weights": weights}


def _gen_u4b02_sdst_twt(rng: random.Random, n: int, ood: bool) -> dict[str, Any]:
    """Single-machine weighted tardiness with clustered family-dependent setup times (strictly base > 0)."""
    n_fam = 5 if ood else 4
    fams = [rng.randint(0, n_fam - 1) for _ in range(n)]
    proc = [rng.randint(8, 42) if not ood else rng.randint(10, 55) for _ in range(n)]
    weight = [rng.randint(1, 20) if not ood else rng.randint(1, 30) for _ in range(n)]
    setup = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                setup[i][j] = 0
            elif fams[i] == fams[j]:
                setup[i][j] = rng.randint(1, 5)
            else:
                setup[i][j] = rng.randint(24, 58) if ood else rng.randint(18, 44)
    total_p = sum(proc)
    # Tight due dates (centered around 0.25..0.85 of total_p) -> guaranteed strictly positive tardiness
    due = []
    for j in range(n):
        d_low = max(proc[j] + 5, int(total_p * (0.15 if ood else 0.18)))
        d_high = max(d_low + 10, int(total_p * (0.72 if ood else 0.78)))
        due.append(rng.randint(d_low, d_high))
    return {"n_jobs": n, "proc": proc, "weight": weight, "due": due, "setup": setup}


def _gen_u4b03_graph_color(rng: random.Random, n: int, ood: bool) -> dict[str, Any]:
    """Biased-density clustered random geometric + planted-bottleneck graph for coloring."""
    # Place nodes in 4-6 spatial clusters + background; connect geometric neighbors + cross-cluster bridges
    n_clust = 6 if ood else 4
    centers = [(rng.uniform(0.12, 0.88), rng.uniform(0.12, 0.88)) for _ in range(n_clust)]
    pts: list[tuple[float, float]] = []
    for i in range(n):
        if rng.random() < 0.80:
            cx, cy = centers[i % n_clust]
            px = min(1.0, max(0.0, cx + rng.gauss(0.0, 0.085)))
            py = min(1.0, max(0.0, cy + rng.gauss(0.0, 0.085)))
        else:
            px, py = rng.random(), rng.random()
        pts.append((px, py))
    rad = 0.185 if ood else 0.235
    rad2 = rad * rad
    edge_set: set[tuple[int, int]] = set()
    for i in range(n):
        xi, yi = pts[i]
        for j in range(i + 1, n):
            dx = xi - pts[j][0]
            dy = yi - pts[j][1]
            if dx * dx + dy * dy <= rad2:
                edge_set.add((i, j))
    # Add sparse random long-range edges to create non-trivial chromatic constraints
    n_extra = int(n * (1.8 if ood else 1.4))
    for _ in range(n_extra):
        u = rng.randint(0, n - 1)
        v = rng.randint(0, n - 1)
        if u != v:
            a, b = (u, v) if u < v else (v, u)
            edge_set.add((a, b))
    return {"n_nodes": n, "edges": [[u, v] for u, v in sorted(edge_set)]}


def _gen_u4b04_strip2d(rng: random.Random, n: int, ood: bool) -> dict[str, Any]:
    """2D Strip Packing with mixed wide-short, narrow-tall, and medium rectangles."""
    sw = 120 if ood else 100
    rects: list[list[int]] = []
    for _ in range(n):
        r = rng.random()
        if r < 0.30:
            w = rng.randint(int(sw * 0.38), int(sw * 0.72))
            h = rng.randint(8, 26)
        elif r < 0.62:
            w = rng.randint(8, int(sw * 0.26))
            h = rng.randint(30, 72 if ood else 60)
        else:
            w = rng.randint(14, int(sw * 0.45))
            h = rng.randint(14, 48)
        rects.append([w, h])
    return {"strip_width": sw, "rects": rects}


def _gen_u4b05_cvrp(rng: random.Random, n: int, ood: bool) -> dict[str, Any]:
    """Clustered + outlier Capacitated Vehicle Routing Problem."""
    cap = 140 if ood else 100
    depot = [500, 500]
    n_cl = 6 if ood else 4
    centers = [(rng.randint(120, 880), rng.randint(120, 880)) for _ in range(n_cl)]
    customers: list[list[int]] = []
    for i in range(n):
        if rng.random() < 0.78:
            cx, cy = centers[i % n_cl]
            x = min(990, max(10, int(round(cx + rng.gauss(0, 85)))))
            y = min(990, max(10, int(round(cy + rng.gauss(0, 85)))))
        else:
            x = rng.randint(20, 980)
            y = rng.randint(20, 980)
        dem = rng.randint(8, 38 if ood else 30)
        customers.append([x, y, dem])
    return {"capacity": cap, "depot": depot, "customers": customers}


def _gen_u4b06_mckp(rng: random.Random, n_groups: int, ood: bool) -> dict[str, Any]:
    """Multiple-Choice Knapsack Problem with non-convex marginal value jumps."""
    groups: list[list[list[int]]] = []
    min_sum = 0
    max_sum = 0
    for _ in range(n_groups):
        k = rng.randint(6, 8) if ood else rng.randint(5, 7)
        base_c = rng.randint(10, 35)
        base_v = int(round(base_c * rng.uniform(1.0, 1.5)))
        opts = [[base_c, base_v]]
        c = base_c
        v = base_v
        for step in range(1, k):
            dc = rng.randint(8, 34)
            # Non-monotonic marginal rates (some later options give high jump)
            if step == k - 1 and rng.random() < 0.45:
                dv = int(round(dc * rng.uniform(1.6, 2.5)))
            else:
                dv = int(round(dc * rng.uniform(0.75, 1.85)))
            c += dc
            v += max(1, dv)
            opts.append([c, v])
        min_sum += opts[0][0]
        max_sum += opts[-1][0]
        groups.append(opts)
    frac = rng.uniform(0.36, 0.48) if ood else rng.uniform(0.40, 0.52)
    budget = min_sum + max(20, int(round((max_sum - min_sum) * frac)))
    return {"budget": budget, "groups": groups}


# ==============================================================================
# 5. Build, Freeze Manifest & Load Frozen 6-Task Suite
# ==============================================================================


def build_unseen6_tasks(seed: int = 0) -> list[Unseen6Task]:
    """Deterministically generate all 6 unseen optimization tasks (`U4B_01..U4B_06`)."""
    rng_vis = random.Random(20261203 + 11000 + int(seed) * 613)
    rng_hid = random.Random(20261203 + 77777 + int(seed) * 9973)

    specs_cfg = [
        ("U4B_01", 1, "mkp4d", "maximize", "dict {capacities: list[int](4), profits: list[int], weights: list[list[int](4)]} -> list[int]", "NormDensityGreedy",
         lambda r, o: _gen_u4b01_mkp4d(r, r.randint(130, 200) if o else r.randint(60, 90), o), baseline_u4b01_norm_density_greedy),
        ("U4B_02", 1, "sdst_twt", "minimize", "dict {n_jobs: int, proc: list[int], weight: list[int], due: list[int], setup: list[list[int]]} -> list[int]", "WSPT",
         lambda r, o: _gen_u4b02_sdst_twt(r, r.randint(75, 120) if o else r.randint(35, 55), o), baseline_u4b02_wspt),
        ("U4B_03", 1, "graph_color", "minimize", "dict {n_nodes: int, edges: list[list[int](2)]} -> list[int]", "WelshPowell",
         lambda r, o: _gen_u4b03_graph_color(r, r.randint(130, 200) if o else r.randint(60, 90), o), baseline_u4b03_welsh_powell),
        ("U4B_04", 2, "strip2d", "minimize", "dict {strip_width: int, rects: list[list[int](2)]} -> list[list[int](2)]", "BLD-Height",
         lambda r, o: _gen_u4b04_strip2d(r, r.randint(75, 110) if o else r.randint(35, 55), o), baseline_u4b04_bld_height),
        ("U4B_05", 2, "cvrp", "minimize", "dict {capacity: int, depot: [x,y], customers: list[[x,y,dem]]} -> list[list[int]]", "NearestNeighbor",
         lambda r, o: _gen_u4b05_cvrp(r, r.randint(80, 120) if o else r.randint(35, 55), o), baseline_u4b05_nearest_neighbor),
        ("U4B_06", 2, "mckp", "maximize", "dict {budget: int, groups: list[list[[cost,val]]]} -> list[int]", "IncDensityGreedy",
         lambda r, o: _gen_u4b06_mckp(r, r.randint(70, 100) if o else r.randint(30, 45), o), baseline_u4b06_inc_density_greedy),
    ]

    tasks: list[Unseen6Task] = []
    for tid, part, kind, sense, schema, bname, gen_fn, base_fn in specs_cfg:
        vis_list: list[OptInstance] = []
        for i in range(10):
            d = gen_fn(rng_vis, False)
            ok, val, msg = check_unseen6_feasibility(kind, d, base_fn(d))
            assert ok and val > 0.0, f"{tid} vis_{i:02d} baseline failed: ok={ok}, val={val}, msg={msg}"
            vis_list.append(OptInstance(f"{tid}_vis_{i:02d}", d, val))
        hid_list: list[OptInstance] = []
        for i in range(20):
            d = gen_fn(rng_hid, True)
            ok, val, msg = check_unseen6_feasibility(kind, d, base_fn(d))
            assert ok and val > 0.0, f"{tid} ood_{i:02d} baseline failed: ok={ok}, val={val}, msg={msg}"
            hid_list.append(OptInstance(f"{tid}_ood_{i:02d}", d, val))
        tasks.append(
            Unseen6Task(
                task_id=tid,
                part=part,
                problem_kind=kind,
                objective_sense=sense,
                entrypoint="solve",
                input_schema=schema,
                baseline_name=bname,
                visible_instances=tuple(vis_list),
                hidden_ood_instances=tuple(hid_list),
            )
        )
    return tasks


# ==============================================================================
# 6. OS-Isolated Judge (`Unseen6Judge`) Supporting Both Maximize & Minimize
# ==============================================================================


class Unseen6Judge:
    """OS-isolated evaluator & strict Feasibility Checker for Unseen-6 optimization tasks."""

    def __init__(self, *, executor: ToolExecutionProtocol | None = None) -> None:
        self.executor = executor or ToolExecutionProtocol()

    def evaluate_instances(
        self,
        task: Unseen6Task,
        candidate_code: str,
        *,
        instances: Sequence[OptInstance],
        total_timeout_sec: float,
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

        total_cap_ms = float(total_timeout_sec) * 1000.0
        res = self.executor.execute_python_json(
            _DOMAIN_B_EVAL_WORKER,
            payload={
                "code": code,
                "concept_lib_code": "",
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
        cand_vals: list[float] = []
        per_inst: list[dict[str, Any]] = []
        fail_msgs: list[str] = []
        max_case_ms = 0.0
        is_max = task.objective_sense == "maximize"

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
            ok_f, cand_val, f_msg = check_unseen6_feasibility(task.problem_kind, inst.data, item.get("actual"))
            if not ok_f:
                fail_msgs.append(f"i{idx}:INFEASIBLE({f_msg})")
                per_inst.append({"id": inst.instance_id, "feasible": False, "base_cost": inst.baseline_cost, "cand_cost": None, "gain_pct": -100.0, "ms": ms, "reason": f_msg})
                continue
            feas_cnt += 1
            if is_max:
                gp = 100.0 * (cand_val - inst.baseline_cost) / max(1e-9, inst.baseline_cost)
            else:
                gp = 100.0 * (inst.baseline_cost - cand_val) / max(1e-9, inst.baseline_cost)
            gains.append(gp)
            cand_vals.append(cand_val)
            per_inst.append(
                {
                    "id": inst.instance_id,
                    "feasible": True,
                    "base_cost": inst.baseline_cost,
                    "cand_cost": cand_val,
                    "gain_pct": round(gp, 3),
                    "ms": ms,
                    "reason": "ok",
                }
            )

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
            "mean_cand_cost": round(sum(cand_vals) / len(cand_vals), 3) if feasible_all and cand_vals else None,
            "total_ms": round(total_ms, 2),
            "max_case_ms": round(max_case_ms, 2),
            "failure_summary": " | ".join(fail_msgs[:4]) if fail_msgs else "ok",
            "per_instance": per_inst,
            "code": code,
        }

    def evaluate_visible(self, task: Unseen6Task, candidate_code: str) -> dict[str, Any]:
        return self.evaluate_instances(
            task,
            candidate_code,
            instances=task.visible_instances,
            total_timeout_sec=DOMAIN_B_VISIBLE_TOTAL_TIMEOUT_SEC,
        )

    def evaluate_hidden_ood(self, task: Unseen6Task, candidate_code: str) -> dict[str, Any]:
        return self.evaluate_instances(
            task,
            candidate_code,
            instances=task.hidden_ood_instances,
            total_timeout_sec=DOMAIN_B_HIDDEN_TOTAL_TIMEOUT_SEC,
        )


def verify_all_unseen6_base_hooks_zero_boost(
    tasks: Sequence[Unseen6Task],
    judge: Unseen6Judge,
    *,
    max_hidden_ms: float = 500.0,
) -> dict[str, Any]:
    """Mechanically assert EXACT `0.000000%` match AND `<= 500ms` runtime across ALL 6 unseen hooks."""
    out: dict[str, Any] = {}
    for t in tasks:
        hook = UNSEEN6_HOOK_SPECS[t.problem_kind]
        wrapped = wrap_unseen6_priority_code(t, hook.default_priority_code)
        vr = judge.evaluate_visible(t, wrapped)
        hr = judge.evaluate_hidden_ood(t, wrapped)
        vg = float(vr["mean_gain_pct"])
        hg = float(hr["mean_gain_pct"])
        vms = float(vr["total_ms"])
        hms = float(hr["total_ms"])
        ok_zero = bool(
            vr["feasible_all"]
            and hr["feasible_all"]
            and abs(vg) < 1e-6
            and abs(hg) < 1e-6
            and vms <= max_hidden_ms
            and hms <= max_hidden_ms
        )
        rec = {
            "task_id": t.task_id,
            "part": t.part,
            "problem_kind": t.problem_kind,
            "objective_sense": t.objective_sense,
            "baseline_name": t.baseline_name,
            "vis_feasible": f"{vr['feasible_count']}/{vr['total_instances']}",
            "vis_mean_gain_pct": vg,
            "vis_total_ms": vms,
            "vis_mean_base": vr["mean_base_cost"],
            "hid_feasible": f"{hr['feasible_count']}/{hr['total_instances']}",
            "hid_mean_gain_pct": hg,
            "hid_total_ms": hms,
            "hid_mean_base": hr["mean_base_cost"],
            "exact_zero_match": ok_zero,
        }
        out[t.task_id] = rec
        if not ok_zero:
            raise RuntimeError(f"UNSEEN6_BASE_HOOK_ZERO_MATCH_FAILED on {t.task_id}: {rec}")
    return out


# ==============================================================================
# 7. Freeze Manifest & Strict Zero Eval-Leak Auditor
# ==============================================================================


def _serialize_task_payload(t: Unseen6Task) -> dict[str, Any]:
    return {
        "task_id": t.task_id,
        "part": t.part,
        "problem_kind": t.problem_kind,
        "objective_sense": t.objective_sense,
        "entrypoint": t.entrypoint,
        "input_schema": t.input_schema,
        "baseline_name": t.baseline_name,
        "visible_instances": [
            {"instance_id": x.instance_id, "baseline_cost": x.baseline_cost, "data": x.data}
            for x in t.visible_instances
        ],
        "hidden_ood_instances": [
            {"instance_id": x.instance_id, "baseline_cost": x.baseline_cost, "data": x.data}
            for x in t.hidden_ood_instances
        ],
    }


def _deserialize_task_payload(obj: dict[str, Any]) -> Unseen6Task:
    return Unseen6Task(
        task_id=str(obj["task_id"]),
        part=int(obj["part"]),
        problem_kind=str(obj["problem_kind"]),
        objective_sense=str(obj["objective_sense"]),
        entrypoint=str(obj["entrypoint"]),
        input_schema=str(obj["input_schema"]),
        baseline_name=str(obj["baseline_name"]),
        visible_instances=tuple(
            OptInstance(str(x["instance_id"]), x["data"], float(x["baseline_cost"]))
            for x in obj["visible_instances"]
        ),
        hidden_ood_instances=tuple(
            OptInstance(str(x["instance_id"]), x["data"], float(x["baseline_cost"]))
            for x in obj["hidden_ood_instances"]
        ),
    )


def freeze_unseen6_suite_manifest(
    *,
    seed: int = 0,
    data_dir: Path = DEFAULT_DATA_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate all 6 unseen tasks, assert 0.000000% base hooks, write frozen JSON data & SHA-256 manifest."""
    if manifest_path.is_file() and not overwrite:
        return load_and_verify_frozen_manifest(manifest_path=manifest_path, data_dir=data_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_unseen6_tasks(seed=seed)
    judge = Unseen6Judge(executor=ToolExecutionProtocol())
    base_checks = verify_all_unseen6_base_hooks_zero_boost(tasks, judge)

    task_entries: dict[str, Any] = {}
    for t in tasks:
        payload = _serialize_task_payload(t)
        raw_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
        t_file = data_dir / f"{t.task_id}.json"
        t_file.write_bytes(raw_bytes)
        sha256_full = hashlib.sha256(raw_bytes).hexdigest()
        vis_bytes = json.dumps(payload["visible_instances"], separators=(",", ":"), sort_keys=True).encode("utf-8")
        hid_bytes = json.dumps(payload["hidden_ood_instances"], separators=(",", ":"), sort_keys=True).encode("utf-8")
        task_entries[t.task_id] = {
            "task_id": t.task_id,
            "part": t.part,
            "problem_kind": t.problem_kind,
            "objective_sense": t.objective_sense,
            "baseline_name": t.baseline_name,
            "data_file": f"data/r2i_unseen6/{t.task_id}.json",
            "data_sha256": sha256_full,
            "data_sha12": sha256_full[:12],
            "visible_sha12": hashlib.sha256(vis_bytes).hexdigest()[:12],
            "hidden_ood_sha12": hashlib.sha256(hid_bytes).hexdigest()[:12],
            "visible_count": len(t.visible_instances),
            "hidden_ood_count": len(t.hidden_ood_instances),
            "base_hook_check": base_checks[t.task_id],
        }

    arena_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    manifest = {
        "schema_version": "r2i_unseen6_manifest_v1",
        "rfc_version": "RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI_v1.2",
        "seed": int(seed),
        "part1_step2a_ids": list(PART1_TASK_IDS),
        "part2_step2b_ids": list(PART2_TASK_IDS),
        "arena_file": "envs/r2i_unseen6_arena.py",
        "arena_sha256": arena_sha,
        "arena_sha12": arena_sha[:12],
        "all_6_base_hooks_exact_zero": all(v["exact_zero_match"] for v in base_checks.values()),
        "tasks": task_entries,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest["manifest_sha12"] = hashlib.sha256(manifest_bytes).hexdigest()[:12]
    return manifest


def load_and_verify_frozen_manifest(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Verify SHA-256 hashes of all 6 frozen task files against `manifest_r2i_unseen6.json`."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")
    raw_m = manifest_path.read_bytes()
    manifest = json.loads(raw_m.decode("utf-8"))
    for tid in ALL_UNSEEN6_IDS:
        entry = manifest["tasks"][tid]
        t_file = data_dir / f"{tid}.json"
        if not t_file.is_file():
            raise FileNotFoundError(f"Missing frozen task file: {t_file}")
        act = hashlib.sha256(t_file.read_bytes()).hexdigest()
        if act != entry["data_sha256"]:
            raise RuntimeError(f"FROZEN_UNSEEN6_HASH_DRIFT on {tid}: {act[:12]} != {entry['data_sha12']}")
    manifest["manifest_sha12"] = hashlib.sha256(raw_m).hexdigest()[:12]
    return manifest


def load_frozen_unseen6_tasks(
    task_ids: Sequence[str] = ALL_UNSEEN6_IDS,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> list[Unseen6Task]:
    """Load strictly the requested frozen task IDs after verifying SHA-256 integrity."""
    load_and_verify_frozen_manifest(manifest_path=manifest_path, data_dir=data_dir)
    out: list[Unseen6Task] = []
    for tid in task_ids:
        t_file = data_dir / f"{tid}.json"
        obj = json.loads(t_file.read_text(encoding="utf-8"))
        out.append(_deserialize_task_payload(obj))
    return out


def verify_zero_unseen6_eval_leak(
    emitted_prompts: Sequence[str],
    all_6_tasks: Sequence[Unseen6Task],
    *,
    forbid_part2_ids: bool = True,
) -> tuple[bool, list[str]]:
    """Mechanically audit ALL emitted prompts for zero leakage of hidden OOD data, task IDs, or Part 2 tasks."""
    violations: list[str] = []
    banned_tokens: list[tuple[str, str]] = []

    for bt in all_6_tasks:
        banned_tokens.append((bt.task_id, f"task_id:{bt.task_id}"))
        if forbid_part2_ids and bt.part == 2:
            for vi in bt.visible_instances:
                banned_tokens.append((vi.instance_id, f"part2_vis_id:{vi.instance_id}"))
            for kw in ("strip_width", "strip2d", "cvrp", "mckp", "depot"):
                banned_tokens.append((kw, f"part2_keyword:{kw}"))
        for hi in bt.hidden_ood_instances:
            banned_tokens.append((hi.instance_id, f"hidden_opt_id:{hi.instance_id}"))
            if bt.problem_kind == "mkp4d":
                fp = json.dumps(hi.data["weights"][:4], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_mkp4d_data:{hi.instance_id}"))
            elif bt.problem_kind == "sdst_twt":
                fp = json.dumps(hi.data["due"][:8], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_sdst_data:{hi.instance_id}"))
            elif bt.problem_kind == "graph_color":
                fp = json.dumps(hi.data["edges"][:6], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_gc_data:{hi.instance_id}"))
            elif bt.problem_kind == "strip2d":
                fp = json.dumps(hi.data["rects"][:5], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_strip2d_data:{hi.instance_id}"))
            elif bt.problem_kind == "cvrp":
                fp = json.dumps(hi.data["customers"][:4], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_cvrp_data:{hi.instance_id}"))
            elif bt.problem_kind == "mckp":
                fp = json.dumps(hi.data["groups"][:2], separators=(",", ":"))
                banned_tokens.append((fp, f"hidden_mckp_data:{hi.instance_id}"))

    for p_idx, prompt in enumerate(emitted_prompts):
        if not prompt:
            continue
        p_low = prompt.lower()
        p_compact = prompt.replace(" ", "")
        for tok, label in banned_tokens:
            if not tok:
                continue
            if label.startswith("part2_keyword:"):
                if tok in p_low:
                    violations.append(f"prompt#{p_idx}:{label}")
            else:
                if tok in prompt or tok in p_compact:
                    violations.append(f"prompt#{p_idx}:{label}")
            if len(violations) >= 20:
                return False, violations

    return (len(violations) == 0), violations


if __name__ == "__main__":
    m = freeze_unseen6_suite_manifest(seed=0, overwrite=False)
    print(f"Manifest SHA12={m['manifest_sha12']} | all_6_base_hooks_exact_zero={m['all_6_base_hooks_exact_zero']}")
    for tid in ALL_UNSEEN6_IDS:
        bc = m["tasks"][tid]["base_hook_check"]
        print(
            f"  {tid} (Part {bc['part']}, {bc['problem_kind']}, {bc['objective_sense']}, {bc['baseline_name']}): "
            f"vis={bc['vis_feasible']} {bc['vis_mean_gain_pct']:+.6f}% ({bc['vis_total_ms']}ms, base={bc['vis_mean_base']}) | "
            f"hid={bc['hid_feasible']} {bc['hid_mean_gain_pct']:+.6f}% ({bc['hid_total_ms']}ms, base={bc['hid_mean_base']}) | "
            f"data_sha12={m['tasks'][tid]['data_sha12']}"
        )
