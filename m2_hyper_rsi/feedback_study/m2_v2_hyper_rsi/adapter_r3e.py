"""Phase M2 v2: Domain A Adapter — R3-E Large-Scale Hard COP/CSP (`adapter_r3e.py`).

Connects read-only to `r3d_minimal/r3d_arena.py` (`verify_and_score`) and
`r3e_multigen/data/train4_hard.json` (or `holdout16_hard_sealed.json` exclusively in Stage 2).
Supports multi-stage genome evolution across:
- Initialization (`random`, `greedy_linear`, `feasible_first` via Dynamic DSATUR)
- Move portfolio (`flip1`, `swap2`, `repair_violation` via O(1)-delta TabuCol + Min-Conflicts,
  `ruin_recreate` with tunable `ruin_frac`, `guided_descent` sampled steepest-descent)
- Continuous/discrete control parameters (`tabu_tenure_scale`, `ruin_frac`, `polish_sweeps`,
  `penalty_weight`, `sa_temp`, `cooling_rate`, `eval_steps`)
Every final assignment is strictly verified with immutable `verify_and_score`.
"""
from __future__ import annotations

import copy
from feedback import witness, target, repair, key
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from contracts import DisclosureRecord, FeedbackPacket

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_arena import strip_for_solver, verify_and_score  # noqa: E402


class _FastCOPInstance:
    """Pre-indexed adjacency structure for fast O(deg) delta evaluation and O(1) TabuCol repair."""

    def __init__(self, instance: dict[str, Any]) -> None:
        self.raw = instance
        pub = strip_for_solver(instance)
        self.n_vars = int(pub["n_vars"])
        self.domains: list[int] = list(pub["domains"])
        self.linear_obj: list[list[float]] = pub["linear_obj"]
        self.quad_adj: list[list[tuple[int, int, float]]] = [[] for _ in range(self.n_vars)]
        for i, j, op, w in pub["quad_obj"]:
            self.quad_adj[i].append((j, int(op), float(w)))
            self.quad_adj[j].append((i, int(op), float(w)))

        self.neq_adj: list[list[int]] = [[] for _ in range(self.n_vars)]
        for u, v in pub["neq_edges"]:
            self.neq_adj[u].append(v)
            self.neq_adj[v].append(u)
        self.has_neq = len(pub["neq_edges"]) > 0

        self.alldiff_groups: list[list[int]] = [list(g) for g in pub["alldiff_groups"]]
        self.var_to_alldiff: list[list[int]] = [[] for _ in range(self.n_vars)]
        for gi, grp in enumerate(self.alldiff_groups):
            for v in grp:
                self.var_to_alldiff[v].append(gi)

        conflict_sets = [set(self.neq_adj[v]) for v in range(self.n_vars)]
        for grp in self.alldiff_groups:
            for u in grp:
                for w in grp:
                    if u != w:
                        conflict_sets[u].add(w)
        self.conflict_adj: list[list[int]] = [sorted(s) for s in conflict_sets]
        self.has_conflict_graph = self.has_neq or bool(self.alldiff_groups)

        self.lin_le: list[tuple[list[tuple[int, float]], float]] = []
        self.var_to_lin_le: list[list[tuple[int, float]]] = [[] for _ in range(self.n_vars)]
        for ci, con in enumerate(pub["linear_le_constraints"]):
            terms = [(int(idx), float(coef)) for idx, coef in con["terms"]]
            rhs = float(con["rhs"])
            self.lin_le.append((terms, rhs))
            for idx, coef in terms:
                self.var_to_lin_le[idx].append((ci, coef))

    def var_violation_count(
        self,
        x: list[int],
        lin_lhs: list[float],
        alldiff_counts: list[dict[int, int]],
        v: int,
    ) -> int:
        xv = x[v]
        viol = 0
        for nb in self.neq_adj[v]:
            if x[nb] == xv:
                viol += 1
        for gi in self.var_to_alldiff[v]:
            if alldiff_counts[gi].get(xv, 0) > 1:
                viol += 1
        if self.var_to_lin_le[v]:
            for ci, _ in self.var_to_lin_le[v]:
                if lin_lhs[ci] > self.lin_le[ci][1] + 1e-9:
                    viol += 1
        return viol

    def eval_single_var_delta(
        self,
        x: list[int],
        lin_lhs: list[float],
        alldiff_counts: list[dict[int, int]],
        v: int,
        new_val: int,
        pen_w: float,
    ) -> float:
        old_val = x[v]
        if new_val == old_val:
            return 0.0
        d_obj = self.linear_obj[v][new_val] - self.linear_obj[v][old_val]
        for nb, op, w in self.quad_adj[v]:
            xv_nb = x[nb]
            if op == 0:
                d_obj += w * (new_val - old_val) * xv_nb
            else:
                if old_val == xv_nb:
                    d_obj -= w
                if new_val == xv_nb:
                    d_obj += w
        d_pen = 0.0
        for nb in self.neq_adj[v]:
            xv_nb = x[nb]
            if old_val == xv_nb:
                d_pen -= pen_w
            if new_val == xv_nb:
                d_pen += pen_w
        for gi in self.var_to_alldiff[v]:
            cnt = alldiff_counts[gi]
            if cnt.get(old_val, 0) > 1:
                d_pen -= pen_w
            if cnt.get(new_val, 0) >= 1:
                d_pen += pen_w
        if self.var_to_lin_le[v]:
            dv = new_val - old_val
            for ci, coef in self.var_to_lin_le[v]:
                rhs = self.lin_le[ci][1]
                old_excess = max(0.0, lin_lhs[ci] - rhs)
                new_excess = max(0.0, lin_lhs[ci] + coef * dv - rhs)
                if new_excess != old_excess:
                    d_pen += pen_w * (new_excess - old_excess)
        return d_obj + d_pen

    def apply_move(
        self,
        x: list[int],
        lin_lhs: list[float],
        alldiff_counts: list[dict[int, int]],
        v: int,
        new_val: int,
    ) -> None:
        old_val = x[v]
        if new_val == old_val:
            return
        dv = new_val - old_val
        x[v] = new_val
        for ci, coef in self.var_to_lin_le[v]:
            lin_lhs[ci] += coef * dv
        for gi in self.var_to_alldiff[v]:
            cnt = alldiff_counts[gi]
            cnt[old_val] = cnt.get(old_val, 1) - 1
            if cnt[old_val] <= 0:
                del cnt[old_val]
            cnt[new_val] = cnt.get(new_val, 0) + 1


def _dynamic_dsatur_init(inst: _FastCOPInstance, rng: random.Random) -> list[int]:
    """Dynamic DSATUR initialization for high-density neq / AllDiff problems."""
    n = inst.n_vars
    domains = inst.domains
    x = [-1] * n
    unassigned = set(range(n))
    adj_colors: list[set[int]] = [set() for _ in range(n)]
    degrees = [len(inst.conflict_adj[v]) for v in range(n)]

    while unassigned:
        v = max(unassigned, key=lambda u: (len(adj_colors[u]), degrees[u], rng.random()))
        unassigned.remove(v)
        d_lim = domains[v]
        used_counts = [0] * d_lim
        for nb in inst.conflict_adj[v]:
            if x[nb] >= 0 and x[nb] < d_lim:
                used_counts[x[nb]] += 1
        min_c = min(used_counts)
        cands = [val for val in range(d_lim) if used_counts[val] == min_c]
        chosen = min(cands, key=lambda val: inst.linear_obj[v][val] + rng.uniform(0.0, 0.5))
        x[v] = chosen
        for nb in inst.conflict_adj[v]:
            if nb in unassigned:
                adj_colors[nb].add(chosen)
    return x


def _tabucol_repair(
    inst: _FastCOPInstance,
    x: list[int],
    rng: random.Random,
    max_iters: int,
    tenure_scale: float,
) -> list[int]:
    """O(1)-delta conflict-edge-targeted TabuCol repair over unified neq/AllDiff graph."""
    n = inst.n_vars
    domains = inst.domains
    adj_list = inst.conflict_adj
    cur_x = list(x)

    adj_cnt = [[0] * domains[v] for v in range(n)]
    total_conflicts = 0
    for v in range(n):
        d_v = domains[v]
        row = adj_cnt[v]
        for nb in adj_list[v]:
            c = cur_x[nb]
            if c < d_v:
                row[c] += 1
        total_conflicts += row[cur_x[v]]
    total_conflicts //= 2

    if total_conflicts == 0:
        return cur_x

    tabu = [[0] * domains[v] for v in range(n)]
    best_conf = total_conflicts
    best_x = list(cur_x)

    for it in range(1, max_iters + 1):
        if total_conflicts == 0:
            break
        conflicted = [v for v in range(n) if adj_cnt[v][cur_x[v]] > 0]
        if not conflicted:
            break
        best_delta = 10**9
        best_moves: list[tuple[int, int]] = []
        for v in conflicted:
            old_c = cur_x[v]
            row_cnt = adj_cnt[v]
            cur_c_cnt = row_cnt[old_c]
            row_tabu = tabu[v]
            for c in range(domains[v]):
                if c == old_c:
                    continue
                delta = row_cnt[c] - cur_c_cnt
                if row_tabu[c] > it and (total_conflicts + delta >= best_conf):
                    continue
                if delta < best_delta:
                    best_delta = delta
                    best_moves = [(v, c)]
                elif delta == best_delta:
                    best_moves.append((v, c))

        if not best_moves:
            v = rng.choice(conflicted)
            old_c = cur_x[v]
            c = min((cc for cc in range(domains[v]) if cc != old_c), key=lambda cc: adj_cnt[v][cc])
            best_delta = adj_cnt[v][c] - adj_cnt[v][old_c]
        else:
            v, c = rng.choice(best_moves)

        old_c = cur_x[v]
        cur_x[v] = c
        total_conflicts += best_delta
        tenure = max(1, int(tenure_scale * len(conflicted))) + rng.randint(1, 10)
        tabu[v][old_c] = it + tenure

        for nb in adj_list[v]:
            d_nb = domains[nb]
            if old_c < d_nb:
                adj_cnt[nb][old_c] -= 1
            if c < d_nb:
                adj_cnt[nb][c] += 1

        if total_conflicts < best_conf:
            best_conf = total_conflicts
            best_x = list(cur_x)

    return best_x


def _rebuild_aux_state(
    inst: _FastCOPInstance, x: list[int]
) -> tuple[list[float], list[dict[int, int]]]:
    lin_lhs = [sum(coef * x[i] for i, coef in terms) for terms, _ in inst.lin_le]
    alldiff_counts: list[dict[int, int]] = []
    for grp in inst.alldiff_groups:
        c: dict[int, int] = {}
        for v in grp:
            c[x[v]] = c.get(x[v], 0) + 1
        alldiff_counts.append(c)
    return lin_lhs, alldiff_counts


def _coordinate_polish(
    inst: _FastCOPInstance,
    x: list[int],
    lin_lhs: list[float],
    alldiff_counts: list[dict[int, int]],
    rng: random.Random,
    sweeps: int,
    pen_w: float,
) -> None:
    """Fast feasibility-preserving coordinate descent sweeps to climb objective landscape."""
    n = inst.n_vars
    domains = inst.domains
    strict_pen = max(pen_w * 20.0, 2000.0)
    order = list(range(n))
    for _ in range(sweeps):
        rng.shuffle(order)
        improved = False
        for v in order:
            old_val = x[v]
            best_val = old_val
            best_delta = -1e-9
            for val in range(domains[v]):
                if val == old_val:
                    continue
                d = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, val, strict_pen)
                if d < best_delta:
                    best_delta = d
                    best_val = val
            if best_val != old_val:
                inst.apply_move(x, lin_lhs, alldiff_counts, v, best_val)
                improved = True
        if not improved:
            break


def _solve_cop_genome(genome: dict[str, Any], inst: _FastCOPInstance, seed: int) -> dict[str, Any]:
    rng = random.Random(int(seed))
    n = inst.n_vars
    domains = inst.domains
    pen_w = float(genome["penalty_weight"])
    moves = list(genome["moves"])
    accept = genome["accept"]
    sa_temp = float(genome["sa_temp"])
    cooling = float(genome.get("cooling_rate", 0.96))
    steps = int(genome["eval_steps"])
    tenure_scale = float(genome.get("tabu_tenure_scale", 0.6))
    ruin_frac = float(genome.get("ruin_frac", 0.03))
    polish_sweeps = int(genome.get("polish_sweeps", 0))

    # Initialization
    init_mode = genome["init_mode"]
    if init_mode == "greedy_linear":
        x = [min(range(domains[i]), key=lambda d: inst.linear_obj[i][d]) for i in range(n)]
    elif init_mode == "feasible_first":
        if inst.lin_le:
            x = [0] * n
        elif inst.has_conflict_graph:
            x = _dynamic_dsatur_init(inst, rng)
        else:
            x = [rng.randrange(domains[i]) for i in range(n)]
    else:
        x = [rng.randrange(domains[i]) for i in range(n)]

    lin_lhs, alldiff_counts = _rebuild_aux_state(inst, x)

    tabu_until = [0] * n
    best_x = list(x)
    best_eval = verify_and_score(inst.raw, best_x)
    has_constraints = inst.has_conflict_graph or bool(inst.lin_le)
    tabucol_bursts_done = 0

    for st in range(1, steps + 1):
        mv = moves[st % len(moves)]
        temp = max(0.05, sa_temp * (cooling ** (st / max(1.0, steps / 30.0))))

        if mv == "repair_violation" and has_constraints:
            if inst.has_conflict_graph and tabucol_bursts_done < 2:
                repaired = _tabucol_repair(inst, x, rng, max_iters=steps * 5, tenure_scale=tenure_scale)
                tabucol_bursts_done += 1
                x = repaired
                lin_lhs, alldiff_counts = _rebuild_aux_state(inst, x)
                ev_r = verify_and_score(inst.raw, x)
                if ev_r["score"] > best_eval["score"]:
                    best_eval = ev_r
                    best_x = list(x)

            conflicted = [v for v in range(n) if inst.var_violation_count(x, lin_lhs, alldiff_counts, v) > 0]
            if conflicted:
                rng.shuffle(conflicted)
                for v in conflicted[:4]:
                    best_val = x[v]
                    best_delta = 1e18
                    for val in range(domains[v]):
                        if val == x[v]:
                            continue
                        delta = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, val, pen_w * 8.0)
                        if delta < best_delta:
                            best_delta = delta
                            best_val = val
                    if best_val != x[v]:
                        inst.apply_move(x, lin_lhs, alldiff_counts, v, best_val)
                        tabu_until[v] = st + 4
            else:
                for _ in range(3):
                    v = rng.randrange(n)
                    best_val = x[v]
                    best_delta = 0.0
                    for val in range(domains[v]):
                        if val == x[v]:
                            continue
                        delta = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, val, pen_w * 12.0)
                        if delta < best_delta:
                            best_delta = delta
                            best_val = val
                    if best_val != x[v]:
                        inst.apply_move(x, lin_lhs, alldiff_counts, v, best_val)

        elif mv == "guided_descent":
            # Sampled steepest-descent move over 8 candidate variables
            best_move: tuple[int, int] | None = None
            best_d = 0.0
            for _ in range(8):
                v = rng.randrange(n)
                if accept == "tabu" and tabu_until[v] > st:
                    continue
                old_val = x[v]
                for val in range(domains[v]):
                    if val == old_val:
                        continue
                    d = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, val, pen_w * 4.0)
                    if d < best_d:
                        best_d = d
                        best_move = (v, val)
            if best_move is not None:
                inst.apply_move(x, lin_lhs, alldiff_counts, best_move[0], best_move[1])
                tabu_until[best_move[0]] = st + 5

        elif mv == "swap2" and n >= 2:
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v and x[u] != x[v] and x[u] < domains[v] and x[v] < domains[u]:
                old_u, old_v = x[u], x[v]
                d1 = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, u, old_v, pen_w)
                inst.apply_move(x, lin_lhs, alldiff_counts, u, old_v)
                d2 = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, old_u, pen_w)
                tot_d = d1 + d2
                if tot_d <= 0.0 or (accept == "sa" and rng.random() < math.exp(-tot_d / temp)):
                    inst.apply_move(x, lin_lhs, alldiff_counts, v, old_u)
                else:
                    inst.apply_move(x, lin_lhs, alldiff_counts, u, old_u)

        elif mv == "ruin_recreate":
            k_ruin = max(2, min(14, int(round(n * ruin_frac))))
            for _ in range(k_ruin):
                v = rng.randrange(n)
                best_val = x[v]
                best_d = 1e18
                for val in range(domains[v]):
                    d = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, val, pen_w * 3.0)
                    if d < best_d:
                        best_d = d
                        best_val = val
                inst.apply_move(x, lin_lhs, alldiff_counts, v, best_val)

        else:  # flip1
            v = rng.randrange(n)
            if accept == "tabu" and tabu_until[v] > st:
                continue
            new_val = (x[v] + 1 + rng.randrange(max(1, domains[v] - 1))) % domains[v]
            delta = inst.eval_single_var_delta(x, lin_lhs, alldiff_counts, v, new_val, pen_w)
            if delta <= 0.0 or (accept == "sa" and rng.random() < math.exp(-delta / temp)):
                inst.apply_move(x, lin_lhs, alldiff_counts, v, new_val)
                tabu_until[v] = st + 5

        if st % 100 == 0 or st == steps:
            ev = verify_and_score(inst.raw, x)
            if ev["score"] > best_eval["score"]:
                best_eval = ev
                best_x = list(x)

    if polish_sweeps > 0:
        px = list(best_x)
        p_lhs, p_ad = _rebuild_aux_state(inst, px)
        _coordinate_polish(inst, px, p_lhs, p_ad, rng, sweeps=polish_sweeps, pen_w=pen_w)
        ev_p = verify_and_score(inst.raw, px)
        if ev_p["score"] > best_eval["score"]:
            best_eval = ev_p
            best_x = px

    return dict(best_eval, witness=list(best_x))


class R3EAdapter:
    """Domain A Adapter connecting ImmutableEnvAPI to R3-E Train 4 Hard (or Stage 2 Hold-out 16 Hard)."""

    INIT_MODES = ("random", "greedy_linear", "feasible_first")
    MOVE_KINDS = ("flip1", "swap2", "repair_violation", "ruin_recreate", "guided_descent")
    ACCEPT_MODES = ("hill_climb", "sa", "tabu")

    def __init__(self, dataset_path: Path, seed: int = 0) -> None:
        self.dataset_path = Path(dataset_path)
        payload = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        self.instances = [_FastCOPInstance(inst) for inst in payload["instances"]]
        self._seed = int(seed)
        self._genomes: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self._init_ids: list[str] = []
        self._cases: dict[str,dict[str,dict[str,Any]]] = {}
        self._assignments: dict[str,list[list[int]]] = {}
        self.repairs: dict[str,dict[str,Any]] = {}
        self.legacy=False
        self._build_initial_pool()

    def _register(self, genome: dict[str, Any]) -> str:
        cid = f"r3e_cand_{self._counter:04d}"
        self._counter += 1
        self._genomes[cid] = genome
        return cid

    def _build_initial_pool(self) -> None:
        seeds = [
            {
                "init_mode": "random",
                "moves": ["flip1"],
                "accept": "hill_climb",
                "penalty_weight": 20.0,
                "sa_temp": 4.0,
                "cooling_rate": 0.94,
                "eval_steps": 260,
                "tabu_tenure_scale": 0.35,
                "ruin_frac": 0.02,
                "polish_sweeps": 0,
            },
            {
                "init_mode": "greedy_linear",
                "moves": ["flip1"],
                "accept": "hill_climb",
                "penalty_weight": 25.0,
                "sa_temp": 4.0,
                "cooling_rate": 0.95,
                "eval_steps": 260,
                "tabu_tenure_scale": 0.45,
                "ruin_frac": 0.03,
                "polish_sweeps": 0,
            },
            {
                "init_mode": "random",
                "moves": ["flip1", "swap2"],
                "accept": "sa",
                "penalty_weight": 30.0,
                "sa_temp": 6.0,
                "cooling_rate": 0.96,
                "eval_steps": 300,
                "tabu_tenure_scale": 0.50,
                "ruin_frac": 0.03,
                "polish_sweeps": 0,
            },
        ]
        for g in seeds:
            self._init_ids.append(self._register(g))

    def get_initial_pool(self) -> list[str]:
        return list(self._init_ids)

    def evaluate(self, candidate_id: str) -> FeedbackPacket:
        t0 = time.perf_counter()
        genome = self._genomes[candidate_id]
        score_per_task: dict[str, float] = {}
        feasible_cnt = 0
        self._cases[candidate_id]={}
        self._assignments[candidate_id]=[]
        crashes = 0

        for idx, inst in enumerate(self.instances):
            anon_id = f"E{idx + 1}"
            try:
                ev = _solve_cop_genome(genome, inst, seed=self._seed + idx * 53)
                score_per_task[anon_id] = round(float(ev["score"]), 6)
                self._assignments[candidate_id].append(ev["witness"])
                self._cases[candidate_id][anon_id]=dict(score=float(ev["score"]),violations=int(ev["violations"]),magnitude=float(ev["violation_mag"]),assignment=key(ev["witness"]))
                if ev.get("feasible"):
                    feasible_cnt += 1
            except Exception:
                crashes += 1
                score_per_task[anon_id] = -100.0

        mean_score = round(sum(score_per_task.values()) / max(1, len(score_per_task)), 6)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        ast_stmts = 5 + 3 * len(genome["moves"]) + 2 * int(genome.get("polish_sweeps", 0))

        disc = DisclosureRecord(
            total_tasks=len(self.instances),
            evaluated_tasks=len(score_per_task),
            truncated=False,
            timeout_count=0,
            crash_count=crashes,
            seed_spread=0.0,
            missing_metrics=("calibration_loss", "overconf_rate"),
        )
        return FeedbackPacket(
            candidate_id=candidate_id,
            score_mean=mean_score,
            score_per_task=score_per_task,
            calibration_loss=None,
            overconf_rate=None,
            wall_ms=wall_ms,
            ast_stmts=ast_stmts,
            disclosure=disc,
            trajectory={
                "cases":copy.deepcopy(self._cases[candidate_id]),
                "repair":copy.deepcopy(self.repairs.get(candidate_id,{})),
                "feasible_ratio": round(feasible_cnt / max(1, len(self.instances)), 4),
                "init_mode": genome["init_mode"],
                "accept": genome["accept"],
                "n_moves": len(genome["moves"]),
                "polish_sweeps": int(genome.get("polish_sweeps", 0)),
            },
        )

    def apply_operator(self, parent_ids: list[str], op_kind: str, params: dict[str, Any]) -> str:
        rng = random.Random(int(params.get("seed", 0)))
        g = copy.deepcopy(self._genomes[parent_ids[0]])

        if op_kind == "mutate":
            choice = rng.choice(
                [
                    "init",
                    "add_move",
                    "drop_move",
                    "accept",
                    "penalty",
                    "temp",
                    "cooling",
                    "steps",
                    "tabu_scale",
                    "ruin_frac",
                    "polish",
                ]
            )
            if choice == "init":
                g["init_mode"] = rng.choice(self.INIT_MODES)
            elif choice == "add_move" and len(g["moves"]) < 5:
                g["moves"].append(rng.choice(self.MOVE_KINDS))
            elif choice == "drop_move" and len(g["moves"]) > 1:
                g["moves"].pop(rng.randrange(len(g["moves"])))
            elif choice == "accept":
                g["accept"] = rng.choice(self.ACCEPT_MODES)
            elif choice == "penalty":
                g["penalty_weight"] = round(rng.uniform(15.0, 180.0), 2)
            elif choice == "temp":
                g["sa_temp"] = round(rng.uniform(0.5, 25.0), 2)
            elif choice == "cooling":
                g["cooling_rate"] = round(rng.uniform(0.85, 0.995), 4)
            elif choice == "steps":
                g["eval_steps"] = rng.choice([260, 360, 480, 620, 760])
            elif choice == "tabu_scale":
                g["tabu_tenure_scale"] = round(rng.uniform(0.25, 1.15), 3)
            elif choice == "ruin_frac":
                g["ruin_frac"] = round(rng.uniform(0.015, 0.10), 4)
            elif choice == "polish":
                g["polish_sweeps"] = rng.choice([0, 1, 2, 3])

        elif op_kind == "crossover" and len(parent_ids) >= 2:
            g2 = self._genomes[parent_ids[1]]
            g["init_mode"] = rng.choice([g["init_mode"], g2["init_mode"]])
            g["moves"] = list(dict.fromkeys(g["moves"] + g2["moves"]))[:5]
            g["accept"] = rng.choice([g["accept"], g2["accept"]])
            g["penalty_weight"] = round(0.5 * (g["penalty_weight"] + g2["penalty_weight"]), 2)
            g["cooling_rate"] = round(0.5 * (g.get("cooling_rate", 0.95) + g2.get("cooling_rate", 0.95)), 4)
            g["eval_steps"] = max(g["eval_steps"], g2["eval_steps"])
            g["tabu_tenure_scale"] = round(
                0.5 * (g.get("tabu_tenure_scale", 0.6) + g2.get("tabu_tenure_scale", 0.6)), 3
            )
            g["ruin_frac"] = round(0.5 * (g.get("ruin_frac", 0.03) + g2.get("ruin_frac", 0.03)), 4)
            g["polish_sweeps"] = max(int(g.get("polish_sweeps", 0)), int(g2.get("polish_sweeps", 0)))

        elif op_kind == "simplify":
            if len(g["moves"]) > 2:
                removable = [
                    i for i, m in enumerate(g["moves"]) if m not in ("repair_violation", "guided_descent")
                ]
                if removable:
                    g["moves"].pop(rng.choice(removable))
            g["eval_steps"] = max(260, g["eval_steps"] - 60)

        elif op_kind=="counterexample_patch" and not self.legacy:
            label,case=target(self._cases,parent_ids[0],params)
            child=repair("hard",g,case)
            cid=self._register(child)
            self.repairs[cid]=dict(parent=parent_ids[0],label=label,evidence=case,before=key(g),after=key(child))
            return cid
        elif op_kind == "counterexample_patch":
            # Incremental targeted repair (prevents single-call ceiling saturation)
            if "repair_violation" not in g["moves"]:
                g["moves"].insert(0, "repair_violation")
                g["moves"] = g["moves"][:5]
                g["penalty_weight"] = round(min(200.0, g["penalty_weight"] * 1.35 + 15.0), 2)
            elif g["init_mode"] != "feasible_first":
                g["init_mode"] = "feasible_first"
                g["tabu_tenure_scale"] = round(rng.uniform(0.50, 0.75), 3)
            elif "guided_descent" not in g["moves"]:
                g["moves"].append("guided_descent")
                g["moves"] = g["moves"][:5]
                g["polish_sweeps"] = min(3, int(g.get("polish_sweeps", 0)) + 1)
            else:
                g["polish_sweeps"] = min(3, int(g.get("polish_sweeps", 0)) + 1)
                g["eval_steps"] = min(760, g["eval_steps"] + 120)
                g["ruin_frac"] = round(min(0.10, g.get("ruin_frac", 0.03) + 0.015), 4)

        return self._register(g)

    def verify_formal(self, candidate_id: str) -> dict[str, Any]:
        solutions=self._assignments.get(candidate_id,[])
        if not solutions or len(solutions)!=len(self.instances):
            return dict(supported=True,checked=False,reason="missing_complete_witness")
        certs=[witness(inst.raw,x) for inst,x in zip(self.instances,solutions,strict=True)]
        for i,cert in enumerate(certs):
            e=self._cases[candidate_id]["E"+str(i+1)]
            if cert["assignment"]!=e["assignment"] or cert["linear"]+cert["collisions"]!=e["violations"]:
                raise ValueError("witness mismatch")
        return dict(supported=True,checked=True,method="exact_assignment",feasible=all(c["feasible"] for c in certs),certificates=certs)
