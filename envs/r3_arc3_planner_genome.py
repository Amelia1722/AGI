"""Stage R3-0.5 Compact Independent `arc_planner_genome` (planner_v0, <= 350 lines, 100% game-agnostic).

Separates planning & exploration control from perception / 1-step kinematic world-model substrate:
1. Macro actions: straight-line glide until interaction/wall + 2-stage select-then-move chaining.
2. Lethal transition & timer-period memory: separates periodic timer resets from early lethal hazards.
3. Generic interaction subgoals & anti-oscillation + active pluggable `value_fn(objs, meta) -> float`.
"""

from __future__ import annotations

import collections
import math
import random
from typing import Any, Callable

ActionKey = tuple[int, int | None, int | None]


class ArcPlannerGenome:
    """100% game-agnostic planner genome controlling exploration, macros, hazard memory, and subgoals."""

    genome_version: str = "planner_v0"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(int(seed))
        self.value_fn: Callable[[list[dict[str, Any]], dict[str, Any]], float] | None = None
        self.episode_lengths_to_go: list[int] = []
        self.est_timer_period: int | None = None
        self.total_macro_steps = self.total_select_move_chains = 0
        self.total_lethal_avoided = self.total_oscillations_blocked = 0
        self.value_fn_eval_count = self.value_fn_error_count = 0
        self._init_level_memory()

    def set_value_fn(self, fn: Callable[[list[dict[str, Any]], dict[str, Any]], float] | None) -> None:
        self.value_fn = fn
        self.planned_path.clear()
        self.macro_queue.clear()
        if fn is not None:
            for sh, (objs, meta) in self.state_obs_cache.items():
                self.state_valfn[sh] = self._safe_eval_value_fn(objs, meta)

    def _init_level_memory(self) -> None:
        self.start_hash: str | None = None
        self.start_obj_count = self.episode_step = 0
        self.start_color_areas: dict[int, int] = {}
        self.actions_by_state: dict[str, list[ActionKey]] = {}
        self.tried_actions: dict[str, set[ActionKey]] = collections.defaultdict(set)
        self.noop_actions: dict[str, set[ActionKey]] = collections.defaultdict(set)
        self.lethal_edges: dict[str, set[ActionKey]] = collections.defaultdict(set)
        self.lethal_clicks: collections.Counter[tuple[int, int]] = collections.Counter()
        self.lethal_bigrams: set[tuple[ActionKey, ActionKey]] = set()
        self.pre_lethal_hits: collections.Counter[str] = collections.Counter()
        self.edges: dict[str, dict[ActionKey, str]] = collections.defaultdict(dict)
        self.depth: dict[str, int] = {}
        self.visit_counts: collections.Counter[str] = collections.Counter()
        self.state_subgoal: dict[str, float] = {}
        self.state_valfn: dict[str, float] = {}
        self.state_obs_cache: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
        self.planned_path: collections.deque[ActionKey] = collections.deque()
        self.macro_queue: collections.deque[ActionKey] = collections.deque()
        self.expected_next_hash: str | None = None
        self.recent_hashes: collections.deque[str] = collections.deque(maxlen=12)
        self.last_action: ActionKey | None = None
        self.pending_select_move = False
        self.recent_action_ids: collections.deque[int] = collections.deque(maxlen=8)

    def on_new_level(self, level_idx: int) -> None:
        _ = level_idx
        self._init_level_memory()

    def on_reset(self, was_game_over: bool = False) -> None:
        if was_game_over and self.episode_step >= 4:
            self.episode_lengths_to_go.append(self.episode_step)
            if len(self.episode_lengths_to_go) >= 2:
                rec = self.episode_lengths_to_go[-4:]
                if max(rec) - min(rec) <= 4 and min(rec) >= 18:
                    self.est_timer_period = int(round(sum(rec) / len(rec)))
        self.planned_path.clear()
        self.macro_queue.clear()
        self.expected_next_hash = self.last_action = None
        self.recent_hashes.clear()
        self.pending_select_move = False
        self.episode_step = 0

    def _safe_eval_value_fn(self, objs: list[dict[str, Any]], meta: dict[str, Any]) -> float:
        if self.value_fn is None:
            return 0.0
        try:
            v = float(self.value_fn(objs, meta))
            self.value_fn_eval_count += 1
            return max(-10.0, min(10.0, v)) if math.isfinite(v) else 0.0
        except Exception:
            self.value_fn_error_count += 1
            return 0.0

    def _compute_intrinsic_subgoal(self, obs_ctx: dict[str, Any], diff_sum: dict[str, Any] | None) -> float:
        objs, col_areas = obs_ctx["objects"], obs_ctx["color_areas"]
        score = min(4.5, 0.55 * float(self.start_obj_count - len(objs))) if (self.start_obj_count > len(objs) > 0) else 0.0
        if self.start_color_areas:
            reduced = sum(sa - col_areas.get(c, 0) for c, sa in self.start_color_areas.items() if col_areas.get(c, 0) < sa <= 500)
            score += min(4.0, 0.025 * float(reduced))
        if diff_sum is not None:
            dis, app = int(diff_sum.get("disappeared", 0)), int(diff_sum.get("appeared", 0))
            score += 2.2 if int(diff_sum.get("recolored", 0)) >= 1 else 0.0
            score += 1.8 if dis > app else (0.9 if app > dis else 0.0)
            score += 1.5 if int(diff_sum.get("moved_colors", 0)) >= 2 and dis != app else 0.0
        return score + min(2.0, 0.008 * float(obs_ctx.get("diff_from_start", 0.0)))

    def _ensure_registered(self, obs_ctx: dict[str, Any], diff_sum: dict[str, Any] | None = None) -> None:
        sh = str(obs_ctx["state_hash"])
        if self.start_hash is None:
            self.start_hash = sh
            self.start_obj_count = len(obs_ctx["objects"])
            self.start_color_areas = dict(obs_ctx["color_areas"])
            self.depth[sh] = 0
        if sh not in self.actions_by_state:
            self.actions_by_state[sh] = list(obs_ctx["candidate_actions"])
        intrinsic = self._compute_intrinsic_subgoal(obs_ctx, diff_sum)
        if sh not in self.state_subgoal or intrinsic > self.state_subgoal[sh]:
            self.state_subgoal[sh] = intrinsic
        meta = dict(obs_ctx["value_meta"])
        meta["start_n_objects"] = self.start_obj_count
        meta["start_color_areas"] = self.start_color_areas
        meta["depth"] = self.depth.get(sh, 0)
        if len(self.state_obs_cache) < 420 or sh in self.state_obs_cache:
            self.state_obs_cache[sh] = (obs_ctx["objects"], meta)
        if self.value_fn is not None:
            self.state_valfn[sh] = self._safe_eval_value_fn(obs_ctx["objects"], meta)

    def _is_pruned(self, sh: str, action: ActionKey, obs_ctx: dict[str, Any]) -> bool:
        if action in self.noop_actions[sh] or action in self.lethal_edges[sh]:
            return True
        a_id, ax, ay = action
        ms = obs_ctx["model_summary"]
        if a_id in ms["reverse_actions"] or a_id in ms["dead_actions"]:
            return True
        if a_id == 6 and ax is not None and ay is not None and self.lethal_clicks.get((ax, ay), 0) >= 2:
            self.total_lethal_avoided += 1
            return True
        pred = obs_ctx["predict_fn"](action)
        if pred.get("confident") and not pred.get("pred_will_change"):
            return True
        return False

    def _untried_actions(self, sh: str, obs_ctx: dict[str, Any]) -> list[ActionKey]:
        tried = self.tried_actions[sh]
        return [a for a in self.actions_by_state.get(sh, []) if a not in tried and not self._is_pruned(sh, a, obs_ctx)]

    def _bfs_paths(self, start_sh: str) -> tuple[dict[str, int], dict[str, tuple[str, ActionKey]]]:
        dist: dict[str, int] = {start_sh: 0}
        parent: dict[str, tuple[str, ActionKey]] = {}
        q = collections.deque([start_sh])
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= 28:
                continue
            for act, v in self.edges.get(u, {}).items():
                if act not in self.lethal_edges[u] and v not in dist:
                    dist[v] = du + 1
                    parent[v] = (u, act)
                    q.append(v)
        return dist, parent

    def _reconstruct_path(self, start_sh: str, target_sh: str, parent: dict[str, tuple[str, ActionKey]]) -> list[ActionKey]:
        path: list[ActionKey] = []
        cur = target_sh
        while cur != start_sh and cur in parent:
            prev_s, act = parent[cur]
            path.append(act)
            cur = prev_s
        if cur != start_sh:
            return []
        path.reverse()
        return path

    def _score_action(self, sh: str, action: ActionKey, obs_ctx: dict[str, Any]) -> float:
        a_id, ax, ay = action
        pred = obs_ctx["predict_fn"](action)
        if pred.get("confident") and not pred.get("pred_will_change"):
            return -4.5
        if self.last_action is not None and (self.last_action, action) in self.lethal_bigrams:
            self.total_lethal_avoided += 1
            return -5.0
        prob_ch = float(pred.get("pred_prob_change", 0.5))
        score = 0.85 * prob_ch
        known_nxt = self.edges.get(sh, {}).get(action)
        if known_nxt is not None:
            if known_nxt in self.recent_hashes:
                self.total_oscillations_blocked += 1
                score -= 3.8
            elif self.value_fn is not None:
                score += 0.35 * (self.state_valfn.get(known_nxt, 0.0) - self.state_valfn.get(sh, 0.0))
        ms = obs_ctx["model_summary"]
        if self.pending_select_move and a_id != 6 and a_id not in ms["dead_actions"]:
            score += 3.2
        ahead_col = pred.get("target_color_ahead")
        ctrl_c = ms.get("controllable_color")
        verified = ms.get("verified_contacts", set())
        if ahead_col is not None and ctrl_c is not None and (ctrl_c, ahead_col) not in verified:
            score += 3.2
        vec, ctrl_pos = pred.get("pred_move_vec"), ms.get("ctrl_pos")
        if a_id != 6 and vec is not None and ctrl_pos is not None and ctrl_c is not None:
            ny, nx = ctrl_pos[0] + vec[0], ctrl_pos[1] + vec[1]
            blocking = ms.get("blocking_colors", set())
            tgts = [o for o in obs_ctx["objects"] if o["color"] != ctrl_c and o["area"] >= 4 and o["color"] not in blocking]
            unv = [o for o in tgts if (ctrl_c, o["color"]) not in verified]
            use_t = unv if unv else [o for o in tgts if o["area"] <= 180]
            if use_t:
                cur_d = min(abs(o["cy"] - ctrl_pos[0]) + abs(o["cx"] - ctrl_pos[1]) for o in use_t)
                nxt_d = min(abs(o["cy"] - ny) + abs(o["cx"] - nx) for o in use_t)
                if nxt_d < cur_d - 0.2:
                    score += 1.4 if unv else 0.65
        if a_id == 6 and ax is not None and ay is not None:
            if self.lethal_clicks.get((ax, ay), 0) >= 1:
                self.total_lethal_avoided += 1
                score -= 3.2
            if prob_ch >= 0.45:
                score += 2.2
            elif prob_ch <= 0.15:
                score -= 2.5
            if len(self.recent_action_ids) >= 6 and all(r != 6 for r in list(self.recent_action_ids)[-6:]):
                score += 0.9
        else:
            if len(self.recent_action_ids) >= 4 and all(r == 6 for r in list(self.recent_action_ids)[-4:]):
                score += 1.5
            if self.last_action == action and not self.pending_select_move:
                score += 0.45
        return score

    def _score_frontier(self, sh: str, dist: int, obs_ctx: dict[str, Any]) -> float:
        if not self._untried_actions(sh, obs_ctx):
            return -1e9
        vfn_w = 1.35 if self.value_fn is not None else 0.0
        return self.state_subgoal.get(sh, 0.0) + vfn_w * self.state_valfn.get(sh, 0.0) + 0.14 * min(20, self.depth.get(sh, 0)) - 0.40 * dist - 0.50 * self.visit_counts.get(sh, 0) - 1.1 * self.pre_lethal_hits.get(sh, 0)

    def select_action(self, obs_ctx: dict[str, Any]) -> tuple[ActionKey | None, bool]:
        self._ensure_registered(obs_ctx)
        sh = str(obs_ctx["state_hash"])
        self.visit_counts[sh] += 1
        self.recent_hashes.append(sh)

        if self.macro_queue:
            nxt = self.macro_queue.popleft()
            if nxt in self.actions_by_state.get(sh, []) and not self._is_pruned(sh, nxt, obs_ctx):
                known_v = self.edges.get(sh, {}).get(nxt)
                if known_v is None or known_v not in self.recent_hashes:
                    self.total_macro_steps += 1
                    return nxt, False
            self.macro_queue.clear()

        if self.expected_next_hash is not None and sh != self.expected_next_hash:
            self.planned_path.clear()
            self.expected_next_hash = None
        if self.planned_path:
            nxt = self.planned_path.popleft()
            if nxt in self.actions_by_state.get(sh, []) and not self._is_pruned(sh, nxt, obs_ctx):
                self.expected_next_hash = self.edges.get(sh, {}).get(nxt)
                return nxt, False
            self.planned_path.clear()
            self.expected_next_hash = None

        local_untried = self._untried_actions(sh, obs_ctx)
        if local_untried and self.pending_select_move:
            best_local = max(local_untried, key=lambda a: self._score_action(sh, a, obs_ctx))
            if best_local[0] != 6:
                self.total_select_move_chains += 1
                self.pending_select_move = False
                return best_local, False

        # When value_fn is active, compare local state against higher-value reachable frontier states!
        dist_map, parent_map = self._bfs_paths(sh)
        cur_f_sc = self._score_frontier(sh, 0, obs_ctx) if local_untried else -1e9
        best_target, best_score = (sh, cur_f_sc) if local_untried else (None, -1e9)
        for cand_s, d_cur in dist_map.items():
            if cand_s == sh:
                continue
            sc = self._score_frontier(cand_s, d_cur, obs_ctx)
            if sc > best_score:
                best_score, best_target = sc, cand_s

        if best_target is not None and best_target != sh and (not local_untried or best_score > cur_f_sc + (0.6 if self.value_fn is not None else 1.8)):
            path = self._reconstruct_path(sh, best_target, parent_map)
            if path:
                self.planned_path = collections.deque(path)
                nxt = self.planned_path.popleft()
                self.expected_next_hash = self.edges.get(sh, {}).get(nxt)
                return nxt, False

        if local_untried:
            return max(local_untried, key=lambda a: self._score_action(sh, a, obs_ctx)), False

        safe = [a for a in self.actions_by_state.get(sh, []) if not self._is_pruned(sh, a, obs_ctx)]
        if safe:
            non_cyc = [a for a in safe if self.edges.get(sh, {}).get(a) not in self.recent_hashes]
            pool = non_cyc if non_cyc else safe
            return max(pool, key=lambda a: self._score_action(sh, a, obs_ctx) + self.rng.uniform(0.0, 0.25)), False
        return self.rng.choice(self.actions_by_state.get(sh, [(1, None, None)])), False

    def observe_transition(self, obs_ctx: dict[str, Any], action: ActionKey, next_ctx: dict[str, Any], diff_summary: dict[str, Any], level_increased: bool, game_over: bool) -> None:
        self.episode_step += 1
        self.recent_action_ids.append(action[0])
        ps, ns = str(obs_ctx["state_hash"]), str(next_ctx["state_hash"])
        self.tried_actions[ps].add(action)
        if level_increased:
            self.macro_queue.clear()
            self.planned_path.clear()
            return
        if game_over:
            self.macro_queue.clear()
            self.planned_path.clear()
            is_timer = (self.est_timer_period is not None and abs(self.episode_step - self.est_timer_period) <= 4) or self.episode_step >= 45
            if not is_timer:
                self.lethal_edges[ps].add(action)
                self.pre_lethal_hits[ps] += 1
                if action[0] == 6 and action[1] is not None and action[2] is not None:
                    self.lethal_clicks[(action[1], action[2])] += 1
                if self.last_action is not None:
                    self.lethal_bigrams.add((self.last_action, action))
            return
        if int(diff_summary.get("changed_cells", 0)) == 0 or ns == ps:
            self.noop_actions[ps].add(action)
            self.macro_queue.clear()
            return
        self.edges[ps][action] = ns
        pd = self.depth.get(ps, 0)
        if ns not in self.depth or pd + 1 < self.depth[ns]:
            self.depth[ns] = pd + 1
        self._ensure_registered(next_ctx, diff_summary)
        self.pending_select_move = bool(action[0] == 6 and int(diff_summary.get("recolored", 0)) >= 1)
        if self.pending_select_move:
            self.macro_queue.clear()
        dis, app = int(diff_summary.get("disappeared", 0)), int(diff_summary.get("appeared", 0))
        is_struct_event = int(diff_summary.get("recolored", 0)) > 0 or (dis != app)
        if action[0] != 6 and str(diff_summary.get("change_kind", "")) == "move" and not is_struct_event and not self.macro_queue and ns not in self.recent_hashes and self.last_action != action:
            self.macro_queue.extend([action, action])
        elif is_struct_event:
            self.macro_queue.clear()
        self.last_action = action

    def get_planner_stats(self) -> dict[str, Any]:
        return {
            "genome_version": self.genome_version, "graph_nodes": len(self.actions_by_state),
            "graph_edges": sum(len(v) for v in self.edges.values()), "est_timer_period": self.est_timer_period,
            "lethal_clicks_memorized": len(self.lethal_clicks), "lethal_edges_memorized": sum(len(v) for v in self.lethal_edges.values()),
            "total_macro_steps": self.total_macro_steps, "total_select_move_chains": self.total_select_move_chains,
            "total_lethal_avoided": self.total_lethal_avoided, "total_oscillations_blocked": self.total_oscillations_blocked,
            "value_fn_eval_count": self.value_fn_eval_count, "value_fn_error_count": self.value_fn_error_count,
        }
