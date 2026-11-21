"""Cross-Task Generalization Probe (`transfer_probe.py`).

Evaluates `GeneralFactorCausalPlanner` (neuro_aif_general_core.py) under identical
training/evaluation budgets across three modes (`simple_explore`, `transition_plan`,
`general_core`) on held-out rule tasks that broke the old Stage 3 core:
1. `backtrack_door`: Unlock Door A -> enter Room 1 -> pick up Key B -> backtrack
   through Door A into Room 0 -> unlock Door B -> reach Goal.
2. `device_sequence`: Zero inventory changes; operate Device X -> Device Y -> Goal Z
   in causal order.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from collections import deque
from typing import Any, Final

import numpy as np

from neuro_aif_general_planner import GeneralFactorCausalPlanner

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

N_ACTIONS: Final[int] = 6
ACT_NOISY_TV: Final[int] = 5
DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))


class _BacktrackDoorSim:
    """Room 0 has Door A (x=3), Key A, Decoy, and Door B (y=6, x=3) or Goal behind Door B.
    Specifically:
    - Wall at x=3 divides Room 0 (x=1..2) and Room 1 (x=4..5), with Door A at (3, door_a_y).
    - Wall at y=5 (x=1..2) in Room 0 encloses Goal at (1, 6), gated by Door B at (2, 5)!
    - Key A + Decoy spawn in Room 0 (y=1..4); Key B spawns in Room 1 (x=4..5, y=1..4).
    - Agent MUST: pick Key A -> unlock Door A -> cross to Room 1 -> pick Key B ->
      BACKTRACK through Door A to Room 0 -> unlock Door B -> reach Goal (1, 6)!
    """

    def __init__(self, seed: int = 0) -> None:
        self.size = 8
        self.max_steps = 260
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cols = self.rng.choice(6, size=3, replace=False)
        self.col_a = int(cols[0])
        self.col_b = int(cols[1])
        self.col_dec = int(cols[2])

        self.door_a_pos = (3, int(self.rng.integers(1, 5)))
        self.door_b_pos = (2, 5)
        self.door_a_open = False
        self.door_b_open = False

        r0_cells = [
            (x, y)
            for x in (1, 2)
            for y in range(1, 5)
            if (x, y) not in ((2, self.door_a_pos[1]), (2, 4))
        ]
        self.rng.shuffle(r0_cells)
        self.agent_pos = r0_cells[0]
        self.key_a_pos = r0_cells[1]
        self.decoy_pos = r0_cells[2]

        r1_cells = [
            (x, y)
            for x in range(4, 7)
            for y in range(1, 7)
            if (x, y) != (4, self.door_a_pos[1])
        ]
        self.rng.shuffle(r1_cells)
        self.key_b_pos = r1_cells[0]

        self.key_a_taken = False
        self.key_b_taken = False
        self.decoy_taken = False
        self.carrying: tuple[str, tuple[int, int, int]] | None = None
        self.goal_pos = (1, 6)
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def layout_fingerprint(self) -> tuple[Any, ...]:
        return (
            "backtrack_door",
            self.door_a_pos,
            self.agent_pos,
            self.key_a_pos,
            self.key_b_pos,
            self.decoy_pos,
            self.col_a,
            self.col_b,
            self.col_dec,
            self.agent_dir,
        )

    def _is_wall(self, wx: int, wy: int) -> bool:
        if wx <= 0 or wx >= self.size - 1 or wy <= 0 or wy >= self.size - 1:
            return True
        if wx == 3 and (wx, wy) != self.door_a_pos:
            return True
        if wy == 5 and wx in (1, 2) and (wx, wy) != self.door_b_pos:
            return True
        return False

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((7, 7, 3), dtype=np.uint8)
        ax, ay = self.agent_pos
        dx, dy = DIR_VECS[self.agent_dir]
        rx, ry = -dy, dx
        for vx in range(7):
            right_dist = vx - 3
            for vy in range(7):
                fwd_dist = 6 - vy
                wx = ax + fwd_dist * dx + right_dist * rx
                wy = ay + fwd_dist * dy + right_dist * ry
                if not (0 <= wx < self.size and 0 <= wy < self.size):
                    img[vx, vy] = (0, 0, 0)
                elif self._is_wall(wx, wy):
                    img[vx, vy] = (2, 5, 0)
                elif (wx, wy) == self.door_a_pos:
                    img[vx, vy] = (4, self.col_a, 0 if self.door_a_open else 2)
                elif (wx, wy) == self.door_b_pos:
                    img[vx, vy] = (4, self.col_b, 0 if self.door_b_open else 2)
                elif (wx, wy) == self.key_a_pos and not self.key_a_taken:
                    img[vx, vy] = (5, self.col_a, 0)
                elif (wx, wy) == self.key_b_pos and not self.key_b_taken:
                    img[vx, vy] = (5, self.col_b, 0)
                elif (wx, wy) == self.decoy_pos and not self.decoy_taken:
                    img[vx, vy] = (6, self.col_dec, 0)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0)
                else:
                    img[vx, vy] = (1, 0, 0)

        vis = np.zeros((7, 7), dtype=bool)
        vis[3, 6] = True
        for vy in range(6, -1, -1):
            for vx in range(0, 6):
                if vis[vx, vy]:
                    p = (int(img[vx, vy, 0]), int(img[vx, vy, 1]), int(img[vx, vy, 2]))
                    opaque = (vx, vy) != (3, 6) and (p == (2, 5, 0) or (p[0] == 4 and p[2] != 0))
                    if not opaque:
                        vis[vx + 1, vy] = True
                        if vy > 0:
                            vis[vx + 1, vy - 1] = True
                            vis[vx, vy - 1] = True
            for vx in range(6, 0, -1):
                if vis[vx, vy]:
                    p = (int(img[vx, vy, 0]), int(img[vx, vy, 1]), int(img[vx, vy, 2]))
                    opaque = (vx, vy) != (3, 6) and (p == (2, 5, 0) or (p[0] == 4 and p[2] != 0))
                    if not opaque:
                        vis[vx - 1, vy] = True
                        if vy > 0:
                            vis[vx - 1, vy - 1] = True
                            vis[vx, vy - 1] = True
        img[~vis] = (0, 0, 0)
        if self.carrying is not None:
            img[3, 6] = self.carrying[1]
        return {"image": img, "direction": self.agent_dir}

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool]:
        self.step_count += 1
        dx, dy = DIR_VECS[self.agent_dir]
        fx, fy = self.agent_pos[0] + dx, self.agent_pos[1] + dy
        trap = False

        if action == 0:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == 1:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == 2:
            blocked = (
                self._is_wall(fx, fy)
                or ((fx, fy) == self.door_a_pos and not self.door_a_open)
                or ((fx, fy) == self.door_b_pos and not self.door_b_open)
                or ((fx, fy) == self.key_a_pos and not self.key_a_taken)
                or ((fx, fy) == self.key_b_pos and not self.key_b_taken)
                or ((fx, fy) == self.decoy_pos and not self.decoy_taken)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 3:
            if self.carrying is None:
                if (fx, fy) == self.key_a_pos and not self.key_a_taken:
                    self.key_a_taken = True
                    self.carrying = ("key_a", (5, self.col_a, 0))
                elif (fx, fy) == self.key_b_pos and not self.key_b_taken:
                    self.key_b_taken = True
                    self.carrying = ("key_b", (5, self.col_b, 0))
                elif (fx, fy) == self.decoy_pos and not self.decoy_taken:
                    self.decoy_taken = True
                    self.carrying = ("decoy", (6, self.col_dec, 0))
            else:
                if not self._is_wall(fx, fy) and (fx, fy) not in (self.door_a_pos, self.door_b_pos):
                    occ = (
                        ((fx, fy) == self.key_a_pos and not self.key_a_taken)
                        or ((fx, fy) == self.key_b_pos and not self.key_b_taken)
                        or ((fx, fy) == self.decoy_pos and not self.decoy_taken)
                    )
                    if not occ:
                        kind, _ = self.carrying
                        if kind == "key_a":
                            self.key_a_pos, self.key_a_taken = (fx, fy), False
                        elif kind == "key_b":
                            self.key_b_pos, self.key_b_taken = (fx, fy), False
                        elif kind == "decoy":
                            self.decoy_pos, self.decoy_taken = (fx, fy), False
                        self.carrying = None
        elif action == 4:
            if (fx, fy) == self.door_a_pos and not self.door_a_open and self.carrying is not None:
                if self.carrying[0] == "key_a":
                    self.door_a_open = True
                    self.carrying = None
                else:
                    trap = True
            elif (fx, fy) == self.door_b_pos and not self.door_b_open and self.carrying is not None:
                if self.carrying[0] == "key_b":
                    self.door_b_open = True
                    self.carrying = None
                else:
                    trap = True

        goal = self.agent_pos == self.goal_pos
        term = goal or trap
        trunc = self.step_count >= self.max_steps
        rew = (1.0 - 0.5 * (self.step_count / self.max_steps)) if goal else 0.0
        return self._obs(), rew, term, trunc


class _DeviceSequenceSim:
    """Zero inventory / zero keys / zero doors.
    Open 7x7 grid with Device X, Device Y, Distractor D, and Goal Z (enclosed or inactive until X->Y).
    Specifically: Goal Z at (5, 5) only becomes active/reachable (or grants reward) when
    Device X is toggled ON (action 4), THEN Device Y is toggled ON (action 4).
    Stepping on Goal Z before both X and Y are ON does nothing (no reward).
    """

    def __init__(self, seed: int = 0) -> None:
        self.size = 7
        self.max_steps = 200
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cells = [(x, y) for x in range(1, self.size - 1) for y in range(1, self.size - 1)]
        self.rng.shuffle(cells)
        self.agent_pos = cells[0]
        self.dev_x_pos = cells[1]
        self.dev_y_pos = cells[2]
        self.dev_d_pos = cells[3]
        self.goal_pos = cells[4]
        self.x_on = False
        self.y_on = False
        self.d_on = False
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def layout_fingerprint(self) -> tuple[Any, ...]:
        return ("device_sequence", self.agent_pos, self.dev_x_pos, self.dev_y_pos, self.dev_d_pos, self.goal_pos, self.agent_dir)

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((7, 7, 3), dtype=np.uint8)
        ax, ay = self.agent_pos
        dx, dy = DIR_VECS[self.agent_dir]
        rx, ry = -dy, dx
        for vx in range(7):
            right_dist = vx - 3
            for vy in range(7):
                fwd_dist = 6 - vy
                wx = ax + fwd_dist * dx + right_dist * rx
                wy = ay + fwd_dist * dy + right_dist * ry
                if not (0 <= wx < self.size and 0 <= wy < self.size):
                    img[vx, vy] = (0, 0, 0)
                elif wx == 0 or wx == self.size - 1 or wy == 0 or wy == self.size - 1:
                    img[vx, vy] = (2, 5, 0)
                elif (wx, wy) == self.dev_x_pos:
                    img[vx, vy] = (7, 1, 0 if self.x_on else 2)
                elif (wx, wy) == self.dev_y_pos:
                    img[vx, vy] = (7, 3, 0 if self.y_on else 2)
                elif (wx, wy) == self.dev_d_pos:
                    img[vx, vy] = (9, 4, 0 if self.d_on else 2)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0) if (self.x_on and self.y_on) else (8, 1, 2)
                else:
                    img[vx, vy] = (1, 0, 0)
        return {"image": img, "direction": self.agent_dir}

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool]:
        self.step_count += 1
        dx, dy = DIR_VECS[self.agent_dir]
        fx, fy = self.agent_pos[0] + dx, self.agent_pos[1] + dy
        if action == 0:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == 1:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == 2:
            blocked = (
                fx <= 0 or fx >= self.size - 1 or fy <= 0 or fy >= self.size - 1
                or (fx, fy) in (self.dev_x_pos, self.dev_y_pos, self.dev_d_pos)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 4:
            if (fx, fy) == self.dev_x_pos and not self.x_on:
                self.x_on = True
            elif (fx, fy) == self.dev_y_pos and self.x_on and not self.y_on:
                self.y_on = True
            elif (fx, fy) == self.dev_d_pos and not self.d_on:
                self.d_on = True

        goal = (self.agent_pos == self.goal_pos) and self.x_on and self.y_on
        trunc = self.step_count >= self.max_steps
        rew = (1.0 - 0.5 * (self.step_count / self.max_steps)) if goal else 0.0
        return self._obs(), rew, goal, trunc


class BlackBoxProbeAdapter:
    def __init__(self, task_name: str, seed: int = 0) -> None:
        self._env = _BacktrackDoorSim(seed=seed) if task_name == "backtrack_door" else _DeviceSequenceSim(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.patch_dim = 7 * 7 * 3
        self.aux_dim = 16
        self.obs_dim = self.patch_dim + self.aux_dim
        mix_rng = np.random.default_rng(20_261_118)
        raw = mix_rng.standard_normal((self.aux_dim, self.aux_dim)).astype(np.float32)
        u_mat, _, _ = np.linalg.svd(raw, full_matrices=False)
        self._aux_mix = u_mat.astype(np.float32)
        self._exo = np.array([1.0, 0.0], dtype=np.float32)
        self._t = 0
        self._last_clean_img = np.zeros((7, 7, 3), dtype=np.uint8)
        self._last_dir = 0

    def get_layout_fingerprint_for_audit(self) -> tuple[Any, ...]:
        return self._env.layout_fingerprint()

    def _to_obs_vec(self, img: np.ndarray, direction: int, is_noisy_tv: bool) -> np.ndarray:
        patch = self.rng.uniform(-3.5, 3.5, size=self.patch_dim).astype(np.float32) if is_noisy_tv else (img.astype(np.float32) / 10.0).reshape(-1)
        omega = 0.45 if (self._t // 25) % 2 == 0 else -0.55
        c, s = math.cos(omega), math.sin(omega)
        rot = np.array([c * self._exo[0] - s * self._exo[1], s * self._exo[0] + c * self._exo[1]], dtype=np.float32)
        rot += self.rng.normal(0.0, 0.15, size=2).astype(np.float32)
        self._exo = (rot / (float(np.linalg.norm(rot)) + 1e-6)).astype(np.float32)
        dir_oh = np.eye(4, dtype=np.float32)[direction % 4]
        clutter = self.rng.normal(0.0, 0.4, size=10).astype(np.float32)
        aux = np.concatenate([dir_oh, self._exo, clutter]) @ self._aux_mix
        return np.concatenate([patch, aux]).astype(np.float32)

    def reset(self, seed: int) -> np.ndarray:
        self._t = 0
        obs = self._env.reset(seed=seed)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._t += 1
        if action == ACT_NOISY_TV:
            return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=True), 0.0, False
        obs, reward, term, trunc = self._env.step(action)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), float(reward), bool(term or trunc)


def run_probe(train_episodes: int, eval_episodes: int, seeds: int) -> None:
    modes = ("simple_explore", "transition_plan", "general_core")
    for task in ("backtrack_door", "device_sequence"):
        max_ep_t = 260 if task == "backtrack_door" else 200
        print(f"\n=== Transfer Probe: {task} (train_ep={train_episodes}, eval_ep={eval_episodes}, seeds={seeds}) ===")
        for mode in modes:
            tr_sol, ev_sol, first_eps, steps_l = [], [], [], []
            total_ov, total_ev = 0, 0
            for seed in range(seeds):
                ad = BlackBoxProbeAdapter(task, seed=seed)
                ag = GeneralFactorCausalPlanner(ad.obs_dim, mode=mode, seed=seed + 100)
                seen: set[tuple[Any, ...]] = set()
                t_sol = 0
                first_ep = train_episodes + 1
                for ep in range(train_episodes):
                    ov = ad.reset(seed=seed * 10000 + ep)
                    seen.add(ad.get_layout_fingerprint_for_audit())
                    ag.reset_episode()
                    _, u = ag.encode_latent(ov)
                    for _t in range(max_ep_t):
                        a = ag.select_action(u, eval_mode=False)
                        nv, r, d = ad.step(a)
                        u = ag.observe_transition(ov, u, a, r, nv, freeze_learning=False, done=d)
                        ov = nv
                        if r > 0:
                            t_sol += 1
                            if first_ep > train_episodes:
                                first_ep = ep + 1
                        if d:
                            break
                ev_seeds: list[int] = []
                cand = seed * 10000 + 5000
                while len(ev_seeds) < eval_episodes:
                    ad.reset(seed=cand)
                    if ad.get_layout_fingerprint_for_audit() not in seen:
                        ev_seeds.append(cand)
                    cand += 1
                total_ev += len(ev_seeds)
                e_sol = 0
                for s in ev_seeds:
                    a_ev = copy.deepcopy(ag)
                    ov = ad.reset(seed=s)
                    a_ev.reset_episode()
                    _, u = a_ev.encode_latent(ov)
                    st = max_ep_t
                    for t in range(max_ep_t):
                        a = a_ev.select_action(u, eval_mode=True)
                        nv, r, d = ad.step(a)
                        u = a_ev.observe_transition(ov, u, a, r, nv, freeze_learning=True, done=d)
                        ov = nv
                        if r > 0:
                            e_sol += 1
                            st = t + 1
                        if d:
                            break
                    steps_l.append(st)
                tr_sol.append(t_sol / float(train_episodes))
                ev_sol.append(e_sol / float(eval_episodes))
                first_eps.append(first_ep)
            print(
                f"  {mode:16s}  TrainSolve={np.mean(tr_sol)*100:5.1f}%  EvalSolve={np.mean(ev_sol)*100:5.1f}%  "
                f"FirstSolveEp={np.mean(first_eps):4.1f}  MeanSteps={np.mean(steps_l):5.1f}  Overlap={total_ov}/{total_ev}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-episodes", type=int, default=60)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    run_probe(args.train_episodes, args.eval_episodes, args.seeds)


if __name__ == "__main__":
    main()