"""Held-Out Unseen Rule Evaluation Suite (`heldout_rule_suite.py`).

Evaluates the FROZEN `GeneralFactorCausalPlanner` (`neuro_aif_general_core.py`)
on two brand-new rule tasks never used during core development, comparing
`simple_explore`, `transition_plan`, and `general_core` under identical budgets:

3. `consumable_craft`:
   - Pick up Raw Material `(5, col, 1)` matching Crafting Station `(7, col, 2)`
     (ignoring Decoy `(6, d_col, 1)`), operate Station (`action 4`) to consume
     material and activate Goal `(8, 1, 2) -> (8, 1, 0)`.
4. `reversible_switch`:
   - Switches A `(7, 1, {0,2})` and B `(7, 2, {0,2})` start in random ON/OFF states
     (never both ON). Toggling (`action 4`) flips `OFF <-> ON` reversibly.
     Goal `(8, 1, 2)` activates `(8, 1, 0)` iff both A and B are ON.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from typing import Any, Final

import numpy as np

from neuro_aif_general_planner import GeneralFactorCausalPlanner

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

N_ACTIONS: Final[int] = 6
ACT_NOISY_TV: Final[int] = 5
DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))


class _ConsumableCraftSim:
    def __init__(self, seed: int = 0) -> None:
        self.size = 7
        self.max_steps = 200
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cols = self.rng.choice(6, size=2, replace=False)
        self.c_mat = int(cols[0])
        self.c_dec = int(cols[1])

        cells = [(x, y) for x in range(1, self.size - 1) for y in range(1, self.size - 1)]
        self.rng.shuffle(cells)
        self.agent_pos = cells[0]
        self.mat_pos = cells[1]
        self.dec_pos = cells[2]
        self.station_pos = cells[3]
        self.goal_pos = cells[4]

        self.mat_taken = False
        self.dec_taken = False
        self.carrying: tuple[str, tuple[int, int, int]] | None = None
        self.crafted = False
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def layout_fingerprint(self) -> tuple[Any, ...]:
        return (
            "consumable_craft",
            self.c_mat,
            self.c_dec,
            self.agent_pos,
            self.mat_pos,
            self.dec_pos,
            self.station_pos,
            self.goal_pos,
            self.agent_dir,
        )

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
                elif (wx, wy) == self.mat_pos and not self.mat_taken:
                    img[vx, vy] = (5, self.c_mat, 1)
                elif (wx, wy) == self.dec_pos and not self.dec_taken:
                    img[vx, vy] = (6, self.c_dec, 1)
                elif (wx, wy) == self.station_pos:
                    img[vx, vy] = (7, self.c_mat, 0 if self.crafted else 2)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0) if self.crafted else (8, 1, 2)
                else:
                    img[vx, vy] = (1, 0, 0)
        if self.carrying is not None:
            img[3, 6] = self.carrying[1]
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
                or ((fx, fy) == self.mat_pos and not self.mat_taken)
                or ((fx, fy) == self.dec_pos and not self.dec_taken)
                or ((fx, fy) == self.station_pos)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 3:
            if self.carrying is None:
                if (fx, fy) == self.mat_pos and not self.mat_taken:
                    self.mat_taken = True
                    self.carrying = ("mat", (5, self.c_mat, 1))
                elif (fx, fy) == self.dec_pos and not self.dec_taken:
                    self.dec_taken = True
                    self.carrying = ("dec", (6, self.c_dec, 1))
            else:
                if 1 <= fx < self.size - 1 and 1 <= fy < self.size - 1:
                    occ = (
                        ((fx, fy) == self.mat_pos and not self.mat_taken)
                        or ((fx, fy) == self.dec_pos and not self.dec_taken)
                        or ((fx, fy) == self.station_pos)
                    )
                    if not occ:
                        kind, _ = self.carrying
                        if kind == "mat":
                            self.mat_pos, self.mat_taken = (fx, fy), False
                        else:
                            self.dec_pos, self.dec_taken = (fx, fy), False
                        self.carrying = None
        elif action == 4:
            if (fx, fy) == self.station_pos and not self.crafted and self.carrying is not None:
                if self.carrying[0] == "mat":
                    self.crafted = True
                    self.carrying = None

        goal = (self.agent_pos == self.goal_pos) and self.crafted
        trunc = self.step_count >= self.max_steps
        rew = (1.0 - 0.5 * (self.step_count / self.max_steps)) if goal else 0.0
        return self._obs(), rew, goal, trunc


class _ReversibleSwitchSim:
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
        self.sw_a_pos = cells[1]
        self.sw_b_pos = cells[2]
        self.sw_d_pos = cells[3]
        self.goal_pos = cells[4]

        # Random initial parity: (False, False), (True, False), or (False, True)
        init_mode = int(self.rng.integers(0, 3))
        self.a_on = init_mode == 1
        self.b_on = init_mode == 2
        self.d_on = False
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def layout_fingerprint(self) -> tuple[Any, ...]:
        return (
            "reversible_switch",
            self.agent_pos,
            self.sw_a_pos,
            self.sw_b_pos,
            self.sw_d_pos,
            self.goal_pos,
            self.a_on,
            self.b_on,
            self.agent_dir,
        )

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
                elif (wx, wy) == self.sw_a_pos:
                    img[vx, vy] = (7, 1, 0 if self.a_on else 2)
                elif (wx, wy) == self.sw_b_pos:
                    img[vx, vy] = (7, 2, 0 if self.b_on else 2)
                elif (wx, wy) == self.sw_d_pos:
                    img[vx, vy] = (9, 4, 0 if self.d_on else 2)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0) if (self.a_on and self.b_on) else (8, 1, 2)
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
                or (fx, fy) in (self.sw_a_pos, self.sw_b_pos, self.sw_d_pos)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 4:
            if (fx, fy) == self.sw_a_pos:
                self.a_on = not self.a_on
            elif (fx, fy) == self.sw_b_pos:
                self.b_on = not self.b_on
            elif (fx, fy) == self.sw_d_pos:
                self.d_on = not self.d_on

        goal = (self.agent_pos == self.goal_pos) and self.a_on and self.b_on
        trunc = self.step_count >= self.max_steps
        rew = (1.0 - 0.5 * (self.step_count / self.max_steps)) if goal else 0.0
        return self._obs(), rew, goal, trunc


class BlackBoxHeldoutAdapter:
    def __init__(self, task_name: str, seed: int = 0) -> None:
        self._env = _ConsumableCraftSim(seed=seed) if task_name == "consumable_craft" else _ReversibleSwitchSim(seed=seed)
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


def run_heldout(train_episodes: int, eval_episodes: int, seeds: int) -> None:
    modes = ("simple_explore", "transition_plan", "general_core")
    for task in ("consumable_craft", "reversible_switch"):
        max_ep_t = 200
        print(f"\n=== Held-Out Unseen Rule Task: {task} (train_ep={train_episodes}, eval_ep={eval_episodes}, seeds={seeds}) ===")
        for mode in modes:
            tr_sol, ev_sol, first_eps, steps_l = [], [], [], []
            total_ov, total_ev = 0, 0
            for seed in range(seeds):
                ad = BlackBoxHeldoutAdapter(task, seed=seed)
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
    run_heldout(args.train_episodes, args.eval_episodes, args.seeds)


if __name__ == "__main__":
    main()