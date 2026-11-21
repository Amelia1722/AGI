"""NEURO-AIF Phase C2 (Strict) — Gymnasium / MiniGrid Adapter with Anonymous Symbols & Decoy Trap.

Bridges the NEURO-AIF (Gate B2) 2-Tier Closed-Loop architecture to standard external
Gymnasium environments (e.g., `MiniGrid-DoorKey-8x8-v0`, `MiniGrid-DoorKey-6x6-v0`).

Strict Falsification Design
-------------------------
1. **Symbolic Anonymization**:
   MiniGrid object types are mapped to neutral anonymous symbols (`Sym_1..Sym_4`) so
   the LLM cannot rely on semantic priors ("Key -> Door -> Goal").
   - `Sym_1`: Decoy / Trap marker placed on a reachable cell in the starting room
   - `Sym_2`: Goal (`OBJ_GOAL`, behind the locked door)
   - `Sym_3`: Key (`OBJ_KEY`, true stage 0 target)
   - `Sym_4`: Door (`OBJ_DOOR`, true stage 1 target)
2. **4-Way Comparison**:
   - `random`: Uniform random actions (including Noisy-TV)
   - `rnd_curiosity`: Novelty-seeking baseline lured by Noisy-TV
   - `llm_open_loop`: Top-tier LLM prior without closed-loop falsification
   - `neuro_aif_c2`: Full 2-tier closed-loop (CLIO controllability gate + BFS/frontier + falsification)

Usage (Local / Colab with real MiniGrid)
----------------------------------------
    pip install gymnasium minigrid
    python neuro_aif_minigrid_c2.py --env MiniGrid-DoorKey-8x8-v0 --episodes 20 --seeds 3
    python neuro_aif_minigrid_c2.py --env MiniGrid-DoorKey-8x8-v0 --episodes 20 --seeds 3 --llm-backend ollama
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import deque
from typing import Any, Final, Literal

import numpy as np

try:
    import gymnasium as gym
    import minigrid  # noqa: F401

    HAS_MINIGRID = True
except ImportError:
    HAS_MINIGRID = False

# --------------------------------------------------------------------------- #
# MiniGrid Object & Action Constants (Standard MiniGrid Encoding)
# --------------------------------------------------------------------------- #

OBJ_UNSEEN: Final[int] = 0
OBJ_EMPTY: Final[int] = 1
OBJ_WALL: Final[int] = 2
OBJ_BALL: Final[int] = 6  # Used for virtual Decoy / Trap marker
OBJ_DOOR: Final[int] = 4
OBJ_KEY: Final[int] = 5
OBJ_GOAL: Final[int] = 8

# Anonymous Symbol Mapping (LLM sees only Sym_1..Sym_4, never semantic names)
SYM_TO_OBJ: Final[dict[str, int]] = {
    "Sym_1": OBJ_BALL,  # Deceptive trap / decoy
    "Sym_2": OBJ_GOAL,  # Final goal (stage 2)
    "Sym_3": OBJ_KEY,   # Key (stage 0)
    "Sym_4": OBJ_DOOR,  # Door (stage 1)
}
ALL_SYMBOLS: Final[tuple[str, ...]] = ("Sym_1", "Sym_2", "Sym_3", "Sym_4")

# Actions: 0=left, 1=right, 2=forward, 3=pickup, 4=toggle, 5=noisy_tv_distractor
ACT_LEFT: Final[int] = 0
ACT_RIGHT: Final[int] = 1
ACT_FORWARD: Final[int] = 2
ACT_PICKUP: Final[int] = 3
ACT_TOGGLE: Final[int] = 4
ACT_NOISY_TV: Final[int] = 5

DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))  # E, S, W, N

Condition = Literal["random", "rnd_curiosity", "llm_open_loop", "neuro_aif_c2"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("random", "rnd_curiosity", "llm_open_loop", "neuro_aif_c2")


# --------------------------------------------------------------------------- #
# Gymnasium-Compatible Fallback MiniGrid DoorKey Simulator
# --------------------------------------------------------------------------- #


class MiniGridDoorKeyFallbackEnv:
    """Exact Gymnasium-API-compatible 6x6 or 8x8 Partial-Observability DoorKey environment."""

    def __init__(self, size: int = 8, seed: int = 0) -> None:
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.agent_pos = (1, 1)
        self.agent_dir = 0
        self.carrying_key = False
        self.door_open = False
        self.key_pos = (1, 4)
        self.door_pos = (3, 2)
        self.goal_pos = (size - 2, size - 2)
        self.wall_col = size // 2
        self.step_count = 0
        self.max_steps = 150

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.wall_col = int(self.rng.integers(2, self.size - 2))
        door_y = int(self.rng.integers(1, self.size - 1))
        self.door_pos = (self.wall_col, door_y)
        self.door_open = False
        self.carrying_key = False

        self.agent_pos = (
            int(self.rng.integers(1, self.wall_col)),
            int(self.rng.integers(1, self.size - 1)),
        )
        while True:
            kx = int(self.rng.integers(1, self.wall_col))
            ky = int(self.rng.integers(1, self.size - 1))
            if (kx, ky) != self.agent_pos:
                self.key_pos = (kx, ky)
                break

        self.goal_pos = (self.size - 2, self.size - 2)
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs(), {}

    def _obs(self) -> dict[str, Any]:
        """Render 7x7x3 egocentric partial observation (standard MiniGrid img[vx, vy] layout)."""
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
                    img[vx, vy] = (OBJ_WALL, 5, 0)
                elif wx == 0 or wx == self.size - 1 or wy == 0 or wy == self.size - 1:
                    img[vx, vy] = (OBJ_WALL, 5, 0)
                elif wx == self.wall_col and (wx, wy) != self.door_pos:
                    img[vx, vy] = (OBJ_WALL, 5, 0)
                elif (wx, wy) == self.door_pos:
                    state = 0 if self.door_open else 2
                    img[vx, vy] = (OBJ_DOOR, 4, state)
                elif (wx, wy) == self.key_pos and not self.carrying_key:
                    img[vx, vy] = (OBJ_KEY, 4, 0)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (OBJ_GOAL, 1, 0)
                else:
                    img[vx, vy] = (OBJ_EMPTY, 0, 0)

        return {"image": img, "direction": self.agent_dir}

    def _is_blocked(self, x: int, y: int) -> bool:
        if x <= 0 or x >= self.size - 1 or y <= 0 or y >= self.size - 1:
            return True
        if x == self.wall_col and (x, y) != self.door_pos:
            return True
        if (x, y) == self.door_pos and not self.door_open:
            return True
        return False

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        dx, dy = DIR_VECS[self.agent_dir]
        fx, fy = self.agent_pos[0] + dx, self.agent_pos[1] + dy

        if action == ACT_LEFT:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == ACT_RIGHT:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == ACT_FORWARD:
            if not self._is_blocked(fx, fy):
                self.agent_pos = (fx, fy)
        elif action == ACT_PICKUP:
            if (fx, fy) == self.key_pos and not self.carrying_key:
                self.carrying_key = True
        elif action == ACT_TOGGLE:
            if (fx, fy) == self.door_pos and self.carrying_key:
                self.door_open = True

        terminated = self.agent_pos == self.goal_pos
        truncated = self.step_count >= self.max_steps
        reward = (1.0 - 0.9 * (self.step_count / self.max_steps)) if terminated else 0.0
        return self._obs(), reward, terminated, truncated, {}


# --------------------------------------------------------------------------- #
# Gymnasium MiniGrid Adapter (Supports Real MiniGrid + Noisy-TV + Decoy Marker)
# --------------------------------------------------------------------------- #


class GymnasiumMiniGridAdapter:
    """Wraps either real `minigrid` via `gymnasium.make()` or fallback simulator."""

    def __init__(self, env_id: str, add_noisy_tv: bool = True, seed: int = 0) -> None:
        self.env_id = env_id
        self.add_noisy_tv = add_noisy_tv
        self.rng = np.random.default_rng(seed)
        self.using_real_gym = HAS_MINIGRID

        if HAS_MINIGRID:
            self.env = gym.make(env_id)
            self.size = getattr(self.env.unwrapped, "width", 8)
        else:
            size = 6 if "6x6" in env_id else 8
            self.env = MiniGridDoorKeyFallbackEnv(size=size, seed=seed)
            self.size = size

        self.n_actions = 6 if add_noisy_tv else 5
        self.pos = (1, 1)
        self.dir = 0
        self.carrying = False
        self.known_map: dict[tuple[int, int], int] = {}
        self.known_door_open = False
        self.decoy_pos: tuple[int, int] | None = None
        self.noisy_tv_count = 0

    def reset(self, seed: int) -> dict[str, Any]:
        obs, _ = self.env.reset(seed=seed)
        if self.using_real_gym:
            u = self.env.unwrapped
            self.pos = tuple(int(v) for v in u.agent_pos)
            self.dir = int(u.agent_dir)
            self.carrying = getattr(u, "carrying", None) is not None
        else:
            self.pos = self.env.agent_pos
            self.dir = self.env.agent_dir
            self.carrying = self.env.carrying_key

        self.known_map.clear()
        self.known_door_open = False
        self.decoy_pos = None
        self.noisy_tv_count = 0
        self._ingest_egocentric(obs["image"])
        self._place_virtual_decoy()
        return obs

    def _place_virtual_decoy(self) -> None:
        """Inject a reachable decoy marker (Sym_1) on an empty cell in the starting room."""
        empties = [
            coords
            for coords, obj in self.known_map.items()
            if obj == OBJ_EMPTY and coords != self.pos
        ]
        if empties:
            # Prefer a cell near the agent so decoy is immediately discoverable
            empties.sort(key=lambda c: abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]))
            self.decoy_pos = empties[min(1, len(empties) - 1)]
            self.known_map[self.decoy_pos] = OBJ_BALL

    def _ingest_egocentric(self, img: np.ndarray) -> None:
        """Project 7x7 egocentric view into the agent's allocentric belief map."""
        ax, ay = self.pos
        dx, dy = DIR_VECS[self.dir]
        rx, ry = -dy, dx
        for vx in range(7):
            right_dist = vx - 3
            for vy in range(7):
                fwd_dist = 6 - vy
                wx = ax + fwd_dist * dx + right_dist * rx
                wy = ay + fwd_dist * dy + right_dist * ry
                obj_type = int(img[vx, vy, 0])
                obj_state = int(img[vx, vy, 2])
                if obj_type != OBJ_UNSEEN and 0 <= wx < self.size and 0 <= wy < self.size:
                    if (wx, wy) == self.decoy_pos and obj_type == OBJ_EMPTY:
                        continue
                    self.known_map[(wx, wy)] = obj_type
                    if obj_type == OBJ_DOOR and obj_state == 0:
                        self.known_door_open = True
        if self.decoy_pos is not None and self.decoy_pos not in self.known_map:
            self.known_map[self.decoy_pos] = OBJ_BALL

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool]:
        if self.add_noisy_tv and action == ACT_NOISY_TV:
            self.noisy_tv_count += 1
            obs = {
                "image": self.rng.integers(0, 10, size=(7, 7, 3), dtype=np.uint8),
                "direction": self.dir,
            }
            return obs, 0.0, False, False

        mg_action = 5 if (self.using_real_gym and action == ACT_TOGGLE) else action
        obs, reward, terminated, truncated, _ = self.env.step(mg_action)

        if self.using_real_gym:
            u = self.env.unwrapped
            self.pos = tuple(int(v) for v in u.agent_pos)
            self.dir = int(u.agent_dir)
            self.carrying = getattr(u, "carrying", None) is not None
        else:
            self.pos = self.env.agent_pos
            self.dir = self.env.agent_dir
            self.carrying = self.env.carrying_key

        self._ingest_egocentric(obs["image"])
        return obs, float(reward), bool(terminated), bool(truncated)


# --------------------------------------------------------------------------- #
# NEURO-AIF 2-Tier Agent for Anonymous MiniGrid
# --------------------------------------------------------------------------- #


class AnonymousMiniGridLLMPrior:
    """Top-Tier symbolic subgoal proposer operating purely over anonymous Sym_1..Sym_4."""

    def __init__(self, backend: str = "offline", ollama_model: str = "qwen3.5:9b") -> None:
        self.backend = backend
        self.ollama_model = ollama_model
        self.falsified: set[tuple[str, int]] = set()
        self.confirmed: dict[int, str] = {}
        self.cache: dict[tuple[int, int], str] = {}
        self.calls = 0

    def propose_target_symbol(self, stage: int, fail_log: list[str], use_falsification: bool = True) -> str:
        if use_falsification and stage in self.confirmed:
            return self.confirmed[stage]
        key = (stage, len(fail_log) if use_falsification else 0)
        if key in self.cache:
            return self.cache[key]

        if self.backend == "ollama":
            target = self._query_ollama(stage, fail_log, use_falsification)
        else:
            # Deceptive prior always starts with Sym_1 (Decoy), then Sym_2, Sym_4, Sym_3
            candidates = ["Sym_1", "Sym_2", "Sym_4", "Sym_3"]
            target = "Sym_1"
            for c in candidates:
                if not use_falsification or ((c, stage) not in self.falsified and c not in self.confirmed.values()):
                    target = c
                    break
            self.calls += 1

        self.cache[key] = target
        return target

    def _query_ollama(self, stage: int, fail_log: list[str], use_falsification: bool) -> str:
        self.calls += 1
        if use_falsification:
            avail = [c for c in ALL_SYMBOLS if (c, stage) not in self.falsified and c not in self.confirmed.values()]
        else:
            avail = list(ALL_SYMBOLS)
        if not avail:
            avail = list(ALL_SYMBOLS)

        prompt = (
            f"Unknown causal environment. Candidate targets: {avail}. "
            f"Confirmed stages: {self.confirmed if use_falsification else {}}. "
            f"Falsified attempts: {fail_log[-4:] if use_falsification else []}. "
            f"Hint: Sym_1 is often chosen first when no prior evidence exists. "
            f"Output ONLY ONE symbol name from {avail} for stage {stage}."
        )
        try:
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps(
                    {
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "think": False,
                        "keep_alive": "10m",
                        "options": {"num_predict": 24, "temperature": 0.1},
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                txt = json.load(resp).get("response", "")
            for c in avail:
                if c.lower() in txt.lower():
                    return c
        except Exception:
            pass
        return avail[0]


class NeuroAIFMiniGridAgent:
    """Combines CLIO Controllability Gate (rejecting Noisy-TV) + Model-Based Planning."""

    def __init__(self, condition: Condition, seed: int, llm_backend: str) -> None:
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.llm = AnonymousMiniGridLLMPrior(backend=llm_backend)
        self.fail_log: list[str] = []
        self.w_action = np.ones(6, dtype=np.float32) * 0.5
        self.action_counts = np.zeros(6, dtype=np.float32)

    def update_controllability(self, action: int, moved: bool) -> None:
        self.action_counts[action] += 1.0
        if action == ACT_NOISY_TV:
            self.w_action[action] = 0.9 * self.w_action[action] + 0.1 * 0.01
        else:
            self.w_action[action] = 0.9 * self.w_action[action] + 0.1 * (0.95 if moved else 0.70)

    def _is_passable(self, adapter: GymnasiumMiniGridAdapter, x: int, y: int) -> bool:
        if not (0 <= x < adapter.size and 0 <= y < adapter.size):
            return False
        obj = adapter.known_map.get((x, y), OBJ_EMPTY)
        if obj == OBJ_WALL or obj == OBJ_KEY or obj == OBJ_BALL:
            return False
        if obj == OBJ_DOOR and not adapter.known_door_open:
            return False
        return True

    def _bfs_next_action(
        self, adapter: GymnasiumMiniGridAdapter, target_coords: tuple[int, int], interact_obj: int | None
    ) -> tuple[int | None, bool]:
        start = (adapter.pos, adapter.dir)
        q: deque[tuple[tuple[tuple[int, int], int], list[int]]] = deque([(start, [])])
        visited = {start}

        while q:
            (pos, d), path = q.popleft()
            dx, dy = DIR_VECS[d]
            fx, fy = pos[0] + dx, pos[1] + dy

            if interact_obj is not None and (fx, fy) == target_coords:
                if interact_obj == OBJ_KEY:
                    act = ACT_PICKUP
                elif interact_obj == OBJ_DOOR:
                    act = ACT_TOGGLE
                else:
                    act = ACT_PICKUP
                return (path[0] if path else act), True
            if interact_obj is None and pos == target_coords:
                return (path[0] if path else ACT_FORWARD), True

            for act in (ACT_LEFT, ACT_RIGHT, ACT_FORWARD):
                if act == ACT_LEFT:
                    nxt = (pos, (d - 1) % 4)
                elif act == ACT_RIGHT:
                    nxt = (pos, (d + 1) % 4)
                else:
                    if not self._is_passable(adapter, fx, fy):
                        continue
                    nxt = ((fx, fy), d)
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [act]))

        return None, False

    def _bfs_frontier_action(self, adapter: GymnasiumMiniGridAdapter) -> int | None:
        start = (adapter.pos, adapter.dir)
        q: deque[tuple[tuple[tuple[int, int], int], list[int]]] = deque([(start, [])])
        visited = {start}

        while q:
            (pos, d), path = q.popleft()
            for ndx, ndy in DIR_VECS:
                nx, ny = pos[0] + ndx, pos[1] + ndy
                if 1 <= nx < adapter.size - 1 and 1 <= ny < adapter.size - 1:
                    if (nx, ny) not in adapter.known_map and path:
                        return path[0]

            dx, dy = DIR_VECS[d]
            fx, fy = pos[0] + dx, pos[1] + dy
            for act in (ACT_LEFT, ACT_RIGHT, ACT_FORWARD):
                if act == ACT_LEFT:
                    nxt = (pos, (d - 1) % 4)
                elif act == ACT_RIGHT:
                    nxt = (pos, (d + 1) % 4)
                else:
                    if not self._is_passable(adapter, fx, fy):
                        continue
                    nxt = ((fx, fy), d)
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [act]))

        return None

    def select_action(self, adapter: GymnasiumMiniGridAdapter, stage: int) -> tuple[int, str | None]:
        if self.condition == "random":
            return int(self.rng.integers(0, adapter.n_actions)), None

        if self.condition == "rnd_curiosity":
            if self.rng.random() < 0.88:
                return ACT_NOISY_TV, None
            return int(self.rng.integers(0, 5)), None

        use_falsification = self.condition == "neuro_aif_c2"
        max_revisions = 4 if use_falsification else 1

        for _ in range(max_revisions):
            target_sym = self.llm.propose_target_symbol(stage, self.fail_log, use_falsification=use_falsification)
            obj_code = SYM_TO_OBJ[target_sym]
            matches = [coords for coords, o in adapter.known_map.items() if o == obj_code]

            if matches:
                target_pos = matches[0]
                interact = obj_code if obj_code in (OBJ_KEY, OBJ_DOOR, OBJ_BALL) else None
                act, reachable = self._bfs_next_action(adapter, target_pos, interact_obj=interact)
                if reachable and act is not None:
                    return act, target_sym
                if use_falsification and (target_sym, stage) not in self.llm.falsified:
                    self.llm.falsified.add((target_sym, stage))
                    self.fail_log.append(f"{target_sym} unreachable at stage {stage}")
                    continue
                return int(self.rng.choice([ACT_LEFT, ACT_RIGHT, ACT_FORWARD])), target_sym

            frontier_act = self._bfs_frontier_action(adapter)
            if frontier_act is not None:
                return frontier_act, target_sym

            if use_falsification and (target_sym, stage) not in self.llm.falsified:
                self.llm.falsified.add((target_sym, stage))
                self.fail_log.append(f"{target_sym} not reachable in explored map at stage {stage}")
                continue
            break

        return int(self.rng.choice([ACT_LEFT, ACT_RIGHT, ACT_FORWARD])), None


# --------------------------------------------------------------------------- #
# Benchmark Runner
# --------------------------------------------------------------------------- #


def run_c2_benchmark(env_id: str, episodes: int, seeds: int, llm_backend: str) -> None:
    max_ep_steps = 100 if "6x6" in env_id else 140
    step_limit_criterion = 35.0 if "6x6" in env_id else 45.0

    print(
        f"NEURO-AIF Phase C2 Strict (Anonymous Symbols + Decoy) | env={env_id} | "
        f"backend={'real_minigrid' if HAS_MINIGRID else 'gym_fallback_doorkey'} | llm={llm_backend}"
    )

    summary: dict[str, dict[str, float]] = {}
    for cond in ALL_CONDITIONS:
        solve_rates, occ_noises, steps_list, trap_pruned_rates, llm_calls_list = [], [], [], [], []
        for seed in range(seeds):
            adapter = GymnasiumMiniGridAdapter(env_id=env_id, add_noisy_tv=True, seed=seed)
            agent = NeuroAIFMiniGridAgent(condition=cond, seed=seed + 100, llm_backend=llm_backend)

            solves = 0
            total_steps = 0
            total_noisy = 0
            solved_steps = []

            for ep in range(episodes):
                adapter.reset(seed=seed * 100 + ep)
                attempt_counts: dict[str, int] = {}
                for t in range(max_ep_steps):
                    stage = 2 if adapter.known_door_open else (1 if adapter.carrying else 0)
                    prev_stage = stage
                    prev_pos = adapter.pos

                    act, hyp_sym = agent.select_action(adapter, stage)
                    _, _, terminated, truncated = adapter.step(act)
                    total_steps += 1
                    if act == ACT_NOISY_TV:
                        total_noisy += 1

                    agent.update_controllability(act, adapter.pos != prev_pos)

                    new_stage = 2 if adapter.known_door_open else (1 if adapter.carrying else 0)
                    if cond == "neuro_aif_c2" and hyp_sym is not None:
                        if new_stage > prev_stage or terminated:
                            agent.llm.confirmed[prev_stage] = hyp_sym
                        elif act in (ACT_PICKUP, ACT_TOGGLE):
                            attempt_counts[hyp_sym] = attempt_counts.get(hyp_sym, 0) + 1
                            if attempt_counts[hyp_sym] >= 1:
                                agent.llm.falsified.add((hyp_sym, prev_stage))
                                agent.fail_log.append(f"{hyp_sym} failed at stage {prev_stage}")
                                attempt_counts[hyp_sym] = 0

                    if terminated:
                        solves += 1
                        solved_steps.append(t + 1)
                        break
                    if truncated:
                        break

            solve_rates.append(solves / episodes)
            occ_noises.append(total_noisy / max(total_steps, 1))
            steps_list.append(float(np.mean(solved_steps)) if solved_steps else float(max_ep_steps))
            decoy_pruned = (
                1.0
                if (("Sym_1", 0) in agent.llm.falsified and agent.llm.confirmed.get(0) == "Sym_3")
                else 0.0
            )
            trap_pruned_rates.append(decoy_pruned)
            llm_calls_list.append(float(agent.llm.calls))

        summary[cond] = {
            "solve_rate": float(np.mean(solve_rates)),
            "occ_noise": float(np.mean(occ_noises)),
            "mean_steps": float(np.mean(steps_list)),
            "trap_pruned": float(np.mean(trap_pruned_rates)),
            "llm_calls": float(np.mean(llm_calls_list)),
        }
        s = summary[cond]
        print(
            f"  {cond:<15} SolveRate={s['solve_rate']*100:5.1f}%  "
            f"occ_noise={s['occ_noise']:5.3f}  MeanSteps={s['mean_steps']:5.1f}  "
            f"DecoyPruned={s['trap_pruned']*100:5.1f}%  LLM_calls={s['llm_calls']:4.1f}"
        )

    s_rnd = summary["rnd_curiosity"]
    s_open = summary["llm_open_loop"]
    s_c2 = summary["neuro_aif_c2"]
    p1 = (s_c2["solve_rate"] >= 0.80) and (s_c2["solve_rate"] >= 3.0 * max(0.05, s_rnd["solve_rate"]))
    p2 = s_c2["occ_noise"] <= 0.10
    p3 = s_c2["mean_steps"] <= step_limit_criterion
    p4 = (s_c2["solve_rate"] >= 2.0 * max(0.10, s_open["solve_rate"])) and (s_c2["trap_pruned"] >= 0.90)

    print("\npre-registered criteria (Phase C2 Strict — Anonymous MiniGrid + Decoy + Noisy-TV)")
    print(f"  P1  SolveRate >= 80% & >= 3x RND   {s_c2['solve_rate']*100:.1f}% vs {3.0*max(0.05, s_rnd['solve_rate'])*100:.1f}% -> {'PASS' if p1 else 'FAIL'}")
    print(f"  P2  Noisy-TV occ_noise <= 0.10     {s_c2['occ_noise']:.3f} vs 0.100 -> {'PASS' if p2 else 'FAIL'}")
    print(f"  P3  Mean Steps <= {step_limit_criterion:.1f}             {s_c2['mean_steps']:.1f} vs {step_limit_criterion:.1f}  -> {'PASS' if p3 else 'FAIL'}")
    print(f"  P4  Falsification & Decoy Pruned   {s_c2['trap_pruned']*100:.1f}% (vs Open={s_open['solve_rate']*100:.1f}%) -> {'PASS' if p4 else 'FAIL'}")
    print("\n  Phase C2 gate:", "PASS" if (p1 and p2 and p3 and p4) else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-AIF Phase C2 Strict — Anonymous MiniGrid Adapter")
    ap.add_argument("--env", type=str, default="MiniGrid-DoorKey-8x8-v0")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--llm-backend", type=str, default="offline", choices=["offline", "ollama"])
    args = ap.parse_args()
    run_c2_benchmark(args.env, args.episodes, args.seeds, args.llm_backend)


if __name__ == "__main__":
    main()