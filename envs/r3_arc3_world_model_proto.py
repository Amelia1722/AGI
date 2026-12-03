"""Phase R3 Stage R3-0 — 100% Game-Agnostic Object-Centric State Graph & Online Symbolic World Model (`envs/r3_arc3_world_model_proto.py`).

Strictly implements `specs/RFC_R3_0_ARC3_WORLD_MODEL_RSI.md` (FROZEN v1.0, SHA-256 `6abdf6f56611`) §2 & §3.1:
- **100% Game-Agnostic & Anti-Cheat Clean**:
  * ZERO game IDs, ZERO hardcoded coordinates/colors/procedures, ZERO access to private simulator internals.
  * Observes ONLY the public 64x64 integer frame, public `available_actions`, public state string, and public
    level completion counter.
- **Automatic Online HUD / Timer-Bar Masking (100% Generic Perception)**:
  * Automatically detects 1D monotonic progress/timer bars (thin horizontal/vertical strips changing by 1-2 px
    per step independent of action) purely from frame-to-frame pixel diffs — zero hardcoded positions or colors.
  * Computes board state hashes, true no-op checks, and rigid object motion on the non-HUD playfield so state
    graphs preserve cycles/shortest paths and world models identify true controllable objects instead of timers.
- **Three Comparable Agents (Identical 400-step & 60s/game Budget)**:
  1. `Arm R0` (`RandomNonDupAgent`): Random + non-repeating per-state action baseline.
  2. `Arm W1` (`ObjectGraphFrontierAgent`): Automatic background & HUD masking -> 4-connected object extraction ->
     automatic coordinate action reduction (4,096 -> <= 28 object-centric pixels) -> state-hash transition graph
     with true no-op pruning and shortest-path BFS frontier exploration.
  3. `Arm W2` (`SymbolicWorldModelAgent`): Builds upon `Arm W1` and adds:
     - Automatic identification of controllable object classes (true rigid displacement >= 1.0 px), blocking
       color classes, and click-reactive vs non-reactive object classes.
     - Online symbolic transition model `f_hat(s, a) -> (will_change, move_vec, change_kind)` predicting true
       non-HUD board changes, displacements, wall collisions, and click reactivity BEFORE each step.
     - Surprise-driven & unverified-contact active experimentation with confident no-op pre-pruning.
     - Cross-level / cross-reset world-model memory retaining learned rules across level transitions.
"""

from __future__ import annotations

import collections
import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# Canonical action tuple: (action_id, x_or_none, y_or_none)
ActionKey = tuple[int, int | None, int | None]


# ==============================================================================
# 1. Generic Perception: Background Estimation, Automatic HUD Mask & Objects
# ==============================================================================


@dataclass(frozen=True)
class SceneObject:
    obj_id: int
    color: int
    area: int
    y0: int
    x0: int
    y1: int
    x1: int
    cy: float
    cx: float
    center_pixel: tuple[int, int]  # Guaranteed pixel belonging to this component (y, x)
    extra_pixels: tuple[tuple[int, int], ...]

    @property
    def height(self) -> int:
        return self.y1 - self.y0 + 1

    @property
    def width(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def area_bucket(self) -> int:
        if self.area <= 2:
            return 0
        if self.area <= 8:
            return 1
        if self.area <= 24:
            return 2
        if self.area <= 80:
            return 3
        if self.area <= 240:
            return 4
        return 5

    @property
    def aspect_bucket(self) -> int:
        h = max(1, self.height)
        w = max(1, self.width)
        ratio = w / h
        if ratio < 0.6:
            return 0
        if ratio > 1.65:
            return 2
        return 1

    @property
    def obj_class(self) -> tuple[int, int, int]:
        """100% generic object class signature: (color, area_bucket, aspect_bucket)."""
        return (self.color, self.area_bucket, self.aspect_bucket)


@dataclass
class SceneState:
    state_hash: str
    bg_color: int
    objects: list[SceneObject]
    color_counts: dict[int, int]
    pixel_to_obj_idx: dict[tuple[int, int], int]


class OnlineHudBarDetector:
    """100% game-agnostic detector for 1D monotonic step/energy/timer bars (ZERO hardcoded coords or colors)."""

    def __init__(self, shape: tuple[int, int] = (64, 64)) -> None:
        self.h, self.w = int(shape[0]), int(shape[1])
        self.mask = np.zeros((self.h, self.w), dtype=bool)
        self.row_tiny_hits: collections.Counter[int] = collections.Counter()
        self.col_tiny_hits: collections.Counter[int] = collections.Counter()
        self.bar_regions_detected: int = 0

    def observe_raw_diff(self, prev_grid: np.ndarray, next_grid: np.ndarray, prev_scene: SceneState) -> bool:
        """Detect thin 1D monotonic outermost-border timer/step bars ONLY (<= 2 px from edge; capped <= 128 px)."""
        if self.mask_pixel_count() >= 128:
            return False
        diff_mask = prev_grid != next_grid
        n_diff = int(np.sum(diff_mask))
        if n_diff == 0:
            return False

        # Case A: Tiny isolated change (1-2 pixels) strictly on outermost 2-px border
        if 1 <= n_diff <= 2:
            ys, xs = np.where(diff_mask)
            y_lo, y_hi = int(ys.min()), int(ys.max())
            x_lo, x_hi = int(xs.min()), int(xs.max())
            if (y_hi - y_lo) <= 1 and (y_lo <= 1 or y_hi >= self.h - 2):
                for yv in set(int(v) for v in ys):
                    self.row_tiny_hits[yv] += 1
                    if self.row_tiny_hits[yv] >= 2 and not np.all(self.mask[yv, :]):
                        self._mask_thin_strip_at(prev_grid, next_grid, ys, xs, horizontal=True)
                        return True
            if (x_hi - x_lo) <= 1 and (x_lo <= 1 or x_hi >= self.w - 2):
                for xv in set(int(v) for v in xs):
                    self.col_tiny_hits[xv] += 1
                    if self.col_tiny_hits[xv] >= 2 and not np.all(self.mask[:, xv]):
                        self._mask_thin_strip_at(prev_grid, next_grid, ys, xs, horizontal=False)
                        return True

        # Case B: Even on large-change steps, check if a thin outermost-border 1D bar shrunk by 1-2 px
        for o in prev_scene.objects:
            if o.area >= 12 and (o.height <= 2 or o.width <= 2):
                sub_diff = diff_mask[o.y0 : o.y1 + 1, o.x0 : o.x1 + 1]
                nd = int(np.sum(sub_diff))
                if 1 <= nd <= 2:
                    if o.height <= 2 and (o.y1 <= 1 or o.y0 >= self.h - 2):
                        self.row_tiny_hits[o.y0] += 1
                        if self.row_tiny_hits[o.y0] >= 2 and not np.all(self.mask[o.y0 : o.y1 + 1, :]):
                            self.mask[o.y0 : o.y1 + 1, :] = True
                            self.bar_regions_detected += 1
                            return True
                    elif o.width <= 2 and (o.x1 <= 1 or o.x0 >= self.w - 2):
                        self.col_tiny_hits[o.x0] += 1
                        if self.col_tiny_hits[o.x0] >= 2 and not np.all(self.mask[:, o.x0 : o.x1 + 1]):
                            self.mask[:, o.x0 : o.x1 + 1] = True
                            self.bar_regions_detected += 1
                            return True
        return False

    def _mask_thin_strip_at(
        self,
        prev_grid: np.ndarray,
        next_grid: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
        *,
        horizontal: bool,
    ) -> None:
        if self.mask_pixel_count() >= 128:
            return
        if horizontal:
            y_lo = max(0, int(ys.min()))
            y_hi = min(self.h - 1, int(ys.max()))
            if y_lo <= 1 or y_hi >= self.h - 2:
                self.mask[y_lo : y_hi + 1, :] = True
                self.bar_regions_detected += 1
        else:
            x_lo = max(0, int(xs.min()))
            x_hi = min(self.w - 1, int(xs.max()))
            if x_lo <= 1 or x_hi >= self.w - 2:
                self.mask[:, x_lo : x_hi + 1] = True
                self.bar_regions_detected += 1

    def mask_pixel_count(self) -> int:
        return int(np.sum(self.mask))


def compute_grid_hash(grid: np.ndarray, hud_mask: np.ndarray | None = None) -> str:
    arr = np.asarray(grid, dtype=np.int32)
    if hud_mask is not None and np.any(hud_mask):
        masked = arr.copy()
        masked[hud_mask] = -1
        return hashlib.sha256(np.ascontiguousarray(masked).tobytes()).hexdigest()[:16]
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def extract_scene_state(grid: np.ndarray, hud_mask: np.ndarray | None = None) -> SceneState:
    """Fast 100% generic 4-connected component extractor on a 64x64 integer grid (ignoring auto-detected HUD mask)."""
    arr = np.asarray(grid, dtype=np.int32)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if hud_mask is not None and np.any(hud_mask):
        valid_vals = arr[~hud_mask]
        vals, cnts = np.unique(valid_vals, return_counts=True) if len(valid_vals) > 0 else np.unique(arr, return_counts=True)
    else:
        vals, cnts = np.unique(arr, return_counts=True)
    color_counts = {int(v): int(c) for v, c in zip(vals, cnts)}
    bg_color = int(vals[int(np.argmax(cnts))])
    s_hash = compute_grid_hash(arr, hud_mask)

    visited = np.zeros((h, w), dtype=np.uint8)
    if hud_mask is not None and np.any(hud_mask):
        visited[hud_mask] = 1
    objects: list[SceneObject] = []
    pix_to_obj: dict[tuple[int, int], int] = {}

    for col in sorted(color_counts.keys()):
        if col == bg_color:
            continue
        ys, xs = np.where((arr == col) & (visited == 0))
        for idx_p in range(len(ys)):
            sy = int(ys[idx_p])
            sx = int(xs[idx_p])
            if visited[sy, sx]:
                continue
            q = collections.deque([(sy, sx)])
            visited[sy, sx] = 1
            pixels: list[tuple[int, int]] = []
            y0 = y1 = sy
            x0 = x1 = sx
            sum_y = 0
            sum_x = 0
            while q:
                py, px = q.popleft()
                pixels.append((py, px))
                sum_y += py
                sum_x += px
                if py < y0:
                    y0 = py
                if py > y1:
                    y1 = py
                if px < x0:
                    x0 = px
                if px > x1:
                    x1 = px
                if py > 0 and not visited[py - 1, px] and arr[py - 1, px] == col:
                    visited[py - 1, px] = 1
                    q.append((py - 1, px))
                if py + 1 < h and not visited[py + 1, px] and arr[py + 1, px] == col:
                    visited[py + 1, px] = 1
                    q.append((py + 1, px))
                if px > 0 and not visited[py, px - 1] and arr[py, px - 1] == col:
                    visited[py, px - 1] = 1
                    q.append((py, px - 1))
                if px + 1 < w and not visited[py, px + 1] and arr[py, px + 1] == col:
                    visited[py, px + 1] = 1
                    q.append((py, px + 1))

            area = len(pixels)
            cy = sum_y / area
            cx = sum_x / area
            center_px = min(pixels, key=lambda p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2)

            extras: list[tuple[int, int]] = []
            if area >= 25 and (y1 - y0 >= 5 or x1 - x0 >= 5):
                corners = [
                    min(pixels, key=lambda p: p[0] + p[1]),
                    max(pixels, key=lambda p: p[0] + p[1]),
                    min(pixels, key=lambda p: p[0] - p[1]),
                    max(pixels, key=lambda p: p[0] - p[1]),
                ]
                for cp in corners:
                    if cp != center_px and cp not in extras:
                        if abs(cp[0] - center_px[0]) + abs(cp[1] - center_px[1]) >= 4:
                            extras.append(cp)

            oid = len(objects)
            objects.append(
                SceneObject(
                    obj_id=oid,
                    color=col,
                    area=area,
                    y0=y0,
                    x0=x0,
                    y1=y1,
                    x1=x1,
                    cy=round(cy, 2),
                    cx=round(cx, 2),
                    center_pixel=center_px,
                    extra_pixels=tuple(extras[:4]),
                )
            )
            for p in pixels:
                pix_to_obj[p] = oid

    return SceneState(
        state_hash=s_hash,
        bg_color=bg_color,
        objects=objects,
        color_counts=color_counts,
        pixel_to_obj_idx=pix_to_obj,
    )


def extract_click_candidates(
    scene: SceneState,
    grid: np.ndarray,
    *,
    max_points: int = 28,
    class_priority_fn: Any = None,
    hud_mask: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Automatically reduce 64x64 click space to <= `max_points` salient object-centric `(x, y)` coordinates."""

    def _obj_sort_key(o: SceneObject) -> tuple[float, int, int, int]:
        if 2 <= o.area <= 160:
            size_tier = 2.0
        elif o.area <= 400:
            size_tier = 1.0
        elif o.area == 1:
            size_tier = 0.8
        else:
            size_tier = 0.2
        cls_bonus = float(class_priority_fn(o.obj_class)) if class_priority_fn is not None else 0.0
        return (cls_bonus + size_tier, -o.area, -o.y0, -o.x0)

    ranked = sorted(scene.objects, key=_obj_sort_key, reverse=True)
    selected: list[tuple[int, int]] = []

    def _try_add(py: int, px: int, min_dist: int = 2) -> None:
        if len(selected) >= max_points:
            return
        if not (0 <= py < 64 and 0 <= px < 64):
            return
        if hud_mask is not None and hud_mask[py, px]:
            return
        for sx, sy in selected:
            if abs(sx - px) + abs(sy - py) <= min_dist:
                return
        selected.append((px, py))

    # Pass 1: Center interior pixels of ranked salient objects (diverse across object classes)
    seen_cls_counts: collections.Counter[tuple[int, int, int]] = collections.Counter()
    deferred: list[SceneObject] = []
    for o in ranked:
        if seen_cls_counts[o.obj_class] < 4:
            _try_add(o.center_pixel[0], o.center_pixel[1], min_dist=2)
            seen_cls_counts[o.obj_class] += 1
        else:
            deferred.append(o)
        if len(selected) >= max_points:
            break

    # Pass 2: Remaining objects of repeated classes
    if len(selected) < max_points:
        for o in deferred:
            _try_add(o.center_pixel[0], o.center_pixel[1], min_dist=2)
            if len(selected) >= max_points:
                break

    # Pass 3: Extra boundary representative pixels of larger objects
    if len(selected) < max_points:
        for o in ranked:
            for ep in o.extra_pixels:
                _try_add(ep[0], ep[1], min_dist=4)
                if len(selected) >= max_points:
                    break
            if len(selected) >= max_points:
                break

    # Pass 4: Coarse interior fallback when scene has very few objects
    if len(selected) < min(8, max_points):
        for gy in (12, 24, 36, 48):
            for gx in (12, 24, 36, 48):
                _try_add(gy, gx, min_dist=6)
                if len(selected) >= max_points:
                    break

    return selected


# ==============================================================================
# 2. Generic Scene Transition Diff & True Rigid Object Matching
# ==============================================================================


@dataclass
class TransitionDiff:
    changed_cells: int
    raw_changed_cells: int
    moved_objects: list[tuple[SceneObject, SceneObject, float, float]]
    recolored_objects: list[tuple[SceneObject, SceneObject]]
    disappeared_objects: list[SceneObject]
    appeared_objects: list[SceneObject]
    change_kind: str  # "no_change" | "move" | "recolor" | "structural_change"


def analyze_transition_diff(
    prev_grid: np.ndarray,
    next_grid: np.ndarray,
    prev_scene: SceneState,
    next_scene: SceneState,
    hud_mask: np.ndarray | None = None,
) -> TransitionDiff:
    """Match objects between consecutive frames on the non-HUD playfield (filters 0.5px timer shrinkage!)."""
    raw_diff = prev_grid != next_grid
    raw_changed = int(np.sum(raw_diff))
    if hud_mask is not None and np.any(hud_mask):
        board_changed = int(np.sum(raw_diff & (~hud_mask)))
    else:
        board_changed = raw_changed

    if board_changed == 0:
        return TransitionDiff(0, raw_changed, [], [], [], [], "no_change")

    prev_objs = prev_scene.objects
    next_objs = next_scene.objects

    next_by_exact: dict[tuple[int, int, int, int, int, int], list[int]] = collections.defaultdict(list)
    for j, no in enumerate(next_objs):
        next_by_exact[(no.color, no.area, no.y0, no.x0, no.y1, no.x1)].append(j)

    matched_prev: set[int] = set()
    matched_next: set[int] = set()
    for i, po in enumerate(prev_objs):
        k = (po.color, po.area, po.y0, po.x0, po.y1, po.x1)
        if next_by_exact.get(k):
            j = next_by_exact[k].pop()
            matched_prev.add(i)
            matched_next.add(j)

    rem_prev = [i for i in range(len(prev_objs)) if i not in matched_prev]
    rem_next = [j for j in range(len(next_objs)) if j not in matched_next]

    # Recolored objects at identical/near-identical location & area
    recolored: list[tuple[SceneObject, SceneObject]] = []
    used_p2: set[int] = set()
    used_n2: set[int] = set()
    for i in rem_prev:
        po = prev_objs[i]
        best_j = -1
        best_d = 999.0
        for j in rem_next:
            if j in used_n2:
                continue
            no = next_objs[j]
            if po.color == no.color:
                continue
            if abs(po.area - no.area) <= max(2, int(0.15 * max(po.area, no.area))):
                d = abs(po.cy - no.cy) + abs(po.cx - no.cx)
                if d <= 2.5 and d < best_d:
                    best_d = d
                    best_j = j
        if best_j >= 0:
            used_p2.add(i)
            used_n2.add(best_j)
            recolored.append((po, next_objs[best_j]))

    # Rigidly moved objects: require true translation (>= 1.0 px displacement AND NOT pure 1-2px bar shrinkage!)
    rem_prev3 = [i for i in rem_prev if i not in used_p2]
    rem_next3 = [j for j in rem_next if j not in used_n2]
    cand_pairs: list[tuple[float, int, int]] = []
    for i in rem_prev3:
        po = prev_objs[i]
        for j in rem_next3:
            no = next_objs[j]
            if po.color != no.color:
                continue
            if abs(po.area - no.area) > max(4, int(0.25 * max(po.area, no.area))):
                continue
            # Reject 1D bar shrinkage where 3 bbox sides stay identical and only 1 side shifts by 1-2 px
            same_sides = int(po.y0 == no.y0) + int(po.y1 == no.y1) + int(po.x0 == no.x0) + int(po.x1 == no.x1)
            if same_sides >= 3 and po.area != no.area:
                continue
            dist = math.hypot(no.cy - po.cy, no.cx - po.cx)
            if 0.95 <= dist <= 24.0:
                cand_pairs.append((dist, i, j))
    cand_pairs.sort(key=lambda t: t[0])

    moved: list[tuple[SceneObject, SceneObject, float, float]] = []
    used_p3: set[int] = set()
    used_n3: set[int] = set()
    for _, i, j in cand_pairs:
        if i in used_p3 or j in used_n3:
            continue
        used_p3.add(i)
        used_n3.add(j)
        po = prev_objs[i]
        no = next_objs[j]
        moved.append((po, no, round(no.cy - po.cy, 2), round(no.cx - po.cx, 2)))

    disappeared = [prev_objs[i] for i in rem_prev3 if i not in used_p3]
    appeared = [next_objs[j] for j in rem_next3 if j not in used_n3]

    if moved and not recolored and len(disappeared) <= 1 and len(appeared) <= 1:
        kind = "move"
    elif recolored and not moved:
        kind = "recolor"
    else:
        kind = "structural_change"

    return TransitionDiff(
        changed_cells=board_changed,
        raw_changed_cells=raw_changed,
        moved_objects=moved,
        recolored_objects=recolored,
        disappeared_objects=disappeared,
        appeared_objects=appeared,
        change_kind=kind,
    )


# ==============================================================================
# 3. Arm R0: Random + Non-Repeating Action Baseline (Lower Bound)
# ==============================================================================


class RandomNonDupAgent:
    """Arm R0: 100% game-agnostic random baseline with per-state action deduplication."""

    arm_name: str = "Arm R0 (Random+NonDup)"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(int(seed))
        self.tried_per_state: dict[str, set[ActionKey]] = collections.defaultdict(set)
        self.grid_coords: list[tuple[int, int]] = [(gx, gy) for gy in range(4, 64, 8) for gx in range(4, 64, 8)]

    def get_hud_mask(self) -> np.ndarray | None:
        return None

    def on_new_level(self, level_idx: int) -> None:
        self.tried_per_state.clear()

    def on_reset(self) -> None:
        pass

    def select_action(self, grid: np.ndarray, available_actions: Sequence[int], scene: SceneState) -> tuple[ActionKey | None, bool]:
        avail = [int(a) for a in available_actions] if available_actions else [1, 2, 3, 4]
        candidates: list[ActionKey] = []
        for a in avail:
            if a == 6:
                for gx, gy in self.grid_coords:
                    candidates.append((6, gx, gy))
            else:
                candidates.append((a, None, None))
        tried = self.tried_per_state[scene.state_hash]
        untried = [c for c in candidates if c not in tried]
        pool = untried if untried else candidates
        chosen = self.rng.choice(pool)
        tried.add(chosen)
        return chosen, False

    def observe_transition(
        self,
        prev_grid: np.ndarray,
        prev_scene: SceneState,
        action: ActionKey,
        next_grid: np.ndarray,
        next_scene: SceneState,
        diff: TransitionDiff,
        level_increased: bool,
        game_over: bool,
    ) -> None:
        pass

    def get_diagnostics(self) -> dict[str, Any]:
        return {"agent_kind": "random_nondup", "hud_mask_pixels": 0}


# ==============================================================================
# 4. Arm W1: Object-Centric State Graph Active Frontier Explorer (with Auto-HUD Mask)
# ==============================================================================


class ObjectGraphFrontierAgent:
    """Arm W1: Generic object extraction + auto-HUD mask + click reduction + state-hash graph frontier BFS."""

    arm_name: str = "Arm W1 (ObjectGraph)"

    def __init__(self, seed: int = 0, max_click_points: int = 24) -> None:
        self.rng = random.Random(int(seed))
        self.max_click_points = int(max_click_points)
        self.hud_detector = OnlineHudBarDetector((64, 64))
        self._init_level_graph()

    def get_hud_mask(self) -> np.ndarray | None:
        return self.hud_detector.mask if self.hud_detector.mask_pixel_count() > 0 else None

    def _init_level_graph(self) -> None:
        self.start_hash: str | None = None
        self.start_grid: np.ndarray | None = None
        self.actions_by_state: dict[str, list[ActionKey]] = {}
        self.tried_actions: dict[str, set[ActionKey]] = collections.defaultdict(set)
        self.noop_actions: dict[str, set[ActionKey]] = collections.defaultdict(set)
        self.edges: dict[str, dict[ActionKey, str]] = collections.defaultdict(dict)
        self.depth: dict[str, int] = {}
        self.state_meta: dict[str, dict[str, float]] = {}
        self.planned_path: collections.deque[ActionKey] = collections.deque()
        self.expected_next_hash: str | None = None
        self.visit_counts: dict[str, int] = collections.defaultdict(int)
        self.level_resets_triggered: int = 0
        self.last_successful_action: ActionKey | None = None
        self.steps_in_level: int = 0

    def on_new_level(self, level_idx: int) -> None:
        self._init_level_graph()

    def on_reset(self) -> None:
        self.planned_path.clear()
        self.expected_next_hash = None
        self.last_successful_action = None

    def _build_actions_for_state(self, grid: np.ndarray, available_actions: Sequence[int], scene: SceneState) -> list[ActionKey]:
        avail = [int(a) for a in available_actions] if available_actions else [1, 2, 3, 4]
        acts: list[ActionKey] = []
        for a in avail:
            if a not in (6, 7):
                acts.append((a, None, None))
        if 6 in avail:
            pts = extract_click_candidates(
                scene,
                grid,
                max_points=self.max_click_points,
                hud_mask=self.get_hud_mask(),
            )
            for px, py in pts:
                acts.append((6, px, py))
        if 7 in avail:
            acts.append((7, None, None))
        return acts

    def _ensure_state_registered(self, grid: np.ndarray, available_actions: Sequence[int], scene: SceneState) -> None:
        sh = scene.state_hash
        if self.start_hash is None:
            self.start_hash = sh
            self.start_grid = grid.copy()
            self.depth[sh] = 0
        if sh not in self.actions_by_state:
            self.actions_by_state[sh] = self._build_actions_for_state(grid, available_actions, scene)
            diff_from_start = 0.0
            if self.start_grid is not None:
                hm = self.get_hud_mask()
                if hm is not None:
                    diff_from_start = float(np.sum((grid != self.start_grid) & (~hm)))
                else:
                    diff_from_start = float(np.sum(grid != self.start_grid))
            self.state_meta[sh] = {
                "n_objects": float(len(scene.objects)),
                "last_change": 0.0,
                "diff_from_start": diff_from_start,
                "surprise": 0.0,
                "contact_bonus": 0.0,
                "obj_delta": 0.0,
            }
        self.visit_counts[sh] += 1

    def _untried_actions(self, sh: str) -> list[ActionKey]:
        tried = self.tried_actions[sh]
        noops = self.noop_actions[sh]
        return [a for a in self.actions_by_state.get(sh, []) if a not in tried and a not in noops]

    def _score_local_action(self, scene: SceneState, grid: np.ndarray, action: ActionKey) -> float:
        a_id = action[0]
        if a_id == 7:
            return -1.5
        if a_id != 6:
            # Mild momentum bonus for continuing a discrete direction or trying fresh discrete actions first
            bonus = 0.25 if (self.last_successful_action is not None and action == self.last_successful_action) else 0.0
            return 0.6 + bonus
        return 0.2

    def _score_frontier_state(self, sh: str, dist_from_cur: int) -> float:
        untried = self._untried_actions(sh)
        if not untried:
            return -1e9
        meta = self.state_meta.get(sh, {})
        d0 = self.depth.get(sh, 10)
        start_nov = min(4.5, math.log1p(max(0.0, meta.get("diff_from_start", 0.0))) * 0.65)
        change_b = min(3.0, math.log1p(max(0.0, meta.get("last_change", 0.0))) * 0.45)
        obj_b = min(2.5, abs(meta.get("obj_delta", 0.0)) * 0.8)
        unexplored_frac = len(untried) / max(1, len(self.actions_by_state.get(sh, [1])))
        return 2.0 * unexplored_frac + start_nov + change_b + obj_b - 0.55 * dist_from_cur - 0.04 * d0

    def _bfs_shortest_paths(self, src: str) -> tuple[dict[str, int], dict[str, tuple[str, ActionKey]]]:
        dist: dict[str, int] = {src: 0}
        parent: dict[str, tuple[str, ActionKey]] = {}
        q = collections.deque([src])
        while q:
            u = q.popleft()
            du = dist[u]
            for act, v in self.edges.get(u, {}).items():
                if v not in dist:
                    dist[v] = du + 1
                    parent[v] = (u, act)
                    q.append(v)
        return dist, parent

    def _reconstruct_path(self, src: str, dst: str, parent: dict[str, tuple[str, ActionKey]]) -> list[ActionKey]:
        path: list[ActionKey] = []
        cur = dst
        while cur != src:
            prev, act = parent[cur]
            path.append(act)
            cur = prev
        path.reverse()
        return path

    def select_action(self, grid: np.ndarray, available_actions: Sequence[int], scene: SceneState) -> tuple[ActionKey | None, bool]:
        self._ensure_state_registered(grid, available_actions, scene)
        sh = scene.state_hash

        if self.planned_path:
            if self.expected_next_hash is None or self.expected_next_hash == sh:
                nxt_act = self.planned_path.popleft()
                self.expected_next_hash = self.edges.get(sh, {}).get(nxt_act)
                return nxt_act, False
            self.planned_path.clear()
            self.expected_next_hash = None

        local_untried = self._untried_actions(sh)
        if local_untried:
            best_local = max(local_untried, key=lambda a: (self._score_local_action(scene, grid, a), self.rng.random() * 1e-4))
            if self._score_local_action(scene, grid, best_local) > -1.0:
                return best_local, False

        dist_map, parent_map = self._bfs_shortest_paths(sh)
        best_target: str | None = None
        best_score = -1e18
        for cand_s, d_cur in dist_map.items():
            if cand_s == sh and not local_untried:
                continue
            if not self._untried_actions(cand_s):
                continue
            sc = self._score_frontier_state(cand_s, d_cur)
            if sc > best_score:
                best_score = sc
                best_target = cand_s

        if best_target is not None:
            if best_target == sh and local_untried:
                return max(local_untried, key=lambda a: self._score_local_action(scene, grid, a)), False
            path = self._reconstruct_path(sh, best_target, parent_map)
            if path:
                self.planned_path = collections.deque(path)
                nxt_act = self.planned_path.popleft()
                self.expected_next_hash = self.edges.get(sh, {}).get(nxt_act)
                return nxt_act, False

        if local_untried:
            return local_untried[0], False

        if self.start_hash is not None and self.start_hash != sh and len(dist_map) <= 1:
            d_start, _ = self._bfs_shortest_paths(self.start_hash)
            if any(bool(self._untried_actions(s)) for s in d_start) and self.level_resets_triggered < 6:
                self.level_resets_triggered += 1
                self.planned_path.clear()
                self.expected_next_hash = None
                return None, True

        non_noops = [a for a in self.actions_by_state.get(sh, []) if a not in self.noop_actions[sh]]
        if non_noops:
            return self.rng.choice(non_noops), False
        all_a = self.actions_by_state.get(sh, [(1, None, None)])
        return self.rng.choice(all_a), False

    def observe_transition(
        self,
        prev_grid: np.ndarray,
        prev_scene: SceneState,
        action: ActionKey,
        next_grid: np.ndarray,
        next_scene: SceneState,
        diff: TransitionDiff,
        level_increased: bool,
        game_over: bool,
    ) -> None:
        self.steps_in_level += 1
        # Update automatic HUD detector on raw pixel diffs
        hud_expanded = self.hud_detector.observe_raw_diff(prev_grid, next_grid, prev_scene)
        if hud_expanded:
            # Re-anchor state graph cleanly when a timer bar strip is newly discovered (early in game)
            if len(self.actions_by_state) <= 15:
                self._init_level_graph()
                return

        if level_increased:
            return
        ps = prev_scene.state_hash
        ns = next_scene.state_hash
        self.tried_actions[ps].add(action)
        if diff.changed_cells == 0 or ns == ps:
            self.noop_actions[ps].add(action)
            self.last_successful_action = None
            return
        if game_over:
            self.noop_actions[ps].add(action)
            self.last_successful_action = None
            return

        self.last_successful_action = action
        self.edges[ps][action] = ns
        prev_d = self.depth.get(ps, 0)
        if ns not in self.depth or prev_d + 1 < self.depth[ns]:
            self.depth[ns] = prev_d + 1

        obj_delta = float(len(next_scene.objects) - len(prev_scene.objects))
        if ns not in self.state_meta:
            diff_start = 0.0
            if self.start_grid is not None:
                hm = self.get_hud_mask()
                diff_start = float(np.sum((next_grid != self.start_grid) & (~hm))) if hm is not None else float(np.sum(next_grid != self.start_grid))
            self.state_meta[ns] = {
                "n_objects": float(len(next_scene.objects)),
                "last_change": float(diff.changed_cells),
                "diff_from_start": diff_start,
                "surprise": 0.0,
                "contact_bonus": 0.0,
                "obj_delta": obj_delta,
            }
        else:
            self.state_meta[ns]["last_change"] = max(self.state_meta[ns].get("last_change", 0.0), float(diff.changed_cells))
            if abs(obj_delta) > abs(self.state_meta[ns].get("obj_delta", 0.0)):
                self.state_meta[ns]["obj_delta"] = obj_delta

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "agent_kind": "object_graph_frontier",
            "hud_mask_pixels": self.hud_detector.mask_pixel_count(),
            "hud_bar_regions_detected": self.hud_detector.bar_regions_detected,
            "graph_nodes_last_level": len(self.actions_by_state),
            "graph_edges_last_level": sum(len(v) for v in self.edges.values()),
            "level_resets_triggered": self.level_resets_triggered,
        }


# ==============================================================================
# 5. Arm W2: Online Symbolic World Model + Surprise Active Probing + Cross-Level Memory
# ==============================================================================


class SymbolicWorldModelAgent(ObjectGraphFrontierAgent):
    """Arm W2: Online symbolic world model induction, surprise-driven active experimentation & cross-level memory."""

    arm_name: str = "Arm W2 (SymbolicWorldModel)"

    def __init__(self, seed: int = 0, max_click_points: int = 28) -> None:
        super().__init__(seed=seed, max_click_points=max_click_points)
        self.action_move_obs: dict[int, list[tuple[int, float, float]]] = collections.defaultdict(list)
        self.action_change_stats: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
        self.controllable_color_votes: dict[int, int] = collections.defaultdict(int)
        self.blocking_color_votes: dict[int, int] = collections.defaultdict(int)
        self.passable_color_votes: dict[int, int] = collections.defaultdict(int)
        self.click_class_stats: dict[tuple[int, int, int], list[int]] = collections.defaultdict(lambda: [0, 0])
        self.click_class_kinds: dict[tuple[int, int, int], collections.Counter[str]] = collections.defaultdict(collections.Counter)
        self.verified_contacts: set[tuple[int, int]] = set()
        self.reverse_action_votes: dict[int, int] = collections.defaultdict(int)

        self.current_level_idx: int = 0
        self.pred_total: int = 0
        self.pred_change_correct: int = 0
        self.pred_kind_correct: int = 0
        self.pred_move_total: int = 0
        self.pred_move_correct: int = 0
        self.pred_level2plus_total: int = 0
        self.pred_level2plus_change_correct: int = 0
        self.surprise_events_count: int = 0
        self.predicted_noop_deprioritized_count: int = 0
        self.levels_carried_over: int = 0
        self._last_prediction: dict[str, Any] | None = None
        self._recent_state_pair_prev: str | None = None
        self.level_lethal_clicks: collections.Counter[tuple[int, int]] = collections.Counter()
        self.recent_action_ids: collections.deque[int] = collections.deque(maxlen=8)

    def on_new_level(self, level_idx: int) -> None:
        if level_idx > self.current_level_idx:
            self.levels_carried_over += 1
        self.current_level_idx = int(level_idx)
        self._init_level_graph()
        self._last_prediction = None
        self._recent_state_pair_prev = None
        self.level_lethal_clicks.clear()
        self.recent_action_ids.clear()

    def _infer_primary_controllable_color(self) -> int | None:
        if not self.controllable_color_votes:
            return None
        best_c, cnt = max(self.controllable_color_votes.items(), key=lambda kv: kv[1])
        return best_c if cnt >= 2 else None

    def _infer_action_vector(self, a_id: int) -> tuple[float, float] | None:
        obs = self.action_move_obs.get(a_id) or []
        if not obs:
            return None
        ctrl_c = self._infer_primary_controllable_color()
        filtered = [t for t in obs if ctrl_c is None or t[0] == ctrl_c]
        if not filtered:
            filtered = obs
        vec_counts: collections.Counter[tuple[float, float]] = collections.Counter()
        for _, dy, dx in filtered[-20:]:
            vec_counts[(round(dy * 2.0) / 2.0, round(dx * 2.0) / 2.0)] += 1
        best_v, cnt = vec_counts.most_common(1)[0]
        return best_v if cnt >= 1 else None

    def _is_blocking_color(self, color: int) -> bool:
        b = self.blocking_color_votes.get(color, 0)
        p = self.passable_color_votes.get(color, 0)
        return b >= 2 and b > p * 2

    def _find_controllable_object(self, scene: SceneState) -> SceneObject | None:
        ctrl_c = self._infer_primary_controllable_color()
        if ctrl_c is None:
            return None
        cands = [o for o in scene.objects if o.color == ctrl_c]
        return min(cands, key=lambda o: o.area) if cands else None

    def _predict_transition(self, grid: np.ndarray, scene: SceneState, action: ActionKey) -> dict[str, Any]:
        a_id, ax, ay = action
        if a_id == 6 and ax is not None and ay is not None:
            oid = scene.pixel_to_obj_idx.get((ay, ax))
            if oid is not None and 0 <= oid < len(scene.objects):
                cls = scene.objects[oid].obj_class
                ch, tot = self.click_class_stats[cls]
                if tot >= 1:
                    prob_ch = ch / tot
                    will_ch = prob_ch >= 0.40
                    top_kind = self.click_class_kinds[cls].most_common(1)[0][0] if self.click_class_kinds[cls] else ("recolor" if will_ch else "no_change")
                    return {
                        "confident": tot >= 2 and (prob_ch <= 0.15 or prob_ch >= 0.80),
                        "pred_will_change": will_ch,
                        "pred_prob_change": round(prob_ch, 3),
                        "pred_move_vec": None,
                        "pred_kind": top_kind if will_ch else "no_change",
                        "target_class": cls,
                    }
            # Also check overall click action 6 effectiveness if many clicks across classes did nothing
            ch6, tot6 = self.action_change_stats[6]
            if tot6 >= 5 and ch6 == 0:
                return {
                    "confident": True,
                    "pred_will_change": False,
                    "pred_prob_change": 0.05,
                    "pred_move_vec": None,
                    "pred_kind": "no_change",
                    "target_class": None,
                }
            return {
                "confident": False,
                "pred_will_change": True,
                "pred_prob_change": 0.5,
                "pred_move_vec": None,
                "pred_kind": "recolor",
                "target_class": None,
            }

        vec = self._infer_action_vector(a_id)
        ctrl_obj = self._find_controllable_object(scene)
        if vec is not None and ctrl_obj is not None:
            dy, dx = vec
            ny = int(round(ctrl_obj.cy + dy))
            nx = int(round(ctrl_obj.cx + dx))
            if not (0 <= ny < 64 and 0 <= nx < 64):
                return {
                    "confident": True,
                    "pred_will_change": False,
                    "pred_prob_change": 0.05,
                    "pred_move_vec": (0.0, 0.0),
                    "pred_kind": "no_change",
                    "target_color_ahead": None,
                }
            ahead_col = int(grid[ny, nx])
            if ahead_col != scene.bg_color and ahead_col != ctrl_obj.color and self._is_blocking_color(ahead_col):
                return {
                    "confident": True,
                    "pred_will_change": False,
                    "pred_prob_change": 0.10,
                    "pred_move_vec": (0.0, 0.0),
                    "pred_kind": "no_change",
                    "target_color_ahead": ahead_col,
                }
            return {
                "confident": len(self.action_move_obs[a_id]) >= 2,
                "pred_will_change": True,
                "pred_prob_change": 0.85,
                "pred_move_vec": vec,
                "pred_kind": "move",
                "target_color_ahead": ahead_col if (ahead_col != scene.bg_color and ahead_col != ctrl_obj.color) else None,
            }

        ch, tot = self.action_change_stats[a_id]
        if tot >= 1:
            prob_ch = ch / tot
            return {
                "confident": tot >= 3 and (prob_ch <= 0.10 or prob_ch >= 0.85),
                "pred_will_change": prob_ch >= 0.40,
                "pred_prob_change": round(prob_ch, 3),
                "pred_move_vec": vec,
                "pred_kind": "move" if (vec is not None and prob_ch >= 0.40) else ("structural_change" if prob_ch >= 0.40 else "no_change"),
                "target_color_ahead": None,
            }
        return {
            "confident": False,
            "pred_will_change": True,
            "pred_prob_change": 0.5,
            "pred_move_vec": None,
            "pred_kind": "move",
            "target_color_ahead": None,
        }

    def _click_class_priority(self, cls: tuple[int, int, int]) -> float:
        ch, tot = self.click_class_stats[cls]
        if tot == 0:
            return 1.2
        rate = ch / tot
        if rate >= 0.45:
            return 2.8 + rate
        if tot >= 2 and rate <= 0.15:
            return -3.0
        return 0.2

    def _is_globally_pruned_action(self, action: ActionKey) -> bool:
        """Causal pruning of actions confirmed dead or undo-only by the online symbolic world model."""
        a_id, _, _ = action
        if a_id == 7 or self.reverse_action_votes.get(a_id, 0) >= 3:
            return True
        ch, tot = self.action_change_stats[a_id]
        if a_id == 6:
            return tot >= 6 and ch == 0
        return tot >= 4 and ch == 0

    def _untried_actions(self, sh: str) -> list[ActionKey]:
        raw = super()._untried_actions(sh)
        if not raw:
            return []
        kept: list[ActionKey] = []
        for a in raw:
            if self._is_globally_pruned_action(a):
                self.predicted_noop_deprioritized_count += 1
                continue
            kept.append(a)
        return kept

    def _build_actions_for_state(self, grid: np.ndarray, available_actions: Sequence[int], scene: SceneState) -> list[ActionKey]:
        avail = [int(a) for a in available_actions] if available_actions else [1, 2, 3, 4]
        acts: list[ActionKey] = []
        for a in avail:
            if a not in (6, 7):
                ch, tot = self.action_change_stats[a]
                if not (tot >= 4 and ch == 0):
                    acts.append((a, None, None))
        if 6 in avail:
            ch6, tot6 = self.action_change_stats[6]
            if not (tot6 >= 6 and ch6 == 0):
                pts = extract_click_candidates(
                    scene,
                    grid,
                    max_points=self.max_click_points,
                    class_priority_fn=self._click_class_priority,
                    hud_mask=self.get_hud_mask(),
                )
                for px, py in pts:
                    oid = scene.pixel_to_obj_idx.get((py, px))
                    if oid is not None and 0 <= oid < len(scene.objects):
                        cls = scene.objects[oid].obj_class
                        c_ch, c_tot = self.click_class_stats[cls]
                        if c_tot >= 3 and c_ch == 0:
                            self.predicted_noop_deprioritized_count += 1
                            continue
                    acts.append((6, px, py))
        if not acts:
            return super()._build_actions_for_state(grid, available_actions, scene)
        return acts

    def _score_local_action(self, scene: SceneState, grid: np.ndarray, action: ActionKey) -> float:
        a_id, ax, ay = action
        pred = self._predict_transition(grid, scene, action)

        if pred["confident"] and not pred["pred_will_change"]:
            self.predicted_noop_deprioritized_count += 1
            return -3.5

        if a_id == 7 or self.reverse_action_votes.get(a_id, 0) >= 3:
            return -2.5

        score = 0.8 * float(pred["pred_prob_change"])

        # Active experimentation #1: unverified inter-object contact ahead or approaching unverified objects
        ahead_col = pred.get("target_color_ahead")
        ctrl_c = self._infer_primary_controllable_color()
        if ahead_col is not None and ctrl_c is not None and (ctrl_c, ahead_col) not in self.verified_contacts:
            score += 3.0

        vec = pred.get("pred_move_vec")
        if a_id != 6 and vec is not None and ctrl_c is not None:
            ctrl_obj = self._find_controllable_object(scene)
            if ctrl_obj is not None:
                dy, dx = vec
                ny, nx = ctrl_obj.cy + dy, ctrl_obj.cx + dx
                # Targets: objects of unverified contact color (or salient small/medium non-bg objects)
                unv_objs = [
                    o
                    for o in scene.objects
                    if o.color != ctrl_c
                    and o.area >= 4
                    and (ctrl_c, o.color) not in self.verified_contacts
                    and not self._is_blocking_color(o.color)
                ]
                targets = unv_objs
                if not targets:
                    targets = [
                        o
                        for o in scene.objects
                        if o.color != ctrl_c
                        and 4 <= o.area <= 180
                        and not self._is_blocking_color(o.color)
                    ]
                if targets:
                    cur_d = min(abs(o.cy - ctrl_obj.cy) + abs(o.cx - ctrl_obj.cx) for o in targets)
                    nxt_d = min(abs(o.cy - ny) + abs(o.cx - nx) for o in targets)
                    if nxt_d < cur_d - 0.2:
                        score += 1.3 if unv_objs else 0.55

        # Active experimentation #2: reactive click classes vs unverified click classes + lethal click avoidance
        if a_id == 6 and ax is not None and ay is not None:
            lethal_hits = self.level_lethal_clicks.get((ax, ay), 0)
            if lethal_hits > 0:
                score -= 3.5 * min(3, lethal_hits)
            oid = scene.pixel_to_obj_idx.get((ay, ax))
            if oid is not None and 0 <= oid < len(scene.objects):
                cls = scene.objects[oid].obj_class
                ch, tot = self.click_class_stats[cls]
                if tot == 0:
                    score += 1.1
                elif ch / tot >= 0.45:
                    score += 2.1
                elif tot >= 2 and ch == 0:
                    score -= 3.5

        # Rapid physics probing + action-modality diversity balance (mix movement & click when both work)
        if a_id != 6:
            ch_a, tot_a = self.action_change_stats[a_id]
            if tot_a < 2:
                score += 1.8
            elif self.last_successful_action == action:
                score += 0.35
            if len(self.recent_action_ids) >= 4 and all(r == 6 for r in list(self.recent_action_ids)[-4:]) and ch_a > 0:
                score += 1.8
        else:
            if len(self.recent_action_ids) >= 6 and all(r != 6 for r in list(self.recent_action_ids)[-6:]):
                score += 0.7

        return score

    def _score_frontier_state(self, sh: str, dist_from_cur: int) -> float:
        base_sc = super()._score_frontier_state(sh, dist_from_cur)
        if base_sc < -1e8:
            return base_sc
        meta = self.state_meta.get(sh, {})
        surprise_b = min(3.5, float(meta.get("surprise", 0.0)) * 1.4)
        contact_b = min(2.5, float(meta.get("contact_bonus", 0.0)))
        return base_sc + surprise_b + contact_b

    def select_action(self, grid: np.ndarray, available_actions: Sequence[int], scene: SceneState) -> tuple[ActionKey | None, bool]:
        act, req_reset = super().select_action(grid, available_actions, scene)
        if act is not None and not req_reset:
            self._last_prediction = self._predict_transition(grid, scene, act)
        else:
            self._last_prediction = None
        return act, req_reset

    def observe_transition(
        self,
        prev_grid: np.ndarray,
        prev_scene: SceneState,
        action: ActionKey,
        next_grid: np.ndarray,
        next_scene: SceneState,
        diff: TransitionDiff,
        level_increased: bool,
        game_over: bool,
    ) -> None:
        a_id, ax, ay = action
        actual_changed = (diff.changed_cells > 0) or level_increased
        pred = self._last_prediction or self._predict_transition(prev_grid, prev_scene, action)

        self.pred_total += 1
        ch_ok = bool(pred["pred_will_change"]) == bool(actual_changed)
        if ch_ok:
            self.pred_change_correct += 1
        if self.current_level_idx >= 1:
            self.pred_level2plus_total += 1
            if ch_ok:
                self.pred_level2plus_change_correct += 1
        if str(pred.get("pred_kind")) == diff.change_kind:
            self.pred_kind_correct += 1

        surprise = 0.0
        if not ch_ok:
            surprise += 1.5
        if pred.get("pred_move_vec") is not None and actual_changed:
            pdy, pdx = pred["pred_move_vec"]
            self.pred_move_total += 1
            if diff.moved_objects:
                matched_vec = any(abs(dy - pdy) <= 1.5 and abs(dx - pdx) <= 1.5 for _, _, dy, dx in diff.moved_objects)
                if matched_vec:
                    self.pred_move_correct += 1
                else:
                    surprise += 1.8
            else:
                surprise += 1.5
        if diff.recolored_objects or len(diff.disappeared_objects) > 0 or len(diff.appeared_objects) > 0:
            if pred.get("pred_kind") == "move":
                surprise += 1.6
        if surprise >= 1.2:
            self.surprise_events_count += 1

        # Update Online Symbolic World Model strictly on true non-HUD board changes
        self.recent_action_ids.append(a_id)
        if game_over and a_id == 6 and ax is not None and ay is not None:
            self.level_lethal_clicks[(ax, ay)] += 1
        self.action_change_stats[a_id][1] += 1
        if actual_changed:
            self.action_change_stats[a_id][0] += 1

        if a_id == 6 and ax is not None and ay is not None:
            oid = prev_scene.pixel_to_obj_idx.get((ay, ax))
            if oid is not None and 0 <= oid < len(prev_scene.objects):
                cls = prev_scene.objects[oid].obj_class
                self.click_class_stats[cls][1] += 1
                if actual_changed:
                    self.click_class_stats[cls][0] += 1
                self.click_class_kinds[cls][diff.change_kind] += 1
        else:
            if self._recent_state_pair_prev is not None and next_scene.state_hash == self._recent_state_pair_prev and actual_changed:
                self.reverse_action_votes[a_id] += 1
            if diff.moved_objects:
                for po, _, dy, dx in diff.moved_objects[:3]:
                    self.action_move_obs[a_id].append((po.color, dy, dx))
                    self.controllable_color_votes[po.color] += 1
            ahead_col = pred.get("target_color_ahead")
            ctrl_c = self._infer_primary_controllable_color()
            if ahead_col is not None and ctrl_c is not None:
                self.verified_contacts.add((ctrl_c, ahead_col))
                if not actual_changed:
                    self.blocking_color_votes[ahead_col] += 1
                else:
                    self.passable_color_votes[ahead_col] += 1

        self._recent_state_pair_prev = prev_scene.state_hash

        super().observe_transition(
            prev_grid, prev_scene, action, next_grid, next_scene, diff, level_increased, game_over
        )
        if not level_increased and not game_over and actual_changed:
            ns = next_scene.state_hash
            if ns in self.state_meta:
                self.state_meta[ns]["surprise"] = max(self.state_meta[ns].get("surprise", 0.0), surprise)
                ctrl_next = self._find_controllable_object(next_scene)
                if ctrl_next is not None:
                    cb = 0.0
                    for o in next_scene.objects:
                        if o.color != ctrl_next.color and (ctrl_next.color, o.color) not in self.verified_contacts:
                            d = abs(o.cy - ctrl_next.cy) + abs(o.cx - ctrl_next.cx)
                            if d <= 12.0:
                                cb = max(cb, 2.0)
                    self.state_meta[ns]["contact_bonus"] = cb

    def get_diagnostics(self) -> dict[str, Any]:
        base = super().get_diagnostics()
        change_acc = round(100.0 * self.pred_change_correct / max(1, self.pred_total), 2)
        kind_acc = round(100.0 * self.pred_kind_correct / max(1, self.pred_total), 2)
        move_acc = round(100.0 * self.pred_move_correct / max(1, self.pred_move_total), 2) if self.pred_move_total > 0 else None
        l2_acc = (
            round(100.0 * self.pred_level2plus_change_correct / max(1, self.pred_level2plus_total), 2)
            if self.pred_level2plus_total > 0
            else None
        )
        learned_vectors = {
            str(a): list(v)
            for a in sorted(self.action_move_obs.keys())
            for v in [self._infer_action_vector(a)]
            if v is not None
        }
        reactive_classes = [
            {"class": list(cls), "changed": ch, "total": tot, "rate": round(ch / max(1, tot), 3)}
            for cls, (ch, tot) in sorted(self.click_class_stats.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
            if ch > 0
        ][:8]
        non_reactive_classes = [
            {"class": list(cls), "changed": ch, "total": tot}
            for cls, (ch, tot) in sorted(self.click_class_stats.items(), key=lambda kv: -kv[1][1])
            if ch == 0 and tot >= 2
        ][:8]
        return {
            **base,
            "agent_kind": "online_symbolic_world_model",
            "pred_total": self.pred_total,
            "pred_change_acc_pct": change_acc,
            "pred_kind_acc_pct": kind_acc,
            "pred_move_total": self.pred_move_total,
            "pred_move_acc_pct": move_acc,
            "pred_level2plus_total": self.pred_level2plus_total,
            "pred_level2plus_change_acc_pct": l2_acc,
            "surprise_events_count": self.surprise_events_count,
            "predicted_noop_deprioritized_count": self.predicted_noop_deprioritized_count,
            "levels_carried_over": self.levels_carried_over,
            "induced_rules": {
                "controllable_color": self._infer_primary_controllable_color(),
                "action_move_vectors": learned_vectors,
                "blocking_colors": sorted([c for c in self.blocking_color_votes if self._is_blocking_color(c)]),
                "verified_contact_pairs_count": len(self.verified_contacts),
                "reactive_click_classes": reactive_classes,
                "non_reactive_click_classes": non_reactive_classes,
            },
        }
