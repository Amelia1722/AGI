"""NEURO-AIF Step 6C — Practical Showcase ③: Visual Slide Layout Falsifier + Automated Playtest Game Falsifier.

Composes Step 6A (`Depth1ParticleBeliefFilter` user preference learning + MTCA sleep) and Step 6B
(structured counterexample falsification + `ToolExecutionProtocol` safe allowlist writes + zero-pickle
`safe_checkpoint.py`) strictly OUTSIDE the frozen Step 1–5B core.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from core.safe_checkpoint import load_safe_checkpoint, save_safe_checkpoint
from core.tom_preference_agent import Depth1ParticleBeliefFilter
from core.tool_execution_protocol import ToolExecutionProtocol


# ===========================================================================
# Plugin A: Deterministic Visual-Rendering Slide Layout Falsifier + ToM Loop
# ===========================================================================

# Style dimensions (3x3x3 = 27 particles matching Step 6A Depth1ParticleBeliefFilter!):
# dim 0 (theme):   0=light,   1=dark,     2=warm
# dim 1 (density): 0=minimal, 1=balanced, 2=detailed
# dim 2 (layout):  0=single,  1=two_col,  2=visual_split
THEME_PALETTES: dict[int, dict[str, tuple[int, int, int]]] = {
    0: {"bg": (248, 250, 252), "fg": (15, 23, 42), "accent": (30, 64, 175), "card": (226, 232, 240)},
    1: {"bg": (15, 23, 42), "fg": (241, 245, 249), "accent": (56, 189, 248), "card": (30, 41, 59)},
    2: {"bg": (255, 251, 235), "fg": (69, 26, 3), "accent": (180, 83, 9), "card": (254, 243, 199)},
}


@dataclass
class SlideElement:
    elem_id: str
    role: str  # "title" | "body" | "chart" | "footer"
    x: int
    y: int
    w: int
    h: int
    font_pt: int
    text: str
    fg_rgb: tuple[int, int, int]
    bg_rgb: tuple[int, int, int]


@dataclass
class SlideSpec:
    slide_id: str
    width: int
    height: int
    margin: int
    bg_rgb: tuple[int, int, int]
    style_vec: tuple[int, int, int]  # (theme, density, layout)
    elements: list[SlideElement]


@dataclass
class SlideVisualAudit:
    passed: bool
    violations: list[dict[str, Any]]
    overflow_px: int
    overlap_area: int
    min_wcag_contrast: float
    min_font_pt: int
    max_align_error: int
    rendered_pixel_overlap_px: int


def _srgb_relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Exact WCAG 2.1 relative luminance from 8-bit sRGB channels."""
    lin: list[float] = []
    for c in rgb:
        s = float(c) / 255.0
        lin.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def wcag_contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    l1 = _srgb_relative_luminance(fg)
    l2 = _srgb_relative_luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return float((hi + 0.05) / (lo + 0.05))


def render_slide_canvas(slide: SlideSpec) -> tuple[np.ndarray, int]:
    """Render SlideSpec to a real `(H, W, 3)` uint8 RGB image canvas & compute pixel-level element overlap count."""
    h, w = int(slide.height), int(slide.width)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :, 0] = int(slide.bg_rgb[0])
    canvas[:, :, 1] = int(slide.bg_rgb[1])
    canvas[:, :, 2] = int(slide.bg_rgb[2])

    occ = np.zeros((h, w), dtype=np.int16)
    for el in slide.elements:
        x0 = max(0, min(w, int(el.x)))
        y0 = max(0, min(h, int(el.y)))
        x1 = max(0, min(w, int(el.x + el.w)))
        y1 = max(0, min(h, int(el.y + el.h)))
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1, 0] = int(el.bg_rgb[0])
            canvas[y0:y1, x0:x1, 1] = int(el.bg_rgb[1])
            canvas[y0:y1, x0:x1, 2] = int(el.bg_rgb[2])
            # Draw deterministic text-line bands inside element for visual verification
            band_h = max(4, min(int(el.font_pt), (y1 - y0) // 2))
            if y0 + band_h < y1 and x0 + 8 < x1:
                canvas[y0 + 4 : min(y1, y0 + 4 + band_h), x0 + 6 : max(x0 + 7, x1 - 6)] = np.array(
                    el.fg_rgb, dtype=np.uint8
                )
            occ[y0:y1, x0:x1] += 1

    pixel_overlap = int(np.sum(occ > 1))
    return canvas, pixel_overlap


def verify_slide_spec(slide: SlideSpec) -> SlideVisualAudit:
    """Deterministic visual-rendering & WCAG 2.1 falsification oracle (zero heuristic guesswork)."""
    violations: list[dict[str, Any]] = []
    m = int(slide.margin)
    w, h = int(slide.width), int(slide.height)

    total_overflow = 0
    min_contrast = 21.0
    min_font = 999
    max_align_err = 0

    # 1. Bounds / margin overflow + WCAG contrast + font floor + text-fit
    for el in slide.elements:
        ov_l = max(0, m - el.x)
        ov_t = max(0, m - el.y)
        ov_r = max(0, (el.x + el.w) - (w - m))
        ov_b = max(0, (el.y + el.h) - (h - m))
        ov = ov_l + ov_t + ov_r + ov_b
        if ov > 0:
            total_overflow += ov
            violations.append({"kind": "overflow", "elem_id": el.elem_id, "overflow_px": ov})

        cr = wcag_contrast_ratio(el.fg_rgb, el.bg_rgb)
        min_contrast = min(min_contrast, cr)
        if cr < 4.5:
            violations.append({"kind": "low_contrast", "elem_id": el.elem_id, "contrast": round(cr, 2)})

        min_font = min(min_font, int(el.font_pt))
        if int(el.font_pt) < 14:
            violations.append({"kind": "tiny_font", "elem_id": el.elem_id, "font_pt": int(el.font_pt)})

        # Conservative text-fit capacity check (avg glyph width ~0.58 * font_pt, line height ~1.35 * font_pt)
        chars_per_line = max(1, int((el.w - 16) / max(1.0, 0.58 * el.font_pt)))
        max_lines = max(1, int((el.h - 12) / max(1.0, 1.35 * el.font_pt)))
        if len(el.text) > chars_per_line * max_lines:
            violations.append(
                {
                    "kind": "text_clip",
                    "elem_id": el.elem_id,
                    "text_len": len(el.text),
                    "capacity": chars_per_line * max_lines,
                }
            )

        # Grid alignment check against 8px rhythm
        a_err = min(el.x % 8, 8 - (el.x % 8))
        max_align_err = max(max_align_err, a_err)
        if a_err > 2:
            violations.append({"kind": "misaligned", "elem_id": el.elem_id, "align_err": a_err})

    # 2. Pairwise bounding-box overlap check + real rendered pixel overlap check
    total_overlap_area = 0
    elems = slide.elements
    for i in range(len(elems)):
        for j in range(i + 1, len(elems)):
            a, b = elems[i], elems[j]
            ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
            iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
            area = ix * iy
            if area > 0:
                total_overlap_area += area
                violations.append({"kind": "overlap", "pair": [a.elem_id, b.elem_id], "area": area})

    _, pix_overlap = render_slide_canvas(slide)
    if pix_overlap > 0 and total_overlap_area == 0:
        violations.append({"kind": "pixel_overlap", "pixels": pix_overlap})

    return SlideVisualAudit(
        passed=(len(violations) == 0),
        violations=violations,
        overflow_px=total_overflow,
        overlap_area=total_overlap_area,
        min_wcag_contrast=round(min_contrast, 2),
        min_font_pt=min_font if min_font < 999 else 0,
        max_align_error=max_align_err,
        rendered_pixel_overlap_px=pix_overlap,
    )


class CreativeProposer(Protocol):
    """Solution A: Shared proposer interface used identically by One-Shot and NEURO-AIF Falsification Loop."""

    def propose_slide(
        self,
        slide_id: str,
        target_style: tuple[int, int, int],
        rng: random.Random,
    ) -> SlideSpec: ...

    def repair_slide(
        self,
        slide: SlideSpec,
        audit: SlideVisualAudit,
        target_style: tuple[int, int, int],
    ) -> SlideSpec: ...


class DeterministicSlideProposer:
    """Reproducible creative proposer generating realistic drafts with typical one-shot LLM layout/contrast faults."""

    def propose_slide(
        self,
        slide_id: str,
        target_style: tuple[int, int, int],
        rng: random.Random,
    ) -> SlideSpec:
        theme, density, layout = target_style
        pal = THEME_PALETTES[theme]
        w, h, m = 960, 540, 32

        # Realistic one-shot draft defects (injected stochastically per task, identical for all compared methods!)
        fault_overlap = rng.random() < 0.55
        fault_overflow = rng.random() < 0.45
        fault_contrast = rng.random() < 0.50
        fault_font = rng.random() < 0.40
        fault_align = rng.random() < 0.45

        # Ensure at least one visual defect on ~80% of one-shot drafts (realistic raw LLM HTML/slide generation rate)
        if not (fault_overlap or fault_overflow or fault_contrast or fault_font) and rng.random() < 0.75:
            fault_overlap = True

        body_text = (
            "Key takeaway summary."
            if density == 0
            else (
                "Key metric trends and verified architecture gains across holdout benchmarks."
                if density == 1
                else "Detailed analysis: causal invariance, dual falsification, zero silent wrong formulations, and sleep compression."
            )
        )

        # Low-contrast defect simulates washed-out gray-on-white or dark-blue-on-dark-slate
        fg_body = (165, 175, 185) if (fault_contrast and theme != 1) else ((55, 65, 85) if fault_contrast else pal["fg"])
        font_body = 11 if fault_font else (20 if density == 0 else (18 if density == 1 else 16))
        x_shift = 3 if fault_align else 0

        title_el = SlideElement(
            elem_id="title",
            role="title",
            x=m + x_shift,
            y=m,
            w=(w - 2 * m) + (48 if fault_overflow else 0),
            h=64,
            font_pt=28,
            text=f"Executive Overview — {slide_id}",
            fg_rgb=pal["fg"],
            bg_rgb=pal["card"],
        )

        body_y = (m + 44) if fault_overlap else (m + 80)  # Overlap with title if fault_overlap!
        if layout == 0:  # single_col
            body_el = SlideElement(
                elem_id="body_main",
                role="body",
                x=m + x_shift,
                y=body_y,
                w=w - 2 * m,
                h=304,
                font_pt=font_body,
                text=body_text,
                fg_rgb=fg_body,
                bg_rgb=pal["card"],
            )
            elems = [title_el, body_el]
        elif layout == 1:  # two_col
            col_w = 432
            b1 = SlideElement(
                elem_id="body_left",
                role="body",
                x=m + x_shift,
                y=body_y,
                w=col_w + (40 if fault_overlap else 0),
                h=304,
                font_pt=font_body,
                text=body_text,
                fg_rgb=fg_body,
                bg_rgb=pal["card"],
            )
            b2 = SlideElement(
                elem_id="body_right",
                role="body",
                x=m + col_w + 32,
                y=body_y,
                w=col_w,
                h=304,
                font_pt=font_body,
                text=body_text,
                fg_rgb=pal["fg"],
                bg_rgb=pal["card"],
            )
            elems = [title_el, b1, b2]
        else:  # visual_split (text left + chart right)
            b1 = SlideElement(
                elem_id="body_left",
                role="body",
                x=m + x_shift,
                y=body_y,
                w=416,
                h=304,
                font_pt=font_body,
                text=body_text,
                fg_rgb=fg_body,
                bg_rgb=pal["card"],
            )
            chart = SlideElement(
                elem_id="chart_right",
                role="chart",
                x=m + 448 - (36 if fault_overlap else 0),
                y=body_y,
                w=448 + (40 if fault_overflow else 0),
                h=304,
                font_pt=16,
                text="Verified Metric Chart",
                fg_rgb=pal["fg"],
                bg_rgb=pal["card"],
            )
            elems = [title_el, b1, chart]

        footer_el = SlideElement(
            elem_id="footer",
            role="footer",
            x=m,
            y=h - m - 40,
            w=w - 2 * m,
            h=40,
            font_pt=12 if fault_font else 14,
            text="NEURO-AIF Verified Presentation",
            fg_rgb=pal["fg"],
            bg_rgb=pal["card"],
        )
        elems.append(footer_el)
        return SlideSpec(
            slide_id=slide_id,
            width=w,
            height=h,
            margin=m,
            bg_rgb=pal["bg"],
            style_vec=target_style,
            elements=elems,
        )

    def repair_slide(
        self,
        slide: SlideSpec,
        audit: SlideVisualAudit,
        target_style: tuple[int, int, int],
    ) -> SlideSpec:
        """Structured counterexample-driven visual repair addressing every reported audit violation."""
        theme, _, layout = target_style
        pal = THEME_PALETTES[theme]
        m, w, h = slide.margin, slide.width, slide.height

        new_elems = [SlideElement(**asdict(el)) for el in slide.elements]
        v_kinds = {v["kind"] for v in audit.violations}

        # 1. Fix alignment, font floor, WCAG contrast, and margin clamping
        for el in new_elems:
            # Snap to 8px grid
            el.x = max(m, (el.x // 8) * 8)
            el.y = max(m, (el.y // 8) * 8)
            el.w = max(64, (el.w // 8) * 8)
            el.h = max(32, (el.h // 8) * 8)
            if el.x + el.w > w - m:
                el.w = max(64, ((w - m - el.x) // 8) * 8)
            if el.y + el.h > h - m:
                el.h = max(32, ((h - m - el.y) // 8) * 8)

            if el.font_pt < 14:
                el.font_pt = 16 if el.role == "body" else 14
            if wcag_contrast_ratio(el.fg_rgb, el.bg_rgb) < 4.5:
                el.fg_rgb = pal["fg"]
                el.bg_rgb = pal["card"]

        # 2. Reflow non-overlapping vertical & horizontal regions if any overlap or text_clip detected
        if "overlap" in v_kinds or "pixel_overlap" in v_kinds or "text_clip" in v_kinds:
            title_h = 64
            footer_h = 40
            gap = 16
            body_top = m + title_h + gap
            body_h = ((h - m - footer_h - gap - body_top) // 8) * 8
            mid_elems = [el for el in new_elems if el.role not in ("title", "footer")]

            for el in new_elems:
                if el.role == "title":
                    el.x, el.y, el.w, el.h = m, m, w - 2 * m, title_h
                elif el.role == "footer":
                    el.x, el.y, el.w, el.h = m, h - m - footer_h, w - 2 * m, footer_h

            if len(mid_elems) == 1:
                mid_elems[0].x, mid_elems[0].y, mid_elems[0].w, mid_elems[0].h = m, body_top, w - 2 * m, body_h
            elif len(mid_elems) >= 2:
                n_cols = len(mid_elems)
                col_w = (((w - 2 * m) - gap * (n_cols - 1)) // n_cols // 8) * 8
                for idx, el in enumerate(mid_elems):
                    el.x = m + idx * (col_w + gap)
                    el.y = body_top
                    el.w = col_w
                    el.h = body_h

        return SlideSpec(
            slide_id=slide.slide_id,
            width=w,
            height=h,
            margin=m,
            bg_rgb=pal["bg"],
            style_vec=target_style,
            elements=new_elems,
        )


# ===========================================================================
# Plugin B: Automated Playtest & EFE Flow-Band Game Level Falsifier
# ===========================================================================


@dataclass
class GameLevelSpec:
    level_id: str
    height: int
    width: int
    start: tuple[int, int]
    goal: tuple[int, int]
    key_pos: tuple[int, int]
    door_pos: tuple[int, int]
    walls: list[tuple[int, int]]
    hazards: list[tuple[int, int]]

    def fingerprint(self) -> str:
        payload = {
            "h": self.height,
            "w": self.width,
            "s": list(self.start),
            "g": list(self.goal),
            "k": list(self.key_pos),
            "d": list(self.door_pos),
            "walls": sorted([list(p) for p in self.walls]),
            "haz": sorted([list(p) for p in self.hazards]),
        }
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


@dataclass
class PlaytestReport:
    solvable: bool
    opt_steps: int
    random_win_rate: float
    learner_win_rate: float
    learning_progress: float
    flow_band_pass: bool
    failure_reasons: list[str]


_DIRS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _bfs_shortest_path(level: GameLevelSpec) -> int:
    """Exact BFS over `(r, c, has_key)` returning minimum steps to goal or -1 if unwinnable/soft-locked."""
    walls = set(level.walls)
    hazards = set(level.hazards)
    init_key = 1 if level.start == level.key_pos else 0
    q: deque[tuple[int, int, int, int]] = deque([(level.start[0], level.start[1], init_key, 0)])
    visited: set[tuple[int, int, int]] = {(level.start[0], level.start[1], init_key)}

    while q:
        r, c, hk, dist = q.popleft()
        if (r, c) == level.goal:
            return dist
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < level.height and 0 <= nc < level.width):
                continue
            if (nr, nc) in walls or (nr, nc) in hazards:
                continue
            if (nr, nc) == level.door_pos and hk == 0:
                continue
            nk = 1 if (hk == 1 or (nr, nc) == level.key_pos) else 0
            st = (nr, nc, nk)
            if st not in visited:
                visited.add(st)
                q.append((nr, nc, nk, dist + 1))
    return -1


def _rollout_playtester(
    level: GameLevelSpec, *, mode: str, n_episodes: int = 24, max_steps: int = 45, seed: int = 0
) -> float:
    """Run automated playtest rollouts (`random` vs `efe_learner` with 1-step hazard avoidance & novelty/goal guidance)."""
    rng = random.Random(30001 + int(seed) + (17 if mode == "efe_learner" else 0))
    walls = set(level.walls)
    hazards = set(level.hazards)
    wins = 0

    for _ in range(int(n_episodes)):
        r, c = level.start
        hk = 1 if (r, c) == level.key_pos else 0
        visit_counts: dict[tuple[int, int, int], int] = {(r, c, hk): 1}

        for _ in range(int(max_steps)):
            if (r, c) == level.goal:
                wins += 1
                break
            valid_moves: list[tuple[int, int, bool]] = []
            for dr, dc in _DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < level.height and 0 <= nc < level.width):
                    continue
                if (nr, nc) in walls:
                    continue
                if (nr, nc) == level.door_pos and hk == 0:
                    continue
                valid_moves.append((nr, nc, (nr, nc) in hazards))
            if not valid_moves:
                break

            if mode == "random":
                nr, nc, is_haz = rng.choice(valid_moves)
                if is_haz:
                    break  # Random walker stepped into hazard!
            else:
                # Bounded EFE Learner: avoids hazards (safety), pursues key->goal pragmatic target + novelty!
                safe_moves = [(nr, nc) for nr, nc, is_haz in valid_moves if not is_haz]
                if not safe_moves:
                    break
                target = level.key_pos if hk == 0 else level.goal
                best_score = -1e9
                best_next = safe_moves[0]
                for nr, nc in safe_moves:
                    nk = 1 if (hk == 1 or (nr, nc) == level.key_pos) else 0
                    dist_t = abs(nr - target[0]) + abs(nc - target[1])
                    vc = visit_counts.get((nr, nc, nk), 0)
                    # Pragmatic goal progress + epistemic novelty + small tie-break noise
                    score = -0.9 * dist_t - 1.6 * vc + rng.uniform(-0.15, 0.15)
                    if score > best_score:
                        best_score = score
                        best_next = (nr, nc)
                nr, nc = best_next

            r, c = nr, nc
            if (r, c) == level.key_pos:
                hk = 1
            visit_counts[(r, c, hk)] = visit_counts.get((r, c, hk), 0) + 1
            if (r, c) == level.goal:
                wins += 1
                break

    return float(wins) / float(max(1, n_episodes))


def playtest_level_oracle(level: GameLevelSpec, *, seed: int = 0) -> PlaytestReport:
    """Automated Playtest Falsification Oracle enforcing solvability (0% soft-locks) AND EFE Flow-Band fun."""
    opt = _bfs_shortest_path(level)
    if opt < 0:
        return PlaytestReport(
            solvable=False,
            opt_steps=-1,
            random_win_rate=0.0,
            learner_win_rate=0.0,
            learning_progress=0.0,
            flow_band_pass=False,
            failure_reasons=["unwinnable_softlock"],
        )

    r_win = _rollout_playtester(level, mode="random", n_episodes=24, max_steps=max(32, opt * 2 + 6), seed=seed)
    l_win = _rollout_playtester(level, mode="efe_learner", n_episodes=24, max_steps=max(32, opt * 2 + 6), seed=seed)
    lp = l_win - r_win

    reasons: list[str] = []
    if opt < 8:
        reasons.append("too_short_trivial")
    if opt > 32:
        reasons.append("too_long_tedious")
    if r_win > 0.25:
        reasons.append("trivial_random_wins")
    if l_win < 0.70:
        reasons.append("unfair_low_learner_win")
    if lp < 0.45:
        reasons.append("low_flow_learning_progress")

    return PlaytestReport(
        solvable=True,
        opt_steps=opt,
        random_win_rate=round(r_win, 4),
        learner_win_rate=round(l_win, 4),
        learning_progress=round(lp, 4),
        flow_band_pass=(len(reasons) == 0),
        failure_reasons=reasons,
    )


class DeterministicGameLevelProposer:
    """Proposes 2D key-door-hazard levels with realistic one-shot soft-lock / trivial / hazard-choke defects."""

    def propose_level(self, level_id: str, rng: random.Random) -> GameLevelSpec:
        h, w = 7, 9
        mid_col = 4
        # Full vertical wall dividing Room 0 (cols 0..3) and Room 1 (cols 5..8)
        door_r = rng.randint(1, h - 2)
        door_pos = (door_r, mid_col)
        walls = [(r, mid_col) for r in range(h) if r != door_r]

        start = (rng.randint(0, h - 1), 0)
        goal = (rng.randint(0, h - 1), w - 1)
        key_pos = (rng.randint(0, h - 1), rng.randint(1, mid_col - 1))
        if key_pos == start:
            key_pos = ((start[0] + 3) % h, 2)

        # Inject realistic one-shot level-design bugs!
        fault_mode = rng.choice(["softlock_key_behind_door", "softlock_wall_seal", "trivial_open_room", "hazard_choke", "clean"])
        hazards: list[tuple[int, int]] = []
        if fault_mode == "softlock_key_behind_door":
            # Classic LLM level bug: puts key INSIDE the locked room!
            key_pos = (rng.randint(0, h - 1), rng.randint(mid_col + 1, w - 2))
            hazards = [(door_r, 2), (max(0, door_r - 1), mid_col + 2)]
        elif fault_mode == "softlock_wall_seal":
            # Classic LLM bug: seals the door cell with an extra wall!
            walls.append(door_pos)
            hazards = [(1, 2), (h - 2, mid_col + 2)]
        elif fault_mode == "trivial_open_room":
            # Classic LLM bug: removes divider wall & puts goal right next to start!
            walls = []
            goal = (start[0], 2)
            hazards = []
        elif fault_mode == "hazard_choke":
            # Places hazard directly on the only doorway exit!
            hazards = [(door_r, mid_col + 1), (door_r, mid_col - 1)]
        else:
            # Clean playable Flow-Band level with fair navigable hazards
            cand_haz = [
                (r, c)
                for r in range(h)
                for c in (1, 2, 3, 5, 6, 7)
                if (r, c) not in (start, goal, key_pos, door_pos, (door_r, mid_col - 1), (door_r, mid_col + 1))
            ]
            rng.shuffle(cand_haz)
            hazards = cand_haz[:7]

        return GameLevelSpec(
            level_id=level_id,
            height=h,
            width=w,
            start=start,
            goal=goal,
            key_pos=key_pos,
            door_pos=door_pos,
            walls=walls,
            hazards=hazards,
        )

    def repair_level(self, level: GameLevelSpec, report: PlaytestReport, rng: random.Random) -> GameLevelSpec:
        """Counterexample-driven playtest repair restoring solvability AND tuning hazards into the EFE Flow Band."""
        h, w = level.height, level.width
        mid_col = w // 2
        door_r = level.door_pos[0]
        door_pos = (door_r, mid_col)

        # Ensure clean room partition with an UNSEALED door cell
        walls = [(r, mid_col) for r in range(h) if r != door_r]
        start = (level.start[0], 0)
        goal = (level.goal[0], w - 1)
        # Ensure key is strictly reachable in Room 0 and far enough from start for meaningful path length (>= 8)
        key_r = (start[0] + 3) % h
        key_c = max(1, mid_col - 2)
        key_pos = (key_r, key_c)

        # Place hazards strategically off the doorway & key/start/goal cells so random walks die (>75%)
        # while a hazard-aware EFE learner navigates cleanly (>= 85%)!
        protected = {
            start,
            goal,
            key_pos,
            door_pos,
            (door_r, mid_col - 1),
            (door_r, mid_col + 1),
            (start[0], 1),
            (goal[0], w - 2),
        }
        # Reserve an explicit clean corridor from start -> key -> door -> goal (never blocked by hazards!)
        corridor: set[tuple[int, int]] = set(protected)

        def _carve(a: tuple[int, int], b: tuple[int, int]) -> None:
            r, c = a
            while c != b[1]:
                corridor.add((r, c))
                c += 1 if b[1] > c else -1
            while r != b[0]:
                corridor.add((r, c))
                r += 1 if b[0] > r else -1
            corridor.add(b)

        _carve(start, key_pos)
        _carve(key_pos, (door_r, mid_col - 1))
        _carve((door_r, mid_col + 1), goal)

        # Adjust hazard density based on playtest feedback:
        # - too easy / random wins -> add more off-corridor hazards
        # - unfair / learner fails -> reduce hazard density
        n_haz = 10
        if "trivial_random_wins" in report.failure_reasons or "low_flow_learning_progress" in report.failure_reasons:
            n_haz = 14
        elif "unfair_low_learner_win" in report.failure_reasons:
            n_haz = 7

        wall_set = set(walls)
        free_for_haz = [
            (r, c)
            for r in range(h)
            for c in range(w)
            if (r, c) not in corridor and (r, c) not in wall_set
        ]
        rng.shuffle(free_for_haz)
        hazards = free_for_haz[: min(n_haz, len(free_for_haz))]

        return GameLevelSpec(
            level_id=level.level_id,
            height=h,
            width=w,
            start=start,
            goal=goal,
            key_pos=key_pos,
            door_pos=door_pos,
            walls=walls,
            hazards=hazards,
        )


# ===========================================================================
# Unified Step 6C Showcase Agent (Step 6A ToM + Step 6B Falsification + Safe Export)
# ===========================================================================


class Step6CShowcaseAgent:
    """Combines Step 6A ToM preference belief filter + MTCA sleep with Step 6C Visual Slide & Game Playtest falsifiers."""

    def __init__(
        self,
        *,
        mode: str = "neuro_aif_step6c_full",  # "proposer_one_shot" | "falsify_no_tom" | "neuro_aif_step6c_full"
        max_repair_iters: int = 4,
    ) -> None:
        self.mode = str(mode)
        self.max_repair_iters = int(max_repair_iters)
        self.slide_proposer = DeterministicSlideProposer()
        self.game_proposer = DeterministicGameLevelProposer()
        self.executor = ToolExecutionProtocol()

        # Reuses Step 6A Depth1ParticleBeliefFilter (3x3x3 = 27 style preference particles)!
        self.tom_filter = Depth1ParticleBeliefFilter(n_features=3, n_values=3, rationality_beta=4.5, obs_eps=0.04)
        self.user_style_bank: dict[str, list[float]] = {}  # Consolidated MTCA sleep style priors per user_id
        self.raw_session_logs: list[dict[str, Any]] = []
        self.eval_frozen: bool = False

    def set_eval_frozen(self, frozen: bool) -> None:
        self.eval_frozen = bool(frozen)

    def get_long_term_state_snapshot(self) -> str:
        payload = {
            "mode": self.mode,
            "user_style_bank": {k: [round(float(x), 6) for x in v] for k, v in sorted(self.user_style_bank.items())},
            "raw_log_len": len(self.raw_session_logs),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def save_checkpoint(self, path: str | Path) -> str:
        state = {
            "mode": self.mode,
            "max_repair_iters": self.max_repair_iters,
            "user_style_bank": self.user_style_bank,
        }
        return save_safe_checkpoint(path, state, weights=None)

    def load_checkpoint(self, path: str | Path) -> str:
        state, _, digest = load_safe_checkpoint(path)
        self.mode = str(state["mode"])
        self.max_repair_iters = int(state["max_repair_iters"])
        self.user_style_bank = {str(k): [float(x) for x in v] for k, v in state.get("user_style_bank", {}).items()}
        return digest

    def learn_user_style_session1(
        self,
        user_id: str,
        true_style: tuple[int, int, int],
        rng: random.Random,
    ) -> int:
        """Session 1: Learn user's 3-dim presentation style via Step 6A ToM particle filter from 3 A/B choices (zero domain hardcoding)."""
        if self.mode != "neuro_aif_step6c_full" or self.eval_frozen:
            return 0
        self.tom_filter.reset(None)
        # Present informative A/B pairs (varying 1 style axis cleanly) and observe simulated user pick
        for d in range(3):
            v_true = int(true_style[d])
            other_vals = [v for v in range(3) if v != v_true]
            for v_alt in other_vals:
                opt_a = np.array(true_style, dtype=np.int32)
                opt_b = np.array(true_style, dtype=np.int32)
                opt_b[d] = v_alt
                pair = np.stack([opt_a, opt_b], axis=0)
                # User rationally prefers opt_a (matches true_style on dim d)
                self.tom_filter.update_from_choice(pair, chosen_idx=0)
        if not self.eval_frozen:
            self.raw_session_logs.append({"user_id": user_id, "posterior": self.tom_filter.weights.tolist()})
        return 3  # 3 A/B interactions in Session 1

    def run_style_mtca_sleep(self) -> int:
        """Consolidate Session 1 posteriors into persistent user style bank & discard raw logs."""
        if self.eval_frozen:
            raise RuntimeError("Cannot run sleep while eval_frozen=True")
        cleared = len(self.raw_session_logs)
        for entry in self.raw_session_logs:
            uid = str(entry["user_id"])
            self.user_style_bank[uid] = [float(x) for x in entry["posterior"]]
        self.raw_session_logs.clear()
        return cleared

    def infer_user_style(self, user_id: str) -> tuple[int, int, int]:
        if self.mode == "neuro_aif_step6c_full" and user_id in self.user_style_bank:
            post = np.asarray(self.user_style_bank[user_id], dtype=np.float64)
            best_idx = int(np.argmax(post))
            row = self.tom_filter.particles[best_idx]
            return (int(row[0]), int(row[1]), int(row[2]))
        # Default generic light/balanced/single style when ToM preference is unavailable
        return (0, 1, 0)

    def generate_verified_slide(
        self,
        *,
        slide_id: str,
        user_id: str,
        rng: random.Random,
    ) -> tuple[SlideSpec, SlideVisualAudit, int]:
        target_style = self.infer_user_style(user_id)
        slide = self.slide_proposer.propose_slide(slide_id, target_style, rng)
        audit = verify_slide_spec(slide)

        if self.mode == "proposer_one_shot":
            return slide, audit, 1

        iters = 1
        while not audit.passed and iters < self.max_repair_iters:
            slide = self.slide_proposer.repair_slide(slide, audit, target_style)
            audit = verify_slide_spec(slide)
            iters += 1
        return slide, audit, iters

    def generate_verified_game_level(
        self,
        *,
        level_id: str,
        rng: random.Random,
        seed: int = 0,
    ) -> tuple[GameLevelSpec, PlaytestReport, int]:
        level = self.game_proposer.propose_level(level_id, rng)
        rep = playtest_level_oracle(level, seed=seed)

        if self.mode == "proposer_one_shot":
            return level, rep, 1

        iters = 1
        while not rep.flow_band_pass and iters < self.max_repair_iters:
            level = self.game_proposer.repair_level(level, rep, rng)
            rep = playtest_level_oracle(level, seed=seed + iters * 13)
            iters += 1
        return level, rep, iters

    def export_slide_svg_safe(self, slide: SlideSpec, out_path: Path) -> tuple[bool, str]:
        """Export visual slide SVG strictly via Step 6B ToolExecutionProtocol allowlist write guard."""
        bg_hex = "#{:02x}{:02x}{:02x}".format(*slide.bg_rgb)
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{slide.width}" height="{slide.height}" viewBox="0 0 {slide.width} {slide.height}">',
            f'<rect x="0" y="0" width="{slide.width}" height="{slide.height}" fill="{bg_hex}"/>',
        ]
        for el in slide.elements:
            c_bg = "#{:02x}{:02x}{:02x}".format(*el.bg_rgb)
            c_fg = "#{:02x}{:02x}{:02x}".format(*el.fg_rgb)
            parts.append(f'<rect x="{el.x}" y="{el.y}" width="{el.w}" height="{el.h}" rx="6" fill="{c_bg}"/>')
            parts.append(
                f'<text x="{el.x + 12}" y="{el.y + el.font_pt + 10}" font-family="sans-serif" '
                f'font-size="{el.font_pt}" fill="{c_fg}">{el.text[:64]}</text>'
            )
        parts.append("</svg>")
        return self.executor.write_file_safe(out_path, "\n".join(parts))
