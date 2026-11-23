"""NEURO-AIF Step 6C Audit Suite (`audit/test_step6c_showcase.py`).

Verifies every SPEC_STEP6C gate without modifying any frozen Step 1-5B file:
1. SPEC_STEP6C presence & zero `pickle` AST audit.
2. Plugin A: Real RGB canvas rendering, WCAG 2.1 contrast detection, overlap/overflow falsification & safe SVG export.
3. Plugin B: Automated playtest falsification catching soft-locks & trivial levels and repairing into the EFE Flow Band.
4. Step 6A ToM cross-session style preference persistence via zero-pickle `safe_checkpoint` + tamper rejection + `FreezeBitExact`.
5. 5-seed controlled benchmark gate (`proposer_one_shot` vs `falsify_no_tom` vs `neuro_aif_step6c_full`).
"""

from __future__ import annotations

import ast
import random
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plugins.step6c_creative_falsifier import (
    GameLevelSpec,
    SlideElement,
    SlideSpec,
    Step6CShowcaseAgent,
    playtest_level_oracle,
    render_slide_canvas,
    verify_slide_spec,
    wcag_contrast_ratio,
)
from step6c_showcase_benchmark import run_benchmark


STEP6C_FILES: tuple[str, ...] = (
    "plugins/step6c_creative_falsifier.py",
    "step6c_showcase_benchmark.py",
    "audit/test_step6c_showcase.py",
)


def test_step6c_spec_and_zero_pickle_ast() -> None:
    assert (REPO_ROOT / "SPEC_STEP6C.md").is_file()
    for rel in STEP6C_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle"


def test_step6c_slide_visual_falsifier_wcag_overlap_and_safe_svg() -> None:
    # 1. Exact WCAG contrast ratios: black on white == 21.0, light gray on white < 4.5
    assert abs(wcag_contrast_ratio((0, 0, 0), (255, 255, 255)) - 21.0) < 0.05
    assert wcag_contrast_ratio((180, 180, 180), (255, 255, 255)) < 4.5

    # 2. Bad slide with overlap + overflow + low contrast + tiny font MUST be caught!
    bad_slide = SlideSpec(
        slide_id="bad_unit",
        width=960,
        height=540,
        margin=32,
        bg_rgb=(255, 255, 255),
        style_vec=(0, 1, 0),
        elements=[
            SlideElement("t", "title", 35, 32, 950, 64, 24, "Title", (0, 0, 0), (240, 240, 240)),
            SlideElement("b", "body", 35, 60, 400, 200, 10, "Body", (190, 190, 190), (240, 240, 240)),
        ],
    )
    canvas, pix_ov = render_slide_canvas(bad_slide)
    assert canvas.shape == (540, 960, 3)
    assert pix_ov > 0
    aud = verify_slide_spec(bad_slide)
    assert aud.passed is False
    kinds = {v["kind"] for v in aud.violations}
    assert {"overflow", "overlap", "low_contrast", "tiny_font", "misaligned"}.issubset(kinds)

    # 3. Repair produces 0 defects & safe allowlist SVG export works inside `.sandbox_tmp/` while blocking `core/`!
    ag = Step6CShowcaseAgent(mode="neuro_aif_step6c_full")
    repaired = ag.slide_proposer.repair_slide(bad_slide, aud, (0, 1, 0))
    aud2 = verify_slide_spec(repaired)
    assert aud2.passed is True
    assert aud2.overlap_area == 0 and aud2.overflow_px == 0 and aud2.min_wcag_contrast >= 4.5

    ok_block, reason_block = ag.export_slide_svg_safe(repaired, REPO_ROOT / "core" / "evil.svg")
    assert ok_block is False and "hard_core_protection_blocked" in reason_block

    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="svg_") as td:
        svg_p = Path(td) / "demo.svg"
        ok_svg, _ = ag.export_slide_svg_safe(repaired, svg_p)
        assert ok_svg is True and svg_p.is_file() and "<svg" in svg_p.read_text(encoding="utf-8")


def test_step6c_game_playtest_softlock_detection_and_flow_band_repair() -> None:
    # Unwinnable soft-locked level (key behind locked door!)
    softlocked = GameLevelSpec(
        level_id="unit_softlock",
        height=7,
        width=9,
        start=(0, 0),
        goal=(6, 8),
        key_pos=(3, 6),  # Inside locked Room 1!
        door_pos=(3, 4),
        walls=[(r, 4) for r in range(7) if r != 3],
        hazards=[],
    )
    rep_bad = playtest_level_oracle(softlocked, seed=0)
    assert rep_bad.solvable is False
    assert "unwinnable_softlock" in rep_bad.failure_reasons

    # Repair via Step 6C playtest loop -> solvable + Flow Band!
    ag = Step6CShowcaseAgent(mode="neuro_aif_step6c_full", max_repair_iters=4)
    rng = random.Random(42)
    cur = softlocked
    rep = rep_bad
    for it in range(4):
        if rep.flow_band_pass:
            break
        cur = ag.game_proposer.repair_level(cur, rep, rng)
        rep = playtest_level_oracle(cur, seed=it + 1)
    assert rep.solvable is True
    assert rep.flow_band_pass is True
    assert rep.learning_progress >= 0.45


def test_step6c_tom_preference_sleep_checkpoint_and_freeze() -> None:
    ag = Step6CShowcaseAgent(mode="neuro_aif_step6c_full")
    rng = random.Random(7)
    target_style = (1, 2, 2)  # dark / detailed / visual_split
    ag.learn_user_style_session1("u_alpha", target_style, rng)
    cleared = ag.run_style_mtca_sleep()
    assert cleared == 1
    assert ag.infer_user_style("u_alpha") == target_style

    snap0 = ag.get_long_term_state_snapshot()
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="s6c_cp_") as td:
        cp = Path(td) / "s6c.safe.ckpt"
        ag.save_checkpoint(cp)
        ag2 = Step6CShowcaseAgent(mode="neuro_aif_step6c_full")
        ag2.load_checkpoint(cp)
        assert ag2.get_long_term_state_snapshot() == snap0
        assert ag2.infer_user_style("u_alpha") == target_style

        # Tamper 1 byte -> must fail SHA-256 verification!
        raw = bytearray(cp.read_bytes())
        raw[-1] ^= 0xFF
        cp.write_bytes(bytes(raw))
        with pytest.raises(ValueError):
            Step6CShowcaseAgent().load_checkpoint(cp)

    ag2.set_eval_frozen(True)
    snap_f = ag2.get_long_term_state_snapshot()
    sl, aud, _ = ag2.generate_verified_slide(slide_id="eval_0", user_id="u_alpha", rng=random.Random(11))
    assert aud.passed is True and sl.style_vec == target_style
    assert ag2.get_long_term_state_snapshot() == snap_f


def test_step6c_five_seed_showcase_gates() -> None:
    rep = run_benchmark(num_seeds=5, verbose=False)
    assert rep["overlap"] == 0
    assert rep["freeze_bit_exact"] is True
    assert rep["ckpt_exact"] is True
    assert rep["all_gates_pass"] is True, f"Failed gates: {rep['gates']} | summary={rep['summary']}"
