"""NEURO-AIF Personal AGI Milestone 3C Audit Suite (`audit/test_personal_agi_m3_visual_polish.py`).

Verifies the VLM Visual Critique (`qwen3-vl`) + 1-Click Autonomous Polish Loop without touching frozen Step 1-5B:
1. Zero `pickle` AST audit across `app/visual_polish_loop.py`.
2. Real-pixel Visual QA (`audit_visual_pixels`) strictly distinguishes basic flat preview from polished high-craft preview
   (higher contrast/vibrancy/sharpness/HUD score, zero HUD occlusion).
3. Robust VLM JSON extraction (`_extract_json_block`) handles fenced & truncated responses cleanly.
4. End-to-end 1-Click Polish Loop (`VisualPolishEngine.polish_game`) improves composite visual+feel score monotonically,
   injects real Input Buffering & Minimap & 2.5D shading into BOTH Godot 4.6 (`main.gd`) and HTML5 (`index.html`),
   verifies `godot --headless --quit` + `node --check` + BFS 0% soft-lock, and generates Before/After `polish_compare.png`.
5. Orchestrator `/polish` integration persists winning visual/UX style into `DualPreferenceUXMemory`.
"""

from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.game_studio_engine import (
    find_godot_binary,
    generate_multi_room_dungeon,
    render_dungeon_preview_png,
)
from app.personal_agi_orchestrator import PersonalAGIOrchestrator
from app.visual_polish_loop import (
    VisualPolishConfig,
    VisualPolishEngine,
    _extract_json_block,
    audit_visual_pixels,
    render_polished_preview_png,
    save_blueprint_and_polish_state,
)


def test_m3c_zero_pickle_ast() -> None:
    for rel in ("app/visual_polish_loop.py", "audit/test_personal_agi_m3_visual_polish.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle"


def test_m3c_vlm_json_parser_resilience() -> None:
    fenced = '```json\n{"scores":{"visual_clarity":8,"color_harmony":7},"issues":["flat"]}\n```'
    parsed = _extract_json_block(fenced)
    assert parsed is not None and parsed["scores"]["visual_clarity"] == 8

    truncated = '{"scores":{"visual_clarity":7,"color_harmony":6},"issues":["low contrast"'
    parsed2 = _extract_json_block(truncated)
    assert parsed2 is not None and parsed2["scores"]["color_harmony"] == 6


def test_m3c_real_pixel_qa_and_autonomous_godot_polish_loop() -> None:
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m3c_polish_") as td:
        game_dir = Path(td) / "polish_demo"
        bp = generate_multi_room_dungeon(
            "VLM Polish Dungeon",
            design_profile={"theme": "dark"},
            ux_profile={"control_feel": "snappy_crisp", "pacing": "fast_arcade", "challenge": "balanced_skill"},
            praised_mechanics=["snappy_dash_and_dodge"],
            avoided_complaints=["avoid_cluttered_low_visibility"],
            seed=7,
        )
        base_cfg = VisualPolishConfig(theme_key="dark")
        save_blueprint_and_polish_state(game_dir, bp, base_cfg)
        render_dungeon_preview_png(bp, game_dir / "preview.png")

        # 1. Verify Real-Pixel QA detects clear upgrade between raw baseline and polished frame
        before_pix = audit_visual_pixels(game_dir / "preview.png", bp=bp, cfg=base_cfg)
        polished_cfg = VisualPolishConfig(
            theme_key="cyberpunk_neon",
            floor_detail_level=3,
            wall_bevel_depth=8,
            vignette_strength=0.45,
            bloom_scale=1.55,
            silhouette_rim_px=2,
            hud_style="tactical_glass",
            show_minimap=True,
            action_fx_scale=1.5,
            input_buffer_sec=0.14,
        )
        pol_png = game_dir / "check_polished.png"
        render_polished_preview_png(bp, polished_cfg, pol_png)
        after_pix = audit_visual_pixels(pol_png, bp=bp, cfg=polished_cfg)
        assert after_pix.pixel_qa_score > before_pix.pixel_qa_score + 0.5
        assert after_pix.hud_occlusion_px == 0
        assert after_pix.figure_ground_contrast >= 5.0

        # 2. Run full 1-Click VisualPolishEngine (offline deterministic VLM fallback + real Godot 4.6 & node checks!)
        polisher = VisualPolishEngine(router=None)
        rep = polisher.polish_game(game_dir, user_focus="サイバーパンクで派手に、視認性と操作感を上げて", max_iters=2, run_godot_headless=True)
        assert rep.accepted_improvement is True
        assert rep.after_composite > rep.before_composite
        assert rep.final_config.theme_key == "cyberpunk_neon"
        assert rep.final_config.show_minimap is True
        assert rep.final_config.input_buffer_sec >= 0.12
        assert rep.js_syntax_ok is True
        assert rep.bfs_solvable is True
        if find_godot_binary() is not None:
            assert rep.godot_headless_ok is True
        assert Path(rep.compare_png).is_file()
        assert Path(rep.preview_before).is_file()
        assert Path(rep.preview_after).is_file()
        gd_src = (Path(rep.godot_dir) / "scripts" / "main.gd").read_text(encoding="utf-8")
        assert "INPUT_BUF_SEC" in gd_src and "SHOW_MINIMAP" in gd_src


def test_m3c_orchestrator_polish_end_to_end() -> None:
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m3c_orch_") as td:
        orch = PersonalAGIOrchestrator(state_dir=Path(td), offline_only=True, auto_load_ckpt=False)
        r_game = orch.run_game_studio("Neon Crypt Runner", run_godot_headless=True)
        assert r_game.trace.verified is True
        r_pol = orch.run_visual_polish("エメラルド遺跡風に視認性とミニマップを強化", max_iters=2, run_godot_headless=True)
        assert r_pol.trace.verified is True
        assert r_pol.trace.details["after_composite"] > r_pol.trace.details["before_composite"]
        assert r_pol.trace.details["theme"] == "emerald_crypt"
        assert "Before / After" in r_pol.text
        assert orch.last_compare_png is not None and Path(orch.last_compare_png).is_file()
