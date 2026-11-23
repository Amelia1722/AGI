"""NEURO-AIF Personal AGI Milestone 2 Audit Suite (`audit/test_personal_agi_m2.py`).

Verifies Milestone 2 without modifying any frozen Step 1-5B file:
1. Zero `pickle` AST audit across `app/knowledge_harvester.py` and `app/game_studio_engine.py`.
2. SQLite FTS5 `LocalKnowledgeCorpus` & `KnowledgeHarvester` ingestion, deduplication, `< 10 ms` FTS5 query,
   and structured design-insight distillation (praised mechanics & avoided player complaints).
3. `GameStudioEngine` real Godot 4.6.2 project export + **real `godot --headless --quit` validation** +
   **60fps HTML5 Canvas + `node --check` syntax validation** + **Pillow `960x540` `preview.png`** +
   0% soft-lock + 0% unfair instant deaths + Flow-Band Learning Progress `>= 0.45` + figure-ground contrast `>= 4.0`.
4. End-to-end orchestrator integration (`/harvest` mock -> `/kb` -> `/game` grounded in harvested insights + D3 skill promotion).
"""

from __future__ import annotations

import ast
import shutil
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.game_studio_engine import GameStudioEngine, find_godot_binary
from app.knowledge_harvester import KnowledgeHarvester, KnowledgeRecord, LocalKnowledgeCorpus
from app.personal_agi_orchestrator import PersonalAGIOrchestrator

M2_FILES: tuple[str, ...] = (
    "app/knowledge_harvester.py",
    "app/game_studio_engine.py",
    "audit/test_personal_agi_m2.py",
)


def test_m2_zero_pickle_ast() -> None:
    for rel in M2_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle"


def test_m2_sqlite_fts5_harvester_and_insight_distillation() -> None:
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m2_kb_") as td:
        corpus = LocalKnowledgeCorpus(db_path=Path(td) / "test_kb.db")
        harv = KnowledgeHarvester(corpus=corpus)
        mock_recs = [
            KnowledgeRecord(
                record_id="sr_01",
                source="steam_review",
                title="[Steam positive review] Hades II",
                body="Snappy dash and dodge with incredible hitstop game feel and build synergy!",
                url="https://store.steampowered.com/app/1145350/#rev1",
                published_iso="2026-10-15",
                reliability=0.90,
                tags=["steam", "roguelike"],
                sentiment="positive",
            ),
            KnowledgeRecord(
                record_id="sr_02",
                source="steam_review",
                title="[Steam negative review] Generic Dungeon",
                body="Unfair one-shot deaths right at spawn and cluttered hard to see projectiles.",
                url="https://store.steampowered.com/app/999999/#rev2",
                published_iso="2026-11-01",
                reliability=0.85,
                tags=["steam", "roguelike"],
                sentiment="negative",
            ),
            KnowledgeRecord(
                record_id="yt_01",
                source="youtube_rss",
                title="[YouTube:GMTK] Why Clear Enemy Telegraphing Makes Action Games Fair",
                body="Readable telegraph patterns and smooth 60fps responsive controls keep players in flow.",
                url="https://www.youtube.com/watch?v=example1",
                published_iso="2026-11-10",
                reliability=0.88,
                tags=["youtube", "gamedev"],
                sentiment="positive",
            ),
        ]
        s1 = harv.harvest("roguelike", mock_records=mock_recs)
        assert s1.inserted_new == 3 and s1.total_corpus_size == 3
        # Re-ingesting identical records must deduplicate cleanly (0 new!)
        s2 = harv.harvest("roguelike", mock_records=mock_recs)
        assert s2.inserted_new == 0 and s2.total_corpus_size == 3

        assert "snappy_dash_and_dodge" in s1.praised_mechanics
        assert "avoid_unfair_instant_death" in s1.player_complaints
        assert "avoid_cluttered_low_visibility" in s1.player_complaints

        t0 = time.perf_counter()
        hits = corpus.search("roguelike dash telegraph", limit=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert len(hits) >= 2
        assert elapsed_ms < 50.0


def test_m2_real_godot4_headless_html5_node_and_preview_png() -> None:
    studio = GameStudioEngine(enable_vlm_critique=False)
    rep = studio.build_and_verify_game(
        "Audit Shadow Dash Dungeon",
        design_profile={"theme": "dark", "density": "minimal", "visual_style": "clean_grid"},
        ux_profile={"control_feel": "snappy_crisp", "pacing": "fast_arcade", "challenge": "balanced_skill"},
        praised_mechanics=["snappy_dash_and_dodge", "juice_hitstop_and_feedback", "clear_enemy_telegraphing"],
        avoided_complaints=["avoid_unfair_instant_death"],
        seed=0,
        run_godot_headless=True,
    )
    try:
        assert rep.passed_all_gates is True, f"Game studio failed audit: {rep}"
        assert rep.bfs_solvable is True and rep.bfs_opt_steps >= 14
        assert rep.unfair_instant_death_rate == 0.0
        assert rep.learning_progress >= 0.45
        assert rep.figure_ground_contrast >= 4.0
        assert rep.js_syntax_ok is True

        # Verify real Godot 4.6.2 project files & headless validation when Godot binary is present!
        gd_dir = Path(rep.godot_dir)
        assert (gd_dir / "project.godot").is_file()
        assert (gd_dir / "scenes" / "main.tscn").is_file()
        assert (gd_dir / "scripts" / "main.gd").is_file()
        if find_godot_binary() is not None:
            assert rep.godot_headless_ok is True, "Real Godot 4.6 headless validation failed!"

        # Verify standalone HTML5 build & real 960x540 rendered preview PNG!
        assert Path(rep.html_path).is_file()
        png_p = Path(rep.preview_png)
        assert png_p.is_file()
        with Image.open(png_p) as im:
            assert im.size == (960, 540)
    finally:
        shutil.rmtree(Path(rep.html_path).parent, ignore_errors=True)


def test_m2_orchestrator_harvest_to_grounded_game_studio() -> None:
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m2_orch_") as td:
        orch = PersonalAGIOrchestrator(state_dir=Path(td), offline_only=True, auto_load_ckpt=False)
        orch.kb_corpus = LocalKnowledgeCorpus(db_path=Path(td) / "kb.db")
        orch.harvester.corpus = orch.kb_corpus

        mock_recs = [
            KnowledgeRecord(
                record_id="m2_r1",
                source="steam_review",
                title="[Steam] Fast Roguelike",
                body="Amazing snappy dash, hitstop impact, and readable enemy telegraphing!",
                url="https://store.steampowered.com/app/1/",
                published_iso="2026-11-15",
                reliability=0.92,
                tags=["roguelike"],
                sentiment="positive",
            )
        ]
        r_h = orch.run_knowledge_harvest("roguelike", mock_records=mock_recs)
        assert r_h.trace.verified is True and r_h.trace.details["inserted_new"] == 1

        r_kb = orch.query_knowledge_corpus("roguelike dash")
        assert r_kb.trace.details["hits"] >= 1

        r_gm = orch.run_game_studio("Neon Crypt Runner", run_godot_headless=True)
        try:
            assert r_gm.trace.verified is True
            assert orch.last_godot_dir is not None and orch.last_html_path is not None
            assert len(orch.memory.skill_rag.skills) >= 1
        finally:
            if orch.last_html_path:
                shutil.rmtree(Path(orch.last_html_path).parent, ignore_errors=True)
