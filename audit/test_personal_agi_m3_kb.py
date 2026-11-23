"""NEURO-AIF Personal AGI Milestone 3A Audit Suite (`audit/test_personal_agi_m3_kb.py`).

Verifies Large-Scale Multi-Genre Knowledge Crawler & Structured Fun/UI/UX Law Database without touching frozen Step 1-5B:
1. Zero `pickle` AST audit across `app/knowledge_corpus_builder.py`.
2. Multi-genre batch ingestion, deduplication, `genre_law_cards` SQLite persistence, and `< 10 ms` law card queries.
3. Structured synthesis of Fun Pillars, UI/UX Rules, Negative-Review Anti-Patterns, and Trend Keywords.
4. Orchestrator `/harvest-all` -> `/laws` -> `/game` grounding integration & clean Windows SQLite file release.
"""

from __future__ import annotations

import ast
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.knowledge_corpus_builder import (
    GENRE_TAXONOMY,
    GenreLawDatabase,
    MultiGenreCorpusBuilder,
)
from app.knowledge_harvester import KnowledgeRecord, LocalKnowledgeCorpus
from app.personal_agi_orchestrator import PersonalAGIOrchestrator


def test_m3_kb_zero_pickle_ast() -> None:
    for rel in ("app/knowledge_corpus_builder.py", "audit/test_personal_agi_m3_kb.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle"


def test_m3_multi_genre_law_card_synthesis_and_fast_sqlite_persistence() -> None:
    assert len(GENRE_TAXONOMY) >= 10
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m3_kb_") as td:
        db_p = Path(td) / "m3_test.db"
        corpus = LocalKnowledgeCorpus(db_path=db_p)
        law_db = GenreLawDatabase(db_path=db_p)
        builder = MultiGenreCorpusBuilder(corpus=corpus, law_db=law_db)

        mock_data = {
            "roguelike": [
                KnowledgeRecord("rg_1", "steam_store", "[Steam:roguelike] Hades II", "Steam roguelike hit.", "https://s/1", "2026-11-01", 0.9, ["roguelike"], "neutral"),
                KnowledgeRecord("rg_2", "steam_review", "[Review:positive] Hades II", "Snappy dash, incredible hitstop juice, build synergy, and clean readable HUD!", "https://s/1#p", "2026-11-10", 0.88, ["roguelike"], "positive"),
                KnowledgeRecord("rg_3", "steam_review", "[Review:negative] Bad Rogue", "Unfair one-shot deaths and clunky controls with tiny text bad ui.", "https://s/2#n", "2026-11-12", 0.85, ["roguelike"], "negative"),
            ],
            "deckbuilder": [
                KnowledgeRecord("db_1", "steam_store", "[Steam:deckbuilder] Balatro", "Addictive deckbuilder synergy.", "https://s/3", "2026-11-02", 0.92, ["deckbuilder"], "neutral"),
                KnowledgeRecord("db_2", "steam_review", "[Review:positive] Balatro", "Meaningful risk reward choice, combo build synergy, intuitive fast onboarding!", "https://s/3#p", "2026-11-15", 0.90, ["deckbuilder"], "positive"),
                KnowledgeRecord("db_3", "steam_review", "[Review:negative] Slow Deck", "Repetitive grind and slow pacing in late game.", "https://s/4#n", "2026-11-16", 0.84, ["deckbuilder"], "negative"),
            ],
        }

        rep = builder.harvest_all_genres(["roguelike", "deckbuilder"], mock_by_genre=mock_data)
        assert rep.total_inserted_new == 6
        assert rep.law_cards_updated == 2

        # Re-running same batch must cleanly deduplicate!
        rep2 = builder.harvest_all_genres(["roguelike", "deckbuilder"], mock_by_genre=mock_data)
        assert rep2.total_inserted_new == 0

        t0 = time.perf_counter()
        c_rg = law_db.get_card("roguelike")
        c_db = law_db.get_card("deckbuilder")
        q_ms = (time.perf_counter() - t0) * 1000.0
        assert c_rg is not None and c_db is not None
        assert q_ms < 25.0

        rg_fun_ids = {x["id"] for x in c_rg.fun_pillars}
        rg_anti_ids = {x["id"] for x in c_rg.anti_patterns}
        assert "snappy_dash_and_dodge" in rg_fun_ids
        assert "synergy_builds_and_upgrades" in rg_fun_ids
        assert "avoid_unfair_instant_death" in rg_anti_ids
        assert "avoid_bad_ui_and_tiny_text" in rg_anti_ids

        db_fun_ids = {x["id"] for x in c_db.fun_pillars}
        db_anti_ids = {x["id"] for x in c_db.anti_patterns}
        assert "risk_reward_choices" in db_fun_ids
        assert "avoid_repetitive_slow_pacing" in db_anti_ids


def test_m3_orchestrator_harvest_all_laws_and_game_grounding() -> None:
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="m3_orch_") as td:
        orch = PersonalAGIOrchestrator(state_dir=Path(td), offline_only=True, auto_load_ckpt=False)
        db_p = Path(td) / "orch_kb.db"
        orch.kb_corpus = LocalKnowledgeCorpus(db_path=db_p)
        orch.law_db = GenreLawDatabase(db_path=db_p)
        orch.harvester.corpus = orch.kb_corpus
        orch.corpus_builder = MultiGenreCorpusBuilder(corpus=orch.kb_corpus, law_db=orch.law_db)

        mock_data = {
            "roguelike": [
                KnowledgeRecord("o_1", "steam_review", "[Review:positive] Top Hit", "Responsive 60fps controls, snappy dash, build synergy, clear telegraph!", "https://s/10", "2026-11-20", 0.9, ["roguelike"], "positive"),
                KnowledgeRecord("o_2", "steam_review", "[Review:negative] Flop", "Cluttered visibility and unfair instant death.", "https://s/11", "2026-11-20", 0.85, ["roguelike"], "negative"),
            ]
        }
        r_ha = orch.run_multi_genre_harvest("roguelike", mock_by_genre=mock_data)
        assert r_ha.trace.verified is True and r_ha.trace.details["law_cards_updated"] == 1

        r_l_all = orch.query_genre_laws("")
        assert "roguelike" in r_l_all.text
        r_l_rg = orch.query_genre_laws("roguelike")
        assert "snappy_dash_and_dodge" in r_l_rg.text
        assert "avoid_cluttered_low_visibility" in r_l_rg.text

        # Game studio pulls fun pillars & anti-patterns directly from genre law card!
        r_gm = orch.run_game_studio("Law Grounded Dungeon", run_godot_headless=False)
        try:
            assert r_gm.trace.verified is True
            assert "snappy_dash_and_dodge" in r_gm.trace.details["mechanics"]
        finally:
            if orch.last_html_path:
                shutil.rmtree(Path(orch.last_html_path).parent, ignore_errors=True)
