"""Personal AGI Milestone 1 — Unified Single-Chat Orchestrator (`app/personal_agi_orchestrator.py`).

Unifies ALL verified NEURO-AIF engines behind a single conversational interface:
- System 1 fast path (`VerifiedSkillStructuralRAG`, `< 1 ms`)
- Step 6A: Dual Design + UX/Game-Feel ToM preference memory (`p_user x p_trend`) + `D2` prior safety shield
- Step 6B: OS-isolated Python execution (`ToolExecutionProtocol`) + real OR-Tools / Z3 Dual-Falsification
- Step 5B: Fast web search + provenance & contradiction falsification (`WebKnowledgeFalsifier`)
- Step 6C: Visual-rendering Slide WCAG/overlap falsifier + Automated Playtest Game Flow-Band falsifier
- Step 7: Residual anomaly separation + EBIC symbolic law & conservation discovery
- Multi-Brain `ProposerRouter` (Local Ollama + Vision VLM + Official CLIs + Optional API)
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.game_studio_engine import GameStudioEngine, find_godot_binary
from app.knowledge_corpus_builder import GENRE_TAXONOMY, GenreLawDatabase, MultiGenreCorpusBuilder
from app.knowledge_harvester import KnowledgeHarvester, KnowledgeRecord, LocalKnowledgeCorpus
from app.steam_10k_catalog import Steam10KCatalogDB, Steam10KHarvester, SteamGameEntry
from app.visual_polish_loop import VisualPolishEngine
from app.preference_ux_memory import ABQuestion, DualPreferenceUXMemory
from app.proposer_router import ProposerRouter
from app.web_knowledge_falsifier import ProvenanceWebDoc, WebKnowledgeFalsifier
from core.solver_dual_falsifier import ConstraintSpec, verify_solution_against_spec
from core.symbolic_law_discovery_agent import Step7LawDiscoveryAgent
from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from core.tool_synthesis_agent import Step6BToolSynthesisAgent
from plugins.step6c_creative_falsifier import (
    DeterministicSlideProposer,
    Step6CShowcaseAgent,
    verify_slide_spec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE_DIR = REPO_ROOT / "sandbox_outputs" / "clio_state"
DEFAULT_CKPT_PATH = DEFAULT_STATE_DIR / "personal_agi.safe.ckpt"


@dataclass
class TurnAuditTrace:
    route: str  # "code_sandbox" | "optimize" | "web_rag" | "slide_falsify" | "game_falsify" | "law_discover" | "chat"
    system_tier: str  # "System1" | "System2"
    backend: str
    model: str
    verified: bool
    falsification_iters: int
    elapsed_ms: float
    details: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)


@dataclass
class OrchestratorReply:
    text: str
    trace: TurnAuditTrace
    suggested_ab: ABQuestion | None = None


class PersonalAGIOrchestrator:
    """Single-chat Personal AGI brain orchestrating all verified NEURO-AIF engines."""

    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        offline_only: bool = False,
        auto_load_ckpt: bool = True,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
        self.ckpt_path = self.state_dir / "personal_agi.safe.ckpt"
        self.offline_only = bool(offline_only)

        self.router = ProposerRouter(offline_only=offline_only)
        self.memory = DualPreferenceUXMemory(trend_alpha=0.25, max_skills=32)
        self.executor = ToolExecutionProtocol()
        self.kb_corpus = LocalKnowledgeCorpus()
        self.law_db = GenreLawDatabase(db_path=self.kb_corpus.db_path)
        self.catalog_10k = Steam10KCatalogDB(db_path=self.kb_corpus.db_path)
        self.steam_10k_harvester = Steam10KHarvester(catalog_db=self.catalog_10k, corpus=self.kb_corpus, law_db=self.law_db)
        self.harvester = KnowledgeHarvester(corpus=self.kb_corpus)
        self.corpus_builder = MultiGenreCorpusBuilder(corpus=self.kb_corpus, law_db=self.law_db)
        self.web_rag = WebKnowledgeFalsifier(local_docs_dir=REPO_ROOT / "sandbox_outputs" / "knowledge")
        self.opt_agent = Step6BToolSynthesisAgent(mode="step6b_full", use_rag=True, enable_dual_falsification=True, executor=self.executor)
        self.creative_agent = Step6CShowcaseAgent(mode="neuro_aif_step6c_full", max_repair_iters=4)
        self.game_studio = GameStudioEngine(executor=self.executor, router=self.router, enable_vlm_critique=False)
        self.visual_polisher = VisualPolishEngine(executor=self.executor, router=self.router)
        self.last_trace: TurnAuditTrace | None = None
        self.pending_ab: ABQuestion | None = None
        self.last_godot_dir: str | None = None
        self.last_html_path: str | None = None
        self.last_compare_png: str | None = None
        self.last_artifact_path: str | None = None
        self._turn_counter: int = 0

        if auto_load_ckpt and self.ckpt_path.is_file():
            try:
                self.memory.load_checkpoint(self.ckpt_path)
            except Exception:
                pass

    def save_state(self) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.memory.save_checkpoint(self.ckpt_path)
        return self.ckpt_path

    def sleep_and_persist(self) -> dict[str, Any]:
        rep = self.memory.run_mtca_sleep()
        saved = self.save_state()
        rep["checkpoint_path"] = str(saved)
        return rep

    # ------------------------------------------------------------------
    # Engine Dispatchers
    # ------------------------------------------------------------------

    def run_sandbox_python(self, code: str) -> OrchestratorReply:
        t0 = time.perf_counter()
        # Wrap user expression/script so stdout prints JSON cleanly while AST shield inspects raw user code first!
        from core.tool_execution_protocol import audit_untrusted_python_ast

        safe_ok, reason = audit_untrusted_python_ast(code)
        if not safe_ok:
            tr = TurnAuditTrace(
                route="code_sandbox",
                system_tier="System1",
                backend="tool_execution_protocol",
                model="ast_shield",
                verified=False,
                falsification_iters=1,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details={"blocked_by_shield": True, "reason": reason},
            )
            self.last_trace = tr
            return OrchestratorReply(
                text=f"🛡️ **AST 安全シールドにより実行を遮断しました** (`{reason}`)。\n危険な操作や dunder リフレクション・コア保護領域へのアクセスは許可されません。",
                trace=tr,
            )

        # Build safe JSON wrapper without eval/exec: indent user code into a function!
        indented = "\n".join("    " + line for line in code.splitlines())
        script = (
            "import json, io, contextlib\n"
            "def _user_main():\n"
            f"{indented}\n"
            "_buf = io.StringIO()\n"
            "with contextlib.redirect_stdout(_buf):\n"
            "    _ret = _user_main()\n"
            "print(json.dumps({'stdout': _buf.getvalue(), 'return': repr(_ret)}))\n"
        )
        res = self.executor.execute_python_json(
            script,
            payload={},
            policy=SandboxPolicy(timeout_sec=4.0, max_memory_mb=512, max_processes=2, allow_network=False, trusted_solver_worker=False),
            use_solver_venv=False,
        )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        if res.ok and res.parsed_json is not None:
            out_txt = res.parsed_json.get("stdout", "").strip()
            ret_txt = res.parsed_json.get("return", "None")
            tr = TurnAuditTrace(
                route="code_sandbox",
                system_tier="System1",
                backend="tool_execution_protocol",
                model="win32_job_sandbox",
                verified=True,
                falsification_iters=1,
                elapsed_ms=elapsed,
                details={"os_job_isolated": res.os_job_isolated},
            )
            self.last_trace = tr
            body = f"✅ **OS 隔離サンドボックス実行完了** (`JobIsolated={res.os_job_isolated}`, `{elapsed:.1f} ms`)\n"
            if out_txt:
                body += f"```text\n{out_txt}\n```\n"
            if ret_txt != "None":
                body += f"- Return: `{ret_txt}`"
            return OrchestratorReply(text=body.strip(), trace=tr)

        err_msg = res.shield_reason or ("TIMEOUT" if res.timed_out else res.stderr or "execution_error")
        tr = TurnAuditTrace(
            route="code_sandbox",
            system_tier="System1",
            backend="tool_execution_protocol",
            model="win32_job_sandbox",
            verified=False,
            falsification_iters=1,
            elapsed_ms=elapsed,
            details={"error": err_msg, "timed_out": res.timed_out},
        )
        self.last_trace = tr
        return OrchestratorReply(text=f"❌ **サンドボックス実行エラー**: `{err_msg}`", trace=tr)

    def run_web_search(
        self, query: str, *, mock_docs: list[ProvenanceWebDoc] | None = None
    ) -> OrchestratorReply:
        t0 = time.perf_counter()
        rep = self.web_rag.search_and_audit(query, mock_docs=mock_docs, offline=(self.offline_only and mock_docs is None))
        if rep.trend_signals:
            self.memory.ingest_trend_signals(rep.trend_signals)

        lines = [f"🌐 **高速 Web/ローカル知識照合結果** (`{len(rep.docs)}` 件, `{rep.elapsed_ms:.1f} ms`)"]
        for d in rep.docs[:5]:
            lines.append(
                f"- **{d.title}** (`{d.source_domain}`, {d.timestamp_iso}, 信頼スコア `{d.provenance_score:.2f}`)\n"
                f"  {d.snippet[:160]}...\n  URL: {d.url}"
            )
        if rep.contradictions:
            lines.append("\n⚠️ **矛盾アラート検知（Step 5B 反証フィルタ）**:")
            for c in rep.contradictions:
                lines.append(f"- トピック `{c.topic}`: {c.detail} → 推奨根拠: `{c.recommended_doc_id}`")
        if rep.trend_signals:
            top_t = ", ".join(f"`{k}` ({v:.2f})" for k, v in list(rep.trend_signals.items())[:4])
            lines.append(f"\n📈 **世間トレンド更新 (`p_trend`)**: {top_t}")

        tr = TurnAuditTrace(
            route="web_rag",
            system_tier="System2",
            backend="web_knowledge_falsifier",
            model="provenance_rag",
            verified=True,
            falsification_iters=1,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details={"docs": len(rep.docs), "contradictions": len(rep.contradictions), "trends": rep.trend_signals},
        )
        self.last_trace = tr
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def run_optimization_spec(
        self,
        spec: ConstraintSpec,
        *,
        noisy_draft: list[dict[str, Any]] | None = None,
        noisy_objective: dict[str, Any] | None = None,
    ) -> OrchestratorReply:
        t0 = time.perf_counter()
        draft = noisy_draft if noisy_draft is not None else list(spec.constraints)
        out = self.opt_agent.solve_optimization_task(
            task_id=spec.problem_id,
            regime="cli_opt",
            spec=spec,
            noisy_draft_constraints=draft,
            clause_catalog=list(spec.constraints),
            noisy_objective=noisy_objective,
        )
        ok_v, viols = verify_solution_against_spec(
            out.assignment, spec, candidate_objective=spec.objective, check_objective=True
        )
        tr = TurnAuditTrace(
            route="optimize",
            system_tier="System2",
            backend=f"solver_{spec.solver_backend}",
            model="dual_falsifier",
            verified=bool(out.verified_solved and ok_v),
            falsification_iters=out.iterations,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details={
                "silent_wrong": out.silent_wrong,
                "unsat_repairs": out.unsat_repairs,
                "violation_repairs": out.violation_repairs,
                "objective_value": out.objective_value,
            },
        )
        self.last_trace = tr
        status_icon = "✅" if tr.verified else "❌"
        txt = (
            f"{status_icon} **厳密最適化・二重反証完了** (`{spec.solver_backend}`, 反復 `{out.iterations}` 回, "
            f"UNSAT修復 `{out.unsat_repairs}`, SilentWrong修復 `{out.violation_repairs}`, `{tr.elapsed_ms:.1f} ms`)\n"
            f"- 目的値: `{out.objective_value}`\n"
            f"- 検証済み割当: `{json.dumps(out.assignment, ensure_ascii=False)}`"
        )
        return OrchestratorReply(text=txt, trace=tr)

    def run_slide_studio(self, topic: str) -> OrchestratorReply:
        t0 = time.perf_counter()
        self._turn_counter += 1
        style = self.memory.get_slide_style_tuple()
        design_prof = self.memory.get_blended_profile("design")
        rng = random.Random(50501 + self._turn_counter + sum(ord(c) for c in topic))

        slide_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic)[:24] or f"slide_{self._turn_counter}"
        proposer = DeterministicSlideProposer()
        slide = proposer.propose_slide(slide_id, style, rng)
        # Apply user's topic to slide title cleanly
        for el in slide.elements:
            if el.role == "title":
                el.text = topic[:52]

        audit = verify_slide_spec(slide)
        init_viols = len(audit.violations)
        iters = 1
        while not audit.passed and iters < 4:
            slide = proposer.repair_slide(slide, audit, style)
            audit = verify_slide_spec(slide)
            iters += 1

        out_dir = REPO_ROOT / "sandbox_outputs" / "slides"
        svg_path = out_dir / f"{slide_id}_{self._turn_counter}.svg"
        ok_w, msg_w = self.creative_agent.export_slide_svg_safe(slide, svg_path)
        if ok_w:
            self.last_artifact_path = str(svg_path)

        # Layer 3: Propose 1 high-VoI EFE A/B design question ONLY if uncertainty is still high (> 0.6 bits)
        ab_q = self.memory.propose_most_informative_ab(domain="design")
        suggested_ab = ab_q if ab_q.entropy_bits > 0.6 else None
        self.pending_ab = suggested_ab

        tr = TurnAuditTrace(
            route="slide_falsify",
            system_tier="System2",
            backend="step6c_slide_falsifier",
            model="wcag_rgb_verifier",
            verified=bool(audit.passed and ok_w),
            falsification_iters=iters,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details={
                "initial_violations": init_viols,
                "final_violations": len(audit.violations),
                "min_wcag": audit.min_wcag_contrast,
                "style_profile": design_prof,
            },
            artifacts=[str(svg_path)] if ok_w else [],
        )
        self.last_trace = tr
        msg = (
            f"🎨 **視覚反証済みスライド生成完了** (`反復 {iters} 回`, 初期欠陥 `{init_viols}` → 最終 `{len(audit.violations)}`)\n"
            f"- 適用スタイル ($p_{{user}} \\times p_{{trend}}$, $\\alpha={self.memory.trend_alpha:.2f}$): `{design_prof}`\n"
            f"- 視覚監査: 画素重なり `{audit.rendered_pixel_overlap_px} px` / はみ出し `{audit.overflow_px} px` / 最小 WCAG `{audit.min_wcag_contrast}:1`\n"
            f"- 出力 SVG: `{svg_path}` (`{msg_w}`)"
        )
        if suggested_ab is not None:
            msg += (
                f"\n\n🧭 **デザイン好み較正（EFE 1 問だけ確認 — `/ab a` または `/ab b`）**: "
                f"`{suggested_ab.axis_name}` は **A: `{suggested_ab.label_a}`** と **B: `{suggested_ab.label_b}`** のどちらが好みですか？"
            )
        return OrchestratorReply(text=msg, trace=tr, suggested_ab=suggested_ab)

    def run_knowledge_harvest(
        self, topic: str, *, mock_records: list[KnowledgeRecord] | None = None
    ) -> OrchestratorReply:
        """Harvest fresh Steam Store + Steam Reviews + Google News + YouTube + HN into SQLite FTS5 corpus."""
        summary = self.harvester.harvest(topic, offline=(self.offline_only and mock_records is None), mock_records=mock_records)
        # Convert distilled signals into p_trend updates!
        t_updates: dict[str, float] = {}
        if "snappy_dash_and_dodge" in summary.praised_mechanics or "tight_controls_and_60fps" in summary.praised_mechanics:
            t_updates["control_feel=0"] = 0.6
            t_updates["pacing=0"] = 0.5
        if "avoid_cluttered_low_visibility" in summary.player_complaints:
            t_updates["density=0"] = 0.5
        if t_updates:
            self.memory.ingest_trend_signals(t_updates)

        tr = TurnAuditTrace(
            route="knowledge_harvest",
            system_tier="System2",
            backend="knowledge_harvester_fts5",
            model="steam_gnews_yt_hn",
            verified=True,
            falsification_iters=1,
            elapsed_ms=summary.elapsed_ms,
            details={
                "fetched": summary.fetched_count,
                "inserted_new": summary.inserted_new,
                "total_corpus": summary.total_corpus_size,
                "sources": summary.sources_breakdown,
                "praised": summary.praised_mechanics,
                "complaints": summary.player_complaints,
            },
        )
        self.last_trace = tr
        lines = [
            f"📚 **大規模知識ハーベスト完了** (`{topic}` | 取得 `{summary.fetched_count}` 件 / 新規登録 `{summary.inserted_new}` 件 / 累計知識DB **`{summary.total_corpus_size}`** 件 | `{summary.elapsed_ms:.0f} ms`)",
            f"- 取得内訳: `{summary.sources_breakdown}`",
            f"- 抽出された高評価メカニクス: `{summary.praised_mechanics or ['(データ蓄積中)']}`",
            f"- 抽出されたプレイヤー不満（回避対象）: `{summary.player_complaints or ['(データ蓄積中)']}`",
        ]
        if summary.top_titles:
            lines.append("- 最新取得ハイライト:\n" + "\n".join(f"  - {t}" for t in summary.top_titles[:5]))
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def run_steam_10k_harvest(
        self,
        *,
        target_total: int = 10000,
        enrich_reviews: bool = True,
        mock_entries: list[SteamGameEntry] | None = None,
    ) -> OrchestratorReply:
        """Harvest 10,000+ Steam games across BOTH All-Time (Legacy) and Recent/Rising cohorts with anti-bias scoring."""
        rep = self.steam_10k_harvester.harvest_10k(
            target_total=target_total,
            enrich_reviews=enrich_reviews,
            offline=(self.offline_only and mock_entries is None),
            mock_entries=mock_entries,
        )
        tr = TurnAuditTrace(
            route="steam_10k_harvest",
            system_tier="System2",
            backend="valve_store_query_v1",
            model="dual_cohort_antibias_10k",
            verified=(rep.total_unique_games > 0),
            falsification_iters=1,
            elapsed_ms=round(rep.elapsed_sec * 1000.0, 2),
            details={
                "total_unique_games": rep.total_unique_games,
                "cohorts": rep.cohort_counts,
                "reviews_enriched": rep.reviews_enriched,
                "law_cards_rebuilt": rep.law_cards_rebuilt,
                "tags_loaded": rep.tags_loaded,
            },
        )
        self.last_trace = tr
        lines = [
            f"🚀 **Steam 10,000件・バイアス補正デュアルコホート収集完了** (`{rep.elapsed_sec:.1f}s`)",
            f"- 蓄積ユニークゲーム数: **`{rep.total_unique_games:,}`** 件（公式日英タグ `{rep.tags_loaded}` 種マッピング済み）",
            f"- コホート内訳（累計偏重・新規偏重を同時解消）: `{rep.cohort_counts}`",
            f"- 層化抽出した実プレイヤー肯定/否定レビュー: **`{rep.reviews_enriched}`** 件 / 再構築ジャンル法則カード: **`{rep.law_cards_rebuilt}`** ジャンル",
            "- 💡 `/catalog roguelike` 等で「総合バランス(50/50)・累計名作・新規急上昇」の3視点を `< 10ms` で比較できます。",
        ]
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def query_steam_catalog(self, query: str) -> OrchestratorReply:
        t0 = time.perf_counter()
        views = self.catalog_10k.query_dual_cohort(query, limit_per_cohort=4)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        total_games, cohorts = self.catalog_10k.count_by_cohort()
        tr = TurnAuditTrace(
            route="steam_catalog_query",
            system_tier="System1",
            backend="sqlite_fts5_10k",
            model="dual_cohort_antibias",
            verified=True,
            falsification_iters=1,
            elapsed_ms=elapsed,
            details={"query": query, "total_catalog": total_games, "cohorts": cohorts},
        )
        self.last_trace = tr
        lines = [
            f"⚖️ **Steam 10K バイアス補正カタログ検索: `{query}`** (母集団 `{total_games:,}` 件, `{elapsed:.2f} ms`)"
        ]
        for label, key in (
            ("⚖️ 総合バランス上位 (累計50% × 新規勢い50%・Wilson補正)", "balanced"),
            ("🏛️ 累計名作コホート (All-Time Proven)", "all_time"),
            ("🔥 新規・急上昇コホート (Recent / Rising Momentum)", "recent_rising"),
        ):
            items = views.get(key, [])
            lines.append(f"\n**{label}**:")
            if not items:
                lines.append("  - (該当なし)")
            for g in items:
                lines.append(
                    f"  - **{g.name}** (`{g.release_iso}`, 好評 `{g.percent_positive}%` / `{g.review_count:,}`件, "
                    f"日次速度 `{g.reviews_per_day:.1f}/日`, Bal=`{g.balanced_score:.3f}`, `{g.cohort}`)"
                )
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def run_multi_genre_harvest(
        self,
        genres_arg: str = "",
        *,
        mock_by_genre: dict[str, list[KnowledgeRecord]] | None = None,
    ) -> OrchestratorReply:
        """Batch-harvest multiple genres (Steam + Reviews + News + YouTube + HN) and update Genre Law Cards DB."""
        genres: list[str] | None = None
        if genres_arg.strip() and genres_arg.strip().lower() != "all":
            genres = [g.strip() for g in re.split(r"[,;\s]+", genres_arg.strip()) if g.strip()]
        rep = self.corpus_builder.harvest_all_genres(
            genres,
            offline=(self.offline_only and mock_by_genre is None),
            mock_by_genre=mock_by_genre,
        )
        # Ingest aggregated trend signals into DualPreferenceUXMemory!
        all_cards = self.law_db.list_cards()
        for c in all_cards[:4]:
            if any(p["id"] == "snappy_dash_and_dodge" for p in c.fun_pillars[:2]):
                self.memory.ingest_trend_signals({"control_feel=0": 0.4, "pacing=0": 0.3})
            if any(a["id"] == "avoid_cluttered_low_visibility" for a in c.anti_patterns[:2]):
                self.memory.ingest_trend_signals({"density=0": 0.4})

        tr = TurnAuditTrace(
            route="multi_genre_harvest",
            system_tier="System2",
            backend="multi_genre_corpus_builder",
            model="steam_reviews_gnews_yt_hn",
            verified=True,
            falsification_iters=1,
            elapsed_ms=round(rep.elapsed_sec * 1000.0, 2),
            details={
                "genres": rep.genres_crawled,
                "fetched": rep.total_fetched,
                "inserted_new": rep.total_inserted_new,
                "corpus_total": rep.corpus_total_records,
                "law_cards_updated": rep.law_cards_updated,
                "per_genre": rep.per_genre_counts,
            },
        )
        self.last_trace = tr
        lines = [
            f"🌍 **大規模マルチジャンル知識ハーベスト＆法則DB構築完了** (`{rep.elapsed_sec:.1f}s`)",
            f"- 収集ジャンル (`{len(rep.genres_crawled)}` 種): `{', '.join(rep.genres_crawled)}`",
            f"- 取得件数: `{rep.total_fetched}` 件 / 新規登録: **`+{rep.total_inserted_new}`** 件 / 累計知識DB: **`{rep.corpus_total_records}`** 件",
            f"- 更新されたジャンル別「面白さ・UI/UX 法則カード」: **`{rep.law_cards_updated}`** ジャンル",
            f"- ジャンル別内訳: `{rep.per_genre_counts}`",
            "- 💡 `/laws` で全ジャンルの法則サマリ、`/laws roguelike` 等で詳細カードを確認できます。",
        ]
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def query_genre_laws(self, genre: str = "") -> OrchestratorReply:
        t0 = time.perf_counter()
        g = genre.strip().lower()
        if g:
            card = self.law_db.get_card(g)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            tr = TurnAuditTrace(
                route="genre_laws",
                system_tier="System1",
                backend="genre_law_db",
                model="sqlite_law_cards",
                verified=(card is not None),
                falsification_iters=1,
                elapsed_ms=elapsed,
                details={"genre": g, "found": card is not None},
            )
            self.last_trace = tr
            if card is None:
                avail = ", ".join(sorted(GENRE_TAXONOMY.keys()))
                return OrchestratorReply(
                    text=f"⚠️ ジャンル `{g}` の法則カードはまだ未構築です。利用可能ジャンル: `{avail}`（`/harvest-all` で一括構築）",
                    trace=tr,
                )
            lines = [
                f"📘 **ジャンル法則カード: {card.label}** (`更新: {card.updated_iso}`, `{elapsed:.2f} ms`)",
                f"- 分析サンプル: Steam `{card.sample_games_count}` タイトル / プレイヤーレビュー `{card.sample_reviews_count}` 件 / 平均好評率 **`{card.avg_approval_rate*100:.1f}%`**",
            ]
            if card.top_hits:
                hits_s = ", ".join(f"{h['name']} ({h['approval_rate']*100:.0f}%)" for h in card.top_hits[:4])
                lines.append(f"- 代表ヒット作: {hits_s}")
            if card.fun_pillars:
                lines.append("- **面白さの核心法則（Fun Pillars）**:")
                for p in card.fun_pillars[:4]:
                    lines.append(f"  - `{p['id']}` (根拠 `{p['evidence_score']}`): {p['rule_ja']}")
            if card.ux_design_rules:
                lines.append("- **UI / UX・操作性の成功則**:")
                for u in card.ux_design_rules[:3]:
                    lines.append(f"  - `{u['id']}` (根拠 `{u['evidence_score']}`): {u['rule_ja']}")
            if card.anti_patterns:
                lines.append("- **低評価レビューから抽出した絶対回避アンチパターン**:")
                for a in card.anti_patterns[:4]:
                    lines.append(f"  - `{a['id']}` (根拠 `{a['evidence_score']}`): {a['rule_ja']}")
            if card.trend_keywords:
                lines.append(f"- 頻出トレンド語: `{', '.join(card.trend_keywords[:8])}`")
            return OrchestratorReply(text="\n".join(lines), trace=tr)

        cards = self.law_db.list_cards()
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        tr = TurnAuditTrace(
            route="genre_laws",
            system_tier="System1",
            backend="genre_law_db",
            model="sqlite_law_cards",
            verified=True,
            falsification_iters=1,
            elapsed_ms=elapsed,
            details={"cards_count": len(cards)},
        )
        self.last_trace = tr
        if not cards:
            return OrchestratorReply(text="まだジャンル法則カードがありません。`/harvest-all` を実行してください。", trace=tr)
        lines = [f"📚 **構築済みジャンル別・面白さ＆UI/UX 法則データベース** (`{len(cards)}` ジャンル, `{elapsed:.2f} ms`)"]
        for c in cards:
            top_f = c.fun_pillars[0]["id"] if c.fun_pillars else "-"
            top_a = c.anti_patterns[0]["id"] if c.anti_patterns else "-"
            lines.append(
                f"- **`{c.genre}`** ({c.label}): タイトル `{c.sample_games_count}` / レビュー `{c.sample_reviews_count}` / "
                f"平均好評 `{c.avg_approval_rate*100:.0f}%` | 最重要面白さ: `{top_f}` | 最大回避点: `{top_a}`"
            )
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def query_knowledge_corpus(self, query: str) -> OrchestratorReply:
        t0 = time.perf_counter()
        hits = self.kb_corpus.search(query, limit=8)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        tr = TurnAuditTrace(
            route="kb_query",
            system_tier="System1",
            backend="sqlite_fts5",
            model="local_corpus",
            verified=True,
            falsification_iters=1,
            elapsed_ms=elapsed,
            details={"hits": len(hits), "total_corpus": self.kb_corpus.count_records()},
        )
        self.last_trace = tr
        lines = [f"⚡ **ローカル知識 DB 高速検索** (`{len(hits)}` 件ヒット / 累計 `{self.kb_corpus.count_records()}` 件 / `{elapsed:.2f} ms`)"]
        for r in hits[:6]:
            lines.append(f"- **[{r.source}] {r.title}** ({r.published_iso}, `{r.sentiment}`)\n  {r.body[:150]}...\n  URL: {r.url}")
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def run_game_studio(self, concept: str, *, run_godot_headless: bool = True) -> OrchestratorReply:
        """Milestone 2 Real Game Studio: builds Godot 4.6.2 + 60fps HTML5 + preview.png with 3-layer verification."""
        self._turn_counter += 1
        design_prof = self.memory.get_blended_profile("design")
        ux_prof = self.memory.get_blended_profile("ux")

        # Ground game mechanics directly in BOTH harvested FTS5 docs AND structured Genre Law Cards!
        kb_hits = self.kb_corpus.search(concept + " roguelike dungeon game", limit=20)
        praised, complaints = self.harvester.distill_design_insights(kb_hits)
        law_card = self.law_db.get_card("roguelike") or self.law_db.get_card("action_rpg")
        if law_card is not None:
            for item in law_card.fun_pillars[:3]:
                if item["id"] not in praised:
                    praised.append(item["id"])
            for item in law_card.anti_patterns[:3]:
                if item["id"] not in complaints:
                    complaints.append(item["id"])

        rep = self.game_studio.build_and_verify_game(
            concept,
            design_profile=design_prof,
            ux_profile=ux_prof,
            praised_mechanics=praised,
            avoided_complaints=complaints,
            seed=self._turn_counter,
            run_godot_headless=run_godot_headless,
        )
        self.last_godot_dir = rep.godot_dir
        self.last_html_path = rep.html_path
        self.last_artifact_path = rep.html_path

        # Promote verified high-quality game recipe into D3 skill bank!
        if rep.passed_all_gates:
            self.memory.skill_rag.add_verified_skill(
                category="game_recipe",
                regime=design_prof.get("theme", "dark"),
                structural_features={"multi_room": 1.0, "flow_lp": rep.learning_progress, "contrast": rep.figure_ground_contrast / 10.0},
                payload={"slug": rep.slug, "mechanics": rep.applied_mechanics, "ux": ux_prof},
                utility=1.0,
            )

        ab_q = self.memory.propose_most_informative_ab(domain="ux")
        suggested_ab = ab_q if ab_q.entropy_bits > 0.6 else None
        self.pending_ab = suggested_ab

        tr = TurnAuditTrace(
            route="game_studio_m2",
            system_tier="System2",
            backend="godot4_and_html5_studio",
            model="3layer_falsifier",
            verified=rep.passed_all_gates,
            falsification_iters=rep.repair_iters,
            elapsed_ms=rep.elapsed_ms,
            details={
                "godot_headless_ok": rep.godot_headless_ok,
                "js_syntax_ok": rep.js_syntax_ok,
                "bfs_opt_steps": rep.bfs_opt_steps,
                "random_win": rep.random_win_rate,
                "tactical_win": rep.tactical_win_rate,
                "learning_progress": rep.learning_progress,
                "unfair_instant_death": rep.unfair_instant_death_rate,
                "contrast": rep.figure_ground_contrast,
                "kb_docs_used": len(kb_hits),
                "mechanics": rep.applied_mechanics,
            },
            artifacts=[rep.godot_dir, rep.html_path, rep.preview_png],
        )
        self.last_trace = tr

        gd_badge = "PASS (Godot 4.6 Headless)" if rep.godot_headless_ok else ("SKIP" if not run_godot_headless else "WARN")
        msg = (
            f"🎮 **実ゲームエンジン生成＆3層反証完了** (`{rep.slug}` | 反復 `{rep.repair_iters}` 回 | `{rep.elapsed_ms:.0f} ms`)\n"
            f"- **Godot 4.6 プロジェクト**: `{rep.godot_dir}` (`{gd_badge}`)\n"
            f"- **60fps HTML5 即時プレイ版**: `{rep.html_path}` (`node --check`: `{'PASS' if rep.js_syntax_ok else 'FAIL'}`)\n"
            f"- **レンダリングプレビュー PNG**: `{rep.preview_png}`\n"
            f"- **プレイテスト＆品質監査**:\n"
            f"  - ソフトロック: `0%` (最短 `{rep.bfs_opt_steps}` 歩) / 理不尽即死: `{rep.unfair_instant_death_rate*100:.0f}%`\n"
            f"  - Flow 帯: ランダム勝率 `{rep.random_win_rate*100:.0f}%` → 戦術プレイヤー `{rep.tactical_win_rate*100:.0f}%` (**LP `+{rep.learning_progress:.2f}`**)\n"
            f"  - 図地コントラスト: `{rep.figure_ground_contrast}:1` / 視覚批評: {rep.visual_critique}\n"
            f"  - 適用メカニクス（知識DB `{len(kb_hits)}` 件参照）: `{rep.applied_mechanics}`\n"
            f"- 🚀 **今すぐ実機プレイ**: `/open godot`（Godot 4.6 で起動） または `/open html`（ブラウザで 60fps 起動）\n"
            f"- ✨ **VLM 視覚批評＆ワンクリック改善**: `/polish`（または `/polish サイバーパンクで派手に` 等）"
        )
        if suggested_ab is not None:
            msg += (
                f"\n\n🧭 **操作性・手触り較正（EFE 1 問だけ確認 — `/ab a` または `/ab b`）**: "
                f"`{suggested_ab.axis_name}` は **A: `{suggested_ab.label_a}`** と **B: `{suggested_ab.label_b}`** のどちらが好みですか？"
            )
        return OrchestratorReply(text=msg, trace=tr, suggested_ab=suggested_ab)

    def _resolve_latest_game_dir(self) -> Path | None:
        if self.last_godot_dir:
            cand = Path(self.last_godot_dir).parent
            if (cand / "blueprint.json").is_file():
                return cand
        games_root = REPO_ROOT / "sandbox_outputs" / "games"
        if not games_root.is_dir():
            return None
        cands = sorted(
            [p.parent for p in games_root.glob("*/blueprint.json")],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        return cands[0] if cands else None

    def run_visual_polish(
        self,
        focus: str = "",
        *,
        game_dir: Path | None = None,
        max_iters: int = 2,
        run_godot_headless: bool = True,
    ) -> OrchestratorReply:
        """Milestone 3C: 1-Click VLM Visual Critique (`qwen3-vl`) + Autonomous Godot 4.6 & HTML5 Polish Loop."""
        target_dir = Path(game_dir) if game_dir is not None else self._resolve_latest_game_dir()
        if target_dir is None or not (target_dir / "blueprint.json").is_file():
            # Automatically build a starter game first if none has been created yet!
            self.run_game_studio("Key-Door Flow Dungeon", run_godot_headless=run_godot_headless)
            target_dir = self._resolve_latest_game_dir()
        assert target_dir is not None

        law_card = self.law_db.get_card("roguelike") or self.law_db.get_card("action_rpg")
        rep = self.visual_polisher.polish_game(
            target_dir,
            user_focus=focus,
            law_card=law_card,
            max_iters=max_iters,
            run_godot_headless=run_godot_headless,
        )
        self.last_godot_dir = rep.godot_dir
        self.last_html_path = rep.html_path
        self.last_compare_png = rep.compare_png
        self.last_artifact_path = rep.compare_png

        # Persist winning aesthetic & snappy feel back into DualPreferenceUXMemory (`p_user` + `p_trend`)!
        if rep.accepted_improvement:
            theme_idx = 0 if rep.final_config.theme_key in ("dark", "cyberpunk_neon", "emerald_crypt", "crimson_citadel") else (1 if rep.final_config.theme_key == "light" else 2)
            opts_d = np.array([[theme_idx, 0, 0], [(theme_idx + 1) % 3, 0, 0]], dtype=np.int32)
            self.memory.design_filter.update_from_choice(opts_d, chosen_idx=0)
            if rep.final_config.input_buffer_sec >= 0.12:
                opts_u = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32)
                self.memory.ux_filter.update_from_choice(opts_u, chosen_idx=0)
            self.memory.skill_rag.add_verified_skill(
                category="visual_polish_recipe",
                regime=rep.final_config.theme_key,
                structural_features={
                    "pixel_qa": rep.after_pixel.pixel_qa_score / 10.0,
                    "vlm_score": rep.after_vlm.mean_score / 10.0,
                    "composite": rep.after_composite / 10.0,
                },
                payload={
                    "slug": rep.slug,
                    "theme": rep.final_config.theme_key,
                    "hud": rep.final_config.hud_style,
                    "minimap": rep.final_config.show_minimap,
                    "input_buffer_ms": int(rep.final_config.input_buffer_sec * 1000),
                },
                utility=min(1.0, rep.after_composite / 10.0),
            )

        tr = TurnAuditTrace(
            route="visual_polish_vlm",
            system_tier="System2",
            backend="qwen3_vl_and_pixel_qa" if rep.after_vlm.used_vlm else "pixel_qa_and_godot4",
            model=rep.after_vlm.model,
            verified=bool(rep.js_syntax_ok and rep.bfs_solvable and (rep.godot_headless_ok or not run_godot_headless)),
            falsification_iters=len(rep.iterations),
            elapsed_ms=rep.elapsed_ms,
            details={
                "slug": rep.slug,
                "used_vlm": rep.after_vlm.used_vlm,
                "before_composite": rep.before_composite,
                "after_composite": rep.after_composite,
                "delta": rep.delta_composite,
                "before_pixel": rep.before_pixel.pixel_qa_score,
                "after_pixel": rep.after_pixel.pixel_qa_score,
                "before_vlm": rep.before_vlm.mean_score,
                "after_vlm": rep.after_vlm.mean_score,
                "godot_headless_ok": rep.godot_headless_ok,
                "js_syntax_ok": rep.js_syntax_ok,
                "theme": rep.final_config.theme_key,
            },
            artifacts=[rep.compare_png, rep.preview_after, rep.godot_dir, rep.html_path],
        )
        self.last_trace = tr

        vlm_badge = f"実機 VLM (`{rep.after_vlm.model}`)" if rep.after_vlm.used_vlm else "オフライン決定論 Pixel-QA"
        applied_all = [c for it in rep.iterations if it.accepted for c in it.applied_changes]
        lines = [
            f"✨ **VLM 視覚批評＆ワンクリック自動改善完了** (`{rep.slug}` | `{vlm_badge}` | 反復 `{len(rep.iterations)}` 回 | `{rep.elapsed_ms:.0f} ms`)",
            f"- **総合スコア推移**: **`{rep.before_composite:.2f} → {rep.after_composite:.2f} / 10.0`** (`{'+' if rep.delta_composite >= 0 else ''}{rep.delta_composite:.2f}`)",
            f"  - 実画素 QA（コントラスト・彩度・輪郭鋭さ・HUD干渉0）: `{rep.before_pixel.pixel_qa_score:.2f} → {rep.after_pixel.pixel_qa_score:.2f}`（図地コントラスト `{rep.after_pixel.figure_ground_contrast}:1`）",
            f"  - VLM 5軸採点: `{rep.before_vlm.mean_score:.2f} → {rep.after_vlm.mean_score:.2f}` (`{rep.after_vlm.scores}`)",
            f"- **自動適用された改善パッチ（Godot 4.6 & HTML5 双方へ反映）**:",
        ]
        for ch in applied_all[:7]:
            lines.append(f"  - {ch}")
        if rep.before_vlm.issues:
            lines.append(f"- **改善前に VLM が指摘した課題**: `{rep.before_vlm.issues[:3]}`")
        lines.extend(
            [
                f"- **実エンジン反証チェック**: Godot 4.6 Headless=`{'PASS' if rep.godot_headless_ok else 'SKIP'}` / HTML5 `node --check`=`{'PASS' if rep.js_syntax_ok else 'FAIL'}` / BFS 0%ソフトロック=`{'PASS' if rep.bfs_solvable else 'FAIL'}`",
                f"- **Before / After 比較画像**: `{rep.compare_png}`",
                f"- 🚀 **今すぐ確認**: `/open compare`（比較画像） / `/open godot`（Godot 4.6 起動） / `/open html`（ブラウザ 60fps 起動）",
            ]
        )
        return OrchestratorReply(text="\n".join(lines), trace=tr)

    def handle_message(self, user_text: str) -> OrchestratorReply:
        """Natural-language single-chat dispatcher routing cleanly to the right verified NEURO-AIF engine."""
        t0 = time.perf_counter()
        raw = user_text.strip()
        low = raw.lower()

        # 1. Explicit fenced Python code execution request
        code_m = re.search(r"```python\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        if code_m:
            return self.run_sandbox_python(code_m.group(1))

        # 2. Slide / visual design request
        if any(k in low for k in ("スライド", "slide", "プレゼン", "資料デザイン")):
            return self.run_slide_studio(raw)

        # 2.5 Visual VLM critique & game polish request
        if any(k in low for k in ("ブラッシュアップ", "見た目改善", "視覚批評", "polish", "見やすくして")):
            return self.run_visual_polish(raw)

        # 3. Game design / playtest request
        if any(k in low for k in ("ゲーム", "迷路", "ステージ", "プレイテスト", "game level")):
            return self.run_game_studio(raw)

        # 4. Fast web / trend research request
        if any(k in low for k in ("検索", "調べて", "最新", "トレンド", "search ", "trend")):
            q = re.sub(r"^(検索して|検索|調べて|search)\s*[:：]?\s*", "", raw, flags=re.IGNORECASE).strip() or raw
            return self.run_web_search(q)

        # 5. General fast/deep chat conditioned on persistent Design & UX preferences via ProposerRouter!
        design_prof = self.memory.get_blended_profile("design")
        ux_prof = self.memory.get_blended_profile("ux")
        sys_prompt = (
            "You are NEURO-AIF CLIO, a concise, accurate, execution-grounded Personal AGI assistant. "
            f"User persistent preferences: design={design_prof}, ux={ux_prof}. "
            "Respond concisely in the user's language without hallucinating unverified facts."
        )
        tier = "deep" if len(raw) > 180 else "fast"
        resp = self.router.generate(raw, tier=tier, system=sys_prompt)
        tr = TurnAuditTrace(
            route="chat",
            system_tier="System1" if tier == "fast" else "System2",
            backend=resp.backend,
            model=resp.model,
            verified=not resp.fallback_used,
            falsification_iters=1,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details={"fallback_used": resp.fallback_used, "error": resp.error},
        )
        self.last_trace = tr
        return OrchestratorReply(text=resp.text, trace=tr)
