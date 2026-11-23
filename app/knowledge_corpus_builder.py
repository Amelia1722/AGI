"""Personal AGI Milestone 3A — Large-Scale Multi-Genre Knowledge Crawler & Fun/UI/UX Law Database (`app/knowledge_corpus_builder.py`).

Batch-harvests hundreds of real Steam titles, positive & negative Steam player reviews (with approval scores),
Google News 2026 articles, YouTube official game-design/Godot RSS feeds, and Hacker News discussions across
10 core game & UX genres into local SQLite FTS5 (`clio_knowledge.db`), and distills persistent
**Genre Fun / UI / UX / Anti-Pattern Law Cards** (`genre_law_cards` table, zero `pickle`!).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.knowledge_harvester import (
    DEFAULT_KB_PATH,
    KnowledgeHarvester,
    KnowledgeRecord,
    LocalKnowledgeCorpus,
    _HTTP_HEADERS,
    _make_id,
)

# 10 Core Genres: genre_key -> (display_ja, steam_terms, news_query)
GENRE_TAXONOMY: dict[str, dict[str, Any]] = {
    "roguelike": {
        "label": "ローグライク / Roguelike",
        "steam_terms": ["roguelike", "ローグライク"],
        "news_query": "ローグライク ゲーム トレンド",
    },
    "action_rpg": {
        "label": "アクションRPG / Action RPG",
        "steam_terms": ["action rpg", "アクションRPG"],
        "news_query": "アクションRPG インディーゲーム",
    },
    "deckbuilder": {
        "label": "デッキ構築 / Deckbuilder",
        "steam_terms": ["deckbuilder", "デッキ構築"],
        "news_query": "デッキ構築 ローグライク",
    },
    "metroidvania": {
        "label": "メトロイドヴァニア / Metroidvania",
        "steam_terms": ["metroidvania", "メトロイドヴァニア"],
        "news_query": "メトロイドヴァニア インディー",
    },
    "bullet_heaven": {
        "label": "サバイバー系 / Bullet Heaven",
        "steam_terms": ["survivors", "bullet heaven"],
        "news_query": "ヴァンサバ系 ローグライト",
    },
    "puzzle": {
        "label": "パズル / Puzzle",
        "steam_terms": ["puzzle", "パズル"],
        "news_query": "パズルゲーム 評価 インディー",
    },
    "strategy_tactics": {
        "label": "戦略・タクティクス / Strategy & Tactics",
        "steam_terms": ["tactics", "ターン制 戦略"],
        "news_query": "戦略シミュレーション タクティクス ゲーム",
    },
    "horror_atmos": {
        "label": "ホラー・雰囲気重視 / Indie Horror",
        "steam_terms": ["indie horror", "ホラー"],
        "news_query": "インディー ホラーゲーム 話題",
    },
    "cozy_sim": {
        "label": "スローライフ・経営 / Cozy Sim",
        "steam_terms": ["cozy", "farming sim"],
        "news_query": "スローライフ 経営シミュレーション ゲーム",
    },
    "ui_ux_design": {
        "label": "ゲームUI/UX・操作性 / Game UI & UX",
        "steam_terms": ["indie game", "godot"],
        "news_query": "ゲーム UI UX 操作性 デザイン",
    },
}

# Expanded official YouTube game design & dev channels (all public Atom RSS feeds)
EXPANDED_YOUTUBE_CHANNELS: tuple[tuple[str, str], ...] = (
    ("GMTK", "UCqJ-Xo29CKyLTjn6z2XwYAw"),
    ("GDC", "UC0JB7TSe49lg56u6qH8y_MQ"),
    ("Brackeys", "UCYbK_tjZ2OrIZFBvU6CCMiA"),
    ("GDQuest", "UCxboW7x0jZqFdvMdCFKTMsQ"),
    ("SakuraiGameDev", "UCv1DvRY5PyHHt3KN9ghunuw"),
    ("GameDevGuide", "UCR35rzd4LLomtQout93gi0w"),
)

# 18-Dimension Structured Law Signal Taxonomy (Fun Pillars / UX Rules / Anti-Patterns)
FUN_PILLAR_SIGNALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("snappy_dash_and_dodge", "高レスポンスなダッシュ・回避アクション", ("dash", "dodge", "ダッシュ", "回避", "爽快", "スピード", "fast-paced", "agile")),
    ("synergy_builds_and_upgrades", "ビルド構築・シナジー・遺物強化の気持ちよさ", ("build", "synergy", "upgrade", "combo", "ビルド", "シナジー", "強化", "コンボ", "遺物", "relic", "deck", "カード")),
    ("juice_hitstop_and_feedback", "ヒットストップ・演出・打撃感（Game Feel / Juice）", ("juice", "hitstop", "feel", "impact", "satisfying", "手触り", "打撃感", "演出", "気持ちいい", "爽快感")),
    ("clear_enemy_telegraphing", "敵攻撃の明確な予兆・学習可能なパターン設計", ("telegraph", "readable", "pattern", "fair", "予兆", "視認性", "パターン", "理不尽でない", "見切り")),
    ("procedural_room_variety", "周回ごとの変化・高いリプレイ性・中毒性", ("procedural", "replay", "addictive", "run", "ランダム", "周回", "中毒性", "もう一回", "リプレイ")),
    ("meta_progression_and_unlocks", "永続アンロック・成長実感のテンポ設計", ("unlock", "progression", "meta", "growth", "アンロック", "成長", "解放", "やり込み")),
    ("risk_reward_choices", "リスクとリターンの意味ある意思決定", ("risk", "reward", "choice", "decision", "strategy", "選択", "駆け引き", "判断", "戦略")),
    ("strong_atmosphere_and_audio", "没入感のあるアート統一・BGM・効果音", ("atmosphere", "music", "soundtrack", "art", "pixel", "雰囲気", "音楽", "BGM", "ドット絵", "世界観")),
)

UX_RULE_SIGNALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("tight_controls_and_60fps", "遅延のない操作性・滑らかな60fps挙動", ("responsive", "controls", "smooth", "60fps", "操作性", "快適", "レスポンス", "サクサク")),
    ("clean_readable_hud_and_fonts", "視認性の高いHUD・読みやすいフォントとコントラスト", ("ui", "hud", "readable", "clean", "interface", "見やすい", "UI", "わかりやすい", "整理")),
    ("fast_onboarding_zero_friction", "開始数分で理解できる直感的な導入・テンポ", ("intuitive", "easy to learn", "tutorial", "accessible", "直感的", "すぐ遊べる", "テンポが良い", "シンプル")),
    ("meaningful_visual_feedback", "状態変化が即座に伝わる視覚・音フィードバック", ("feedback", "clarity", "visual", "animation", "エフェクト", "アニメーション", "分かりやすい")),
)

ANTI_PATTERN_SIGNALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("avoid_unfair_instant_death", "理不尽な即死・初見殺し・運任せの理不尽ダメージを排除", ("unfair", "cheap", "one-shot", "rng", "bullshit", "理不尽", "即死", "初見殺し", "運ゲー", "クソ")),
    ("avoid_cluttered_low_visibility", "画面のごちゃつき・弾/敵と背景の同化（視認性低下）を排除", ("clutter", "hard to see", "visibility", "messy", "見にくい", "見づらい", "ごちゃごちゃ", "分かりにくい", "視認性")),
    ("avoid_repetitive_slow_pacing", "単調な作業感・中だるみ・長すぎる待ち時間を排除", ("repetitive", "boring", "grind", "slow", "tedious", "単調", "作業", "だるい", "テンポが悪い", "飽きる")),
    ("avoid_clunky_controls", "もっさり挙動・入力遅延・意図通りに動かない操作性を排除", ("clunky", "unresponsive", "stiff", "awkward", "lag", "操作しづらい", "もっさり", "操作性", "反応が悪い")),
    ("avoid_bad_ui_and_tiny_text", "小さい文字・説明不足・使いづらいメニューUIを排除", ("bad ui", "small text", "confusing menu", "翻訳", "文字が小さ", "UIが使いにく", "説明不足")),
    ("avoid_poor_balance_or_bugs", "極端な難易度スパイク・ソフトロック・進行不能バグを排除", ("bug", "crash", "softlock", "broken", "balance", "バグ", "フリーズ", "詰み", "バランスが悪い", "進行不能")),
)


@dataclass
class GenreLawCard:
    genre: str
    label: str
    updated_iso: str
    sample_games_count: int
    sample_reviews_count: int
    avg_approval_rate: float
    top_hits: list[dict[str, Any]] = field(default_factory=list)
    fun_pillars: list[dict[str, Any]] = field(default_factory=list)
    ux_design_rules: list[dict[str, Any]] = field(default_factory=list)
    anti_patterns: list[dict[str, Any]] = field(default_factory=list)
    trend_keywords: list[str] = field(default_factory=list)


@dataclass
class MultiGenreHarvestReport:
    genres_crawled: list[str]
    total_fetched: int
    total_inserted_new: int
    corpus_total_records: int
    law_cards_updated: int
    per_genre_counts: dict[str, int]
    elapsed_sec: float


class GenreLawDatabase:
    """Persistent SQLite store for distilled Genre Fun / UI / UX / Anti-Pattern Law Cards (zero `pickle`)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_KB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_table(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS genre_law_cards (
                    genre TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    updated_iso TEXT NOT NULL,
                    sample_games_count INTEGER NOT NULL,
                    sample_reviews_count INTEGER NOT NULL,
                    avg_approval_rate REAL NOT NULL,
                    top_hits_json TEXT NOT NULL,
                    fun_pillars_json TEXT NOT NULL,
                    ux_design_rules_json TEXT NOT NULL,
                    anti_patterns_json TEXT NOT NULL,
                    trend_keywords_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_card(self, card: GenreLawCard) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO genre_law_cards VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card.genre,
                    card.label,
                    card.updated_iso,
                    int(card.sample_games_count),
                    int(card.sample_reviews_count),
                    float(card.avg_approval_rate),
                    json.dumps(card.top_hits, ensure_ascii=False),
                    json.dumps(card.fun_pillars, ensure_ascii=False),
                    json.dumps(card.ux_design_rules, ensure_ascii=False),
                    json.dumps(card.anti_patterns, ensure_ascii=False),
                    json.dumps(card.trend_keywords, ensure_ascii=False),
                ),
            )
            conn.commit()

    def get_card(self, genre: str) -> GenreLawCard | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM genre_law_cards WHERE genre = ?", (genre,)).fetchone()
        if row is None:
            return None
        return self._row_to_card(row)

    def list_cards(self) -> list[GenreLawCard]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM genre_law_cards ORDER BY sample_reviews_count DESC, genre ASC").fetchall()
        return [self._row_to_card(r) for r in rows]

    @staticmethod
    def _row_to_card(row: tuple[Any, ...]) -> GenreLawCard:
        return GenreLawCard(
            genre=str(row[0]),
            label=str(row[1]),
            updated_iso=str(row[2]),
            sample_games_count=int(row[3]),
            sample_reviews_count=int(row[4]),
            avg_approval_rate=float(row[5]),
            top_hits=json.loads(str(row[6])),
            fun_pillars=json.loads(str(row[7])),
            ux_design_rules=json.loads(str(row[8])),
            anti_patterns=json.loads(str(row[9])),
            trend_keywords=json.loads(str(row[10])),
        )


def synthesize_genre_law_card(
    genre: str,
    records: list[KnowledgeRecord],
    *,
    top_hits: list[dict[str, Any]] | None = None,
    approval_rates: list[float] | None = None,
) -> GenreLawCard:
    """Distill structured Fun / UI / UX / Anti-Pattern Laws with evidence counts & quotes from raw records."""
    meta = GENRE_TAXONOMY.get(genre, {"label": genre})
    n_games = sum(1 for r in records if r.source == "steam_store")
    n_revs = sum(1 for r in records if r.source == "steam_review")
    avg_app = round(sum(approval_rates) / len(approval_rates), 4) if approval_rates else 0.0

    def _tally(signals: tuple[tuple[str, str, tuple[str, ...]], ...], *, prefer_sent: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for code, desc_ja, cues in signals:
            score = 0
            evidence: list[str] = []
            for r in records:
                txt = (r.title + " " + r.body).lower()
                if any(c in txt for c in cues):
                    w = 2 if r.sentiment == prefer_sent else 1
                    score += w
                    if len(evidence) < 2:
                        evidence.append(f"{r.title}: {r.body[:90]}")
            if score > 0:
                out.append({"id": code, "rule_ja": desc_ja, "evidence_score": score, "examples": evidence})
        out.sort(key=lambda x: -int(x["evidence_score"]))
        return out[:6]

    fun_pillars = _tally(FUN_PILLAR_SIGNALS, prefer_sent="positive")
    ux_rules = _tally(UX_RULE_SIGNALS, prefer_sent="positive")
    anti_patterns = _tally(ANTI_PATTERN_SIGNALS, prefer_sent="negative")

    # Extract top recurring meaningful trend keywords (JA + EN)
    stop = {"steam", "game", "title", "price", "matching", "query", "review", "positive", "negative", "https", "free", "jpy", "metascore", "the", "and", "for", "with", "this", "that", "from", "have", "your", "are", "you", "ゲーム", "ローグライク"}
    kw_counts: dict[str, int] = {}
    for r in records:
        toks = re.findall(r"[a-zA-Z]{4,}|[\u30a0-\u30ff]{3,}|[\u4e00-\u9fff]{2,5}", r.title + " " + r.body)
        for tk in set(t.lower() for t in toks):
            if tk not in stop and not tk.isdigit():
                kw_counts[tk] = kw_counts.get(tk, 0) + 1
    top_kws = [k for k, _ in sorted(kw_counts.items(), key=lambda kv: -kv[1])[:10]]

    return GenreLawCard(
        genre=genre,
        label=str(meta["label"]),
        updated_iso=dt.date.today().isoformat(),
        sample_games_count=n_games,
        sample_reviews_count=n_revs,
        avg_approval_rate=avg_app,
        top_hits=(top_hits or [])[:6],
        fun_pillars=fun_pillars,
        ux_design_rules=ux_rules,
        anti_patterns=anti_patterns,
        trend_keywords=top_kws,
    )


class MultiGenreCorpusBuilder:
    """Large-scale multi-genre harvester building a deep local Steam/Review/YouTube/News/HN Law Database."""

    def __init__(
        self,
        *,
        corpus: LocalKnowledgeCorpus | None = None,
        law_db: GenreLawDatabase | None = None,
        timeout_sec: float = 5.0,
    ) -> None:
        self.corpus = corpus if corpus is not None else LocalKnowledgeCorpus()
        self.law_db = law_db if law_db is not None else GenreLawDatabase(db_path=self.corpus.db_path)
        self.harvester = KnowledgeHarvester(corpus=self.corpus, timeout_sec=timeout_sec)
        self.timeout_sec = float(timeout_sec)

    def _harvest_one_genre_live(
        self,
        client: httpx.Client,
        genre: str,
        *,
        steam_limit: int = 14,
        review_apps_per_genre: int = 5,
        reviews_per_side: int = 6,
    ) -> tuple[list[KnowledgeRecord], list[dict[str, Any]], list[float]]:
        meta = GENRE_TAXONOMY[genre]
        today = dt.date.today().isoformat()
        records: list[KnowledgeRecord] = []
        top_hits: list[dict[str, Any]] = []
        approval_rates: list[float] = []

        # 1. Steam Store titles across EN + JA terms
        seen_apps: set[int] = set()
        matched_apps: list[tuple[int, str]] = []
        for term in meta["steam_terms"]:
            try:
                r = client.get(
                    "https://store.steampowered.com/api/storesearch/",
                    params={"term": term, "l": "japanese", "cc": "JP"},
                )
                if r.status_code != 200:
                    continue
                for it in r.json().get("items", [])[:steam_limit]:
                    aid = int(it.get("id", 0))
                    name = str(it.get("name", "")).strip()
                    if aid <= 0 or not name or aid in seen_apps:
                        continue
                    seen_apps.add(aid)
                    price = it.get("price", {})
                    price_s = f"{price.get('final', 0)//100} JPY" if isinstance(price, dict) and price.get("final") else "Free/TBD"
                    url = f"https://store.steampowered.com/app/{aid}/"
                    records.append(
                        KnowledgeRecord(
                            record_id=_make_id("steam_store", url, f"{genre}:{name}"),
                            source="steam_store",
                            title=f"[Steam:{genre}] {name}",
                            body=f"Steam {genre} title '{name}' (price: {price_s}, metascore: {it.get('metascore') or 'N/A'}).",
                            url=url,
                            published_iso=today,
                            reliability=0.90,
                            tags=["steam", genre, term],
                            sentiment="neutral",
                        )
                    )
                    matched_apps.append((aid, name))
            except Exception:
                pass

        # 2. Deep Steam player reviews (BOTH positive & negative!) + real approval summary for top matched apps
        for aid, name in matched_apps[:review_apps_per_genre]:
            app_approval: float | None = None
            app_desc: str = ""
            for f_type, sent in (("positive", "positive"), ("negative", "negative")):
                try:
                    rr = client.get(
                        f"https://store.steampowered.com/appreviews/{aid}",
                        params={
                            "json": 1,
                            "language": "all",
                            "filter": "all",
                            "review_type": f_type,
                            "num_per_page": reviews_per_side,
                        },
                    )
                    if rr.status_code != 200:
                        continue
                    jdata = rr.json()
                    qsum = jdata.get("query_summary", {})
                    t_pos = int(qsum.get("total_positive", 0))
                    t_neg = int(qsum.get("total_negative", 0))
                    if app_approval is None and (t_pos + t_neg) > 0:
                        app_approval = round(t_pos / float(t_pos + t_neg), 4)
                        app_desc = str(qsum.get("review_score_desc", ""))
                        approval_rates.append(app_approval)
                    for idx, rev in enumerate(jdata.get("reviews", [])[:reviews_per_side]):
                        txt = re.sub(r"\s+", " ", str(rev.get("review", ""))).strip()[:360]
                        if len(txt) < 15:
                            continue
                        ts_u = int(rev.get("timestamp_created", 0))
                        pub = dt.date.fromtimestamp(ts_u).isoformat() if ts_u > 0 else today
                        url = f"https://store.steampowered.com/app/{aid}/#rev_{genre}_{f_type}_{idx}"
                        records.append(
                            KnowledgeRecord(
                                record_id=_make_id("steam_review", url, txt[:48]),
                                source="steam_review",
                                title=f"[Review:{f_type}:{genre}] {name}",
                                body=txt,
                                url=url,
                                published_iso=pub,
                                reliability=0.87,
                                tags=["steam_review", genre, f_type, name],
                                sentiment=sent,
                            )
                        )
                except Exception:
                    pass
            top_hits.append(
                {
                    "app_id": aid,
                    "name": name,
                    "approval_rate": app_approval if app_approval is not None else 0.0,
                    "score_desc": app_desc or "N/A",
                }
            )

        top_hits.sort(key=lambda x: -float(x["approval_rate"]))

        # 3. Fresh 2026 Google News RSS (JA) + Hacker News for this genre
        records.extend(self.harvester._fetch_google_news_rss(client, meta["news_query"], lang="ja"))
        records.extend(self.harvester._fetch_hacker_news(client, meta["steam_terms"][0]))

        return records, top_hits, approval_rates

    def _fetch_expanded_youtube_rss(self, client: httpx.Client) -> list[KnowledgeRecord]:
        import xml.etree.ElementTree as ET
        from app.knowledge_harvester import _parse_rfc_or_iso_date

        out: list[KnowledgeRecord] = []
        ns = {"atom": "http://www.w3.org/2005/Atom", "media": "http://search.yahoo.com/mrss/"}
        for ch_name, ch_id in EXPANDED_YOUTUBE_CHANNELS:
            try:
                r = client.get(f"https://www.youtube.com/feeds/videos.xml?channel_id={ch_id}")
                if r.status_code != 200:
                    continue
                root = ET.fromstring(r.text)
                for entry in root.findall("atom:entry", ns)[:8]:
                    title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
                    pub = _parse_rfc_or_iso_date(entry.findtext("atom:published", default="", namespaces=ns) or "")
                    link_el = entry.find("atom:link", ns)
                    link = link_el.attrib.get("href", "") if link_el is not None else ""
                    desc = (entry.findtext("media:group/media:description", default="", namespaces=ns) or "").strip()
                    desc = re.sub(r"\s+", " ", desc)[:280]
                    if not title:
                        continue
                    out.append(
                        KnowledgeRecord(
                            record_id=_make_id("youtube_rss", link, title),
                            source="youtube_rss",
                            title=f"[YouTube:{ch_name}] {title}",
                            body=desc or title,
                            url=link,
                            published_iso=pub,
                            reliability=0.86,
                            tags=["youtube", "gamedev", "ui_ux_design", ch_name],
                            sentiment="positive",
                        )
                    )
            except Exception:
                pass
        return out

    def harvest_all_genres(
        self,
        genres: list[str] | None = None,
        *,
        offline: bool = False,
        mock_by_genre: dict[str, list[KnowledgeRecord]] | None = None,
    ) -> MultiGenreHarvestReport:
        t0 = time.perf_counter()
        target_genres = [g for g in (genres or list(GENRE_TAXONOMY.keys())) if g in GENRE_TAXONOMY]
        if not target_genres:
            target_genres = list(GENRE_TAXONOMY.keys())

        total_fetched = 0
        total_inserted = 0
        per_genre_counts: dict[str, int] = {}
        cards_updated = 0

        if mock_by_genre is not None:
            for g in target_genres:
                recs = list(mock_by_genre.get(g, []))
                ins = self.corpus.upsert_records(recs)
                total_fetched += len(recs)
                total_inserted += ins
                per_genre_counts[g] = len(recs)
                card = synthesize_genre_law_card(g, recs, approval_rates=[0.91])
                self.law_db.upsert_card(card)
                cards_updated += 1
        elif not offline:
            with httpx.Client(timeout=self.timeout_sec, headers=_HTTP_HEADERS, follow_redirects=True) as client:
                # 1. Fetch YouTube curated design channels once in parallel with genres!
                with ThreadPoolExecutor(max_workers=4) as pool:
                    yt_fut = pool.submit(self._fetch_expanded_youtube_rss, client)
                    genre_futs = {
                        g: pool.submit(self._harvest_one_genre_live, client, g) for g in target_genres
                    }
                    try:
                        yt_recs = yt_fut.result(timeout=self.timeout_sec * 3)
                    except Exception:
                        yt_recs = []
                    if yt_recs:
                        total_fetched += len(yt_recs)
                        total_inserted += self.corpus.upsert_records(yt_recs)

                    for g, fut in genre_futs.items():
                        try:
                            recs, top_hits, approvals = fut.result(timeout=30.0)
                        except Exception:
                            recs, top_hits, approvals = [], [], []
                        # Include relevant YouTube design videos for ui_ux_design / general design grounding
                        all_for_card = list(recs) + (yt_recs if g == "ui_ux_design" else [])
                        ins = self.corpus.upsert_records(recs)
                        total_fetched += len(recs)
                        total_inserted += ins
                        per_genre_counts[g] = len(recs)
                        card = synthesize_genre_law_card(
                            g,
                            all_for_card,
                            top_hits=top_hits,
                            approval_rates=approvals,
                        )
                        self.law_db.upsert_card(card)
                        cards_updated += 1

        return MultiGenreHarvestReport(
            genres_crawled=target_genres,
            total_fetched=total_fetched,
            total_inserted_new=total_inserted,
            corpus_total_records=self.corpus.count_records(),
            law_cards_updated=cards_updated,
            per_genre_counts=per_genre_counts,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
