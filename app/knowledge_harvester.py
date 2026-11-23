"""Personal AGI Milestone 2 — Large-Scale Fresh Knowledge Harvester & Local SQLite FTS5 Corpus (`app/knowledge_harvester.py`).

Continuously harvests & indexes fresh real-world knowledge from official public JSON/RSS feeds into a
fast local SQLite FTS5 database (`sandbox_outputs/knowledge_corpus/clio_knowledge.db`, zero `pickle`):
1. **Steam Store Public API**: `storesearch` + `featuredcategories` (top sellers, new releases) + `appreviews`
   (real Japanese/English player praise AND negative complaints — crucial for game feel & UX design!).
2. **Google News RSS (JA + EN)**: fresh 2026 articles & gaming/tech trend signals.
3. **YouTube Official Atom RSS Feeds**: curated Game Design / Godot / Indie Dev channels (GMTK, GDC, Brackeys, etc.).
4. **Hacker News Algolia API (`search_by_date`)**: fresh developer & design discussions.

Automatically distills structured **Game Design Knowledge Cards** (core loops, praised game-feel features,
common player complaints, trending mechanics) so game & design generation is grounded in massive fresh data!
"""

from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import re
import sqlite3
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = REPO_ROOT / "sandbox_outputs" / "knowledge_corpus" / "clio_knowledge.db"

_HTTP_HEADERS: dict[str, str] = {
    "User-Agent": "NEURO-AIF-PersonalAGI/2.0 (https://github.com/Amelia1722/AGI)",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
}

# Curated public YouTube official Atom RSS feeds (Game Design / Godot / Indie Dev — 100% official XML feeds!)
_YOUTUBE_DESIGN_CHANNELS: tuple[tuple[str, str], ...] = (
    ("GMTK", "UCqJ-Xo29CKyLTjn6z2XwYAw"),
    ("GDC", "UC0JB7TSe49lg56u6qH8y_MQ"),
    ("Brackeys", "UCYbK_tjZ2OrIZFBvU6CCMiA"),
    ("GDQuest", "UCxboW7x0jZqFdvMdCFKTMsQ"),
)


@dataclass
class KnowledgeRecord:
    record_id: str
    source: str  # "steam_store" | "steam_review" | "google_news" | "youtube_rss" | "hacker_news"
    title: str
    body: str
    url: str
    published_iso: str
    reliability: float
    tags: list[str] = field(default_factory=list)
    sentiment: str = "neutral"  # "positive" | "negative" | "neutral"


@dataclass
class HarvestSummary:
    topic: str
    fetched_count: int
    inserted_new: int
    total_corpus_size: int
    sources_breakdown: dict[str, int]
    praised_mechanics: list[str]
    player_complaints: list[str]
    top_titles: list[str]
    elapsed_ms: float


def _parse_rfc_or_iso_date(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return dt.date.today().isoformat()
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return s[:10]
    try:
        parsed = email.utils.parsedate_to_datetime(s)
        return parsed.date().isoformat()
    except Exception:
        return dt.date.today().isoformat()


def _make_id(source: str, url: str, title: str) -> str:
    return hashlib.sha256(f"{source}|{url}|{title}".encode("utf-8")).hexdigest()[:16]


class LocalKnowledgeCorpus:
    """Fast local SQLite FTS5 knowledge base storing harvested Steam/News/YouTube/HN records (< 5 ms query!)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_KB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    url TEXT NOT NULL,
                    published_iso TEXT NOT NULL,
                    reliability REAL NOT NULL,
                    tags TEXT NOT NULL,
                    sentiment TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS records_fts
                USING fts5(record_id UNINDEXED, title, body, tags, tokenize='unicode61')
                """
            )
            conn.commit()

    def upsert_records(self, records: list[KnowledgeRecord]) -> int:
        inserted = 0
        with closing(self._connect()) as conn:
            for r in records:
                cur = conn.execute("SELECT 1 FROM records WHERE record_id = ?", (r.record_id,))
                exists = cur.fetchone() is not None
                tags_s = ",".join(r.tags)
                if not exists:
                    conn.execute(
                        "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (r.record_id, r.source, r.title, r.body, r.url, r.published_iso, float(r.reliability), tags_s, r.sentiment),
                    )
                    conn.execute(
                        "INSERT INTO records_fts (record_id, title, body, tags) VALUES (?, ?, ?, ?)",
                        (r.record_id, r.title, r.body, tags_s),
                    )
                    inserted += 1
            conn.commit()
        return inserted

    def count_records(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM records").fetchone()
            return int(row[0]) if row else 0

    def search(self, query: str, *, limit: int = 12) -> list[KnowledgeRecord]:
        """Instant FTS5 + substring fallback search ordered by recency & reliability (< 5 ms)."""
        toks = [t for t in re.findall(r"[a-zA-Z0-9_]{2,}|[\u3040-\u9fff]{2,}", query) if len(t) >= 2]
        rows: list[tuple[Any, ...]] = []
        with closing(self._connect()) as conn:
            if toks:
                fts_q = " OR ".join(f'"{t}"' for t in toks[:6])
                try:
                    rows = conn.execute(
                        """
                        SELECT r.record_id, r.source, r.title, r.body, r.url, r.published_iso, r.reliability, r.tags, r.sentiment
                        FROM records_fts f
                        JOIN records r ON r.record_id = f.record_id
                        WHERE records_fts MATCH ?
                        ORDER BY r.published_iso DESC, r.reliability DESC
                        LIMIT ?
                        """,
                        (fts_q, int(limit)),
                    ).fetchall()
                except Exception:
                    rows = []
            if not rows and toks:
                like = f"%{toks[0]}%"
                rows = conn.execute(
                    """
                    SELECT record_id, source, title, body, url, published_iso, reliability, tags, sentiment
                    FROM records
                    WHERE title LIKE ? OR body LIKE ? OR tags LIKE ?
                    ORDER BY published_iso DESC, reliability DESC
                    LIMIT ?
                    """,
                    (like, like, like, int(limit)),
                ).fetchall()
            if not rows:
                rows = conn.execute(
                    """
                    SELECT record_id, source, title, body, url, published_iso, reliability, tags, sentiment
                    FROM records
                    ORDER BY published_iso DESC, reliability DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()

        return [
            KnowledgeRecord(
                record_id=str(row[0]),
                source=str(row[1]),
                title=str(row[2]),
                body=str(row[3]),
                url=str(row[4]),
                published_iso=str(row[5]),
                reliability=float(row[6]),
                tags=[t for t in str(row[7]).split(",") if t],
                sentiment=str(row[8]),
            )
            for row in rows
        ]


# ---------------------------------------------------------------------------
# Live Multi-Source Harvester (Steam + Steam Reviews + Google News + YouTube + HN)
# ---------------------------------------------------------------------------


_MECHANIC_SIGNALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("snappy_dash_and_dodge", ("dash", "dodge", "ダッシュ", "回避", "爽快", "スピード", "fast-paced")),
    ("synergy_builds_and_upgrades", ("build", "synergy", "upgrade", "ビルド", "シナジー", "強化", "遺物", "relic", "deck")),
    ("juice_hitstop_and_feedback", ("juice", "hitstop", "feel", "impact", "手触り", "打撃感", "演出", "エフェクト")),
    ("clear_enemy_telegraphing", ("telegraph", "readable", "pattern", "予兆", "視認性", "パターン", "見やすい")),
    ("procedural_room_variety", ("procedural", "dungeon", "replay", "ランダム生成", "ダンジョン", "周回", "中毒性")),
    ("tight_controls_and_60fps", ("responsive", "controls", "smooth", "操作性", "快適", "レスポンス", "滑らか")),
)

_COMPLAINT_SIGNALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("avoid_unfair_instant_death", ("unfair", "cheap", "one-shot", "理不尽", "即死", "初見殺し", "運ゲー")),
    ("avoid_cluttered_low_visibility", ("clutter", "hard to see", "visibility", "見にくい", "見づらい", "ごちゃごちゃ", "画面が見づらい")),
    ("avoid_repetitive_slow_pacing", ("repetitive", "boring", "slow", "単調", "テンポが悪い", "作業", "だるい")),
    ("avoid_clunky_controls", ("clunky", "unresponsive", "input lag", "操作しづらい", "もっさり", "操作性悪")),
)


class KnowledgeHarvester:
    """Harvests fresh Steam, Google News, YouTube RSS, and Hacker News data into LocalKnowledgeCorpus."""

    def __init__(self, corpus: LocalKnowledgeCorpus | None = None, *, timeout_sec: float = 4.5) -> None:
        self.corpus = corpus if corpus is not None else LocalKnowledgeCorpus()
        self.timeout_sec = float(timeout_sec)

    def _fetch_steam_store_and_reviews(self, client: httpx.Client, topic: str, *, max_review_apps: int = 4) -> list[KnowledgeRecord]:
        out: list[KnowledgeRecord] = []
        today = dt.date.today().isoformat()
        # Map Japanese common search keywords to effective Steam search term as well
        search_terms = [topic]
        if "ローグライク" in topic:
            search_terms.append("roguelike")
        elif "ダンジョン" in topic:
            search_terms.append("dungeon")

        app_ids: list[tuple[int, str]] = []
        seen_ids: set[int] = set()
        for term in search_terms[:2]:
            try:
                r = client.get(
                    "https://store.steampowered.com/api/storesearch/",
                    params={"term": term, "l": "japanese", "cc": "JP"},
                )
                if r.status_code != 200:
                    continue
                for it in r.json().get("items", [])[:12]:
                    aid = int(it.get("id", 0))
                    if aid <= 0 or aid in seen_ids:
                        continue
                    seen_ids.add(aid)
                    name = str(it.get("name", ""))
                    price = it.get("price", {})
                    price_s = f"{price.get('final', 0)//100} JPY" if isinstance(price, dict) and price.get("final") else "Free/TBD"
                    meta = it.get("metascore", "")
                    url = f"https://store.steampowered.com/app/{aid}/"
                    body = f"Steam title '{name}' (price: {price_s}, metascore: {meta or 'N/A'}) matching query '{term}'."
                    out.append(
                        KnowledgeRecord(
                            record_id=_make_id("steam_store", url, name),
                            source="steam_store",
                            title=f"[Steam] {name}",
                            body=body,
                            url=url,
                            published_iso=today,
                            reliability=0.90,
                            tags=["steam", "game", term],
                            sentiment="neutral",
                        )
                    )
                    app_ids.append((aid, name))
            except Exception:
                pass

        # Also pull current Steam Top Sellers / New Releases for fresh 2026 market pulse!
        try:
            rf = client.get("https://store.steampowered.com/api/featuredcategories/", params={"l": "japanese", "cc": "JP"})
            if rf.status_code == 200:
                fdata = rf.json()
                for cat in ("top_sellers", "new_releases"):
                    for it in fdata.get(cat, {}).get("items", [])[:6]:
                        aid = int(it.get("id", 0))
                        name = str(it.get("name", ""))
                        if not name or aid <= 0:
                            continue
                        url = f"https://store.steampowered.com/app/{aid}/"
                        out.append(
                            KnowledgeRecord(
                                record_id=_make_id("steam_store", url, f"{cat}:{name}"),
                                source="steam_store",
                                title=f"[Steam {cat}] {name}",
                                body=f"Currently trending on Steam {cat}: {name} (discount {it.get('discount_percent', 0)}%).",
                                url=url,
                                published_iso=today,
                                reliability=0.92,
                                tags=["steam", cat, "trend"],
                                sentiment="positive",
                            )
                        )
        except Exception:
            pass

        # Pull real Steam player reviews (both positive & negative!) for top matched titles!
        for aid, name in app_ids[:max_review_apps]:
            for f_type, sent in (("positive", "positive"), ("negative", "negative")):
                try:
                    rr = client.get(
                        f"https://store.steampowered.com/appreviews/{aid}",
                        params={
                            "json": 1,
                            "language": "all",
                            "filter": "recent",
                            "review_type": f_type,
                            "num_per_page": 3,
                        },
                    )
                    if rr.status_code != 200:
                        continue
                    for idx, rev in enumerate(rr.json().get("reviews", [])[:3]):
                        txt = re.sub(r"\s+", " ", str(rev.get("review", ""))).strip()[:320]
                        if len(txt) < 12:
                            continue
                        ts_u = int(rev.get("timestamp_created", 0))
                        pub = dt.date.fromtimestamp(ts_u).isoformat() if ts_u > 0 else today
                        url = f"https://store.steampowered.com/app/{aid}/#review_{f_type}_{idx}"
                        out.append(
                            KnowledgeRecord(
                                record_id=_make_id("steam_review", url, txt[:40]),
                                source="steam_review",
                                title=f"[Steam {f_type} review] {name}",
                                body=txt,
                                url=url,
                                published_iso=pub,
                                reliability=0.86,
                                tags=["steam_review", f_type, name],
                                sentiment=sent,
                            )
                        )
                except Exception:
                    pass
        return out

    def _fetch_google_news_rss(self, client: httpx.Client, topic: str, *, lang: str = "ja") -> list[KnowledgeRecord]:
        out: list[KnowledgeRecord] = []
        q_enc = urllib.parse.quote(topic)
        if lang == "ja":
            url = f"https://news.google.com/rss/search?q={q_enc}&hl=ja&gl=JP&ceid=JP:ja"
        else:
            url = f"https://news.google.com/rss/search?q={q_enc}&hl=en-US&gl=US&ceid=US:en"
        try:
            r = client.get(url)
            if r.status_code != 200:
                return []
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = _parse_rfc_or_iso_date(item.findtext("pubDate") or "")
                desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
                desc = re.sub(r"\s+", " ", desc)[:280]
                if not title:
                    continue
                out.append(
                    KnowledgeRecord(
                        record_id=_make_id("google_news", link, title),
                        source="google_news",
                        title=title,
                        body=desc or title,
                        url=link,
                        published_iso=pub,
                        reliability=0.84,
                        tags=["news", lang, topic],
                        sentiment="neutral",
                    )
                )
        except Exception:
            pass
        return out

    def _fetch_youtube_design_rss(self, client: httpx.Client) -> list[KnowledgeRecord]:
        out: list[KnowledgeRecord] = []
        ns = {"atom": "http://www.w3.org/2005/Atom", "media": "http://search.yahoo.com/mrss/"}
        for ch_name, ch_id in _YOUTUBE_DESIGN_CHANNELS:
            try:
                r = client.get(f"https://www.youtube.com/feeds/videos.xml?channel_id={ch_id}")
                if r.status_code != 200:
                    continue
                root = ET.fromstring(r.text)
                for entry in root.findall("atom:entry", ns)[:4]:
                    title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
                    pub = _parse_rfc_or_iso_date(entry.findtext("atom:published", default="", namespaces=ns) or "")
                    link_el = entry.find("atom:link", ns)
                    link = link_el.attrib.get("href", "") if link_el is not None else ""
                    desc = (entry.findtext("media:group/media:description", default="", namespaces=ns) or "").strip()
                    desc = re.sub(r"\s+", " ", desc)[:260]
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
                            reliability=0.85,
                            tags=["youtube", "gamedev", ch_name],
                            sentiment="neutral",
                        )
                    )
            except Exception:
                pass
        return out

    def _fetch_hacker_news(self, client: httpx.Client, topic: str) -> list[KnowledgeRecord]:
        out: list[KnowledgeRecord] = []
        q = topic
        if re.search(r"[\u3040-\u9fff]", topic):
            # Pair Japanese query with English gamedev keyword for HN coverage
            q = "roguelike game design" if "ローグ" in topic or "ゲーム" in topic else "game design"
        try:
            r = client.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={"query": q, "tags": "story", "hitsPerPage": 6},
            )
            if r.status_code != 200:
                return []
            for h in r.json().get("hits", [])[:6]:
                title = str(h.get("title") or "").strip()
                if not title:
                    continue
                url = str(h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}")
                pub = _parse_rfc_or_iso_date(str(h.get("created_at") or ""))
                pts = int(h.get("points") or 0)
                out.append(
                    KnowledgeRecord(
                        record_id=_make_id("hacker_news", url, title),
                        source="hacker_news",
                        title=f"[HN] {title}",
                        body=f"Hacker News discussion ({pts} pts): {title}",
                        url=url,
                        published_iso=pub,
                        reliability=0.80,
                        tags=["hn", "tech", "gamedev"],
                        sentiment="neutral",
                    )
                )
        except Exception:
            pass
        return out

    @staticmethod
    def distill_design_insights(records: list[KnowledgeRecord]) -> tuple[list[str], list[str]]:
        """Extract recurring praised game-feel mechanics & player complaints from harvested corpus."""
        praise_scores: dict[str, int] = {}
        complaint_scores: dict[str, int] = {}
        for r in records:
            txt = (r.title + " " + r.body).lower()
            for label, cues in _MECHANIC_SIGNALS:
                if any(c in txt for c in cues):
                    praise_scores[label] = praise_scores.get(label, 0) + (2 if r.sentiment == "positive" else 1)
            for label, cues in _COMPLAINT_SIGNALS:
                if any(c in txt for c in cues):
                    complaint_scores[label] = complaint_scores.get(label, 0) + (2 if r.sentiment == "negative" else 1)
        praised = [k for k, _ in sorted(praise_scores.items(), key=lambda kv: -kv[1])[:5]]
        complaints = [k for k, _ in sorted(complaint_scores.items(), key=lambda kv: -kv[1])[:4]]
        return praised, complaints

    def harvest(
        self,
        topic: str,
        *,
        offline: bool = False,
        mock_records: list[KnowledgeRecord] | None = None,
    ) -> HarvestSummary:
        t0 = time.perf_counter()
        records: list[KnowledgeRecord] = []

        if mock_records is not None:
            records = list(mock_records)
        elif not offline:
            with httpx.Client(timeout=self.timeout_sec, headers=_HTTP_HEADERS, follow_redirects=True) as client:
                with ThreadPoolExecutor(max_workers=5) as pool:
                    futs = [
                        pool.submit(self._fetch_steam_store_and_reviews, client, topic),
                        pool.submit(self._fetch_google_news_rss, client, topic, lang="ja"),
                        pool.submit(self._fetch_google_news_rss, client, topic + " game" if "game" not in topic.lower() else topic, lang="en"),
                        pool.submit(self._fetch_youtube_design_rss, client),
                        pool.submit(self._fetch_hacker_news, client, topic),
                    ]
                    for fut in futs:
                        try:
                            records.extend(fut.result(timeout=self.timeout_sec + 2.0))
                        except Exception:
                            pass

        inserted = self.corpus.upsert_records(records)
        total = self.corpus.count_records()
        breakdown: dict[str, int] = {}
        for r in records:
            breakdown[r.source] = breakdown.get(r.source, 0) + 1

        # Distill design insights from harvested + matching existing corpus records
        ctx_records = records if records else self.corpus.search(topic, limit=25)
        praised, complaints = self.distill_design_insights(ctx_records)
        top_titles = [r.title for r in records[:6]]

        return HarvestSummary(
            topic=topic,
            fetched_count=len(records),
            inserted_new=inserted,
            total_corpus_size=total,
            sources_breakdown=breakdown,
            praised_mechanics=praised,
            player_complaints=complaints,
            top_titles=top_titles,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
