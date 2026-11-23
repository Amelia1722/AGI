"""Personal AGI Milestone 1 — Fast Web Search + Step 5B Provenance & Contradiction Falsification.

Retrieves fast public web knowledge (Wikipedia JA/EN REST API + DuckDuckGo Instant Answer JSON +
optional Brave/Tavily API when key is set + local knowledge docs) and pipes every hit through
provenance reliability scoring, recency weighting, contradiction detection, and market-trend extraction (`p_trend`).
"""

from __future__ import annotations

import datetime as dt
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class ProvenanceWebDoc:
    doc_id: str
    title: str
    snippet: str
    url: str
    source_domain: str
    timestamp_iso: str  # YYYY-MM-DD
    reliability: float  # [0, 1]
    provenance_score: float = 0.0


@dataclass
class ContradictionAlert:
    topic: str
    doc_a_id: str
    doc_b_id: str
    detail: str
    recommended_doc_id: str


@dataclass
class WebSearchAuditReport:
    query: str
    docs: list[ProvenanceWebDoc]
    contradictions: list[ContradictionAlert]
    trend_signals: dict[str, float]
    elapsed_ms: float
    from_offline_mock: bool = False


_DOMAIN_RELIABILITY: dict[str, float] = {
    "store.steampowered.com": 0.92,
    "news.google.com": 0.86,
    "www.youtube.com": 0.85,
    "news.ycombinator.com": 0.82,
    "ja.wikipedia.org": 0.78,
    "en.wikipedia.org": 0.80,
    "arxiv.org": 0.92,
    "docs.python.org": 0.95,
    "developer.mozilla.org": 0.94,
    "github.com": 0.84,
    "api.duckduckgo.com": 0.75,
    "local": 0.90,
}

# Trend lexicon cues mapped to our generic 3-value style/UX axes (used ONLY for soft p_trend hints!)
_TREND_LEXICON: dict[str, tuple[str, int]] = {
    "minimal": ("density", 0),
    "ミニマル": ("density", 0),
    "シンプル": ("density", 0),
    "dark mode": ("theme", 1),
    "ダークモード": ("theme", 1),
    "fast-paced": ("pacing", 0),
    "テンポ": ("pacing", 0),
    "爽快": ("control_feel", 0),
    "snappy": ("control_feel", 0),
    "tactical": ("pacing", 1),
    "戦略": ("pacing", 1),
    "cozy": ("challenge", 0),
    "hardcore": ("challenge", 2),
    "高難度": ("challenge", 2),
    "roguelike": ("challenge", 1),
    "ローグライク": ("challenge", 1),
}


def compute_provenance_rank(reliability: float, timestamp_iso: str, *, ref_date: dt.date | None = None) -> float:
    """Freshness-aware provenance score: strongly prioritizes recent 2026 live news/Steam/YouTube over stale pages."""
    today = ref_date or dt.date.today()
    try:
        d = dt.date.fromisoformat(timestamp_iso[:10])
        age_days = max(0, (today - d).days)
    except Exception:
        age_days = 730
    # Crisp 180-day recency half-life so fresh 2026 trends decisively outrank multi-year-old encyclopedia pages!
    recency = 0.5 ** (age_days / 180.0)
    return round(float(0.55 * reliability + 0.45 * recency), 4)


def detect_contradictions(docs: list[ProvenanceWebDoc]) -> list[ContradictionAlert]:
    """Detect numeric / polarity conflicts across retrieved documents and recommend the higher-provenance source."""
    alerts: list[ContradictionAlert] = []
    neg_cues = ("not recommended", "not supported", "not active", "not ", "never ", "deprecated", "false", "廃止", "不可", "誤り", "禁止", "非推奨")
    pos_cues = ("recommended", "supported", "true", "active", "推奨", "可能", "有効", "採用")

    pct_pattern = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)%")
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            da, db = docs[i], docs[j]
            ta = (da.title + " " + da.snippet).lower()
            tb = (db.title + " " + db.snippet).lower()

            # Check shared keywords overlap (>= 2 tokens) so we only compare docs talking about the same topic
            toks_a = set(re.findall(r"[a-z0-9_]{3,}|[\u3040-\u9fff]{2,}", ta))
            toks_b = set(re.findall(r"[a-z0-9_]{3,}|[\u3040-\u9fff]{2,}", tb))
            shared = toks_a & toks_b
            if len(shared) < 2:
                continue

            # Polarity contradiction: strip negated positives ("not recommended") before checking positive cues!
            ta_clean = re.sub(r"\bnot\s+(?:recommended|supported|active|true)\b", "", ta)
            tb_clean = re.sub(r"\bnot\s+(?:recommended|supported|active|true)\b", "", tb)
            a_neg = any(c in ta for c in neg_cues)
            a_pos = any(c in ta_clean for c in pos_cues)
            b_neg = any(c in tb for c in neg_cues)
            b_pos = any(c in tb_clean for c in pos_cues)
            if (a_neg and b_pos and not a_pos) or (b_neg and a_pos and not b_pos):
                rec = da.doc_id if da.provenance_score >= db.provenance_score else db.doc_id
                alerts.append(
                    ContradictionAlert(
                        topic=", ".join(sorted(shared)[:3]),
                        doc_a_id=da.doc_id,
                        doc_b_id=db.doc_id,
                        detail=f"Polarity conflict between {da.source_domain} ({da.timestamp_iso}) and {db.source_domain} ({db.timestamp_iso})",
                        recommended_doc_id=rec,
                    )
                )
                continue

            # Explicit percentage discrepancy (> 25 percentage points on same topic)
            pcts_a = [float(x) for x in pct_pattern.findall(ta)]
            pcts_b = [float(x) for x in pct_pattern.findall(tb)]
            if pcts_a and pcts_b and abs(pcts_a[0] - pcts_b[0]) >= 25.0:
                rec = da.doc_id if da.provenance_score >= db.provenance_score else db.doc_id
                alerts.append(
                    ContradictionAlert(
                        topic=", ".join(sorted(shared)[:3]),
                        doc_a_id=da.doc_id,
                        doc_b_id=db.doc_id,
                        detail=f"Numeric mismatch ({pcts_a[0]}% vs {pcts_b[0]}%)",
                        recommended_doc_id=rec,
                    )
                )
    return alerts


def extract_trend_signals(docs: list[ProvenanceWebDoc]) -> dict[str, float]:
    """Extract normalized market/public preference cues (`p_trend`) from retrieved documents."""
    counts: dict[str, float] = {}
    for d in docs:
        txt = (d.title + " " + d.snippet).lower()
        for cue, (axis, val) in _TREND_LEXICON.items():
            if cue in txt:
                key = f"{axis}={val}"
                counts[key] = counts.get(key, 0.0) + max(0.2, d.provenance_score)
    total = sum(counts.values())
    if total > 0:
        return {k: round(v / total, 4) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}
    return {}


class WebKnowledgeFalsifier:
    """Fast web & local knowledge retriever piped into provenance ranking, contradiction checks & trend extraction."""

    def __init__(self, *, local_docs_dir: Path | None = None, timeout_sec: float = 3.5) -> None:
        self.local_docs_dir = local_docs_dir
        self.timeout_sec = float(timeout_sec)

    def _search_local_docs(self, query: str) -> list[ProvenanceWebDoc]:
        if not self.local_docs_dir or not self.local_docs_dir.is_dir():
            return []
        q_toks = set(re.findall(r"[a-z0-9_]{2,}|[\u3040-\u9fff]{2,}", query.lower()))
        if not q_toks:
            return []
        hits: list[ProvenanceWebDoc] = []
        for p in sorted(self.local_docs_dir.glob("*.md"))[:20]:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            low = txt.lower()
            overlap = sum(1 for tk in q_toks if tk in low)
            if overlap >= 1:
                mtime = dt.date.fromtimestamp(p.stat().st_mtime).isoformat()
                rel = _DOMAIN_RELIABILITY["local"]
                hits.append(
                    ProvenanceWebDoc(
                        doc_id=f"local_{p.stem}",
                        title=p.name,
                        snippet=txt[:280].replace("\n", " "),
                        url=f"file:///{p.resolve().as_posix()}",
                        source_domain="local",
                        timestamp_iso=mtime,
                        reliability=rel,
                        provenance_score=compute_provenance_rank(rel, mtime),
                    )
                )
        return hits

    def _fetch_wikipedia(self, client: httpx.Client, query: str, *, lang: str) -> list[ProvenanceWebDoc]:
        url = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 3,
            "format": "json",
            "utf8": 1,
        }
        try:
            r = client.get(url, params=params)
            if r.status_code != 200:
                return []
            items = r.json().get("query", {}).get("search", [])
            out: list[ProvenanceWebDoc] = []
            dom = f"{lang}.wikipedia.org"
            rel = _DOMAIN_RELIABILITY.get(dom, 0.80)
            for idx, it in enumerate(items):
                title = str(it.get("title", ""))
                snip = re.sub(r"<[^>]+>", "", str(it.get("snippet", ""))).strip()
                ts = str(it.get("timestamp", dt.date.today().isoformat()))[:10]
                page_url = f"https://{dom}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                out.append(
                    ProvenanceWebDoc(
                        doc_id=f"wiki_{lang}_{idx}",
                        title=title,
                        snippet=snip[:300],
                        url=page_url,
                        source_domain=dom,
                        timestamp_iso=ts,
                        reliability=rel,
                        provenance_score=compute_provenance_rank(rel, ts),
                    )
                )
            return out
        except Exception:
            return []

    def _fetch_ddg_instant(self, client: httpx.Client, query: str) -> list[ProvenanceWebDoc]:
        try:
            r = client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            if r.status_code != 200:
                return []
            data = r.json()
            out: list[ProvenanceWebDoc] = []
            today = dt.date.today().isoformat()
            abstract = str(data.get("AbstractText", "")).strip()
            if abstract:
                src_url = str(data.get("AbstractURL", "https://duckduckgo.com/"))
                dom = urllib.parse.urlparse(src_url).netloc or "api.duckduckgo.com"
                rel = _DOMAIN_RELIABILITY.get(dom, 0.76)
                out.append(
                    ProvenanceWebDoc(
                        doc_id="ddg_abstract",
                        title=str(data.get("Heading", query)),
                        snippet=abstract[:320],
                        url=src_url,
                        source_domain=dom,
                        timestamp_iso=today,
                        reliability=rel,
                        provenance_score=compute_provenance_rank(rel, today),
                    )
                )
            for idx, rt in enumerate(data.get("RelatedTopics", [])[:3]):
                if isinstance(rt, dict) and rt.get("Text"):
                    src_url = str(rt.get("FirstURL", "https://duckduckgo.com/"))
                    dom = urllib.parse.urlparse(src_url).netloc or "duckduckgo.com"
                    rel = _DOMAIN_RELIABILITY.get(dom, 0.72)
                    out.append(
                        ProvenanceWebDoc(
                            doc_id=f"ddg_rel_{idx}",
                            title=str(rt.get("Text", ""))[:60],
                            snippet=str(rt.get("Text", ""))[:260],
                            url=src_url,
                            source_domain=dom,
                            timestamp_iso=today,
                            reliability=rel,
                            provenance_score=compute_provenance_rank(rel, today),
                        )
                    )
            return out
        except Exception:
            return []

    def search_and_audit(
        self,
        query: str,
        *,
        mock_docs: list[ProvenanceWebDoc] | None = None,
        offline: bool = False,
    ) -> WebSearchAuditReport:
        t0 = time.perf_counter()
        docs: list[ProvenanceWebDoc] = []
        from_mock = mock_docs is not None

        if mock_docs is not None:
            for d in mock_docs:
                d.provenance_score = compute_provenance_rank(d.reliability, d.timestamp_iso)
                docs.append(d)
        else:
            from app.knowledge_harvester import KnowledgeHarvester, LocalKnowledgeCorpus

            docs.extend(self._search_local_docs(query))
            # Instant (< 5ms) search over harvested SQLite FTS5 corpus (Steam/News/YouTube/HN)!
            corpus = LocalKnowledgeCorpus()
            for rec in corpus.search(query, limit=4):
                dom = urllib.parse.urlparse(rec.url).netloc or rec.source
                docs.append(
                    ProvenanceWebDoc(
                        doc_id=f"kb_{rec.record_id[:8]}",
                        title=rec.title,
                        snippet=rec.body[:280],
                        url=rec.url,
                        source_domain=dom,
                        timestamp_iso=rec.published_iso,
                        reliability=rec.reliability,
                        provenance_score=compute_provenance_rank(rec.reliability, rec.published_iso),
                    )
                )

            if not offline:
                from concurrent.futures import ThreadPoolExecutor

                harv = KnowledgeHarvester(corpus=corpus, timeout_sec=self.timeout_sec)
                has_ja = bool(re.search(r"[\u3040-\u9fff]", query))
                headers = {"User-Agent": "NEURO-AIF-PersonalAGI/2.0 (https://github.com/Amelia1722/AGI)"}
                with httpx.Client(timeout=self.timeout_sec, headers=headers, follow_redirects=True) as client:
                    with ThreadPoolExecutor(max_workers=5) as pool:
                        f_gnews = pool.submit(harv._fetch_google_news_rss, client, query, lang="ja" if has_ja else "en")
                        f_steam = pool.submit(harv._fetch_steam_store_and_reviews, client, query, max_review_apps=2)
                        f_hn = pool.submit(harv._fetch_hacker_news, client, query)
                        f_wiki = pool.submit(self._fetch_wikipedia, client, query, lang="ja" if has_ja else "en")

                        fresh_recs = []
                        for fut in (f_gnews, f_steam, f_hn):
                            try:
                                fresh_recs.extend(fut.result(timeout=self.timeout_sec + 1.0))
                            except Exception:
                                pass
                        # Persist freshly discovered items into SQLite FTS5 corpus automatically!
                        if fresh_recs:
                            corpus.upsert_records(fresh_recs)
                        for rec in fresh_recs[:10]:
                            dom = urllib.parse.urlparse(rec.url).netloc or rec.source
                            docs.append(
                                ProvenanceWebDoc(
                                    doc_id=f"live_{rec.record_id[:8]}",
                                    title=rec.title,
                                    snippet=rec.body[:280],
                                    url=rec.url,
                                    source_domain=dom,
                                    timestamp_iso=rec.published_iso,
                                    reliability=rec.reliability,
                                    provenance_score=compute_provenance_rank(rec.reliability, rec.published_iso),
                                )
                            )
                        # Only add Wikipedia encyclopedia hits as background if live results are sparse
                        if len(fresh_recs) < 4:
                            try:
                                docs.extend(f_wiki.result(timeout=self.timeout_sec))
                            except Exception:
                                pass

        # Deduplicate by URL preserving highest provenance score
        by_url: dict[str, ProvenanceWebDoc] = {}
        for d in docs:
            prev = by_url.get(d.url)
            if prev is None or d.provenance_score > prev.provenance_score:
                by_url[d.url] = d
        uniq_docs = sorted(by_url.values(), key=lambda d: (-d.provenance_score, d.timestamp_iso), reverse=False)
        contradictions = detect_contradictions(uniq_docs)
        trends = extract_trend_signals(uniq_docs)
        return WebSearchAuditReport(
            query=query,
            docs=uniq_docs[:8],
            contradictions=contradictions,
            trend_signals=trends,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            from_offline_mock=from_mock,
        )
