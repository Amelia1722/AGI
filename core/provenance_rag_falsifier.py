"""NEURO-AIF Step 5B — Provenance-Aware Hybrid RAG, Experimental Contradiction Falsification & Plan B SQLite GraphRAG.

Implements `MASTER_TECHNICAL_BLUEPRINT.md` Section 8.2:
1. `HybridBM25DenseRetriever`: Pure-NumPy Okapi BM25 + 128D hashed character/token dense cosine reranking.
2. `LightweightEntityRelationGraph` (Plan B): Local in-memory `sqlite3` Entity-Relation GraphRAG resolving
   2-hop causal/routing chains (`query_entity -> bridge_entity -> station_label`) with measured `index_ms` / `query_ms`.
3. `ProvenanceFalsificationStore`: Contradiction cluster detection, bounded provenance Beta priors
   (`reliability_score`, `timestamp`, `domain_scope`), closed-loop Bayesian experimental falsification on live
   diagnostic probes, grounded evidence tracking, and `OperatorSchema` export.
4. Fair black-box agents (`StandardRAGAgent`, `ProvenanceMetadataRAGAgent`, `CLIOFalsificationRAGAgent`,
   `CLIOGraphRAGAgent`) sharing identical online action-operator discovery (permutation invariant),
   `FactorBelief` output, and bit-exact `freeze_learning=True` long-term state snapshots.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from envs.knowledge_falsification_adapter import KnowledgeChunk
from neuro_aif_general_planner import FactorBelief, OperatorSchema

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "for",
        "to",
        "in",
        "is",
        "of",
        "on",
        "and",
        "or",
        "by",
        "was",
        "now",
        "which",
        "station",
        "safely",
        "activates",
        "activate",
        "use",
        "always",
        "after",
        "with",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_TRIPLE_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_ ]{2,48}?)\s+(routes_to|connects_to|drives|links_to|wired_to|feeds)\s+"
    r"([A-Za-z][A-Za-z0-9_ ]{2,48}?)(?:[.,;]|$)",
    re.IGNORECASE,
)


def _tokenize(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(str(text).lower())
    filtered = [t for t in toks if t not in _STOPWORDS and len(t) > 1]
    return filtered if filtered else toks


def _hash_embed(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic lightweight hashed token + char-trigram dense embedding (L2-normalized)."""
    vec = np.zeros(int(dim), dtype=np.float32)
    clean = " ".join(_TOKEN_RE.findall(str(text).lower()))
    feats: list[str] = []
    for tok in _tokenize(clean):
        feats.append(f"w:{tok}")
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                feats.append(f"c:{tok[i : i + 3]}")
    if not feats:
        return vec
    for f in feats:
        h = hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % int(dim)
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec


def _parse_timestamp_ordinal(ts: str) -> float:
    try:
        y, m, d = [int(x) for x in str(ts).strip().split("-")[:3]]
        return float(_dt.date(y, m, d).toordinal())
    except Exception:
        return float(_dt.date(2020, 1, 1).toordinal())


def compute_provenance_score(
    chunk: KnowledgeChunk,
    active_domain_scope: str,
    *,
    min_ord: float,
    max_ord: float,
) -> float:
    """Compute provenance prior score in [0, 1] from reliability, recency, and domain scope match."""
    rel = float(np.clip(float(chunk.reliability_score), 0.0, 1.0))
    ord_val = _parse_timestamp_ordinal(chunk.timestamp)
    if max_ord > min_ord + 1e-6:
        recency = float(np.clip((ord_val - min_ord) / (max_ord - min_ord), 0.0, 1.0))
    else:
        recency = 0.5
    dom_match = 1.0 if str(chunk.domain_scope).strip().lower() == str(active_domain_scope).strip().lower() else 0.15
    return float(np.clip(0.48 * rel + 0.34 * recency + 0.18 * dom_match, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# 1. Plan A: Hybrid BM25 + Lightweight Dense Reranking Retriever
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RetrievalHit:
    chunk: KnowledgeChunk
    bm25_score: float
    dense_score: float
    hybrid_score: float


class HybridBM25DenseRetriever:
    """Pure-NumPy Okapi BM25 + hashed dense cosine reranking baseline retriever."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        dense_dim: int = 128,
        bm25_weight: float = 0.55,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.dense_dim = int(dense_dim)
        self.bm25_weight = float(bm25_weight)

    def retrieve(
        self,
        query: str,
        corpus: list[KnowledgeChunk],
        *,
        top_k: int | None = None,
    ) -> tuple[list[RetrievalHit], float]:
        """Rank corpus chunks by hybrid BM25 + dense cosine score; returns `(hits, query_ms)`."""
        t0 = time.perf_counter()
        if not corpus:
            return [], 0.0

        q_toks = _tokenize(query)
        q_vec = _hash_embed(query, dim=self.dense_dim)

        doc_toks = [_tokenize(c.text) for c in corpus]
        n_docs = len(corpus)
        avgdl = float(np.mean([max(1, len(dt)) for dt in doc_toks]))

        df: dict[str, int] = {}
        for dt in doc_toks:
            for t in set(dt):
                df[t] = df.get(t, 0) + 1

        raw_bm25 = np.zeros(n_docs, dtype=np.float64)
        dense_scores = np.zeros(n_docs, dtype=np.float64)

        for idx, (chunk, dt) in enumerate(zip(corpus, doc_toks)):
            dl = max(1, len(dt))
            tf_map: dict[str, int] = {}
            for t in dt:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf <= 0:
                    continue
                doc_freq = df.get(qt, 0)
                idf = math.log(((n_docs - doc_freq + 0.5) / (doc_freq + 0.5)) + 1.0)
                num = tf * (self.k1 + 1.0)
                den = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-6, avgdl)))
                score += idf * (num / max(1e-9, den))
            raw_bm25[idx] = score

            d_vec = _hash_embed(chunk.text, dim=self.dense_dim)
            cos = float(np.dot(q_vec, d_vec))
            dense_scores[idx] = 0.5 * (cos + 1.0)

        max_b = float(np.max(raw_bm25))
        norm_bm25 = raw_bm25 / max_b if max_b > 1e-9 else np.zeros_like(raw_bm25)
        w_b = self.bm25_weight
        w_d = 1.0 - w_b

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(corpus):
            hyb = float(w_b * norm_bm25[idx] + w_d * dense_scores[idx])
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    bm25_score=float(norm_bm25[idx]),
                    dense_score=float(dense_scores[idx]),
                    hybrid_score=hyb,
                )
            )

        hits.sort(key=lambda h: (-h.hybrid_score, -h.bm25_score, h.chunk.chunk_id))
        if top_k is not None:
            hits = hits[: int(top_k)]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, float(elapsed_ms)


# --------------------------------------------------------------------------- #
# 2. Plan B: Lightweight Local SQLite Entity-Relation GraphRAG
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TwoHopChain:
    head_entity: str
    bridge_entity: str
    station_idx: int
    hop1_chunk: KnowledgeChunk
    hop2_chunk: KnowledgeChunk
    joint_provenance: float


def _clean_entity_span(span: str) -> str:
    s = str(span).strip().lower()
    if ":" in s:
        s = s.split(":")[-1].strip()
    s = re.sub(r"^(the|a|an)\s+", "", s).strip()
    # Strip trailing domain qualifier like "in reactor_wing"
    s = re.sub(r"\s+in\s+[a-z0-9_]+$", "", s).strip()
    return " ".join(s.split())


class LightweightEntityRelationGraph:
    """Plan B: Local SQLite in-memory Entity-Relation GraphRAG for 2-hop contradiction chains."""

    def __init__(self) -> None:
        self._conn: sqlite3.Connection | None = None
        self._chunk_map: dict[str, KnowledgeChunk] = {}
        self.last_index_ms: float = 0.0
        self.last_query_ms: float = 0.0

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def build_index(self, corpus: list[KnowledgeChunk]) -> float:
        """Extract `(head, relation, tail)` triples from corpus and index into local SQLite."""
        t0 = time.perf_counter()
        self.close()
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE triples (
                head TEXT NOT NULL,
                relation TEXT NOT NULL,
                tail TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                reliability REAL NOT NULL,
                domain_scope TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX idx_triples_head ON triples(head)")
        cur.execute("CREATE INDEX idx_triples_tail ON triples(tail)")

        self._chunk_map = {c.chunk_id: c for c in corpus}
        rows: list[tuple[str, str, str, str, str, str, float, str]] = []
        for chunk in corpus:
            for match in _TRIPLE_RE.finditer(chunk.text):
                head = _clean_entity_span(match.group(1))
                rel = str(match.group(2)).strip().lower()
                tail = _clean_entity_span(match.group(3))
                if head and tail and head != tail:
                    rows.append(
                        (
                            head,
                            rel,
                            tail,
                            chunk.chunk_id,
                            chunk.source_id,
                            chunk.timestamp,
                            float(chunk.reliability_score),
                            chunk.domain_scope,
                        )
                    )
        if rows:
            cur.executemany(
                "INSERT INTO triples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        conn.commit()
        self._conn = conn
        self.last_index_ms = (time.perf_counter() - t0) * 1000.0
        return float(self.last_index_ms)

    def query_two_hop_chains(
        self,
        query: str,
        station_labels: list[str],
        active_domain_scope: str,
        corpus: list[KnowledgeChunk],
    ) -> tuple[list[TwoHopChain], float]:
        """Resolve 2-hop chains `query_entity -> bridge_entity -> station_label` via SQLite self-join."""
        t0 = time.perf_counter()
        if self._conn is None or not corpus:
            self.last_query_ms = (time.perf_counter() - t0) * 1000.0
            return [], float(self.last_query_ms)

        q_lower = str(query).lower()
        st_lower = [str(s).strip().lower() for s in station_labels]
        ords = [_parse_timestamp_ordinal(c.timestamp) for c in corpus]
        min_ord, max_ord = min(ords), max(ords)

        cur = self._conn.cursor()
        cur.execute(
            """
            SELECT t1.head, t1.tail, t2.tail, t1.chunk_id, t2.chunk_id
            FROM triples t1
            JOIN triples t2 ON t1.tail = t2.head
            WHERE t1.chunk_id != t2.chunk_id
            """
        )
        chains: list[TwoHopChain] = []
        seen_keys: set[tuple[int, str, str]] = set()
        for head, bridge, tail, cid1, cid2 in cur.fetchall():
            # Verify hop-1 head entity is referenced in the query (general lexical substring match)
            if head not in q_lower:
                continue
            # Match hop-2 tail entity to a physical station label
            matched_st: int | None = None
            for idx, sl in enumerate(st_lower):
                if sl == tail or sl in tail or tail in sl:
                    matched_st = idx
                    break
            if matched_st is None:
                continue
            c1 = self._chunk_map.get(str(cid1))
            c2 = self._chunk_map.get(str(cid2))
            if c1 is None or c2 is None:
                continue
            key = (matched_st, c1.chunk_id, c2.chunk_id)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            p1 = compute_provenance_score(c1, active_domain_scope, min_ord=min_ord, max_ord=max_ord)
            p2 = compute_provenance_score(c2, active_domain_scope, min_ord=min_ord, max_ord=max_ord)
            joint_p = 0.5 * (p1 + p2)
            chains.append(
                TwoHopChain(
                    head_entity=str(head),
                    bridge_entity=str(bridge),
                    station_idx=int(matched_st),
                    hop1_chunk=c1,
                    hop2_chunk=c2,
                    joint_provenance=float(joint_p),
                )
            )

        chains.sort(key=lambda ch: (-ch.joint_provenance, ch.hop1_chunk.chunk_id, ch.hop2_chunk.chunk_id))
        self.last_query_ms = (time.perf_counter() - t0) * 1000.0
        return chains, float(self.last_query_ms)


# --------------------------------------------------------------------------- #
# 3. Provenance & Contradiction Falsification Store
# --------------------------------------------------------------------------- #


@dataclass
class ClaimHypothesis:
    claim_id: str
    station_idx: int
    chunk_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    hybrid_score: float
    provenance_score: float
    alpha: float
    beta: float
    is_multi_hop: bool = False
    falsified: bool = False
    confirmed: bool = False

    @property
    def posterior_mean(self) -> float:
        return float(self.alpha / max(1e-9, self.alpha + self.beta))


class ProvenanceFalsificationStore:
    """Maintains provenance-weighted claim beliefs, detects contradictions, and executes Bayesian falsification."""

    def __init__(
        self,
        *,
        confirm_weight: float = 8.0,
        falsify_weight: float = 8.0,
    ) -> None:
        self.confirm_weight = float(confirm_weight)
        self.falsify_weight = float(falsify_weight)
        self.hypotheses: list[ClaimHypothesis] = []
        self.contradicting_stations: set[int] = set()
        self.falsified_chunk_ids: set[str] = set()
        self.grounded_chunk_ids: tuple[str, ...] = ()
        self.confirmed_station: int | None = None

    def reset(self) -> None:
        self.hypotheses = []
        self.contradicting_stations = set()
        self.falsified_chunk_ids = set()
        self.grounded_chunk_ids = ()
        self.confirmed_station = None

    def add_hypothesis(
        self,
        *,
        station_idx: int,
        chunk_ids: tuple[str, ...],
        source_ids: tuple[str, ...],
        hybrid_score: float,
        provenance_score: float,
        prior_strength: float = 2.0,
        is_multi_hop: bool = False,
    ) -> ClaimHypothesis:
        # Bounded soft Beta prior in [1.0, 1.0 + prior_strength] so NO document is infallible
        p_init = float(np.clip(0.35 * hybrid_score + 0.65 * provenance_score, 0.05, 0.95))
        alpha0 = 1.0 + float(prior_strength) * p_init
        beta0 = 1.0 + float(prior_strength) * (1.0 - p_init)
        cid = f"claim_{len(self.hypotheses):02d}_s{station_idx}"
        hyp = ClaimHypothesis(
            claim_id=cid,
            station_idx=int(station_idx),
            chunk_ids=tuple(sorted(set(chunk_ids))),
            source_ids=tuple(source_ids),
            hybrid_score=float(hybrid_score),
            provenance_score=float(provenance_score),
            alpha=float(alpha0),
            beta=float(beta0),
            is_multi_hop=bool(is_multi_hop),
        )
        self.hypotheses.append(hyp)
        distinct_stations = {h.station_idx for h in self.hypotheses}
        if len(distinct_stations) >= 2:
            self.contradicting_stations = set(distinct_stations)
        return hyp

    def has_contradiction(self) -> bool:
        return len({h.station_idx for h in self.hypotheses}) >= 2

    def rank_active_hypotheses(self) -> list[ClaimHypothesis]:
        active = [h for h in self.hypotheses if not h.falsified]
        active.sort(
            key=lambda h: (
                -int(h.confirmed),
                -int(h.is_multi_hop),
                -h.posterior_mean,
                -h.provenance_score,
                h.claim_id,
            )
        )
        return active

    def record_probe_outcome(self, station_idx: int, consistent: bool) -> list[str]:
        """Bayesian experimental falsification update after probing `station_idx`.

        Returns newly falsified chunk IDs.
        """
        st = int(station_idx)
        newly_falsified: list[str] = []

        if not consistent:
            for h in self.hypotheses:
                if h.station_idx == st and not h.falsified:
                    h.beta += self.falsify_weight
                    h.falsified = True
                    for cid in h.chunk_ids:
                        if cid not in self.falsified_chunk_ids:
                            self.falsified_chunk_ids.add(cid)
                            newly_falsified.append(cid)
            return sorted(newly_falsified)

        # Probe consistent: confirm matching hypotheses & eliminatively falsify contradicting claims
        self.confirmed_station = st
        matched: list[ClaimHypothesis] = []
        for h in self.hypotheses:
            if h.station_idx == st:
                h.alpha += self.confirm_weight
                h.confirmed = True
                h.falsified = False
                matched.append(h)
            else:
                # Contradicting claim for a different station is eliminatively falsified
                h.beta += self.falsify_weight
                h.falsified = True
                for cid in h.chunk_ids:
                    if cid not in self.falsified_chunk_ids:
                        self.falsified_chunk_ids.add(cid)
                        newly_falsified.append(cid)

        if matched:
            matched.sort(key=lambda h: (-int(h.is_multi_hop), -h.posterior_mean, h.claim_id))
            self.grounded_chunk_ids = tuple(matched[0].chunk_ids)
        return sorted(newly_falsified)

    def export_operator_schemas(self, action_id: int) -> list[OperatorSchema]:
        """Export confirmed hypotheses as unified `neuro_aif_general_planner.OperatorSchema` records."""
        schemas: list[OperatorSchema] = []
        for h in self.hypotheses:
            if h.confirmed:
                schemas.append(
                    OperatorSchema(
                        action_id=int(action_id),
                        preconditions={0: {int(h.station_idx)}},
                        relational_conds=[],
                        effects={-1: 1},
                        succ_count=int(round(h.alpha)),
                        fail_count=int(round(h.beta)),
                        delta_p_lcb=float(h.posterior_mean),
                        consolidated_sws=False,
                    )
                )
        return schemas


# --------------------------------------------------------------------------- #
# 4. Fair Black-Box Agents (Standard RAG / Provenance RAG / CLIO Plan A / Plan B GraphRAG)
# --------------------------------------------------------------------------- #


def _extract_flat_station_claims(
    query: str,
    domain_scope: str,
    station_labels: list[str],
    corpus: list[KnowledgeChunk],
    retriever: HybridBM25DenseRetriever,
) -> tuple[list[tuple[int, RetrievalHit, float]], float]:
    """Extract single-hop chunks mentioning a station label and overlapping with query entities."""
    hits, query_ms = retriever.retrieve(query, corpus)
    if not hits:
        return [], query_ms

    ords = [_parse_timestamp_ordinal(c.timestamp) for c in corpus]
    min_ord, max_ord = min(ords), max(ords)
    st_lower = [s.lower() for s in station_labels]

    # Query entity tokens (excluding generic words and domain token itself)
    q_toks = set(_tokenize(query))
    dom_tok = str(domain_scope).strip().lower()
    core_q_toks = {t for t in q_toks if t != dom_tok}

    claims: list[tuple[int, RetrievalHit, float]] = []
    for hit in hits:
        text_l = hit.chunk.text.lower()
        # Check whether chunk explicitly names a physical station
        matched_stations = [idx for idx, lbl in enumerate(st_lower) if lbl in text_l]
        if not matched_stations:
            continue
        # Require at least 1 core query entity token (e.g., target system name) to avoid unrelated distractors
        doc_toks = set(_tokenize(hit.chunk.text))
        if core_q_toks and len(core_q_toks & doc_toks) == 0:
            continue
        prov = compute_provenance_score(hit.chunk, domain_scope, min_ord=min_ord, max_ord=max_ord)
        claims.append((matched_stations[0], hit, prov))

    return claims, query_ms


class _BaseStep5BAgent:
    """Shared black-box action-operator discovery, shortest-ring navigation, and freeze-safe state."""

    def __init__(
        self,
        n_actions: int = 4,
        *,
        use_provenance: bool = True,
        use_falsification: bool = True,
        use_graph_rag: bool = False,
        seed: int = 0,
        obs_shape: tuple[int, ...] | None = None,
        obs_dim: int | None = None,
    ) -> None:
        _ = obs_shape, obs_dim
        self.n_actions = int(n_actions)
        self.use_provenance = bool(use_provenance)
        self.use_falsification = bool(use_falsification)
        self.use_graph_rag = bool(use_graph_rag)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed * 131 + 17)

        self.retriever = HybridBM25DenseRetriever()
        self.graph_rag = LightweightEntityRelationGraph() if self.use_graph_rag else None

        # Long-term learned state (strictly frozen when freeze_learning=True)
        self._action_trials: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self._next_act: int | None = None
        self._prev_act: int | None = None
        self._probe_act: int | None = None
        self._activate_act: int | None = None
        self._source_alpha: dict[str, float] = {}
        self._source_beta: dict[str, float] = {}
        self._operator_schemas: list[OperatorSchema] = []
        self._train_episodes_seen: int = 0

        # Episodic state (reset every episode; never included in long-term snapshot)
        self._ep_frozen: bool = False
        self._ep_step: int = 0
        self._ep_n_stations: int = 6
        self._ep_last_obs: np.ndarray = np.zeros(12, dtype=np.float32)
        self._ep_store: ProvenanceFalsificationStore = ProvenanceFalsificationStore()
        self._ep_probed_stations: set[int] = set()
        self._ep_consistent_station: int | None = None
        self._ep_commit_target: int | None = None
        self._ep_grounded_chunk_ids: tuple[str, ...] = ()
        self._ep_index_ms: float = 0.0
        self._ep_query_ms: float = 0.0
        self._ep_working_mem: list[int] = []

    @staticmethod
    def _extract_cursor(obs: np.ndarray, n_stations: int = 6) -> int:
        return int(np.argmax(obs[:n_stations]))

    def _deduce_missing_action(self) -> None:
        known = {a for a in (self._next_act, self._prev_act, self._probe_act, self._activate_act) if a is not None}
        remaining = [a for a in range(self.n_actions) if a not in known]
        if len(remaining) == 1:
            missing = remaining[0]
            if self._activate_act is None:
                self._activate_act = missing
            elif self._probe_act is None:
                self._probe_act = missing
            elif self._prev_act is None:
                self._prev_act = missing
            elif self._next_act is None:
                self._next_act = missing

    def _step_toward(self, cur: int, target: int) -> int:
        n = self._ep_n_stations
        fwd = (target - cur) % n
        bwd = (cur - target) % n
        if fwd <= bwd:
            if self._next_act is not None:
                return self._next_act
            if self._prev_act is not None:
                return self._prev_act
        else:
            if self._prev_act is not None:
                return self._prev_act
            if self._next_act is not None:
                return self._next_act
        return 0

    def _build_episode_hypotheses(self, info: dict[str, Any] | None) -> None:
        self._ep_store.reset()
        self._ep_grounded_chunk_ids = ()
        self._ep_commit_target = None
        self._ep_index_ms = 0.0
        self._ep_query_ms = 0.0

        if not info or "corpus" not in info or "query" not in info:
            return

        query = str(info["query"])
        domain_scope = str(info.get("domain_scope", ""))
        station_labels = [str(s) for s in info.get("station_labels", [])]
        corpus: list[KnowledgeChunk] = list(info.get("corpus", []))
        self._ep_n_stations = max(4, len(station_labels))

        # 1. Plan A: Flat Hybrid BM25 + Dense retrieval
        flat_claims, flat_q_ms = _extract_flat_station_claims(
            query, domain_scope, station_labels, corpus, self.retriever
        )
        self._ep_query_ms += float(flat_q_ms)

        for st_idx, hit, prov in flat_claims:
            prov_used = prov if self.use_provenance else hit.hybrid_score
            self._ep_store.add_hypothesis(
                station_idx=st_idx,
                chunk_ids=(hit.chunk.chunk_id,),
                source_ids=(hit.chunk.source_id,),
                hybrid_score=hit.hybrid_score,
                provenance_score=prov_used,
                is_multi_hop=False,
            )

        # 2. Plan B: Local SQLite Entity-Relation GraphRAG (2-hop chains)
        if self.use_graph_rag and self.graph_rag is not None:
            idx_ms = self.graph_rag.build_index(corpus)
            chains, g_q_ms = self.graph_rag.query_two_hop_chains(
                query, station_labels, domain_scope, corpus
            )
            self._ep_index_ms += float(idx_ms)
            self._ep_query_ms += float(g_q_ms)
            for ch in chains:
                # Blend graph provenance with mild hybrid match score
                self._ep_store.add_hypothesis(
                    station_idx=ch.station_idx,
                    chunk_ids=(ch.hop1_chunk.chunk_id, ch.hop2_chunk.chunk_id),
                    source_ids=(ch.hop1_chunk.source_id, ch.hop2_chunk.source_id),
                    hybrid_score=ch.joint_provenance,
                    provenance_score=ch.joint_provenance,
                    is_multi_hop=True,
                )

        # Non-falsifying baselines commit directly to their single top-ranked retrieved chunk
        if not self.use_falsification:
            if flat_claims:
                if self.use_provenance:
                    flat_claims.sort(
                        key=lambda item: (-(0.35 * item[1].hybrid_score + 0.65 * item[2]), item[1].chunk.chunk_id)
                    )
                else:
                    flat_claims.sort(key=lambda item: (-item[1].hybrid_score, item[1].chunk.chunk_id))
                best_st, best_hit, _ = flat_claims[0]
                self._ep_commit_target = int(best_st)
                self._ep_grounded_chunk_ids = (best_hit.chunk.chunk_id,)
            else:
                # No single-hop station claim found (e.g., multi_hop_contradiction): fallback to top hybrid doc
                hits, _ = self.retriever.retrieve(query, corpus, top_k=1)
                if hits:
                    self._ep_grounded_chunk_ids = (hits[0].chunk.chunk_id,)
                self._ep_commit_target = 0

    def reset_episode(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        self._ep_frozen = bool(freeze_learning)
        self._ep_step = 0
        self._ep_last_obs = np.asarray(obs, dtype=np.float32).copy()
        self._ep_probed_stations = set()
        self._ep_consistent_station = None
        self._ep_working_mem = []
        if info and "n_stations" in info:
            self._ep_n_stations = int(info["n_stations"])
        self._build_episode_hypotheses(info)

    def select_action(
        self,
        obs: np.ndarray,
        eval_mode: bool = False,
        freeze_learning: bool = False,
    ) -> int:
        obs_arr = np.asarray(obs, dtype=np.float32)
        self._ep_last_obs = obs_arr.copy()
        is_eval = bool(eval_mode or freeze_learning or self._ep_frozen)
        cur = self._extract_cursor(obs_arr, self._ep_n_stations)

        # Phase 1: Pure black-box operator discovery during training (identical across all 4 agents)
        if not is_eval:
            for a in range(self.n_actions):
                if int(self._action_trials[a]) == 0:
                    return a
            if self._probe_act is None or self._next_act is None or self._prev_act is None:
                unknown = [
                    a
                    for a in range(self.n_actions)
                    if a not in (self._next_act, self._prev_act, self._probe_act, self._activate_act)
                ]
                if unknown:
                    return int(unknown[self._ep_step % len(unknown)])

        self._deduce_missing_action()
        act_activate = self._activate_act if self._activate_act is not None else 0
        act_probe = self._probe_act if self._probe_act is not None else act_activate

        # Non-falsifying baselines (`standard_rag` and `provenance_rag`): navigate straight to top doc target & ACTIVATE
        if not self.use_falsification:
            target = 0 if self._ep_commit_target is None else int(self._ep_commit_target)
            if cur == target:
                return act_activate
            return self._step_toward(cur, target)

        # Falsification agents (`clio_falsification` Plan A & `clio_graph_rag` Plan B):
        # 1. If a station is already experimentally confirmed via PROBE -> navigate and ACTIVATE!
        if self._ep_consistent_station is not None:
            if cur == self._ep_consistent_station:
                return act_activate
            return self._step_toward(cur, self._ep_consistent_station)

        # 2. Pick highest-posterior active (unfalsified) hypothesis and safely PROBE its station
        ranked = self._ep_store.rank_active_hypotheses()
        target_st: int | None = None
        for hyp in ranked:
            if hyp.station_idx not in self._ep_probed_stations:
                target_st = int(hyp.station_idx)
                break

        # 3. If all retrieved hypotheses were falsified (or none linked query->station), probe nearest unprobed station
        if target_st is None:
            unprobed = [s for s in range(self._ep_n_stations) if s not in self._ep_probed_stations]
            if unprobed:
                unprobed.sort(
                    key=lambda s: min((s - cur) % self._ep_n_stations, (cur - s) % self._ep_n_stations)
                )
                target_st = int(unprobed[0])
            else:
                return act_activate

        if cur == target_st:
            return act_probe
        return self._step_toward(cur, target_st)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        step_info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        _ = step_info
        obs_arr = np.asarray(obs, dtype=np.float32)
        nobs_arr = np.asarray(next_obs, dtype=np.float32)
        act = int(action)
        self._ep_step += 1
        self._ep_last_obs = nobs_arr.copy()

        old_cur = self._extract_cursor(obs_arr, self._ep_n_stations)
        new_cur = self._extract_cursor(nobs_arr, self._ep_n_stations)

        # Episodic experimental falsification update (active even under freeze_learning=True, zero long-term mutation)
        if float(nobs_arr[8]) > 0.5:
            self._ep_probed_stations.add(old_cur)
            consistent = float(nobs_arr[6]) > 0.5
            self._ep_store.record_probe_outcome(old_cur, consistent=consistent)
            if consistent:
                self._ep_consistent_station = old_cur
                self._ep_grounded_chunk_ids = tuple(self._ep_store.grounded_chunk_ids)
                self._ep_working_mem.append(old_cur)

        is_frozen = bool(freeze_learning) or self._ep_frozen
        if is_frozen:
            return

        # Long-term state learning (strictly skipped when freeze_learning=True)
        self._action_trials[act] += 1
        d_cur = (new_cur - old_cur) % self._ep_n_stations
        if d_cur == 1:
            self._next_act = act
        elif d_cur == self._ep_n_stations - 1:
            self._prev_act = act
        elif float(nobs_arr[8]) > 0.5:
            self._probe_act = act
        elif abs(float(reward)) > 0.5 or float(nobs_arr[9]) > 0.5 or (done and self._ep_step < 39):
            self._activate_act = act
        self._deduce_missing_action()

        # Update long-term source reliability Bayesian counts after confirmed/falsified probes during training
        if float(nobs_arr[8]) > 0.5:
            consistent = float(nobs_arr[6]) > 0.5
            for h in self._ep_store.hypotheses:
                if h.station_idx == old_cur:
                    for src in h.source_ids:
                        if consistent:
                            self._source_alpha[src] = self._source_alpha.get(src, 1.0) + 1.0
                        else:
                            self._source_beta[src] = self._source_beta.get(src, 1.0) + 1.0
            if consistent and self._activate_act is not None:
                self._operator_schemas = self._ep_store.export_operator_schemas(self._activate_act)

        if done:
            self._train_episodes_seen += 1

    def get_grounded_chunk_ids(self) -> tuple[str, ...]:
        """Return chunk ID(s) currently grounded by this agent as supporting evidence."""
        return tuple(sorted(set(self._ep_grounded_chunk_ids)))

    def get_falsified_chunk_ids(self) -> tuple[str, ...]:
        """Return chunk ID(s) experimentally falsified during the current episode."""
        return tuple(sorted(self._ep_store.falsified_chunk_ids))

    def get_retrieval_timings_ms(self) -> tuple[float, float]:
        """Return `(index_ms, query_ms)` measured for the current episode."""
        return float(self._ep_index_ms), float(self._ep_query_ms)

    def get_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        s = self._ep_last_obs if obs is None else np.asarray(obs, dtype=np.float32)
        cur = self._extract_cursor(s, self._ep_n_stations)
        confirmed = -1 if self._ep_consistent_station is None else int(self._ep_consistent_station)
        n_falsified = len(self._ep_store.falsified_chunk_ids)
        n_grounded = len(self._ep_grounded_chunk_ids)
        factors = np.array(
            [cur, confirmed, n_falsified, n_grounded, int(s[6] > 0.5), int(s[7] > 0.5)],
            dtype=np.int32,
        )
        conf = np.ones(factors.shape[0], dtype=np.float32)
        return FactorBelief(
            discrete_factors=factors,
            factor_conf=conf,
            working_mem=tuple(self._ep_working_mem[-8:]),
        )

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        """Bit-exact immutable snapshot of all long-term learned state."""
        return {
            "action_trials": self._action_trials.copy(),
            "next_act": self._next_act,
            "prev_act": self._prev_act,
            "probe_act": self._probe_act,
            "activate_act": self._activate_act,
            "source_alpha": dict(sorted(self._source_alpha.items())),
            "source_beta": dict(sorted(self._source_beta.items())),
            "operator_schemas": copy.deepcopy(self._operator_schemas),
            "train_episodes_seen": int(self._train_episodes_seen),
        }


class StandardRAGAgent(_BaseStep5BAgent):
    """Baseline 1: Flat BM25 + dense reranking top-1 RAG without provenance weighting or falsification."""

    def __init__(self, n_actions: int = 4, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(
            n_actions=n_actions,
            use_provenance=False,
            use_falsification=False,
            use_graph_rag=False,
            seed=seed,
            **kwargs,
        )


class ProvenanceMetadataRAGAgent(_BaseStep5BAgent):
    """Baseline 2: Flat BM25 + dense + provenance metadata scoring without experimental falsification."""

    def __init__(self, n_actions: int = 4, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(
            n_actions=n_actions,
            use_provenance=True,
            use_falsification=False,
            use_graph_rag=False,
            seed=seed,
            **kwargs,
        )


class CLIOFalsificationRAGAgent(_BaseStep5BAgent):
    """Step 5B Plan A: Hybrid BM25+dense + provenance prior + closed-loop experimental falsification."""

    def __init__(self, n_actions: int = 4, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(
            n_actions=n_actions,
            use_provenance=True,
            use_falsification=True,
            use_graph_rag=False,
            seed=seed,
            **kwargs,
        )


class CLIOGraphRAGAgent(_BaseStep5BAgent):
    """Step 5B Plan B: Plan A + Lightweight local SQLite Entity-Relation GraphRAG for multi-hop chains."""

    def __init__(self, n_actions: int = 4, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(
            n_actions=n_actions,
            use_provenance=True,
            use_falsification=True,
            use_graph_rag=True,
            seed=seed,
            **kwargs,
        )
