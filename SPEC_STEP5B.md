# SPEC_STEP5B.md — Step 5B: Provenance-Aware External Knowledge Integration & Experimental Contradiction Falsification

## 1. Objective & Architectural Role

Step 5B extends NEURO-AIF / CLIO from isolated single-hint priors (Step 4A) to **multi-document external knowledge integration under contradiction, staleness, untrusted sources, and multi-hop relational chains**, strictly following `MASTER_TECHNICAL_BLUEPRINT.md` Section 8.2:
1. **Plan A — Hybrid Retrieval (BM25 + Lightweight Dense Reranking) + Provenance & Contradiction Falsification Store (`core/provenance_rag_falsifier.py`)**:
   - Every external knowledge chunk carries explicit provenance metadata: `(chunk_id, text, source_id, timestamp, domain_scope, reliability_score)` with **zero ground-truth validity labels**.
   - Hybrid retrieval combines lexical **BM25** and character/token **dense cosine reranking** to surface relevant and contradicting claims.
   - Instead of blindly trusting the highest-BM25 or highest-metadata chunk, `ProvenanceFalsificationStore` models claim posteriors with provenance-weighted Beta priors $(\alpha_0, \beta_0)$ and executes **closed-loop experimental / cross-check falsification** via safe diagnostic probes in the live environment, rejecting falsified claims (`FalsifRate >= 90%`) and grounding the surviving supporting chunk(s) (`EvidenceAcc >= 80%`).
2. **Plan B — Lightweight Local SQLite Entity-Relation GraphRAG (`LightweightEntityRelationGraph`)**:
   - Activated and benchmarked explicitly against flat Plan A retrieval on multi-hop relational contradiction tasks (`multi_hop_contradiction`) where no single document connects the query entity to the physical target station.
   - Adoption is strictly evidence-gated: Plan B reports both **net accuracy/grounding gain** and **index/query latency (`IndexMs`, `QueryMs`)** relative to Plan A.
3. **Strict Audit-Proof Guarantees**:
   - Zero modifications to all **34 frozen Step 1–5A files**.
   - Strict **No-Cheat** isolation (zero ground-truth doc IDs, target stations, contradiction modes, seeds, action permutations, or layout fingerprints in public `reset()`/`step()` outputs or `KnowledgeChunk`).
   - Eval-first raw-seed-free **SHA-256** layout + corpus fingerprinting enforcing **`Overlap == 0`**.
   - Full **action-permutation invariance** (`shuffle_actions=True` bit-exact aligned rollouts).
   - Bit-exact **`freeze_learning=True`** long-term state snapshots across evaluation and **unseen-domain zero-shot hold-out** (`unseen_domain=True`, lexically disjoint entities/stations/sources).
   - Unified contract bridge: agents emit `neuro_aif_general_planner.FactorBelief` and export verified claims as `neuro_aif_general_planner.OperatorSchema`.

---

## 2. Multi-Document Contradiction Environment (`envs/knowledge_falsification_adapter.py`)

### 2.1 Contradiction Regimes (`CONTRADICTION_MODES`)
`CONTRADICTION_MODES = ('stale_override', 'unreliable_spoof', 'trusted_but_wrong', 'multi_hop_contradiction')`:
- **`stale_override`**: An older high-BM25 manual conflicts with a newer engineering erratum; the newer erratum is physically true.
- **`unreliable_spoof`**: A keyword-stuffed low-reliability spoofed post (`reliability_score ~ 0.20`) ranks #1 in lexical BM25, conflicting with a high-reliability certified specification.
- **`trusted_but_wrong`** *(Adversarial Falsification Stress Test)*: The **newest, highest-reliability, top-BM25** document is **physically FALSE** in the live environment, while a contradicting secondary field log is TRUE. Any non-falsifying RAG (`standard_rag` or `provenance_rag`) fails (~0%), proving experimental falsification is strictly necessary.
- **`multi_hop_contradiction`** *(Plan A vs Plan B GraphRAG Gate)*: Two contradicting 2-hop chains (`QueryEntity -> IntermediateConduit -> TargetStation`) where no single chunk links query to station, testing whether lightweight SQLite Entity-Relation GraphRAG yields a decisive net gain in `EvalSolve` and `EvidenceAcc` over flat hybrid retrieval.

### 2.2 Fixed Black-Box Contract & Action Semantics
- `KnowledgeFalsificationConfig(contradiction_mode='trusted_but_wrong', n_stations=6, unseen_domain=False, shuffle_actions=False, seed=0, max_steps=40)`
- Fixed `n_actions = 4` (`NEXT`, `PREV`, `PROBE` [safe diagnostic consistency test], `ACTIVATE` [terminal commitment: `+1.0` on true station, `-1.0` episode termination on decoy station]), transparently permuted via `_action_perm` under `shuffle_actions=True`.
- Fixed numeric observation `obs: float32[12]` (`obs[0:6]` cursor one-hot, `obs[6]` `probe_consistent`, `obs[7]` `probe_falsified`, `obs[8]` `probed_this_step`, `obs[9]` `activate_failed`, `obs[10]` normalized cursor, `obs[11]` normalized step).
- Public `reset()` info exposes only `{"step", "n_stations", "solved", "query", "domain_scope", "station_labels", "corpus"}`. Ground truth resides exclusively in `get_audit_info()` and `get_layout_fingerprint_for_audit()`.

---

## 3. Retrieval, Falsification, and GraphRAG Architecture (`core/provenance_rag_falsifier.py`)

### 3.1 Hybrid BM25 + Dense Reranking (`HybridBM25DenseRetriever`)
- Pure-NumPy **BM25** (`k1=1.5, b=0.75`) combined with deterministic hashed character-ngram + token dense projections (`dim=128`, L2-normalized cosine similarity) for hybrid relevance scoring:
  `score_hybrid(q, d) = 0.55 * norm_bm25(q, d) + 0.45 * cosine_dense(q, d)`

### 3.2 Provenance Prior & Bayesian Experimental Falsification (`ProvenanceFalsificationStore`)
- Combines hybrid retrieval score with provenance metadata (`timestamp` recency, `reliability_score`, `domain_scope` match) into an initial soft Beta prior $(\alpha_0, \beta_0)$ per candidate claim (bounded strictly away from 0/1 so no document is treated as infallible).
- When the agent executes `PROBE` at a station claimed by chunk(s) $c$:
  - `probe_falsified == 1` triggers a sharp Bayesian falsification update ($\beta_c \leftarrow \beta_c + w_{\text{falsify}}$), collapsing $P(\text{valid}_c \mid \text{obs}) \to 0$ and marking $c$ as falsified.
  - `probe_consistent == 1` confirms the claim ($\alpha_c \leftarrow \alpha_c + w_{\text{confirm}}$), records the verified `grounded_chunk_ids`, and exports an `OperatorSchema`.

### 3.3 Plan B: Lightweight Local SQLite Entity-Relation GraphRAG (`LightweightEntityRelationGraph`)
- Uses Python standard-library `sqlite3` (`:memory:`) to index extracted `(head, relation, tail, chunk_id, source_id, timestamp, reliability_score)` triples from the episode corpus.
- Resolves 2-hop chains (`query_entity -> bridge_entity -> station_label`) via SQL self-join, yielding structured candidate chains `(hop1_chunk_id, hop2_chunk_id, station_idx)` ranked by joint provenance prior and fed directly into the same closed-loop `PROBE` falsification loop.

---

## 4. Fair Comparison Agents & `freeze_learning=True` Invariance

All four agents share identical black-box action-operator discovery, identical episode budgets, `FactorBelief` output, and bit-exact `freeze_learning=True` long-term state snapshots:
1. **`standard_rag` (`StandardRAGAgent`)**: Flat BM25 + dense reranking top-1 retrieval; commits without provenance weighting or experimental falsification.
2. **`provenance_rag` (`ProvenanceMetadataRAGAgent`)**: Flat BM25 + dense + provenance metadata scoring; commits without experimental falsification.
3. **`clio_falsification` (`CLIOFalsificationRAGAgent`, Plan A)**: Flat hybrid retrieval + provenance prior + closed-loop `PROBE` experimental falsification.
4. **`clio_graph_rag` (`CLIOGraphRAGAgent`, Plan B)**: Hybrid retrieval + local SQLite Entity-Relation GraphRAG + provenance prior + closed-loop `PROBE` experimental falsification.

---

## 5. Benchmark Protocol (`step5b_knowledge_falsification_benchmark.py`) & Acceptance Gates

- **CLI Flags**: `--seeds`, `--train-eps`, `--eval-eps`, `--max-steps`, `--shuffle-actions`.
- **Evaluated Regimes**: All 4 `CONTRADICTION_MODES` under both matched domain (`unseen_domain=False`) and zero-shot unseen domain hold-out (`unseen_domain=True`), plus `--shuffle-actions`.
- **Acceptance Gates**:
  1. `Overlap == 0` across all train/eval splits (Eval-first raw-seed-free SHA-256).
  2. `FreezeBitExact == True` for all 4 agents during evaluation.
  3. `clio_falsification` and `clio_graph_rag` achieve **`EvalSolve >= 80%`**, **`EvidenceAcc >= 80%`**, and **`FalsifRate >= 90%`** on `stale_override`, `unreliable_spoof`, and `trusted_but_wrong` (decisively beating `standard_rag` and `provenance_rag`).
  4. On `multi_hop_contradiction`, Plan B `clio_graph_rag` achieves **`EvalSolve >= 80%`** and **`EvidenceAcc >= 80%`**, demonstrating a clear net gain over flat Plan A while keeping `IndexMs + QueryMs < 5.0 ms`.
  5. Zero modifications to all 34 frozen Step 1–5A files and 100% pass across all regression tests.
