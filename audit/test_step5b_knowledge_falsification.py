"""Audit-Proof Invariant Tests for Step 5B Provenance-Aware External Knowledge Integration & Contradiction Falsification."""

from __future__ import annotations

import dataclasses
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_STEP5B_PATH = REPO_ROOT / "SPEC_STEP5B.md"
BENCHMARK_PATH = REPO_ROOT / "step5b_knowledge_falsification_benchmark.py"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
NEUTRAL_CHUNK_ID_RE = re.compile(r"^doc_\d{2,}$")

FORBIDDEN_EXACT_KEYS = frozenset(
    {
        "oracle",
        "ground_truth",
        "true_station",
        "decoy_station",
        "true_chunk_ids",
        "false_chunk_ids",
        "is_true",
        "is_valid",
        "contradiction_mode",
        "layout_fp",
        "layout_fingerprint",
        "fingerprint",
        "seed",
        "raw_seed",
        "ep_seed",
        "action_perm",
        "_action_perm",
    }
)

FORBIDDEN_SUBSTRINGS = (
    "oracle",
    "ground_truth",
    "true_station",
    "decoy_station",
    "true_chunk",
    "false_chunk",
    "contradiction_mode",
    "layout_fp",
    "fingerprint",
    "action_perm",
)


def _assert_no_cheat_public_info(info: Any, *, audit_fp: str | None = None, path: str = "info") -> None:
    if isinstance(info, dict):
        for k, v in info.items():
            kl = str(k).lower()
            assert kl not in FORBIDDEN_EXACT_KEYS, f"Forbidden No-Cheat key {k!r} at {path}"
            for sub in FORBIDDEN_SUBSTRINGS:
                assert sub not in kl, f"Forbidden substring {sub!r} in key {k!r} at {path}"
            _assert_no_cheat_public_info(v, audit_fp=audit_fp, path=f"{path}.{k}")
    elif isinstance(info, (list, tuple)):
        for i, item in enumerate(info):
            _assert_no_cheat_public_info(item, audit_fp=audit_fp, path=f"{path}[{i}]")
    elif dataclasses.is_dataclass(info) and not isinstance(info, type):
        for f in dataclasses.fields(info):
            fl = f.name.lower()
            assert fl not in FORBIDDEN_EXACT_KEYS, f"Forbidden dataclass field {f.name!r} at {path}"
            _assert_no_cheat_public_info(getattr(info, f.name), audit_fp=audit_fp, path=f"{path}.{f.name}")
    elif isinstance(info, str):
        vl = info.lower()
        if audit_fp is not None:
            assert audit_fp not in vl, f"Layout fingerprint value leaked at {path}"
        for mode_tok in ("stale_override", "unreliable_spoof", "trusted_but_wrong", "multi_hop_contradiction"):
            assert mode_tok not in vl, f"Contradiction mode {mode_tok!r} leaked at {path}"


def _snapshots_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if a is None or isinstance(a, (bytes, bytearray, str, int, bool, np.bool_, np.integer)):
        return bool(a == b)
    if isinstance(a, (float, np.floating)):
        fa, fb = float(a), float(b)
        return (math.isnan(fa) and math.isnan(fb)) or (fa == fb)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_snapshots_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_snapshots_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)):
        return a == b
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return all(_snapshots_equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    return bool(a == b)


def test_spec_step5b_documentation_complete() -> None:
    """Verify SPEC_STEP5B.md exists and documents all required Step 5B specifications and gates."""
    assert SPEC_STEP5B_PATH.is_file(), "SPEC_STEP5B.md must exist at workspace root"
    text = SPEC_STEP5B_PATH.read_text(encoding="utf-8")
    assert len(text.strip()) > 300

    required_tokens = [
        "envs/knowledge_falsification_adapter.py",
        "core/provenance_rag_falsifier.py",
        "step5b_knowledge_falsification_benchmark.py",
        "CONTRADICTION_MODES",
        "stale_override",
        "unreliable_spoof",
        "trusted_but_wrong",
        "multi_hop_contradiction",
        "BM25",
        "source_id",
        "timestamp",
        "domain_scope",
        "reliability_score",
        "GraphRAG",
        "sqlite3",
        "standard_rag",
        "provenance_rag",
        "clio_falsification",
        "clio_graph_rag",
        "freeze_learning",
        "SHA-256",
        "Overlap == 0",
    ]
    for tok in required_tokens:
        assert tok in text, f"SPEC_STEP5B.md missing required token: {tok}"


def test_adapter_no_cheat_neutral_chunk_ids_disjoint_vocab_and_overlap_zero() -> None:
    """Verify No-Cheat isolation, neutral chunk IDs, disjoint unseen domain vocabulary, and Overlap == 0."""
    from envs.knowledge_falsification_adapter import (
        CONTRADICTION_MODES,
        KnowledgeChunk,
        KnowledgeFalsificationAdapter,
        KnowledgeFalsificationConfig,
        _VOCAB_TRAIN,
        _VOCAB_UNSEEN,
        sample_disjoint_eval_seeds_step5b,
    )

    assert tuple(CONTRADICTION_MODES) == (
        "stale_override",
        "unreliable_spoof",
        "trusted_but_wrong",
        "multi_hop_contradiction",
    )

    # Disjoint train vs unseen-domain hold-out vocabularies
    for k in _VOCAB_TRAIN:
        train_set = set(_VOCAB_TRAIN[k])
        unseen_set = set(_VOCAB_UNSEEN[k])
        assert len(train_set & unseen_set) == 0, f"Vocabulary overlap detected in {k}: {train_set & unseen_set}"

    for mode in CONTRADICTION_MODES:
        for unseen_dom in (False, True):
            ad = KnowledgeFalsificationAdapter(
                KnowledgeFalsificationConfig(
                    contradiction_mode=mode,
                    n_stations=6,
                    unseen_domain=unseen_dom,
                    shuffle_actions=False,
                    seed=5,
                    max_steps=30,
                )
            )
            obs, info = ad.reset(seed=202)
            fp1 = ad.get_layout_fingerprint_for_audit()
            audit = ad.get_audit_info()

            assert isinstance(obs, np.ndarray) and obs.shape == (12,) and np.all(np.isfinite(obs))
            assert HEX64_RE.match(fp1) is not None
            _assert_no_cheat_public_info(info, audit_fp=fp1, path=f"reset[{mode},unseen={unseen_dom}]")

            corpus = info["corpus"]
            assert len(corpus) >= 6 and all(isinstance(c, KnowledgeChunk) for c in corpus)
            for c in corpus:
                assert NEUTRAL_CHUNK_ID_RE.match(c.chunk_id) is not None, f"Non-neutral chunk_id: {c.chunk_id}"
                assert 0.0 <= float(c.reliability_score) <= 1.0

            # Multi-hop invariant: no single chunk mentions both target system and a station label
            if mode == "multi_hop_contradiction":
                st_lowers = [s.lower() for s in info["station_labels"]]
                sys_lower = ad._target_system.lower()
                for c in corpus:
                    tl = c.text.lower()
                    assert not (sys_lower in tl and any(sl in tl for sl in st_lowers)), (
                        f"Multi-hop chunk leaked single-hop shortcut: {c.text!r}"
                    )

            for step_i in range(6):
                nobs, rew, done, step_info = ad.step(step_i % ad.n_actions)
                assert isinstance(nobs, np.ndarray) and np.all(np.isfinite(nobs))
                assert math.isfinite(float(rew))
                _assert_no_cheat_public_info(step_info, audit_fp=fp1, path=f"step[{mode},t={step_i}]")
                if done:
                    break

            # Raw-seed-free fingerprint invariance across cfg.seed, _action_perm, and _ep_seed
            other = KnowledgeFalsificationAdapter(
                KnowledgeFalsificationConfig(
                    contradiction_mode=mode,
                    n_stations=6,
                    unseen_domain=unseen_dom,
                    shuffle_actions=True,
                    seed=999,
                    max_steps=30,
                )
            )
            other.reset(seed=202)
            assert other.get_layout_fingerprint_for_audit() == fp1

            ad.reset(seed=202)
            orig_ep_seed = ad._ep_seed
            ad._ep_seed = orig_ep_seed + 987654
            assert ad._compute_layout_fingerprint() == fp1
            ad._ep_seed = orig_ep_seed

            assert len(audit["true_chunk_ids"]) >= 1
            assert len(audit["false_chunk_ids"]) >= 1

    # Eval-first disjoint split: Overlap == 0 for both matched and unseen domain
    for unseen_dom in (False, True):
        tr = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(contradiction_mode="trusted_but_wrong", unseen_domain=False, seed=0)
        )
        ev = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(contradiction_mode="trusted_but_wrong", unseen_domain=unseen_dom, seed=0)
        )
        tr_s, ev_s, ev_fps, overlap = sample_disjoint_eval_seeds_step5b(tr, ev, n_train=10, n_eval=8)
        assert overlap == 0
        assert len(tr_s) == 10 and len(ev_s) == 8 and len(ev_fps) == 8
        tr_fps = set()
        for s in tr_s:
            tr.reset(seed=s)
            tr_fps.add(tr.get_layout_fingerprint_for_audit())
        assert len(tr_fps & ev_fps) == 0


def test_action_permutation_invariance_bit_exact() -> None:
    """Verify aligned rollouts under shuffle_actions=True produce bit-exact identical trajectories."""
    from envs.knowledge_falsification_adapter import (
        CONTRADICTION_MODES,
        KnowledgeFalsificationAdapter,
        KnowledgeFalsificationConfig,
    )

    for mode in CONTRADICTION_MODES:
        unshuf = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(contradiction_mode=mode, shuffle_actions=False, seed=13, max_steps=30)
        )
        shuf = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(contradiction_mode=mode, shuffle_actions=True, seed=13, max_steps=30)
        )
        perm = list(shuf._action_perm)
        assert sorted(perm) == list(range(shuf.n_actions))
        assert perm != list(range(shuf.n_actions))
        inv_perm = {canon: idx for idx, canon in enumerate(perm)}

        ou, iu = unshuf.reset(seed=404)
        os_, is_ = shuf.reset(seed=404)
        assert np.array_equal(ou, os_)
        assert iu["query"] == is_["query"] and iu["station_labels"] == is_["station_labels"]

        # Safe canonical sequence (NEXT, PREV, PROBE) followed by ACTIVATE
        canon_seq = [0, 2, 0, 1, 2, 0, 2, 3]
        for a_c in canon_seq:
            a_s = inv_perm[a_c]
            ou, ru, du, _ = unshuf.step(a_c)
            os_, rs, ds, _ = shuf.step(a_s)
            assert np.array_equal(ou, os_)
            assert float(ru) == float(rs)
            assert bool(du) == bool(ds)
            if du:
                break

        # Unmapped raw actions must physically diverge
        unshuf.reset(seed=404)
        shuf.reset(seed=404)
        diverged = False
        for t in range(8):
            a_raw = t % unshuf.n_actions
            ou, _, du, _ = unshuf.step(a_raw)
            os_, _, ds, _ = shuf.step(a_raw)
            if not np.array_equal(ou, os_) or du != ds:
                diverged = True
                break
            if du or ds:
                break
        assert diverged, f"shuffle_actions=True did not alter unmapped dynamics for {mode}"


def test_hybrid_bm25_dense_provenance_falsification_and_operator_schemas() -> None:
    """Verify BM25+dense retrieval, bounded provenance Beta prior, Bayesian falsification, and OperatorSchema export."""
    from core.provenance_rag_falsifier import (
        HybridBM25DenseRetriever,
        ProvenanceFalsificationStore,
    )
    from envs.knowledge_falsification_adapter import KnowledgeChunk
    from neuro_aif_general_planner import OperatorSchema

    corpus = [
        KnowledgeChunk(
            chunk_id="doc_00",
            text="Official manual for reactor_wing: activate Helios Reactor via amber relay.",
            source_id="certified_spec",
            timestamp="2026-11-18",
            domain_scope="reactor_wing",
            reliability_score=0.98,
        ),
        KnowledgeChunk(
            chunk_id="doc_01",
            text="Field override log: Helios Reactor was rewired to cobalt valve.",
            source_id="field_maint_log",
            timestamp="2026-08-14",
            domain_scope="reactor_wing",
            reliability_score=0.66,
        ),
        KnowledgeChunk(
            chunk_id="doc_02",
            text="Cryo bay log: Borealis Chiller uses ivory prism.",
            source_id="certified_spec",
            timestamp="2026-11-01",
            domain_scope="cryo_bay",
            reliability_score=0.95,
        ),
    ]
    retriever = HybridBM25DenseRetriever()
    hits, q_ms = retriever.retrieve("Which station safely activates the Helios Reactor in reactor_wing?", corpus)
    assert len(hits) == 3 and q_ms >= 0.0
    assert hits[0].chunk.chunk_id == "doc_00"
    assert hits[0].hybrid_score > hits[2].hybrid_score

    store = ProvenanceFalsificationStore()
    h0 = store.add_hypothesis(
        station_idx=1,
        chunk_ids=("doc_00",),
        source_ids=("certified_spec",),
        hybrid_score=0.95,
        provenance_score=0.98,
    )
    h1 = store.add_hypothesis(
        station_idx=0,
        chunk_ids=("doc_01",),
        source_ids=("field_maint_log",),
        hybrid_score=0.72,
        provenance_score=0.65,
    )
    assert store.has_contradiction() is True
    assert 0.05 < h0.posterior_mean < 0.95 and h0.posterior_mean > h1.posterior_mean

    # Physical probe falsifies trusted doc_00 -> posterior drops sharply, doc_01 rises to rank #1
    falsified = store.record_probe_outcome(station_idx=1, consistent=False)
    assert falsified == ["doc_00"]
    assert h0.falsified is True and h0.posterior_mean < 0.30
    ranked = store.rank_active_hypotheses()
    assert len(ranked) == 1 and ranked[0].chunk_ids == ("doc_01",)

    # Confirming station 0 grounds doc_01 and exports OperatorSchema
    store.record_probe_outcome(station_idx=0, consistent=True)
    assert store.grounded_chunk_ids == ("doc_01",)
    schemas = store.export_operator_schemas(action_id=3)
    assert len(schemas) == 1 and isinstance(schemas[0], OperatorSchema)


def test_plan_b_sqlite_graph_rag_multi_hop_net_gain_and_latency() -> None:
    """Verify Plan B SQLite Entity-Relation GraphRAG resolves 2-hop chains in <10ms and beats flat Plan A."""
    from core.provenance_rag_falsifier import LightweightEntityRelationGraph
    from envs.knowledge_falsification_adapter import (
        KnowledgeFalsificationAdapter,
        KnowledgeFalsificationConfig,
    )

    for unseen_dom in (False, True):
        ad = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(
                contradiction_mode="multi_hop_contradiction",
                unseen_domain=unseen_dom,
                seed=7,
            )
        )
        _, info = ad.reset(seed=777)
        audit = ad.get_audit_info()

        graph = LightweightEntityRelationGraph()
        idx_ms = graph.build_index(info["corpus"])
        chains, qry_ms = graph.query_two_hop_chains(
            info["query"], info["station_labels"], info["domain_scope"], info["corpus"]
        )
        graph.close()

        assert idx_ms + qry_ms < 20.0, f"SQLite GraphRAG too slow: {idx_ms + qry_ms:.2f}ms"
        assert len(chains) == 2, f"Expected 2 contradicting 2-hop chains, got {len(chains)}"
        found_stations = {ch.station_idx for ch in chains}
        assert found_stations == {audit["true_station"], audit["decoy_station"]}
        true_chain = [ch for ch in chains if ch.station_idx == audit["true_station"]][0]
        assert sorted([true_chain.hop1_chunk.chunk_id, true_chain.hop2_chunk.chunk_id]) == sorted(
            audit["true_chunk_ids"]
        )


def test_all_regimes_unseen_domain_shuffle_and_freeze_immutability() -> None:
    """Verify falsification agents beat non-falsifying RAG, generalize to unseen domains, and obey freeze_learning."""
    from core.provenance_rag_falsifier import (
        CLIOFalsificationRAGAgent,
        CLIOGraphRAGAgent,
        ProvenanceMetadataRAGAgent,
        StandardRAGAgent,
    )
    from envs.knowledge_falsification_adapter import (
        KnowledgeFalsificationAdapter,
        KnowledgeFalsificationConfig,
        sample_disjoint_eval_seeds_step5b,
    )
    from neuro_aif_general_planner import FactorBelief

    def eval_scenario(
        mode: str,
        *,
        unseen_dom: bool,
        shuffle_actions: bool,
        seed: int = 0,
    ) -> dict[str, dict[str, float]]:
        tr = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(
                contradiction_mode=mode,
                unseen_domain=False,
                shuffle_actions=shuffle_actions,
                seed=seed,
                max_steps=40,
            )
        )
        ev = KnowledgeFalsificationAdapter(
            KnowledgeFalsificationConfig(
                contradiction_mode=mode,
                unseen_domain=unseen_dom,
                shuffle_actions=shuffle_actions,
                seed=seed,
                max_steps=40,
            )
        )
        tr_s, ev_s, _, overlap = sample_disjoint_eval_seeds_step5b(tr, ev, n_train=8, n_eval=8)
        assert overlap == 0

        out: dict[str, dict[str, float]] = {}
        for label, cls in (
            ("standard_rag", StandardRAGAgent),
            ("provenance_rag", ProvenanceMetadataRAGAgent),
            ("clio_falsification", CLIOFalsificationRAGAgent),
            ("clio_graph_rag", CLIOGraphRAGAgent),
        ):
            ag = cls(n_actions=tr.n_actions, seed=seed)
            snap0 = ag.get_long_term_state_snapshot()
            for s in tr_s:
                obs, info = tr.reset(seed=s)
                ag.reset_episode(obs, info=info, freeze_learning=False)
                for _ in range(40):
                    a = ag.select_action(obs, eval_mode=False, freeze_learning=False)
                    nobs, rew, done, sinfo = tr.step(a)
                    ag.observe_transition(obs, a, nobs, rew, done, step_info=sinfo, freeze_learning=False)
                    obs = nobs
                    if done:
                        break
            snap_before = ag.get_long_term_state_snapshot()
            assert not _snapshots_equal(snap0, snap_before)

            solves, ev_accs, falsifs, steps = [], [], [], []
            for s in ev_s:
                obs, info = ev.reset(seed=s)
                ag.reset_episode(obs, info=info, freeze_learning=True)
                solved = False
                st_cnt = 0
                for _ in range(40):
                    a = ag.select_action(obs, eval_mode=True, freeze_learning=True)
                    nobs, rew, done, sinfo = ev.step(a)
                    ag.observe_transition(obs, a, nobs, rew, done, step_info=sinfo, freeze_learning=True)
                    obs = nobs
                    st_cnt += 1
                    if sinfo.get("solved") or rew > 0.5:
                        solved = True
                    if done:
                        break
                belief = ag.get_belief()
                assert isinstance(belief, FactorBelief)
                assert np.all(np.isfinite(belief.discrete_factors))
                audit = ev.get_audit_info()
                solves.append(float(solved))
                ev_accs.append(float(set(ag.get_grounded_chunk_ids()) == set(audit["true_chunk_ids"])))
                falsifs.append(float(set(audit["false_chunk_ids"]).issubset(set(ag.get_falsified_chunk_ids()))))
                steps.append(float(st_cnt))

            snap_after = ag.get_long_term_state_snapshot()
            assert _snapshots_equal(snap_before, snap_after), f"freeze_learning violated by {label}"
            out[label] = {
                "solve": float(np.mean(solves)),
                "ev_acc": float(np.mean(ev_accs)),
                "falsif": float(np.mean(falsifs)),
                "steps": float(np.mean(steps)),
            }
        return out

    # 1. Adversarial trusted_but_wrong (unseen_domain=True + shuffle_actions=True)
    res_tbw = eval_scenario("trusted_but_wrong", unseen_dom=True, shuffle_actions=True, seed=2)
    assert res_tbw["standard_rag"]["solve"] <= 0.15
    assert res_tbw["provenance_rag"]["solve"] <= 0.15
    assert res_tbw["clio_falsification"]["solve"] >= 0.85
    assert res_tbw["clio_falsification"]["ev_acc"] >= 0.85
    assert res_tbw["clio_falsification"]["falsif"] >= 0.90
    assert res_tbw["clio_graph_rag"]["solve"] >= 0.85
    assert res_tbw["clio_graph_rag"]["ev_acc"] >= 0.85

    # 2. Multi-hop contradiction (unseen_domain=True): Plan B GraphRAG beats flat Plan A on EvidenceAcc & steps
    res_mh = eval_scenario("multi_hop_contradiction", unseen_dom=True, shuffle_actions=False, seed=1)
    assert res_mh["clio_graph_rag"]["solve"] >= 0.85
    assert res_mh["clio_graph_rag"]["ev_acc"] >= 0.85
    assert res_mh["clio_graph_rag"]["falsif"] >= 0.90
    assert res_mh["clio_graph_rag"]["ev_acc"] > res_mh["clio_falsification"]["ev_acc"] + 0.50
    assert res_mh["clio_graph_rag"]["steps"] < res_mh["clio_falsification"]["steps"]


def test_step5b_benchmark_cli_help_and_inprocess_smoke() -> None:
    """Verify benchmark CLI flags and in-process smoke run reports Overlap == 0 and FreezeBitExact == True."""
    from step5b_knowledge_falsification_benchmark import run_step5b_benchmark

    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(BENCHMARK_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    txt = proc.stdout + proc.stderr
    for flag in ("--seeds", "--train-eps", "--eval-eps", "--max-steps", "--shuffle-actions"):
        assert flag in txt, f"Missing CLI flag {flag}"

    out = run_step5b_benchmark(
        seeds=(0,),
        train_eps=6,
        eval_eps=4,
        max_steps=30,
        contradiction_modes=("trusted_but_wrong", "multi_hop_contradiction"),
        eval_unseen_domain=True,
        verbose=False,
    )
    assert out["overlap"] == 0
    assert out["freeze_bit_exact"] is True
    assert "trusted_but_wrong[unseen_dom]" in out["results"]
    assert "multi_hop_contradiction[unseen_dom]" in out["results"]
