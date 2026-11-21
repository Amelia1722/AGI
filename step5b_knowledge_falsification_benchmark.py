"""NEURO-AIF Step 5B — Provenance-Aware External Knowledge & Experimental Contradiction Falsification Benchmark.

Evaluates 4 fair black-box agents across all 4 `CONTRADICTION_MODES` under both matched domain and
zero-shot unseen-domain hold-out (`unseen_domain=False -> True`), with optional `--shuffle-actions`:
- `standard_rag` (`StandardRAGAgent`): flat BM25 + dense reranking, no provenance / no falsification.
- `provenance_rag` (`ProvenanceMetadataRAGAgent`): flat BM25 + dense + provenance metadata, no falsification.
- `clio_falsification` (`CLIOFalsificationRAGAgent`, Plan A): hybrid + provenance + experimental falsification.
- `clio_graph_rag` (`CLIOGraphRAGAgent`, Plan B): Plan A + lightweight local SQLite Entity-Relation GraphRAG.

Reports `EvalSolve`, `EvidenceAcc` (exact supporting chunk set match), `FalsifRate` (false claim rejection),
`MeanSteps`, `IndexMs` / `QueryMs` (Plan A vs Plan B overhead), `Overlap == 0`, and `FreezeBitExact == True`.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from typing import Any, Sequence

import numpy as np

from core.provenance_rag_falsifier import (
    CLIOFalsificationRAGAgent,
    CLIOGraphRAGAgent,
    ProvenanceMetadataRAGAgent,
    StandardRAGAgent,
)
from envs.knowledge_falsification_adapter import (
    CONTRADICTION_MODES,
    KnowledgeFalsificationAdapter,
    KnowledgeFalsificationConfig,
    sample_disjoint_eval_seeds_step5b,
)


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


def _run_episode(
    adapter: KnowledgeFalsificationAdapter,
    agent: Any,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs, info=info, freeze_learning=freeze_learning)

    solved = False
    steps = 0
    for _ in range(int(max_steps)):
        act = int(agent.select_action(obs, eval_mode=eval_mode, freeze_learning=freeze_learning))
        nobs, rew, done, step_info = adapter.step(act)
        agent.observe_transition(
            obs,
            act,
            nobs,
            float(rew),
            bool(done),
            step_info=step_info,
            freeze_learning=freeze_learning,
        )
        obs = nobs
        steps += 1
        if bool(step_info.get("solved", False)) or float(rew) > 0.5:
            solved = True
        if done:
            break

    audit = adapter.get_audit_info()
    true_chunks = set(audit["true_chunk_ids"])
    false_chunks = set(audit["false_chunk_ids"])
    grounded = set(agent.get_grounded_chunk_ids())
    falsified = set(agent.get_falsified_chunk_ids())
    idx_ms, qry_ms = agent.get_retrieval_timings_ms()

    evidence_acc = 1.0 if (true_chunks and grounded == true_chunks) else 0.0
    falsif_ok = 1.0 if (false_chunks and false_chunks.issubset(falsified)) else 0.0

    return {
        "solved": float(solved),
        "evidence_acc": float(evidence_acc),
        "falsif_rate": float(falsif_ok),
        "steps": int(steps),
        "index_ms": float(idx_ms),
        "query_ms": float(qry_ms),
    }


def run_step5b_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2),
    train_eps: int = 12,
    eval_eps: int = 12,
    max_steps: int = 40,
    shuffle_actions: bool = False,
    contradiction_modes: Sequence[str] = CONTRADICTION_MODES,
    eval_unseen_domain: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full Step 5B multi-regime provenance RAG, falsification, and Plan B GraphRAG benchmark."""
    t_start = time.perf_counter()
    seed_list = [int(s) for s in seeds]
    results: dict[str, Any] = {}
    total_overlap = 0
    all_freeze_exact = True

    agent_specs = (
        ("standard_rag", StandardRAGAgent),
        ("provenance_rag", ProvenanceMetadataRAGAgent),
        ("clio_falsification", CLIOFalsificationRAGAgent),
        ("clio_graph_rag", CLIOGraphRAGAgent),
    )

    domain_splits: list[tuple[str, bool]] = [("matched", False)]
    if eval_unseen_domain:
        domain_splits.append(("unseen_dom", True))

    if verbose:
        print(
            f"=== Step 5B Provenance RAG & Contradiction Falsification Benchmark "
            f"(seeds={seed_list}, train_eps={train_eps}, eval_eps={eval_eps}, "
            f"max_steps={max_steps}, shuffle_actions={shuffle_actions}) ==="
        )

    for mode in contradiction_modes:
        for dom_tag, unseen_dom in domain_splits:
            cell_key = f"{mode}[{dom_tag}]"
            agg: dict[str, dict[str, list[float]]] = {
                lbl: {
                    "solve": [],
                    "evidence_acc": [],
                    "falsif_rate": [],
                    "steps": [],
                    "index_ms": [],
                    "query_ms": [],
                }
                for lbl, _ in agent_specs
            }
            cell_overlap = 0
            cell_freeze_exact = True

            for seed in seed_list:
                tr_ad = KnowledgeFalsificationAdapter(
                    KnowledgeFalsificationConfig(
                        contradiction_mode=mode,
                        n_stations=6,
                        unseen_domain=False,
                        shuffle_actions=bool(shuffle_actions),
                        seed=int(seed),
                        max_steps=int(max_steps),
                    )
                )
                ev_ad = KnowledgeFalsificationAdapter(
                    KnowledgeFalsificationConfig(
                        contradiction_mode=mode,
                        n_stations=6,
                        unseen_domain=bool(unseen_dom),
                        shuffle_actions=bool(shuffle_actions),
                        seed=int(seed),
                        max_steps=int(max_steps),
                    )
                )
                tr_seeds, ev_seeds, _ev_fps, overlap = sample_disjoint_eval_seeds_step5b(
                    tr_ad,
                    ev_ad,
                    n_train=int(train_eps),
                    n_eval=int(eval_eps),
                    eval_start_seed=70000 + int(seed) * 1000 + (500 if unseen_dom else 0),
                    train_start_seed=1000 + int(seed) * 1000,
                )
                assert overlap == 0
                cell_overlap += int(overlap)
                total_overlap += int(overlap)

                for label, cls in agent_specs:
                    agent = cls(n_actions=tr_ad.n_actions, seed=int(seed))
                    for s in tr_seeds:
                        _run_episode(
                            tr_ad, agent, s, int(max_steps), eval_mode=False, freeze_learning=False
                        )

                    snap_before = agent.get_long_term_state_snapshot()
                    ep_outs = [
                        _run_episode(
                            ev_ad, agent, s, int(max_steps), eval_mode=True, freeze_learning=True
                        )
                        for s in ev_seeds
                    ]
                    snap_after = agent.get_long_term_state_snapshot()
                    exact_eq = _snapshots_equal(snap_before, snap_after)
                    assert exact_eq, f"freeze_learning=True violated for {label} on {cell_key}"
                    cell_freeze_exact = cell_freeze_exact and exact_eq
                    all_freeze_exact = all_freeze_exact and exact_eq

                    agg[label]["solve"].append(float(np.mean([e["solved"] for e in ep_outs])))
                    agg[label]["evidence_acc"].append(float(np.mean([e["evidence_acc"] for e in ep_outs])))
                    agg[label]["falsif_rate"].append(float(np.mean([e["falsif_rate"] for e in ep_outs])))
                    agg[label]["steps"].append(float(np.mean([e["steps"] for e in ep_outs])))
                    agg[label]["index_ms"].append(float(np.mean([e["index_ms"] for e in ep_outs])))
                    agg[label]["query_ms"].append(float(np.mean([e["query_ms"] for e in ep_outs])))

            cell_summary: dict[str, Any] = {
                "overlap": int(cell_overlap),
                "freeze_bit_exact": bool(cell_freeze_exact),
            }
            for label, _ in agent_specs:
                cell_summary[label] = {
                    "eval_solve": float(np.mean(agg[label]["solve"])),
                    "evidence_acc": float(np.mean(agg[label]["evidence_acc"])),
                    "falsif_rate": float(np.mean(agg[label]["falsif_rate"])),
                    "mean_steps": float(np.mean(agg[label]["steps"])),
                    "index_ms": float(np.mean(agg[label]["index_ms"])),
                    "query_ms": float(np.mean(agg[label]["query_ms"])),
                }
            results[cell_key] = cell_summary

            if verbose:
                s_r = cell_summary["standard_rag"]
                p_r = cell_summary["provenance_rag"]
                c_f = cell_summary["clio_falsification"]
                c_g = cell_summary["clio_graph_rag"]
                print(
                    f"  [{cell_key:<35s}] Ov={cell_overlap} Frz={cell_freeze_exact} | "
                    f"std={s_r['eval_solve']*100:5.1f}%/{s_r['evidence_acc']*100:5.1f}% | "
                    f"prov={p_r['eval_solve']*100:5.1f}%/{p_r['evidence_acc']*100:5.1f}% | "
                    f"clio_A={c_f['eval_solve']*100:5.1f}%/{c_f['evidence_acc']*100:5.1f}% "
                    f"(F={c_f['falsif_rate']*100:5.1f}%, {c_f['mean_steps']:4.1f}st, q={c_f['query_ms']:.2f}ms) | "
                    f"graph_B={c_g['eval_solve']*100:5.1f}%/{c_g['evidence_acc']*100:5.1f}% "
                    f"(F={c_g['falsif_rate']*100:5.1f}%, {c_g['mean_steps']:4.1f}st, "
                    f"idx+q={c_g['index_ms']+c_g['query_ms']:.2f}ms)"
                )

    elapsed = float(time.perf_counter() - t_start)
    if verbose:
        print(
            f"=== Step 5B Summary | Overlap={total_overlap} | FreezeBitExact={all_freeze_exact} | "
            f"Elapsed={elapsed:.2f}s ==="
        )

    return {
        "results": results,
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "elapsed_sec": elapsed,
        "config": {
            "seeds": seed_list,
            "train_eps": int(train_eps),
            "eval_eps": int(eval_eps),
            "max_steps": int(max_steps),
            "shuffle_actions": bool(shuffle_actions),
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NEURO-AIF Step 5B: Provenance-Aware RAG, Experimental Contradiction Falsification & Plan B GraphRAG"
    )
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds (0..seeds-1).")
    parser.add_argument("--train-eps", type=int, default=12, help="Training episodes per seed.")
    parser.add_argument("--eval-eps", type=int, default=12, help="Frozen evaluation episodes per seed.")
    parser.add_argument("--max-steps", type=int, default=40, help="Max steps per episode.")
    parser.add_argument("--shuffle-actions", action="store_true", help="Permute discrete action IDs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_step5b_benchmark(
        seeds=tuple(range(int(args.seeds))),
        train_eps=int(args.train_eps),
        eval_eps=int(args.eval_eps),
        max_steps=int(args.max_steps),
        shuffle_actions=bool(args.shuffle_actions),
        verbose=True,
    )


if __name__ == "__main__":
    main()
