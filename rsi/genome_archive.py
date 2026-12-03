"""NEURO-RSI Phase R1a — MAP-Elites / DGM Diversity Genome Archive (`rsi/genome_archive.py`).

Maintains a diverse lineage archive of dual-genome individuals (`concept_lib.py` x `solver_genome.py`):
- Preserves stepping stones across `(solved_signature, mdl_bucket, strategy_family)` niches so evolution
  never collapses into greedy local optima.
- Zero-`pickle` persistence via `core.safe_checkpoint` (`save_safe_checkpoint` / `load_safe_checkpoint`)
  with deterministic `snapshot_hash()` proving `CkptExact == True`.
- Strictly domain-agnostic, ZERO `app/` dependencies, ZERO `pickle`, ZERO Hold-out knowledge.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.safe_checkpoint import load_safe_checkpoint, save_safe_checkpoint


def ast_node_complexity(code: str) -> int:
    """Deterministic structural description length (AST node count) for MDL gating."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 10**6
    return sum(1 for _ in ast.walk(tree))


def extract_top_level_functions(code: str) -> list[str]:
    """Return ordered list of top-level public function names defined in a Python module."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]


def compute_genome_id(concept_lib_code: str, solver_genome_code: str) -> str:
    payload = json.dumps(
        {"concept_lib": concept_lib_code, "solver_genome": solver_genome_code},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class GenomeRecord:
    """Single immutable generation record in the dual-genome lineage archive."""

    genome_id: str
    generation: int
    parent_id: str | None
    concept_lib_code: str
    solver_genome_code: str
    introduced_concepts: tuple[str, ...]
    mutation_kind: str  # "seed" | "concept_mdl_add" | "solver_algo_mut" | "dual_mut" | "random_mut"
    failure_target: str  # "NONE" | FailureCategory.value | "RANDOM"
    train_solved_ids: tuple[str, ...]
    train_total: int
    train_pass_rate: float
    mdl_total_nodes: float
    concept_reuse_map: dict[str, int] = field(default_factory=dict)
    strategy_signature: str = "seed"
    proposer_source: str = "seed"  # "seed" | "causal_llm" | "no_llm_pure_search" | "random_mutation_dgm_like"
    llm_authored_concepts: tuple[str, ...] = ()
    llm_authored_strategies: tuple[str, ...] = ()
    llm_authored_ratio: float = 0.0
    notes: str = ""

    def niche_key(self) -> tuple[str, int, str]:
        """MAP-Elites behavioral niche: (solved_set_sig, mdl_bucket, strategy_signature)."""
        solved_sig = ",".join(sorted(self.train_solved_ids)) if self.train_solved_ids else "NONE"
        mdl_bucket = int(self.mdl_total_nodes // 120)
        return (solved_sig, mdl_bucket, self.strategy_signature)

    def quality_tuple(self) -> tuple[float, int, float, int]:
        """Strict lexicographic fitness for tie-breaking inside a niche / selecting best train genome."""
        reused_concepts = sum(1 for c in self.introduced_concepts if self.concept_reuse_map.get(c, 0) >= 2)
        return (
            round(self.train_pass_rate, 6),
            reused_concepts,
            -round(self.mdl_total_nodes, 3),
            -self.generation,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["introduced_concepts"] = list(self.introduced_concepts)
        d["train_solved_ids"] = list(self.train_solved_ids)
        d["llm_authored_concepts"] = list(self.llm_authored_concepts)
        d["llm_authored_strategies"] = list(self.llm_authored_strategies)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GenomeRecord:
        return cls(
            genome_id=str(d["genome_id"]),
            generation=int(d["generation"]),
            parent_id=None if d.get("parent_id") is None else str(d["parent_id"]),
            concept_lib_code=str(d["concept_lib_code"]),
            solver_genome_code=str(d["solver_genome_code"]),
            introduced_concepts=tuple(str(x) for x in d.get("introduced_concepts", [])),
            mutation_kind=str(d["mutation_kind"]),
            failure_target=str(d["failure_target"]),
            train_solved_ids=tuple(str(x) for x in d.get("train_solved_ids", [])),
            train_total=int(d["train_total"]),
            train_pass_rate=float(d["train_pass_rate"]),
            mdl_total_nodes=float(d["mdl_total_nodes"]),
            concept_reuse_map={str(k): int(v) for k, v in (d.get("concept_reuse_map") or {}).items()},
            strategy_signature=str(d.get("strategy_signature", "seed")),
            proposer_source=str(d.get("proposer_source", "seed")),
            llm_authored_concepts=tuple(str(x) for x in d.get("llm_authored_concepts", [])),
            llm_authored_strategies=tuple(str(x) for x in d.get("llm_authored_strategies", [])),
            llm_authored_ratio=float(d.get("llm_authored_ratio", 0.0)),
            notes=str(d.get("notes", "")),
        )


class GenomeArchive:
    """MAP-Elites / DGM-style diverse lineage archive with zero-pickle checkpoint persistence."""

    def __init__(self, *, max_elites: int = 32) -> None:
        self.max_elites = max(4, int(max_elites))
        self.records: dict[str, GenomeRecord] = {}
        self.elites: dict[str, str] = {}  # serialized niche_key -> genome_id
        self.selection_counts: dict[str, int] = {}
        self.insertion_order: list[str] = []

    @staticmethod
    def _niche_str(key: tuple[str, int, str]) -> str:
        return f"{key[0]}|b{key[1]}|{key[2]}"

    def add(self, rec: GenomeRecord) -> bool:
        """Insert a verified genome into the archive and update its MAP-Elites niche if improved."""
        if rec.genome_id not in self.records:
            self.records[rec.genome_id] = rec
            self.insertion_order.append(rec.genome_id)
            self.selection_counts.setdefault(rec.genome_id, 0)

        nkey = self._niche_str(rec.niche_key())
        incumbent_id = self.elites.get(nkey)
        if incumbent_id is None:
            self.elites[nkey] = rec.genome_id
            self._prune_elites_if_needed()
            return True

        incumbent = self.records[incumbent_id]
        if rec.quality_tuple() > incumbent.quality_tuple():
            self.elites[nkey] = rec.genome_id
            return True
        return False

    def _prune_elites_if_needed(self) -> None:
        if len(self.elites) <= self.max_elites:
            return
        # Always preserve seed (generation 0) and highest-quality / diverse niches
        ranked = sorted(
            self.elites.items(),
            key=lambda kv: (
                1 if self.records[kv[1]].generation == 0 else 0,
                self.records[kv[1]].quality_tuple(),
            ),
            reverse=True,
        )
        self.elites = dict(ranked[: self.max_elites])

    def elite_records(self) -> list[GenomeRecord]:
        seen: set[str] = set()
        out: list[GenomeRecord] = []
        for gid in self.elites.values():
            if gid not in seen and gid in self.records:
                seen.add(gid)
                out.append(self.records[gid])
        return out

    def select_parent(self, rng: random.Random, *, strategy: str = "dgm_balanced") -> GenomeRecord:
        """Select a parent genome from the elite archive (DGM fitness + novelty weighting or uniform)."""
        elites = self.elite_records()
        if not elites:
            raise RuntimeError("Cannot select parent from an empty GenomeArchive")
        if strategy == "uniform" or len(elites) == 1:
            chosen = rng.choice(elites)
        else:
            # P1-A: Prevent branch forgetting — exclude concept-zero elites whose solved set is
            # already covered by an elite holding >= 1 evolved concept.
            concept_elites = [e for e in elites if len(e.introduced_concepts) > 0]
            if concept_elites:
                concept_solved_sets = [set(ce.train_solved_ids) for ce in concept_elites]
                candidates = [
                    rec
                    for rec in elites
                    if len(rec.introduced_concepts) > 0
                    or not any(set(rec.train_solved_ids).issubset(cs) for cs in concept_solved_sets)
                ]
                if not candidates:
                    candidates = concept_elites
            else:
                candidates = elites

            # DGM-style score: favor higher train pass rate, richer evolved concepts, and less-expanded stepping stones
            weights: list[float] = []
            for rec in candidates:
                sel_c = self.selection_counts.get(rec.genome_id, 0)
                novelty = 1.0 / (1.0 + 0.5 * sel_c)
                score_w = 0.25 + 2.5 * rec.train_pass_rate + 0.85 * len(rec.introduced_concepts)
                weights.append(max(0.05, score_w * novelty))
            total_w = sum(weights)
            r = rng.random() * total_w
            acc = 0.0
            chosen = candidates[-1]
            for rec, w in zip(candidates, weights):
                acc += w
                if r <= acc:
                    chosen = rec
                    break
        self.selection_counts[chosen.genome_id] = self.selection_counts.get(chosen.genome_id, 0) + 1
        return chosen

    def best_genome(self) -> GenomeRecord:
        if not self.records:
            raise RuntimeError("GenomeArchive is empty")
        return max(self.records.values(), key=lambda r: r.quality_tuple())

    def lineage_chain(self, genome_id: str) -> list[GenomeRecord]:
        """Trace the full stepping-stone lineage [G_0, ..., G_k] from seed to `genome_id`."""
        chain: list[GenomeRecord] = []
        cur: str | None = genome_id
        visited: set[str] = set()
        while cur is not None and cur in self.records and cur not in visited:
            visited.add(cur)
            rec = self.records[cur]
            chain.append(rec)
            cur = rec.parent_id
        chain.reverse()
        return chain

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "max_elites": self.max_elites,
            "insertion_order": list(self.insertion_order),
            "elites": dict(sorted(self.elites.items())),
            "selection_counts": {k: int(v) for k, v in sorted(self.selection_counts.items())},
            "records": [self.records[gid].to_dict() for gid in self.insertion_order],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> GenomeArchive:
        arch = cls(max_elites=int(state.get("max_elites", 32)))
        for rd in state.get("records", []):
            rec = GenomeRecord.from_dict(rd)
            arch.records[rec.genome_id] = rec
            arch.insertion_order.append(rec.genome_id)
        arch.elites = {str(k): str(v) for k, v in (state.get("elites") or {}).items()}
        arch.selection_counts = {str(k): int(v) for k, v in (state.get("selection_counts") or {}).items()}
        return arch

    def snapshot_hash(self) -> str:
        raw = json.dumps(self.to_state_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save_checkpoint(self, path: str | Path) -> str:
        """Persist archive via zero-pickle SHA-256 verified `safe_checkpoint`."""
        return save_safe_checkpoint(path, self.to_state_dict(), weights=None)

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> tuple[GenomeArchive, str]:
        """Restore archive from zero-pickle `safe_checkpoint` and return `(archive, payload_digest)`."""
        state, _, digest = load_safe_checkpoint(path)
        return cls.from_state_dict(state), digest
