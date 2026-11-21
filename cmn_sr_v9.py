from __future__ import annotations

import os

# Set before importing torch; set to 0 explicitly for production throughput.
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, cast, overload

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DOMAINS = (
    "visual",
    "language",
    "motor",
    "spatial",
    "temporal",
    "causal",
    "social",
    "physical",
    "mathematical",
    "logical",
    "emotional",
    "memory",
    "attention",
    "planning",
    "creative",
    "auditory",
    "tactile",
    "olfactory",
    "gustatory",
    "proprioceptive",
)
ARC_REVISION = "399030444e0ab0cc8b4e199870fb20b863846f34"
FloatArray = npt.NDArray[np.float32]
GridArray = npt.NDArray[np.int64]


def _resolve_device(device: torch.device | str) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


class ExpertResult(TypedDict):
    expert_id: int
    active_count: int


class MemoryManager:
    def __init__(
        self,
        device: torch.device | str = DEVICE,
        max_memory_mb: float = 7800.0,
        checkpoint_interval: int = 100,
    ) -> None:
        self.device = _resolve_device(device)
        if not 0 < max_memory_mb < 8000 or checkpoint_interval <= 0:
            raise ValueError(
                "Memory budget must be below 8000 MB; interval must be positive"
            )
        self.budget_bytes = int(max_memory_mb * 1e6)
        self.checkpoint_interval = checkpoint_interval
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            self.budget_bytes = min(self.budget_bytes, int(total * 0.85))
            torch.cuda.set_per_process_memory_fraction(
                self.budget_bytes / total, self.device
            )

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def get_memory_stats(self) -> dict[str, float]:
        if self.device.type != "cuda":
            return dict.fromkeys(
                (
                    "allocated_mb",
                    "cached_mb",
                    "max_allocated_mb",
                    "max_reserved_mb",
                    "free_mb",
                    "total_mb",
                    "device_used_mb",
                ),
                0.0,
            )
        free, total = torch.cuda.mem_get_info(self.device)
        return {
            "allocated_mb": torch.cuda.memory_allocated(self.device) / 1e6,
            "cached_mb": torch.cuda.memory_reserved(self.device) / 1e6,
            "max_allocated_mb": torch.cuda.max_memory_allocated(self.device) / 1e6,
            "max_reserved_mb": torch.cuda.max_memory_reserved(self.device) / 1e6,
            "free_mb": free / 1e6,
            "total_mb": total / 1e6,
            "device_used_mb": (total - free) / 1e6,
        }

    def checkpoint(self, step: int) -> dict[str, float] | None:
        if step % self.checkpoint_interval:
            return None
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        return self.get_memory_stats()

    def ensure_capacity(self, required_mb: float) -> None:
        if not math.isfinite(required_mb) or required_mb < 0:
            raise ValueError("Invalid memory request")
        if self.device.type != "cuda":
            return
        required = int(required_mb * 1e6)
        allocated = torch.cuda.memory_allocated(self.device)
        free, _ = torch.cuda.mem_get_info(self.device)
        if allocated + required >= self.budget_bytes or required > free:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(self.device)
            if allocated + required >= self.budget_bytes or required > free:
                raise MemoryError(
                    "Requested GPU working set exceeds budget or available VRAM"
                )


class _GraphStorage(nn.Module):
    _parents: Tensor
    _children: Tensor
    _weights: Tensor
    in_degree: Tensor
    _cached: Tensor | None


class ScalableCausalGraph:
    """COO storage; A[child, parent] propagates parent values to children."""

    def __init__(self, n_nodes: int, device: torch.device | str = DEVICE) -> None:
        self.storage = _GraphStorage()
        if n_nodes <= 0:
            raise ValueError("n_nodes must be positive")
        self.n = n_nodes
        self.count = 0
        self.version = 0
        self.adj_list: list[list[int]] = [[] for _ in range(n_nodes)]
        self.reverse_adj: list[list[int]] = [[] for _ in range(n_nodes)]
        self._positions: list[list[int]] = [[] for _ in range(n_nodes)]
        self.storage.register_buffer(
            "_parents", torch.empty(0, dtype=torch.long, device=device)
        )
        self.storage.register_buffer(
            "_children", torch.empty(0, dtype=torch.long, device=device)
        )
        self.storage.register_buffer("_weights", torch.empty(0, device=device))
        self.storage.register_buffer(
            "in_degree", torch.zeros(n_nodes, dtype=torch.long, device=device)
        )
        self.storage.register_buffer("_cached", None, persistent=False)

    @property
    def device(self) -> torch.device:
        return self.storage._weights.device

    @property
    def parents(self) -> Tensor:
        return self.storage._parents[: self.count]

    @property
    def children(self) -> Tensor:
        return self.storage._children[: self.count]

    @property
    def weights(self) -> Tensor:
        return self.storage._weights[: self.count]

    @property
    def in_degree(self) -> Tensor:
        return self.storage.in_degree

    def to(self, device: torch.device | str) -> ScalableCausalGraph:
        self.storage.to(device)
        return self

    def _invalidate(self) -> None:
        self.version += 1
        self.storage._cached = None

    def _reserve(self, needed: int) -> None:
        if needed <= self.storage._weights.numel():
            return
        capacity = max(16, needed, self.storage._weights.numel() * 2)
        for name in ("_parents", "_children", "_weights"):
            old = cast(Tensor, getattr(self.storage, name))
            new = torch.empty(capacity, dtype=old.dtype, device=self.device)
            new[: self.count].copy_(old[: self.count])
            setattr(self.storage, name, new)

    @torch.no_grad()
    def add_edges(
        self, parents: Sequence[int], children: Sequence[int], weights: Sequence[float]
    ) -> None:
        if not len(parents) == len(children) == len(weights):
            raise ValueError("Edge arrays must have equal lengths")
        triples = list(zip(parents, children, weights))
        for p, c, w in triples:
            if not 0 <= p < self.n or not 0 <= c < self.n:
                raise IndexError("Graph node out of range")
            if not math.isfinite(w):
                raise ValueError("Edge weight must be finite")
        if not triples:
            return
        self._reserve(self.count + len(triples))
        positions: list[int] = []
        new_parents: list[int] = []
        new_children: list[int] = []
        new_positions: list[int] = []
        # Resolve repeated edges on CPU, with last-write-wins semantics.
        updates: list[float] = []
        touched: set[int] = set()
        for p, c, w in triples:
            try:
                slot = self._positions[p][self.adj_list[p].index(c)]
            except ValueError:
                slot = self.count
                self.count += 1
                self.adj_list[p].append(c)
                self._positions[p].append(slot)
                self.reverse_adj[c].append(p)
                new_parents.append(p)
                new_children.append(c)
                new_positions.append(slot)
            if slot not in touched:
                positions.append(slot)
                updates.append(float(w))
                touched.add(slot)
            else:
                updates[positions.index(slot)] = float(w)
        if new_positions:
            idx = torch.tensor(new_positions, dtype=torch.long, device=self.device)
            self.storage._parents[idx] = torch.tensor(new_parents, device=self.device)
            self.storage._children[idx] = torch.tensor(new_children, device=self.device)
            self.in_degree.add_(
                torch.bincount(self.storage._children[idx], minlength=self.n)
            )
        idx = torch.tensor(positions, dtype=torch.long, device=self.device)
        self.storage._weights[idx] = torch.tensor(updates, device=self.device)
        self._invalidate()

    def add_edge(self, parent: int, child: int, weight: float = 0.5) -> None:
        self.add_edges([parent], [child], [weight])

    @torch.no_grad()
    def remove_edge(self, parent: int, child: int) -> None:
        self._check_node(parent)
        self._check_node(child)
        if child not in self.adj_list[parent]:
            return
        keep = ~((self.parents == parent) & (self.children == child))
        p, c, w = (
            x[keep].cpu().tolist() for x in (self.parents, self.children, self.weights)
        )
        self.count = 0
        self.adj_list = [[] for _ in range(self.n)]
        self.reverse_adj = [[] for _ in range(self.n)]
        self._positions = [[] for _ in range(self.n)]
        self.in_degree.zero_()
        self._invalidate()
        self.add_edges(p, c, w)

    def _check_node(self, node: int) -> None:
        if not 0 <= node < self.n:
            raise IndexError("Graph node out of range")

    def get_children(self, node: int) -> list[int]:
        self._check_node(node)
        return self.adj_list[node]

    def get_parents(self, node: int) -> list[int]:
        self._check_node(node)
        return self.reverse_adj[node]

    def get_descendants(self, node: int, max_depth: int = 5) -> set[int]:
        self._check_node(node)
        seen = {node}
        frontier = {node}
        for _ in range(max_depth):
            frontier = {c for p in frontier for c in self.adj_list[p]} - seen
            seen.update(frontier)
            if not frontier:
                break
        return seen - {node}

    def to_sparse(self) -> Tensor:
        if self.storage._cached is None:
            self.storage._cached = torch.sparse_coo_tensor(
                torch.stack((self.children, self.parents)),
                self.weights,
                (self.n, self.n),
                device=self.device,
            ).coalesce()
        return self.storage._cached

    def to_sparse_tensor(self) -> Tensor:
        return self.to_sparse()


def _advance(
    values: Tensor,
    drive: Tensor,
    supplied: Tensor,
    adjacency: Tensor,
    has_parents: Tensor,
) -> Tensor:
    decayed = values * 0.5
    injected = torch.where(supplied, torch.tanh(drive + decayed * 0.3), decayed)
    propagated = torch.sparse.mm(adjacency, injected.T.contiguous()).T
    return torch.where(has_parents, torch.tanh(propagated + injected * 0.3), injected)


class ScalableExpert(nn.Module):
    values: Tensor
    causal_order: Tensor
    plasticity: Tensor
    activation_count: Tensor
    total_activation: Tensor
    domain_ids: Tensor

    def __init__(
        self,
        expert_id: int,
        domain_focus: str,
        n_neurons: int = 5000,
        embedding_dim: int = 64,
        device: torch.device | str = DEVICE,
    ) -> None:
        super().__init__()
        if n_neurons <= 0 or embedding_dim <= 0:
            raise ValueError("Expert dimensions must be positive")
        self.id, self.domain_focus, self.n = expert_id, domain_focus, n_neurons
        self.embeddings = nn.Parameter(
            torch.randn(n_neurons, embedding_dim, device=device) * 0.5
        )
        for name, value in (
            ("values", torch.zeros(n_neurons, device=device)),
            ("causal_order", torch.zeros(n_neurons, device=device)),
            ("plasticity", torch.full((n_neurons,), 0.02, device=device)),
            (
                "activation_count",
                torch.zeros(n_neurons, dtype=torch.long, device=device),
            ),
            ("total_activation", torch.zeros(n_neurons, device=device)),
            ("domain_ids", torch.zeros(n_neurons, dtype=torch.long, device=device)),
        ):
            self.register_buffer(name, value)
        self.graph = ScalableCausalGraph(n_neurons, device)
        self.graph_tensors = self.graph.storage
        self.neuron_ids = [f"e{expert_id}_n{i}" for i in range(n_neurons)]
        self.id_to_idx = {nid: i for i, nid in enumerate(self.neuron_ids)}
        self.named_count = 0
        self.rules: list[HornClause] = []
        self.facts: set[str] = set()
        self.inferred: set[str] = set()

    @property
    def device(self) -> torch.device:
        return self.values.device

    def add_neuron(self, nid: str, domain: str) -> int:
        """Name a preallocated neuron; capacity remains fixed."""
        if nid in self.id_to_idx:
            raise ValueError(f"Duplicate neuron ID: {nid}")
        if self.named_count >= self.n:
            raise OverflowError("Expert neuron capacity exhausted")
        idx = self.named_count
        del self.id_to_idx[self.neuron_ids[idx]]
        self.neuron_ids[idx] = nid
        self.id_to_idx[nid] = idx
        self.domain_ids[idx] = int.from_bytes(
            hashlib.sha256(domain.encode()).digest()[:4], "little"
        )
        self.named_count += 1
        return idx

    def add_causal_edge(
        self, parent_idx: int, child_idx: int, strength: float = 0.5
    ) -> None:
        self.graph.add_edge(parent_idx, child_idx, strength)

    @torch.no_grad()
    def step(self, local_indices: Tensor, local_values: Tensor) -> ExpertResult:
        if local_indices.ndim != 1 or local_indices.shape != local_values.shape:
            raise ValueError("Expert inputs must be equal-length vectors")
        indices = local_indices.to(device=self.device, dtype=torch.long)
        if bool(((indices < 0) | (indices >= self.n)).any()):
            raise IndexError("Neuron index out of range")
        drive = torch.zeros_like(self.values)
        supplied = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        drive.index_add_(0, indices, local_values.to(self.device))
        supplied[indices] = True
        result = _advance(
            self.values[None],
            drive[None],
            supplied[None],
            self.graph.to_sparse(),
            self.graph.in_degree > 0,
        )[0]
        self.values.copy_(result)
        active = result.abs() > 0.1
        self.activation_count.add_(active)
        self.total_activation.add_(result.abs())
        return {"expert_id": self.id, "active_count": int(active.sum().item())}


class _ExpertList(nn.ModuleList):
    @overload
    def __getitem__(self, idx: slice) -> _ExpertList: ...

    @overload
    def __getitem__(self, idx: int) -> ScalableExpert: ...

    def __getitem__(self, idx: int | slice) -> ScalableExpert | _ExpertList:
        result = super().__getitem__(idx)
        return (
            cast(ScalableExpert, result)
            if isinstance(idx, int)
            else cast(_ExpertList, result)
        )

    def __iter__(self) -> Iterator[ScalableExpert]:
        return (cast(ScalableExpert, expert) for expert in super().__iter__())


class ScalableAGI(nn.Module):
    _local_adjacency: Tensor | None
    _local_has_parents: Tensor | None
    _batch_values: Tensor

    def __init__(
        self,
        n_total: int = 100_000,
        n_experts: int = 20,
        emb_dim: int = 64,
        device: torch.device | str = DEVICE,
        *,
        n_total_neurons: int | None = None,
        embedding_dim: int | None = None,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        n_total = n_total if n_total_neurons is None else n_total_neurons
        emb_dim = emb_dim if embedding_dim is None else embedding_dim
        if n_experts <= 0 or n_total <= 0 or n_total % n_experts or chunk_size <= 0:
            raise ValueError(
                "Total neurons must divide evenly among experts; chunk_size must be positive"
            )
        self.n_total, self.n_experts = n_total, n_experts
        self.embedding_dim, self.chunk_size = emb_dim, chunk_size
        self.memory_manager = MemoryManager(device)
        self.memory_manager.ensure_capacity(n_total * (emb_dim * 4 + 64) / 1e6 * 2)
        self.expert_domains = [DOMAINS[i % len(DOMAINS)] for i in range(n_experts)]
        self.experts = _ExpertList(
            [
                ScalableExpert(i, domain, n_total // n_experts, emb_dim, device)
                for i, domain in enumerate(self.expert_domains)
            ]
        )
        self.router_weights = nn.Parameter(
            torch.randn(n_experts, emb_dim, device=device)
        )
        self.global_to_expert: dict[str, tuple[int, int]] = {
            nid: (e.id, i) for e in self.experts for i, nid in enumerate(e.neuron_ids)
        }
        self.expert_to_global = [e.neuron_ids for e in self.experts]
        self.cross_graph = ScalableCausalGraph(n_total, device)
        self.cross_graph_tensors = self.cross_graph.storage
        self.register_buffer("_local_adjacency", None, persistent=False)
        self.register_buffer("_local_has_parents", None, persistent=False)
        self.register_buffer(
            "_batch_values", torch.empty(0, n_total, device=device), persistent=False
        )
        self._graph_versions: tuple[int, ...] = ()
        self.step_count = 0

    @property
    def device(self) -> torch.device:
        return self.router_weights.device

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> ScalableAGI:
        super()._apply(fn, recurse)  # type: ignore[no-untyped-call]
        manager = self.memory_manager
        self.memory_manager = MemoryManager(
            self.device, manager.budget_bytes / 1e6, manager.checkpoint_interval
        )
        return self

    @property
    def neurons_per_expert(self) -> int:
        return self.n_total // self.n_experts

    def _route_domain(self, domain: str) -> int:
        candidates = [
            i
            for i, d in enumerate(self.expert_domains)
            if d == domain and self.experts[i].named_count < self.neurons_per_expert
        ]
        if candidates:
            return min(candidates, key=lambda i: self.experts[i].named_count)
        digest = hashlib.sha256(domain.encode()).digest()
        vector = torch.tensor(
            [digest[i % len(digest)] / 127.5 - 1 for i in range(self.embedding_dim)],
            device=self.device,
        )
        scores = self.router_weights.detach() @ vector
        full = torch.tensor(
            [e.named_count >= e.n for e in self.experts], device=self.device
        )
        if bool(full.all()):
            raise OverflowError("All experts are full")
        return int(scores.masked_fill(full, -torch.inf).argmax().item())

    def add_neuron(
        self, global_id: str, domain: str, expert_id: int | None = None
    ) -> int:
        if global_id in self.global_to_expert:
            raise ValueError(f"Duplicate neuron ID: {global_id}")
        eid = self._route_domain(domain) if expert_id is None else expert_id
        if not 0 <= eid < self.n_experts:
            raise IndexError("Expert ID out of range")
        expert = self.experts[eid]
        if expert.named_count >= expert.n:
            raise OverflowError("Expert neuron capacity exhausted")
        old_id = expert.neuron_ids[expert.named_count]
        idx = expert.add_neuron(global_id, domain)
        del self.global_to_expert[old_id]
        self.global_to_expert[global_id] = eid, idx
        return idx

    def add_causal_edge(
        self, parent_id: str, child_id: str, strength: float = 0.5
    ) -> None:
        pe, pi = self.global_to_expert[parent_id]
        ce, ci = self.global_to_expert[child_id]
        if pe == ce:
            self.experts[pe].graph.add_edge(pi, ci, strength)
        else:
            self.cross_graph.add_edge(
                pe * self.neurons_per_expert + pi,
                ce * self.neurons_per_expert + ci,
                strength,
            )

    def _rebuild_local(self) -> None:
        versions = tuple(e.graph.version for e in self.experts)
        if self._local_adjacency is not None and versions == self._graph_versions:
            return
        indices, weights = [], []
        for eid, expert in enumerate(self.experts):
            graph = expert.graph
            indices.append(
                torch.stack((graph.children, graph.parents)) + eid * expert.n
            )
            weights.append(graph.weights)
        self._local_adjacency = torch.sparse_coo_tensor(
            torch.cat(indices, dim=1),
            torch.cat(weights),
            (self.n_total, self.n_total),
            device=self.device,
        ).coalesce()
        self._local_has_parents = torch.cat(
            [e.graph.in_degree > 0 for e in self.experts]
        )
        self._graph_versions = versions

    @torch.no_grad()
    def reset_state(self) -> None:
        self._batch_values = torch.empty(0, self.n_total, device=self.device)
        for expert in self.experts:
            expert.values.zero_()

    @torch.no_grad()
    def step_batch(
        self,
        batch_inputs: Sequence[Sequence[str]],
        batch_values: Sequence[Sequence[float]],
    ) -> list[dict[int, ExpertResult]]:
        """Independent recurrent lanes; changing batch size starts fresh lanes.

        Duplicate IDs sum their drives. Expert.values mirrors lane zero.
        All experts share one block-diagonal sparse GPU multiplication per chunk.
        """
        if len(batch_inputs) != len(batch_values):
            raise ValueError("Input and value batch sizes differ")
        if not batch_inputs:
            return []
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for row, (ids, values) in enumerate(zip(batch_inputs, batch_values)):
            if len(ids) != len(values):
                raise ValueError("Input IDs and values must have equal lengths")
            for nid, value in zip(ids, values):
                if not math.isfinite(value):
                    raise ValueError("Input values must be finite")
                eid, idx = self.global_to_expert[nid]
                rows.append(row)
                cols.append(eid * self.neurons_per_expert + idx)
                vals.append(float(value))
        batch_size = len(batch_inputs)
        # Includes persistent lanes, output, and six chunk-sized temporaries.
        required_mb = (
            (2 * batch_size + 6 * min(batch_size, self.chunk_size))
            * self.n_total
            * 4
            / 1e6
        )
        self.memory_manager.ensure_capacity(required_mb + len(vals) * 24 / 1e6)
        self._rebuild_local()
        assert self._local_adjacency is not None
        assert self._local_has_parents is not None
        if self._batch_values.shape[0] != batch_size:
            self._batch_values = torch.zeros(
                batch_size, self.n_total, device=self.device
            )
        row_ids = torch.tensor(rows, dtype=torch.long, device=self.device)
        col_ids = torch.tensor(cols, dtype=torch.long, device=self.device)
        input_vals = torch.tensor(vals, dtype=torch.float32, device=self.device)
        output = torch.empty_like(self._batch_values)
        for start in range(0, batch_size, self.chunk_size):
            end = min(start + self.chunk_size, batch_size)
            drive = torch.zeros(end - start, self.n_total, device=self.device)
            supplied = torch.zeros_like(drive, dtype=torch.bool)
            selected = (row_ids >= start) & (row_ids < end)
            flat = (row_ids[selected] - start) * self.n_total + col_ids[selected]
            drive.view(-1).index_add_(0, flat, input_vals[selected])
            supplied.view(-1)[flat] = True
            updated = _advance(
                self._batch_values[start:end],
                drive,
                supplied,
                self._local_adjacency,
                self._local_has_parents,
            )
            if self.cross_graph.count:
                cross = torch.sparse.mm(
                    self.cross_graph.to_sparse(), updated.T.contiguous()
                ).T
                updated = torch.where(
                    self.cross_graph.in_degree > 0,
                    torch.tanh(updated + cross * 0.1),
                    updated,
                )
            output[start:end].copy_(updated)
        self._batch_values = output
        shaped = output.view(batch_size, self.n_experts, self.neurons_per_expert)
        counts = (shaped.abs() > 0.1).sum(dim=2).cpu().tolist()
        for eid, expert in enumerate(self.experts):
            states = shaped[:, eid]
            expert.values.copy_(states[0])
            expert.activation_count.add_((states.abs() > 0.1).sum(dim=0))
            expert.total_activation.add_(states.abs().sum(dim=0))
        self.step_count += 1
        self.memory_manager.checkpoint(self.step_count)
        return [
            {
                eid: {"expert_id": eid, "active_count": int(count)}
                for eid, count in enumerate(lane)
            }
            for lane in counts
        ]

    def step(
        self, input_global_ids: Sequence[str], input_values: Sequence[float]
    ) -> dict[int, ExpertResult]:
        return self.step_batch([input_global_ids], [input_values])[0]

    def get_all_neurons(self) -> dict[str, float]:
        values = torch.cat([e.values for e in self.experts]).cpu().tolist()
        return {
            nid: float(values[eid * self.neurons_per_expert + idx])
            for nid, (eid, idx) in self.global_to_expert.items()
        }

    def get_summary(self) -> dict[str, int | str]:
        return {
            "experts": self.n_experts,
            "total_neurons": self.n_total,
            "named_neurons": sum(e.named_count for e in self.experts),
            "total_edges": sum(e.graph.count for e in self.experts)
            + self.cross_graph.count,
            "cross_expert_links": self.cross_graph.count,
            "step_count": self.step_count,
            "device": str(self.device),
        }


MediumScaleAGI = ScalableAGI


class EWCRegularizer(nn.Module):
    _zero: Tensor

    """GPU diagonal empirical Fisher from individual sample gradients (v6 port)."""

    def __init__(
        self,
        lambda_ewc: float = 100.0,
        device: torch.device | str = DEVICE,
        decay: float = 0.5,
    ) -> None:
        super().__init__()
        if lambda_ewc < 0 or not 0 <= decay <= 1:
            raise ValueError("Invalid EWC coefficients")
        self.lambda_ewc, self.decay = lambda_ewc, decay
        self.names: tuple[str, ...] = ()
        self.task_count = 0
        self.register_buffer("_zero", torch.zeros((), device=device))

    @property
    def fisher(self) -> dict[str, Tensor]:
        return {name: getattr(self, f"fisher_{i}") for i, name in enumerate(self.names)}

    @property
    def optimal_params(self) -> dict[str, Tensor]:
        return {
            name: getattr(self, f"optimal_{i}") for i, name in enumerate(self.names)
        }

    def compute_fisher(
        self,
        model: nn.Module,
        samples: Iterable[tuple[Tensor, ...]],
        loss_fn: Callable[[nn.Module, tuple[Tensor, ...]], Tensor],
    ) -> None:
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not named:
            raise ValueError("EWC requires trainable model parameters")
        names, parameters = zip(*named)
        if self.names and self.names != names:
            raise ValueError("EWC model parameter schema changed")
        device = parameters[0].device
        if any(p.device != device for p in parameters):
            raise ValueError("EWC model must reside on one device")
        estimates = [torch.zeros_like(p) for p in parameters]
        count = 0
        training = model.training
        model.eval()
        try:
            with torch.enable_grad():  # type: ignore[no-untyped-call]
                for sample in samples:
                    loss = loss_fn(model, tuple(t.to(device) for t in sample))
                    if loss.numel() != 1 or not bool(torch.isfinite(loss)):
                        raise ValueError(
                            "Fisher callback must return a finite scalar sample loss"
                        )
                    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
                    for estimate, gradient in zip(estimates, gradients):
                        if gradient is not None:
                            estimate.add_(gradient.detach().square())
                    count += 1
        finally:
            model.train(training)
        if not count:
            raise ValueError("Fisher requires at least one sample")
        for i, (parameter, estimate) in enumerate(zip(parameters, estimates)):
            estimate.div_(count)
            if self.task_count:
                previous = getattr(self, f"fisher_{i}")
                if previous.shape != estimate.shape:
                    raise ValueError("EWC parameter shape changed")
                estimate = previous.to(device) * self.decay + estimate * (
                    1 - self.decay
                )
            self.register_buffer(f"fisher_{i}", estimate)
            self.register_buffer(f"optimal_{i}", parameter.detach().clone())
        self.names = tuple(names)
        self._zero = self._zero.to(device)
        self.task_count += 1

    def penalty(self, model: nn.Module) -> Tensor:
        if not self.names:
            parameter = next(model.parameters(), self._zero)
            return parameter.new_zeros(())
        current = dict(model.named_parameters())
        terms = [
            (
                getattr(self, f"fisher_{i}")
                * (current[name] - getattr(self, f"optimal_{i}")).square()
            ).sum()
            for i, name in enumerate(self.names)
        ]
        return self.lambda_ewc * torch.stack(terms).sum()

    def get_important_params(self, top_k: int = 5) -> list[tuple[str, float]]:
        importance = [
            (name, float(value.sum().item())) for name, value in self.fisher.items()
        ]
        return sorted(importance, key=lambda item: -item[1])[:top_k]


@dataclass(frozen=True)
class HornClause:
    head: str
    body: tuple[str, ...]
    weight: float = 1.0
    source: str = "learned"


def _negate(claim: str) -> str:
    return claim[4:] if claim.startswith("not_") else f"not_{claim}"


class SymbolicReasoner:
    def __init__(self, causal_graph: ScalableCausalGraph | None = None) -> None:
        self.graph = causal_graph
        self.rules: list[HornClause] = []
        self.facts: set[str] = set()
        self.inferred: set[str] = set()
        self.constraints: list[tuple[str, str, str]] = []

    def add_fact(self, fact: str, weight: float = 1.0) -> None:
        self.facts.add(fact)
        self.inferred.add(fact)

    def add_rule(
        self,
        head: str,
        body: Sequence[str],
        weight: float = 1.0,
        source: str = "learned",
    ) -> None:
        self.rules.append(HornClause(head, tuple(body), weight, source))

    def add_constraint(self, var1: str, op: str, var2: str) -> None:
        if op not in ("!=", "=="):
            raise ValueError(
                "Only Boolean exclusion (!=) and equivalence (==) are supported"
            )
        self.constraints.append((var1, op, var2))

    def forward_chain(self, max_iterations: int = 100) -> set[str]:
        self.inferred = set(self.facts)
        for _ in range(max_iterations):
            additions = {
                r.head for r in self.rules if all(b in self.inferred for b in r.body)
            }
            if additions <= self.inferred:
                break
            self.inferred.update(additions)
        return self.inferred

    def backward_chain(self, goal: str, visited: set[str] | None = None) -> bool:
        if goal in self.facts:
            return True
        path = set() if visited is None else set(visited)
        if goal in path:
            return False
        path.add(goal)
        return any(
            r.head == goal and all(self.backward_chain(b, path) for b in r.body)
            for r in self.rules
        )

    def check_consistency(self, new_claim: str) -> tuple[bool | None, str]:
        return SATVerifier(self).check_claim_consistency(new_claim)


@dataclass(frozen=True)
class SATResult:
    status: str
    assignment: Tensor | None
    branches: int


class SATVerifier:
    """Bounded DPLL with GPU clause reductions and GPU interval propagation.

    SAT/UNSAT are exact for the encoded finite Boolean theory. A branch budget
    produces UNKNOWN, never a proof. Interval results describe the stated
    synchronous tanh graph transition, not arbitrary temporal safety.
    """

    def __init__(
        self,
        symbolic: SymbolicReasoner | None = None,
        device: torch.device | str = DEVICE,
        max_branches: int = 4096,
    ) -> None:
        if max_branches <= 0:
            raise ValueError("max_branches must be positive")
        self.symbolic = symbolic if symbolic is not None else SymbolicReasoner()
        self.device = _resolve_device(device)
        self.max_branches = max_branches
        self.verification_log: deque[dict[str, object]] = deque(maxlen=1000)

    @torch.no_grad()
    def solve_cnf(
        self, clauses: Sequence[Sequence[int]], n_variables: int
    ) -> SATResult:
        if n_variables < 0:
            raise ValueError("Negative variable count")
        if any(not c for c in clauses):
            return SATResult("UNSAT", None, 0)
        if any(lit == 0 or abs(lit) > n_variables for c in clauses for lit in c):
            raise ValueError("CNF literals must be signed 1-based variable indices")
        # Duplicated literals must not defeat unit propagation; tautologies vanish.
        cleaned = [sorted(set(c)) for c in clauses if not any(-lit in c for lit in c)]
        if not cleaned:
            return SATResult(
                "SAT", torch.ones(n_variables, dtype=torch.int8, device=self.device), 0
            )
        literals = torch.tensor([lit for c in cleaned for lit in c], device=self.device)
        clause_ids = torch.repeat_interleave(
            torch.arange(len(cleaned), device=self.device),
            torch.tensor([len(c) for c in cleaned], device=self.device),
        )
        variables = literals.abs() - 1
        signs = literals.sign().to(torch.int8)
        pending = [torch.zeros(n_variables, dtype=torch.int8, device=self.device)]
        branches = 0
        while pending:
            if branches >= self.max_branches:
                return SATResult("UNKNOWN", None, branches)
            assignment = pending.pop()
            branches += 1
            while True:
                values = assignment[variables]
                satisfied = torch.zeros(
                    len(cleaned), dtype=torch.long, device=self.device
                )
                satisfied.scatter_add_(0, clause_ids, (values == signs).long())
                unknown = torch.zeros_like(satisfied)
                unknown.scatter_add_(0, clause_ids, (values == 0).long())
                unresolved = satisfied == 0
                if bool((unresolved & (unknown == 0)).any()):
                    break
                if not bool(unresolved.any()):
                    return SATResult(
                        "SAT", torch.where(assignment == 0, 1, assignment), branches
                    )
                unit = unresolved & (unknown == 1)
                forced = unit[clause_ids] & (values == 0)
                if bool(forced.any()):
                    required_pos = torch.zeros(
                        n_variables, dtype=torch.long, device=self.device
                    )
                    required_neg = torch.zeros_like(required_pos)
                    required_pos.scatter_add_(
                        0, variables[forced], (signs[forced] > 0).long()
                    )
                    required_neg.scatter_add_(
                        0, variables[forced], (signs[forced] < 0).long()
                    )
                    if bool(((required_pos > 0) & (required_neg > 0)).any()):
                        break
                    assignment[required_pos > 0] = 1
                    assignment[required_neg > 0] = -1
                    continue
                candidates = variables[unresolved[clause_ids] & (values == 0)]
                variable = int(candidates[0].item())
                alternative = assignment.clone()
                alternative[variable] = -1
                pending.append(alternative)
                assignment[variable] = 1
                pending.append(assignment)
                break
        return SATResult("UNSAT", None, branches)

    def _encode(self, extra: Sequence[str] = ()) -> tuple[list[list[int]], int]:
        names: dict[str, int] = {}

        def literal(claim: str) -> int:
            negative = claim.startswith("not_")
            name = claim[4:] if negative else claim
            if not name:
                raise ValueError("Empty symbolic atom")
            index = names.setdefault(name, len(names) + 1)
            return -index if negative else index

        clauses = [[literal(f)] for f in sorted(self.symbolic.facts)]
        clauses.extend(
            [
                [-literal(b) for b in r.body] + [literal(r.head)]
                for r in self.symbolic.rules
            ]
        )
        for a, op, b in self.symbolic.constraints:
            left, right = literal(a), literal(b)
            if op == "!=":
                clauses.append([-left, -right])
            elif op == "==":
                clauses.extend(([-left, right], [-right, left]))
            else:
                raise ValueError(f"Unsupported constraint: {op}")
        clauses.extend([[literal(c)] for c in extra])
        return clauses, len(names)

    def check_consistency(self) -> tuple[bool | None, list[str]]:
        clauses, count = self._encode()
        result = self.solve_cnf(clauses, count)
        consistent = {"SAT": True, "UNSAT": False, "UNKNOWN": None}[result.status]
        conflicts = (
            [] if result.status == "SAT" else [f"Boolean theory: {result.status}"]
        )
        self.verification_log.append(
            {"consistent": consistent, "n_conflicts": len(conflicts)}
        )
        return consistent, conflicts

    def check_claim_consistency(self, claim: str) -> tuple[bool | None, str]:
        clauses, count = self._encode([claim])
        status = self.solve_cnf(clauses, count).status
        return {"SAT": True, "UNSAT": False, "UNKNOWN": None}[status], status

    def verify_property(self, property_claim: str) -> tuple[bool | None, str]:
        consistent, conflicts = self.check_consistency()
        if consistent is not True:
            return None, f"No proof from inconsistent or unresolved theory: {conflicts}"
        clauses, count = self._encode([_negate(property_claim)])
        if self.solve_cnf(clauses, count).status == "UNSAT":
            return True, "Claim entailed by the finite Boolean knowledge base"
        clauses, count = self._encode([property_claim])
        if self.solve_cnf(clauses, count).status == "UNSAT":
            return False, "Negated claim entailed by the finite Boolean knowledge base"
        return None, "Unknown: neither claim nor negation was proved"

    @torch.no_grad()
    def bound_propagation(
        self,
        lower: Tensor,
        upper: Tensor,
        graph: ScalableCausalGraph,
        steps: int = 1,
        bias: Tensor | None = None,
        activation: str = "tanh",
    ) -> tuple[Tensor, Tensor]:
        if graph.device != self.device:
            raise ValueError("Verifier and graph devices must match")
        lower, upper = lower.to(self.device), upper.to(self.device)
        if (
            lower.shape != upper.shape
            or lower.ndim not in (1, 2)
            or lower.shape[-1] != graph.n
        ):
            raise ValueError(
                "Bounds must have matching [nodes] or [batch, nodes] shapes"
            )
        if steps < 0 or activation not in ("tanh", "linear"):
            raise ValueError("Invalid interval transition")
        if not bool(torch.isfinite(lower).all() & torch.isfinite(upper).all()) or bool(
            (lower > upper).any()
        ):
            raise ValueError("Bounds must be finite ordered intervals")
        squeeze = lower.ndim == 1
        lo, hi = (lower[None], upper[None]) if squeeze else (lower, upper)
        adjacency = graph.to_sparse()
        positive = torch.sparse_coo_tensor(
            adjacency.indices(),
            adjacency.values().clamp_min(0),
            adjacency.shape,
            device=self.device,
        ).coalesce()
        negative = torch.sparse_coo_tensor(
            adjacency.indices(),
            adjacency.values().clamp_max(0),
            adjacency.shape,
            device=self.device,
        ).coalesce()
        offset = (
            torch.zeros(graph.n, device=self.device)
            if bias is None
            else bias.to(self.device)
        )
        if offset.shape != (graph.n,) or not bool(torch.isfinite(offset).all()):
            raise ValueError("Bias must be a finite node vector")
        for _ in range(steps):
            next_lo = (
                torch.sparse.mm(positive, lo.T.contiguous())
                + torch.sparse.mm(negative, hi.T.contiguous())
            ).T + offset
            next_hi = (
                torch.sparse.mm(positive, hi.T.contiguous())
                + torch.sparse.mm(negative, lo.T.contiguous())
            ).T + offset
            if activation == "tanh":
                next_lo, next_hi = torch.tanh(next_lo), torch.tanh(next_hi)
            lo = torch.where(graph.in_degree > 0, next_lo, lo)
            hi = torch.where(graph.in_degree > 0, next_hi, hi)
        return (lo[0], hi[0]) if squeeze else (lo, hi)

    def get_verification_summary(self) -> dict[str, object]:
        if not self.verification_log:
            return {"checks": 0}
        last = self.verification_log[-1]
        return {
            "checks": len(self.verification_log),
            "last_consistent": last["consistent"],
            "last_conflicts": last["n_conflicts"],
        }


class LanguageModel(Protocol):
    def generate(
        self, prompt: str, temperature: float = 0.3, max_tokens: int = 128
    ) -> str: ...


class NeSTRVerifier:
    def __init__(
        self,
        llm_client: LanguageModel | None,
        symbolic: SymbolicReasoner,
        device: torch.device | str = DEVICE,
    ) -> None:
        self.llm, self.symbolic = llm_client, symbolic
        self.sat = SATVerifier(symbolic, device)
        self.correction_log: deque[dict[str, object]] = deque(maxlen=1000)

    def verify_and_correct(self, claim: str) -> dict[str, object]:
        proved, explanation = self.sat.verify_property(claim)
        result: dict[str, object] = {
            "claim": claim,
            "verdict": "VERIFIED"
            if proved is True
            else "REJECTED"
            if proved is False
            else "UNCERTAIN",
            "explanation": explanation,
        }
        if self.llm is not None and proved is False:
            correction = self.llm.generate(
                f"Correct this disproved claim: {claim}\n{explanation}"
            )
            result.update(correction=correction, correction_verified=False)
            self.correction_log.append(result.copy())
        return result

    def batch_verify(self, claims: Sequence[str]) -> list[dict[str, object]]:
        return [self.verify_and_correct(claim) for claim in claims]


# Environment and prediction components ported from the supplied v8.


class GridWorldEnv:
    """
    Simple grid world for navigation tasks.
    Agent must reach goal position.
    Sensors: position, goal direction, obstacles.
    Actions: up, down, left, right, stay.
    """

    def __init__(self, size: int = 5, n_obstacles: int = 3, seed: int = 42) -> None:
        if size < 2 or not 0 <= n_obstacles <= size * size - 2:
            raise ValueError("Invalid grid dimensions or obstacle count")
        self.size = size
        self.n_obstacles = n_obstacles
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> FloatArray:
        # Random agent position
        self.agent_pos = (
            int(self.rng.integers(0, self.size)),
            int(self.rng.integers(0, self.size)),
        )
        # Random goal (different from agent)
        while True:
            self.goal_pos = (
                int(self.rng.integers(0, self.size)),
                int(self.rng.integers(0, self.size)),
            )
            if self.goal_pos != self.agent_pos:
                break
        # Random obstacles
        self.obstacles: set[tuple[int, int]] = set()
        while len(self.obstacles) < self.n_obstacles:
            obs = (
                int(self.rng.integers(0, self.size)),
                int(self.rng.integers(0, self.size)),
            )
            if obs != self.agent_pos and obs != self.goal_pos:
                self.obstacles.add(obs)
        self.steps = 0
        self.max_steps = self.size * self.size * 2
        self.n_actions = 5
        self.done = False
        self.total_reward = 0.0
        return self.get_state()

    def get_state(self) -> FloatArray:
        """State vector: [agent_x, agent_y, goal_x, goal_y, obstacle_distances...]"""
        ax, ay = self.agent_pos
        gx, gy = self.goal_pos
        # Direction to goal (one-hot-ish)
        dx = gx - ax
        dy = gy - ay
        # Obstacle proximity (4 directions)
        obs_up = 1.0 if (ax - 1, ay) in self.obstacles else 0.0
        obs_down = 1.0 if (ax + 1, ay) in self.obstacles else 0.0
        obs_left = 1.0 if (ax, ay - 1) in self.obstacles else 0.0
        obs_right = 1.0 if (ax, ay + 1) in self.obstacles else 0.0
        # Wall proximity
        wall_up = 1.0 if ax == 0 else 0.0
        wall_down = 1.0 if ax == self.size - 1 else 0.0
        wall_left = 1.0 if ay == 0 else 0.0
        wall_right = 1.0 if ay == self.size - 1 else 0.0
        return np.array(
            [
                ax / self.size,
                ay / self.size,
                gx / self.size,
                gy / self.size,
                dx / self.size,
                dy / self.size,
                obs_up,
                obs_down,
                obs_left,
                obs_right,
                wall_up,
                wall_down,
                wall_left,
                wall_right,
                self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )

    def step(self, action: int) -> tuple[FloatArray, float, bool]:
        """Execute action. Returns (next_state, reward, done)."""
        if self.done:
            return self.get_state(), 0.0, True
        if not 0 <= action < self.n_actions:
            raise ValueError("Invalid action")
        ax, ay = self.agent_pos
        # Actions: 0=up, 1=down, 2=left, 3=right, 4=stay
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
        dx, dy = moves[action]
        new_pos = (ax + dx, ay + dy)
        # Check bounds
        if 0 <= new_pos[0] < self.size and 0 <= new_pos[1] < self.size:
            # Check obstacle
            if new_pos not in self.obstacles:
                self.agent_pos = new_pos
        self.steps += 1
        # Reward
        dist_before = abs(ax - self.goal_pos[0]) + abs(ay - self.goal_pos[1])
        dist_after = abs(self.agent_pos[0] - self.goal_pos[0]) + abs(
            self.agent_pos[1] - self.goal_pos[1]
        )
        reward = (dist_before - dist_after) * 0.1  # progress reward
        if self.agent_pos == self.goal_pos:
            reward += 1.0
            self.done = True
        if self.steps >= self.max_steps:
            self.done = True
            reward -= 0.5
        # Small step penalty
        reward -= 0.01
        self.total_reward += reward
        return self.get_state(), reward, self.done

    def render(self) -> str:
        """Text rendering."""
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = "#"
        gx, gy = self.goal_pos
        grid[gx][gy] = "G"
        ax, ay = self.agent_pos
        grid[ax][ay] = "A"
        return "\n".join(" ".join(row) for row in grid)


class PhysicsSimEnv:
    """
    Simple 2D physics simulation.
    Agent (circle) can push objects. Gravity, friction, collisions.
    Sensors: position, velocity, object positions, forces.
    Actions: push in 4 directions, grab, release.
    """

    def __init__(self, n_objects: int = 2, seed: int = 42) -> None:
        if n_objects < 1:
            raise ValueError("At least one object is required")
        self.n_objects = n_objects
        self.n_actions = 6
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> FloatArray:
        # Agent
        self.agent_pos = np.array([0.5, 0.5], dtype=np.float32)
        self.agent_vel = np.array([0.0, 0.0], dtype=np.float32)
        # Objects
        positions: list[FloatArray] = []
        velocities: list[FloatArray] = []
        for i in range(self.n_objects):
            pos = self.rng.uniform(0.1, 0.9, 2).astype(np.float32)
            positions.append(pos)
            velocities.append(np.array([0.0, 0.0], dtype=np.float32))
        self.obj_pos = np.asarray(positions, dtype=np.float32)
        self.obj_vel = np.asarray(velocities, dtype=np.float32)
        # Target: move object 0 to target position
        self.target_pos = np.array([0.8, 0.8], dtype=np.float32)
        self.grabbed = -1
        self.steps = 0
        self.max_steps = 200
        self.done = False
        self.total_reward = 0.0
        return self.get_state()

    def get_state(self) -> FloatArray:
        """State vector: agent pos/vel, object pos/vel, target, distances."""
        state = []
        state.extend(self.agent_pos.tolist())
        state.extend(self.agent_vel.tolist())
        for i in range(self.n_objects):
            state.extend(self.obj_pos[i].tolist())
            state.extend(self.obj_vel[i].tolist())
        state.extend(self.target_pos.tolist())
        # Distances
        for i in range(self.n_objects):
            state.append(np.linalg.norm(self.obj_pos[i] - self.target_pos))
        state.append(np.linalg.norm(self.agent_pos - self.obj_pos[0]))
        state.append(float(self.grabbed >= 0))
        state.append(self.steps / self.max_steps)
        return np.array(state, dtype=np.float32)

    def step(self, action: int) -> tuple[FloatArray, float, bool]:
        """Execute action. 0-3: push directions, 4: grab, 5: release."""
        if self.done:
            return self.get_state(), 0.0, True
        if not 0 <= action < self.n_actions:
            raise ValueError("Invalid action")
        dt = 0.1
        force = np.array([0.0, 0.0], dtype=np.float32)
        # Actions: 0=push_up, 1=push_down, 2=push_left, 3=push_right, 4=grab, 5=release
        if action == 0:
            force = np.array([0.0, 0.3])
        elif action == 1:
            force = np.array([0.0, -0.3])
        elif action == 2:
            force = np.array([-0.3, 0.0])
        elif action == 3:
            force = np.array([0.3, 0.0])
        elif action == 4:  # grab
            dist = np.linalg.norm(self.agent_pos - self.obj_pos[0])
            if dist < 0.15:
                self.grabbed = 0
        elif action == 5:  # release
            self.grabbed = -1

        # Apply force to agent
        self.agent_vel += force * dt
        # Friction
        self.agent_vel *= 0.9
        self.agent_pos += self.agent_vel * dt
        # Bounds
        self.agent_pos = np.clip(self.agent_pos, 0.05, 0.95)

        # If grabbed, move object with agent
        if self.grabbed >= 0:
            self.obj_pos[self.grabbed] = self.agent_pos.copy()
            self.obj_vel[self.grabbed] = self.agent_vel.copy()

        # Object physics (gravity + friction + collision)
        for i in range(self.n_objects):
            if i == self.grabbed:
                continue
            # Gravity
            self.obj_vel[i][1] -= 0.1 * dt
            # Friction
            self.obj_vel[i] *= 0.95
            self.obj_pos[i] += self.obj_vel[i] * dt
            # Bounds
            self.obj_pos[i] = np.clip(self.obj_pos[i], 0.05, 0.95)
            # Ground collision
            if self.obj_pos[i][1] < 0.05:
                self.obj_pos[i][1] = 0.05
                self.obj_vel[i][1] = abs(self.obj_vel[i][1]) * 0.3

        # Object-object collision
        for i in range(self.n_objects):
            for j in range(i + 1, self.n_objects):
                dist = np.linalg.norm(self.obj_pos[i] - self.obj_pos[j])
                if dist < 0.1:
                    # Simple collision response
                    normal = (self.obj_pos[j] - self.obj_pos[i]) / (dist + 1e-6)
                    self.obj_vel[i] -= normal * 0.1
                    self.obj_vel[j] += normal * 0.1

        self.steps += 1
        # Reward
        dist_to_target = np.linalg.norm(self.obj_pos[0] - self.target_pos)
        reward = float(-dist_to_target * 0.1)
        if dist_to_target < 0.1:
            reward += 1.0
            self.done = True
        if self.steps >= self.max_steps:
            self.done = True
            reward -= 0.5
        reward -= 0.005  # step penalty
        self.total_reward += reward
        return self.get_state(), reward, self.done

    def render(self) -> str:
        """Text rendering."""
        lines = []
        # 10x10 grid
        grid = [["." for _ in range(10)] for _ in range(10)]
        ax, ay = int(self.agent_pos[0] * 9), int(self.agent_pos[1] * 9)
        grid[9 - ay][ax] = "A"
        for i in range(self.n_objects):
            pos = self.obj_pos[i]
            ox, oy = int(pos[0] * 9), int(pos[1] * 9)
            grid[9 - oy][ox] = f"O{i}"
        tx, ty = int(self.target_pos[0] * 9), int(self.target_pos[1] * 9)
        grid[9 - ty][tx] = "T"
        for row in grid:
            lines.append(" ".join(row))
        return "\n".join(lines)


class WorldModel(nn.Module):
    """
    Predicts next state from current state + action.
    JEPA-style: predicts in latent space, not raw state space.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        latent_dim: int = 64,
        device: torch.device | str = DEVICE,
    ) -> None:
        super().__init__()
        if min(state_dim, action_dim, latent_dim) <= 0:
            raise ValueError("World model dimensions must be positive")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        # Encoder: state -> latent
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        ).to(device)

        # Predictor: latent + action -> next latent
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        ).to(device)

        # Decoder: latent -> state (for interpretability)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, state_dim),
        ).to(device)

        self.ewc = EWCRegularizer(device=device)

        # Optimizer
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    def encode(self, state: Tensor) -> Tensor:
        return cast(Tensor, self.encoder(state))

    def predict(self, latent: Tensor, action: Tensor) -> Tensor:
        # action: one-hot
        if action.dim() == 1:
            action = F.one_hot(action.long(), self.action_dim).float()
        inp = torch.cat([latent, action], dim=-1)
        return cast(Tensor, self.predictor(inp))

    def decode(self, latent: Tensor) -> Tensor:
        return cast(Tensor, self.decoder(latent))

    def forward(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (predicted_state, latent, next_latent)."""
        latent = self.encode(state)
        next_latent = self.predict(latent, action)
        predicted_state = self.decode(next_latent)
        return predicted_state, latent, next_latent

    def compute_loss(
        self, state: Tensor, action: Tensor, next_state: Tensor
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute prediction loss (JEPA-style)."""
        pred_state, latent, next_latent = self.forward(state, action)
        # State prediction loss
        state_loss = F.mse_loss(pred_state, next_state)
        # Latent prediction loss (JEPA: predict in latent space)
        with torch.no_grad():
            target_latent = self.encode(next_state)
        latent_loss = F.mse_loss(next_latent, target_latent)
        total_loss = state_loss + 0.5 * latent_loss
        return total_loss, {
            "state_loss": state_loss.item(),
            "latent_loss": latent_loss.item(),
            "total_loss": total_loss.item(),
        }

    def train_step(
        self, state: Tensor, action: Tensor, next_state: Tensor
    ) -> dict[str, float]:
        self.optimizer.zero_grad()
        loss, metrics = self.compute_loss(state, action, next_state)
        regularization = self.ewc.penalty(self)
        loss = loss + regularization
        metrics["ewc_penalty"] = float(regularization.detach().item())
        loss.backward()  # type: ignore[no-untyped-call]
        self.optimizer.step()
        return metrics

    def predict_next(self, state: FloatArray, action: int) -> FloatArray:
        """Predict next state from numpy inputs."""
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(
                0
            )
            a = torch.tensor([action], dtype=torch.long, device=self.device)
            pred, _, _ = self.forward(s, a)
            return pred.squeeze(0).cpu().numpy()

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device


class LLMClient:
    def __init__(
        self, model: str = "qwen3.5:4b", base_url: str = "http://localhost:11434"
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.call_count = 0

    def generate(
        self, prompt: str, temperature: float = 0.3, max_tokens: int = 128
    ) -> str:
        self.call_count += 1
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read())
                return str(result.get("response", ""))
        except Exception as e:
            return f"[Error: {e}]"

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return bool(resp.status == 200)
        except (OSError, ValueError):
            return False


class Environment(Protocol):
    n_actions: int

    def reset(self) -> FloatArray: ...
    def step(self, action: int) -> tuple[FloatArray, float, bool]: ...


class Experience(TypedDict):
    state: FloatArray
    action: int
    next_state: FloatArray
    reward: float


class EmbodimentLoop:
    def __init__(
        self,
        env: Environment,
        world_model: WorldModel,
        agi: ScalableAGI | None = None,
        llm: LanguageModel | None = None,
    ) -> None:
        if env.n_actions != world_model.action_dim:
            raise ValueError("Environment and world model action dimensions differ")
        self.env, self.world_model, self.agi, self.llm = env, world_model, agi, llm
        self.experience_buffer: deque[Experience] = deque(maxlen=1000)
        self.episode_rewards: deque[float] = deque(maxlen=1000)
        self.prediction_errors: deque[float] = deque(maxlen=1000)
        self.sensor_ids = (
            []
            if agi is None
            else agi.expert_to_global[0][
                : min(world_model.state_dim, agi.neurons_per_expert)
            ]
        )
        self.motor_expert = 0 if agi is None else min(2, agi.n_experts - 1)
        self.motor_ids = (
            []
            if agi is None
            else agi.expert_to_global[self.motor_expert][: env.n_actions]
        )

    def perceive(self, state: FloatArray) -> Tensor:
        tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.world_model.device
        )
        if self.agi is not None:
            self.agi.step(self.sensor_ids, state[: len(self.sensor_ids)].tolist())
        return tensor

    @torch.no_grad()
    def reason(self, state_tensor: Tensor) -> int:
        # Evaluate every action together; keep predictions on the model device.
        actions = torch.arange(self.env.n_actions, device=self.world_model.device)
        states = state_tensor.expand(self.env.n_actions, -1)
        predicted, _, _ = self.world_model(states, actions)
        if isinstance(self.env, PhysicsSimEnv):
            target = 4 + self.env.n_objects * 4
            scores = -(predicted[:, 4:6] - predicted[:, target : target + 2]).norm(
                dim=1
            )
        else:
            scores = -(predicted[:, :2] - predicted[:, 2:4]).abs().sum(dim=1)
        if self.agi is not None and len(self.motor_ids) == self.env.n_actions:
            scores = (
                scores
                + self.agi.experts[self.motor_expert]
                .values[: self.env.n_actions]
                .to(scores.device)
                * 0.01
            )
        return int(scores.argmax().item())

    def act(self, action: int) -> tuple[FloatArray, float, bool]:
        return self.env.step(action)

    def learn(
        self, state: FloatArray, action: int, next_state: FloatArray, reward: float
    ) -> dict[str, float]:
        self.experience_buffer.append(
            {
                "state": state.copy(),
                "action": action,
                "next_state": next_state.copy(),
                "reward": reward,
            }
        )
        device = self.world_model.device
        metrics = self.world_model.train_step(
            torch.as_tensor(state, device=device)[None],
            torch.tensor([action], device=device),
            torch.as_tensor(next_state, device=device)[None],
        )
        self.prediction_errors.append(metrics["total_loss"])
        if self.agi is not None and self.sensor_ids and action < len(self.motor_ids):
            # Bounded reward/prediction-error feedback on a sensor->action link.
            strength = math.tanh(reward) / (1.0 + metrics["total_loss"])
            self.agi.add_causal_edge(
                self.sensor_ids[0], self.motor_ids[action], strength
            )
        return metrics

    def run_episode(self, max_steps: int = 100) -> dict[str, object]:
        if max_steps < 0:
            raise ValueError("max_steps cannot be negative")
        state = self.env.reset()
        reward_sum, steps, done = 0.0, 0, False
        errors: list[float] = []
        for _ in range(max_steps):
            action = self.reason(self.perceive(state))
            next_state, reward, done = self.act(action)
            metrics = self.learn(state, action, next_state, float(reward))
            state = next_state
            reward_sum += float(reward)
            errors.append(metrics["total_loss"])
            steps += 1
            if done:
                break
        self.episode_rewards.append(reward_sum)
        success = False
        if isinstance(self.env, GridWorldEnv):
            success = bool(self.env.agent_pos == self.env.goal_pos)
        elif isinstance(self.env, PhysicsSimEnv):
            success = bool(
                np.linalg.norm(self.env.obj_pos[0] - self.env.target_pos) < 0.1
            )
        return {
            "total_reward": reward_sum,
            "steps": steps,
            "done": done,
            "success": success,
            "avg_pred_error": sum(errors) / max(1, len(errors)),
        }

    def get_stats(self) -> dict[str, float | int]:
        if not self.episode_rewards:
            return {}
        return {
            "n_episodes": len(self.episode_rewards),
            "avg_reward": sum(self.episode_rewards) / len(self.episode_rewards),
            "max_reward": max(self.episode_rewards),
            "min_reward": min(self.episode_rewards),
            "avg_pred_error": sum(self.prediction_errors)
            / max(1, len(self.prediction_errors)),
            "buffer_size": len(self.experience_buffer),
        }


def world_sample_loss(model: nn.Module, sample: tuple[Tensor, ...]) -> Tensor:
    if not isinstance(model, WorldModel):
        raise TypeError("Expected a WorldModel")
    state, action, target = sample
    prediction, _, _ = model.forward(state, action)
    # Gaussian negative log-likelihood with unit variance, up to a constant.
    return 0.5 * (prediction - target).square().sum()


class ARCPair(TypedDict):
    input: list[list[int]]
    output: list[list[int]]


class ARCTask(TypedDict):
    id: NotRequired[str]
    train: list[ARCPair]
    test: list[ARCPair]


def _parse_arc_task(data: object, task_id: str) -> ARCTask:
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ARC task: {task_id}")
    parsed: dict[str, list[ARCPair]] = {}
    for section in ("train", "test"):
        pairs = data.get(section)
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"Missing ARC {section}: {task_id}")
        parsed[section] = []
        for pair in pairs:
            if not isinstance(pair, dict):
                raise ValueError("Invalid ARC pair")
            grids: dict[str, list[list[int]]] = {}
            for key in ("input", "output"):
                grid = pair.get(key)
                if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
                    raise ValueError("Invalid ARC grid")
                width = len(grid[0]) if isinstance(grid[0], list) else 0
                if not 1 <= width <= 30 or any(
                    not isinstance(row, list)
                    or len(row) != width
                    or any(type(cell) is not int or not 0 <= cell <= 9 for cell in row)
                    for row in grid
                ):
                    raise ValueError("Invalid ARC grid cells")
                grids[key] = grid
            parsed[section].append({"input": grids["input"], "output": grids["output"]})
    return {"id": task_id, "train": parsed["train"], "test": parsed["test"]}


def load_arc_tasks(
    cache_dir: Path,
    n_tasks: int = 10,
    split: str = "evaluation",
    local_dir: Path | None = None,
) -> list[ARCTask]:
    """Select the first sorted official task IDs before looking at answers."""
    if n_tasks < 1 or split not in ("training", "evaluation"):
        raise ValueError("Invalid ARC selection")
    if local_dir is not None:
        folder = local_dir / split if (local_dir / split).is_dir() else local_dir
        files = sorted(folder.glob("*.json"))[:n_tasks]
        if len(files) != n_tasks:
            raise ValueError(f"Need {n_tasks} real ARC task files in {folder}")
        return [
            _parse_arc_task(json.loads(p.read_text(encoding="utf-8")), p.stem)
            for p in files
        ]
    folder = cache_dir / ARC_REVISION / split
    folder.mkdir(parents=True, exist_ok=True)
    tree_file = cache_dir / ARC_REVISION / "tree.json"
    if tree_file.exists():
        tree = json.loads(tree_file.read_text(encoding="utf-8"))
    else:
        url = f"https://api.github.com/repos/fchollet/ARC-AGI/git/trees/{ARC_REVISION}?recursive=1"
        request = urllib.request.Request(url, headers={"User-Agent": "CMN-SR-v9"})
        with urllib.request.urlopen(request, timeout=30) as response:
            tree = json.load(response)
        tree_file.write_text(json.dumps(tree), encoding="utf-8")
    entries = sorted(
        (
            e
            for e in tree["tree"]
            if e["path"].startswith(f"data/{split}/") and e["path"].endswith(".json")
        ),
        key=lambda e: e["path"],
    )[:n_tasks]
    if len(entries) != n_tasks:
        raise ValueError("Not enough official ARC tasks")

    def fetch(entry: dict[str, object]) -> ARCTask:
        path, expected_sha = str(entry["path"]), str(entry["sha"])
        destination = folder / Path(path).name
        if destination.exists():
            data = destination.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/fchollet/ARC-AGI/{ARC_REVISION}/{path}"
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        actual_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"ARC content hash mismatch: {path}")
        if not destination.exists():
            destination.write_bytes(data)
        return _parse_arc_task(json.loads(data), Path(path).stem)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch, entries))


class ARCTaskSolver:
    """GPU transform/color-program search with CMN feature propagation.

    This bounded symbolic baseline has no trained neural grid decoder. Its ARC
    score is not evidence of learned general reasoning or AGI capability.
    """

    def __init__(
        self, agi: ScalableAGI, llm_client: LanguageModel | None = None
    ) -> None:
        self.agi, self.llm = agi, llm_client
        self.feature_ids = agi.expert_to_global[0][:12]

    def _grid(self, value: npt.ArrayLike) -> Tensor:
        grid = torch.as_tensor(np.asarray(value).copy(), device=self.agi.device)
        if grid.ndim != 2 or min(grid.shape) < 1 or max(grid.shape) > 30:
            raise ValueError("ARC grids must be rectangular and at most 30x30")
        if bool(((grid < 0) | (grid > 9) | (grid != grid.long())).any()):
            raise ValueError("ARC cells must be integer colors 0..9")
        return grid.long()

    @staticmethod
    def _transforms(grid: Tensor) -> list[Tensor]:
        background = torch.bincount(grid.flatten(), minlength=10).argmax()
        occupied = (grid != background).nonzero()
        crop = grid
        if occupied.numel():
            lo, hi = occupied.amin(dim=0).tolist(), occupied.amax(dim=0).tolist()
            crop = grid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
        return [
            grid,
            *(torch.rot90(grid, k, (0, 1)) for k in (1, 2, 3)),
            grid.flip(1),
            grid.flip(0),
            grid.T,
            grid.T.flip((0, 1)),
            crop,
            grid.repeat_interleave(2, 0).repeat_interleave(2, 1),
            grid.repeat_interleave(3, 0).repeat_interleave(3, 1),
            grid.repeat(2, 2),
            grid.repeat(3, 3),
        ]

    @torch.no_grad()
    def solve_task(
        self,
        examples: Sequence[tuple[npt.ArrayLike, npt.ArrayLike]],
        test_input: npt.ArrayLike,
    ) -> GridArray:
        if not examples:
            raise ValueError("ARC needs training demonstrations")
        train = [(self._grid(x), self._grid(y)) for x, y in examples]
        test = self._grid(test_input)
        histogram = torch.bincount(test.flatten(), minlength=10).float() / test.numel()
        features = torch.cat(
            (histogram, torch.tensor(test.shape, device=test.device) / 30)
        )
        self.agi.reset_state()
        self.agi.step(
            self.feature_ids, features[: len(self.feature_ids)].cpu().tolist()
        )
        candidates = [self._transforms(x) for x, _ in train]
        test_candidates = self._transforms(test)
        for index, prediction in enumerate(test_candidates):
            if max(prediction.shape) > 30:
                continue
            if any(
                variants[index].shape != target.shape
                for variants, (_, target) in zip(candidates, train)
            ):
                continue
            mapping = torch.arange(10, device=test.device)
            valid = True
            for color in range(10):
                outputs = torch.cat(
                    [
                        target[variants[index] == color]
                        for variants, (_, target) in zip(candidates, train)
                    ]
                )
                if outputs.numel():
                    if bool((outputs != outputs[0]).any()):
                        valid = False
                        break
                    mapping[color] = outputs[0]
            if valid:
                return mapping[prediction].cpu().numpy().astype(np.int64)
        return test.cpu().numpy().astype(np.int64)

    def evaluate(self, tasks: Sequence[ARCTask]) -> dict[str, object]:
        correct, correct_tests, total_tests = 0, 0, 0
        results: list[dict[str, object]] = []
        for task in tasks:
            if not task["test"]:
                raise ValueError("ARC task has no test cases")
            examples = [
                (np.asarray(pair["input"]), np.asarray(pair["output"]))
                for pair in task["train"]
            ]
            outcomes = []
            started = time.perf_counter()
            for pair in task["test"]:
                # Expected outputs are used only AFTER prediction for exact scoring.
                predicted = self.solve_task(examples, np.asarray(pair["input"]))
                expected = self._grid(pair["output"]).cpu().numpy()
                outcomes.append(bool(np.array_equal(predicted, expected)))
            self.agi.memory_manager.synchronize()
            correct += int(all(outcomes))
            correct_tests += sum(outcomes)
            total_tests += len(outcomes)
            results.append(
                {
                    "task_id": task.get("id", "unnamed"),
                    "correct": all(outcomes),
                    "test_correct": outcomes,
                    "seconds": time.perf_counter() - started,
                }
            )
        return {
            "total": len(tasks),
            "correct": correct,
            "accuracy": correct / max(1, len(tasks)),
            "test_total": total_tests,
            "test_correct": correct_tests,
            "tasks": results,
            "solver": "untrained GPU transform/color search with CMN feature propagation",
        }


def run_demo() -> tuple[ScalableAGI, ARCTaskSolver]:
    parser = argparse.ArgumentParser(
        description="CMN-SR v9: sparse 100,000-neuron GPU demo"
    )
    parser.add_argument("--device", default=str(DEVICE))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--arc-tasks", type=int, default=10)
    parser.add_argument(
        "--arc-split", choices=("training", "evaluation"), default="evaluation"
    )
    parser.add_argument("--arc-dir", type=Path)
    parser.add_argument("--arc-cache", type=Path, default=Path.cwd() / ".arc_agi_cache")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.arc_tasks < 10:
        parser.error("Use positive steps/batch-size and at least 10 ARC tasks")
    device = _resolve_device(args.device)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    agi = ScalableAGI(device=device)
    # Exercise every expert's graph, including negative weights and cross links.
    for expert in agi.experts:
        expert.graph.add_edges(
            list(range(expert.n - 1)),
            list(range(1, expert.n)),
            [0.7 if i % 7 else -0.2 for i in range(expert.n - 1)],
        )
    for eid in range(agi.n_experts):
        agi.add_causal_edge(
            agi.expert_to_global[eid][1],
            agi.expert_to_global[(eid + 1) % agi.n_experts][0],
            0.4,
        )
    agi.memory_manager.synchronize()
    build_seconds = time.perf_counter() - started
    batch_ids = [
        [agi.expert_to_global[eid][lane % 4] for eid in range(agi.n_experts)]
        for lane in range(args.batch_size)
    ]
    batch_values = [
        [0.3 + (eid + lane) % 7 / 10 for eid in range(agi.n_experts)]
        for lane in range(args.batch_size)
    ]
    agi.step_batch(
        batch_ids, batch_values
    )  # Warm-up includes sparse cache compilation.
    agi.reset_state()
    agi.memory_manager.synchronize()
    started = time.perf_counter()
    for _ in range(args.steps):
        agi.step_batch(batch_ids, batch_values)
    agi.memory_manager.synchronize()
    batch_seconds = time.perf_counter() - started
    print(
        json.dumps(
            {
                "phase": "100k_benchmark",
                "summary": agi.get_summary(),
                "build_seconds": build_seconds,
                "batch_steps": args.steps,
                "batch_size": args.batch_size,
                "milliseconds_per_batch": batch_seconds * 1000 / args.steps,
                "memory": agi.memory_manager.get_memory_stats(),
            },
            indent=2,
        ),
        flush=True,
    )

    embodiment_results: dict[str, object] = {}
    for name, env in (("grid", GridWorldEnv()), ("physics", PhysicsSimEnv())):
        world = WorldModel(
            len(env.get_state()), env.n_actions, latent_dim=32, device=device
        )
        agent = EmbodimentLoop(env, world, agi=agi)
        episode = agent.run_episode(max_steps=12)
        samples = [
            (
                torch.as_tensor(exp["state"], device=device)[None],
                torch.tensor([exp["action"]], device=device),
                torch.as_tensor(exp["next_state"], device=device)[None],
            )
            for exp in list(agent.experience_buffer)[:4]
        ]
        world.ewc.compute_fisher(world, samples, world_sample_loss)
        episode["fisher_parameters"] = len(world.ewc.fisher)
        episode["fisher_device"] = str(next(iter(world.ewc.fisher.values())).device)
        # Exercise an actual subsequent update with the EWC term in its loss.
        exp = agent.experience_buffer[-1]
        episode["continual_update"] = agent.learn(
            exp["state"], exp["action"], exp["next_state"], exp["reward"]
        )
        embodiment_results[name] = episode
    symbolic = SymbolicReasoner()
    symbolic.add_fact("observed")
    symbolic.add_rule("safe", ["observed"])
    verifier = SATVerifier(symbolic, device)
    verification: dict[str, object] = {
        "safe": verifier.verify_property("safe"),
        "unknown": verifier.verify_property("unobserved"),
        "nestr": NeSTRVerifier(None, symbolic, device).verify_and_correct("safe"),
    }
    lower = torch.full((agi.neurons_per_expert,), -0.5, device=device)
    upper = torch.full_like(lower, 0.7)
    lo, hi = verifier.bound_propagation(lower, upper, agi.experts[0].graph, steps=3)
    verification["bounds_ordered"] = bool((lo <= hi).all())
    print(
        json.dumps(
            {
                "phase": "world_and_verification",
                "embodiment": embodiment_results,
                "verification": verification,
            },
            indent=2,
        ),
        flush=True,
    )

    # Never substitute hand-authored puzzles if download/local data is unavailable.
    tasks = load_arc_tasks(args.arc_cache, args.arc_tasks, args.arc_split, args.arc_dir)
    solver = ARCTaskSolver(agi)
    arc = solver.evaluate(tasks)
    arc.update(
        split=args.arc_split,
        revision=ARC_REVISION if args.arc_dir is None else "local-unverified",
    )
    agi.memory_manager.synchronize()
    memory = agi.memory_manager.get_memory_stats()
    report: dict[str, object] = {
        "python": sys.version,
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_launch_blocking": os.environ["CUDA_LAUNCH_BLOCKING"],
        "summary": agi.get_summary(),
        "build_seconds": build_seconds,
        "benchmark_steps": args.steps,
        "batch_size": args.batch_size,
        "milliseconds_per_batch": batch_seconds * 1000 / args.steps,
        "milliseconds_per_sample": batch_seconds * 1000 / args.steps / args.batch_size,
        "samples_per_second": args.steps * args.batch_size / batch_seconds,
        "memory": memory,
        "under_8gb_allocator_peak": memory["max_reserved_mb"] < 8000,
        "embodiment": embodiment_results,
        "verification": verification,
        "arc": arc,
    }
    if not report["under_8gb_allocator_peak"]:
        raise MemoryError("Observed allocator peak exceeded 8 GB")
    print(json.dumps(report, indent=2), flush=True)
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return agi, solver


if __name__ == "__main__":
    run_demo()
