"""Deterministic synthetic task generators for the 3-axis ULLA benchmark.

- Axis A1: Static 64-dim, 16-class hierarchical classification (4 parents x 4 children)
- Axis B1: Boundary-free sequential task shift (4 tasks) for BWT and Steps-to-80%
- Axis B2: 1-pass non-stationary online stream (gradual drift + abrupt shift)
- Axis C1: Two-stage static foundation (alpha) -> non-stationary adaptation (1-alpha)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import torch


def _random_orthogonal(dim: int, generator: torch.Generator) -> torch.Tensor:
    """Generate a deterministic orthogonal matrix of shape (dim, dim)."""
    mat = torch.randn((dim, dim), generator=generator)
    q, r = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    return q * diag_sign.unsqueeze(0)


def _hierarchical_prototypes(
    in_dim: int,
    num_parents: int,
    children_per_parent: int,
    generator: torch.Generator,
    parent_scale: float = 2.0,
    child_scale: float = 1.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create hierarchical class prototypes (num_classes, in_dim) and parent IDs."""
    parents = torch.randn((num_parents, in_dim), generator=generator)
    parents = parents / (parents.norm(dim=-1, keepdim=True) + 1e-8) * parent_scale

    protos = []
    parent_ids = []
    for p_idx in range(num_parents):
        child_offsets = torch.randn((children_per_parent, in_dim), generator=generator)
        child_offsets = child_offsets / (child_offsets.norm(dim=-1, keepdim=True) + 1e-8) * child_scale
        for c_idx in range(children_per_parent):
            protos.append(parents[p_idx] + child_offsets[c_idx])
            parent_ids.append(p_idx)
    return torch.stack(protos, dim=0), torch.tensor(parent_ids, dtype=torch.long)


def _sample_from_prototypes(
    prototypes: torch.Tensor,
    num_samples: int,
    noise_std: float,
    generator: torch.Generator,
    rotation: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample (x, y) deterministically from class prototypes with mild nonlinearity."""
    num_classes, in_dim = prototypes.shape
    y = torch.randint(0, num_classes, (num_samples,), generator=generator, dtype=torch.long)
    base = prototypes[y]
    noise = torch.randn((num_samples, in_dim), generator=generator) * noise_std
    x = base + noise
    # Mild smooth nonlinear warp so linear models are non-trivial while hierarchy remains learnable
    x = x + 0.15 * torch.tanh(x * 0.8)
    if rotation is not None:
        x = x @ rotation
    if shift is not None:
        x = x + shift.unsqueeze(0)
    return x, y


@dataclass
class A1Split:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    probe_train_x: torch.Tensor
    probe_train_y: torch.Tensor
    probe_test_x: torch.Tensor
    probe_test_y: torch.Tensor
    parent_map: torch.Tensor  # class_id -> parent_id (0..3)


def generate_a1_hierarchical(
    seed: int = 42,
    in_dim: int = 64,
    n_train: int = 1024,
    n_val: int = 256,
    n_probe_train: int = 256,
    n_probe_test: int = 256,
    noise_std: float = 0.65,
) -> A1Split:
    """Axis A1: Deterministic 64-dim, 16-class synthetic hierarchical dataset."""
    gen = torch.Generator().manual_seed(seed)
    protos, parent_map = _hierarchical_prototypes(
        in_dim=in_dim,
        num_parents=4,
        children_per_parent=4,
        generator=gen,
    )
    tr_x, tr_y = _sample_from_prototypes(protos, n_train, noise_std, gen)
    va_x, va_y = _sample_from_prototypes(protos, n_val, noise_std, gen)
    pt_x, pt_y = _sample_from_prototypes(protos, n_probe_train, noise_std, gen)
    pe_x, pe_y = _sample_from_prototypes(protos, n_probe_test, noise_std, gen)
    return A1Split(
        train_x=tr_x,
        train_y=tr_y,
        val_x=va_x,
        val_y=va_y,
        probe_train_x=pt_x,
        probe_train_y=pt_y,
        probe_test_x=pe_x,
        probe_test_y=pe_y,
        parent_map=parent_map,
    )


@dataclass
class B1SequentialTasks:
    train_tasks: List[Tuple[torch.Tensor, torch.Tensor]]
    eval_tasks: List[Tuple[torch.Tensor, torch.Tensor]]
    num_tasks: int


def generate_b1_sequential_tasks(
    seed: int = 42,
    in_dim: int = 64,
    num_tasks: int = 4,
    n_train_per_task: int = 512,
    n_eval_per_task: int = 192,
    noise_std: float = 0.55,
) -> B1SequentialTasks:
    """Axis B1: Sequential task shift without explicit task-boundary notification."""
    gen = torch.Generator().manual_seed(seed + 1000)
    base_protos, _ = _hierarchical_prototypes(in_dim=in_dim, num_parents=4, children_per_parent=4, generator=gen)

    train_tasks: List[Tuple[torch.Tensor, torch.Tensor]] = []
    eval_tasks: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(num_tasks):
        rot = _random_orthogonal(in_dim, gen) if t > 0 else torch.eye(in_dim)
        shift = torch.randn((in_dim,), generator=gen) * (0.4 * t)
        tr_x, tr_y = _sample_from_prototypes(base_protos, n_train_per_task, noise_std, gen, rotation=rot, shift=shift)
        ev_x, ev_y = _sample_from_prototypes(base_protos, n_eval_per_task, noise_std, gen, rotation=rot, shift=shift)
        train_tasks.append((tr_x, tr_y))
        eval_tasks.append((ev_x, ev_y))

    return B1SequentialTasks(
        train_tasks=train_tasks,
        eval_tasks=eval_tasks,
        num_tasks=num_tasks,
    )


class B2NonStationaryStream:
    """Axis B2: 1-pass non-stationary online stream with gradual drift and abrupt shift."""

    def __init__(
        self,
        seed: int = 42,
        in_dim: int = 64,
        total_steps: int = 40,
        batch_size: int = 32,
        noise_std: float = 0.55,
    ) -> None:
        self.seed = int(seed)
        self.in_dim = int(in_dim)
        self.total_steps = int(total_steps)
        self.batch_size = int(batch_size)
        self.noise_std = float(noise_std)

    def __iter__(self) -> Iterator[Tuple[int, torch.Tensor, torch.Tensor, str]]:
        gen = torch.Generator().manual_seed(self.seed + 2000)
        protos_a, _ = _hierarchical_prototypes(self.in_dim, 4, 4, gen)
        protos_b, _ = _hierarchical_prototypes(self.in_dim, 4, 4, gen)
        drift_dir = torch.randn((self.in_dim,), generator=gen)
        drift_dir = drift_dir / (drift_dir.norm() + 1e-8)
        rot_abrupt = _random_orthogonal(self.in_dim, gen)

        abrupt_step = self.total_steps // 2
        for step in range(self.total_steps):
            if step < abrupt_step:
                # Gradual drift in regime A
                progress = float(step) / float(max(abrupt_step, 1))
                shift = drift_dir * (1.2 * progress)
                x, y = _sample_from_prototypes(
                    protos_a, self.batch_size, self.noise_std, gen, shift=shift
                )
                regime = "gradual_drift_1"
            else:
                # Abrupt shift to rotated regime B followed by gradual drift
                progress = float(step - abrupt_step) / float(max(self.total_steps - abrupt_step, 1))
                shift = -drift_dir * (1.2 * progress)
                x, y = _sample_from_prototypes(
                    protos_b, self.batch_size, self.noise_std, gen, rotation=rot_abrupt, shift=shift
                )
                regime = "abrupt_shift" if step == abrupt_step else "gradual_drift_2"
            yield step, x, y, regime


@dataclass
class C1TwoStageData:
    old_train_x: torch.Tensor
    old_train_y: torch.Tensor
    old_eval_x: torch.Tensor
    old_eval_y: torch.Tensor
    new_train_x: torch.Tensor
    new_train_y: torch.Tensor
    new_eval_x: torch.Tensor
    new_eval_y: torch.Tensor
    alpha: float


def generate_c1_two_stage(
    seed: int = 42,
    in_dim: int = 64,
    alpha: float = 0.5,
    total_train: int = 1024,
    n_eval: int = 256,
    noise_std: float = 0.55,
) -> C1TwoStageData:
    """Axis C1: Stage 1 static foundation (alpha) -> Stage 2 non-stationary adaptation (1-alpha)."""
    gen = torch.Generator().manual_seed(seed + 3000)
    protos_old, _ = _hierarchical_prototypes(in_dim, 4, 4, gen)
    rot_new = _random_orthogonal(in_dim, gen)
    shift_new = torch.randn((in_dim,), generator=gen) * 0.6

    n_old = max(32, int(round(total_train * alpha)))
    n_new = max(32, total_train - n_old)

    old_tr_x, old_tr_y = _sample_from_prototypes(protos_old, n_old, noise_std, gen)
    old_ev_x, old_ev_y = _sample_from_prototypes(protos_old, n_eval, noise_std, gen)
    new_tr_x, new_tr_y = _sample_from_prototypes(
        protos_old, n_new, noise_std, gen, rotation=rot_new, shift=shift_new
    )
    new_ev_x, new_ev_y = _sample_from_prototypes(
        protos_old, n_eval, noise_std, gen, rotation=rot_new, shift=shift_new
    )
    return C1TwoStageData(
        old_train_x=old_tr_x,
        old_train_y=old_tr_y,
        old_eval_x=old_ev_x,
        old_eval_y=old_ev_y,
        new_train_x=new_tr_x,
        new_train_y=new_tr_y,
        new_eval_x=new_ev_x,
        new_eval_y=new_ev_y,
        alpha=float(alpha),
    )


def harmonic_accuracy(acc_old: float, acc_new: float, eps: float = 1e-8) -> float:
    """Compute harmonic mean H_acc = 2 * A_old * A_new / (A_old + A_new)."""
    denom = acc_old + acc_new
    if denom <= eps:
        return 0.0
    return float(2.0 * acc_old * acc_new / denom)


def compute_bwt(acc_matrix: List[List[float]]) -> float:
    """Compute Backward Transfer (BWT) from lower-triangular task accuracy matrix R.

    R[i][j] = accuracy on task j right after finishing task i (0-indexed).
    BWT = mean_{j < T-1} (R[T-1][j] - R[j][j]).
    """
    t_count = len(acc_matrix)
    if t_count <= 1:
        return 0.0
    diffs = [acc_matrix[t_count - 1][j] - acc_matrix[j][j] for j in range(t_count - 1)]
    return float(sum(diffs) / float(len(diffs)))
