"""NEURO-RSI / M2 v6 3-Stage Co-Evolution & 3D MAP-Elites Meta-Evolver.

Zero-byte transfer invariant:
  - Strictly self-contained synthetic S1 (8d sign-symmetric MSE + 8 distractors)
    and S2 (8d 4-class sign-symmetric non-stationary CE) meta-training tasks.
  - Zero imports from envs/, ulla/benchmark/, or app/.
  - Pure JSON serialization only (zero pickle / torch.save / torch.load).
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from ulla.ast_vm import (
    BINARY_OPS,
    UNARY_OPS,
    ASTNode,
    ComputeAccountant,
    random_ast,
    simplify_ast,
)
from ulla.m2_v6_core import (
    HEAD_NAMES,
    HEAD_TERMINALS,
    EngineConfig,
    GenomeStateV6,
    M2V6Engine,
    make_neutral_g0,
)

# ---------------------------------------------------------------------------
# Deterministic Seed Derivation
# ---------------------------------------------------------------------------


def derive_seed(base_seed: int, *tags: Any) -> int:
    """Derive a deterministic 32-bit unsigned seed from base_seed and tags."""
    payload = "|".join([str(int(base_seed)), *(str(t) for t in tags)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


# ---------------------------------------------------------------------------
# Self-Contained Sign-Symmetric Synthetic Meta-Tasks (S1 & S2)
# ---------------------------------------------------------------------------


def _random_orthogonal(dim: int, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    return q * diag_sign.unsqueeze(0)


def _make_s1_model(seed: int) -> nn.Module:
    """Odd-symmetric 16->16->8 MLP (no bias) for exact (+x,+y)/(-x,-y) parity."""
    gen = torch.Generator().manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(16, 16, bias=False),
        nn.Tanh(),
        nn.Linear(16, 8, bias=False),
    )
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.25)
    return net


def _make_s2_model(seed: int) -> nn.Module:
    """8->16->4 MLP for 4-class antipodal non-stationary classification."""
    gen = torch.Generator().manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(8, 16, bias=False),
        nn.Tanh(),
        nn.Linear(16, 4, bias=False),
    )
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.25)
    return net


def _generate_s1_episode(
    ep_seed: int,
    horizon: int,
    batch_size: int = 8,
    noise_std: float = 0.08,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate 8d sign-symmetric fast-shift + revisit + unseen 2-stage composition + 8 distractors.

    Every regime map f(x_sig) is strictly odd: f(-x_sig) == -f(x_sig).
    Shift intervals are sampled in [20, 35] steps (scaled proportionally if horizon < 60).
    """
    gen = torch.Generator().manual_seed(ep_seed)
    rng = random.Random(ep_seed ^ 0x5A17)

    # 3 base odd regimes (A, B, C) + 1 unseen 2-stage composition D = f_B(f_A(x))
    w_a1 = _random_orthogonal(8, gen) * 1.15
    w_a2 = _random_orthogonal(8, gen) * 0.95
    w_b1 = _random_orthogonal(8, gen) * 1.15
    w_b2 = _random_orthogonal(8, gen) * 0.95
    w_c1 = _random_orthogonal(8, gen) * 1.10
    w_c2 = _random_orthogonal(8, gen) * 1.00

    def apply_regime(x_sig: torch.Tensor, rid: int) -> torch.Tensor:
        if rid == 0:
            return torch.tanh(x_sig @ w_a1) @ w_a2
        if rid == 1:
            return torch.tanh(x_sig @ w_b1) @ w_b2
        if rid == 2:
            return torch.tanh(x_sig @ w_c1) @ w_c2
        # Unseen 2-stage composition: f_B(f_A(x))
        h = torch.tanh(x_sig @ w_a1) @ w_a2
        return torch.tanh(h @ w_b1) @ w_b2

    # Schedule: early revisit of A and B within low_fi_horizon (44)
    regime_order = [0, 1, 0, 2, 1, 3, 0, 2]
    min_seg = max(8, horizon // 7)
    max_seg = max(min_seg + 2, horizon // 5)

    schedule: list[int] = []
    idx = 0
    while len(schedule) < horizon:
        seg_len = rng.randint(min_seg, max_seg)
        rid = regime_order[idx % len(regime_order)]
        schedule.extend([rid] * seg_len)
        idx += 1
    schedule = schedule[:horizon]

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(horizon):
        x_sig = torch.randn((batch_size, 8), generator=gen, dtype=torch.float32)
        x_dist = torch.randn((batch_size, 8), generator=gen, dtype=torch.float32)
        x = torch.cat([x_sig, x_dist], dim=1)
        y = apply_regime(x_sig, schedule[t]) + torch.randn((batch_size, 8), generator=gen, dtype=torch.float32) * noise_std
        batches.append((x, y))
    return batches


def _generate_s2_episode(
    ep_seed: int,
    horizon: int,
    batch_size: int = 8,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate 8d 4-class antipodal non-stationary classification stream.

    Prototypes satisfy proto[2] = -proto[0], proto[3] = -proto[1], so flipping
    x -> -x maps class y -> (y + 2) % 4 cleanly.
    """
    gen = torch.Generator().manual_seed(ep_seed)
    rng = random.Random(ep_seed ^ 0x9E37)

    def make_antipodal_protos() -> torch.Tensor:
        p0 = torch.randn((8,), generator=gen, dtype=torch.float32)
        p0 = p0 / (p0.norm() + 1e-8) * 1.8
        p1 = torch.randn((8,), generator=gen, dtype=torch.float32)
        # Orthogonalize p1 against p0 for clean 4-class separation
        p1 = p1 - torch.dot(p1, p0) / (torch.dot(p0, p0) + 1e-8) * p0
        p1 = p1 / (p1.norm() + 1e-8) * 1.8
        return torch.stack([p0, p1, -p0, -p1], dim=0)

    regimes = [make_antipodal_protos() for _ in range(3)]
    # 4th regime: unseen orthogonal rotation of regime 0
    rot_unseen = _random_orthogonal(8, gen)
    regimes.append(regimes[0] @ rot_unseen)

    regime_order = [0, 1, 0, 2, 3, 1]
    min_seg = max(8, horizon // 7)
    max_seg = max(min_seg + 2, horizon // 5)

    schedule: list[int] = []
    idx = 0
    while len(schedule) < horizon:
        seg_len = rng.randint(min_seg, max_seg)
        schedule.extend([regime_order[idx % len(regime_order)]] * seg_len)
        idx += 1
    schedule = schedule[:horizon]

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(horizon):
        protos = regimes[schedule[t]]
        y = torch.randint(0, 4, (batch_size,), generator=gen, dtype=torch.long)
        noise = torch.randn((batch_size, 8), generator=gen, dtype=torch.float32) * 0.45
        x = protos[y] + noise
        batches.append((x, y))
    return batches


# ---------------------------------------------------------------------------
# Candidate Evaluation (Sign-Symmetric Pairs + Compute & BD Telemetry)
# ---------------------------------------------------------------------------


@dataclass
class EvalMetrics:
    fitness: float
    raw_geom_ratio: float
    loss_s1: float
    loss_s2: float
    lib_usage: float
    util: float
    burst_rate: float
    bd_cell: tuple[int, int, int]
    total_nodes: int
    nan_inf_count: int
    budget_overshoot: int
    route_adopt_rate: float = 0.0


def compute_bd_cell(
    lib_usage: float,
    util: float,
    burst_rate: float,
    *,
    route_adopt_rate: float | None = None,
) -> tuple[int, int, int]:
    """Map continuous behavior descriptors to 4 x 3 x 3 = 36 MAP-Elites cell."""
    if route_adopt_rate is not None:
        if lib_usage <= 0.0:
            bd_lib = 0
        elif route_adopt_rate <= 0.0:
            bd_lib = 1
        elif route_adopt_rate <= 0.10:
            bd_lib = 2
        else:
            bd_lib = 3
    else:
        if lib_usage <= 0.0:
            bd_lib = 0
        elif lib_usage <= 0.10:
            bd_lib = 1
        elif lib_usage <= 0.30:
            bd_lib = 2
        else:
            bd_lib = 3

    if util < 0.55:
        bd_util = 0
    elif util < 0.85:
        bd_util = 1
    else:
        bd_util = 2

    if burst_rate < 0.05:
        bd_burst = 0
    elif burst_rate < 0.25:
        bd_burst = 1
    else:
        bd_burst = 2

    return (bd_lib, bd_util, bd_burst)


def _run_stream_pair(
    genome: GenomeStateV6,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    base_model: nn.Module,
    loss_fn: nn.Module,
    engine_cfg: EngineConfig,
    *,
    is_classification: bool,
    has_plan: bool = False,
) -> tuple[float, float, float, float, float, int, int]:
    """Run sign-symmetric pair: (+x,+y) & (-x,-y) for S1, (+x,y) & (-x,y_antipodal) for S2."""
    total_loss = 0.0
    total_steps = 0
    lib_events = 0
    route_events = 0
    burst_events = 0
    util_sum = 0.0
    nan_inf = 0
    overshoot = 0

    for sign in (1.0, -1.0):
        model = copy.deepcopy(base_model)
        engine = M2V6Engine(model, genome, config=engine_cfg)
        for x, y in batches:
            xs = x if sign > 0.0 else -x
            if is_classification:
                ys = y if sign > 0.0 else ((y + 2) % 4)
            else:
                ys = y if sign > 0.0 else -y

            tel = engine.step(xs, ys, loss_fn, has_plan=has_plan)
            if not math.isfinite(tel.eval_loss) or tel.eval_loss >= 1e5:
                nan_inf += 1
                total_loss += 1e3
                total_steps += 1
                break
            total_loss += tel.eval_loss
            total_steps += 1
            if tel.routed:
                route_events += 1
            if tel.routed or tel.consolidated:
                lib_events += 1
            if tel.k_exec >= 2:
                burst_events += 1

        if engine.accountant.total_spent > engine.accountant.budget_ceiling + 1e-9:
            overshoot += 1
        util_sum += engine.accountant.utilization

    mean_loss = total_loss / float(max(1, total_steps))
    lib_usage = lib_events / float(max(1, total_steps))
    route_adopt_rate = route_events / float(max(1, total_steps))
    burst_rate = burst_events / float(max(1, total_steps))
    mean_util = util_sum / 2.0
    return mean_loss, lib_usage, route_adopt_rate, mean_util, burst_rate, nan_inf, overshoot


def evaluate_genome_on_meta_tasks(
    genome: GenomeStateV6,
    s1_seeds: Sequence[int],
    s2_seeds: Sequence[int],
    horizon: int,
    *,
    rate: float = 4.0,
    lr: float = 2e-2,
    library_enabled: bool = True,
    g0_s1_ref: float | None = None,
    g0_s2_ref: float | None = None,
) -> EvalMetrics:
    """Evaluate a genome on sign-symmetric S1 and S2 streams with zero-overhead multi-LR robustness."""
    lr_mults = (1.0, 0.5, 1.5)
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    s1_losses: list[float] = []
    s2_losses: list[float] = []
    lib_usages: list[float] = []
    route_adopt_rates: list[float] = []
    utils: list[float] = []
    bursts: list[float] = []
    nan_inf_total = 0
    overshoot_total = 0

    for idx, ep_seed in enumerate(s1_seeds):
        lr_mult = lr_mults[idx % len(lr_mults)]
        cfg = EngineConfig(
            rate=rate,
            c_fwd=1.0,
            c_bwd=2.0,
            c_consolidate=1.0,
            b_max_mult=6.0,
            lr=lr * lr_mult,
            beta1=0.9,
            beta2=0.99,
            eps=1e-8,
            grad_clip=5.0,
            max_step_scale=1.0,
            k_max=12,
            max_route_candidates=4,
            replay_capacity=24,
            library_enabled=library_enabled,
        )
        bs = 8 if (idx % 2 == 0) else 2
        batches = _generate_s1_episode(ep_seed, horizon=horizon, batch_size=bs)
        base_model = _make_s1_model(derive_seed(ep_seed, "s1_model"))
        loss, lu, ra, ut, br, ni, ov = _run_stream_pair(
            genome,
            batches,
            base_model,
            mse,
            cfg,
            is_classification=False,
            has_plan=(idx % 2 == 1),
        )
        s1_losses.append(loss)
        lib_usages.append(lu)
        route_adopt_rates.append(ra)
        utils.append(ut)
        bursts.append(br)
        nan_inf_total += ni
        overshoot_total += ov

    for idx, ep_seed in enumerate(s2_seeds):
        lr_mult = lr_mults[idx % len(lr_mults)]
        cfg = EngineConfig(
            rate=rate,
            c_fwd=1.0,
            c_bwd=2.0,
            c_consolidate=1.0,
            b_max_mult=6.0,
            lr=lr * lr_mult,
            beta1=0.9,
            beta2=0.99,
            eps=1e-8,
            grad_clip=5.0,
            max_step_scale=1.0,
            k_max=12,
            max_route_candidates=4,
            replay_capacity=24,
            library_enabled=library_enabled,
        )
        batches = _generate_s2_episode(ep_seed, horizon=horizon)
        base_model = _make_s2_model(derive_seed(ep_seed, "s2_model"))
        loss, lu, ra, ut, br, ni, ov = _run_stream_pair(
            genome,
            batches,
            base_model,
            ce,
            cfg,
            is_classification=True,
            has_plan=(idx % 2 == 0),
        )
        s2_losses.append(loss)
        lib_usages.append(lu)
        route_adopt_rates.append(ra)
        utils.append(ut)
        bursts.append(br)
        nan_inf_total += ni
        overshoot_total += ov

    loss_s1 = sum(s1_losses) / float(max(1, len(s1_losses)))
    loss_s2 = sum(s2_losses) / float(max(1, len(s2_losses)))
    lib_usage = sum(lib_usages) / float(max(1, len(lib_usages)))
    route_adopt_rate = sum(route_adopt_rates) / float(max(1, len(route_adopt_rates)))
    util = sum(utils) / float(max(1, len(utils)))
    burst_rate = sum(bursts) / float(max(1, len(bursts)))
    total_nodes = genome.total_nodes()

    ref_s1 = g0_s1_ref if (g0_s1_ref is not None and g0_s1_ref > 1e-8) else max(loss_s1, 1e-8)
    ref_s2 = g0_s2_ref if (g0_s2_ref is not None and g0_s2_ref > 1e-8) else max(loss_s2, 1e-8)

    if nan_inf_total > 0 or overshoot_total > 0 or not (math.isfinite(loss_s1) and math.isfinite(loss_s2)):
        raw_geom = 1e4
        fitness = 1e4 + 1e-4 * float(total_nodes)
    else:
        ratio_s1 = max(1e-6, loss_s1 / ref_s1)
        ratio_s2 = max(1e-6, loss_s2 / ref_s2)
        raw_geom = math.sqrt(ratio_s1 * ratio_s2)
        fitness = raw_geom + 1e-4 * float(total_nodes)

    return EvalMetrics(
        fitness=fitness,
        raw_geom_ratio=raw_geom,
        loss_s1=loss_s1,
        loss_s2=loss_s2,
        lib_usage=lib_usage,
        util=util,
        burst_rate=burst_rate,
        bd_cell=compute_bd_cell(lib_usage, util, burst_rate, route_adopt_rate=route_adopt_rate),
        total_nodes=total_nodes,
        nan_inf_count=nan_inf_total,
        budget_overshoot=overshoot_total,
        route_adopt_rate=route_adopt_rate,
    )


def _eval_candidate_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level ProcessPoolExecutor worker (pure dict I/O, zero pickle imports)."""
    torch.set_num_threads(1)
    genome = GenomeStateV6.from_dict(payload["genome_dict"])
    metrics = evaluate_genome_on_meta_tasks(
        genome,
        s1_seeds=payload["s1_seeds"],
        s2_seeds=payload["s2_seeds"],
        horizon=int(payload["horizon"]),
        rate=float(payload["rate"]),
        lr=float(payload["lr"]),
        library_enabled=bool(payload["library_enabled"]),
        g0_s1_ref=payload["g0_s1_ref"],
        g0_s2_ref=payload["g0_s2_ref"],
    )
    return {
        "idx": int(payload["idx"]),
        "metrics": asdict(metrics),
    }


# ---------------------------------------------------------------------------
# AST Mutation & Template-Free Stratified Initialization
# ---------------------------------------------------------------------------

_COUPLED_HEAD_PAIRS: tuple[tuple[str, str], ...] = (
    ("prog_route", "prog_consolidate"),
    ("prog_route", "prog_score"),
    ("prog_consolidate", "prog_retain"),
    ("prog_adapt", "prog_reset"),
    ("prog_adapt", "prog_replay"),
    ("prog_adapt", "prog_update"),
)

_CONTROL_7_HEADS: tuple[str, ...] = (
    "prog_adapt",
    "prog_route",
    "prog_consolidate",
    "prog_reset",
    "prog_replay",
    "prog_score",
    "prog_retain",
)


def _prune_depth(node: ASTNode, max_depth: int, terminals: Sequence[str], rng: random.Random) -> ASTNode:
    if max_depth <= 1:
        if node.op in ("VAR", "CONST"):
            return node
        return ASTNode.var(rng.choice(terminals))
    if node.op in ("VAR", "CONST"):
        return node
    if node.op in UNARY_OPS:
        return ASTNode.unary(node.op, _prune_depth(node.children[0], max_depth - 1, terminals, rng))
    return ASTNode.binary(
        node.op,
        _prune_depth(node.children[0], max_depth - 1, terminals, rng),
        _prune_depth(node.children[1], max_depth - 1, terminals, rng),
    )


def mutate_ast(
    node: ASTNode,
    terminals: Sequence[str],
    rng: random.Random,
    *,
    max_depth: int = 4,
) -> ASTNode:
    """Apply a random structural or parametric mutation to an ASTNode."""
    mode = rng.random()

    if mode < 0.25:
        # Subtree replacement at random path
        if not node.children or rng.random() < 0.35:
            out = random_ast(terminals, rng, max_depth=max(1, min(3, max_depth)), const_range=(-3.5, 2.5))
        elif len(node.children) == 1:
            out = ASTNode.unary(node.op, mutate_ast(node.children[0], terminals, rng, max_depth=max_depth - 1))
        else:
            if rng.random() < 0.5:
                out = ASTNode.binary(
                    node.op,
                    mutate_ast(node.children[0], terminals, rng, max_depth=max_depth - 1),
                    node.children[1],
                )
            else:
                out = ASTNode.binary(
                    node.op,
                    node.children[0],
                    mutate_ast(node.children[1], terminals, rng, max_depth=max_depth - 1),
                )
    elif mode < 0.50:
        # Point mutation (constant jitter, var swap, or op swap)
        if node.op == "CONST":
            assert isinstance(node.value, float)
            delta = rng.gauss(0.0, 0.5)
            out = ASTNode.const(round(max(-4.0, min(4.0, node.value + delta)), 4))
        elif node.op == "VAR":
            out = ASTNode.var(rng.choice(terminals))
        elif node.op in UNARY_OPS:
            out = ASTNode.unary(rng.choice(UNARY_OPS), node.children[0])
        else:
            out = ASTNode.binary(rng.choice(BINARY_OPS), node.children[0], node.children[1])
    elif mode < 0.72:
        # Wrap with unary or binary op
        if rng.random() < 0.45:
            out = ASTNode.unary(rng.choice(UNARY_OPS), node)
        else:
            other = random_ast(terminals, rng, max_depth=2, const_range=(-3.5, 2.5))
            op = rng.choice(BINARY_OPS)
            out = ASTNode.binary(op, node, other) if rng.random() < 0.5 else ASTNode.binary(op, other, node)
    elif mode < 0.88:
        # Hoist child (simplification / shrinkage)
        if node.children:
            out = rng.choice(node.children)
        else:
            out = random_ast(terminals, rng, max_depth=2, const_range=(-3.5, 2.5))
    else:
        # Fresh small random AST
        out = random_ast(terminals, rng, max_depth=max(1, min(3, max_depth)), const_range=(-3.5, 2.5))

    out = _prune_depth(out, max_depth=max_depth, terminals=terminals, rng=rng)
    return simplify_ast(out)


def mutate_genome(
    parent: GenomeStateV6,
    active_heads: Sequence[str],
    rng: random.Random,
    *,
    p_coupled: float = 0.35,
    max_depth: int = 4,
) -> GenomeStateV6:
    """Mutate 1 head or a coupled head pair (probability p_coupled)."""
    heads = parent.head_map()
    active_set = set(active_heads)
    valid_pairs = [pair for pair in _COUPLED_HEAD_PAIRS if pair[0] in active_set and pair[1] in active_set]

    if valid_pairs and rng.random() < p_coupled:
        h1, h2 = rng.choice(valid_pairs)
        to_mutate = (h1, h2)
    else:
        to_mutate = (rng.choice(list(active_heads)),)

    for h in to_mutate:
        heads[h] = mutate_ast(heads[h], HEAD_TERMINALS[h], rng, max_depth=max_depth)

    return GenomeStateV6(
        prog_adapt=heads["prog_adapt"],
        prog_route=heads["prog_route"],
        prog_consolidate=heads["prog_consolidate"],
        prog_reset=heads["prog_reset"],
        prog_replay=heads["prog_replay"],
        prog_score=heads["prog_score"],
        prog_retain=heads["prog_retain"],
        prog_update=heads["prog_update"],
        version="v6",
        metadata=dict(parent.metadata),
    )


def stratified_init_genomes(
    n_init: int,
    base_genome: GenomeStateV6,
    active_heads: Sequence[str],
    rng: random.Random,
) -> list[GenomeStateV6]:
    """Template-free stratified initialization spanning depths and bias regimes.

    No domain-specific templates are injected; only random ASTs over HEAD_TERMINALS
    with stratified depth (1..3) and constant ranges so initial population naturally
    explores both inactive and active library/burst regimes.
    """
    genomes: list[GenomeStateV6] = [base_genome]
    active_list = list(active_heads)
    const_ranges = ((-3.5, 0.5), (-2.5, 1.5), (-1.0, 2.0), (-3.5, 2.5))
    partial_cutoff = max(2, n_init // 3)

    for idx in range(1, max(1, n_init)):
        depth = 1 + (idx % 3)
        c_range = const_ranges[idx % len(const_ranges)]
        heads = base_genome.head_map()
        if len(active_list) > 2 and idx <= partial_cutoff:
            k_sub = rng.randint(2, min(3, len(active_list)))
            target_heads = rng.sample(active_list, k_sub)
        else:
            target_heads = active_list
        for h in target_heads:
            ast_node = random_ast(
                HEAD_TERMINALS[h],
                rng,
                max_depth=depth,
                const_prob=0.25,
                const_range=c_range,
            )
            heads[h] = simplify_ast(ast_node)
        genomes.append(
            GenomeStateV6(
                prog_adapt=heads["prog_adapt"],
                prog_route=heads["prog_route"],
                prog_consolidate=heads["prog_consolidate"],
                prog_reset=heads["prog_reset"],
                prog_replay=heads["prog_replay"],
                prog_score=heads["prog_score"],
                prog_retain=heads["prog_retain"],
                prog_update=heads["prog_update"],
                version="v6",
                metadata={"init_idx": idx, "strat_depth": depth},
            )
        )
    return genomes


# ---------------------------------------------------------------------------
# 3D MAP-Elites Archive (4 x 3 x 3 = 36 Cells)
# ---------------------------------------------------------------------------


@dataclass
class ArchiveEntry:
    genome: GenomeStateV6
    metrics: EvalMetrics
    stage: int
    eval_id: int


class MapElites3D:
    """4 x 3 x 3 = 36-cell 3D MAP-Elites archive (bd_lib x bd_util x bd_burst)."""

    TOTAL_CELLS: int = 36

    def __init__(self) -> None:
        self.cells: dict[tuple[int, int, int], ArchiveEntry] = {}

    def try_insert(self, genome: GenomeStateV6, metrics: EvalMetrics, *, stage: int, eval_id: int) -> bool:
        if metrics.nan_inf_count > 0 or metrics.budget_overshoot > 0:
            return False
        cell = metrics.bd_cell
        prev = self.cells.get(cell)
        if prev is None or metrics.fitness < prev.metrics.fitness:
            self.cells[cell] = ArchiveEntry(genome=genome, metrics=metrics, stage=stage, eval_id=eval_id)
            return True
        return False

    def select_parent(self, rng: random.Random, *, lib_active_prob: float = 0.75) -> ArchiveEntry:
        """Balanced parent selection across route-active (40%), burst-active (25%), stepstone (10%), and uniform (25%)."""
        if not self.cells:
            raise RuntimeError("Cannot select parent from empty MAP-Elites archive")
        route_active = [e for cell, e in self.cells.items() if cell[0] >= 2]
        burst_active = [e for cell, e in self.cells.items() if cell[2] >= 1]
        stepstone = [e for cell, e in self.cells.items() if cell[0] == 1]
        u = rng.random()
        if u < 0.40 and route_active:
            return rng.choice(route_active)
        if 0.40 <= u < 0.65 and burst_active:
            return rng.choice(burst_active)
        if 0.65 <= u < 0.75 and stepstone:
            return rng.choice(stepstone)
        return rng.choice(list(self.cells.values()))

    def top_k(self, k: int) -> list[ArchiveEntry]:
        entries = sorted(self.cells.values(), key=lambda e: e.metrics.fitness)
        return entries[: max(1, k)]

    def best(self) -> ArchiveEntry | None:
        if not self.cells:
            return None
        return min(self.cells.values(), key=lambda e: e.metrics.fitness)

    def coverage(self) -> float:
        return len(self.cells) / float(self.TOTAL_CELLS)

    def lib_active_cells(self) -> int:
        return sum(1 for cell in self.cells if cell[0] > 0)


# ---------------------------------------------------------------------------
# 3-Stage Co-Evolution Runner
# ---------------------------------------------------------------------------


@dataclass
class MetaEvolverConfig:
    evo_seed: int = 0
    budget_scale: float = 1.0
    rate: float = 4.0
    lr: float = 2e-2
    n_init: int = 48
    stage1_evals: int = 48
    stage2_evals: int = 120
    stage3_evals: int = 64
    low_fi_horizon: int = 44
    high_fi_horizon: int = 72
    meta_val_horizon: int = 80
    meta_val_episodes: int = 3
    meta_val_top_k: int = 10
    p_coupled: float = 0.35
    lib_parent_prob: float = 0.75
    workers: int = 1

    def scaled_counts(self) -> dict[str, int]:
        s = max(0.05, min(1.0, float(self.budget_scale)))
        return {
            "n_init": max(6, int(round(self.n_init * s))),
            "stage1_evals": max(8, int(round(self.stage1_evals * s))),
            "stage2_evals": max(14, int(round(self.stage2_evals * s))),
            "stage3_evals": max(8, int(round(self.stage3_evals * s))),
            "meta_val_episodes": max(2, int(round(self.meta_val_episodes * max(0.5, s)))),
            "meta_val_top_k": max(4, int(round(self.meta_val_top_k * max(0.4, s)))),
            "low_fi_horizon": max(24, int(round(self.low_fi_horizon * max(0.75, s)))),
            "high_fi_horizon": max(48, int(round(self.high_fi_horizon * max(0.7, s)))),
            "meta_val_horizon": max(56, int(round(self.meta_val_horizon * max(0.7, s)))),
        }


@dataclass
class MetaEvolutionResult:
    evo_seed: int
    best_genome: GenomeStateV6
    g0_genome: GenomeStateV6
    best_meta_val_metrics: EvalMetrics
    g0_meta_val_metrics: EvalMetrics
    archive_coverage: float
    archive_occupied: int
    archive_lib_active_cells: int
    total_evals: int
    nan_inf_total: int
    budget_overshoot_total: int
    elapsed_sec: float
    stage_summaries: dict[str, Any] = field(default_factory=dict)


def _eval_batch(
    genomes: Sequence[GenomeStateV6],
    s1_seeds: Sequence[int],
    s2_seeds: Sequence[int],
    horizon: int,
    *,
    rate: float,
    lr: float,
    library_enabled: bool,
    g0_s1_ref: float,
    g0_s2_ref: float,
    executor: ProcessPoolExecutor | None,
) -> list[EvalMetrics]:
    if not genomes:
        return []
    if executor is None or len(genomes) == 1:
        return [
            evaluate_genome_on_meta_tasks(
                g,
                s1_seeds=s1_seeds,
                s2_seeds=s2_seeds,
                horizon=horizon,
                rate=rate,
                lr=lr,
                library_enabled=library_enabled,
                g0_s1_ref=g0_s1_ref,
                g0_s2_ref=g0_s2_ref,
            )
            for g in genomes
        ]

    payloads = [
        {
            "idx": i,
            "genome_dict": g.to_dict(),
            "s1_seeds": list(s1_seeds),
            "s2_seeds": list(s2_seeds),
            "horizon": horizon,
            "rate": rate,
            "lr": lr,
            "library_enabled": library_enabled,
            "g0_s1_ref": g0_s1_ref,
            "g0_s2_ref": g0_s2_ref,
        }
        for i, g in enumerate(genomes)
    ]
    results = list(executor.map(_eval_candidate_worker, payloads))
    results.sort(key=lambda r: r["idx"])
    out: list[EvalMetrics] = []
    for r in results:
        m = r["metrics"]
        out.append(
            EvalMetrics(
                fitness=float(m["fitness"]),
                raw_geom_ratio=float(m["raw_geom_ratio"]),
                loss_s1=float(m["loss_s1"]),
                loss_s2=float(m["loss_s2"]),
                lib_usage=float(m["lib_usage"]),
                util=float(m["util"]),
                burst_rate=float(m["burst_rate"]),
                bd_cell=tuple(int(x) for x in m["bd_cell"]),  # type: ignore[arg-type]
                total_nodes=int(m["total_nodes"]),
                nan_inf_count=int(m["nan_inf_count"]),
                budget_overshoot=int(m["budget_overshoot"]),
                route_adopt_rate=float(m.get("route_adopt_rate", 0.0)),
            )
        )
    return out


def run_meta_evolution(cfg: MetaEvolverConfig) -> MetaEvolutionResult:
    """Run 3-stage co-evolution with 3D MAP-Elites and held-out Meta-Val selection."""
    t0 = time.perf_counter()
    counts = cfg.scaled_counts()
    rng = random.Random(derive_seed(cfg.evo_seed, "meta_evolver_rng"))

    k_burst = ComputeAccountant(rate=cfg.rate, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0).k_burst
    g0 = make_neutral_g0(k_burst=k_burst)

    # Disjoint deterministic episode seeds for Train (low/high fi) and Meta-Val
    s1_train_seeds = [derive_seed(cfg.evo_seed, "train_s1", i) for i in range(2)]
    s2_train_seeds = [derive_seed(cfg.evo_seed, "train_s2", i) for i in range(2)]
    s1_low_seeds = [s1_train_seeds[0]]
    s2_low_seeds = [s2_train_seeds[0]]

    s1_val_seeds = [derive_seed(cfg.evo_seed, "metaval_s1", i) for i in range(counts["meta_val_episodes"])]
    s2_val_seeds = [derive_seed(cfg.evo_seed, "metaval_s2", i) for i in range(counts["meta_val_episodes"])]

    # Reference G0 evaluations
    g0_low = evaluate_genome_on_meta_tasks(
        g0, s1_low_seeds, s2_low_seeds, counts["low_fi_horizon"], rate=cfg.rate, lr=cfg.lr, library_enabled=True
    )
    g0_high = evaluate_genome_on_meta_tasks(
        g0, s1_train_seeds, s2_train_seeds, counts["high_fi_horizon"], rate=cfg.rate, lr=cfg.lr, library_enabled=True
    )
    g0_val = evaluate_genome_on_meta_tasks(
        g0, s1_val_seeds, s2_val_seeds, counts["meta_val_horizon"], rate=cfg.rate, lr=cfg.lr, library_enabled=True
    )

    archive = MapElites3D()
    eval_id = 0
    nan_inf_total = 0
    overshoot_total = 0
    batch_size = max(1, int(cfg.workers))
    executor = ProcessPoolExecutor(max_workers=batch_size) if batch_size > 1 else None

    try:
        # ------------------------------------------------------------------
        # Stage 1: Evolve prog_update alone (control heads fixed to G0)
        # ------------------------------------------------------------------
        s1_pool: list[tuple[GenomeStateV6, EvalMetrics]] = [(g0, g0_high)]
        s1_init = stratified_init_genomes(
            max(4, counts["stage1_evals"] // 2),
            g0,
            active_heads=("prog_update",),
            rng=rng,
        )
        s1_metrics = _eval_batch(
            s1_init,
            s1_train_seeds,
            s2_train_seeds,
            counts["high_fi_horizon"],
            rate=cfg.rate,
            lr=cfg.lr,
            library_enabled=False,
            g0_s1_ref=g0_high.loss_s1,
            g0_s2_ref=g0_high.loss_s2,
            executor=executor,
        )
        for g, m in zip(s1_init, s1_metrics):
            eval_id += 1
            nan_inf_total += m.nan_inf_count
            overshoot_total += m.budget_overshoot
            s1_pool.append((g, m))

        remaining_s1 = max(0, counts["stage1_evals"] - len(s1_init))
        while remaining_s1 > 0:
            n_cur = min(batch_size, remaining_s1)
            s1_pool.sort(key=lambda item: item[1].fitness)
            top_parents = [item[0] for item in s1_pool[: max(2, min(6, len(s1_pool)))]]
            children = [
                mutate_genome(rng.choice(top_parents), ("prog_update",), rng, p_coupled=0.0)
                for _ in range(n_cur)
            ]
            c_metrics = _eval_batch(
                children,
                s1_train_seeds,
                s2_train_seeds,
                counts["high_fi_horizon"],
                rate=cfg.rate,
                lr=cfg.lr,
                library_enabled=False,
                g0_s1_ref=g0_high.loss_s1,
                g0_s2_ref=g0_high.loss_s2,
                executor=executor,
            )
            for g, m in zip(children, c_metrics):
                eval_id += 1
                nan_inf_total += m.nan_inf_count
                overshoot_total += m.budget_overshoot
                s1_pool.append((g, m))
            remaining_s1 -= n_cur

        s1_pool.sort(key=lambda item: item[1].fitness)
        best_s1_genome, best_s1_metrics = s1_pool[0]

        # ------------------------------------------------------------------
        # Stage 2: Evolve 7 control heads with 2-stage fidelity + 3D MAP-Elites
        # ------------------------------------------------------------------
        s2_init = stratified_init_genomes(
            counts["n_init"],
            best_s1_genome,
            active_heads=_CONTROL_7_HEADS,
            rng=rng,
        )
        # Include calibrated G0 directly in archive baseline
        archive.try_insert(g0, g0_high, stage=2, eval_id=eval_id)

        # Low-fidelity screening of initial stratified population
        low_metrics = _eval_batch(
            s2_init,
            s1_low_seeds,
            s2_low_seeds,
            counts["low_fi_horizon"],
            rate=cfg.rate,
            lr=cfg.lr,
            library_enabled=True,
            g0_s1_ref=g0_low.loss_s1,
            g0_s2_ref=g0_low.loss_s2,
            executor=executor,
        )
        eval_id += len(s2_init)
        for m in low_metrics:
            nan_inf_total += m.nan_inf_count
            overshoot_total += m.budget_overshoot

        # Promote top 50% + best per low-fi bd_cell to high-fidelity evaluation
        promoted_indices: set[int] = set()
        cell_best: dict[tuple[int, int, int], tuple[float, int]] = {}
        for idx, m in enumerate(low_metrics):
            prev = cell_best.get(m.bd_cell)
            if prev is None or m.fitness < prev[0]:
                cell_best[m.bd_cell] = (m.fitness, idx)
        for _, idx in cell_best.values():
            promoted_indices.add(idx)
        ranked_init = sorted(range(len(s2_init)), key=lambda i: low_metrics[i].fitness)
        for idx in ranked_init[: max(4, len(s2_init) // 2)]:
            promoted_indices.add(idx)

        promoted_genomes = [s2_init[i] for i in sorted(promoted_indices)]
        hi_metrics = _eval_batch(
            promoted_genomes,
            s1_train_seeds,
            s2_train_seeds,
            counts["high_fi_horizon"],
            rate=cfg.rate,
            lr=cfg.lr,
            library_enabled=True,
            g0_s1_ref=g0_high.loss_s1,
            g0_s2_ref=g0_high.loss_s2,
            executor=executor,
        )
        for g, m in zip(promoted_genomes, hi_metrics):
            eval_id += 1
            nan_inf_total += m.nan_inf_count
            overshoot_total += m.budget_overshoot
            archive.try_insert(g, m, stage=2, eval_id=eval_id)

        # Iterative 2-stage fidelity Stage 2 mutations
        remaining_s2 = max(0, counts["stage2_evals"] - len(promoted_genomes))
        while remaining_s2 > 0:
            n_cur = min(max(2, batch_size), remaining_s2)
            children = [
                mutate_genome(
                    archive.select_parent(rng, lib_active_prob=cfg.lib_parent_prob).genome,
                    _CONTROL_7_HEADS,
                    rng,
                    p_coupled=cfg.p_coupled,
                )
                for _ in range(n_cur)
            ]
            c_low = _eval_batch(
                children,
                s1_low_seeds,
                s2_low_seeds,
                counts["low_fi_horizon"],
                rate=cfg.rate,
                lr=cfg.lr,
                library_enabled=True,
                g0_s1_ref=g0_low.loss_s1,
                g0_s2_ref=g0_low.loss_s2,
                executor=executor,
            )
            eval_id += len(children)
            for m in c_low:
                nan_inf_total += m.nan_inf_count
                overshoot_total += m.budget_overshoot

            # Promote candidates that either discover a new cell or beat 1.05x current best
            best_cur = archive.best()
            thresh = (best_cur.metrics.fitness * 1.15) if best_cur is not None else 1.2
            promo: list[GenomeStateV6] = []
            for g, m in zip(children, c_low):
                if m.bd_cell not in archive.cells or m.fitness <= thresh:
                    promo.append(g)
            if not promo:
                best_idx = min(range(len(children)), key=lambda i: c_low[i].fitness)
                promo.append(children[best_idx])

            c_hi = _eval_batch(
                promo,
                s1_train_seeds,
                s2_train_seeds,
                counts["high_fi_horizon"],
                rate=cfg.rate,
                lr=cfg.lr,
                library_enabled=True,
                g0_s1_ref=g0_high.loss_s1,
                g0_s2_ref=g0_high.loss_s2,
                executor=executor,
            )
            for g, m in zip(promo, c_hi):
                eval_id += 1
                nan_inf_total += m.nan_inf_count
                overshoot_total += m.budget_overshoot
                archive.try_insert(g, m, stage=2, eval_id=eval_id)
            remaining_s2 -= n_cur

        # ------------------------------------------------------------------
        # Stage 3: Joint fine-tuning of all 8 heads
        # ------------------------------------------------------------------
        remaining_s3 = counts["stage3_evals"]
        while remaining_s3 > 0:
            n_cur = min(batch_size, remaining_s3)
            children = [
                mutate_genome(
                    archive.select_parent(rng, lib_active_prob=cfg.lib_parent_prob).genome,
                    HEAD_NAMES,
                    rng,
                    p_coupled=cfg.p_coupled,
                )
                for _ in range(n_cur)
            ]
            c_hi = _eval_batch(
                children,
                s1_train_seeds,
                s2_train_seeds,
                counts["high_fi_horizon"],
                rate=cfg.rate,
                lr=cfg.lr,
                library_enabled=True,
                g0_s1_ref=g0_high.loss_s1,
                g0_s2_ref=g0_high.loss_s2,
                executor=executor,
            )
            for g, m in zip(children, c_hi):
                eval_id += 1
                nan_inf_total += m.nan_inf_count
                overshoot_total += m.budget_overshoot
                archive.try_insert(g, m, stage=3, eval_id=eval_id)
            remaining_s3 -= n_cur

        # ------------------------------------------------------------------
        # Held-Out Meta-Val Selection
        # ------------------------------------------------------------------
        candidates: list[GenomeStateV6] = [e.genome for e in archive.top_k(counts["meta_val_top_k"])]
        # Ensure best route-active (or lib-active fallback) elite is always included in Meta-Val finalists
        route_entries = sorted(
            [e for cell, e in archive.cells.items() if cell[0] >= 2],
            key=lambda e: e.metrics.fitness,
        )
        lib_entries = (
            route_entries
            if route_entries
            else sorted(
                [e for cell, e in archive.cells.items() if cell[0] > 0],
                key=lambda e: e.metrics.fitness,
            )
        )
        seen_hashes = {g.sha256() for g in candidates}
        for e in lib_entries[:2]:
            h = e.genome.sha256()
            if h not in seen_hashes:
                candidates.append(e.genome)
                seen_hashes.add(h)
        burst_entries = sorted(
            [e for cell, e in archive.cells.items() if cell[2] >= 1],
            key=lambda e: e.metrics.fitness,
        )
        for e in burst_entries[:2]:
            h = e.genome.sha256()
            if h not in seen_hashes:
                candidates.append(e.genome)
                seen_hashes.add(h)

        val_metrics = _eval_batch(
            candidates,
            s1_val_seeds,
            s2_val_seeds,
            counts["meta_val_horizon"],
            rate=cfg.rate,
            lr=cfg.lr,
            library_enabled=True,
            g0_s1_ref=g0_val.loss_s1,
            g0_s2_ref=g0_val.loss_s2,
            executor=executor,
        )
        for m in val_metrics:
            eval_id += 1
            nan_inf_total += m.nan_inf_count
            overshoot_total += m.budget_overshoot

        best_val_idx = min(range(len(candidates)), key=lambda i: val_metrics[i].fitness)
        best_genome = candidates[best_val_idx]
        best_val_metrics = val_metrics[best_val_idx]

        # Annotate selected genome metadata
        best_genome = GenomeStateV6(
            prog_adapt=best_genome.prog_adapt,
            prog_route=best_genome.prog_route,
            prog_consolidate=best_genome.prog_consolidate,
            prog_reset=best_genome.prog_reset,
            prog_replay=best_genome.prog_replay,
            prog_score=best_genome.prog_score,
            prog_retain=best_genome.prog_retain,
            prog_update=best_genome.prog_update,
            version="v6",
            metadata={
                "tag": f"GT_seed{cfg.evo_seed}",
                "evo_seed": cfg.evo_seed,
                "budget_scale": cfg.budget_scale,
                "meta_val_fitness": round(best_val_metrics.fitness, 6),
                "meta_val_lib_usage": round(best_val_metrics.lib_usage, 6),
                "meta_val_util": round(best_val_metrics.util, 6),
                "meta_val_route_adopt_rate": round(best_val_metrics.route_adopt_rate, 6),
                "meta_val_burst_rate": round(best_val_metrics.burst_rate, 6),
            },
        )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    elapsed = time.perf_counter() - t0
    return MetaEvolutionResult(
        evo_seed=cfg.evo_seed,
        best_genome=best_genome,
        g0_genome=g0,
        best_meta_val_metrics=best_val_metrics,
        g0_meta_val_metrics=g0_val,
        archive_coverage=archive.coverage(),
        archive_occupied=len(archive.cells),
        archive_lib_active_cells=archive.lib_active_cells(),
        total_evals=eval_id,
        nan_inf_total=nan_inf_total,
        budget_overshoot_total=overshoot_total,
        elapsed_sec=elapsed,
        stage_summaries={
            "stage1_best_fitness": best_s1_metrics.fitness,
            "g0_high_loss_s1": g0_high.loss_s1,
            "g0_high_loss_s2": g0_high.loss_s2,
            "g0_val_loss_s1": g0_val.loss_s1,
            "g0_val_loss_s2": g0_val.loss_s2,
            "scaled_counts": counts,
        },
    )
