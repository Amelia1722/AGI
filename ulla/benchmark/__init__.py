"""ULLA 3-axis benchmark suite (RSB-6 backbone, profiler, synthetic tasks, runner)."""

from ulla.benchmark.models import BPFrozenWrapper, RSB6Model, RSBBlock
from ulla.benchmark.profiler import VRAM_LIMIT_MIB, ComputeProfiler, ProfileSummary
from ulla.benchmark.run_3axis import ARMS, run_benchmark
from ulla.benchmark.tasks import (
    B2NonStationaryStream,
    compute_bwt,
    generate_a1_hierarchical,
    generate_b1_sequential_tasks,
    generate_c1_two_stage,
    harmonic_accuracy,
)

__all__ = [
    "ARMS",
    "B2NonStationaryStream",
    "BPFrozenWrapper",
    "ComputeProfiler",
    "ProfileSummary",
    "RSB6Model",
    "RSBBlock",
    "VRAM_LIMIT_MIB",
    "compute_bwt",
    "generate_a1_hierarchical",
    "generate_b1_sequential_tasks",
    "generate_c1_two_stage",
    "harmonic_accuracy",
    "run_benchmark",
]
