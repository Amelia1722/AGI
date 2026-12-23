"""Compute profiler for ULLA 3-axis benchmarks: FLOPs, wall-clock latency, peak VRAM, and parameter counts."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

import torch

VRAM_LIMIT_MIB = 5632.0


@dataclass
class ProfileSummary:
    steps: int
    total_flops: int
    total_wall_sec: float
    ms_per_step: float
    peak_vram_mib: float
    vram_within_limit: bool
    param_count: int
    max_param_count: int

    def to_dict(self) -> Dict[str, float | int | bool]:
        return {
            "steps": self.steps,
            "total_flops": self.total_flops,
            "total_wall_sec": round(self.total_wall_sec, 6),
            "ms_per_step": round(self.ms_per_step, 4),
            "peak_vram_mib": round(self.peak_vram_mib, 3),
            "vram_within_limit": self.vram_within_limit,
            "param_count": self.param_count,
            "max_param_count": self.max_param_count,
        }


class ComputeProfiler:
    """Tracks FLOPs, step latency (ms/step), peak VRAM (MiB), and parameter budgets."""

    def __init__(
        self,
        device: torch.device,
        param_count: int = 0,
        vram_limit_mib: float = VRAM_LIMIT_MIB,
    ) -> None:
        self.device = device
        self.vram_limit_mib = float(vram_limit_mib)
        self.param_count = int(param_count)
        self.max_param_count = int(param_count)
        self.total_flops: int = 0
        self.step_times_ms: List[float] = []
        self._peak_vram_mib: float = 0.0
        self._use_cuda = device.type == "cuda" and torch.cuda.is_available()
        if self._use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

    def update_param_count(self, param_count: int) -> None:
        self.param_count = int(param_count)
        if self.param_count > self.max_param_count:
            self.max_param_count = self.param_count

    def add_flops(self, extra_flops: int) -> None:
        """Record additional FLOPs executed outside a single base step (e.g. consolidation)."""
        self.total_flops += int(extra_flops)

    @contextmanager
    def profile_step(self, step_flops: int) -> Iterator[None]:
        if self._use_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._use_cuda:
                torch.cuda.synchronize(self.device)
                peak_bytes = torch.cuda.max_memory_allocated(self.device)
                peak_mib = float(peak_bytes) / (1024.0 * 1024.0)
                if peak_mib > self._peak_vram_mib:
                    self._peak_vram_mib = peak_mib
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.step_times_ms.append(dt_ms)
            self.total_flops += int(step_flops)

    def summary(self) -> ProfileSummary:
        steps = len(self.step_times_ms)
        total_ms = sum(self.step_times_ms)
        ms_per_step = (total_ms / float(steps)) if steps > 0 else 0.0
        return ProfileSummary(
            steps=steps,
            total_flops=self.total_flops,
            total_wall_sec=total_ms / 1000.0,
            ms_per_step=ms_per_step,
            peak_vram_mib=self._peak_vram_mib,
            vram_within_limit=self._peak_vram_mib <= self.vram_limit_mib,
            param_count=self.param_count,
            max_param_count=self.max_param_count,
        )
