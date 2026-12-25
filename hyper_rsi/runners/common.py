"""Shared constants, GPU hygiene helpers, atomic I/O, and exact statistics for hyper_rsi runners."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hyper_rsi.harness.isolation import IsolationViolationError  # noqa: F401
from hyper_rsi.harness.manifest import HarnessTamperedError, verify_harness_manifest

# RTX 3080 VRAM & qualification ceilings (RFC §7.1 / §8.2)
VRAM_DEFAULT_ALLOC_MIB: float = 5632.0
VRAM_NF4_FROZEN_ALLOC_MIB: float = 6912.0
VRAM_GPU_TOTAL_MIB: float = 9216.0
VRAM_PRE_RUN_IDLE_MIB: float = 1500.0
VRAM_DELTA_MEDIAN_MAX_MIB: float = 32.0
STAGE1_MAX_TRUNC_RATE: float = 0.02
STAGE1_BASE_PASS_MIN: float = 0.15
STAGE1_BASE_PASS_MAX: float = 0.65

# Standard Kill-Criterion CLI exit codes
EXIT_PASS: int = 0
EXIT_KC1: int = 2
EXIT_KC2: int = 3
EXIT_KC3: int = 4
EXIT_KC5: int = 5
EXIT_KC4: int = 6
EXIT_KC_EMERGE: int = 7


@dataclass(frozen=True)
class GPUHygieneReport:
    pre_run_idle_vram_mib: float
    ollama_ps_vram_mib: float
    peak_process_allocated_mib: float
    peak_gpu_total_mib: float
    post_run_python_gpu_procs: int
    vram_delta_median_mib: float
    rpc_errors: int
    vram_profile: str = "nf4_frozen"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_gpu_hygiene_limits(gpu_hygiene: GPUHygieneReport) -> list[str]:
    """Validate RFC §7.1 / §8.1 G-M2-4 GPU hygiene limits; returns list of failure messages."""
    failures: list[str] = []
    alloc_limit = (
        VRAM_NF4_FROZEN_ALLOC_MIB
        if gpu_hygiene.vram_profile == "nf4_frozen"
        else VRAM_DEFAULT_ALLOC_MIB
    )
    if gpu_hygiene.pre_run_idle_vram_mib > VRAM_PRE_RUN_IDLE_MIB:
        failures.append(
            f"pre_run_idle_vram_mib={gpu_hygiene.pre_run_idle_vram_mib:.1f}>{VRAM_PRE_RUN_IDLE_MIB:.1f}"
        )
    if gpu_hygiene.ollama_ps_vram_mib != 0.0:
        failures.append(
            f"ollama_ps_vram_mib={gpu_hygiene.ollama_ps_vram_mib:.1f}!=0.0"
        )
    if gpu_hygiene.peak_process_allocated_mib > alloc_limit:
        failures.append(
            f"peak_process_allocated_mib={gpu_hygiene.peak_process_allocated_mib:.1f}>{alloc_limit:.1f}"
        )
    if gpu_hygiene.peak_gpu_total_mib > VRAM_GPU_TOTAL_MIB:
        failures.append(
            f"peak_gpu_total_mib={gpu_hygiene.peak_gpu_total_mib:.1f}>{VRAM_GPU_TOTAL_MIB:.1f}"
        )
    if gpu_hygiene.post_run_python_gpu_procs != 0:
        failures.append(
            f"post_run_python_gpu_procs={gpu_hygiene.post_run_python_gpu_procs}!=0"
        )
    if gpu_hygiene.vram_delta_median_mib > VRAM_DELTA_MEDIAN_MAX_MIB:
        failures.append(
            f"vram_delta_median_mib={gpu_hygiene.vram_delta_median_mib:.1f}>{VRAM_DELTA_MEDIAN_MAX_MIB:.1f}"
        )
    if gpu_hygiene.rpc_errors != 0:
        failures.append(f"rpc_errors={gpu_hygiene.rpc_errors}!=0")
    return failures


def resolve_repo_root(repo_root: Path | None = None) -> Path:
    """Resolve the repository root directory."""
    if repo_root is not None:
        return Path(repo_root).resolve()
    # hyper_rsi/runners/common.py -> parents[2] is repo root
    return Path(__file__).resolve().parents[2]


def assert_harness_unmodified(repo_root: Path) -> dict[str, Any]:
    """Verify hyper_rsi/harness/*.py SHA-256 manifest; raises HarnessTamperedError (KC-5)."""
    return verify_harness_manifest(resolve_repo_root(repo_root))


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Compute file SHA-256 and raise ValueError on mismatch."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found for SHA-256 check: {file_path}")
    actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
    expected = str(expected_sha256).strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {file_path}: expected {expected}, got {actual}"
        )
    return actual


def atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    """Atomically write strict UTF-8 JSON (allow_nan=False) and return file SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    encoded = text.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return digest


def _parse_ollama_size_mib(line: str) -> float:
    """Extract MiB estimate from an `ollama ps` row if present."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*(GB|GiB|MB|MiB)", line, re.IGNORECASE)
    if not match:
        return 0.0
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit in ("gb", "gib"):
        return val * 1024.0
    return val


def unload_all_ollama_models(dry_run: bool = False) -> float:
    """Unload any resident Ollama models and return residual VRAM MiB (0.0 if absent/dry_run)."""
    if dry_run:
        return 0.0
    try:
        ps_res = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return 0.0

    if ps_res.returncode != 0:
        return 0.0

    lines = [ln.strip() for ln in ps_res.stdout.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return 0.0

    for row in lines[1:]:
        parts = row.split()
        if parts:
            model_name = parts[0]
            try:
                subprocess.run(
                    ["ollama", "stop", model_name],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    check=False,
                )
            except (FileNotFoundError, OSError, subprocess.SubprocessError):
                pass

    try:
        post_res = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return 0.0

    post_lines = [ln.strip() for ln in post_res.stdout.splitlines() if ln.strip()]
    if len(post_lines) <= 1:
        return 0.0
    residual = sum(_parse_ollama_size_mib(row) for row in post_lines[1:])
    return float(residual)


def query_nvidia_smi_snapshot(
    mock_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Query GPU memory used (MiB) and active python GPU compute processes via nvidia-smi."""
    if mock_snapshot is not None:
        return {
            "gpu_total_used_mib": float(mock_snapshot.get("gpu_total_used_mib", 0.0)),
            "python_gpu_procs": int(mock_snapshot.get("python_gpu_procs", 0)),
        }

    gpu_total_used_mib = 0.0
    python_gpu_procs = 0

    try:
        mem_res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if mem_res.returncode == 0:
            vals = []
            for ln in mem_res.stdout.splitlines():
                s = ln.strip()
                if s:
                    try:
                        vals.append(float(s))
                    except ValueError:
                        pass
            if vals:
                gpu_total_used_mib = max(vals)
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        pass

    try:
        proc_res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc_res.returncode == 0:
            for ln in proc_res.stdout.splitlines():
                s = ln.strip().lower()
                if not s:
                    continue
                if "python" in s:
                    python_gpu_procs += 1
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        pass

    return {
        "gpu_total_used_mib": float(gpu_total_used_mib),
        "python_gpu_procs": int(python_gpu_procs),
    }


def wait_for_gpu_settle(
    max_wait_s: float = 3.0,
    poll_interval_s: float = 0.5,
    settle_delay_s: float = 0.5,
    mock_snapshots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Poll nvidia-smi until python_gpu_procs == 0, then wait settle_delay_s for WDDM release."""
    if mock_snapshots is not None:
        if not mock_snapshots:
            return {"gpu_total_used_mib": 0.0, "python_gpu_procs": 0}
        last_snap = query_nvidia_smi_snapshot(mock_snapshots[0])
        for idx, raw_snap in enumerate(mock_snapshots):
            last_snap = query_nvidia_smi_snapshot(raw_snap)
            if int(last_snap["python_gpu_procs"]) == 0:
                if idx + 1 < len(mock_snapshots):
                    last_snap = query_nvidia_smi_snapshot(mock_snapshots[idx + 1])
                return last_snap
        return last_snap

    deadline = time.monotonic() + max(0.0, float(max_wait_s))
    snap = query_nvidia_smi_snapshot()
    while int(snap["python_gpu_procs"]) > 0 and time.monotonic() < deadline:
        if poll_interval_s > 0.0:
            time.sleep(poll_interval_s)
        snap = query_nvidia_smi_snapshot()
    if int(snap["python_gpu_procs"]) == 0 and settle_delay_s > 0.0:
        time.sleep(settle_delay_s)
        snap = query_nvidia_smi_snapshot()
    return snap


def wilson_ci_95(passed: int, total: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    n = int(total)
    k = int(passed)
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(k, n))
    z = 1.959963984540054
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (float(lo), float(hi))


def mcnemar_exact_two_sided_p(b: int, c: int) -> float:
    """Compute exact two-sided McNemar p-value via binomial(n=b+c, p=0.5) using math.comb."""
    b_i = int(b)
    c_i = int(c)
    if b_i < 0 or c_i < 0:
        raise ValueError(f"Discordant counts must be >= 0, got b={b_i}, c={c_i}")
    n = b_i + c_i
    if n == 0:
        return 1.0
    k = min(b_i, c_i)
    # Sum_{i=0..k} C(n, i) * 2^(-n), doubled for two-sided exact test
    # Use log-space for large n to avoid float overflow
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        return float(min(1.0, 2.0 * tail))
    log_denom = n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        for i in range(k + 1)
    ]
    max_lt = max(log_terms)
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error adjustment."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_val) in enumerate(ordered):
        p_clamped = max(0.0, min(1.0, float(p_val)))
        scaled = min(1.0, p_clamped * (m - idx))
        running_max = max(running_max, scaled)
        adjusted[name] = float(running_max)
    return adjusted
