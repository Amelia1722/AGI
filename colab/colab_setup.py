"""Colab bootstrap for the CMN-SR / ARC-AGI research loop.

Idempotent helpers so a notebook cell can call ``bootstrap(...)`` repeatedly.
Everything heavy (GPU check, Ollama install/serve/pull, project sync) lives here
instead of in notebook cells, so the same code can be reused from a plain
Colab terminal (``python colab_setup.py --model qwen3.5:9b``).

Typical use from a Colab cell::

    %cd /content
    from colab_setup import bootstrap
    cfg = bootstrap()          # mounts Drive, installs Ollama, pulls model
    print(cfg)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_BASE_URL = "http://localhost:11434"
PROJECT_FILES = (
    "cmn_sr_v9.py",
    "cmn_sr_v10.py",
    "cmn_sr_v11.py",
    "suite_runner.py",
    "colab_setup.py",
    # CPU symbolic experiments and their shard/row helpers
    "arc_shard.py",
    "run_shards.py",
    "loo_arc_training.py",
    "loo_arc_replay.py",
    "loo_confirm.py",
    "loo_filter_confirm.py",
    "region_error_analysis.py",
    "primitive_coverage.py",
    "signal_comparison.py",
    "fit_taxonomy.py",
    "structural_taxonomy.py",
    "q1_synthetic_probe.py",
)


# --------------------------------------------------------------------------- env


def gpu_report() -> dict[str, object]:
    """Report GPU / RAM so a run can be matched to a Colab runtime tier."""
    info: dict[str, object] = {"python": sys.version.split()[0]}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        info["nvidia_smi"] = out.stdout.strip() or out.stderr.strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        info["nvidia_smi"] = f"unavailable: {exc}"
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    info["ram_kb"] = int(line.split()[1])
                    break
    except OSError:
        info["ram_kb"] = None
    info["disk_free_gb"] = round(shutil.disk_usage("/content").free / 1e9, 1) \
        if Path("/content").is_dir() else None
    return info


def _torch_report() -> dict[str, object]:
    try:
        import torch
    except Exception as exc:
        return {"error": f"torch unavailable: {exc}"}
    report: dict[str, object] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report.update(
            device=props.name,
            vram_gb=round(props.total_memory / 1e9, 1),
            capability=f"{props.major}.{props.minor}",
        )
    return report


# ------------------------------------------------------------------------- drive


def mount_drive(mount_point: str = "/content/drive") -> Path:
    """Mount Google Drive inside Colab; returns the MyDrive root."""
    root = Path(mount_point) / "MyDrive"
    if root.is_dir():
        return root
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError:
        raise SystemExit("Drive mount is only available inside Colab")
    drive.mount(mount_point)
    return root


# ------------------------------------------------------------------------ ollama


def _http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def install_ollama() -> str:
    """Install the Ollama binary once; returns the resolved path."""
    existing = shutil.which("ollama")
    if existing:
        return existing
    subprocess.run(
        "curl -fsSL https://ollama.com/install.sh | sh",
        shell=True, check=True, capture_output=True, text=True,
    )
    path = shutil.which("ollama") or "/usr/local/bin/ollama"
    if not Path(path).exists():
        raise SystemExit("Ollama installation failed")
    return path


def start_ollama(
    bin_path: str,
    base_url: str = DEFAULT_BASE_URL,
    parallel: int = 2,
    max_loaded: int = 1,
    log_path: Path | str = "/content/ollama.log",
) -> dict[str, object]:
    """Start ``ollama serve`` in the background (idempotent) and wait for ready.

    ``parallel`` should match the number of shard workers in ``suite_runner.py``;
    one loaded model keeps VRAM predictable on the 16 GB Colab tiers.
    """
    if _http_ok(f"{base_url}/api/tags"):
        return {"status": "already_running", "base_url": base_url}
    env = {
        **os.environ,
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_NUM_PARALLEL": str(parallel),
        "OLLAMA_MAX_LOADED_MODELS": str(max_loaded),
        "OLLAMA_KEEP_ALIVE": "30m",
    }
    log = Path(log_path)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.Popen(
            [bin_path, "serve"], env=env, stdout=handle,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    for _ in range(120):
        if _http_ok(f"{base_url}/api/tags"):
            return {"status": "started", "base_url": base_url, "log": str(log)}
        time.sleep(1)
    raise SystemExit(f"Ollama did not become ready; see {log}")


def pull_model(bin_path: str, model: str) -> dict[str, object]:
    """Ensure the model is present locally (no-op when already pulled)."""
    tags = ""
    try:
        with urllib.request.urlopen(f"{DEFAULT_BASE_URL}/api/tags", timeout=10) as r:
            tags = r.read().decode("utf-8")
    except Exception:
        pass
    if f'"name":"{model}"' in tags.replace(" ", ""):
        return {"model": model, "status": "present"}
    result = subprocess.run(
        [bin_path, "pull", model], check=False, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"ollama pull {model} failed:\n{result.stderr[-2000:]}")
    return {"model": model, "status": "pulled"}


# ----------------------------------------------------------------------- project


def sync_project(source: Path, work_dir: Path) -> dict[str, object]:
    """Copy the solver sources from Drive into the fast local disk."""
    work_dir.mkdir(parents=True, exist_ok=True)
    copied, missing = [], []
    for name in PROJECT_FILES:
        src = source / name
        if not src.exists():
            missing.append(name)
            continue
        shutil.copy2(src, work_dir / name)
        copied.append(name)
    arc_cache = source / ".arc_agi_cache"
    if arc_cache.is_dir():
        shutil.copytree(arc_cache, work_dir / ".arc_agi_cache", dirs_exist_ok=True)
    return {"work_dir": str(work_dir), "copied": copied, "missing": missing}


def bootstrap(
    drive_root: Path | str | None = None,
    source_subdir: str = "cmn_sr",
    work_dir: str = "/content/work",
    model: str = DEFAULT_MODEL,
    parallel: int = 2,
    skip_ollama: bool = False,
) -> dict[str, object]:
    """One-call Colab setup. Returns a config dict to print / reuse."""
    config: dict[str, object] = {"env": gpu_report(), "torch": _torch_report()}
    root = Path(drive_root) if drive_root else mount_drive()
    config["drive_root"] = str(root)

    source = root / source_subdir
    config["source_dir"] = str(source)
    if source.is_dir():
        config["sync"] = sync_project(source, Path(work_dir))
    else:
        config["sync"] = {"skipped": f"{source} not found; sources must be present"}

    if not skip_ollama:
        bin_path = install_ollama()
        config["ollama_serve"] = start_ollama(bin_path, parallel=parallel)
        config["ollama_pull"] = pull_model(bin_path, model)
    config["model"] = model
    config["base_url"] = DEFAULT_BASE_URL
    config["results_dir"] = str(root / "cmn_sr_runs")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=None)
    parser.add_argument("--source-subdir", default="cmn_sr")
    parser.add_argument("--work-dir", default="/content/work")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--skip-ollama", action="store_true")
    args = parser.parse_args()
    config = bootstrap(
        drive_root=args.drive_root, source_subdir=args.source_subdir,
        work_dir=args.work_dir, model=args.model,
        parallel=args.parallel, skip_ollama=args.skip_ollama,
    )
    print(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
