"""Read-only quota and M2 progress summary with optional local verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "sandbox_outputs/m2_v13_pure"
JST = timezone(timedelta(hours=9))


def quota_lines(response: str) -> list[str]:
    lines: list[str] = []
    for row in response.splitlines():
        group, window, percent, reset = row.split("\t")
        if window != "Weekly Limit Remaining":
            continue
        stamp = datetime.fromisoformat(reset).astimezone(JST) if reset else None
        refresh = f" reset={stamp:%Y-%m-%d %H:%M JST}" if stamp else ""
        warning = " LOW" if float(percent.removesuffix("%")) <= 30 else ""
        lines.append(f"{group} weekly={percent}{warning}{refresh}")
    if not lines:
        raise ValueError("no weekly quota returned")
    return lines


def progress() -> str:
    state = json.loads((RUN / "evolver_v13_ckpt.json").read_text(encoding="utf-8"))
    for path, key in ((ROOT / "m2_hyper_rsi/m2_pure_host.py", "host_sha256_locked"),
                      (RUN / "m_best_v13.py", "best_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != state[key]:
            raise ValueError(f"hash mismatch: {path.name}")
    history = state["history"]
    if [h["step"] for h in history] != list(range(1, state["next_step"])):
        raise ValueError("non-contiguous history")
    best = next((h["step"] for h in reversed(history) if h["promoted"]), "baseline")
    rejected = [h["step"] for h in history if not h["isolation_verified"]]
    tags = state["best_metrics"]["strategy_tag_counts"]
    gate = RUN / "stage1_dev_gate_report.json"
    return (f"M2-v13 attempts={len(history)}/{state['max_steps']} best={best} "
            f"train={state['best_metrics']['hidden_exact_acc']}% "
            f"baseline={state['m0_metrics']['hidden_exact_acc']}% "
            f"dev_report={'present' if gate.exists() else 'absent'}\n"
            f"G-M2-1 rejected_steps={rejected} train_tags={tags}")


def verify(paths: list[str]) -> int:
    failure = 0
    for label, args in (
        ("pytest", ["-m", "pytest", "-q", "--tb=short", *paths]),
        ("invariants", [".agents/skills/neuro-rsi-audit/scripts/verify_invariants.py"]),
    ):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT,
                                capture_output=True, encoding="utf-8", errors="replace")
        lines = result.stdout.splitlines()
        print(f"{label} exit={result.returncode}", flush=True)
        if result.returncode:
            failure = failure or result.returncode
            print("\n".join(lines[-40:]))
        else:
            print("\n".join(lines[-1:]))
        if result.stderr:
            print(result.stderr[-1500:], file=sys.stderr)
    return failure


def resume_dev() -> int:
    """Launch only Stage 1, without displacing another GPU workload."""
    runner = [sys.executable, "-B", "-X", "utf8", "-m", "m2_hyper_rsi.run_m2_v13_pure", "--mode"]
    if (RUN / "stage1_dev_gate_report.json").exists():
        print("Dev report exists; no rerun")
        return 0
    subprocess.run([*runner, "preflight"], cwd=ROOT, check=True)
    memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        encoding="utf-8", timeout=10,
    )
    free = int(memory.strip())
    previous_peak = int(json.loads((RUN / "evolver_v13_ckpt.json").read_text(encoding="utf-8"))["peak_vram_mib"])
    if free < previous_peak:
        print(f"Dev deferred: free={free} MiB, conservative threshold={previous_peak} MiB")
        return 3
    models = subprocess.check_output(["ollama", "ps"], encoding="utf-8", timeout=10)
    if len(models.strip().splitlines()) != 1 or "NAME" not in models:
        print("Dev deferred: Ollama is busy or its status is unknown")
        return 3
    lock = RUN / "dev_gate.running"
    with lock.open("x", encoding="utf-8") as handle:
        try:
            return subprocess.run([*runner, "dev_gate"], cwd=ROOT).returncode
        finally:
            handle.close()
            lock.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quota", action="store_true", help="query agy usage without a model turn")
    parser.add_argument("--verify", action="store_true", help="run pytest and asset checks")
    parser.add_argument("--resume-dev", action="store_true", help="run Stage 1 Dev only if GPU is free")
    parser.add_argument("paths", nargs="*", help="pytest paths for --verify")
    args = parser.parse_args()
    if args.paths and not args.verify:
        parser.error("paths require --verify")
    code = 0
    if args.quota:
        try:
            raw = subprocess.check_output(["agy.exe", "usage", "--json"], cwd=ROOT,
                                          encoding="utf-8", timeout=30)
            print(*quota_lines(json.loads(raw)["response"]), sep="\n")
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            print(f"quota unavailable: {exc}", file=sys.stderr)
            code = 2
    try:
        print(progress(), flush=True)
    except (OSError, ValueError, KeyError) as exc:
        print(f"progress unavailable: {exc}", file=sys.stderr)
        code = 2
    if args.verify:
        code = verify(args.paths or ["tests/test_smoke.py", "tests/test_m2_v13_pure.py",
                                     "tests/test_m2_v13_resume.py"]) or code
    if args.resume_dev and not code:
        return resume_dev()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
