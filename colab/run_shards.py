"""Run one experiment script as N parallel shards, then merge the rows.

Local use is identical to Colab use:

  python colab/run_shards.py --script loo_arc_training.py --shards 8
  python colab/run_shards.py --script loo_arc_training.py --limit 0 --shards 12 \
      --out runs/loo_all --gemini-eval

Each shard gets ARC_TASK_SHARD=<i>/<n> and writes per-task rows through
arc_shard.emit into <out>/rows/. A shard whose row file already exists is
skipped, so a disconnected Colab session costs only the shards in flight.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, HERE.parent):
    if (_candidate / "arc_shard.py").exists():
        PROJECT = _candidate
        break
else:
    PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

import arc_shard  # noqa: E402  (import after the project root is known)

PROJECT = arc_shard.root()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", default="loo_arc_training.py")
    parser.add_argument("--shards", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument(
        "--limit",
        default="",
        help="ARC_TASK_LIMIT for every shard; 0 or empty means the script's own default",
    )
    parser.add_argument("--out", default="runs/parallel", type=Path)
    parser.add_argument("--timeout", type=float, default=0.0, help="per-shard seconds, 0 = none")
    parser.add_argument("--force", action="store_true", help="rerun shards that already have rows")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args(argv)


def run_shard(
    index: int,
    count: int,
    args: argparse.Namespace,
    rows_dir: Path,
    log_dir: Path,
) -> dict[str, object]:
    tag = f"shard{index}of{count}"
    log_path = log_dir / f"{tag}.log"
    environment = os.environ.copy()
    environment["ARC_TASK_SHARD"] = f"{index}/{count}"
    environment["ARC_ROW_OUT"] = str(rows_dir)
    environment["ARC_ROOT"] = str(PROJECT)
    if args.limit != "":
        environment["ARC_TASK_LIMIT"] = str(args.limit)
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    script = str(PROJECT / args.script)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [args.python, "-u", script],
            cwd=str(PROJECT),
            env=environment,
            capture_output=True,
            text=True,
            timeout=args.timeout or None,
        )
        exit_code, output = completed.returncode, completed.stdout + completed.stderr
    except subprocess.TimeoutExpired as expired:
        exit_code = -9
        output = (expired.stdout or "") if isinstance(expired.stdout, str) else ""
        output += f"\n[timeout after {args.timeout:.0f}s]"
    elapsed = time.perf_counter() - started
    log_path.write_text(output, encoding="utf-8")
    rows = rows_dir / f"{_row_stem(args.script)}.{tag}.jsonl"
    recorded = sum(1 for _ in rows.open(encoding="utf-8")) if rows.exists() else 0
    return {
        "shard": tag,
        "exit": exit_code,
        "seconds": round(elapsed, 1),
        "rows": recorded,
        "log": str(log_path),
    }


def _row_stem(script: str) -> str:
    return Path(script).stem


def merge(out: Path, script: str) -> dict[str, object]:
    rows_dir = out / "rows"
    stem = _row_stem(script)
    seen: dict[str, dict[str, object]] = {}
    for path in sorted(rows_dir.glob(f"{stem}.*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("task", row.get("id", ""))) or f"{path.name}:{len(seen)}"
            seen[key] = row
    merged = out / f"{stem}.rows.jsonl"
    with merged.open("w", encoding="utf-8") as handle:
        for key in sorted(seen):
            handle.write(json.dumps(seen[key]) + "\n")
    fits = [row for row in seen.values() if row.get("fit")]
    correct = [row for row in fits if row.get("correct")]
    summary = {
        "script": script,
        "tasks": len(seen),
        "full_fit": len(fits),
        "full_fit_correct": len(correct),
        "merged_rows": str(merged),
    }
    return summary


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    out: Path = args.out
    rows_dir, log_dir = out / "rows", out / "logs"
    rows_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = _row_stem(args.script)

    if not args.merge_only:
        pending = []
        for index in range(args.shards):
            exists = (rows_dir / f"{stem}.shard{index}of{args.shards}.jsonl").exists()
            if exists and not args.force:
                print(f"skip shard {index}/{args.shards} (rows already present)")
                continue
            pending.append(index)
        print(f"{len(pending)}/{args.shards} shards to run with {args.script}")
        results = []
        with ThreadPoolExecutor(max_workers=max(1, min(args.shards, len(pending) or 1))) as pool:
            futures = [
                pool.submit(run_shard, index, args.shards, args, rows_dir, log_dir)
                for index in pending
            ]
            for future in futures:
                result = future.result()
                results.append(result)
                print(
                    f"  {result['shard']}: exit={result['exit']} "
                    f"{result['seconds']}s rows={result['rows']}"
                )
        (out / "shards.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    summary = merge(out, args.script)
    summary["host"] = arc_shard.portability_note()
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0 if summary["tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
