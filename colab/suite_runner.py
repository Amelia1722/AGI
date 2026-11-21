"""Sharded, resumable large-scale runner for CMN-SR v11 (Colab / Linux).

Why this exists: ``cmn_sr_v11.py`` is a single-process, single-cohort (10 task)
benchmark with one global 600 s budget. Big sweeps need many tasks, long budgets,
parallel workers, crash-safe checkpoints and a merged digest that a reviewer
(Gemini, free quota) can read.

It reuses v11 internals unchanged:

* ``LLMProgramGenerator``   - Ollama client
* ``NeSTRSolver.solve``     - candidate generation / correction / verification
* ``ProgramLibrary``        - verified-program library shared per shard
* ``v10_seed_programs``     - deterministic seeds from training pairs

Scale-up levers are module constants in v11, patched per run (and recorded):
``CANDIDATES_PER_TASK``, ``MAX_CORRECTIONS``, ``TEMPERATURE``.

Usage on Colab::

    python suite_runner.py --num-tasks 40 --shards 2 --budget-per-task 240 \\
        --out /content/drive/MyDrive/agi/cmn_sr_runs/r01

Resume is automatic: finished tasks are skipped unless ``--force``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DEFAULT_CACHE = ".arc_agi_cache"


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), "utf-8")
    os.replace(tmp, path)


def _task_path(out_dir: Path, task_id: str) -> Path:
    return out_dir / "tasks" / f"{task_id}.json"


def _is_done(out_dir: Path, task_id: str) -> bool:
    path = _task_path(out_dir, task_id)
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return record.get("status") == "scored"


# --------------------------------------------------------------------- worker


def run_shard(payload: dict) -> dict:
    """Execute one shard in its own process. Must stay importable by pickling."""
    work_dir = str(payload["work_dir"])
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    import numpy as np

    import cmn_sr_v11 as v11

    v11.CANDIDATES_PER_TASK = int(payload["candidates"])
    v11.MAX_CORRECTIONS = int(payload["corrections"])
    if payload.get("temperature") is not None:
        v11.TEMPERATURE = float(payload["temperature"])

    out_dir = Path(payload["out_dir"])
    context = int(payload["context"])
    generator = v11.LLMProgramGenerator(
        payload["model"], payload["base_url"], context
    )
    generator.prepare()
    library = v11.ProgramLibrary()
    solver = v11.NeSTRSolver(generator, library, device=payload["device"])

    import cmn_sr_v9 as v9

    tasks = v9.load_arc_tasks(Path(payload["cache"]), int(payload["num_tasks"]),
                              payload["split"])
    budget = float(payload["budget_per_task"])
    force = bool(payload["force"])
    done, failed = [], []

    for index in payload["indices"]:
        task = tasks[index]
        task_id = task.get("id", "") or f"index{index}"
        if not force and _is_done(out_dir, task_id):
            done.append(task_id)
            print(json.dumps({"shard": payload["shard"], "phase": "skip",
                              "task_id": task_id}), flush=True)
            continue
        deadline = time.perf_counter() + budget
        started = time.perf_counter()
        try:
            examples = [
                (v11.as_grid(pair["input"]), v11.as_grid(pair["output"]))
                for pair in task["train"]
            ]
            test_inputs = [v11.as_grid(pair["input"]) for pair in task["test"]]
            seeds = v11.v10_seed_programs(examples)
            best, details = solver.solve(
                task_id, examples, test_inputs, deadline, seeds,
                lambda event: print(json.dumps({"shard": payload["shard"], **event}),
                                    flush=True),
            )
            # Held-out expected grids are read only after candidates are locked.
            expected = [v11.as_grid(pair["output"]) for pair in task["test"]]
            outcomes = [
                prediction is not None and bool(np.array_equal(prediction, target))
                for prediction, target in zip(best.verification.test_predictions,
                                              expected)
            ]
            details.update(
                task_id=task_id,
                success=len(outcomes) == len(expected) and all(outcomes),
                status="scored",
                test_correct=outcomes,
                predictions=[None if p is None else p.tolist()
                             for p in best.verification.test_predictions],
                library_size_after_task=len(library.entries),
                seconds=round(time.perf_counter() - started, 2),
                shard=payload["shard"],
            )
            _atomic_json(_task_path(out_dir, task_id), details)
            done.append(task_id)
        except Exception as exc:
            failed.append(task_id)
            _atomic_json(
                _task_path(out_dir, task_id),
                {"task_id": task_id, "status": "error", "shard": payload["shard"],
                 "seconds": round(time.perf_counter() - started, 2),
                 "error": f"{type(exc).__name__}: {exc}",
                 "traceback": traceback.format_exc()[-3000:]},
            )
        print(json.dumps({"shard": payload["shard"], "phase": "task_done",
                          "task_id": task_id,
                          "correct": task_id not in failed}), flush=True)

    return {
        "shard": payload["shard"],
        "done": done,
        "failed": failed,
        "llm_calls": generator.calls,
        "llm_seconds": round(generator.seconds, 2),
        "llm_errors": generator.errors,
        "model_details": generator.model_details,
        "library_size": len(library.entries),
    }


# --------------------------------------------------------------------- digest


def write_digest(out_dir: Path, summary: dict) -> Path:
    """Compact, token-efficient report for the Gemini review round."""
    tasks = summary["tasks"]
    lines = [
        f"# CMN-SR v11 sweep digest ({summary['run_id']})",
        "",
        f"- tasks attempted: {summary['attempted']} / {summary['num_tasks']}"
        f" (split={summary['split']}, shards={summary['shards']})",
        f"- correct: {summary['correct']}  accuracy(attempted)="
        f"{summary['accuracy_attempted']:.3f}  accuracy(all)={summary['accuracy_all']:.3f}",
        f"- model: {summary['model']} ({summary['model_digest']})",
        f"- candidates/task: {summary['candidates']}  corrections/candidate: "
        f"{summary['corrections']}  temperature: {summary['temperature']}",
        f"- per-task budget: {summary['budget_per_task']}s  wall: {summary['wall_seconds']}s",
        f"- gpu: {summary['gpu']}",
        "",
        "## Per task",
        "| task | ok | score | cand | gen_ok | library | sec | error |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task in tasks:
        lines.append(
            "| {task_id} | {ok} | {score}/{max_score} | {cand} | {gen} | {lib} | "
            "{sec} | {err} |".format(
                task_id=task.get("task_id"),
                ok="Y" if task.get("success") else ("E" if task.get("status") == "error" else "n"),
                score=task.get("score", 0),
                max_score=task.get("max_score", 0),
                cand=task.get("generated_candidates", 0),
                gen=task.get("generation_target_met"),
                lib=task.get("library_size_after_task", ""),
                sec=task.get("seconds", ""),
                err=(task.get("error") or ""),
            )
        )
    if summary.get("llm_errors"):
        lines += ["", "## LLM errors", "```", *map(str, summary["llm_errors"][-10:]), "```"]
    if summary.get("error_tasks"):
        lines += ["", "## Failed tasks", ", ".join(summary["error_tasks"])]
    path = out_dir / "summary_for_gemini.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def merge(out_dir: Path, meta: dict) -> dict:
    task_files = sorted((out_dir / "tasks").glob("*.json"))
    records = []
    for path in task_files:
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    scored = [r for r in records if r.get("status") == "scored"]
    correct = [r for r in scored if r.get("success")]
    num_tasks = int(meta["num_tasks"])
    summary = {
        **meta,
        "attempted": len(scored),
        "correct": len(correct),
        "accuracy_attempted": round(len(correct) / len(scored), 4) if scored else 0.0,
        "accuracy_all": round(len(correct) / num_tasks, 4) if num_tasks else 0.0,
        "error_tasks": [r["task_id"] for r in records if r.get("status") == "error"],
        "pending_tasks": [t for t in meta.get("task_ids", [])
                          if t not in {r.get("task_id") for r in records}],
        "tasks": sorted(records, key=lambda r: meta.get("task_ids", []).index(r["task_id"])
                        if r.get("task_id") in meta.get("task_ids", []) else 10**6),
        "wall_seconds": meta.get("wall_seconds"),
    }
    _atomic_json(out_dir / "summary.json", summary)
    write_digest(out_dir, summary)
    return summary


# ----------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default=str(Path.cwd()),
                        help="directory holding cmn_sr_v9/v10/v11.py")
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="ARC-AGI cache dir")
    parser.add_argument("--split", default="evaluation", choices=["training", "evaluation"])
    parser.add_argument("--num-tasks", type=int, default=40)
    parser.add_argument("--shards", type=int, default=1,
                        help="parallel worker processes (match OLLAMA_NUM_PARALLEL)")
    parser.add_argument("--budget-per-task", type=float, default=240.0)
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--corrections", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=None,
                        help="override v11.TEMPERATURE (diversity sweeps)")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--force", action="store_true", help="re-run finished tasks")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = parser.parse_args()

    work_dir = str(Path(args.work_dir).resolve())
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    import cmn_sr_v9 as v9

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    if not cache.is_absolute():
        cache = Path(work_dir) / cache

    tasks = v9.load_arc_tasks(cache, args.num_tasks, args.split)
    task_ids = [t.get("id", "") for t in tasks]
    run_id = args.run_id or uuid.uuid4().hex[:12]

    meta = {
        "run_id": run_id,
        "tool": "suite_runner",
        "work_dir": work_dir,
        "split": args.split,
        "num_tasks": args.num_tasks,
        "task_ids": task_ids,
        "shards": args.shards,
        "budget_per_task": args.budget_per_task,
        "candidates": args.candidates,
        "corrections": args.corrections,
        "temperature": args.temperature if args.temperature is not None else 0.7,
        "model": args.model,
        "base_url": args.base_url,
        "context": args.context,
        "device": args.device,
        "arc_revision": v9.ARC_REVISION,
    }
    _atomic_json(out_dir / "manifest.json", meta)

    if args.dry_run:
        print(json.dumps({"plan": meta, "out": str(out_dir),
                          "pending": sum(not _is_done(out_dir, t) for t in task_ids)},
                         indent=2, ensure_ascii=False))
        return

    payloads = []
    for shard in range(args.shards):
        indices = [i for i in range(len(tasks)) if i % args.shards == shard]
        payloads.append({
            **{k: meta[k] for k in ("model", "base_url", "context", "device",
                                    "candidates", "corrections", "temperature",
                                    "split", "num_tasks")},
            "work_dir": work_dir, "cache": str(cache), "out_dir": str(out_dir),
            "indices": indices, "shard": shard,
            "budget_per_task": args.budget_per_task, "force": args.force,
        })

    started = time.perf_counter()
    shard_results = []
    with ProcessPoolExecutor(max_workers=max(1, args.shards)) as pool:
        futures = {pool.submit(run_shard, p): p["shard"] for p in payloads}
        for future in as_completed(futures):
            shard = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"shard": shard, "error": f"{type(exc).__name__}: {exc}"}
            shard_results.append(result)
            print(json.dumps({"phase": "shard_done", **result}, ensure_ascii=False)[:2000],
                  flush=True)

    meta["wall_seconds"] = round(time.perf_counter() - started, 1)
    meta["model_digest"] = (shard_results[0].get("model_details") or {}).get("digest", "")
    meta["gpu"] = os.environ.get("COLAB_GPU", "unknown")
    meta["llm_errors"] = [e for r in shard_results for e in r.get("llm_errors", [])]
    summary = merge(out_dir, meta)
    print(json.dumps({k: summary[k] for k in
                      ("run_id", "attempted", "correct", "accuracy_attempted",
                       "accuracy_all", "wall_seconds", "error_tasks")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
