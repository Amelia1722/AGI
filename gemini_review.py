"""Free-tier Gemini review of CMN-SR run rows: what to fix next, cheaply.

Input is a merged row file produced by a Colab shard run
(`runs/<name>/<script>.rows.jsonl`). Output is a critique per task plus a
failure-mode tally that names the next DSL operator to build.

Free-tier economy
-----------------
The quota is requests/day (1000 with a Google account), not tokens, so the
default is "many tasks per request": `--top 12 --per-request 4` spends 3 of 1000.
Every request is cached by content, so re-running costs nothing.

  python gemini_review.py --rows runs/loo_all/loo_arc_training.rows.jsonl
  python gemini_review.py --rows ... --dry-run          # 0 quota, prints prompts
  python gemini_review.py --stats                       # today's usage only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import arc_shard
import gemini_llm

FAILURE_MODES = (
    "dsl_cannot_express",
    "shape_mismatch",
    "object_rule_wrong",
    "colour_mapping_wrong",
    "tie_break_ambiguous",
    "requires_search",
    "multiple_rules",
    "data_insufficient",
)

RUBRIC = (
    "You are reviewing failures of a small program-synthesis system on ARC-AGI tasks.\n"
    "For each item you get: the demonstration grids, the taxonomy class, whether the\n"
    "system's fitted rule was exactly correct on the held-out test pair, and its\n"
    "leave-one-demo-out rate.\n"
    "Judge the *task*, not the code: (1) name the transformation in one sentence,\n"
    "(2) identify why a DSL with only region-classifiers and tile-transforms cannot\n"
    f"express it, using exactly one label from {list(FAILURE_MODES)},\n"
    "(3) propose the single smallest operator (name + signature) that would let such a\n"
    "system solve it, (4) rate 0.0-1.0 how much of the ARC training split that operator\n"
    "would unlock, being conservative.\n"
    "Grids are digit-string rows: \"012\" means [0,1,2]."
)


def grid_digest(grid: list[list[int]]) -> list[str]:
    return ["".join(str(int(cell)) for cell in row) for row in grid]


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def select_rows(rows: list[dict[str, Any]], mode: str, top: int) -> list[dict[str, Any]]:
    fitted = [row for row in rows if row.get("fit")]
    failures = [row for row in fitted if not row.get("correct")]
    weak = sorted(
        (row for row in fitted if row.get("correct")),
        key=lambda row: float(row.get("loo", 0.0)),
    )
    if mode == "failures":
        chosen = failures
    elif mode == "weak":
        chosen = weak
    else:  # mixed: breadth of failure first, then lucky successes
        chosen = failures[: max(1, top - max(1, top // 4))] + weak[: max(1, top // 4)]
    return chosen[:top]


def build_items(rows: list[dict[str, Any]], split: str, taxonomy: dict[str, str]) -> list[dict[str, Any]]:
    directory = arc_shard.revision() / split
    items = []
    for row in rows:
        task_id = str(row.get("task", ""))
        path = directory / f"{task_id}.json"
        if not task_id or not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        demos = data.get("train", [])[:3]
        items.append(
            {
                "id": task_id,
                "class": taxonomy.get(task_id, "unclassified"),
                "correct": bool(row.get("correct")),
                "loo": row.get("loo"),
                "k": row.get("k"),
                "demos": [
                    {
                        "input": grid_digest(pair["input"]),
                        "output": grid_digest(pair["output"]),
                    }
                    for pair in demos
                ],
            }
        )
    return items


def taxonomy_map() -> dict[str, str]:
    """Reuse the local taxonomy if it has been computed, else leave blank."""
    for candidate in (
        arc_shard.root() / "structural_taxonomy.json",
        arc_shard.root() / "runs" / "taxonomy" / "taxonomy.json",
    ):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if isinstance(data, dict):
                return {str(key): str(value) for key, value in data.items()}
    return {}


def write_report(out_dir: Path, stem: str, items: list[dict[str, Any]], verdicts: list[dict[str, Any]]) -> Path:
    by_id = {str(item["id"]): item for item in items}
    modes = Counter(str(v.get("failure_mode", "unknown")) for v in verdicts)
    lines = [
        f"# Gemini review: {stem}",
        "",
        f"- items reviewed: {len(verdicts)}",
        f"- requests spent: {len(verdicts)} items batched (see ledger)",
        "",
        "## Failure modes",
        "",
        "| mode | count |",
        "|---|---|",
    ]
    for mode, count in modes.most_common():
        lines.append(f"| {mode} | {count} |")
    lines += ["", "## Per task", "", "| task | class | score | mode | rule | proposed operator | fix |", "|---|---|---|---|---|---|---|"]
    for verdict in verdicts:
        task = str(verdict.get("id", ""))
        item = by_id.get(task, {})
        lines.append(
            "| {task} | {cls} | {score} | {mode} | {rule} | {op} | {fix} |".format(
                task=task,
                cls=item.get("class", ""),
                score=verdict.get("score", ""),
                mode=verdict.get("failure_mode", ""),
                rule=str(verdict.get("rule", "")).replace("|", "/")[:90],
                op=str(verdict.get("proposed_operator", "")).replace("|", "/")[:60],
                fix=str(verdict.get("fix", "")).replace("|", "/")[:90],
            )
        )
    path = out_dir / f"{stem}.review.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def review_digest(generator: gemini_llm.GeminiProgramGenerator, digest: Path, out_dir: Path) -> Path:
    """One request over a whole sweep digest (e.g. suite_runner's summary_for_gemini.md)."""
    text = digest.read_text(encoding="utf-8")[:24000]
    prompt = (
        "Below is a digest of an ARC-AGI program-synthesis sweep. Budget is tight, so answer as a\n"
        "prioritised action list, not prose. Return JSON "
        '{"verdict":"...","ranking":[{"change":"...","expected_gain":"high|medium|low",'
        '"why":"...","cost":"cheap|medium|expensive"}],"stop_doing":["..."]}'
        "\nBase every claim on the numbers in the digest; name the knob (candidates, corrections,\n"
        "temperature, per-task budget, model, DSL operator) that each change touches.\n\n"
        f"Digest:\n{text}"
    )
    content = generator.ask(prompt, deadline=time.perf_counter() + 600)
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict = gemini_llm._json_object(content)
    path = out_dir / f"{digest.stem}.review.json"
    path.write_text(
        json.dumps({"digest": str(digest), "verdict": verdict, "raw": None if verdict else content},
                   indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=None, help="merged *.rows.jsonl from a shard run")
    parser.add_argument("--digest", type=Path, default=None, help="suite_runner summary_for_gemini.md")
    parser.add_argument("--split", default="training", choices=("training", "evaluation"))
    parser.add_argument("--select", default="mixed", choices=("mixed", "failures", "weak"))
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--per-request", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("reviews"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--dry-run", action="store_true", help="build prompts, spend no quota")
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args(argv)

    generator = gemini_llm.GeminiProgramGenerator(model=args.model)
    if args.stats:
        print(json.dumps(generator.ledger._read(), indent=1, ensure_ascii=False)[:3000])
        return 0
    if args.rows is None and args.digest is None:
        parser.error("--rows or --digest is required unless --stats is used")
    if args.digest is not None:
        if not args.digest.exists():
            parser.error(f"{args.digest} not found")
        print(f"digest review: 1 request (used today {generator.ledger.used()}/{generator.ledger.cap})")
        if args.dry_run:
            print("dry run: no quota spent")
            return 0
        generator.prepare()
        path = review_digest(generator, args.digest, args.out)
        print(f"review: {path}")
        print(f"requests used today: {generator.ledger.used()}/{generator.ledger.cap}")
        for error in generator.errors[:5]:
            print(f"error: {error}", file=sys.stderr)
        return 0 if path.exists() else 1
    if not args.rows.exists():
        parser.error(f"{args.rows} not found; run a Colab shard run first")

    rows = load_rows(args.rows)
    chosen = select_rows(rows, args.select, args.top)
    items = build_items(chosen, args.split, taxonomy_map())
    if not items:
        print("no items selected (missing task files?)", file=sys.stderr)
        return 1
    requests = -(-len(items) // args.per_request)
    print(
        f"{len(items)} tasks -> {requests} Gemini requests "
        f"(budget cap {generator.ledger.cap}, used today {generator.ledger.used()})"
    )
    if args.dry_run:
        for item in items[:2]:
            print(json.dumps(item, ensure_ascii=False)[:600])
        print("dry run: no quota spent")
        return 0

    generator.prepare()
    started = time.perf_counter()
    verdicts = generator.batch_evaluate(
        items,
        rubric=RUBRIC,
        per_request=args.per_request,
        deadline=started + 900,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.rows.stem.replace(".rows", "")
    (args.out / f"{stem}.verdicts.json").write_text(
        json.dumps({"items": items, "verdicts": verdicts}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    report = write_report(args.out, stem, items, verdicts)
    print(f"verdicts: {len(verdicts)}  report: {report}")
    print(f"requests used today: {generator.ledger.used()}/{generator.ledger.cap}")
    for error in generator.errors[:5]:
        print(f"error: {error}", file=sys.stderr)
    return 0 if verdicts else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
