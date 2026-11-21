"""Local Gemini (free quota) review / evaluation harness for CMN-SR results.

Runs on your machine, not on Colab: the free tier is the Gemini CLI's own quota
(Google account sign-in -> Gemini Code Assist individual, 1000 requests/day), and
the OAuth credential cache lives on your laptop. This script only ever launches
the official ``gemini`` binary in headless mode (``--output-format json``); it
never extracts or reuses the OAuth token itself, which the Gemini CLI terms
forbid.

Workflow
--------
Colab sweeps -> ``summary_for_gemini.md`` downloaded locally -> this script
-> ``*_review.md`` (brush-up critique, rubric scores, next-experiment plan)
-> feed the accepted points back into the next sweep config.

Examples
--------
    python tools/gemini_review.py --input runs/r01/summary_for_gemini.md --mode review
    python tools/gemini_review.py --input runs/r01/summary.json --mode evaluate
    python tools/gemini_review.py --input runs/r01/summary_for_gemini.md --mode plan
    python tools/gemini_review.py --input X.md --mode review --dry-run

Quota safety: a local ledger (``tools/.gemini_quota.json``) counts requests per
day; the script refuses to exceed ``--daily-cap`` (default 900, under the 1000/day
free limit) and ``--max-requests`` per invocation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

LEDGER = Path(__file__).resolve().parent / ".gemini_quota.json"
REPO = Path(__file__).resolve().parent.parent

CONTEXT = """あなたは AGI 研究の査読者兼実験設計者です。対象プロジェクトの前提:

- CMN-SR v11: 神経記号的プログラム合成。ARC-AGI v1 の evaluation split を使用。
- 生成: ローカル Ollama 上の LLM（qwen3.5:9b）が Python プログラム候補を出す。
- 検証: train ペアで実行し、候補をスコアリング・修正。train 全一致のプログラムのみ
  ライブラリに保存。test の正解は候補確定後にのみ読む（情報漏洩を禁止）。
- 評価: test 全一致で 1 タスク成功。目標精度 0.6（現状 0.2 前後）。
- 計算: Colab GPU、shard 並列、タスク単位で再開可能。
- 制約: 推測を断定しない。データに無い数値を創作しない。改善提案は実装可能な粒度で。
"""

MODES = {
    "review": """以下の実験結果を査読してください。出力は日本語、見出しは Markdown。

1. **観測事実**（結果から読み取れることのみ。数値は引用）
2. **失敗の原因仮説**（優先度順に最大5件。各仮説に「支持する観測」と
   「それを反証する観測」を必ず併記）
3. **すぐ試せる改善**（コード変更が小さい順に最大5件。変更対象ファイル・関数名・
   期待される効果・失敗した場合の判断基準を明記）
4. **評価プロトコルの穴**（交差検証・リーク・サンプル数・分散の観点）
5. **やるべきでないこと**（コスト対効果の悪い方向を1〜3件）
""",
    "evaluate": """以下の実験結果をルーブリックで評価してください。日本語で出力。

各観点を 1〜5 点＋根拠（結果中の該当箇所を引用）で採点:
- 再現性（seed・モデル digest・設定の記録）
- 統計的有意性（タスク数・分散・比較可能なベースライン）
- リーク防止（train/test 分離の厳密さ）
- コスト効率（秒/タスク、LLM 呼び出し数、GPU 使用）
- 主張と証拠の一致（過大主張の検出）

最後に「この結果から言ってよい主張」と「まだ言えない主張」を分けて列挙。
""",
    "plan": """以下の実験結果を踏まえ、次に実行する Colab スイープを設計してください。日本語。

- 優先順に 3 案。各案に: 仮説 / 変更するつまみ（--num-tasks, --shards,
  --budget-per-task, --candidates, --corrections, --temperature, モデル変更）/
  予想 GPU 時間 / 成功判定の閾値 / 中止条件
- 3 案の中で「最初にやる 1 案」を明示し、その理由を述べる
- 無料枠（Gemini は評価用、生成はローカル LLM）という制約を守る
""",
}


def resolve_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("GEMINI_BIN")
    if env:
        return env
    local = REPO / ".tools" / "node_modules" / ".bin"
    for name in ("gemini.cmd", "gemini"):
        candidate = local / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which("gemini")
    if not found:
        raise SystemExit(
            "gemini が見つかりません。導入:\n"
            "  npm install --prefix .tools @google/gemini-cli\n"
            "  .tools/node_modules/.bin/gemini   # 初回は Sign in with Google でログイン\n"
            "または GEMINI_BIN でパスを指定してください。"
        )
    return found


def load_ledger() -> dict:
    today = date.today().isoformat()
    if LEDGER.exists():
        try:
            data = json.loads(LEDGER.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    else:
        data = {}
    if data.get("date") != today:
        data = {"date": today, "count": 0, "history": data.get("history", [])[-30:]}
    data.setdefault("count", 0)
    data.setdefault("history", [])
    return data


def save_ledger(data: dict) -> None:
    LEDGER.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")


def build_prompt(mode: str, inputs: list[Path], max_chars: int) -> str:
    chunks = [CONTEXT, MODES[mode]]
    for path in inputs:
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".json":
            try:
                text = json.dumps(json.loads(text), ensure_ascii=False, indent=1)
            except Exception:
                pass
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... (truncated, original {len(text)} chars)"
        chunks.append(f"\n## 入力データ: {path.name}\n```\n{text}\n```")
    return "\n".join(chunks)


def call_gemini(binary: str, prompt: str, model: str | None,
                timeout: float) -> dict:
    command = [binary, "--output-format", "json"]
    if model:
        command += ["-m", model]
    try:
        result = subprocess.run(
            command, input=prompt, capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "response": ""}
    raw = (result.stdout or "").strip()
    payload: dict = {}
    if raw:
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"response": raw}
    if result.returncode != 0:
        payload.setdefault("error", f"exit {result.returncode}")
        payload.setdefault("stderr", (result.stderr or "")[-1500:])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--mode", choices=sorted(MODES), default="review")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--model", default=None, help="gemini -m に渡すモデル名")
    parser.add_argument("--max-chars", type=int, default=24000,
                        help="入力 1 ファイルあたりの最大文字数")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--daily-cap", type=int, default=900)
    parser.add_argument("--max-requests", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    missing = [p for p in args.input if not p.exists()]
    if missing:
        raise SystemExit(f"入力が見つかりません: {missing}")
    prompt = build_prompt(args.mode, args.input, args.max_chars)
    out = args.out or args.input[0].with_name(
        f"{args.input[0].stem}_{args.mode}.md"
    )

    if args.dry_run:
        print(f"[dry-run] mode={args.mode} prompt_chars={len(prompt)} out={out}")
        print(prompt[:1200] + "\n...[truncated]")
        return

    ledger = load_ledger()
    if ledger["count"] >= args.daily_cap:
        raise SystemExit(
            f"本日の利用が上限に達しています ({ledger['count']}/{args.daily_cap})。"
            "無料枠は 1000 リクエスト/日です。明日以降に実行してください。"
        )

    binary = resolve_binary(os.environ.get("GEMINI_BIN"))
    payload = call_gemini(binary, prompt, args.model, args.timeout)
    ledger["count"] += 1
    ledger["history"].append({"mode": args.mode, "inputs": [p.name for p in args.input],
                              "error": payload.get("error")})
    save_ledger(ledger)

    if payload.get("error"):
        print(f"error: {payload['error']}\n{payload.get('stderr', '')}", file=sys.stderr)
        print(f"quota used today: {ledger['count']}/{args.daily_cap}", file=sys.stderr)
        raise SystemExit(1)

    header = [
        f"# Gemini {args.mode} ({date.today().isoformat()})",
        "",
        f"- inputs: {', '.join(p.name for p in args.input)}",
        f"- model: {args.model or 'CLI default'}",
        f"- stats: {json.dumps(payload.get('stats', {}), ensure_ascii=False)[:500]}",
        f"- quota used today: {ledger['count']}/{args.daily_cap}",
        "",
        "---",
        "",
    ]
    out.write_text("\n".join(header) + payload.get("response", ""), encoding="utf-8")
    print(f"wrote {out}")
    print(f"quota used today: {ledger['count']}/{args.daily_cap}")


if __name__ == "__main__":
    main()
