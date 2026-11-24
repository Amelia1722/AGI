"""NEURO-AIF Personal AGI CLI (`scripts/clio.py`).

A fast, Claude-Code / Codex-style single-terminal Personal AGI interface uniting:
- Multi-Brain `ProposerRouter` (Local Ollama `qwen3.5:4b/9b` + Vision `qwen3-vl` + Official CLIs `gemini`/`codex`/`agy`)
- Fast Web Search + Step 5B Provenance & Contradiction Falsification (`/search`)
- Step 6B OS-Isolated Python Sandbox (`/run`) & Real OR-Tools/Z3 Optimization
- Step 6C Visual Slide WCAG/RGB Falsifier (`/slide`) & Automated Playtest Game Studio (`/game`)
- Step 6A Dual Preference Memory (`p_user x p_trend`) for Design & UX/Game-Feel (`/pref`, `/ab`, `/trend`, `/sleep`)

Usage:
  Interactive REPL:  python -B -X utf8 scripts/clio.py
  One-shot mode:     python -B -X utf8 scripts/clio.py -p "/status"
  Offline safe mode: python -B -X utf8 scripts/clio.py --offline -p "/game dungeon"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from app.personal_agi_orchestrator import PersonalAGIOrchestrator


def _render_status(console: Console, orch: PersonalAGIOrchestrator) -> None:
    backends = orch.router.discover_backends()
    tbl = Table(title="NEURO-AIF Personal AGI — Multi-Brain Backends")
    tbl.add_column("Backend", style="cyan")
    tbl.add_column("Available")
    tbl.add_column("Enabled")
    tbl.add_column("Binary / Endpoint")
    tbl.add_column("Notes")
    for name, st in backends.items():
        av = "[green]YES[/green]" if st.available else "[dim]NO[/dim]"
        en = "[green]ON[/green]" if st.enabled else "[yellow]OFF[/yellow]"
        tbl.add_row(name, av, en, st.binary_or_url[:48], st.note[:56])
    console.print(tbl)

    d_prof = orch.memory.get_blended_profile("design")
    u_prof = orch.memory.get_blended_profile("ux")
    from app.game_studio_engine import find_godot_binary

    gd_bin = find_godot_binary() or "not_found"
    cat_total, cat_cohorts = orch.catalog_10k.count_by_cohort()
    console.print(
        Panel(
            f"[bold]Active Backend:[/bold] `{orch.router.preferred_backend}` | "
            f"[bold]Trend Blend α:[/bold] `{orch.memory.trend_alpha:.2f}` | "
            f"[bold]Godot Engine:[/bold] `{gd_bin}`\n"
            f"[bold]Design Taste:[/bold] `{d_prof}` (H={orch.memory.design_filter.entropy():.2f} bits)\n"
            f"[bold]UX / Game-Feel:[/bold] `{u_prof}` (H={orch.memory.ux_filter.entropy():.2f} bits)\n"
            f"[bold]Steam 10K Catalog:[/bold] `{cat_total:,}` games `{cat_cohorts}`\n"
            f"[bold]Knowledge DB (FTS5):[/bold] `{orch.kb_corpus.count_records()}` records | "
            f"[bold]Genre Law Cards:[/bold] `{len(orch.law_db.list_cards())}` genres | "
            f"[bold]Skill Bank:[/bold] `{len(orch.memory.skill_rag.skills)}` verified skills",
            title="Personal Memory, Steam 10K Catalog, Knowledge DB & Game Engine State",
            border_style="blue",
        )
    )


def _handle_slash(console: Console, orch: PersonalAGIOrchestrator, line: str) -> bool:
    """Process a slash command; returns False iff user requested exit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q"):
        rep = orch.sleep_and_persist()
        console.print(f"[green]MTCA 睡眠統合 & チェックポイント保存完了[/green] (`{rep['checkpoint_path']}`)")
        return False

    if cmd == "/help":
        console.print(
            Panel(
                "/status                     — バックエンド・知識DB・Godot 検出・選好状態を表示\n"
                "/backend <auto|ollama|ollama9b|codex|agy|claude|offline>\n"
                "/backend enable|disable <name> — 各公式 CLI の有効/無効切替\n"
                "/harvest-10k [N=10000]      — Steam 10,000件（累計×新規デュアルコホート）収集＋バイアス補正法則DB構築\n"
                "/catalog <genre|query>      — Steam 10K DB から「バランス・累計・新規急上昇」3視点を < 10ms 比較\n"
                "/harvest <topic>            — 単一トピックを Steam/News/YouTube/HN から収集\n"
                "/harvest-all [genres|all]   — 10ジャンル一括大量収集＋「面白さ・UI/UX 法則DB」自動構築\n"
                "/laws [genre]               — ジャンル別「面白さ・UI/UX・回避アンチパターン」法則カードを表示\n"
                "/kb <query>                 — 蓄積したローカル知識 DB を < 5ms で即時検索\n"
                "/search <query>             — 最新ライブ検索（Google News + Steam + HN + 知識DB）＋矛盾反証\n"
                "/run <python_code>          — OS 隔離サンドボックスで Python を安全実行\n"
                "/game <concept>             — 知識DB接地＋Godot 4.6 プロジェクト＆60fps HTML5 生成＋3層反証\n"
                "/polish [要望]              — VLM視覚批評(`qwen3-vl`)＋ワンクリック自動改善（色・視認性・HUD・手触り）\n"
                "/open [godot|html|compare]  — 生成ゲームを Godot 4.6 / ブラウザ / Before-After比較画像で即時起動\n"
                "/slide <topic>              — 視覚/WCAG 反証済みスライド SVG 生成\n"
                "/pref                       — 学習済みデザイン・操作性プロファイルを表示\n"
                "/ab [a|b]                   — EFE 最小質問（A/B 2択）で好み・操作性を高速更新\n"
                "/trend <0.0..1.0>           — 個人趣向(0.0) ↔ 世間トレンド(1.0) の配合比 α 設定\n"
                "/sleep                      — D3 睡眠圧縮＋ゼロ pickle チェックポイント保存\n"
                "/trace                      — 直前ターンの因果・反証監査トレースを表示\n"
                "/exit                       — 睡眠保存して終了",
                title="CLIO Personal AGI CLI Commands (Milestone 2)",
                border_style="cyan",
            )
        )
        return True

    if cmd == "/harvest-10k":
        try:
            target_n = int(arg) if arg else 10000
        except ValueError:
            target_n = 10000
        reply = orch.run_steam_10k_harvest(target_total=target_n, enrich_reviews=True)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/catalog":
        reply = orch.query_steam_catalog(arg or "roguelike")
        console.print(Markdown(reply.text))
        return True

    if cmd == "/harvest":
        topic = arg or "roguelike indie game 2026"
        reply = orch.run_knowledge_harvest(topic)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/harvest-all":
        reply = orch.run_multi_genre_harvest(arg or "all")
        console.print(Markdown(reply.text))
        return True

    if cmd == "/laws":
        reply = orch.query_genre_laws(arg)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/kb":
        if not arg:
            console.print("[yellow]Usage: /kb <query>[/yellow]")
            return True
        reply = orch.query_knowledge_corpus(arg)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/open":
        import os
        import subprocess
        from app.game_studio_engine import find_godot_binary

        target = (arg or "godot").lower()
        if target == "godot" and orch.last_godot_dir:
            gbin = find_godot_binary()
            if gbin:
                subprocess.Popen([gbin, "--path", orch.last_godot_dir])
                console.print(f"[green]Godot 4.6 でゲームを起動しました:[/green] `{orch.last_godot_dir}`")
                return True
            console.print("[yellow]Godot バイナリが見つかりません。`/open html` を試してください。[/yellow]")
            return True
        if target == "compare":
            path_to_open = orch.last_compare_png
        else:
            path_to_open = orch.last_html_path if target == "html" else (orch.last_artifact_path or orch.last_html_path)
        if path_to_open and Path(path_to_open).exists():
            os.startfile(path_to_open)  # type: ignore[attr-defined]
            console.print(f"[green]既定アプリで開きました:[/green] `{path_to_open}`")
        else:
            console.print("[yellow]まだ開ける成果物がありません。先に `/game` または `/polish` を実行してください。[/yellow]")
        return True

    if cmd == "/polish":
        reply = orch.run_visual_polish(arg)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/status":
        _render_status(console, orch)
        return True

    if cmd == "/backend":
        sub = arg.split()
        if not sub:
            console.print(f"Current preferred backend: [cyan]{orch.router.preferred_backend}[/cyan]")
        elif len(sub) == 2 and sub[0] in ("enable", "disable"):
            ok = orch.router.set_backend_enabled(sub[1], sub[0] == "enable")
            console.print(f"Backend `{sub[1]}` -> {'ENABLED' if sub[0]=='enable' else 'DISABLED'} (ok={ok})")
        else:
            orch.router.preferred_backend = sub[0]
            console.print(f"Preferred backend set to [cyan]{orch.router.preferred_backend}[/cyan]")
        return True

    if cmd == "/search":
        if not arg:
            console.print("[yellow]Usage: /search <query>[/yellow]")
            return True
        reply = orch.run_web_search(arg)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/run":
        if not arg:
            console.print("[yellow]Usage: /run <python_code>[/yellow]")
            return True
        reply = orch.run_sandbox_python(arg)
        console.print(Markdown(reply.text))
        return True

    if cmd == "/slide":
        reply = orch.run_slide_studio(arg or "NEURO-AIF Personal AGI Overview")
        console.print(Markdown(reply.text))
        return True

    if cmd == "/game":
        reply = orch.run_game_studio(arg or "Key-Door Flow Dungeon")
        console.print(Markdown(reply.text))
        return True

    if cmd == "/pref":
        console.print(
            Panel(
                f"Design Profile: {orch.memory.get_blended_profile('design')}\n"
                f"UX / Game-Feel: {orch.memory.get_blended_profile('ux')}\n"
                f"Trend Blend α:  {orch.memory.trend_alpha:.2f}\n"
                f"Trend Signals:  {orch.memory.trend_priors}",
                title="Dual Preference Profile (p_user x p_trend)",
                border_style="magenta",
            )
        )
        return True

    if cmd == "/ab":
        if arg.lower() in ("a", "b") and orch.pending_ab is not None:
            q = orch.pending_ab
            orch.memory.record_ab_choice(q, arg.lower())
            orch.pending_ab = None
            console.print(
                f"[green]好みを更新しました[/green] (`{q.domain}.{q.axis_name}` → "
                f"`{q.label_a if arg.lower()=='a' else q.label_b}`) | "
                f"現在: `{orch.memory.get_blended_profile(q.domain)}`"
            )
        else:
            q = orch.memory.propose_most_informative_ab()
            orch.pending_ab = q
            console.print(
                f"🧭 **EFE 最適 A/B 質問** (`{q.domain}.{q.axis_name}`, H={q.entropy_bits:.2f} bits):\n"
                f"  **A**: `{q.label_a}`   vs   **B**: `{q.label_b}`\n"
                f"→ `/ab a` または `/ab b` で回答してください。"
            )
        return True

    if cmd == "/trend":
        try:
            val = float(arg)
            orch.memory.trend_alpha = max(0.0, min(1.0, val))
            console.print(f"Trend blend α updated to [cyan]{orch.memory.trend_alpha:.2f}[/cyan]")
        except ValueError:
            console.print(f"Current trend blend α = {orch.memory.trend_alpha:.2f} (Usage: /trend 0.3)")
        return True

    if cmd == "/sleep":
        rep = orch.sleep_and_persist()
        console.print(Panel(json.dumps(rep, indent=2, ensure_ascii=False), title="MTCA Sleep & Safe Checkpoint", border_style="green"))
        return True

    if cmd == "/trace":
        if orch.last_trace is None:
            console.print("[dim]まだ実行トレースはありません。[/dim]")
        else:
            console.print(Panel(json.dumps(orch.last_trace.__dict__, indent=2, ensure_ascii=False), title="Last Audit Trace"))
        return True

    console.print(f"[yellow]Unknown command: {cmd}[/yellow] (`/help` で一覧表示)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEURO-AIF Personal AGI CLI (`clio`)")
    parser.add_argument("-p", "--prompt", type=str, default=None, help="Run a single prompt or slash command and exit.")
    parser.add_argument("--backend", type=str, default="auto", help="Preferred proposer backend (auto|ollama|ollama9b|codex|gemini|agy|claude|offline).")
    parser.add_argument("--offline", action="store_true", help="Run strictly offline without network or Ollama calls.")
    args = parser.parse_args(argv)

    console = Console()
    orch = PersonalAGIOrchestrator(offline_only=args.offline)
    orch.router.preferred_backend = args.backend

    if args.prompt is not None:
        line = args.prompt.strip()
        if line.startswith("/"):
            _handle_slash(console, orch, line)
        else:
            reply = orch.handle_message(line)
            console.print(Markdown(reply.text))
            console.print(
                f"[dim][{reply.trace.route} | {reply.trace.system_tier} | {reply.trace.backend} | "
                f"verified={reply.trace.verified} | {reply.trace.elapsed_ms:.1f}ms][/dim]"
            )
        return 0

    # Interactive REPL using prompt_toolkit when TTY is available
    console.print(
        Panel(
            "[bold cyan]NEURO-AIF / CLIO Personal AGI Terminal (Milestone 1)[/bold cyan]\n"
            "実行反証・厳密最適化・高速Web矛盾照合・視覚/ゲーム反証・個人×トレンド選好記憶を統合。\n"
            "`/help` でコマンド一覧、`/status` で接続済み頭脳一覧、`/exit` で睡眠保存＆終了。",
            border_style="cyan",
        )
    )
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter

        completer = WordCompleter(
            ["/help", "/status", "/backend", "/harvest-10k", "/catalog", "/harvest", "/harvest-all", "/laws", "/kb", "/search", "/run", "/game", "/open", "/slide", "/pref", "/ab", "/trend", "/sleep", "/trace", "/exit"],
            ignore_case=True,
        )
        session: PromptSession[str] | None = PromptSession(completer=completer)
    except Exception:
        session = None

    while True:
        try:
            line = session.prompt("\nclio> ") if session is not None else input("\nclio> ")
        except (EOFError, KeyboardInterrupt):
            orch.sleep_and_persist()
            console.print("\n[green]睡眠保存して終了しました。[/green]")
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if not _handle_slash(console, orch, line):
                break
        else:
            reply = orch.handle_message(line)
            console.print(Markdown(reply.text))
            console.print(
                f"[dim][{reply.trace.route} | {reply.trace.system_tier} | {reply.trace.backend} | "
                f"verified={reply.trace.verified} | {reply.trace.elapsed_ms:.1f}ms][/dim]"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
