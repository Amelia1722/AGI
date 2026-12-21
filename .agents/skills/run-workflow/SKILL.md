---
name: run-workflow
description: 差分汚染防止チェックから architect（条件付き省略可）→ implementer（最大2回）→ .ai/verify.ps1 → auditor（差分＋最小参照監査）までを直列実行する Neuro 専用開発ワークフロー。
---

# `/run-workflow` — 直列開発ワークフロー

## 1. 状態管理制約
- 中間ファイル（ログ、一時 JSON、メモ、計画ファイル等）や永続カウンタファイルは一切作成しない。
- 変更対象ファイル一覧、`architect` 出力、実行回数（`implementer_runs` / `reject_count`）はすべて本ワークフロー実行中の会話状態のみで管理する。

## 2. 冒頭チェック（差分汚染防止・必須）
1. 実行開始時に `git status --short` を実行する。
2. 今回のタスクと無関係な未コミット差分が存在する場合は、**そのまま続行せず即停止して人間へ確認を求める**。
3. 人間から続行承認を得た場合のみ次へ進み、後続の `auditor` 監査対象を `git diff -- <今回変更したファイル>` に厳密限定する。

## 3. 直列実行手順

### Step 1: 設計（`architect` — 条件付きスキップ可）
- **スキップ許可条件（以下すべてを満たす場合のみ Step 1 を省略して Step 2 へ進む）**:
  1. 変更対象ファイルが 1〜2 ファイルで明示済み
  2. 変更規模が概ね 10 行以内かつ設計判断・仕様変更・新アルゴリズム策定を含まない
  3. `auditor` が参照すべき関連ファイル（最大 3 ファイル、不要なら 0 ファイル）が自明
- **上記を満たさない場合（原則）**: `architect` を起動する：
  - `invoke_subagent(TypeName="architect", Model="Gemini Neon (High)", Role="Architecture Planner", Prompt=...)`
  - 使用モデル: `gemini-4-neon-high`（`effort: high`）
- **無加工パススルー**: 親スレッドは `architect` の出力を一切要約・再解釈・改変せず、そのまま保持して Step 2 および Step 4 へ渡す。

### Step 2: 実装（`implementer` 起動上限: 合計最大 2 回）
- `implementer` を起動し、`architect` の出力全文（スキップ時は確定済み修正内容・対象ファイル）を無加工で渡す：
  - `invoke_subagent(TypeName="implementer", Model="Gemini Neon (Medium)", Role="Scoped Implementer", Prompt=...)`
  - 使用モデル: `gemini-4-neon-medium`（`effort: medium`）
- 本ワークフロー内での `implementer` 起動回数は初回＋差し戻し再実行の **最大 2 回まで** とする。

### Step 3: 決定論的スモークテスト
- 変更モジュールに対応する軽量テストがある場合は `-TestPath` で優先実行し、該当なし時のみデフォルトを実行する：
  ```powershell
  powershell -ExecutionPolicy Bypass -File .ai/verify.ps1 [-TestPath tests/<target_test>.py]
  ```
- 失敗した場合：
  - `implementer` 起動回数が 2 回未満なら、失敗出力（末尾 40 行）を無加工で添付して Step 2 へ戻す。
  - すでに 2 回に達している場合は **自動停止し、`git diff --stat -- <今回変更したファイル>` と失敗出力のみ提示して人間へ判断を戻す**。

### Step 4: 差分＋最小参照監査（`auditor`）
- `auditor` を起動し、以下を無加工で渡す：
  - `invoke_subagent(TypeName="auditor", Model="Gemini Neon (High)", Role="Diff Auditor", Prompt=...)`
  - 使用モデル: `gemini-4-neon-high`（`effort: high`）
  - 渡す内容：①今回変更したファイル一覧（`git diff -- <今回変更したファイル>` の対象）、②`architect` の出力全文（スキップ時は修正仕様と最大 3 ファイルの参照許可リスト）。

## 4. 差し戻し制御（上限: 最大 1 回）
- `auditor` が `APPROVED` を返した場合: 変更ファイル一覧とテスト・監査結果（PASS / APPROVED）を簡潔に報告して終了する。
- `auditor` が `REJECTED` を返した場合:
  - 差し戻し回数が 0 回、かつ `implementer` 起動回数が 2 回未満の場合のみ、`auditor` の指摘箇条書きを無加工で `implementer` へ渡して Step 2 → Step 3 → Step 4 を 1 回だけ再実行する。
  - **差し戻し上限（最大 1 回）到達時**（2 回目の `auditor` も `REJECTED`、または `implementer` 起動上限 2 回到達時）は **自動停止し、`git diff --stat -- <今回変更したファイル>` と `auditor` の指摘全文のみ提示して人間へ判断を戻す**。
