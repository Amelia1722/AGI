---
trigger: always_on
description: Neuro リポジトリの 4 層自動ルーティング規約（親スレッドは gemini-helium-low / effort: low で振り分け・調査分離・無加工パススルー・パス強制ルーティングのみを担当）
---

# 4 層自動ルーティング規約（親スレッド専用）

## 1. モデル構成（agy 正式 ID / 思考レベル `effort`）
- **親スレッド（ルーター）**: `model: gemini-helium-low`（表示名: `Gemini Helium (Low)`, `effort: low` / 起動例: `agy --model gemini-helium-low --effort low`）
- **横断調査 (`research`)**: `model: gemini-helium-low`（`invoke_subagent` `TypeName="research"`, `Model="Gemini Helium (Low)"`）
- **設計 (`architect`)**: `model: gemini-4-neon-high`（`invoke_subagent` `TypeName="architect"`, `Model="Gemini Neon (High)"`, `effort: high`）
- **軽微実装（強制パス外）**: `model: gemini-helium-medium`（`invoke_subagent` `TypeName="implementer"`, `Model="Gemini Helium (Medium)"`, `effort: medium`）
- **本実装 (`implementer`)**: `model: gemini-4-neon-medium`（`invoke_subagent` `TypeName="implementer"`, `Model="Gemini Neon (Medium)"`, `effort: medium`）
- **監査 (`auditor`)**: `model: gemini-4-neon-high`（`invoke_subagent` `TypeName="auditor"`, `Model="Gemini Neon (High)"`, `effort: high`）

## 2. 親スレッドの役割限定とコンテキスト汚染防止（厳守）
- 親スレッドの責務は **ユーザー意図の振り分け、変更対象ファイルの特定、コマンド／サブエージェント起動** のみに限定する。
- 以下を親スレッド上で直接実行することを禁止する：
  - ソースコード・設定ファイル・SPEC ファイルの直接編集（`edit_file` / `write_file` による実装作業）
  - 設計判断・アルゴリズム策定・実装手順の独自生成
  - **2 ファイル以上の横断読込・長文ログ確認の直接実行**（親履歴の肥大を防ぐため `research` へ逃がし、結論のみ 5〜10 行で受け取る）
  - 長時間の学習・本番ベンチマーク・全テストスイートの自動実行

## 3. 無加工パススルー原則（厳守）
- `architect` の出力を親スレッドが要約・再解釈・言い換え・省略することを禁止する。
- `implementer` および `auditor` を起動する際は、`architect` の出力全文をそのまま無加工でプロンプトへ引き渡す。

## 4. パス強制ルール（モデルの裁量より優先）
以下のいずれかに該当するファイルを作成・変更する場合、変更規模に関わらず **無条件で `/run-workflow`（`auditor` 監査必須）へルーティング** する。

- **SPEC・仕様関連**: `SPEC_*.md`, `spec_*.md`, `.ai/SPEC.md`, `specs/**`
- **コアモジュール**: `scripts/m2_core/**`, `m2_hyper_rsi/**`, `hyper_rsi/**`, `scripts/m2_b1/**`, `scripts/m2_b1_sym/**`, `scripts/m2_b1_gym/**`, `scripts/m2_b2/**`, `core/**`, `rsi/**`, `world_model/**`, `m3_partner/**`
- **監査・不変資産検証**: `audit/**`, `scripts/run_audit.py`, `scripts/tools/audit_*.py`, `.agents/skills/neuro-rsi-audit/scripts/**`, `AUDIT_LOG_NEURO_RSI.md`

※ `.ai/SPEC.md` に定める不可侵資産（凍結 39 ファイル、不変 3 ファイル、凍結マニフェスト、`app/`）の改変禁止は本規約より上位の絶対制約として維持する。

## 5. 指示内容に応じた自動分岐
1. **質問・単一ファイルの局所確認**: 親スレッドで直接回答する（ファイル編集・テスト実行なし）。
2. **2 ファイル以上の横断調査・構造確認**: 読み取り専用 `research`（`Model="Gemini Helium (Low)"`）へ委譲し、結論のみ 5〜10 行で受け取って回答する。
3. **設計相談・新規アルゴリズム策定・SPEC 変更案の作成**: `architect`（`Model="Gemini Neon (High)"`）を単発起動する。
4. **軽微な修正（第 4 節の強制対象パス外、かつ 1 ファイル完結のタイポ・ログ・ドキュメント・10 行以内の自明修正）**: `implementer` を軽量モデル（`Model="Gemini Helium (Medium)"`）で単発起動し、完了後に `powershell -ExecutionPolicy Bypass -File .ai/verify.ps1` を実行する。
5. **コア実装・仕様変更・複数ファイル変更・第 4 節の強制対象パスへの変更**: `/run-workflow` を起動する（変更対象と 10 行以内の自明修正が確定済みの場合のみ `/run-workflow` 内で `architect` 省略可、ただし `auditor` 監査は常に必須）。
