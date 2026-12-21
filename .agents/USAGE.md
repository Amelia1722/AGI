# Neuro 4層自動ルーティング・直列開発ワークフロー 使い方ガイド

## 1. 概要・モデル構成

利用枠・トークン消費を抑えるため、親スレッドを軽量モデルに固定し、常時読込ルールを最小化（実験細則は `glob` でオンデマンド分離）したうえで、調査・設計・実装・監査を専用サブエージェントへ自動分岐します。

| 役割 | ファイル | モデル ID | 思考レベル (`effort`) | 権限・手数上限 |
| :--- | :--- | :--- | :--- | :--- |
| 親スレッド（ルーター） | `.agents/rules/auto-routing.md` | `gemini-helium-low` | `low` | 振り分け・単一確認・起動のみ（編集・横断読込禁止） |
| 横断調査 (`research`) | 組み込み `research` | `gemini-helium-low` | `low` | 読み取り専用（結論のみ 5〜10 行返却） |
| 軽微実装（強制パス外） | `.agents/agents/implementer.md` | `gemini-helium-medium` | `medium` | 1ファイル完結・最大 6 ステップ |
| 設計 (`architect`) | `.agents/agents/architect.md` | `gemini-4-neon-high` | `high` | 読み取り専用・最大 5 ステップ |
| 本実装 (`implementer`) | `.agents/agents/implementer.md` | `gemini-4-neon-medium` | `medium` | 指定ファイルのみ最小差分・最大 6 ステップ |
| 監査 (`auditor`) | `.agents/agents/auditor.md` | `gemini-4-neon-high` | `high` | 読み取り専用（差分＋最大 3 ファイル）・最大 5 ステップ |

---

## 2. 親スレッドの起動

親スレッドは `Gemini Helium (Low)` で起動します。

```powershell
agy --model gemini-helium-low --effort low
```

既存セッション内で切り替える場合:

1. `/model` で `Gemini Helium (Low)` を選択
2. `/effort low` を実行

- `GEMINI.md`（最小共通コア）と `.agents/rules/auto-routing.md` は常時適用されます。
- `.agents/rules/scientific-audit.md`（科学公正・Outer Proposer 隔離・4点報告規約）は `trigger: glob` により実験・RSI・SPEC・監査対象ファイル作業時のみ自動適用されます。
- 起動中セッションへスキル更新を即時反映する場合は `/skills reload` を実行します。

---

## 3. 通常作業の自動分岐

| やりたいこと | 依頼方法 | 自動実行される経路 |
| :--- | :--- | :--- |
| 質問・単一ファイルの局所確認 | そのまま質問する | 親スレッド（`gemini-helium-low`）が直接回答 |
| 2ファイル以上の横断調査・ログ確認 | 調査を依頼する | `research`（`gemini-helium-low`）へ委譲し、結論のみ 5〜10 行返却 |
| 設計相談・SPEC変更案 | 設計や方針を相談する | `architect`（`gemini-4-neon-high`）を単発起動（編集なし） |
| 強制パス外の1ファイル軽微修正 | 対象ファイルと修正内容を指示 | `implementer`（`gemini-helium-medium`）単発起動 → `.ai/verify.ps1` |
| コア・SPEC・監査・複数ファイル変更 | 実装を指示、または `/run-workflow <内容>` | `/run-workflow` を直列実行 |

### パス強制ルール（モデルの裁量より優先）

以下のいずれかを変更する場合、規模に関わらず無条件で `/run-workflow`（`auditor` 監査必須）へルーティングされます。

- **SPEC・仕様関連**: `SPEC_*.md`, `spec_*.md`, `.ai/SPEC.md`, `specs/**`
- **コアモジュール**: `scripts/m2_core/**`, `m2_hyper_rsi/**`, `scripts/m2_b1/**`, `scripts/m2_b1_sym/**`, `scripts/m2_b1_gym/**`, `scripts/m2_b2/**`, `core/**`, `rsi/**`, `world_model/**`, `m3_partner/**`
- **監査・不変資産検証**: `audit/**`, `scripts/run_audit.py`, `scripts/tools/audit_*.py`, `.agents/skills/neuro-rsi-audit/scripts/**`, `AUDIT_LOG_NEURO_RSI.md`

---

## 4. `/run-workflow` の使い方と停止条件

明示起動の例:

```text
/run-workflow scripts/m2_core/selection.py に境界条件チェックを追加
```

### 実行フロー

1. **冒頭チェック（差分汚染防止）**
   - `git status --short` を確認し、無関係な未コミット差分がある場合は自動停止して確認を求めます。
   - 承認時のみ続行し、監査対象を `git diff -- <今回変更したファイル>` に厳密限定します。
2. **設計（`architect` — 条件付きスキップ可）**
   - 「1〜2 ファイル明示済み・10 行以内・設計判断なし・参照ファイル自明」のすべてを満たす場合のみ省略して Neon High 枠を節約します。
   - 起動時は親スレッドが要約せず **無加工のまま** `implementer` と `auditor` へ引き渡します。
3. **実装（`implementer`）**
   - 指定ファイルのみ最小差分で編集します（起動上限: 合計最大 2 回、1 起動最大 6 ステップ）。
4. **スモークテスト（`.ai/verify.ps1`）**
   - 対象モジュールの軽量テストがあれば `-TestPath` で優先実行し、該当なし時のみ `tests/test_smoke.py` を実行します。
   - 失敗時は上限 2 回未満なら `implementer` へ戻し、2 回到達時は `git diff --stat` と失敗末尾出力を提示して自動停止します。
5. **監査（`auditor`）**
   - 変更差分と最大 3 ファイルの最小参照のみで検証します（最大 5 ステップ）。
   - `APPROVED`: 完了。
   - `REJECTED`: 最大 1 回のみ `implementer` へ自動差し戻し。上限到達時は `git diff --stat` と指摘全文を提示して自動停止します。

---

## 5. スレッド短命化・リセット運用（`/ctx-save`・`/ctx-load`）

既存の `/resume`（会話履歴の復元）とは用途を分け、新スレッドへの軽量リセット専用として使用します。

1. 区切りで `/ctx-save` を実行（4 項目を 50 行以内で `.ai/STATE.md` へ上書き保存）
2. `/clear` または新規スレッドを起動
3. `/ctx-load` を実行（`.ai/STATE.md` のみを読み込み、現状を 3 行以内で確認して待機）

---

## 6. 関連ファイル一覧

- `GEMINI.md`
- `.agents/rules/auto-routing.md`
- `.agents/rules/scientific-audit.md`
- `.agents/agents/architect.md`
- `.agents/agents/implementer.md`
- `.agents/agents/auditor.md`
- `.agents/skills/run-workflow/SKILL.md`
- `.agents/skills/ctx-save/SKILL.md`
- `.agents/skills/ctx-load/SKILL.md`
- `.ai/verify.ps1`
- `tests/test_smoke.py`
