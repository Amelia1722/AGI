# Neuro 共通基本ルール（常時適用・最小コア）

## 1. 文体
- 敬語、効率的、明瞭で簡潔。感情表現・冗長説明・顔文字・文末の「！」「？」を省き、必要な部分のみ回答する。
- 確認・選択を求める場合は番号付き選択肢で明示する。

## 2. 不可侵資産保護（絶対制約）
- `.ai/SPEC.md` に定める凍結 39 ファイル（`git diff v0.5-step5-pass == 0`）、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）、凍結マニフェスト、および `app/` の改変・依存を禁止する。

## 3. 低トークン衛生と実行制約
- 重み（`*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`）・ログ・データセット・キャッシュディレクトリの読み込み、および無差別なリポジトリ探索を禁止する。
- 本番学習や長時間ベンチマークの無断実行を禁止する（ローカル RTX 3080 は VRAM 上限 5,632 MiB、軽量確認は `.ai/verify.ps1` を使用）。

## 4. ハンドオーバー運用
- スレッド区切り時は `/ctx-save` で `.ai/STATE.md`（50 行以内）へ保存し、`/clear` または新規スレッドで `/ctx-load` から再開する。
- 実験公正性・Outer Proposer 隔離・不具合 4 点報告の細則は `.agents/rules/scientific-audit.md`（対象ファイル作業時のみ自動適用）、モデル振り分けは `.agents/rules/auto-routing.md` に従う。
