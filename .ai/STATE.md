## 鮮度・検証状態
- 保存日時: 2026-12-22T02:54+09:00 / HEAD: `2652cd8`
- 検証: Step 1 `auditor` `APPROVED`（`pytest` 16〜19 passed、`.ai/verify.ps1` PASS、`verify_invariants.py` PASS）、Step 2 v2 封印セット構築完了（`N=250`, `zero_overlap_verified=true`）

## 変更ファイル
- 編集: `scripts/tools/build_m2_v15_stage3_lcb_sealed.py`, `m2_hyper_rsi/run_m2_v15_stage3_confirm.py`, `tests/test_m2_v15_stage3_confirm.py`
- 新規: `tests/test_build_m2_v15_stage3_lcb_sealed.py`
- 生成（封印 v2）: `data/external_benchmarks/m2_v15_stage3_lcb_v2/lcb_stage3_sealed.json` (`a820e00ce1ce`), `manifest_m2_v15_stage3_lcb.json` (`task_ids_sha256`: `98013e579afa`, 除外 7 資産・`missing_exclude_files=[]`・`zero_overlap_verified=true`)
- カナリア出力: `sandbox_outputs/m2_v15_stage3_v2_canary10/`, `sandbox_outputs/m2_v15_stage3_v2_canary4_fix/`, `sandbox_outputs/m2_v15_stage3_v2_canary4_sys/`
- 既存維持: `AUDIT_LOG_NEURO_RSI.md` (`§5.89` v1 `CONDITIONAL` 記録済み)

## 決定事項
- M2 突破には `G-M2-3`（Stage 3 再確証＋独立再監査）と `G-M2-4`（M3 パートナー直結性）の双方が必要。方針 1（`G-M2-3` 再確証優先）を実行中。
- Step 1 実装＋`auditor` `APPROVED` 完了: 除外 7 資産 fail-closed・`lc_<slug>` タイトル抽出・`verify_zero_overlap`・`_verify_dataset_manifest_hygiene`・`MAX_PUBLIC_ASSERT_CHARS=1200`・`_sanitize_parent_for_prompt`・4 腕（`0000`, `bon_s55`, `mi_refl_s55`, `0010`）・巡回ラテン方格・Holm-Bonferroni・VRAM 5,632 MiB オーバーライド fail-closed。
- Step 2 封印セット v2 構築完了: `N=250`（`atcoder:199, leetcode:48, codeforces:3` / `easy:113, medium:56, hard:81`）。
- 1 呼出診断プローブで `truncated_output_errors` の真因を確定: `len_thinking=0` だが、`qwen3.5:4b` が ```` ```python ```` ブロック内の Python `#` コメントで長大な CoT 推論を書いて `num_predict=3072` に到達していた。
- 逆効果だったペナルティ 5 項目の既定値を `None` へ戻し、`DEFAULT_SYSTEM_PROMPT`（`#` コメント・docstring・説明・CoT 禁止）を追加・`prereg_manifest.json` 固定。4 タスク集中スモークで所要 `30m31s -> 12m38s (-59%)`、`truncated_output_errors` `45 -> 4 (-91%)`、`truncated_input_errors=0`、`peak_vram_mib=5542 / 5632 MiB`（特例なし PASS）。

## 残タスク
- Step 3 仕上げ: `canary4_sys` の残り `truncated_output_errors=4` の確認（必要なら解消）、および 10 タスク再現スモーク（`operational_gates_passed=true` 確認）。
- Step 4: `--prereg-only` 固定後に v2 封印セット `N=250`（4 腕）本番ランを実行し、Step 5 独立監査で `G-M2-3` 正式裁定・`AUDIT_LOG_NEURO_RSI.md` 記録。
- 後続: `G-M2-4`（M3 パートナーへの 0 バイト無改変接続・検証）。
- 不可侵資産・凍結 39 ファイル・不変 3 ファイル・`app/`・`m_best_v12.py` の無改変維持。

## 既知の地雷・却下案
- `repeat_penalty=1.1` / `presence_penalty=0.5` / `top_p=0.85` / `top_k=20` は `#` コメント CoT を収束させず悪化（4 タスクで切詰 `45` 件・`30m31s`）。既定値 `None` へ戻し済み。
- `qwen3.5:4b` の `num_ctx=6144` はアイドル VRAM 1,480 MiB 付近なら `peak_vram_mib=5,542〜5,600 MiB` で 5,632 MiB 以内に収まるが余裕は小さい。

## 次の1手
- 新スレッドで `/ctx-load` 実行後、`canary4_sys` の残り `truncated_output_errors=4` を確認し、10 タスク再現スモーク → 本番 v2 250 問ラン（`--prereg-only` → `--verify-prereg`）へ進む。