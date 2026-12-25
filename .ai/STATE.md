## 鮮度・検証状態
- スロット: default
- 保存日時: 2026-12-25T09:46+09:00 / 基準: `specs/RFC_M2_TRUE_2ND_ORDER_META_RSI.md` v1.1（`APPROVED`）
- 検証: Stage 0 + Stage 1 実装・独立差分監査 **`APPROVED`**、`pytest` `38 passed`、Stage 1 RTX 3080 qualification **`PASS`**（exit 0）

## 変更ファイル
- Stage 0（15 ファイル・監査 `APPROVED`）: `hyper_rsi/{__init__.py, harness_manifest.sha256.json, harness/*.py, agents/{__init__.py, m0_seed.py, m0_fair_mi_refl.py}}`, `tests/test_hyper_rsi_stage0.py`
  - `harness_manifest.sha256.json` digest: `220755ea4a9c836f5c993269d7bba7cdcc62f63b7e62973150fdfc9ab2cc6d92`
- Stage 1（10 ファイル・監査 `APPROVED`）: `hyper_rsi/runners/{__init__.py, common.py, datasets.py, backends.py, orchestrator.py, run_stage1_qualify.py, run_stage2_track_a.py, run_stage3_evolve.py, run_stage4_sealed.py}`, `tests/test_hyper_rsi_stage1.py`
- 規約更新: `.agents/rules/auto-routing.md` §4 強制パスへ `hyper_rsi/**` 追記
- 実機 qualification 結果: `results/hyper_rsi/stage1_qualify/report.json`（`--use-hidden-judge` 追加済み）

## 決定事項
- 凍結 39 ファイル・不変 3 ファイル・`ulla/gate.py`・`app/` は無改変。`hyper_rsi/harness/` も Stage 0 承認後無改変。
- Stage 1 RTX 3080（`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4, `m0_fair_mi_refl`, Dev 16 hidden 採点, `Outer = 0`）**`PASS`**:
  - `pass_rate = 0.5`（`8/16`, 範囲 `[0.15, 0.65]`）, `trunc_rate = 0.0`, `timeouts = 1`, `llm_calls = 28`, `output_tokens = 4582`, `compute_units = 37.29`
  - `pre_run_idle = 1482.0 MiB`, `peak_alloc = 5647.61 MiB`（`<= 6912`）, `peak_gpu_total = 9025.85 MiB`（`<= 9216`）, `post_run_python_gpu_procs = 0`, `vram_delta_median = 3.0 MiB`, `rpc_errors = 0`

## 残タスク
- Stage 2 Track A（CPU のみ）スモーク／本実行（`run_stage2_track_a.py`）
- Stage 3 Track B Domain A 進化（`run_stage3_evolve.py`）
- Stage 4 Track B Sealed Domain B 1 回開封評価（`run_stage4_sealed.py`）

## 既知の地雷・却下案
- `pytest` は `--basetemp=sandbox_outputs/.pytest_tmp` 必須（`.ai/verify.ps1` は Windows Temp 権限エラーを起こす）。
- Stage 1 は public アサートのみだと `pass_rate = 0.875` で上限飽和するため `--use-hidden-judge` を使用すること。
- 実 sealed Domain B は未接触（`run_stage4_sealed.py --smoke` は隔離済み）。

## 次の1手
- 新スレッドで `/ctx-load` 実行後、`python -m hyper_rsi.runners.run_stage2_track_a`（Track A CPU 自己適用）から開始する。
