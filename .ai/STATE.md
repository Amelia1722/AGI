## 鮮度・検証状態
- スロット: default
- 保存日時: 2026-12-25T18:24+09:00 / 基準: `specs/RFC_M2_TRUE_2ND_ORDER_META_RSI.md` v1.1（`APPROVED`）
- 検証: Stage 2〜4（mock/smoke）`PASS`、Stage 3 実機（`hf_nf4` + `http_outer` / `gemini-helium`, `--use-hidden-judge`）監査 `CONDITIONAL`（`AUDIT_LOG_NEURO_RSI.md` 記録済み）、次期修正 6 ファイル `pytest` `46 passed` / `.ai/verify.ps1` `1 passed` / `run_stage3_evolve --smoke` `PASS` / `auditor` **`APPROVED`**

## 変更ファイル
- 修正 6 ファイル（`AUD-20261225-01〜03` 対応・監査 `APPROVED`）:
  - `hyper_rsi/runners/common.py`: `wait_for_gpu_settle()` 追加（既存 VRAM 閾値無変更）
  - `hyper_rsi/runners/backends.py`: 推論後/shutdown 時の `torch.cuda.empty_cache()`、符号付き `subprocess_vram_deltas_mib` / 中央値計測
  - `hyper_rsi/runners/orchestrator.py`: `EvolutionLoopResult.stop_reason`、事前/事後予算枯渇ガード、no-op 提案重複スキップ
  - `hyper_rsi/runners/run_stage3_evolve.py`: `--use-hidden-judge`、`--output-dir` モード別分離＋fail-closed ガード、対称 `--evo-*` 予算引数、起動前 VRAM Fail-Fast、フェーズ間ワーカー再循環
  - `hyper_rsi/agents/m0_seed.py`: `_extract_python_code()` LF/CRLF 対応 3 段階抽出、`outer_prompt` へ客観的 `PrimitivesABI` / `task_view` / `agent_state` / telemetry 仕様のみ追記
  - `tests/test_hyper_rsi_stage1.py`: 回帰テスト計 8 件追加
- 実験証跡: `results/hyper_rsi/stage3_evolve/hf_nf4_http_outer/report.json`（SHA-256: `8d75eed4cf43`）, `AUDIT_LOG_NEURO_RSI.md`

## 決定事項
- 凍結 39 ファイル・不変 3 ファイル・`ulla/gate.py`・`app/`・`hyper_rsi/harness/*` は無改変（`verify_invariants.py` `PASS`）。
- Stage 3 実機結果（`hf_nf4_http_outer`, `use_hidden_judge=true`）: `ast_rejections=0`, `functional_collapse=false`, `M_BEST_HYPER=0.5625 (9/16)` > `M_0_ORACLE_TUNED=0.500 (8/16)` > `M_0_SEED=M_0_FAIR_MI_REFL=ABL_FROZEN_META=0.375 (6/16)`。`emerge_1/2/4=PASS`, `emerge_3=FAIL`, `gpu_hygiene_failures` 3 件（`FAIL_KC1`）。
- `vram_delta_median_mib` は符号付き中央値 `median(post_mib - pre_mib)` を主指標とし、絶対値中央値・生リストを併記する設計で承認済み。

## 残タスク
- 待機 VRAM が `<= 1,500 MiB` であることを確認後、新規出力先 `results/hyper_rsi/stage3_evolve/hf_nf4_http_outer_r2` で Stage 3 実機再走（`emerge_3` 自然発火と `gpu_hygiene` 通過確認）。
- Stage 3 `PASS` 後に Stage 4 実 Sealed Domain B 1 回開封評価（`run_stage4_sealed.py`）。

## 既知の地雷・却下案
- `pytest` は `--basetemp=sandbox_outputs/.pytest_tmp` 必須。
- 既存 `results/hyper_rsi/stage3_evolve/` には過去 mock 成果物が混在していたため、以後は必ずモード別・新規 `--output-dir` を使用すること。
- `m0_seed.py` の `outer_prompt` に戦略誘導・EMERGE ヒント・eval leak 語句を入れることは禁止。

## 次の1手
- 新スレッドで `/ctx-load` 実行後、待機 VRAM を確認し `results/hyper_rsi/stage3_evolve/hf_nf4_http_outer_r2` を出力先に Stage 3 実機再走（`--llm-backend hf_nf4 --outer-backend http_outer --outer-model gemini-helium --use-hidden-judge --skip-oracle-grid`）を実行する。
