# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`)
- **Latest Commit**: `26d471c`
- **新理論 M2-v2（Outer LLM / Inner 0-API 実行型メタ探索）Phase 1〜2 完了・`auditor` `APPROVED`**:
  - 新規モジュール（全件 `auditor` `APPROVED`・`.ai/verify.ps1` 1 passed・`tests/test_m2_contract.py` + `tests/test_m2_v2_search.py` 全 20 テスト通過・凍結 39／不変 3 未改変）:
    - `m2_hyper_rsi/meta_search_abi.py`: 実行型 4 関数 ABI（`init_state`, `propose_step`, `update_state`, `select_final`）・厳格 AST 憲法（<=600 行、別名参照・相対インポート・危険属性・ドメイン語彙禁止）・Win32 Job Object 隔離・`allow_nan=False`・決定論的 0-API ランナー `run_meta_search`。
    - `m2_hyper_rsi/search_domains_train.py`: 既存公式 Train 資産のみの異種 2 ドメイン（`ListFunctionsDSLSearchAdapter` Train 64 課題 + `R3HCausalModelSearchAdapter` `train8_multidim_worlds.json`、新規ミニパズルゼロ・Hold-out 非接触）。
    - `m2_hyper_rsi/meta_search_evolver.py`: 静的プロキシを廃止し、Train 2 異種ドメインでの実 0-API 探索成績＋最悪ドメイン重視−AST-MDL で進化する Outer Loop。
  - **Phase 2 実進化成果（`sandbox_outputs/m2_v2_evolve/m_best_v2.py`）**:
    - SHA-256: `9d242ebb5cda9354f32122432c14138f0cd3f2ca16197f12d9a998ecc8fb766e`（214 行, 148 AST 文, `mdl=0.0`, 0 クラッシュ, 0 RPC エラー）
    - Train 2 異種ドメイン（150 評価 × 3 シード、完全 0-API）実測:
      - `M_0`（40L）: `domain_0 (LF) train=17.50 / val=4.17`、`domain_1 (R3H) train=68.09 / val=13.18` → **`fitness = 18.28`**
      - **`M_best_v2`（214L）**: `domain_0 train=22.50 / val=8.33 (2.0x)`、`domain_1 train=68.04 / val=20.11 (+6.93 pt)` → **`fitness = 22.58 (+4.30)`**
  - 未接触のまま保全中の OOD 資産: `data/external_benchmarks/manifest_r2.json`（`1D-ARC` Hold-out 54 課題）、`data/r2f_compositional_spec/`（24 課題）。

## 決定事項
- 方針確定後の実装は一括推進し、監査のみ読み取り専用 `auditor` へ委譲する（`GEMINI.md` 永続化済み）。
- M2-v2 の最終証明（Phase 3: `G-M2-3`）は完全 0-API・0 バイト無改変・複数シードで実行し、LLM 恣意性・人工ハンデを物理的にゼロにする。

## 次の1手
1. **Phase 3 実行承認**: 未接触 OOD（`1D-ARC` Hold-out 54 課題 ＋ `r3i_symbolic` 記号ワールド）へ `M_0` と `m_best_v2.py`（214 行）を 0 バイト無改変・完全 0-API・5 シードで投入し、`G-M2-3` 厳密統計検定と M3 直結（`G-M2-4`）を一気に完了させる。
2. 完了後、`AUDIT_LOG_NEURO_RSI.md` 追記およびクリーンルーム M2-v2 資産のコミットを行う。
