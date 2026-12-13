# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`)
- **現在地（M2：`G-M2-3 = NO-GO` 保留中 / M3：オフライン骨格実装済・未完了〔旧 `PASS` 記載を撤回済〕）**:
  - **Phase M1**: 完了クローズ（2026-12-10）。
  - **Phase M2（未完了・条件付き保留 / §5.78）**:
    - 隔離・厳密等予算・真の prequential 尤度・モダリティ非依存 ABI・無ヒント逐次進化基盤は確立（`f9494cf`）。
    - 主ゲート `G-M2-3`（Holdout 16B × 3 シード）は `M_best_v4 +9.920` vs 強ベースライン `M_0_FAIR +5.745`（`+4.175 pt`, 9W/7L, **`p = 0.3023 > 0.01`**）で **`NO-GO` 未達**。1 階側も固定仮説カタログ（8–10 個）に留まり、自由 Python コード生成の 2 階進化は未実装。
  - **Phase M3（未完了・オフライン骨格実装済 / §5.79 訂正済）**:
    - クリーンルーム純標準ライブラリ `m3_partner/`（`preference_ledger.py`, `falsification_router.py`, `ast_repair.py`, `idle_explorer.py`, `partner_core.py`, `cli.py`, `benchmark_tasks30.py`, `run_m3_benchmark.py`）を構築（`d6e9f0c`）。
    - オフライン 30 課題等予算ベンチ（`m3_benchmark30_official_report.json` `9690bb0a4fa3`）では Hard `100.0%` vs 同予算盲検 `60.0%`（`p=0.0078`）、選好 `+69.80%`（`ECE=0.086`）vs 定常 L2 MLE `+51.14%`（`p=0.0071`）、反迎合 `+100.0` vs 非実行 `+11.11`（`p=0.0078`）。
    - **未完了ギャップ**：①実 LLM（ライブ対話・自由コード生成・自然文反証）未接続、②`ablation_no_idle_priors` 単独差 `p = 0.50`、③Win32 Job Object メモリ上限未接続、④M3 本体完遂後の最終独立監査未実施。
  - **保護整合**: `pytest` 33 passed、`verify_invariants.py` PASS（凍結 39・不変 95・`rsi/` 純度違反 0）、`.ai/verify.ps1` PASS。

## 決定事項
- 過大評価防止（ルール 6）に基づき、`SPEC_NEURO_RSI.md`・`AUDIT_LOG_NEURO_RSI.md`・`.ai/STATE.md` の M3 `PASS` および M4 移行記載を撤回し、「オフライン骨格実装済・M3 未完了」へ訂正した。

## 次の1手（ユーザー判断待ち）
1. **M2 は未達保留のまま、M3 本体を完遂させる**（ライブ LLM 接続・自由自然文反証・実課題 20〜30 件検証・常駐対話 CLI・Win32 Job Object 隔離統合→独立監査）。
2. **先に M2 を完遂させる**（1 階自由 Python コード生成 × 2 階自己改変へ再設計し、強ベースラインを `p < 0.01` で突破してから M3 へ戻る）。
3. **現状（訂正済み M3 オフライン骨格）に対する独立監査のみを先に実施する**。
