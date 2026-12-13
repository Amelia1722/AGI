# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`)
- **Phase M2（2 階自己改変 / Hyper-RSI）公式完了 — 全 4 ゲート PASS・`auditor` `APPROVED`（READY FOR M3）**:
  - **新理論 M2-v2（Outer LLM / Inner 0-API 実行型メタ探索）**:
    - クリーンルーム実装一式（全件 `auditor` `APPROVED`・`.ai/verify.ps1` 1 passed・全 22 テスト通過・凍結 39／不変 3／凍結マニフェスト無改変）:
      `m2_hyper_rsi/{meta_search_abi.py, search_domains_train.py, meta_search_evolver.py, search_domains_ood.py, run_m2_v2_phase3_ood.py, cop_ood_adapter.py, run_m2_v2_cop_gm2_3.py}` + `tests/test_m2_v2_search.py`（および M2-v1 基盤 `m2_sandbox.py`, `domain_adapter.py`, `hyper_loop.py`, `m3_partner_adapter.py`, `meta_evolver.py`, `m2_live_benchmark.py`, `ood_benchmark_adapter.py`, `run_m2_pipeline.py`, `list_functions_adapter.py`, `tests/test_m2_contract.py`）。
  - **獲得した 2 階メタ探索器 `M_best_v2`（`sandbox_outputs/m2_v2_evolve/m_best_v2.py`）**:
    - SHA-256: `9d242ebb5cda9354f32122432c14138f0cd3f2ca16197f12d9a998ecc8fb766e`（214 行, 148 AST 文, `mdl=0.0`, ドメイン語彙ゼロ, Win32 隔離）。
    - Phase 2 Train 2 異種ドメイン（LF Train + R3-H Train, 150 評価 × 3 シード）: `M_0 fit=18.28` → **`M_best_v2 fit=22.58`**（LF Val `4.17->8.33`, R3-H Val `13.18->20.11`）。
  - **公式 `G-M2-3` 突破証跡（`sandbox_outputs/m2_v2_cop_gm2_3/cop_holdout16_official_report.json`）**:
    - 完全未見 NP 困難 COP/CSP `r3d_minimal/data/holdout16_sealed.json` 16 問（F1〜F4）、0 バイト無改変・完全 0-API・`budget=200`・3 シード・0 RPC error:
    - 全 4 系統で `M_best_v2` 全勝（F1 `+2.93`, F2 `+0.33`, F3 `+2.26`, F4 `+11.85`、全体 `M_0=-9.882` → `M_best_v2=-5.540`）。
    - **厳密 $2^{16}$ 両側符号反転検定**: vs 初期解 **`p = 0.000244 < 0.001`**、vs `M_0` **11 勝 2 敗 3 分・最大退行 `-1.226 pt`・`p = 0.001709 < 0.01` → `G-M2-3 = PASSED`**。
    - 補助 OOD 記録: `1D-ARC`（54 Hold-out）でも 6 勝 0 敗 48 分（全 5 シード天井 50.0 到達、`p = 0.0313`）。
  - 監査ログ: `AUDIT_LOG_NEURO_RSI.md` §5.73 追記済み。

## 決定事項
- `GEMINI.md` 永続ルール: 方針確定タスクは一括推進（牛歩禁止）、実装・軽量検証は親スレッド、監査は読み取り専用 `auditor`、Proposer は対話中モデル自身を直接使用（科学規約厳守）。
- Phase M2 全 4 ゲート（G-M2-1〜G-M2-4）正式達成につき、次フェーズは **Phase M3（自律成長 AI パートナー v1）** へ移行可能。

## 次の1手
1. Phase M3（自律成長 AI パートナー v1）の仕様確認とコア設計・実装に着手する（`m_best_v2.py` を 0 バイト無改変で継続自己改善エンジンとして直結）。
2. 必要であれば作業ツリーに残る旧 Codex 実験群（`retain_m1/`〜`league_m1/`）の隔離整理を実施する。
