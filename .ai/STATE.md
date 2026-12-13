# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`, HEAD `03ca476` + M2-v3 完了変更あり)
- **現在地（Phase M2-v3 全 4 ゲート `PASS`・`READY FOR M3`）**:
  - 匿名演算子バンディット（M2-v2）の層③限界（§5.74–§5.75 `NO-GO`）を受け、**能動反証・実行トレース解析・MDL ベイズ統合型 2 階 RSI（M2-v3）** へ転換し、厳密等予算・異モダリティ 0 バイト転移で **Phase M2 全 4 ゲート正式 `PASS`**（`AUDIT_LOG_NEURO_RSI.md` §5.76、`RFC_M2_HYPER_RSI.md` §7）。
  - 獲得資産: `sandbox_outputs/m2_v3_evolve/m_best_v3.py`（SHA-12: `a6640179f004`、196 行 <= 600 行、純標準ライブラリ、ドメイン語彙ゼロ、Win32 Job Object 隔離）。
  - **Domain A（連続ガウス因果 SCM `R3-H` Train 8 のみで 2 階進化）**: `M_0`（mean `39.541`, worst `-10.909`, fitness `26.928`）→ **`M_best_v3`（mean `55.309`, worst `+37.732`, fitness `50.915`）**。
  - **公式 `G-M2-3`（0 バイト異モダリティ転移 → 離散記号 `holdout16b_sym_worlds_sealed.json` `156563a22dd0` 16 未見世界 × 3 シード・完全 0-API）**:
    - 機械等予算証明: `active_queries = 2,304 vs 2,304`、`synth_rounds = 1,248 vs 1,248`、`0` RPC エラー。
    - 全 4 系統勝利（HB1 `+16.27`, HB2 `+14.98`, HB3 `+69.35`, HB4 `+2.10`）、全体 `M_0 = -8.405` → **`M_best_v3 = +17.269`（`+25.674 pt`, 13 勝 3 敗, 最大退行 `-18.677`, 厳密 $2^{16}$ `p = 0.004517 < 0.01`）**、対受動 `0.0` でも `+17.269 pt`（15 勝 1 敗, `p = 0.002075 < 0.01`）。
  - **検証・保護**: `verify_invariants.py` PASS（凍結 39・不変 95・`rsi/` 純度無改変）、`.ai/verify.ps1` 1 passed、`tests/test_m2_*.py` 25 passed、`M3ActiveFalsificationBridge` 0 バイト直結検証済。

## 決定事項
- Phase M2 は M2-v3 により正式クローズ（匿名演算子バンディット M2-v2 は損切り・履歴凍結）。
- 次フェーズは **Phase M3（自律成長 AI パートナー v1：`m3_partner/` クリーンルーム新設）** へ進む。

## 次の1手（Phase M3 着手）
1. `SPEC_NEURO_RSI.md` §0.5・§6.2 に基づき、`m_best_v3.py`（`a6640179f004`）を `M3ActiveFalsificationBridge` 経由で 0 バイト直結した `m3_partner/` コア一式を設計・実装・テスト・`auditor` 監査する:
   - ① 感性・価値観台帳（事前予測分布ハッシュ凍結 → 実選択での適正スコアリング・迎合禁止）
   - ② 硬軟 2 層反証ルータ（検証可能領域は硬反証、曖昧・設計領域は 3 層代理反証＋誤前提追従・過剰逆張り双方ペナルティ）
   - ③ 待機中自律探求ループ＋常駐 CLI
2. 実課題 20〜30 件の事前登録ベンチマークで初期状態（通常 LLM 相当）に対する選好予測・反例発見・完遂率の有意優位を検証する。
3. 引き継ぎ時の推奨: 再開時は `/ctx-load` で本状態を読み込み、`m3_partner/` 実装完了後に `.ai/verify.ps1` と読み取り専用 `auditor` で最終確認する。
