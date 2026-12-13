# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`)
- **現在地（Phase M2-v5 ライブ自由 Python 生成検証完遂・`G-M2-3 = NO-GO` 確定 / Phase M3 未完了・オフライン骨格のみ）**:
  - **Phase M1**: 完了クローズ（2026-12-10）。
  - **Phase M2-v5（1 階自由 Python 生成 × 2 階メタ合成器・§5.80 `NO-GO`）**:
    - 固定仮説カタログを完全廃止し、ライブローカル `qwen3.5:4b`（ピーク VRAM `5,319 <= 5,632 MiB`）＋Win32 Job Object 隔離＋等予算機械アサート（`m2_v5_*.py`）を構築・実行。
    - **Domain A（`list_functions` Train 16 問 × 予算 4）**: `M_0_FAIR 21.875%` → `M_best_v5 (125503828aad) 52.344% (+30.469 pt)`（Step 2/3 は退行ガード棄却）。
    - **Domain B（封鎖 1D-ARC 9 未知カテゴリ × 2 = 18 問・0 バイト無改変・`72 == 72` 等予算）**: `M_0_FAIR 5.556%`（1/18）vs `M_best_v5 0.000%`（0/18, `p = 1.0`）→ **`G-M2-3 = NO-GO`**（レポート `c642de6c7a29`）。
    - **確定原因**: 層②（`qwen3.5:4b` 非思考モードの 1D-ARC 床張り付き `0〜5.6%`）＋層③（Domain A 向け即時 0% ピボットの異ドメイン負転移）。
  - **Phase M3（未完了・オフライン骨格のみ / §5.79 訂正済 `8f32cd1`）**:
    - `m3_partner/` 骨格＋オフライン 30 課題ベンチのみ実装済。実 LLM 接続・ライブ対話・Win32 隔離・最終独立監査は未実施。
  - **保護整合**: `pytest` 11 passed、`verify_invariants.py` PASS（凍結 39・不変 95・`rsi/` 純度違反 0）、`.ai/verify.ps1` PASS。

## 決定事項
- ルール 6 厳守により、Domain B（1D-ARC）敗北後の事後ベンチ切替を禁じ、M2-v5 の `G-M2-3 = NO-GO` を誠実に記録した。

## 次の1手（ユーザー判断待ち）
1. **M2-v5 の層②ボトルネック解消（1 階コード生成の思考有効化 `think=True` または上位ローカルモデル〔例 `qwen3.5:9b` 部分オフロード / 対話モデル〕＋多ドメイン訓練〔Domain A に 1D-ARC Train を併用し Holdout 9 未知カテゴリへ転移〕）で M2 を再検証する**。
2. **M2 を一旦ここで区切り（`NO-GO` 明記）、Phase M3 本体の完遂（`m3_partner/` へのライブローカル LLM 接続・実課題検証・Win32 隔離・独立監査）へ進む**。
3. **本 M2-v5 の `NO-GO` 記録と基盤のみを保持して区切る**。
