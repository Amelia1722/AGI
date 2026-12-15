# STATE（引き継ぎメモ）— 2026-12-15

## 1. 現在のフェーズ・最優先目標
- **Phase M2 継続中（M3 移行は G-M2-3 正式通過＋二重監査 APPROVED まで厳禁）**。
- 目標：封印時系列 OOD `newfacade/LeetCodeDataset` 純標準ライブラリ `Medium`（凍結 `manifest_m2_v10_algo.json`、全 100 問格納済）で、4 要因直交 $2^4=16$ 完全要因実験により `G-M2-3`（`1111 vs 0001/0000`: `delta > 0`, `paired_signflip_p < 0.01`, `rpc_errors == 0`, `timeouts == 0`＋独立二重監査 `APPROVED`）を突破。

## 2. 本スレッドの決定事項・主な変更点（すべて二重監査 `APPROVED`・明示パスコミット済）
- `1942b59`（M2-v6b, §5.84）：決定論ディスクキャッシュ＋`stop_fence` 実装。1D-ARC 54 問 `40.74% vs 22.22% (+18.52pt, 12W-2L, p=0.0129 NOT MET)`。
- `99ad278`（M2-v9, §5.85）：汎用 Python ユニットテスト ABI 実装。HumanEval+MBPP 113 問は 91% 天井飽和＋1 例偽陽性で `NO-GO`。
- `69c981b`（M2-v10, §5.86＋`GEMINI.md` ルール 7 追加）：4 要因直交 $2^4=16$ ABI＋凍結 LeetCode Medium OOD（Train 20 / Sealed 60, `budget_llm=5, eval=20`）。`1111=31.67% vs 0001=30.00% (+1.67pt, p=1.0, NO-GO)`。主効果 `C=+2.50pt, A=-0.83pt, B=0.00pt(未発火), D=0.00pt`。スイング幅 `4/60`。
- `5e26982`（M2-v11, §5.87）：4 要因刷新（**A'**: `budget_llm` 内課金 `TEST_GEN`＋正規化 AST 重複排除＋禁止名走査＋MAP 重み付 MBR、**B'**: prelude 対応純粋ヘルパー庫、**C'**: 多島＋確率的 Reflexion クリーン UCB、**D'**: トレース限定外科的修復、`budget_llm=8, eval=24`）。封印 60 問で **`1111=43.33% (26/60) vs 0001=30.00% (18/60) (+13.33pt, 9W-1L, p=0.021484, timeouts=2, NOT MET)`**。主効果 `C'=+12.08pt (p=0.0146)`, `B'=+0.42pt (B'xC'=+2.08pt, drop_B=+3.33pt/2W-0L, helpers=9/inj=20)`, `A'=+0.42pt (drop_A=+1.67pt/1W-0L)`, `D'=0.00pt`。スイング幅 **`11/60`** へ拡大。
- `60d9bf4`（M2-v12, §5.88）：ストレス計測付 `TEST_GEN`（1 課題最大 1 回上限）＋進捗認識型 Step 2 延長。独立キャッシュ上で **M2-v11 全 16 アームを小数第 4 位まで完全再現**（`+13.33pt, 9W-1L, p=0.021484, timeouts=2, NOT MET`）。

## 3. 未達（残り 1 敗＋2 TLE）の確定原因
1. **唯一の 1 敗（`lc_find-the-power-of-k-size-subarrays-ii`）**：`step 0→1` が `0%→0%` 同値のため進捗判定が未発火となり、`step 2` 強制島リセットが `0001` の 2 段決定論 Reflexion 正解経路を切断。
2. **TLE #1（`lc_find-the-lexicographically-largest-string-from-the-box-i`）**：`step 6` 遅発通過時に `llm_step <= budget_llm - 2` で `TEST_GEN` 未実行（`tg=0`）。
3. **TLE #2（`lc_minimum-time-to-break-locks-i`）**：`TEST_GEN` で切替えた `llm_step_7` も $N=8$ 順列で 4.0 秒超過。
4. **検出力の壁**：`n=60` では `+13.33pt (9W-1L)` でも `p=0.0215` に留まる（凍結済 `leetcode_test_mh_sealed.json` には Medium 全 **100 問**格納済）。

## 4. 次の 1 手（次スレッドで方針選択）
1. **案 A（最小改修＋検出力最大化・M2-v13）**：`step 3` 島開始（`step 0→1→2` 保護）＋遅発通過時も `TEST_GEN` 許容＋計算量見積りガード＋封印 Medium **全 100 問**（既存凍結データそのまま）で `G-M2-3` 突破を狙う。
2. **案 B（構造レバー拡張）**：`always_fail=33/60` 突破に向け、2 段階「アルゴリズム設計→実装」または小入力総当たりオラクルによる自動反例発見（ストレステスト）を 2 階実行グラフへ導入。

## 5. 引き継ぎ時の推奨事項・運用制約
- 推論標準：`qwen3.5:9b`（`num_gpu=99`, `num_ctx=4096`, `num_predict=768`, `temp=0.0`, `explore_temp=0.55`, `stop_fence=True`, ユーザー承認済特例 `--vram-cap-mib 9950`, `vram_check_interval=8`）。`plana-research-qwen35:9b-q4km`・`BigCodeBench`・`LiveCodeBench(pickle)`・`HumanEval/MBPP`・1 例全関数スキル短絡は棄却済（再試行禁止）。
- 実装・テスト（`pytest` 56 passed＋`.ai/verify.ps1`＋`verify_invariants.py`）は親スレッドで実施し、監査は必ず読み取り専用 `auditor`（`pro`, `read_file` のみ）へ委譲すること。
- **GEMINI.md ルール 6（科学公正・二重監査前 PASS 禁止）およびルール 7（具体的ミス・確定/仮説分離・作用経路・見立てと限界の 4 点明記）を厳守**。Git コミット時は既存の未追跡ファイル群を混ぜず明示パス指定すること。
