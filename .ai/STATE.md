## 鮮度・検証状態
- 保存日時: 2026-12-23T11:11+09:00 / HEAD: `e0a54aa`（未コミット: 既存 4 ファイル＋新規 `ulla/`・`tests/test_ulla_*.py`）
- 検証: `pytest tests/test_ulla_m3_adapter.py tests/test_ulla_core.py tests/test_ulla_m2_sidecar.py --basetemp=sandbox_outputs/.pytest_tmp -v` `36 passed in 38.18s` / `verify_invariants.py` `OVERALL BASELINE INVARIANTS: PASS`

## 変更ファイル
- 本スレッド新規作成（既存資産・`m3_partner/*`・既存 `ulla/` コアは 0 バイト差分）: `ulla/m2_sidecar.py`, `ulla/m3_adapter.py`, `tests/test_ulla_m2_sidecar.py`, `tests/test_ulla_m3_adapter.py`
- 既存新規（未コミット）: `ulla/{__init__,core,curvature,gate,serialization}.py`, `ulla/benchmark/{__init__,models,profiler,tasks,run_3axis}.py`, `tests/test_ulla_core.py`
- 既存未コミット（本作業未接触）: `AUDIT_LOG_NEURO_RSI.md`, `m2_hyper_rsi/run_m2_v15_stage3_confirm.py`, `tests/test_m2_v15_stage3_confirm.py`
- 出力: `sandbox_outputs/ulla_3axis_seed{42,43,44}/results_3axis.json`, `sandbox_outputs/ulla_gate_u1/seed_{42,43,44}.json`, `sandbox_outputs/ulla_gate_u1_v2/{seed_42,seed_43,seed_44,s1200_seed_42,s1200_seed_43,s1200_seed_44}.json`
- 維持: `specs/RFC_ULLA.md`, `data/external_benchmarks/m2_v15_stage3_lcb_v2/lcb_stage3_sealed.json` (`N=250`)

## 決定事項
- `Gate U-0` 3 シード確認（`42,43,44`）完了: 全シード `nan_inf_zero=true`, VRAM `89.556 MiB`。`BP-ULLA-Hybrid` は B1 `final_avg_acc=0.3490 (bwt=-0.0480)`、C1 `h_acc=0.3527 (bwt=-0.0156)` で最良（B2 `post_shift_acc=0.2276` は改善余地）。
- `Gate U-1`（`ulla/m2_sidecar.py`）v2 完了: CPU 固定（VRAM `0 MiB`）、`d_in<=64`、公開信号限定。3 シード平均 `mean=2.2500ms / p95=3.1147ms`（`<5ms` 達成）、`samples=600` accuracy `0.5639->0.5944`（オラクル L-BFGS 上限 `0.700`）、`samples=1200` accuracy `0.6486`、`change_points 9.0->3.0`。
- `Gate U-3`（`ulla/m3_adapter.py`）完了: `m3_partner` 非 import・`Protocol` 疎結合、CPU 固定（`u_goal mean=2.024ms` / `u_fact mean=1.892ms`）、`U_goal`/`U_fact` 4 軸物理分離、ホワイトリスト更新・記号層優先。
- 独立監査 `CONDITIONAL PASS` の MEDIUM 2 件（`candidate_code` 特徴量／ラベル一致化、`allow_direct_triggered_updates=False` 既定ガード）を修正し回帰テスト 2 件追加済み。

## 残タスク
- ULLA 残: 監査 LOW 指摘（任意: `cpu_threads` 既定 `None` / ローカル RNG / `metadata.json` ハッシュ化等）、`Gate U-2`（M2 独立 A/B）、軸 B2 改善または Attention 拡張。
- M2 Stage 3 残タスク: `#` コメント CoT 暴走対策（切詰率 `13/138 = 9.42%`）→ `canary10` 通過 → v2 封印セット `N=250` 本番ラン → 独立再監査 → `G-M2-4`。
- 未コミットファイル（既存 4 ファイル＋`ulla/`・`tests/test_ulla_*.py`）の整理・コミット。
- 不可侵資産・凍結 39 ファイル・不変 3 ファイル・`app/` の無改変維持。

## 既知の地雷・却下案
- `tests/` 実行時は Windows Temp 権限エラー回避のため `--basetemp=sandbox_outputs/.pytest_tmp` を指定する。
- `m2_sidecar` の `samples=600, d_in=64, d_out=4, regimes=2` は等方 64 次元・Regime 1 訓練 180 件の劣決定条件でオラクル上限 `0.700` のため、絶対 `>=0.75` 基準は統計的に不能。

## 次の1手
- 新スレッドで `/ctx-load` 後、M2 Stage 3 残タスク（CoT 暴走対策）、`Gate U-2`、軸 B2 改善、または未コミット整理のいずれかを選択する。
