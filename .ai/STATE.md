# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`, HEAD `14227c7` + M2-v4 公正検証変更あり)
- **現在地（Phase M2-v4 ルール 6 完全準拠検証完遂・`G-M2-3 = NO-GO` 確定）**:
  - `GEMINI.md` ルール 6（人工ハンデ・偽 LOO・静的配列・ヒント注入・未踏分岐・過大評価の禁止）を完全適用し、**Phase M2-v4**（真の 4 分割 CV＋1 歩先 prequential 尤度、強ベースライン `M_0_FAIR`、モダリティ非依存 ABI、無ヒント逐次進化 `run_m2_v4_step.py`、事前登録 4 腕アブレーション）を構築・検証完了（`AUDIT_LOG_NEURO_RSI.md` §5.78、`RFC_M2_HYPER_RSI.md` §8）。
  - 成果物: `sandbox_outputs/m2_v4_evolve/m_best_v4.py`（SHA-12: `37b2c37fc96d`, 156 行, Domain A `R3-H` Train8 で `M_0_FAIR 46.898 -> 54.987 (+8.089)`）。
  - **公式 Holdout 16B 4 腕検証（全腕厳密等予算 `2,304` クエリ・`1,248` 合成・`0` RPC エラー）**:
    - `M_0_FAIR`: `+5.745` / `M_best_v4`: `+9.920`（**`+4.175 pt`, 9W/7L, `p = 0.3023 > 0.01` → `NO-GO`**）
    - アブレーション: `no_active_query = +10.193`（純能動クエリ `-0.273 pt`, `p = 0.8818`）、`no_obs_reweight = +6.984`（純観測重み `+2.936 pt`, `p = 0.4121`）。
  - **確定した層③限界**: 人工ハンデを排除した強ベースライン下では、小規模固定仮説プール上の 2 階重み付け・クエリ選択は OOD 異モダリティで `p < 0.01` を満たさない。
  - **検証・保護**: `verify_invariants.py` PASS（凍結 39・不変 95・`rsi/` 純度無改変）、`.ai/verify.ps1` 1 passed、`tests/test_m2_*.py` 27 passed。

## 決定事項
- ルール 6 厳守により、`G-M2-3` 未達を誠実に **`NO-GO`** と確定し、小規模固定仮説プールでの M2 反復を終了する。

## 次の1手（ユーザー判断待ち）
1. **M2 を「条件付き保留（隔離・prequential・等予算基盤確立、主ゲート未達明記）」として `SPEC_NEURO_RSI.md` §0.5 を改訂し、Phase M3（自律成長 AI パートナー v1：`m3_partner/`）へ進む**。
2. **真の 1 階自由 Python コード生成（ライブ LLM / ローカル 7B）× 2 階自己改変（RFC §3 Stage M2-1 原点回帰）へ再設計する**。
3. **本 M2-v4 公正検証記録をコミットして区切る**。
