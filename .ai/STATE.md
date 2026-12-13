# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`, HEAD `da53e9f` + §5.77 監査撤回記録あり)
- **現在地（Phase M2-v3 独立監査 `REJECTED / NO-GO`・Phase M3 移行差し止め）**:
  - 独立 `auditor`（`pro`）および強ベースライン対照アブレーション（`M_0_BIC`）により、§5.76（`da53e9f`）の `PASS` 認定を **`REJECTED / NO-GO`** として撤回（`AUDIT_LOG_NEURO_RSI.md` §5.77、`RFC_M2_HYPER_RSI.md` §7）。
  - 検出された 4 大欠陥:
    1. `_loo_ll_trace` が実態 100% インサンプル評価であり、無正則化 MLE の `M_0` に `-10.05 pt` の構造ハンデを与えていた（公平な `M_0_BIC` 対照に対し `M_best_v3` は `+15.622 pt`, `worst = -20.80`, `p = 0.0585 > 0.01` で `G-M2-3` 不合格；純 BALD 効果は `+1.315 pt`, `p = 0.6761`）。
    2. `build_falsifier_meta_prompt` に 4 手法の明示レシピヒントが混入していた（§1 禁止④）。
    3. `run_m2_v3_active_rsi.py` の `_proposer` が `_prompt` を無視して事前手書き 3 候補を順出ししており、`discrete` 分岐も連続 Domain A 進化で未踏だった（§1 禁止②）。
    4. 1 階仮説集合が固定手書きカタログであり、RFC §3 の 1 階コード自己改変ループの 2 階化に未到達（§1 禁止①）。
  - **不変資産保護**: 凍結 39・不変 95・`rsi/` 純度は完全無改変（`PASS`）。

## 決定事項
- ユーザー指示「監査後、pass なら M3」に基づき、監査 `REJECTED` のため **M3 への自動移行は実行せず停止**。

## 次の1手（ユーザー判断待ち）
1. **M2-v3 の 4 大欠陥を根本是正して再検証する**: 真の逐次 prequential / LOO 尤度・公平な `M_0_BIC` ベースライン・無ヒント逐次プロンプト進化（静的配列廃止）・Domain A/B 統一評価で再挑戦する。
2. **M2 の現行限界（真の 2 階自己進化は未達）を公式に「保留／条件付き棚上げ」として `SPEC_NEURO_RSI.md` §0.5 を明示改訂し、Phase M3（自律成長 AI パートナー v1）へ先行移行する**。
3. **本撤回記録（§5.77）のみコミットして区切る**。
