# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`, HEAD `ac95cc7` + 未コミット修正あり)
- **現在地（§5.74 独立監査 `NO-GO` → §5.75 M2-v2a/v2b 等評価予算＆コード進化検証 `NO-GO` 確定）**:
  - §5.74 独立監査により、§5.73（`ac95cc7`）の COP `G-M2-3` 合格（`p=0.0017`）が `cop_ood_adapter.py` `op_1` の 8 内部プローブによる **9 倍隠し評価予算バイアス（§1 禁止⑤違反）**、および `m3_partner_adapter.py` の ABI 不整合による誤記であることを検出し、`NO-GO` へ差し戻し。
  - ユーザー指示「1 → 2 一括実行」に基づき、以下を完全修正・1 回限り検証完了（[AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md) §5.74–§5.75、[RFC_M2_HYPER_RSI.md](file:///D:/AI/AGI/specs/RFC_M2_HYPER_RSI.md) §6 記録済）：
    - **公正化修正**: `meta_search_abi.py` に厳密 `eval_budget` / `total_objective_evals` / `consume_extra_eval_cost()` 会計を導入、`cop_ood_adapter.py` の隠し 8 プローブを廃止、`m3_partner_adapter.py` に `load_search_meta_agent_zero_byte` / `M3PartnerSearchBridge` を追加、`code_evolution_domain.py` で 1 階スタンドアロン Python コード進化（0 追加評価・外部 import ゼロ）を実装。
    - **Stage 1（M2-v2a 等評価数 COP Holdout 16, `9,648` vs `9,648` 評価）**: `m_best_v2a.py` (`08a44b031963`) `-0.145 pt` (`p=0.6299`) → `NO-GO`。
    - **Stage 2（M2-v2b 公式 Domain B `R3-I` 1 階コード進化 → 封鎖 Holdout 16B, `453` vs `453` 評価）**: `m_best_v2b.py` (`d37c5f85707f`) が Domain A で単調伸長（`R3-H val 13.18 -> 27.001`）するも、Holdout 16B では `-0.087 pt` (`p=0.9070`)、等評価 COP でも `+0.717 pt` (`p=0.5027`) → `NO-GO`。
  - **確定した層③原理限界**: 等評価予算の匿名演算子選択バンディット ABI では `M_0` を `p < 0.01` で超えるヘッドルームが不足。`RFC_M2_HYPER_RSI.md` §5 に基づき同路線の無意味なリトライを公式停止。
  - **検証・保護**: `.ai/verify.ps1` 1 passed、`tests/test_m2_contract.py` + `tests/test_m2_v2_search.py` 23 passed、凍結 39・不変 95・`rsi/` 純度・GPU 衛生すべて PASS。

## 決定事項
- 匿名演算子バンディット型 M2-v2 は等評価予算下で層③限界と確定し公式損切り（Win32 隔離・AST 憲法・等評価予算会計・`M3PartnerSearchBridge` 基盤のみ継承）。
- 次の一手はユーザー判断待ち：
  1. **真の 2 階能動反証・コード合成アーキテクチャへ転換（M2 再挑戦）**: 匿名演算子選択を捨て、1 階ソルバの「能動反証クエリ生成・実行トレース解析・検証器構成」自体を改変する 2 階ループを設計する。
  2. **Phase M2 を「条件付き保留（基盤確立・主ゲート未達明記）」とし、Phase M3（自律成長 AI パートナー v1）へ先行移行**: `SPEC_NEURO_RSI.md` §0.5 のゲート順序を明示改訂した上で、`m3_partner/`（感性・価値観台帳、硬軟 2 層反証ルータ、待機中自律探求 CLI）の実装へ進む。

## 次の1手
- 上記 2 択のユーザー方針決定後に着手し、今回の是正修正・監査記録（§5.74–§5.75）をコミットする。
