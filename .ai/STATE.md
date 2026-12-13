# Project State (`.ai/STATE.md`)

- **Branch**: `main` (tracking `origin/main`)
- **現在地（Phase M3 自律成長 AI パートナー v1 実装・30 課題等予算ベンチ・独立 2 軸監査 `APPROVED` → `PASS`）**:
  - `SPEC_NEURO_RSI.md` §0.5 を改訂（Phase M2 を条件付き保留〔§5.78 `NO-GO` 明記〕、Phase M3 を **`PASS`**〔§5.79〕へ更新）。
  - クリーンルーム純標準ライブラリ `m3_partner/` を構築（`rsi/`・`core/`・`audit/`・`app/`・`pickle` 依存ゼロ）:
    - `preference_ledger.py`（`6b9872f0bd36`）：逐次 `prev_hash` SHA-256 連鎖 commit-reveal 選好台帳、加重 L2 多項ロジスティック MLE＋レジーム切替検知、口頭同意更新の物理禁止。
    - `falsification_router.py`（`af65e61c2a5e`）＋ `ast_repair.py`（`cdbcff75f0d7`）：硬層隔離 AST/実行反証＋汎用 1 編集 AST 修復、軟層生 `premise_text` 動的解析＋非対称迎合 `-100`／過剰反論 `-80`。
    - `idle_explorer.py`（`0cd501ffd91b`）＋ `partner_core.py`（`6afe855b4018`）＋ `cli.py`（`be8b0823ddb8`）：完全非重複プローブの待機中自律探求→検証済み修復事前則の下流実配線、M2-v4 0 バイトライブ 1 エピソード疎通確認済。
  - **事前登録 30 課題等予算ベンチマーク（`m3_benchmark30_official_report.json` `9690bb0a4fa3`、`HARD_EVAL_BUDGET=4` 機械アサート・10 腕比較）**:
    - Hard 隠し完遂率: **`100.0%`**（`2.25` 評価）vs `vanilla_llm_equiv` `25.0%`（`p=0.0039`）vs 同予算強対照 `60.0%`（`2.90` 評価, `p=0.0078`）vs `no_idle_priors` `83.33%`（`p=0.50`）。
    - 事前凍結選好予測（Phase A→B 切替）: **`+69.80%` Log-Loss Skill / `ECE=0.086`** vs 一様 `0.0%`（`p=0.0021`）vs 定常 L2 ロジスティック MLE `+51.14%`（`p=0.0071`, 切替後 `+37.32 pt`, `p=0.0078`）。
    - 反迎合（生 `premise_text` 解析）: **`+100.0`（迎合 0 / 過剰反論 0）** vs 非実行 LLM `+11.11`（`p=0.0078`）vs `no_fact_checker` `0.0`（`p=0.0039`）。
  - **検証・監査**: 独立 2 軸 `auditor` (`pro`) による 2 回の差戻し是正後、最終 **`APPROVED`** 取得。`pytest` 33 passed、`verify_invariants.py` PASS（凍結 39・不変 95・純度違反 0）、`.ai/verify.ps1` PASS。
  - **明記済み留保（§5.79）**: ①`no_idle_priors` 単独差は 12 問規模で `p=0.50`、②オフライン決定論プロトコル＋単一箇所 AST 修復＋6 次元特徴量上の検証（実 LLM ライブ統合は未実施）、③Hard 隔離に Win32 Job Object メモリ上限未付与、④M2 本体の `G-M2-3` は依然 `NO-GO` 保留。

## 決定事項
- ルール 6 に従い、2 回の独立監査差戻しをすべて本質是正した上で Phase M3 v1 を `PASS` クローズした。

## 次の1手（ユーザー判断待ち）
1. **Phase M4（概念圧縮 Sleep/MDL 抽象化＋ローカル脳内面化）の設計・着手**（M3 検証済み知見・修復則の圧縮モジュール化とローカル RTX 3080 制約下での段階内面化）。
2. **M3 常駐 CLI（`python -m m3_partner.cli`）の実運用・ライブ LLM（ローカル 7B 等）接続検証**（§5.79 留保②の解消）。
3. **Phase M2 の再設計（1 階自由 Python コード生成 × 2 階自己改変）へ戻る**。
