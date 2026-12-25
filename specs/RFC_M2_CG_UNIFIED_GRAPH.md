# 新 M2 RFC：`RFC_M2_CG_UNIFIED_GRAPH` — 非ラッパー「タスク＋メタ一体」2 階計算グラフ自己改変コア設計

- **ステータス**: `FROZEN (archived at Stage 1 v2 / KC-1 PASS; Stage 4 unexecuted)`（ピボット方針 B により凍結・`m2_hyper_rsi/` は `archive/m2_legacy_v2_to_v15/m2_hyper_rsi/` へ物理隔離済み。`AUDIT_LOG_NEURO_RSI.md` §5.91 参照）
- **上位憲章**: `SPEC_NEURO_RSI.md`（§0 北極星・§0.5 M2 定義・§1 六大禁止逸脱・§2.1 八大構造壁・§3.1 環境制約）
- **根拠記録**: `AUDIT_LOG_NEURO_RSI.md` §5.90（`G-M2-3 = FAIL`）
- **不可侵前提**: 凍結 39 ファイル（`git diff v0.5-step5-pass == 0`）、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）、凍結マニフェスト、`app/`、既存履歴ファイルは無改変

---

## 1. アーキテクチャ概要（不変憲法ハーネス vs 自己書き換え可能グラフ）

本設計は、LLM ラッパーや静的プロンプト最適化から脱却し、**1 階タスク実行フロー（`TaskFlow`）と 2 階メタ改変フロー（`MetaFlow`）を単一の 2 階計算グラフ（`UnifiedGraphModule`）として表現・自己改変する**コアを定義する。

### 1.1 不変憲法ハーネス（Immutable Constitutional Harness）
自己書き換えの対象外であり、常に実行時不変条件と安全境界を強制する。

| モジュール | 責務 |
| :--- | :--- |
| `m2_hyper_rsi/m2_cg/contracts.py` | 不変 `BudgetLedger`、`GraphIR`（`GraphNode`, `GraphEdge`, `Blackboard`, `NodeDelta`）、Track A / Track B 共通 ABI `DomainAdapter` Protocol |
| `m2_hyper_rsi/m2_cg/sandbox.py` | 2 階メタ層 / 1 階タスク層の 2 層 AST 境界検査（`check_meta_ast`, `check_task_ast`）および隔離サブプロセス実行ヘルパ（`run_in_sandbox`） |
| `m2_hyper_rsi/m2_cg/runtime.py` | `GraphIR` 実行エンジン（ホップ上限 `max_graph_hops` 強制、AST 文数ベース MDL 計測、違反遮断） |

### 1.2 自己書き換え可能モジュール（Self-Rewritable `UnifiedGraphModule`）
初期統一グラフ `G_0` は `m2_hyper_rsi/m2_cg/graph_v0.py` として提供され、モジュール全体が `check_meta_ast` に合格する純 stdlib 実装とする。

- **TaskFlow（1 階問題解決フロー）**:
  - `T1_DiagnoseTrace`: タスク入力および直近失敗トレースの診断・特徴抽出
  - `T2_ArchiveSelect`: アーカイブからの親候補・参考戦略の選択
  - `T3_Hypothesize`: 候補解・修正仮説の生成
  - `T4_FalsifyVerify`: 反証・検証（サンドボックス評価結果の解釈と残差計算）
  - `T5_TaskCommit`: 採用判定とタスク状態・アーカイブへの確定反映
- **MetaFlow（2 階グラフ自己改変フロー）**:
  - `M1_MetaDiagnose`: 複数タスク実行履歴からのボトルネック・構造欠陥診断
  - `M2_LineageSelect`: 系統樹（Lineage）からの親グラフ選択
  - `M3_GraphMutator`: 計算グラフ構造・ノード実装の変異提案
  - `M4_ShadowValidate`: 影評価（Shadow Validation）・AST/MDL/予算健全性チェック
  - `M5_PromoteGate`: 統計・MDL・憲法ゲートに基づく昇格判定

---

## 2. 2 層 AST 境界とサンドボックス仕様

### 2.1 2 階メタ層（`check_meta_ast`）
- **厳格純 stdlib ホワイトリスト**:
  `math`, `statistics`, `collections`, `itertools`, `functools`, `heapq`, `bisect`, `ast`, `re`, `json`, `hashlib`, `copy`, `random`, `typing`, `dataclasses`, `difflib`
- **完全禁止**:
  - ホワイトリスト外の全モジュール（`sys`, `os`, `subprocess`, `io`, `pathlib`, `socket`, `ctypes`, `importlib` 等）
  - 危険組み込み関数（`open`, `eval`, `exec`, `compile`, `__import__`, `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `breakpoint`, `input` 等）
  - 一切の dunder（`__*`）識別子・属性参照

### 2.2 1 階タスク層（`check_task_ast`）
- **原則純関数 ABI**: 危険モジュール（`os`, `subprocess`, `socket`, `ctypes`, `importlib`, `shutil`, `pathlib`, `io` 等）、`open` / `eval` / `exec`、`sys.modules` / `sys._getframe`、および dunder 脱出経路を遮断。
- **外部 `stdin` ベンチ互換モード（`allow_safe_sys=True`）**:
  アダプタ側が明示的に許可した場合のみ、`sys` の安全属性（`stdin`, `stdout`, `setrecursionlimit`, `maxsize`）へのアクセスを許可し、それ以外の `sys` 属性（`modules`, `_getframe`, `path`, `exit` 等）を遮断する。

### 2.3 安全実行ヘルパ（`run_in_sandbox`）
- 実行前に AST 境界検査を適用し、違反コードは起動前に遮断する。
- 空の一時作業ディレクトリ、最小化された環境変数、分離モード（`python -I`）、および厳格なタイムアウト付きサブプロセスで実行する。

---

## 3. 予算・MDL・実行不変条件

- **`BudgetLedger`**:
  `max_llm_calls`, `max_output_tokens`, `max_sandbox_evals`, `max_wall_ms_per_task` を一元管理し、いずれかを超過した瞬間に `budget_violations` を計上して `BudgetExceededError` により実行を打ち切る。
- **ホップ上限**: `RuntimeConfig.max_graph_hops` により無限ループ・暴走遷移を遮断する。
- **MDL 計測**: 計算グラフ全体のノード実装およびエッジ条件（`GraphEdge.condition_source`）の AST 文数（`ast.stmt` ノード総数）を合算して MDL 指標として計測し、上限超過・未検証条件または AST 違反を検出した場合は実行前に遮断する。
- **クロスフロー越境禁止**: `GraphIR.validate()` において `task` フローと `meta` フロー間を跨ぐエッジ（`nodes[source].flow != nodes[target].flow`）を構造検証段階で禁止・拒否する。

---

## 4. モデル資格ゲート（Stage 1）

- **VRAM 二重ゲート（凍結 4-bit NF4 推論専用・`torch.no_grad()`, `batch_size=1`, 勾配・オプティマイザ状態ゼロ）**: `Peak Process Allocated <= 6,912 MiB` (6.75 GiB) かつ `Peak GPU Total <= 9,216 MiB` (9.0 GiB)（Pre-run Idle VRAM `<= 1,500 MiB`・終了後 GPU 衛生は据置）
  - 改定根拠: v1 計測バグ（GPU 全体使用量をプロセス上限と比較＋`dtype` 未指定）修正後の Option C 実測値（`peak_process_allocated = 6,344.67 MiB`, `peak_process_reserved = 6,692.00 MiB`, `peak_gpu_total = 8,192.86 MiB`）に基づく。
- **トランケーション率**: `trunc <= 2.0%`
- **ベースライン通過率**: `base_pass ∈ [15%, 65%]`
- **第 1 候補**: `Qwen/Qwen2.5-Coder-7B-Instruct`（4-bit NF4）

---

## 5. 評価プロトコルと段階移行（Stage 0 → 4）

- **Track A**: R3-E → R3-I（非 LLM 構造探索・アルゴリズム改善）
- **Track B**: 純関数コード合成（`N >= 150`）
- **統計検定**: McNemar 検定 / 置換検定 + Holm 多重比較補正（`alpha = 0.01`）
- **段階計画**:
  - **Stage 0（完了）**: RFC 保存 + 不変ハーネス（`contracts.py`, `sandbox.py`, `runtime.py`）+ `G_0`（`graph_v0.py`）+ ユニットテスト
  - **Stage 1（基盤実装完了・実機モデル資格測定は Stage 4 前実施／KC-1 未確認）**: モデル資格ゲート検証基盤および Track A / Track B アダプタ基盤接続（ローカル RTX 3080 実機モデル資格測定は Stage 4 前に実施）
  - **Stage 2（完了）**: 進化ランナー（`run_m2_cg_evolve.py`）・統計評価ハーネス（`run_m2_cg_eval.py`）の基盤実装とハード上限／サーキットブレーカ検証
  - **Stage 3（現行対象）**: Outer 観測拡充（`EvalLeak == 0` 境界）、エッジ条件 2 層 AST/MDL・クロスフロー越境禁止、トポロジー変異オペレータ 6 種、および `MetaFlow`（M1〜M5）本接続＋二重ゲート・ドライラン遮断の実装・検証
  - **Stage 4（次段階）**: 本番統計評価（`N >= 150`, Holm `alpha = 0.01`）および監査確定

---

## 6. 撤退基準（Kill Criteria）

| コード | 条件 |
| :--- | :--- |
| **KC-1** | Stage 1 モデル資格ゲート未達 |
| **KC-2** | `Outer <= 8` で有意な構造進化または性能改善が未達 |
| **KC-3** | カナリア運用ゲート違反・退行の再発 |
| **KC-4** | 本番評価における統計的有意性未達（Holm `alpha = 0.01`） |
| **KC-5** | 憲法違反（不可侵資産改変・AST 境界突破・予算不変条件違反） |
