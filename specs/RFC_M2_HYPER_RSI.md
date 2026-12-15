# RFC_M2_HYPER_RSI.md — Phase M2：HyperAgents 型「タスク＋メタ一体」2 階再帰自己改変コア設計・実接続検証 RFC

**ステータス**: `DRAFT -> PROTO READY`（2026-12-10 制定・[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.5 最優先軸 1 準拠）  
**上位憲章**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（§0.5 M1→M4 ロードマップ・§1 6 大ドリフト禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)  
**作業ディレクトリ**: `D:\AI\AGI\m2_hyper_rsi\`（クリーンルーム独立モジュール；既存 `rsi/`・凍結 39・不変 85 資産へ 1 バイトも書き込まない）

---

## 1. 目的と「車輪の再発明」禁止原則

これまでの Phase R3-D〜R3-I（M1）は、1 階タスクエージェント（`agent.py`）を進化させる一方で、**診断トレースの設計・パレートアーカイブ管理・親選定・昇格／非崩壊ガードといった 2 階（メタ自己改変ループ）は毎回人間が手書きしていた（ADAS 型）**。

本 RFC（Phase M2）は、HyperAgents（Meta AI, 2026）および Darwin Gödel Machine（2025）の核心を NEURO-RSI の不変憲法下へ実装し、**「メタ自己改変ロジック自体（`meta_agent.py`）を書き換え可能対象にし、ドメイン A で自己進化したメタ進化器 `M_best` を 0 バイト無改変のまま異種ドメイン B へ実接続して、ライブ進化の効力（到達性能・退行抑止・汎化）を統計的に実証する」** ことを目的とする。

### 既存資産の再利用（新ベンチ作成ゼロ）
- **API・パッチャー・隔離基盤**：[r3d_minimal/r3d_agy.py](file:///D:/AI/AGI/r3d_minimal/r3d_agy.py)、[r3e_multigen/r3e_patcher.py](file:///D:/AI/AGI/r3e_multigen/r3e_patcher.py)、[r3d_minimal/r3d_sandbox.py](file:///D:/AI/AGI/r3d_minimal/r3d_sandbox.py)、[r3i_symbolic/r3i_sandbox.py](file:///D:/AI/AGI/r3i_symbolic/r3i_sandbox.py)
- **ドメイン A（メタ進化の訓練・オフライン実軌跡ドメイン）**：既設 **Phase R3-D / R3-E 離散組合せ最適化**（[r3e_hard_arena.py](file:///D:/AI/AGI/r3e_multigen/r3e_hard_arena.py) ＋ 既存アーカイブ候補群の完全実測ログ）
- **ドメイン B（0 バイト異ドメイン実接続テストドメイン）**：既設 **Phase R3-I 離散記号能動世界モデル**（[train8_sym_worlds.json](file:///D:/AI/AGI/r3i_symbolic/data/train8_sym_worlds.json) `fe6dde4ecb9b` ＋ 完全新規の封鎖 Hold-out 16B）

---

## 2. 不変 ABI：`MetaAgent`（編集可能 2 階）と `DomainAdapter`（不変外側）

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                Immutable Outer Constitutional Harness                   │
│  Win32 Job Object | AST Shield | SHA-256 Lock | Hard API Cap (<= 8)     │
│  429 Circuit Breaker | 100% Prompt Persistence | Zero-Hint / Zero-Leak  │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ calls strictly via ABI                  │ evaluates via
┌───────────────▼───────────────────────┐   ┌─────────────▼───────────────┐
│  Editable 2nd-Order `meta_agent.py`   │   │  Pluggable `DomainAdapter`  │
│  (pure stdlib, <= 600 lines, AST-ok)  │   │  - Domain A: R3-E COP/CSP   │
│  1. diagnose(history, eval_report)    │   │  - Domain B: R3-I SymWorlds │
│  2. select_lineage(archive, history)  │   │  - Future M3: Partner Tasks │
│  3. build_proposal_spec(...)          │   └─────────────────────────────┘
│  4. decide_promotion(...)             │
└───────────────────────────────────────┘
```

### 2.1 `meta_agent.py` の必須 4 関数契約（純標準ライブラリ・`<= 600` 行・ドメイン語彙ゼロ）
1. `diagnose(history: list[dict], eval_report: dict) -> dict`
   - 汎用 `eval_report`（`mean_score`, `per_task: [{anon_id, score, aux_metrics, wall_ms, ok}]`, `crashes`, `timeouts`, `line_count`, `ast_stmts`）と過去履歴から、構造化診断辞書（最弱タスク・悪化タスク・分散・較正／時間制約の異常・履歴比較）を生成する。
2. `select_lineage(archive: list[dict], history: list[dict]) -> dict`
   - アーカイブから変異親 `parent_id` と、長所統合用の踏み石リスト `stepping_stone_ids`（最大 2 件）を選定する。
3. `build_proposal_spec(parent_code: str, diag: dict, stepping_stones: list[dict], domain_contract: str, budget_state: dict) -> str`
   - タスク非依存の変異・統合指示プロンプト本文（`domain_contract` は不変アダプタから注入される中立な I/O 仕様のみ）を構築して返す。
4. `decide_promotion(parent_eval: dict, cand_eval: dict, archive: list[dict], budget_state: dict) -> dict`
   - `{"promote": bool, "archive_stone": bool, "reason": str}` を返す。複雑度ペナルティ（MDL）・退行抑止・パレート非劣解保持のルール自体が **自己書き換え可能** である（ただし憲法上の絶対条件 `ast_ok == True`, `crashes == 0`, `timeouts == 0`, `max_lines` は外側ハーネスが物理強制し、`meta_agent.py` は緩和できない）。

### 2.2 初期ベースライン `meta_v0_greedy.py`（`M_0`）
- 意図的な人工ハンデ（§1 禁止⑤）を避け、**実際に R3-I0 Retry 1 で用いた標準 ADAS ハーネス相当の堅実な初期メタ進化器** とする：
  - `diagnose`：全体平均と各匿名タスクのスコアのみ要約（高度な統計対比・最悪退行分析なし）。
  - `select_lineage`：常に最高平均スコアの単一チャンピオンを親に選定（踏み石・パレート統合なし）。
  - `build_proposal_spec`：標準 SEARCH/REPLACE 依頼＋匿名スコア一覧のみ出力。
  - `decide_promotion`：単純平均スコア＋基本 AST 文数 MDL のみ判定（個別タスク非崩壊ガード・パレート保持なし）。

---

## 3. API 掛け算爆発防止 × 実接続エンドツーエンド効力検証（2 段階プロトコル）

2 階進化で最も危険な罠は「外側ステップ × 内側 API 呼出」の掛け算爆発（壁⑥）と、「オフライン模擬だけで実接続効力を検証しない偽実証」（壁⑧）である。これを以下の厳格な 2 段階で同時解決する。

### Stage M2-0：ドメイン A 実軌跡・オフラインメタ進化（プロトタイプ予備段・外部 API 最大 3 回）
- **評価対象（0 API・CPU のみ）**：ドメイン A（R3-D / R3-E / R3-F2 の既設実候補アーカイブ＋実サンドボックス測定済みスコア表・実 Train 対 実 Hold-out 汎化データ）上で、**多様な疑似進化エピソード（複数シード・既知の過適合罠候補・局所改善踏み石候補・クラッシュ候補を含む実軌跡リプレイ環境）** を構築する。
- **メタ評価指標（0 API・完全決定論）**：`meta_agent` を複数エピソードで走らせ、①**非接触検証分割（Domain A 内の別ファミリー／難化分割）での最終到達スコア**、②**過適合／局所崩壊候補の誤昇格回避率**、③**踏み石アーカイブからの長所統合機会の保全率**、④**`build_proposal_spec` 出力のゼロヒント・診断密度・有効構造率** の複合スコア（`meta_fitness`）を算出する。
- **進化**：`M_0`（`meta_v0_greedy.py`）を親として、`gemini-4-neon-medium` **最大 3 呼出** で `M_0 -> M_1 -> M_2 -> M_best` を自己改変する。
- **位置づけ（厳格）**：M2-0 は「`M_best` が構文・隔離・無ヒント・実軌跡メタ指標で `M_0` を明確に上回ること」を確認する **Fail-Fast 事前ゲート（ルール 5・9）** であり、**M2-0 単独では M2 合格を認めない**。

### Stage M2-1：異種ドメイン B 実接続エンドツーエンド検証（必須合格ゲート・外部 API 計 6 回）
- **目的**：「実際に LLM とサンドボックスへ繋いで効力があるか」を **0 バイト異ドメイン転移** で直接検証する。
- **完全同条件ライブ対決（ドメイン B：[train8_sym_worlds.json](file:///D:/AI/AGI/r3i_symbolic/data/train8_sym_worlds.json) `fe6dde4ecb9b`・共通親 `v_rsi_r1.py` `7ee9fc81fb7b`）**：
  - **ライブ Arm A（固定メタ `M_0` 実接続）**：`M_0` が `gemini-4-neon-medium` を **3 呼出** 駆動して進化させた最終タスクエージェント `A_final`。
  - **ライブ Arm B（進化メタ `M_best` 実接続・0 バイト無改変）**：ドメイン A のみで進化した `M_best` が `gemini-4-neon-medium` を **同一 3 呼出** 駆動して進化させた最終タスクエージェント `B_final`。
- **最終 OOD 審判（外部 API 0 回・3 シード・厳密 $2^{16}$ 両側置換検定）**：
  - `A_final`・`B_final`・`v_classical_sym`・`v_sycophant_sym`・`v_flat_r1`・`v_rsi_r1`（および M1 凍結資産 `v_rsi_i2` 参照値）を、**完全新規の封鎖 Hold-out 16B 記号世界（`holdout16b_sym_worlds_sealed.json`）** で一斉評価する（外部 API 0 回）。

---

## 4. 事前登録 M2 正式合格ゲート（全 4 ゲート必須）

| ゲート | 名称 | 厳密定量基準 |
| :--- | :--- | :--- |
| **G-M2-1** | **憲法・純度・無ヒント** | 凍結 39・不変 85 改変 0。`M_best` 内にドメイン A/B の世界 ID・固有語彙・アルゴリズムヒント 0 件。M2-0 / M2-1 の全プロンプト 100% 永続化・リーク 0・ヒント 0。`gemini-4-neon-medium` のみ使用（`neon-high` 0 回）。 |
| **G-M2-2** | **真の 2 階構造改変（非ラッパー）** | `M_best` が単なる文言変更ではなく、`diagnose` / `select_lineage` / `decide_promotion` の実行可能制御構造を有意に改変（再利用関数増加または明確な分岐・統計判定ロジック獲得）し、実接続で 0 クラッシュ完走すること。 |
| **G-M2-3** | **実接続エンドツーエンド異ドメイン効力** | 未見封鎖 Hold-out 16B（0 API・3 シード）上で、`B_final`（`M_best` 産）が ①クラッシュ 0・タイムアウト 0、②`v_classical_sym` を `p < 0.001` で突破、③**`A_final`（`M_0` 産）を厳密 $2^{16}$ 両側 `p < 0.01`（または平均 `+8.0 pt` 以上かつ退行崩壊 0）で統計的有意に上回る**こと。 |
| **G-M2-4** | **M3 パートナー直結性** | `M_best` が外部ハーネスおよび `DomainAdapter` ABI 経由で 0 バイト無改変のまま M3（自律成長 AI パートナー v1）へインポート・実行可能であること。 |

---

## 5. 損切り・撤退基準（ルール 2）
- **M2-0 で未達**：3 呼出以内に `M_best` が実軌跡オフライン指標で `M_0` を明確に上回らない場合、実装欠陥（インターフェース不備等）かメタ表現力限界かを 2 分類し、M2-1（ライブ 6 呼出）へ進まず即停止する（Fail-Fast）。
- **M2-1 で未達**：実接続ライブ進化で `B_final` が `A_final` を上回らない場合、ルール 10 により `M_best` が生成した実プロンプト・採否ログ・生成コードを全解剖し、最大 1 回のみ設計修正を許容する（無意味な多段リトライ禁止）。

---

## 6. 改訂・監査記録追記（2026-12-13・§5.74–§5.75 独立監査反映）

- **ステータス更新**: `PROTO READY -> BLOCKED / NO-GO（匿名演算子バンディット路線損切り・基盤継承）`
- **§5.74 独立監査**: M2-v2（§5.73）の公式 `G-M2-3` COP 対決（`p = 0.0017`）において `op_1` の 8 内部プローブによる 9 倍評価予算非対称（§1 禁止⑤違反）および `M3PartnerAdapter` ABI 不整合を検出し、`NO-GO` へ差し戻し。
- **§5.75 等評価予算公正化（M2-v2a）＋ 1 階スタンドアロン Python コード進化 Domain B Holdout 16B 検証（M2-v2b）**:
  - `eval_budget` / `total_objective_evals` の機械強制・`op_1` 等コスト化・`M3PartnerSearchBridge` 整合を完了（`tests/test_m2_contract.py` + `tests/test_m2_v2_search.py` 23 passed）。
  - 厳密等評価数下での公式検証結果：
    - `M2-v2a` COP Holdout 16（`9,648` vs `9,648` 評価）: `-0.145 pt` (`p = 0.6299`) → `NO-GO`
    - `M2-v2b` 公式 Domain B `R3-I` 1 階コード進化 → Sealed Holdout 16B（`453` vs `453` 評価）: `-0.087 pt` (`p = 0.9070`) → `NO-GO`
    - `M2-v2b` COP Holdout 16（`9,648` vs `9,648` 評価）: `+0.717 pt` (`p = 0.5027`) → `NO-GO`
  - **確定した層③原理限界**: 匿名黒箱演算子選択バンディット ABI は等評価予算下で単純貪欲 `M_0` に対する有意優位（`p < 0.01`）を生まない。本 §5 撤退基準に基づき匿名演算子バンディット路線の追加リトライを停止し、Win32 隔離・AST 憲法・等評価予算会計・`M3PartnerSearchBridge` 基盤のみ次段へ継承する。

---

## 7. M2-v3 独立監査裁定（2026-12-13・§5.77 `REJECTED / NO-GO` により §5.76 撤回）

- **ステータス更新**: `PASSED / CLOSED -> REJECTED / NO-GO（§5.77 独立監査により §5.76 PASS 撤回・M3 移行差し止め）`
- **§5.76 の記録（撤回対象）**:
  - `m2_hyper_rsi/m2_v3_falsification_abi.py` および `sandbox_outputs/m2_v3_evolve/m_best_v3.py`（`a6640179f004`）が対 `M_0`（無正則化インサンプル MLE）で `+25.674 pt` (`p = 0.004517`) を記録したが、独立監査（§5.77）により以下 4 欠陥が確定し `NO-GO` 差し戻しとなった：
    1. `_loo_ll_trace` が実態インサンプル評価であり、無正則化 MLE の `M_0` に `-10.05 pt` の構造ハンデを与えていた（公平な `M_0_BIC` 対照に対し `M_best_v3` は `+15.622 pt`, `worst=-20.80`, `p = 0.0585 > 0.01` で不合格；純 BALD 効果は `+1.315 pt`, `p = 0.6761`）。
    2. `build_falsifier_meta_prompt` に 4 手法の明示レシピヒントが混入していた。
    3. `run_m2_v3_active_rsi.py` の `_proposer` が `_prompt` を読まず事前手書き 3 候補を順出ししており、`discrete` 分岐も連続 Domain A 進化で未実行だった。
    4. 1 階仮説集合が固定手書きカタログであり、RFC §3 の 1 階コード自己改変ループの 2 階化に未到達。

---

## 8. M2-v4 ルール 6 完全準拠再検証記録（2026-12-13・§5.78 公正検証 `NO-GO`）

- **ステータス**: `FAIR VERIFICATION COMPLETE / G-M2-3 NO-GO（層③限界確定）`
- **是正内容**: 真の 4 分割 CV＋1 歩先 prequential 対数尤度、強ベースライン `M_0_FAIR`（BIC/MDL-BMA＋均一クエリ）、モダリティ非依存 ABI（未踏分岐ゼロ）、ゼロヒント逐次進化（`run_m2_v4_step.py`, 静的配列廃止）、事前登録アブレーション（4 腕完全等予算 `2,304` クエリ・`1,248` 合成回数）を実装・検証。
- **公式結果（`m_best_v4.py` `37b2c37fc96d` 156 行 → 封鎖 Holdout 16B × 3 シード）**:
  - Domain A（`R3-H` Train 8）: `M_0_FAIR` `fitness 46.898` → `M_best_v4` `fitness 54.987 (+8.089)`
  - Domain B（封鎖 `R3-I` Holdout 16B）: `M_0_FAIR = +5.745` vs `M_best_v4 = +9.920`（**`+4.175 pt`, 9 勝 7 敗, 最大退行 `-15.930`, 厳密 $2^{16}$ `p = 0.3023 > 0.01`** → **`NO-GO`**）
  - アブレーション: `no_active_query = +10.193`（純能動クエリ `-0.273 pt`, `p = 0.8818`）、`no_obs_reweight = +6.984`（純観測重み `+2.936 pt`, `p = 0.4121`）。
- **結論**: 人工ハンデを全廃した強ベースライン下では、小規模固定仮説プールに対する 2 階重み付け・クエリ選択は `p < 0.01` に到達しない（層③原理限界）。無意味な反復を停止し、次段方針をユーザー判断へ委ねる。


---

## 9. M2-v5 1 階自由 Python コード生成 × 2 階メタ合成器（2026-12-14・§5.80 `NO-GO`）

- **ステータス更新**: `BLOCKED / NO-GO（Domain A 自由 Python 生成 +30.47 pt 実証、Domain B 封鎖 1D-ARC 転移 0.0% vs 5.56% で G-M2-3 未達）`
- **実測（ローカル `qwen3.5:4b`, `think=False`, `budget=4`, ピーク VRAM `5,319 <= 5,632 MiB`, `equal_budget_verified == True`）**:
  - **Domain A (`list_functions` Train 16 問)**：`M_0_FAIR = 21.875%` → `M_best_v5 (125503828aad) = 52.344% (+30.469 pt)`（Step 2 `44.53%`・Step 3 `47.66%` は退行ガードで棄却）。
  - **Domain B (封鎖 `1D-ARC` 全 9 未知カテゴリ × 2 = 18 問・0 バイト無改変転移)**：`M_0_FAIR = 5.556%`（1/18）vs `M_best_v5 = 0.000%`（0/18、`delta = -5.556 pt`, `p = 1.0`, `72 == 72` LLM/サンドボックス評価完全一致）→ **`G-M2-3 = NO-GO`**。
- **層②・層③要因**: `qwen3.5:4b`（非思考モード `num_predict=320`）が 1D-ARC 空間問題で 0〜5.6% の床に張り付く点（層②）と、Domain A で獲得した即時 0% ピボット戦略が 1D-ARC の反復修正タスクへ負転移した点（層③）。


---

## 10. M2-v5b `qwen3.5:9b` 全層 GPU・多ドメイン訓練検証（2026-12-14・§5.81 `EARLY-STOPPED NO-GO`）

- **実測（`qwen3.5:9b`, `num_gpu=99`, `num_ctx=3072`, `num_predict=512`, `budget=4`, ピーク VRAM `9,756 MiB`）**:
  - **多ドメイン訓練 18 問（`list_functions` 9 + `1D-ARC Train` 9）**：`M_0_FAIR 38.194%` → `Step 2 (b9162a434b01) 40.972% (+2.778 pt, 54 vs 60 calls)`（Step 1 `31.94%`・Step 3 `34.03%` 棄却）。
  - **封鎖 `1D-ARC Holdout` 36 問（9 未知カテゴリ × 4）**：`M_0_FAIR` 36/36 完了 **`30.56%`**（11/36 完遂・層②床張り付き解消）に対し、`M_best_v5b` は 24/36 時点で **`8.33%`**（2/24 完遂、事前箇条書きによる 512 トークン途中切れ多発）となり、ユーザー指示により早期停止 **`NO-GO`** を確定。
- **総括**：単なるプロンプト文面・箇条書き制御の 2 階改変では、強いコード直出力反復ベースライン `M_0_FAIR` を異ドメインで突破できない（層③限界確定）。


---

## 11. M2-v6 非プロンプト実行グラフ＋検証済みスキルライブラリ合成 RSI（2026-12-14・§5.82 `G-M2-3 NOT MET [p=0.0625] / 2-AXIS AUDITOR APPROVED`）

- **アーキテクチャ刷新**：プロンプト文面改変を完全廃止し、全アームがホスト不変 1 階プロンプト（`build_fixed_first_order_prompt`）と厳密同一原始予算（`budget_llm=3`, `budget_eval=16`）を共有。Win32 Job Object 隔離の純 stdlib 2 階モジュール `meta_graph_v6.py`（4 関数 ABI：`init_episode`, `propose_pre_llm_candidates`, `propose_local_repairs`, `on_task_finished`）のみを無ヒント 3 ステップ逐次進化。
- **Stage 1（`1D-ARC Train` 18 問・`qwen3.5:9b`, `num_gpu=99`, `num_ctx=2048`, `num_predict=384`）**：
  - `M_0_FAIR = 44.444%`（`llm=45`, `zero_llm=0`）→ `Step 3 (m_best_v6.py, 765b7d42224a, 318L, mdl=0.0) = 50.000% (+5.556 pt, llm=39, zero_llm=3, lib=4)`。
- **Stage 2（封鎖 `1D-ARC Holdout` 未知 9 カテゴリ × 4 = 36 問・初期ライブラリ空・0 バイト無改変転移・4 アーム比較・`542ff0a3c138`）**：
  - `M_0_FAIR`: `27.778%`（10/36, `llm=96`, `evals=265`, `zero_llm=0`）
  - **`M_best_v6`**: **`41.667%`**（15/36, **`+13.889 pt`, `5 勝 0 敗 31 分`, `llm=75` [-21], `evals=311`, `zero_llm=9`, `lib=7`, `rpc_errors=0`**）
  - `ablation_no_skill_library`: `27.778%`（10/36, `llm=96`, `evals=265` — `M_0_FAIR` と完全一致、スキルライブラリ因果寄与 `+13.889 pt` 実証）
  - `ablation_no_local_repair`: `41.667%`（15/36, `llm=75`, `evals=205`, `1 勝 1 敗 34 分`, `p=1.0`）
- **誠実なゲート判定**：`5 勝 0 敗` の強い正転移と `-21.9%` の LLM 削減を初実証したが、$n=36$ での両側符号反転検定は `paired_signflip_p = 0.0625 >= 0.01` のため事前固定ゲート `G-M2-3`（`p < 0.01`）は未達。独立 2 軸監査（`auditor` / `pro`）は本結果と誠実判定を `APPROVED`。


---

## 12. M2-v8 純 CPU 非 LLM 2 階プログラム合成メタ進化（2026-12-14・§5.83 `G-M2-3 NO-GO / 2-AXIS AUDITOR APPROVED`）

- **目的**：M2-v6 の 51 分レイテンシ問題を解消すべく、GPU 0・API 0 の純 CPU 汎用列コンビネータ DSL（33 演算子・全 4 アーム共有・厳密 `budget_evals = 240`）上で Win32 隔離 2 階メタ合成器 `meta_synth_v8.py` を進化。
- **Stage 1（`list_functions` Train 全 64 問・4 ステップ逐次進化）**：`M_0_FAIR 28.12%`（18/64） / `M_0_UNIFORM_GP 17.19%`（11/64）→ **`m_best_v8.py`（Step 3, `ec37b0a2414d`）`39.06%`（25/64, `+10.94 pt`, `avg_evals: 187.6 → 157.7`）**。
- **Stage 2（封印外部ベンチ全 118 問：`LF Holdout 64 + 1D-ARC Holdout 54`・0 バイト無改変転移・`122.7 秒`・`c42e1c715102`）**：
  - 統合 118 問：`M_best_v8 14.41%`（17/118）vs `M_0_FAIR 13.56%`（16/118, `+0.85 pt`, `1W-0L`, `p=1.0`, `delta_evals=-734`）vs `M_0_UNIFORM_GP 8.47%`（10/118, `+5.93 pt`, `7W-0L`, `p=0.0156`）→ **`G-M2-3 = NO-GO`**（独立 2 軸監査 `APPROVED`）。
- **確定結論（M2-v1〜v8 通算）**：固定カタログ・固定ノブ・固定 DSL の非 LLM 基盤はいずれも表現力天井（層③）に衝突し、チューリング完全な自由 Python スキル合成（M2-v6：`+13.89 pt`, `5W-0L`, `-21.9%` LLM 呼出）のみが未知カテゴリへの質的突破を示した。


---

## 13. M2-v6b 決定論キャッシュ高速化＋封印 1D-ARC 全 54 問決戦（2026-12-14・§5.84 `G-M2-3 NOT MET (p=0.012939) / 2-AXIS AUDITOR APPROVED`）

- **目的**：M2-v6 の 51 分ボトルネックを解消すべく、`LocalOllamaProposer` に `temperature=0.0` 決定論ディスクキャッシュ（キャッシュヒット時も予算カウンタを同一計上）と終端 `stop` 打ち切りを実装し、封印 `1D-ARC Holdout` 全 54 問（未知 9 カテゴリ × 6）で 4 アーム決戦を完遂。
- **Stage 1（`1D-ARC Train` 18 問・4 ステップ無ヒント逐次進化・`f738e0568f33`）**：`M_0_FAIR 27.78%`（5/18, 5 分 41 秒）→ **`m_best_v6.py`（Step 3, `5252560dc9ce`, 316L / 254 AST 文, `mdl=0.0`）`38.89%`（7/18, `+11.11 pt`, `llm: 45 → 39`, `zero_llm=2`, `lib=5`, 38 秒）**。
- **Stage 2（封印 `1D-ARC Holdout` 全 54 問・初期ライブラリ空・0 バイト無改変転移・`919538602d1d`・所要 18 分 4 秒・Peak VRAM 8,694 MiB）**：
  - `M_0_FAIR`：`22.22%`（12/54, `llm=149`, `evals=460`, `zero_llm=0`）
  - **`M_best_v6b`**：**`40.74%`**（22/54, **`+18.52 pt`, `12W-2L-40T`, `p=0.012939`, `llm=114` [-35 / -23.5%], `zero_llm=15`, `lib=9`**）
  - `ablation_no_skill_library`：`20.37%`（11/54, `llm=150` → 対 `M_best_v6b` **`+20.37 pt`, `12W-1L`, `p=0.003418 < 0.01`**）
  - `ablation_no_local_repair`：`29.63%`（16/54, `llm=128`, `zero_llm=9` → 対 `M_best_v6b` **`+11.11 pt`, `6W-0L`, `p=0.03125`**）
- **誠実なゲート判定**：対 `M_0_FAIR` で正答率ほぼ倍増（`+18.52 pt`）・両アブレーションの相乗因果（`+20.37 pt` / `+11.11 pt`）・所要時間 4 倍短縮（全 54 問 18 分）を実証したが、事前固定ゲート `G-M2-3`（対 `M_0_FAIR` `p < 0.01`）には `p = 0.012939` でわずか 0.0029 及ばず未達（敗因 2 問：`1d_mirror_0` の Reflexion 親分岐差、`1d_recolor_cmp_3` の前段評価枠消費による修復枠不足）。独立 2 軸監査（`auditor` / `pro`）は本結果と誠実判定を `APPROVED`。


---

## 14. M2-v9 汎用 Python 関数合成・非プロンプト 2 階実行グラフ RSI（2026-12-14・§5.85 `G-M2-3 NO-GO / 2-AXIS AUDITOR APPROVED`）

- **目的**：1D-ARC 依存の `list[int] -> list[int]` ABI を廃止し、任意 Python 関数＋公開/封印ユニットテストの汎用 ABI（`m2_v9_benchmarks.py`, `m2_v9_general_abi.py`, `run_m2_v9_step.py`）を構築して公式 `MBPP Sanitized`（Train 30）→ 封印 `OpenAI HumanEval`（53）＋ `MBPP Sanitized Test`（60）＝113 問で 0 バイト異ベンチ転移を検証。
- **Stage 1（`MBPP Sanitized Train` 30 問・`qwen3.5:9b`, `num_predict=576`, 4 ステップ無ヒント逐次進化）**：`M_0_FAIR 76.67%`（23/30）→ **`m_best_v9.py`（Step 1, `01dac61de637`, 281L / 228 AST 文, `mdl=0.0`）`80.00%`（24/30, `+3.33 pt`）**。
- **Stage 2（封印 113 問：`HumanEval 53 + MBPP Test 60`・5 アーム同一予算・所要 20 分 55 秒・Peak VRAM 9,576 MiB）**：
  - `M_0_FAIR`：`91.15%`（103/113：`HumanEval 94.34%`〔50/53〕+ `MBPP Test 88.33%`〔53/60〕）
  - `M_best_v9`：`87.61%`（99/113、**`-3.54 pt`, `3W-7L-103T`, `p=0.34375`**）→ **`G-M2-3 = NO-GO`**（独立 2 軸監査 `APPROVED`）。
  - **アブレーション因果特定**：`ablation_no_skill_library = 92.04%`（104/113、`M_0_FAIR` を `+0.88 pt` 上回り `M_best_v9` に対し `+4.42 pt / 6W-1L`）により、敗因 6/7 問が **少数公開アサート下での型署名スキル偽陽性衝突** であると確定。`ablation_no_search_control = 85.84%`（`+1.77 pt / 3W-1L`）で探索木制御自体の正寄与を確認した一方、`M_0_FAIR` が既に 91.15%（残り失敗 10 問のみ）へ飽和しており `p < 0.01` の統計ヘッドルーム不足も確定。


## 15. Phase M2-v10 4 要因直交 $2^4=16$ 完全要因実験（封印時系列 OOD `LeetCodeDataset` 純標準ライブラリ `Medium` 60 課題 — 独立 2 軸監査 `APPROVED` / **`G-M2-3 = NO-GO`**）

- **背景と設計**: §14（M2-v9）の 9B 飽和と 1 例スキル偽陽性を受け、非飽和・純標準ライブラリ・時系列 OOD ベンチ（`newfacade/LeetCodeDataset` `Medium`: Train 20 → カットオフ後封印 Holdout 60、AST 非重複 2 公開／残り隠れ分割）上に 4 直交非プロンプト 2 階機構（**A**: 差分プローブ＋MBR 合意、**B**: 純粋部分関数ヘルパー庫、**C**: ハイブリッド UCB 探索木、**D**: 汎用 Python AST 局所修復）を実装（[m2_v10_benchmarks.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_v10_benchmarks.py), [m2_v10_factorial_abi.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_v10_factorial_abi.py), [run_m2_v10_step.py](file:///D:/AI/AGI/m2_hyper_rsi/run_m2_v10_step.py)）。全 16 アーム同一モデル（`qwen3.5:9b`, `temp=0.0`, `explore_temp=0.45`, `num_predict=768`）・同一不変プロンプト・厳密同一原始予算（`budget_llm=5`, `budget_eval=20`）を事前登録。
- **Stage 1（Train 20 課題・無ヒント逐次 4 ステップ進化）**: `M_0_FAIR` `55.00%`（11/20）→ Step 1 `m_best_v10.py` **`60.00%`（12/20, `fitness=59.770`, `helpers=0`）** 昇格（Step 2〜4 は `60.0%/50.0%/55.0%` で非昇格）。
- **Stage 2（封印 60 課題 × 16 パターン完全要因実験・0 バイト転移・1 時間 29 分 35 秒・`rpc_errors=0`・`timeouts=0`・予算違反 0/960）**:
  - 基準：`0000` (`M_0_BASE`) `30.00%` (18/60) / `0001` (`M_0_FAIR`) `30.00%` (18/60)
  - 最高構成：`0010` (`C` のみ) / `0011` (`C+D`) / `0110` / `0111` ＝ **`33.33%` (20/60, `+3.33 pt`, `2W-0L`)**
  - 全要因 ON：`1111` ＝ **`31.67%` (19/60, vs `0001`: `+1.67 pt`, `2W-1L`, `p = 1.0 >= 0.01`, `llm +51`)** → 事前固定ゲート **`G-M2-3 = NO-GO`**。
  - **4 要因主効果実測**: **Factor C = `+2.50 pt`**（唯一の一貫した正効果）、**Factor A = `-0.83 pt`**（`A×C = -0.83 pt`、入力間不変条件無視のプローブ合意が正当解を上書き）、**Factor B = `0.00 pt`**（全 16 アームで `helpers = 0`・抽出規則過厳格による完全未発火）、**Factor D = `0.00 pt`**（直接修復正答 `0` 問、評価数 3 倍増・`1W-1L` 相殺）。
  - 独立 2 軸監査（`auditor` / `pro`, `d01638d7-cb00-4ad3-8110-d044fd00a3f7`）：**`APPROVED`**（詳細は `AUDIT_LOG_NEURO_RSI.md` §5.86）。


## 16. Phase M2-v11 4 要因直交 $2^4=16$ 完全要因実験（`S*`/`CodeT` 仕様準拠 `TEST_GEN`＋多島確率的 Reflexion＋prelude ヘルパー庫 on 封印 `LeetCodeDataset` `Medium` 60 課題 — 独立 2 軸監査 `APPROVED` / **`G-M2-3 NOT MET (p = 0.021484, timeouts = 2)`**）

- **改修と実行条件**: §15（M2-v10）の監査留保をすべて解消し、[m2_v11_factorial_abi.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_v11_factorial_abi.py)・[run_m2_v11_step.py](file:///D:/AI/AGI/m2_hyper_rsi/run_m2_v11_step.py) で 4 要因を刷新（**A'**: `budget_llm` 内厳密課金の `TEST_GEN`＋正規化 AST 重複排除＋禁止名走査＋MAP 重み付 MBR、**B'**: prelude 対応純粋ヘルパー庫、**C'**: 多島＋確率的 Reflexion クリーン UCB、**D'**: トレース限定外科的 AST 修復）。同一凍結 `manifest_m2_v10_algo.json`・同一共有 solve プロンプト・全 16 アーム同一原始予算（`budget_llm = 8, budget_eval = 24`）で実行。
- **Stage 1（Train 20 課題・無ヒント 4 ステップ進化）**: `M_0_FAIR` `55.00%`（11/20、`budget_llm=5→8` で `+0.00 pt` 停滞）→ Step 3 `m_best_v11.py` **`65.00%`（13/20, `+10.00 pt`, `3W-1L`, `mdl = 0.0`, `tg = 15`, `helpers = 3`, `inj = 3`）** 昇格。
- **Stage 2（封印 60 課題 × 16 パターン・0 バイト転移・2 時間 13 分 20 秒・予算違反 0/960・`rpc = 0`）**:
  - `0000` / `0001`（`M_0_FAIR`）: `30.00%` (18/60) → `0010` (`C'`): `40.00%` (24/60, `llm 275 < 293`) → `0111` (`B'+C'+D'`): `41.67%` (25/60) → **`1111` (全 ON)**: **`43.33%`（26/60, `+13.33 pt`, `9W-1L-50T`, `paired_signflip_p = 0.021484 >= 0.01`, `timeouts = 2`）**。
  - **4 要因主効果・交互作用**：`C' = +12.08 pt`（`drop_C: +15.00 pt / 10W-1L / p = 0.0117`）、`B' = +0.42 pt`（`B'×C' = +2.08 pt`, `drop_B: +3.33 pt / 2W-0L`, `helpers = 9`, `inj = 20`）、`A' = +0.42 pt`（退行ゼロ、`A'×B' = +0.42 pt`, `A'×C' = +0.42 pt`, `drop_A: +1.67 pt / 1W-0L`）、`D' = 0.00 pt`（退行ゼロ）。スイング課題数は M2-v10 の `4/60` → **`11/60`** へ約 2.8 倍拡大。
  - **ゲート判定・監査**：事前固定ゲート `G-M2-3`（`p < 0.01` かつ `timeouts = 0`）はあと 1 敗解消（`step 2` リセット回避）と 2 問の TLE 回避を残し **`NOT MET`**。独立 2 軸監査（`auditor` / `pro`, `170d6a01-d394-4579-a241-ef56a190b81f`）は無条件 **`APPROVED`**（詳細は `AUDIT_LOG_NEURO_RSI.md` §5.87）。


## 17. Phase M2-v12 ストレス計測付 `TEST_GEN`＋進捗認識型リスタート（封印 `LeetCodeDataset` `Medium` 60 課題 × 16 パターン — 独立 2 軸監査 `APPROVED` / **`G-M2-3 NOT MET (M2-v11 完全再現: +13.33 pt, 9W-1L, p = 0.021484, timeouts = 2)`**）

- **改修と検証結果**: [m2_v12_factorial_abi.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_v12_factorial_abi.py)・[run_m2_v12_step.py](file:///D:/AI/AGI/m2_hyper_rsi/run_m2_v12_step.py) でストレス呼び出し＋`elapsed_ms`/`timed_out` 計測（1 課題最大 1 回上限）と `cur_pr > prev_pr` 時 Step 2 延長を実装。Stage 1 で `m_best_v12.py`（60.00%, MDL=0.0）を確定し、Stage 2（封印 60 課題 × 16 パターン、2 時間 16 分 23 秒、独立キャッシュ）で **M2-v11 の全 16 アーム正答率（`0001=30.00%` → `1111=43.33%`, `+13.33 pt`, `9W-1L`, `p=0.021484`, 主効果 `C'=+12.08pt`, `B'×C'=+2.08pt`）を小数第 4 位まで完全再現**。
- **対象 3 課題の未達原因確定**：① 1 敗（`lc_find-the-power-of-k-size-subarrays-ii`）は `step 0→1` が `0%→0%` 同値のため進捗判定が未発火、② TLE #1（`lc_find-the-lexicographically-largest-string-from-the-box-i`）は `step 6` 遅発で `TEST_GEN` 自体が未実行（`tg=0`）、③ TLE #2（`lc_minimum-time-to-break-locks-i`）は切替先 `llm_step_7` も指数 TLE。独立 2 軸監査（`auditor` / `pro`, `282ac908-7592-4614-8a5f-e7397d6dde15`）は無条件 **`APPROVED`**（詳細は `AUDIT_LOG_NEURO_RSI.md` §5.88）。
