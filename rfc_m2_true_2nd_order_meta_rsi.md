# RFC_M2_TRUE_2ND_ORDER_META_RSI.md — Phase M2 原点回帰：真の 2 階再帰自己改善コア（`hyper_rsi/`）設計仕様書

**ステータス**: `DRAFT (PRE-RUN AUDIT PENDING)`（2026-12-25 JST 制定）  
**上位憲章**: `SPEC_NEURO_RSI.md`（§0 北極星・§0.5 M2 最優先軸 1・§1 6 大ドリフト禁止・§2.1 8 大構造壁・§3.1 実機環境制約）  
**起点監査記録**: `AUDIT_LOG_NEURO_RSI.md` §5.97（`AUD-20261225-01`・`AUD-20261225-02`・`AUD-20261224-03`）および §5.90（`G-M2-3 = FAIL`）  
**配置予定**: `D:\AI\AGI\specs\RFC_M2_TRUE_2ND_ORDER_META_RSI.md` / 実装先 `D:\AI\AGI\m2_hyper_rsi\hyper_rsi\`（クリーンルーム独立モジュール）  
**不可侵前提**: 凍結 39 ファイル差分 `0`（`git diff v0.5-step5-pass == 0`）、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）無改変、既存凍結マニフェスト・`app/` 無接触、`pickle`/`torch.save`/`torch.load` 絶対禁止、0 バイト異ドメイン転移、厳格等計算量会計。

## 1. 制定背景：過去系統の失敗構造と本 RFC の設計転換点

ローカル系統の直近監査（`AUDIT_LOG_NEURO_RSI.md` §5.97）および先行 M2-v1〜v15（§5.74〜§5.90）の実測から、従来の路線が詰まった構造的原因は以下の 4 点に確定している。

1. **戦略のズレ（`AUD-20261225-02`）**: 直近のローカル `v6 -> v6.1 -> v6.2` は「極小合成 MLP の 1 階オンライン最適化式（`prog_update`）の進化」へ逸脱しており、`SPEC_NEURO_RSI.md` §0.5 が定義する「診断・探索・反証・スキル抽出という**メタ手順そのもの**の自己書き換え（2 階再帰）」から外れていた。
2. **学習率・計算量交絡とゼロ寄与（`AUD-20261225-01`）**: `v6.1` の見かけの勝利（3/4 勝）は `max_step_scale=2.0` による実質 2 倍学習率の交絡であり、交絡除去後の `v6.2` は `BP_RMSProp_BestLR` に `0/4` 敗北、ライブラリ寄与（`GT_vs_GT_nolib`）もゼロ、3 シード中 2 シードがライブラリ放棄へ崩壊した。
3. **固定枠・プロンプト調整の表現力天井（M2-v1〜v15, §5.90）**: プロンプト文面変更（v5/v5b）やステップ表制御（v12/v15）は標準多島 Reflexion（`mi_refl_s55`: `92/250`）を突破できず、また `qwen3.5:4b` のコメント暴走による出力切詰（`10.54%`）が運用ゲートを連続破壊した。
4. **自己言及閉包（§3.2）の未検証とアーカイブ破壊リスク（`AUD-20261224-03`）**: 実機 RTX 3080 検証（`G-M4-4`）および自己言及閉包が未完了のまま残っている。また先行する 7 ヘッド構造閉包実験（§3.2 v2）では、アーカイブ採否関数（`ev_accept`）まで自己書き換え対象に含めると 3 シード中 2 シードがエリートアーカイブを破壊・凍結した一方、`ev_accept` を単調保持で固定し変異演算子とリスタート戦略を進化させた系統は安定収束した。

本 RFC はこれら 4 点を構造的に封鎖するため、**「単調エリート保持と予算会計を不変憲法へ固定し、診断・系統選択・変異スケジューリング・反証プローブ生成・スキル抽出・自己言及改変計画の 6 メタ手順フックそのものを自由 Python コードとして自己書き換えする」** 真 2 階再帰コア（`hyper_rsi/`）を事前登録する。

## 2. アーキテクチャ：不変憲法ハーネス × 6 フック 2 階メタ手順コア

既存 `m2_hyper_rsi/m2_cg/` の 2 層 AST 境界・予算台帳および `m2_pure_host.py` の最小 3 プリミティブ隔離思想を継承し、不変領域と自己書き換え領域を物理分離する。

```text
+-----------------------------------------------------------------------------+
|            Immutable Constitutional Harness (`hyper_rsi/harness/`)          |
|  - BudgetLedger (llm_calls, output_tokens, sandbox_evals, wall_ms, cu)      |
|  - MonotonicEliteArchive (INVAR: ev_accept is constitutional, non-editable) |
|  - TwoLayerASTGuard (check_meta_ast + check_task_ast + contamination scan)  |
|  - Win32JobSandbox (512/1024 MiB, ActiveProcessLimit=1, python -B -X utf8 -I)|
|  - ProposerIsolationVerifier (transcript tool_call_count==0, SHA-256 lock)  |
|  - Raw Primitives ONLY: llm_call(), eval_public(), sandbox_run()            |
+-------------------------------------+---------------------------------------+
                                      | strict JSON-Lines IPC / ABI
+-------------------------------------v---------------------------------------+
|     Editable 2nd-Order Meta-Procedure Core (`meta_core.py`, pure stdlib)    |
|     <= 500 lines | AST-stmt MDL gated | zero domain vocabulary              |
|     1. diagnose_failures(trace_history, task_view) -> DiagReport            |
|     2. select_search_lineage(archive_view, diag, budget) -> LineagePlan     |
|     3. schedule_mutation_ops(lineage, diag, budget) -> MutationPlan         |
|     4. design_falsification_probes(cand_code, task_view, diag) -> Probes    |
|     5. extract_and_gate_skills(verified_episodes, skill_lib) -> SkillPatch  |
|     6. meta_self_rewrite_plan(meta_history, outer_eval) -> RewriteTarget    |
+-----------------------------------------------------------------------------+
```

### 2.1 不変憲法ハーネス（書き換え絶対禁止）

| モジュール | 責務と物理強制ルール |
| :--- | :--- |
| `harness/budget.py` | 全アーム共通の `BudgetLedger`（`budget_llm`, `budget_eval`, `max_output_tokens`, `max_wall_ms`, `compute_units`）を強制し、超過時は即遮断・`budget_violations` 計上。キャッシュヒット時も同一課金する。 |
| `harness/archive.py` | **単調エリート保持則（`MonotonicEliteArchive`）**：現最良エリート（厳密検証通過済）の削除・劣化上書き・空化を物理禁止する。`meta_core.py` はアーカイブの読み取りと踏み石候補の提案のみ行い、昇格受理の安全境界を緩和できない。 |
| `harness/ast_guard.py` | 2 階メタ層は純 stdlib ホワイトリスト（`math`, `statistics`, `collections`, `itertools`, `functools`, `heapq`, `bisect`, `ast`, `re`, `json`, `hashlib`, `copy`, `random`, `typing`, `dataclasses`, `difflib`）のみ許可。危険組み込み・dunder 参照・ドメイン名／過去バージョン名／封印スコア語（コメント・文字列含む）を機械拒絶する。 |
| `harness/sandbox.py` | `eval_public`・`sandbox_run`・隠れ審判の 3 箇所を同一の Win32 Job Object 隔離ヘルパ（`ActiveProcessLimit=1`, `KILL_ON_JOB_CLOSE`, `python -B -X utf8 -I`）で実行し、`prelude + test_imports + prelude_extra + code` の結合順を完全一致させる。 |
| `harness/isolation.py` | Outer Proposer の物理隔離検証器。履歴ゼロの新規実行主体のみを許可し、ログから `tool_call_count == 0`、入力プロンプト SHA-256 一致、出力コード SHA-256 一致（親補筆 0 バイト）を機械アサートする。 |

### 2.2 自己書き換え対象 `meta_core.py` の 6 構造フック契約

`meta_core.py` は単一モジュール（純 stdlib・`<= 500` 行・`ast_stmts <= 320` 無ペナルティ、超過時 MDL ペナルティ）として以下 6 関数を実装する。ドメイン固有語彙・タスク ID・解法レシピの直書きは AST 監査で即拒絶する。

| フック関数 | 入力 | 出力（JSON シリアライズ可能辞書） | 2 階自己書き換えで進化する本質的能力 |
| :--- | :--- | :--- | :--- |
| `diagnose_failures` | `trace_history`, `task_view` | `failure_classes`, `bottleneck_axes`, `stagnation_score`, `recommended_focus` | 失敗トレース（型不一致・境界誤り・TLE・AST 拒絶）の構造分類と原因仮説化 |
| `select_search_lineage` | `archive_view`, `diag`, `budget_left` | `parent_id`, `stepping_stone_ids` (最大 2), `restart_flag` | パレート踏み石の選定、停滞時の多島分岐・リスタート制御 |
| `schedule_mutation_ops` | `lineage`, `diag`, `budget_left` | `op_sequence`, `temperature`, `stop_fence`, `prompt_structure_spec` | 探索／修復／分解の演算子配分と予算配分（プロンプト文面直書きではなく構造仕様） |
| `design_falsification_probes` | `cand_code`, `task_view`, `diag` | `probe_scripts`（`audit_sandbox_script_ast` 準拠）, `priority` | 公開テスト通過後の隠れエッジケース・境界極値・計算量劣化（TLE）の自律反証 |
| `extract_and_gate_skills` | `verified_episodes`, `skill_lib` | `candidate_helpers`, `gate_criteria`, `evict_ids` | 再現性検証・偽陽性フィルタ付きの部分関数スキル抽出と MDL 圧縮（`meta_state <= 64 KiB`） |
| `meta_self_rewrite_plan` | `meta_history`, `outer_eval` | `target_hooks`, `failure_diagnosis`, `edit_constraints` | **§3.2 自己言及閉包フック**：自らの 1〜5 番フックの欠陥を特定し、次世代メタ改変の焦点を規定する |

## 3. §3.2 自己言及閉包（Self-Referential Closure）プロトコル

`AUD-20261224-03` で未検証と指摘された自己言及閉包を、本 RFC の必須ゲート（`G-M2-CL`）として明文化する。

1. **閉包の厳密定義**: 2 階メタ手順コア $M_t$ は、1 階タスク集合 $\mathcal{T}$ を解くだけでなく、**「メタ手順コード $M$ 自体を改善する探索問題」** を同一の `DomainAdapter` 形式で受け取ったとき、自身の `diagnose_failures`・`select_search_lineage`・`schedule_mutation_ops`・`meta_self_rewrite_plan` を用いて $M_t \to M_{t+1}$ を生成・選別できなければならない。
2. **安全境界（非崩壊保証）**: 自己改変の最終採否（`MonotonicEliteArchive`）と AST・予算検証は不変ハーネスが物理強制する。したがって $M_t$ が誤った改変計画を出しても、アーカイブ退行や憲法破壊は構造的に発生しない。
3. **5 世代自己適用テスト（`G-M2-CL` 合格条件）**:
   - 3 独立シードで $M_0 \to M_1 \to M_2 \to M_3 \to M_4 \to M_5$ の 5 世代連続自己適用を実行する。
   - 全 3 シードで ① AST/憲法違反 `0`、② アーカイブ退行 `0`、③ 同一計算予算下の未見メタ課題（Domain A の別ファミリー分割）で $M_5$ が $M_0$ を平均上回り、かつ 3 シード中 1 シードも機能崩壊（スキル抽出／反証フックの完全停止・ゼロ出力化）を起こさないことを必須とする。

## 4. 強対照群・反交絡プロトコル（`AUD-20261225-01` 再発防止）

ローカル `v6.1 -> v6.2` の学習率交絡および M2-v15 §5.89 の弱対照（`temp=0.0` 固定）の失敗を二度と繰り返さないため、以下の対照群とアブレーションを事前固定する。全アームは **完全に同一の凍結ホスト・原始予算（`budget_llm`, `budget_eval`, `compute_units`）・1 階モデル・キャッシュ課金規則** を共有する。

| アーム名 | 役割 | 厳密仕様（人工ハンデゼロ） |
| :--- | :--- | :--- |
| **`M_0_FAIR_MI_REFL`** | 主強ベースライン（標準多島 Reflexion） | M2-v15 §5.90 で最強だった標準多島確率的 Reflexion（`mi_refl_s55` 相当：停滞 2 回または TLE で別島リスタート／確率的 Reflexion 切替、公開 100% 通過で即停止）。 |
| **`M_0_ORACLE_TUNED`** | 反交絡オラクル対照（`BestLR` 相当） | `M_0_FAIR_MI_REFL` の固定ハイパーパラメータ（探索温度・停滞閾値・リスタート頻度）を Domain A 上で事前グリッド最適化した最強固定メタ対照。ハイパーパラメータ調整だけの偽優位を撃墜する。 |
| **`M_BEST_2ND_ORDER`** | 提案 2 階メタ手順コア | Domain A のみで自己進化した `meta_core.py` を **0 バイト無改変** で Domain B へ投入。 |
| **`NO_LLM_PURE_SEARCH`** | 非 LLM 参照対照（`SPEC §1 禁止②`） | Track A では決定論／局所探索ベースライン、Track B では純 CPU 構文修復・探索対照を併記し、LLM 暗記力依存を分離する。 |
| **`ABL_NO_SKILL`** | アブレーション①（`GT_vs_GT_nolib` 相当） | `M_BEST_2ND_ORDER` から `extract_and_gate_skills` のみ無効化（同一予算上限、スキル注入ゼロ）。 |
| **`ABL_NO_PROBE`** | アブレーション② | `M_BEST_2ND_ORDER` から `design_falsification_probes` のみ無効化（`sandbox_run` 呼出時は同一予算課金で `DisabledError` 返却）。 |
| **`ABL_NO_CLOSURE`** | アブレーション③ | `meta_self_rewrite_plan` を固定 `M_0` に置換して進化させたメタコアとの比較（§3.2 閉包の純寄与分離）。 |

## 5. 既存凍結ベンチの再利用と 0 バイト異ドメイン転移計画

`SPEC_NEURO_RSI.md` §0.5 に従い、新規の合成ミニパズルは一切作成せず、既凍結マニフェスト資産のみを使用する。

| トラック | 訓練・Dev（Domain A） | 0 バイト異ドメイン封印評価（Domain B） | 役割と開封規則 |
| :--- | :--- | :--- | :--- |
| **Track A（非 LLM 構造探索・CPU 0 円）** | `r3e_multigen/data/train4_hard.json`（離散組合せ最適化） | `r3i_symbolic/data/holdout16b_sym_worlds_sealed.json`（離散記号能動世界モデル・3 シード） | Stage 2 先行検証（API 0 円・GPU 0 で 6 フック進化と §3.2 閉包を最速検証） |
| **Track B（1 階自由コード合成・RTX 3080）** | `data/external_benchmarks/m2_v10_algo/manifest_m2_v10_algo.json` 内 Train 24 問 ＋ Dev 16 問（`leetcode_train_mh.json` `0..39`） | 同マニフェスト内の**完全未接触 120 問**（`evalplus_mbppplus_sealed.json` `0..79` ＋ `leetcode_test_mh_sealed.json` Medium `60..99`、既接触 `0..59` は完全除外） | 本番統計ゲート（Stage 3 Dev 通過後に **1 回限り開封**、敗因を見て改修→再走を厳禁） |

※クラウド並行実験で厳格反証を通過した 1 階継続学習最適化コア（`v11`）は、本 RFC の 2 階メタ手順評価（Track A / B）へ混入させず、別枠の 1 階参照資産として隔離管理する。

## 6. ローカル RTX 3080 実機ゲート（`G-M4-4`）と段階実行計画（Stage 0 → Stage 4）

`AUD-20261224-03` で残存している RTX 3080 実機検証と `AUD-20261222-01` の切詰再発を、Stage 1 の先行ゲートで完全に塞ぐ。

### 6.1 実機ハードウェア・運用衛生契約（`G-M4-4`）

- **VRAM 上限（`SPEC §3.1` 厳守）**:
  - 既定（学習・一般推論）: `Peak Process Allocated VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`
  - 凍結 4-bit NF4 推論専用例外（`torch.no_grad()`, `batch_size=1`, 勾配・オプティマイザ状態ゼロ、`Qwen/Qwen2.5-Coder-7B-Instruct` 等）: `Peak Process Allocated <= 6,912 MiB`、`Peak GPU Total <= 9,216 MiB`
- **排他 GPU 衛生**: 実行前後に `unload_all_ollama_models()` で `ollama ps == 0.0 MiB` を確認。終了後に `nvidia-smi --query-compute-apps` の `python.exe` GPU プロセス `0` 件、サブプロセス前後 VRAM 差分中央値 `<= 32 MiB`。
- **切詰・構文衛生（`AUD-20261222-01` 再発防止）**: 1 階モデルの `#` コメント CoT 暴走を防ぐため、Stage 1 資格ゲートで **出力切詰率 `trunc <= 2.0%`** および **ベースライン通過率 `base_pass ∈ [15%, 65%]`** を必須化し、`stdin` 課題における安全 `sys` 属性（`stdin`, `stdout`, `setrecursionlimit`, `maxsize`）の許可をアダプタ契約で明示する。

### 6.2 段階実行計画（各 Stage 終了時に必ず停止・監査提出）

| Stage | 対象と実施内容 | 通過条件（次段移行ゲート） |
| :--- | :--- | :--- |
| **Stage 0** | 本 RFC の独立監査 `APPROVED`、不変ハーネス（`harness/`）＋初期 `M_0` 骨格＋単体テスト実装 | 凍結 39 差分 `0`、AST 遮断・単調アーカイブ・予算強制・Proposer 隔離検証の単体テスト全 PASS。 |
| **Stage 1** | ローカル RTX 3080 実機モデル資格測定（`G-M4-4`：候補 `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4、Dev 16 問） | VRAM 規定内、終了後 GPU プロセス `0`、差分 `<= 32 MiB`、`trunc <= 2.0%`、`base_pass ∈ [15%, 65%]`。未達時は即停止（`KC-1`）。 |
| **Stage 2** | Track A（CPU 0 円）での 6 フック 2 階進化＋§3.2 5 世代自己適用テスト（3 シード） | `G-M2-CL` 全 3 シード PASS（退行 `0`・違反 `0`・機能崩壊 `0`）、`R3-I` 0 バイト転移で `M_0_FAIR` に対し非劣化以上。 |
| **Stage 3** | Track B Domain A（Train 24 問）での物理隔離 Outer 進化（**ハード上限 `<= 8` 呼出**・連続 2 回エラーで即停止）＋ Domain A Dev 16 問 Fail-Fast 検証 | 全ステップ `isolation_verified == True`、`M_best` が Dev 16 問で `M_0_FAIR_MI_REFL` および `M_0_ORACLE_TUNED` の双方を上回り、`trunc <= 2.0%`。未達時は Stage 4 へ進まず停止（`KC-3`）。 |
| **Stage 4** | Track B 封印 Domain B 120 問の **1 回限り開封** 本番評価（全 4 腕＋3 アブレーション、0 バイト転移）＋独立 2 軸監査 | 全 5 ゲート（`G-M2-1`〜`G-M2-5`）達成で M2 正式 `PASS`。未達時は即撤退・ログ凍結（同一封印セットでの再走厳禁）。 |

## 7. 事前登録 正式合格ゲート（`G-M2-1` 〜 `G-M2-5`）と撤退基準

### 7.1 正式合格ゲート（全 5 項目必須）

| ゲート | 名称 | 厳密定量基準 |
| :--- | :--- | :--- |
| **`G-M2-1`** | 憲法・純度・物理隔離 | 凍結 39・不変 3・凍結マニフェスト改変 `0`。`meta_core.py` の汚染語・ドメイン語彙 `0`。全 Outer ステップで `tool_call_count == 0`・入出力 SHA-256 完全一致・`EvalLeak == 0`。 |
| **`G-M2-2`** | 真の 2 階構造改変＋§3.2 閉包 | 6 フックのうち `>= 2` フックで実行可能制御構造が有意に進化（単なる数値・文言調整は不可）し、5 世代自己適用閉包ゲート `G-M2-CL` を 3/3 シード PASS すること。 |
| **`G-M2-3`** | 封印異ドメイン統計的有意突破 | 封印 Domain B 120 問（0 バイト転移）にて、`M_BEST_2ND_ORDER` が **`M_0_FAIR_MI_REFL` と `M_0_ORACLE_TUNED` の双方に対し McNemar 正確両側検定＋Holm-Bonferroni 補正 `p_holm < 0.01`**、かつ `timeouts == 0`・`trunc <= 2.0%` を達成。さらに `ABL_NO_SKILL` または `ABL_NO_PROBE` に対し正の因果寄与（`b > c`）を実証すること。 |
| **`G-M2-4`** | 実機 RTX 3080 衛生（`G-M4-4`） | 全実機ランで VRAM 上限・`ollama ps == 0.0 MiB`・終了後 GPU プロセス `0`・VRAM リーク `<= 32 MiB`・`rpc_errors == 0` を 100% 遵守すること。 |
| **`G-M2-5`** | M3 パートナー直結性 | `M_BEST_2ND_ORDER` が `DomainAdapter` ABI 経由で 0 バイト無改変のまま `m3_partner/` へインポート・実行可能であること。 |

### 7.2 撤退基準（Kill Criteria）

| コード | 即停止・撤退条件 |
| :--- | :--- |
| **`KC-1`** | Stage 1 で RTX 3080 実機モデル資格ゲート（VRAM・`trunc <= 2.0%`・`base_pass ∈ [15%, 65%]`）を満たすローカルモデルが確認できない。 |
| **`KC-2`** | Stage 2 の §3.2 5 世代自己適用テストで、1 シードでもアーカイブ退行・AST 違反・フック機能崩壊（ゼロ出力化）が発生する。 |
| **`KC-3`** | Stage 3 の `Outer <= 8` 呼出以内で、Domain A Dev 16 問において `M_0_ORACLE_TUNED` を上回る `M_best` が得られない。 |
| **`KC-4`** | Stage 4 の封印 120 問（1 回開封）で `M_0_FAIR_MI_REFL` または `M_0_ORACLE_TUNED` に対し `p_holm >= 0.01`（非有意・敗北）、または全アブレーションがゼロ／負寄与。 |
| **`KC-5`** | 憲法違反（凍結 39 改変・AST 境界突破・予算不変条件違反・Proposer 隔離違反・封印セット再走）が 1 件でも発生。 |

## 8. 実装構成案と独立監査チェックリスト

### 8.1 最小クリーンルーム構成（`m2_hyper_rsi/hyper_rsi/`）

- `m2_hyper_rsi/hyper_rsi/harness/budget.py`（不変 `BudgetLedger`）
- `m2_hyper_rsi/hyper_rsi/harness/archive.py`（不変 `MonotonicEliteArchive`）
- `m2_hyper_rsi/hyper_rsi/harness/ast_guard.py`（2 層 AST 境界＋汚染語走査）
- `m2_hyper_rsi/hyper_rsi/harness/sandbox.py`（Win32 Job Object 隔離＋3 箇所同一 prelude 配線）
- `m2_hyper_rsi/hyper_rsi/harness/isolation.py`（Proposer 物理隔離 SHA-256 検証器）
- `m2_hyper_rsi/hyper_rsi/meta_v0_fair.py`（初期強ベースライン `M_0_FAIR_MI_REFL`：6 フック実装）
- `m2_hyper_rsi/hyper_rsi/closure_runner.py`（§3.2 5 世代自己適用テスト `G-M2-CL`）
- `m2_hyper_rsi/hyper_rsi/run_stage1_qualify.py`（RTX 3080 モデル資格・`G-M4-4` 検証）
- `m2_hyper_rsi/hyper_rsi/run_stage3_evolve.py`（隔離 Outer 進化＋Dev Fail-Fast）
- `m2_hyper_rsi/hyper_rsi/run_stage4_sealed.py`（封印 120 問 1 回開封本番評価）
- `tests/test_hyper_rsi_stage0.py`（Stage 0 不変条件・隔離・単調保持・AST 破壊テスト）

### 8.2 ローカル独立監査（Step 0 事前設計監査）確認項目

1. **SPEC §0.5 整合性**: 自己書き換え対象が 1 階重み・最適化式ではなく 6 つの 2 階メタ手順フックであり、かつ `MonotonicEliteArchive` の憲法固定によって §3.2 崩壊を防いでいるか。
2. **反交絡の十分性**: `M_0_ORACLE_TUNED` および `ABL_NO_SKILL` / `ABL_NO_PROBE` / `ABL_NO_CLOSURE` の設定に人工ハンデや予算非対称が存在しないか。
3. **隔離・リークゼロ**: `m2_v10_algo` 封印 120 問（既接触 60 問除外）の 1 回開封契約、および `ProposerIsolationVerifier` の `tool_call_count == 0` 検証に抜け穴がないか。
4. **RTX 3080 実機妥当性**: `G-M4-4` の VRAM 上限（`5,632 MiB` / 凍結 4-bit NF4 推論例外 `6,912 MiB` / `Peak GPU Total <= 9,216 MiB`）と `trunc <= 2.0%` ゲートが `SPEC §3.1` と矛盾していないか。
5. **撤退基準の厳格性**: `KC-1`〜`KC-5` が事後緩和の余地なく機械判定可能になっているか。
