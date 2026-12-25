# RFC_M2_TRUE_2ND_ORDER_META_RSI.md — Phase M2 原点回帰：真の 2 階再帰自己改善コア（`hyper_rsi/`）正式設計仕様書

**ステータス**: `DRAFT v1.1 (PRE-RUN AUDIT RE-REVIEW READY)`（2026-12-25 JST 補訂：`AUD-20261225-05..10` 解消）  
**上位憲章**: `SPEC_NEURO_RSI.md`（§0 北極星・§0.5 M2 最優先軸 1・§1 6 大ドリフト禁止・§2.1 8 大構造壁・§3.1 実機環境制約・§3.2 不変カーネル・既存再利用資産）  
**起点監査記録**: `AUDIT_LOG_NEURO_RSI.md` §5.97（`AUD-20261225-01`・`AUD-20261225-02`・`AUD-20261224-03`）、§5.99（`AUD-20261225-05..10`）および §5.90（`G-M2-3 = FAIL`）  
**配置先**: `D:\AI\AGI\specs\RFC_M2_TRUE_2ND_ORDER_META_RSI.md`  
**実装先**: `D:\AI\AGI\hyper_rsi\`（クリーンルーム完全独立パッケージ・旧 `m2_hyper_rsi/` および `archive/m2_legacy_v2_to_v15/` 非依存）  
**基本設計方針**: **「最低限の憲法制約のみを物理固定し、学習・認知構造・探索・自己改変のすべてを最大限に自由化する」**  
**不可侵前提**: 凍結 39 ファイル差分 `0`（`git diff v0.5-step5-pass == 0`）、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）無改変、既存凍結マニフェスト・`ulla/gate.py`・`app/` 無接触、`pickle`/`torch.save`/`torch.load` 絶対禁止、0 バイト異ドメイン転移、厳格等計算量会計、`hitl_interventions == 0`。

---

## 1. 制定背景：過去系統の失敗構造と本 RFC の設計転換点

ローカル系統の直近監査（`AUDIT_LOG_NEURO_RSI.md` §5.97）および先行 M2-v1〜v15（§5.90）の実測から、従来路線が詰まった構造的原因は以下の 4 点に確定している。

1. **戦略のズレ（`AUD-20261225-02`）**: 直近のローカル `v6 -> v6.1 -> v6.2` は「極小合成 MLP の 1 階オンライン最適化式（`prog_update`）の進化」へ逸脱しており、`SPEC_NEURO_RSI.md` §0.5 が定義する「診断・探索・反証・スキル抽出・自己改変という**メタ手順そのもの**の自己書き換え（2 階再帰）」から外れていた。
2. **学習率・計算量交絡とゼロ寄与（`AUD-20261225-01`）**: `v6.1` の見かけの勝利（3/4 勝）は `max_step_scale=2.0` による実質 2 倍学習率の交絡であり、交絡除去後の `v6.2` は `BP_RMSProp_BestLR` に `0/4` 敗北、ライブラリ寄与もゼロ、3 シード中 2 シードがライブラリ放棄へ崩壊した。
3. **人間固定枠・プロンプト調整の表現力天井（M2-v1〜v15, §5.90）**: プロンプト文面変更（v5/v5b）、ステップ表制御（v12/v15）、および人間が事前設計した固定フック枠は、標準多島 Reflexion（`mi_refl_s55`: `92/250`）を突破する新しい計算グラフの創発を構造的に阻害する。また `qwen3.5:4b` のコメント暴走による出力切詰（`10.54%`）が運用ゲートを連続破壊した。
4. **自己言及閉包（本 RFC §4.1 `G-M2-CL`）の未検証と安全床の分離不足（`AUD-20261224-03`）**: 実機 RTX 3080 検証（`G-M4-4`）と 2 階自己改変の自己言及閉包が未完了のまま残っている。また先行閉包実験では、探索中の退行探索まで禁止すると局所解へ固定化される一方、最良検証済個体の保全（安全床）まで書き換え可能にするとエリート崩壊が起きた。

本 RFC はこれら 4 点を根本解決するため、**従来の 6 フック固定枠と過小な構造天井（320 文ハード拒絶等）を完全廃止**し、**「4 原始プリミティブ不変憲法ハーネス（物理・安全・安全床のみ固定） × 3 エントリポイント自由形式 `hyper_agent.py`（`init_state`, `solve_task`, `improve_self`）」** による真の 2 階再帰自己改善コア（`D:\AI\AGI\hyper_rsi\`）を事前登録する。

---

## 2. アーキテクチャ：最低限の憲法制約 × 最大限の自由領域

不変憲法ハーネス（`hyper_rsi/harness/`）は物理安全・予算・隔離・安全床のみを強制し、戦略・認知構造・探索・自己改変のロジックを一切持たない（`HOST-ADAS NO-GO` の構造的封鎖）。

```text
+---------------------------------------------------------------------------------+
|         Immutable Constitutional Harness (`hyper_rsi/harness/`)                 |
|  [Physical & Safety Constitution ONLY — Zero Strategy / Zero Search Logic]      |
|  - BudgetLedger         : llm_calls, output_tokens, sandbox_evals, wall_ms, cu  |
|  - Win32JobSandbox      : 512/1024 MiB, ActiveProcessLimit=1, python -B -X utf8 -I |
|  - EvaluationLedger     : Append-only immutable eval record (EvalLeak == 0)     |
|  - BestVerifiedCheckpointer : Constitutional safety floor (best verified snap)  |
|  - ASTSafetyBoundary    : Pure stdlib + zero dangerous builtins/dunders/leaks   |
|  - ProposerIsolationVerifier : tool_call_count==0, SHA-256 lock, HITL==0        |
|                                                                                 |
|  Exposed 4 Raw Primitives ONLY:                                                 |
|    1. llm_call(prompt, params)                  [1st-order raw LLM, budgeted]   |
|    2. eval_public(candidate_code, task_view)    [public judge in Win32 Job]     |
|    3. sandbox_run(script, inputs, limits)       [isolated probe/tool exec]      |
|    4. outer_llm_call(prompt, params) / eval_candidate_agent(code, split_view)   |
|       [physically isolated Outer Proposer & budgeted Domain-A/meta evaluator]   |
+---------------------------------------+-----------------------------------------+
                                        | Strict JSON-Lines / Minimal ABI
+---------------------------------------v-----------------------------------------+
|     Freely Self-Modifying 2nd-Order Agent (`hyper_agent.py`, pure stdlib)       |
|     [Maximum Freedom: internal functions, cognition, search, archive, skills,   |
|      temporary regression / stepping stones, prompts, self-rewrite strategy]    |
|                                                                                 |
|     3 Minimal Entrypoints ONLY:                                                 |
|       1. init_state(meta_config) -> agent_state                                 |
|       2. solve_task(task_view, agent_state, primitives)                         |
|            -> (candidate_solution, agent_state, solve_telemetry)                |
|       3. improve_self(current_code, meta_history, eval_ledger_view,             |
|                       meta_state, primitives)                                   |
|            -> (proposed_code, meta_state, meta_telemetry)                       |
+---------------------------------------------------------------------------------+
```

### 2.1 最低限の憲法制約 vs 最大限の自由領域（境界の明文化）

| 区分 | 憲法固定（不変ハーネスが物理強制・書き換え絶対禁止） | 自由化（人間固定を撤廃し `hyper_agent.py` へ全面開放） |
| :--- | :--- | :--- |
| **資産・永続化** | 凍結 39 ファイル差分 `0`、不変 3 ファイル・凍結マニフェスト・`ulla/gate.py`・`app/` 無接触。`pickle` / `torch.save` / `torch.load` 絶対禁止（JSON / `safetensors` のみ）。 | `agent_state`・`meta_state` の内部スキーマ、スキル表現・圧縮形式、エピソード記憶の保持・忘却アルゴリズム。 |
| **実行隔離** | Win32 Job Object 隔離（`ActiveProcessLimit=1`, `KILL_ON_JOB_CLOSE`, `python -B -X utf8 -I`, メモリ・時間制限）。純 stdlib ホワイトリスト＋危険組み込み／dunder 参照の機械拒絶。 | `hyper_agent.py` 内の自由な内部関数構成、クラス設計、認知パイプライン、動的反証プローブ生成、局所探索・分解・修復ループ。 |
| **計算量・公平性** | `BudgetLedger` による全アーム同一の原始予算上限（`budget_llm`, `budget_eval`, `max_output_tokens`, `max_wall_ms`, `compute_units`）。キャッシュヒット同一課金、超過即遮断。 | 予算内での探索／修復／反証／リスタートへの計算配分比率、停止条件、温度・サンプリング制御。 |
| **評価・リーク防止** | `EvalLeak == 0`（封印 Domain B の物理遮断、汚染語・ドメイン名・封印スコア語の AST 文字列／コメント走査）。`ProposerIsolationVerifier` による `tool_call_count == 0`・履歴ゼロ・入出力 SHA-256 完全一致・`hitl_interventions == 0` の機械アサート。 | 1 階プロンプト構築ロジック、失敗診断分類、2 階メタ改変プロンプト設計、`improve_self` の探索・変異戦略。 |
| **アーカイブ・安全床** | **追記専用 `EvaluationLedger`**（評価結果の改ざん・削除禁止）＋ **`BestVerifiedCheckpointer`**（厳密検証通過済みの最良個体スナップショットを物理保全する安全床）。 | 探索中のアーカイブ管理、多島／QD／踏み石選択、**一時退行の許容**（`hyper_agent.py` は安全床を壊さずに非単調探索や一時退行経由の跳躍を自由に実行可能）。 |
| **コード規模上限** | 暴走・DoS 防止の緩い安全上限のみ（例: `<= 2,500` 行・`meta_state <= 256 KiB`・実行タイムアウト）。**6 フック固定枠や 320 文ハード拒絶等の過小な構造天井は設けない。** | 表現の複雑さ・モジュール分割・制御構造の深さ（無意味な肥大化は予算・実行時間・検証通過率と `G-M2-EMERGE` 実発火検証により自然淘汰）。 |

### 2.2 4 原始プリミティブ不変憲法ハーネス仕様

| プリミティブ / モジュール | 責務と物理強制ルール |
| :--- | :--- |
| `llm_call(prompt, params)` (`harness/primitives.py`) | 1 階ローカルモデルへの生推論呼出。`BudgetLedger` で呼出数・出力トークン・壁時計を厳格課金（キャッシュヒット時も同一課金）。`EvalLeak` 走査を全出力プロンプトへ強制適用。 |
| `eval_public(candidate_code, task_view)` (`harness/sandbox.py`) | 公開テスト／Domain A 目的関数の評価。Win32 Job Object 隔離＋統一 prelude 配線で実行し、構造化結果（通過数・例外行・実行時間）を返却。 |
| `sandbox_run(script, inputs, limits)` (`harness/sandbox.py`) | エージェントが自律生成した反証プローブ・エッジケース検証・純 CPU 探索スクリプトを、`eval_public` と同一の Win32 Job Object 隔離ヘルパで実行。予算課金対象。 |
| `outer_llm_call(prompt, params)` / `eval_candidate_agent(code, split_view)` (`harness/outer.py`) | `improve_self` 専用プリミティブ。`outer_llm_call` は親スレッド・ワークスペースから物理隔離されたステートレス専用バックエンド（ツール権限・ファイルアクセスゼロ）経由でのみ呼出し、`ProposerIsolationVerifier` により `tool_call_count == 0` 機械強制（ツール定義空固定＋応答メタデータ検証）・`EvalLeak == 0` 走査・全入出力 100% 追記専用 JSONL 永続化（`outer_calls_audit.jsonl`）・入出力 SHA-256 完全一致を物理強制する。`eval_candidate_agent` は候補 `hyper_agent.py` を AST 安全境界検証後に Domain A（またはメタ課題）のみで評価し、`EvaluationLedger` へ追記・`BestVerifiedCheckpointer` を更新する（封印 Domain B へのアクセス経路は物理的に存在せず、また評価対象候補へ渡す `primitives` では `outer_llm_call` と `eval_candidate_agent` を物理無効化し再帰的 Outer 呼出を `RecursiveOuterCallError` で即遮断する）。 |

### 2.3 3 エントリポイント `hyper_agent.py` 契約・入出力スキーマ・Step 0 配線アサート

`hyper_agent.py` は単一モジュール（純 stdlib ホワイトリスト: `math`, `statistics`, `collections`, `itertools`, `functools`, `heapq`, `bisect`, `ast`, `re`, `json`, `hashlib`, `copy`, `random`, `typing`, `dataclasses`, `difflib`）として以下 3 関数のみを必須 ABI として公開する。`improve_self` 実行時は AST 検証済みソースの隔離コンテキスト上でのみ動作し、ハーネス内部状態・ファイルシステム・ネットワーク・封印データへの直接参照を物理遮断する。

1. `init_state(meta_config: dict) -> dict`: 初期 `agent_state`（JSON シリアライズ可能）を生成。
2. `solve_task(task_view: dict, agent_state: dict, primitives: PrimitivesABI) -> tuple[str, dict, dict]`: 1 階タスクを解き、`(candidate_solution, updated_agent_state, solve_telemetry)` を返す。
3. `improve_self(current_code: str, meta_history: list[dict], eval_ledger_view: list[dict], meta_state: dict, primitives: PrimitivesABI) -> tuple[str, dict, dict]`: 自身のソースコード `current_code` と評価台帳・メタ履歴を入力とし、`outer_llm_call` / `eval_candidate_agent` / `sandbox_run` を自由に駆使して次世代候補コード `(proposed_code, updated_meta_state, meta_telemetry)` を生成する。

#### 2.3.1 入出力辞書・4 プリミティブ返却スキーマ（固定契約）

| オブジェクト | 必須キー・型仕様 |
| :--- | :--- |
| **`task_view`** (`dict`) | `task_id: str`, `domain: str`, `prompt: str`, `entry_point: str`, `io_mode: Literal["leetcode_solution", "standalone_func", "track_a_problem"]`, `public_tests: list[dict]`, `time_limit_ms: int`, `memory_limit_mb: int`, `metadata: dict`（封印テスト・正解・封印スコア語は物理除外） |
| **`eval_ledger_view`** (`list[dict]`) | 各要素: `entry_id: str`, `generation: int`, `candidate_sha256: str`, `split_name: str`, `pass_rate: float`, `passed_count: int`, `total_count: int`, `trunc_rate: float`, `timeouts: int`, `compute_units: float`, `ast_novelty_count: int`, `is_best_verified: bool`, `timestamp_utc: str` |
| **`meta_history`** (`list[dict]`) | 各要素: `generation: int`, `parent_sha256: str`, `child_sha256: str`, `accepted_as_best: bool`, `score_before: float`, `score_after: float`, `failure_summary: dict[str, int]`, `meta_telemetry: dict` |
| **`solve_telemetry`** (`dict`) | `llm_calls: int`, `output_tokens: int`, `eval_public_calls: int`, `sandbox_run_calls: int`, `state_reads: int`, `state_writes: int`, `restarts: int`, `refutation_fixes: int`, `wall_ms: float`, `stop_reason: str` |
| **`meta_telemetry`** (`dict`) | `outer_llm_calls: int`, `candidate_evals: int`, `sandbox_probes: int`, `ast_diff_nodes: int`, `control_flow_novelty: int`, `temporary_regression: bool`, `wall_ms: float`, `decision_reason: str` |
| **`llm_call(...)` 返却** (`dict`) | `text: str`, `finish_reason: str`, `truncated: bool`, `prompt_tokens: int`, `output_tokens: int`, `wall_ms: float`, `cache_hit: bool`, `billed_cu: float` |
| **`eval_public(...)` 返却** (`dict`) | `passed: bool`, `passed_count: int`, `total_count: int`, `error_type: str \| None`, `error_line: int \| None`, `stderr_tail: str`, `wall_ms: float`, `timed_out: bool` |
| **`sandbox_run(...)` 返却** (`dict`) | `ok: bool`, `stdout: str`, `stderr: str`, `exit_code: int`, `wall_ms: float`, `timed_out: bool`, `peak_mem_mb: float` |
| **`outer_llm_call(...)` 返却** (`dict`) | `text: str`, `prompt_sha256: str`, `response_sha256: str`, `tool_call_count: int`, `eval_leak_clean: bool`, `isolation_verified: bool`, `output_tokens: int`, `wall_ms: float` |
| **`eval_candidate_agent(...)` 返却** (`dict`) | `valid_ast: bool`, `ast_error: str \| None`, `pass_rate: float`, `passed_count: int`, `total_count: int`, `trunc_rate: float`, `timeouts: int`, `ledger_entry_id: str`, `best_verified_updated: bool`, `compute_units: float` |

**Step 0 配線・ハーネス凍結機械アサート（実装前必須）**:
- `solve_telemetry` / `meta_telemetry` / `eval_ledger_view` / `meta_history` および 4 プリミティブ返却辞書の全必須キーが型一致・非 `None`・非ダミーであり、下流の `improve_self` および監査ログで実際に消費されていることを Stage 0 単体テストで機械アサートする（欠落・未消費は `WIRING FAIL`）。
- **ハーネス SHA-256 貫通凍結アサート**: Stage 0 完了時に `hyper_rsi/harness/*.py` 全ファイルの SHA-256 マニフェスト（`harness_manifest.sha256.json`）を確定し、Stage 1〜4 の全ラン開始前・終了後に自動照合する（1 バイトでも不一致があれば即 `HARNESS_TAMPERED` → `KC-5`）。

---

## 3. 反劣等コピー論証（Step 0 Gate 3）

バニラ商用 LLM／IDE や最強固定メタ対照（`M_0_FAIR_MI_REFL` / `M_0_ORACLE_TUNED`）は、同一の 1 階基盤モデル上では人間が固定した単一探索ループ（例: 固定回数の Reflexion＋固定リスタート閾値）しか実行できない。本設計は、同一の 1 階モデル・同一の原始計算予算の下で、**実行時サンドボックス検証（`sandbox_run`）・失敗構造に応じた探索グラフの自律書き換え・エピソード横断の状態／スキル蓄積・および `improve_self` 自身の 2 階自己改変**を獲得する点において構造的に異なる。この優位性は、封印異ドメイン 120 問（0 バイト転移）における `M_0_FAIR_MI_REFL` および `M_0_ORACLE_TUNED` 双方に対する McNemar 正確両側検定＋Holm-Bonferroni 補正 `p_holm < 0.01`、および `G-M2-EMERGE`（4 条件すべて）の達成によって反証可能に検証される。

---

## 4. 自己言及閉包ゲート（`G-M2-CL`）および創発実質性ゲート（`G-M2-EMERGE`）

### 4.1 自己言及閉包ゲート（`G-M2-CL`、`SPEC §0.5` 2 階自己改変の閉包検証）

1. **定義**: 世代 $t$ の `hyper_agent.py`（$M_t$）は、`M_t.improve_self(...)` を自身へ適用することで次世代 $M_{t+1}$ を生成する。探索中の一時退行や非単調な踏み石遷移は `hyper_agent.py` の自由判断として許容し、安全床 `BestVerifiedCheckpointer` と追記専用 `EvaluationLedger` のみを不変憲法ハーネスが保全する。
2. **5 世代自己適用テスト合格条件（厳密 3 独立シード `[101, 202, 303]`）**:
   - 全 3 シード（`seed ∈ [101, 202, 303]`）で $M_0 \to M_1 \to M_2 \to M_3 \to M_4 \to M_5$ を連続実行する。
   - ① AST 安全境界突破・憲法違反 `0`（探索中の候補コードが AST チェックで実行前拒絶される事象は安全機構の正常動作として扱い、安全床・憲法違反とは区別する）、② `BestVerifiedCheckpointer` 安全床破損 `0`、③ 同一計算予算下の未見メタ課題（Domain A の別ファミリー分割）で $M_5$ が $M_0$ を平均上回り、かつ全 3 シード中 1 シードも機能崩壊（空コード・定数返却・全候補拒絶による世代更新不能・`improve_self` 停止）を起こさないこと。

### 4.2 創発・自己改変実質性ゲート（`G-M2-EMERGE` — 4 条件すべて必須）

単なるプロンプト文言変更や定数チューニング（`if`-ラッパー偽進化）を機械的に排除するため、以下 4 条件を必須ゲートとする。

| 条件 | 名称 | 厳密定量・機械検証基準 |
| :--- | :--- | :--- |
| **EMERGE-1** | **AST 制御構造新規性 `>= 2` ＋ 実発火（ダミー分岐排除）** | `M_0_SEED` から `M_BEST_HYPER`（または $M_5$）への AST 差分において、定数・文字列リテラル変更およびダミー制御構造（`if True:` / `if False:`・定数条件・死分岐・恒真分岐・未使用関数）を除いた**新規の実行可能制御構造**（分岐・反復・再帰・新規内部関数・動的反証／探索ループ等）が `>= 2` 箇所創発し、実行トレースカバレッジ上で**全箇所が実発火（`exec_count > 0`、新規分岐は評価ラン全体で両方向または異経路発火）し、出力または状態更新へデータフロー到達**していること。 |
| **EMERGE-2** | **2 階自己改変の厳密優位** | 自己改変機構を進化させた **`M_5.improve_self`** が、同一の初期シード・同一の Outer 呼出回数・同一原始計算予算下において、`improve_self` の AST 正規化ハッシュを初期固定した **`ABL_FROZEN_META`** を厳密に上回ること（`score(M_5.improve_self) > score(ABL_FROZEN_META)`）。 |
| **EMERGE-3** | **メタ行動テレメトリ定量転換** | `M_0_SEED` と `M_BEST_HYPER`（および $M_0 \to M_5$）の間で、`solve_telemetry` / `meta_telemetry` の主要行動指標のうち**少なくとも 2 指標**で定量閾値を満たすこと：① `sandbox_run` 活用タスク比率が `>= +15%pt` 増加（または `0% -> >= 15%`）、② `state_reads + state_writes > 0` の状態活用タスク比率が `>= +20%pt` 増加、③ 反証後修正（`refutation_fixes > 0`）比率または停止理由・リスタート遷移分布の差が Total Variation Distance `TVD >= 0.15`（または両側 Mann-Whitney U 検定 `p < 0.05`）。 |
| **EMERGE-4** | **隔離 0 違反** | 全世代・全呼出において `ProposerIsolationVerifier` 違反 `0`（`tool_call_count == 0`, 入出力 100% JSONL 永続化＋SHA-256 完全一致）・`EvalLeak == 0`・再帰 Outer 呼出 `0`・`budget_violations == 0`・`hitl_interventions == 0` であること。 |

---

## 5. 強対照群・反交絡・アブレーションプロトコル（7 対照群）

`AUD-20261225-01`（学習率交絡）および M2-v15 §5.89（弱対照）の再発を完全に封鎖するため、以下の全アームは **完全に同一の凍結ハーネス・原始予算（`budget_llm`, `budget_eval`, `compute_units`）・1 階モデル・キャッシュ課金規則** を共有する。

| アーム名 | 区分 | 厳密仕様（人工ハンデゼロ） |
| :--- | :--- | :--- |
| **`M_BEST_HYPER`** | 提案 2 階自己改変エージェント | Domain A のみで自己進化した `hyper_agent.py` を **0 バイト無改変** で Domain B へ投入。 |
| **`M_0_SEED`** | 最小初期シード | `hyper_agent.py` の出発点（最小の `init_state`, `solve_task`, `improve_self` 骨格）。進化純増の基準点。 |
| **`M_0_FAIR_MI_REFL`** | 主強ベースライン（標準多島 Reflexion） | M2-v15 §5.90 で最強だった標準多島確率的 Reflexion（`mi_refl_s55` 相当：停滞 2 回または TLE で別島リスタート／確率的 Reflexion 切替、公開 100% 通過で即停止）。 |
| **`M_0_ORACLE_TUNED`** | 反交絡オラクル対照（`BestLR` 相当） | `M_0_FAIR_MI_REFL` の固定ハイパーパラメータを Domain A のみ（Train 24 問で探索・Dev 16 問で最良 1 点選定、封印 Domain B 接触ゼロ）上で事前登録 9 点グリッド（`temperature ∈ {0.0, 0.2, 0.4}` × `stagnation_limit ∈ {1, 2, 3}`、`max_islands = 3` 固定）から最適化した最強固定メタ対照。ハイパーパラメータ調整だけの偽優位を撃墜する。 |
| **`ABL_FROZEN_META`** | アブレーション①（2 階改変凍結） | `M_0_SEED` の `improve_self` 関数定義（AST 正規化ハッシュ `improve_self_ast_sha256`）を全世代不変に凍結し、`solve_task` / `init_state` のみを改変対象としつつ、提案群と**完全に同一の Outer 呼出回数・原始予算配分**（`budget_llm`, `budget_eval`, `outer_calls`, `compute_units`）で進化させる対照。`G-M2-EMERGE` 条件 2（`M_5.improve_self > ABL_FROZEN_META`）の直接検証対象。 |
| **`ABL_NO_SANDBOX_RUN`** | アブレーション②（反証実行遮断） | `M_BEST_HYPER` から `sandbox_run` プリミティブのみ無効化（呼出時は同一予算課金で `DisabledError` 返却）。自律反証・実行時検証の純寄与を分離。 |
| **`ABL_STATELESS`** | アブレーション③（状態蓄積遮断） | `M_BEST_HYPER` の `agent_state` / `meta_state` をエピソード間・世代間で毎回初期化。状態・スキル蓄積の純寄与を分離。 |
| **`NO_LLM_PURE_SEARCH`** | 非 LLM 参照対照（`SPEC §1 禁止②`） | Track A では決定論／局所探索ベースライン、Track B では純 CPU 構文修復・探索対照を併記し、LLM 暗記力依存を分離する。 |

---

## 6. 凍結ベンチ再利用・Track B ABI 統一・0 バイト異ドメイン転移計画

`SPEC_NEURO_RSI.md` §0.5 に従い、新規の合成ミニパズルは作成せず、既存凍結マニフェスト資産のみを使用する。

| トラック | 訓練・Dev（Domain A） | 0 バイト異ドメイン封印評価（Domain B） | 開封・転移規則 |
| :--- | :--- | :--- | :--- |
| **Track A（非 LLM 構造探索・CPU 0 円）** | `r3e_multigen/data/train4_hard.json`（離散組合せ最適化） | `r3i_symbolic/data/holdout16b_sym_worlds_sealed.json`（離散記号能動世界モデル・厳密 3 シード `[101, 202, 303]`） | Stage 2 先行検証（API 0 円・GPU 0 または 1 セッション `<= 8` Outer 呼出以内で自由自己改変・`G-M2-CL`・`G-M2-EMERGE` を最速検証） |
| **Track B（1 階自由コード合成・RTX 3080）** | `data/external_benchmarks/m2_v10_algo/manifest_m2_v10_algo.json` 内 `leetcode_train_mh.json`（総 327 問中 `Medium` 222 問 / `Hard` 105 問）に対し **`difficulty == "Medium"` フィルタを適用** した先頭 40 問（Train 24 問 `Medium 0..23` ＋ Dev 16 問 `Medium 24..39`、`Hard` 除外） | 同マニフェスト内の**完全未接触 120 問**：`evalplus_mbppplus_sealed.json` 先頭 80 問（`0..79`）＋ `leetcode_test_mh_sealed.json`（実測総 177 問中 **`Medium` 100 問** / `Hard` 77 問）の **`difficulty == "Medium"` フィルタ後 `60..99`**（残り 40 問、既接触 `0..59` の 60 問は完全除外） | Stage 3 Dev 通過後に **1 回限り開封**（0 バイト転移、敗因を見て改修→再走を厳禁） |

### 6.1 Track B ABI 統一契約（2 実 ABI モード × 3 箇所同一 prelude 配線）

- `eval_public`、`sandbox_run`、および封印 Domain B の隠れ審判（`sealed_judge`）の **3 箇所すべて** を、`hyper_rsi/harness/sandbox.py` の単一 Win32 Job Object 隔離ヘルパ経由で実行し、実データセットの 2 つの ABI モードごとにコード結合順を 3 箇所で完全一致させる（旧 `stdin` 契約は本ベンチマークでは不使用のため廃止）：
  1. **LeetCode モード（`io_mode == "leetcode_solution"`）**: `class Solution:` 定義＋`entry_point` メソッド呼出。結合順は **`LEETCODE_STDLIB_PRELUDE + prelude_extra + code`** で 3 箇所完全一致。
  2. **EvalPlus MBPP+ モード（`io_mode == "standalone_func"`）**: 単体 `def <entry_point>(...):` 定義＋関数直接呼出。結合順は **`test_imports + prelude_extra + code`** で 3 箇所完全一致。
- 両モードについて、3 箇所の結合文字列ハッシュおよび実行結果が完全一致することを Stage 0 単体テストで機械アサートする（不一致・配線ズレは即 `WIRING FAIL`）。

---

## 7. 実機 RTX 3080 制約（`SPEC §3.1`）・Outer 配分・所要時間見積・段階計画

### 7.1 ハードウェア・運用衛生契約（`G-M4-4` / `SPEC §3.1`）

- **VRAM 上限（`SPEC §3.1` 厳守）**:
  - **既定（学習・一般推論）**: `Peak Process Allocated VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、`Pre-run Idle VRAM <= 1,500 MiB`
  - **凍結 4-bit NF4 推論専用例外**（`torch.no_grad()`, `batch_size=1`, 勾配・オプティマイザ状態ゼロ、`Qwen/Qwen2.5-Coder-7B-Instruct` 等）: **`Peak Process Allocated <= 6,912 MiB`、`Peak GPU Total <= 9,216 MiB`、`Pre-run Idle VRAM <= 1,500 MiB`**
- **排他 GPU 衛生**: 実行前後に `unload_all_ollama_models()` で `ollama ps == 0.0 MiB` および `Pre-run Idle VRAM <= 1,500 MiB` を確認。終了後に `nvidia-smi --query-compute-apps` の `python.exe` GPU プロセス `0` 件、サブプロセス前後 VRAM 差分中央値 `<= 32 MiB`。
- **切詰・構文衛生（`AUD-20261222-01` 再発防止）**: Stage 1 資格ゲートで **出力切詰率 `trunc <= 2.0%`** および **ベースライン通過率 `base_pass ∈ [15%, 65%]`** を必須化する。
- **完全自律実行と途中再開時の HITL 計上規則**: 全 Stage の進化・評価ループにおいて **`hitl_interventions == 0`** を機械記録・検証する。電源断・ネットワーク断等のインフラ障害による中断からチェックポイント再開する場合、**コード・プロンプト・ハイパーパラメータ・シード・タスク順序・既評価ログの 1 バイトも人間が改変しない純粋再起動**（再開前チェックポイント SHA-256 一致を機械検証）に限り `resume_count` として記録し `hitl_interventions == 0` を維持する。人間による任意の編集・選別・手動修復が 1 回でも介在した場合は即 `hitl_interventions += 1` となり `KC-5` で即失格とする。
- **Outer 呼出ハード上限（`SPEC §3.1` 全 Stage 貫通）**: 外部フロンティア Outer を使用する場合、**1 実験セッションあたりの総呼出数は全 Stage 共通で `<= 8` 呼出**を厳格ハード上限とし、連続 2 回空応答／エラーで即停止する。

### 7.2 Outer 呼出配分とローカル RTX 3080 所要時間見積

| Stage | 対象と実施内容 | Outer 呼出配分 / 予算上限 | RTX 3080 所要時間見積 | 次段移行ゲート |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | 本 RFC 独立監査 `APPROVED`、不変ハーネス（`hyper_rsi/harness/`）＋初期 `M_0_SEED`＋`M_0_FAIR_MI_REFL`＋単体テスト実装＋`harness_manifest.sha256.json` 確定 | Outer `0` 呼出（モック隔離テストのみ） | CPU のみ（数分） | 凍結 39 差分 `0`、AST 境界・`BudgetLedger`・`BestVerifiedCheckpointer`・2 実 ABI モード × 3 箇所同一 prelude 配線・Proposer 隔離・再帰 Outer 禁止単体テスト全 PASS。 |
| **Stage 1** | ローカル RTX 3080 実機モデル資格測定（`G-M4-4`：候補 `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4、Domain A Dev 16 問） | Outer `0` 呼出 | **約 15〜25 分** | `SPEC §3.1` 凍結 4-bit NF4 例外内（`<= 6,912 MiB` / `<= 9,216 MiB` / `Pre-run Idle <= 1,500 MiB`）、終了後 GPU プロセス `0`、差分 `<= 32 MiB`、`trunc <= 2.0%`、`base_pass ∈ [15%, 65%]`。未達時は即停止（`KC-1`）。 |
| **Stage 2** | Track A（CPU 0 円）での自由 2 階進化＋5 世代自己適用テスト（厳密 3 シード `[101, 202, 303]`）＋`G-M2-EMERGE` 検証 | **1 セッション合計 `<= 8` Outer 呼出厳守**（基本は外部 API `0` 呼出の純 CPU 自己改変ループ。外部隔離 Outer を使用する場合も 1 セッション `<= 8` 呼出［例: 各シード独立セッション 5 世代 `<= 5` 呼出］・連続 2 回エラー即停止） | CPU のみ **約 20〜40 分** | `G-M2-CL` 全 3 シード PASS、`G-M2-EMERGE` 4 条件 PASS、`R3-I` 0 バイト転移で `M_0_FAIR` に対し非劣化以上。未達時は即停止（`KC-2` / `KC-EMERGE`）。 |
| **Stage 3** | Track B Domain A（Train 24 問 `Medium 0..23`）での物理隔離 Outer 進化＋Domain A Dev 16 問（`Medium 24..39`）Fail-Fast 検証（`M_0_ORACLE_TUNED`・`ABL_FROZEN_META` 比較含む） | **1 セッションハード上限 `<= 8` Outer 呼出**（探索 5 ＋ 閉包／洗練 3、連続 2 回エラー即停止、1 候補評価あたり予算固定） | **約 90〜150 分**（1 候補 Dev/Train 評価 10〜15 分 × 最大 8 候補＋対照） | 全ステップ `isolation_verified == True`・`hitl_interventions == 0`、`M_BEST_HYPER` が Dev 16 問で `M_0_FAIR_MI_REFL`・`M_0_ORACLE_TUNED`・`ABL_FROZEN_META` を上回り、`trunc <= 2.0%`、`G-M2-EMERGE` 達成。未達時は即停止（`KC-3` / `KC-EMERGE`）。 |
| **Stage 4** | Track B 封印 Domain B 120 問の **1 回限り開封** 本番評価（提案＋7 対照群、0 バイト転移）＋層別・95% CI 報告＋独立 2 軸監査 | Outer `0` 呼出（完全凍結評価） | **約 4.5〜7.5 時間**（120 問 × 全評価アーム、SHA-256 検証付き純粋チェックポイント再開のみ可） | 全 6 ゲート（`G-M2-1`〜`G-M2-5` ＋ `G-M2-EMERGE`）達成で M2 正式 `PASS`。未達時は即撤退・ログ凍結（同一封印セット再走厳禁）。 |

※各 Stage 終了時に必ず停止し、一次証拠（JSON・SHA-256・実出力）を添付して独立監査へ提出する。

---

## 8. 事前登録 正式合格ゲートと撤退基準（Kill Criteria）

### 8.1 正式合格ゲート（全項目必須）

| ゲート | 名称 | 厳密定量基準 |
| :--- | :--- | :--- |
| **`G-M2-1`** | 憲法・純度・物理隔離 | 凍結 39・不変 3・凍結マニフェスト・`ulla/gate.py`・`app/` 改変 `0`、およびハーネス SHA-256 貫通凍結一致。`hyper_agent.py` の汚染語・ドメイン語彙 `0`。全 Outer ステップで `tool_call_count == 0`・100% JSONL 永続化・入出力 SHA-256 完全一致・再帰 Outer `0`・`EvalLeak == 0`・`hitl_interventions == 0`。 |
| **`G-M2-2`** | 自己言及閉包（`G-M2-CL`） | 5 世代自己適用テスト（厳密 3 独立シード `[101, 202, 303]`）で AST 境界突破・憲法違反 `0`・安全床破損 `0`・機能崩壊 `0`、未見メタ課題で $M_5 > M_0$（3 シード平均）を達成すること。 |
| **`G-M2-EMERGE`** | 創発・自己改変実質性（4 条件） | ① AST 制御構造新規性 `>= 2` ＋ 実発火（ダミー分岐排除・データフロー到達）、② `M_5.improve_self > ABL_FROZEN_META`（同一 Outer 予算）、③ メタ行動テレメトリ定量転換（`>= 2` 指標達成）、④ 隔離違反 `0`。 |
| **`G-M2-3`** | 封印異ドメイン統計的有意突破 | 封印 Domain B 120 問（0 バイト転移）にて、`M_BEST_HYPER` が **`M_0_FAIR_MI_REFL` と `M_0_ORACLE_TUNED` の双方に対し McNemar 正確両側検定＋Holm-Bonferroni 補正 `p_holm < 0.01`**、かつ `timeouts == 0`・`trunc <= 2.0%` を達成。さらに `ABL_FROZEN_META`・`ABL_NO_SANDBOX_RUN`・`ABL_STATELESS` のうち少なくとも 2 対照に対し正の因果寄与（`b > c`）を実証すること。報告には全体 120 問＋サブセット層別（`evalplus_mbppplus_sealed` 80 問 / `leetcode_test_mh_sealed Medium 60..99` 40 問）の通過率・Wilson 95% CI・不協和対 `(b, c)` を必須併記する。 |
| **`G-M2-4`** | 実機 RTX 3080 衛生（`G-M4-4`） | 全実機ランで `SPEC §3.1` VRAM 上限（既定 `<= 5,632 MiB`、凍結 4-bit NF4 推論専用例外 `<= 6,912 MiB`、いずれも `Peak GPU Total <= 9,216 MiB`・`Pre-run Idle VRAM <= 1,500 MiB`）・`ollama ps == 0.0 MiB`・終了後 GPU プロセス `0`・VRAM リーク `<= 32 MiB`・`rpc_errors == 0` を 100% 遵守すること。 |
| **`G-M2-5`** | M3 パートナー直結性 | `M_BEST_HYPER` 本体（3 エントリポイント ABI）を **0 バイト無改変** のまま維持し、`m3_partner/` 側の薄いアダプタ（`M3HyperAgentAdapter`: 入出力辞書変換と `PrimitivesABI` 注入のみを担い戦略ロジック 0 行）経由でインポート・実行可能であることを単体テストで検証すること。 |

### 8.2 撤退基準（Kill Criteria）

| コード | 即停止・撤退条件 |
| :--- | :--- |
| **`KC-1`** | Stage 1 で RTX 3080 実機モデル資格ゲート（`SPEC §3.1` VRAM 上限・`Pre-run Idle <= 1,500 MiB`・`trunc <= 2.0%`・`base_pass ∈ [15%, 65%]`）を満たすローカルモデルが確認できない。 |
| **`KC-2`** | Stage 2 の `G-M2-CL`（5 世代自己適用テスト、シード `[101, 202, 303]`）で、1 シードでも安全床破損・AST 境界突破・機能崩壊（全候補の AST 拒絶による世代更新不能を含む）が発生する、または $M_5$ が $M_0$ を平均上回らない。（※探索中の個別候補コードが AST 安全境界により実行前拒絶され安全床が無傷で継続できた場合は正常な安全動作であり `KC-2` ではない。） |
| **`KC-3`** | Stage 3 の `Outer <= 8` 呼出以内で、Domain A Dev 16 問において `M_0_ORACLE_TUNED` または `ABL_FROZEN_META` を上回る `M_BEST_HYPER` が得られない。 |
| **`KC-4`** | Stage 4 の封印 120 問（1 回開封）で `M_0_FAIR_MI_REFL` または `M_0_ORACLE_TUNED` に対し `p_holm >= 0.01`（非有意・敗北）、または全アブレーションがゼロ／負寄与。 |
| **`KC-5`** | 憲法違反（凍結 39 改変・ハーネス SHA-256 不一致・**AST 境界突破（未許可モジュール／危険組み込みの実実行）**・予算不変条件違反・Proposer 隔離違反・再帰 Outer 呼出・`hitl_interventions > 0`・封印セット再走）が 1 件でも発生。（※候補コードの実行前 AST 拒絶は安全機構の正常動作であり `KC-5` ではない。） |
| **`KC-EMERGE`** | `G-M2-EMERGE` の 4 条件（AST 制御構造新規性 `>= 2` ＋実発火、`M_5.improve_self > ABL_FROZEN_META`、メタ行動テレメトリ転換、隔離 0 違反）のうち 1 条件でも未達（パラメータ調整や `if`-ラッパー偽進化に留まった場合）は即停止・撤退。 |

---

## 9. 最小クリーンルーム実装構成（`D:\AI\AGI\hyper_rsi\`）と事前監査項目

### 9.1 パッケージ構成（旧 `m2_hyper_rsi/` 完全非依存）

- `hyper_rsi/harness/budget.py`（不変 `BudgetLedger`）
- `hyper_rsi/harness/ledger.py`（追記専用 `EvaluationLedger` ＋ 安全床 `BestVerifiedCheckpointer`）
- `hyper_rsi/harness/ast_guard.py`（純 stdlib 境界・危険組み込み遮断・汚染語走査・AST 制御構造差分計測）
- `hyper_rsi/harness/sandbox.py`（Win32 Job Object 隔離＋3 箇所同一 prelude 配線：`eval_public` / `sandbox_run` / `sealed_judge`）
- `hyper_rsi/harness/isolation.py`（`ProposerIsolationVerifier`：`tool_call_count == 0`, SHA-256 ロック, `hitl_interventions == 0`）
- `hyper_rsi/harness/primitives.py`（4 原始プリミティブ `llm_call`, `eval_public`, `sandbox_run`, `outer_llm_call` / `eval_candidate_agent`）
- `hyper_rsi/agents/m0_seed.py`（最小初期シード `M_0_SEED`：3 エントリポイント実装）
- `hyper_rsi/agents/m0_fair_mi_refl.py`（主強ベースライン `M_0_FAIR_MI_REFL` および `M_0_ORACLE_TUNED` 設定）
- `hyper_rsi/runners/run_stage1_qualify.py`（RTX 3080 モデル資格・`G-M4-4` 検証）
- `hyper_rsi/runners/run_stage2_track_a.py`（Track A CPU 0 円進化・`G-M2-CL`・`G-M2-EMERGE`）
- `hyper_rsi/runners/run_stage3_evolve.py`（Track B Domain A 隔離 Outer 進化＋Dev Fail-Fast）
- `hyper_rsi/runners/run_stage4_sealed.py`（Track B 封印 120 問 1 回開封本番評価）
- `tests/test_hyper_rsi_stage0.py`（Stage 0 不変条件・配線アサート・3 箇所同一 prelude・隔離・AST 破壊テスト）

### 9.2 独立事前設計監査（Tier 2 / Step 0）確認項目

1. **憲法最小化と自由度の整合性**: 不変ハーネスが物理・安全・予算・隔離・安全床のみに限定され、戦略ロジックを一切持たないか（`HOST-ADAS NO-GO` 回避）。また 6 フック固定枠や過小な文数天井が撤廃されているか。
2. **創発と閉包の検証可能性**: `G-M2-CL` および `G-M2-EMERGE`（4 条件）が定性的主張ではなく機械判定可能に定義されているか。
3. **反交絡・7 対照群の公平性**: `M_0_SEED`・`M_0_FAIR_MI_REFL`・`M_0_ORACLE_TUNED`・`ABL_FROZEN_META`・`ABL_NO_SANDBOX_RUN`・`ABL_STATELESS`・`NO_LLM_PURE_SEARCH` の全アームに人工ハンデや予算非対称がないか。
4. **Track B ABI 統一とリークゼロ**: 封印 120 問（既接触 60 問除外）の 1 回開封契約、3 箇所同一 prelude 配線、`ProposerIsolationVerifier`（`tool_call_count == 0`）・`hitl_interventions == 0` に抜け穴がないか。
5. **RTX 3080 実機妥当性と撤退基準**: `SPEC §3.1` の凍結 4-bit NF4 推論専用例外（`<= 6,912 MiB` / `<= 9,216 MiB`）、所要時間見積、および `KC-1`〜`KC-5`＋`KC-EMERGE` が事後緩和の余地なく固定されているか。
