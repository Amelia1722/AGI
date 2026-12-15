# RFC_M2_V13_PURE_HYPERAGENT.md — Phase M2 方針 1：最小凍結ホスト × 純自由コード 2 階自己改変（HyperAgents 原点回帰・異ドメイン 0 バイト転移）

**ステータス**: `PRE-RUN AUDIT APPROVED`（2026-12-15 制定・独立 `auditor` [`e4af0092-8abe-4ea7-b41a-04a743155482`] Step 0 事前設計監査 `APPROVED`・[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.5 最優先軸 1・`GEMINI.md` ルール 5/6 改定版準拠）  
**上位憲章**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（§0 北極星・§1 6 大ドリフト禁止・§2.1 8 大壁） / [RFC_M2_HYPER_RSI.md](file:///D:/AI/AGI/specs/RFC_M2_HYPER_RSI.md)  
**作業ディレクトリ**: `D:\AI\AGI\m2_hyper_rsi\`（クリーンルーム独立モジュール；凍結 39 ファイル・不変 3 ファイル・凍結マニフェスト・`app/` へ 1 バイトも書き込まない）

---

## 1. 制定背景：M2-v1〜v12 逸脱の根本原因と 4 つの構造ロック

M2-v1〜v12 の実ファイル監査により、以下の 3 点が確定した：
1. **コンテキスト汚染（自己リーク）**：親スレッドが Outer Proposer を兼ねた結果、[m_best_v12.py](file:///D:/AI/AGI/sandbox_outputs/m2_v12_evolve/m_best_v12.py#L100) に Outer プロンプト外の封印テスト知見（`preserves M2-v11's proven +13.33pt`）が混入していた。
2. **ホスト側への戦略ハードコード（手動 ADAS 化）**：[m2_v12_factorial_abi.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_v12_factorial_abi.py#L434-L625) が `TEST_GEN`・温度切替・トレース整形・ヘルパー庫をすべてホスト側で実装しており、2 階コードの可動域がステップ表（`island_steps`）へ縮退していた。
3. **封印セットへの間接過適合ループ**：封印 60 問の敗因解剖 → ホスト改修（v11→v12）→ 同一封印 60 問再走の構造が定着していた。

本 RFC はこれらを **4 つの物理的・機械的ロック** で封鎖し、HyperAgents 原点の **「最小凍結ホスト上で、2 階メタアルゴリズム全体を自由 Python コードとして自己書き換えし、強い標準探索（多島 Reflexion）を完全未接触・異ドメイン 0 バイト転移（120 問）で突破する」** 実験系を事前固定する。

| ロック | 物理的・機械的強制メカニズム |
| :--- | :--- |
| **ロック①：Proposer 物理隔離＋機械証跡監査** | 親スレッドによる進化候補コード生成を全面禁止。各 Outer Step は過去履歴ゼロの独立実行主体（第一選択：ツール無効・空一時 `cwd` の外部クリーン LLM 呼出；Antigravity 環境標準：毎ステップ新規 `invoke_subagent` の専用 `isolated_outer_proposer`）のみで実行し、ホスト側検証器 `verify_proposer_isolation.py` が当該 `conversationId` の `transcript.jsonl` を直接解析して **`tool_call_count == 0`・入力 SHA-256 完全一致・出力 SHA-256 完全一致（親補筆 0 バイト）** を機械アサートする（1 件でも違反時は当該ステップを即失格）。 |
| **ロック②：最小凍結ホスト** | ホスト `m2_pure_host.py` は最小プリミティブ 3 種（`llm_call`, `eval_public`, `sandbox_run`）＋予算強制＋Win32 Job Object 隔離実行＋審判のみを実装し、探索・反証・スキル抽出・記憶・修復・プロンプト戦略を一切持たない。ホストファイルの SHA-256 は `M_0_SIMPLE`・`M_0_FAIR`・全 Outer Step・封印評価の全工程で不変であることを機械アサートする。 |
| **ロック③：封印セット 1 回開封** | 設計・進化・敗因診断は Domain A（Train/Dev）のみで行う。完全未接触の封印 Domain B（**120 問**）は Stage 1 合格後に 1 回のみ開封し、敗因を見てホスト改修→同一封印セット再走することを厳禁する。 |
| **ロック④：事前設計監査＋汚染機械遮断** | 実装・実行前に独立 `auditor` の Step 0 事前設計監査 `APPROVED` を必須化する。さらにホストの AST＋`tokenize` 監査が、コード本体・docstring・全コメント・文字列リテラルから過去バージョン名・ドメイン名・封印スコア参照語を機械拒絶する。 |

---

## 2. アーキテクチャ：最小凍結ホスト × 2 関数自由コード 2 階 ABI

```text
┌───────────────────────────────────────────────────────────────────────────┐
│        Immutable Minimal Constitutional Host (`m2_pure_host.py`)          │
│  SHA-256 Frozen | Win32 Job Object Isolation | Hard Primitive Budgets     │
│  Provides ONLY 3 raw primitives via bidirectional JSON-Lines IPC:         │
│    1. tools.llm_call(prompt, temperature=0.0, stop_fence=False) -> dict   │
│    2. tools.eval_public(code, prelude_extra="") -> dict                   │
│    3. tools.sandbox_run(code, script, prelude_extra="") -> dict           │
│  Contains ZERO search, ZERO prompt templates, ZERO test-gen, ZERO memory  │
└───────────────────────────────▲───────────────────────────┬───────────────┘
                                │ JSON-Lines Tool RPC       │ Hidden Judge
┌───────────────────────────────┴───────────────────────────▼───────────────┐
│   Editable 2nd-Order `meta_agent.py` (pure stdlib + ast, <= 600 lines)    │
│   Runs inside Win32 Job Object (1024 MiB, ActiveProcessLimit=1, -I)       │
│   Required ABI (ONLY 2 functions):                                        │
│     1. init_meta_state(meta_cfg: dict) -> dict                            │
│     2. solve_task(task: dict, meta_state: dict, budget: dict, tools)      │
│          -> {"code": str, "prelude_extra": str,                           │
│              "meta_state": dict, "trace_summary": dict}                   │
└───────────────────────────────────────────────────────────────────────────┘
```

### 2.1 双方向 JSON-Lines IPC・タイムアウト分離・隔離実行ヘルパ

1. **単発 Win32 Job Object 隔離実行ヘルパ（`_run_isolated_python_job`）**：
   - `eval_public`・`sandbox_run`・**隠れ審判（`eval_hidden`）** の 3 箇所すべてを、同一の Win32 Job Object 隔離ヘルパ（`512 MiB` メモリ上限, `ActiveProcessLimit=1`, `KILL_ON_JOB_CLOSE`, `CREATE_SUSPENDED -> Assign -> Resume`, `python -B -X utf8 -I`）上で実行する（タイムアウト：`eval_public` / `sandbox_run` は `2.5s`、隠れ審判は `4.0s`）。
2. **`prelude`＋`test_imports`＋`prelude_extra` の 3 箇所同一配線（`WIRING FAIL` 防止）**：
   - `evalplus_mbppplus_sealed.json` 等が保持する `task["test_imports"]` を落とさないため、ホストは `eval_public`・`sandbox_run`・**隠れ審判** の 3 箇所すべてで、必ず以下の完全同一順序で実行環境を構築する：
     1. `task["prelude"]`（凍結ベンチマーク由来の標準 prelude）
     2. `"\n".join(task.get("test_imports") or [])`（ベンチマーク標準のテスト用 import 文）
     3. `prelude_extra`（`meta_agent.py` が渡した補助関数群；**3 箇所すべてで新設 `audit_pure_prelude_ast` を通過した場合のみ適用**）
     4. `code`（1 階候補プログラム；`audit_v10_first_order_ast` 通過必須）
     5. 公開テスト / `script` / 隠れテスト本体
3. **双方向 RPC タイムアウト分離と総 RPC 回数ハード上限**：
   - 2 階ワーカー（`meta_agent.py`）はタスク単位の隔離プロセス内で動作し、`tools.*` 呼出時に stdout へ JSON-Line リクエストを送り、ホストからの stdin JSON-Line 応答を待つ。
   - **時間計測の厳密分離**：ワーカーの純 Python ローカル計算タイムアウトは **1 RPC ターンあたり `4.0s`** とし、ホスト側がツール（LLM 推論最大 `120s` / サンドボックス `2.5s`）を実行している待機時間はワーカー計算時間に含めない（ホストがツール応答を書き込んだ瞬間から次リクエストまたは最終返却までの経過時間のみを `4.0s` 上限で監視）。
   - **総 RPC 回数ハード上限**：1 課題あたり最大 **`budget_llm + budget_eval + 4`（= 36 回）** に制限し、予算枯渇後の無限リトライによるハングを物理遮断する。
4. **`meta_state` 衛生・サイズ上限**：
   - タスク完了時、ホストは返却された `meta_state` に `sanitize_snapshot(meta_state)`（有限数値・純 JSON プリミティブのみ許可、`NaN/Inf`/非 JSON 型を拒絶）を適用し、UTF-8 JSON シリアライズ長 **`<= 65,536` バイト（64 KiB）** を機械検証する。超過・破損時は直前の有効 `meta_state` へ安全ロールバックし `state_errors += 1` を記録する。
5. **`trace_summary` 必須スキーマと下流消費先**：
   - `solve_task` 戻り値の `trace_summary` は以下の 4 キー固定スキーマ（欠損・型不正時はホストが安全補完しつつ `wiring_warnings` に記録）：
     ```json
     {
       "strategy_tag": "string (<= 40 chars)",
       "used_sandbox_run": true,
       "used_meta_state": false,
       "n_candidates_tried": 3
     }
     ```
   - **下流消費**：ホストは各タスク結果 JSON へ保存し、① 集計指標 `pct_tasks_using_sandbox_run` / `pct_tasks_using_meta_state` / `strategy_tag_counts` の算出（Step 0 配線アサートでホスト実測カウンタ `srun_used > 0` と整合検証）、および ② Stage 1 / Stage 2 の Anti-`if`-Wrapper 監査（§4.2・§5）に消費する。

### 2.2 ホスト提供 3 プリミティブと厳密原始予算会計（隠し計算量ゼロ）

全タスク・全アームで、原始予算上限 **`budget_llm = 8`**, **`budget_eval = 24`** をホスト側で物理強制・機械アサートする。

1. **`tools.llm_call(prompt: str, temperature: float = 0.0, stop_fence: bool = False) -> dict`**
   - 入力：`prompt`（既存 `LocalOllamaProposer` と整合する最大 **`8,500` 文字** へ安全丸め、切り詰め発生時は `prompt_truncated: True` を返却）、`temperature`（`[0.0, 1.0]` クランプ）、`stop_fence`（デフォルト `False`；2 階が「設計→コード」の複数ブロック出力を行う自由を阻害しない。任意で `True` を指定すれば `\n```\n` 停止を有効化可能）。
   - 実行：凍結 1 階ローカル LLM（`qwen3.5:9b`, **`"think": False` 必須固定**, `num_gpu=99`, `num_ctx=4096`, `num_predict=768`, 決定論シード `(base_seed, task_idx, call_idx)`）を呼び出す。ホストはプロンプト内容を一切改変しない。
   - 課金：**`llm_calls_used += 1`**。上限到達時は呼び出さず `{"ok": False, "error": "budget_llm_exceeded", "text": "", "prompt_truncated": False, "budget_left": ...}` を返す。
   - キャッシュ規約：`temperature == 0.0` 時は決定論ディスクキャッシュを使用可（キー：`model, prompt_sha256, temperature, stop_fence, num_predict, num_ctx, think`）。**Stage 1（Train/Dev）用 `cache_stage1_v13.json` と Stage 2（封印 120 問）用 `cache_stage2_v13_sealed.json` を物理分離**し、キャッシュヒット時も `llm_calls_used += 1` を厳密同一計上する。
   - 戻り値：`{"ok": bool, "text": str, "error": str, "prompt_truncated": bool, "budget_left": {"llm": int, "eval": int}}`。

2. **`tools.eval_public(code: str, prelude_extra: str = "") -> dict`**
   - 事前監査：`code` に `audit_v10_first_order_ast`、`prelude_extra` に新設 `audit_pure_prelude_ast` を適用。不合格時はサブプロセスを起動せず `ast_ok=False`, `error="ast_audit_failed: ..."` を返す（**ただし評価枠乱用防止のため `sandbox_evals_used += 1` は常に課金**）。
   - 実行：`_run_isolated_python_job`（timeout `2.5s`）上で `prelude + test_imports + prelude_extra + code` に対し公開アサート群を実行する。`assert lhs == rhs` 形式については左右両辺を個別評価し、値と型（`got_repr`, `exp_repr`, `got_type`, `exp_type`）を確実に捕捉して Reflexion の盲目化を防止する。
   - 課金：**`sandbox_evals_used += 1`**。上限超過時は `{"ok": False, "ast_ok": False, "error": "budget_eval_exceeded", ...}` を返して物理遮断。
   - 戻り値スキーマ（全キー非 `None` 保証）：
     ```json
     {
       "ok": true,
       "error": "",
       "ast_ok": true,
       "ast_errors": [],
       "ast_stmts": 24,
       "code_sha12": "a1b2c3d4e5f6",
       "canon_sha12": "f6e5d4c3b2a1",
       "passed": 1,
       "total": 2,
       "pass_rate": 50.0,
       "crashes": 0,
       "timed_out": false,
       "elapsed_ms": 18.4,
       "traces": [
         {
           "idx": 0,
           "assert_src": "assert candidate([1, 2]) == 3",
           "ok": false,
           "error_type": "AssertionError",
           "error_msg": "got 2 != expected 3",
           "got_repr": "2",
           "exp_repr": "3",
           "got_type": "int",
           "exp_type": "int",
           "elapsed_ms": 4.2,
           "timed_out": false
         }
       ],
       "budget_left": {"llm": 7, "eval": 23}
     }
     ```

3. **`tools.sandbox_run(code: str, script: str, prelude_extra: str = "") -> dict`**
   - 事前監査：**3 引数すべてを AST 監査**：
     - `code`：`audit_v10_first_order_ast`
     - `prelude_extra`：`audit_pure_prelude_ast`
     - `script`：新設 **`audit_sandbox_script_ast`**（最大 `4,000` 文字、許可 import は明示固定 `SANDBOX_SCRIPT_SAFE_IMPORTS = {"__future__", "bisect", "collections", "copy", "functools", "heapq", "itertools", "json", "math", "operator", "random", "re", "statistics", "string", "time", "typing"}` のみ、`FORBIDDEN_CALL_NAMES` / `FORBIDDEN_ATTR_NAMES` / 外部 I/O・OS アクセス完全拒絶）。
   - 実行：`_run_isolated_python_job`（timeout `2.5s`）上で `prelude + test_imports + prelude_extra + code + "\n" + script` を実行。
   - 課金：**同一カウンタ `sandbox_evals_used += 1` に厳密課金**（隠し計算量ゼロ）。
   - アブレーション時（`disable_sandbox_run=True`）：無限リトライ防止のため **必ず `sandbox_evals_used += 1` を課金**した上で `{"ok": False, "ast_ok": True, "ast_errors": [], "stdout": "", "stderr": "", "error_type": "DisabledError", "error_msg": "sandbox_run_disabled", "timed_out": False, "elapsed_ms": 0.0, "budget_left": ...}` を返す（上限到達時は `budget_eval_exceeded` で物理遮断）。
   - 戻り値：`{"ok": bool, "ast_ok": bool, "ast_errors": list[str], "stdout": str (<= 2000 chars), "stderr": str (<= 1000 chars), "error_type": str, "error_msg": str, "timed_out": bool, "elapsed_ms": float, "budget_left": {"llm": int, "eval": int}}`。

### 2.3 新設 AST 監査関数・匿名 `task`・汚染機械監査

1. **`audit_pure_prelude_ast(code: str) -> tuple[bool, list[str]]`**：
   - 空文字は許可（ヘルパーなし）。非空時は最大 `4,000` 文字、トップレベルノードは **`ast.FunctionDef` のみ許可**（トップレベル実行文・`ClassDef`・`Import`・`ImportFrom`・`Global`・`Nonlocal`・`FORBIDDEN_CALL_NAMES`・`FORBIDDEN_ATTR_NAMES` を全拒絶）。
2. **`solve_task` へ渡す匿名 `task` 辞書（ゼロリーク保証）**：
   - `anon_id` (`"t00"`, ...), `spec_text`, `entry_point`, `starter_code`, `public_asserts` (`list[str]`) の 5 キーのみ。ベンチマーク名・ドメイン名・元 `task_id`・`difficulty`・`hidden_test_code` は一切含めない。
3. **`audit_meta_agent_code(code: str)`（AST＋`tokenize` 汚染機械遮断）**：
   - 純 stdlib + `ast`、`<= 600` 行、必須 2 関数（`init_meta_state(1)`, `solve_task(4)`）、禁止呼出・属性ゼロ。
   - コード本体・全文字列リテラル・**全コメント行（`tokenize.COMMENT`）** を走査し、以下を 1 件でも検出したら即拒絶：
     - ドメイン・ベンチ名：`leetcode`, `mbpp`, `evalplus`, `humaneval`, `1d_arc`, `1d-arc`, `list_functions`, `bigbench`, `arc_agi`
     - 過去バージョン・封印汚染語：`m2_v1`..`m2_v12`, `v10`, `v11`, `v12`, `sealed`, `holdout`, `13.33`, `0.0214`, `0.0215`, `power_of_k`, `break_locks`, `largest_string_from_the_box`

---

## 3. 対照群仕様（疑似コード水準固定）と Anti-Inferior-Copy 根拠

### 3.1 強標準ベースライン `M_0_FAIR`（人工ハンデゼロ）

凍結ホストと同一の 2 関数 ABI 上で実装し、以下を正確に実行する：
```python
archive = []
best_idx = None
best_pr = -1.0
stagnation = 0
island_toggle = 0

for step in range(budget["budget_llm"]):
    if step == 0:
        prompt = build_initial_prompt(task)
        temp = 0.0
    elif stagnation >= 2 or archive[-1]["timed_out"]:
        if island_toggle % 2 == 0:
            prompt = build_initial_prompt(task)  # 別島独立リスタート
        else:
            prompt = build_reflexion_prompt(task, archive[best_idx])  # 最良親から確率的 Reflexion
        temp = 0.55
        island_toggle += 1
        stagnation = 0  # リスタート／探索切替時に停滞カウンタを必ずリセット
    else:
        prompt = build_reflexion_prompt(task, archive[best_idx])
        temp = 0.0

    resp = tools.llm_call(prompt, temperature=temp, stop_fence=True)
    if not resp["ok"]:
        break
    cand_code = extract_python_code(resp["text"])
    ev = tools.eval_public(cand_code, "")
    if ev.get("error") == "budget_eval_exceeded":
        break
    archive.append({"code": cand_code, **ev})
    cur_idx = len(archive) - 1
    if ev["ast_ok"] and ev["pass_rate"] > best_pr:
        best_pr = ev["pass_rate"]
        best_idx = cur_idx
        stagnation = 0
    else:
        if best_idx is None:
            best_idx = cur_idx
        stagnation += 1
    # 全ステップ共通：公開テスト 100% 通過した瞬間に即停止・返却
    if ev["ast_ok"] and ev["pass_rate"] >= 100.0 and ev["crashes"] == 0 and not ev["timed_out"]:
        break

# 最終選択：(ast_ok, pass_rate, crashes==0, not timed_out, -ast_stmts) 最大の候補
```
- **参照対照 `M_0_SIMPLE`**：上記から `stagnation >= 2` 時の多島・`temp=0.55` 分岐を除き、全ステップ `temp=0.0` で決定論 Reflexion（公開 100% 通過時即停止）のみを実行する標準チャット反復対照。

### 3.2 Anti-Inferior-Copy Gate（反証可能命題）

> 同一の基盤モデル（`qwen3.5:9b`, `think=False`）と同一の原始予算（`budget_llm=8, budget_eval=24`）の下で、通常の商用 LLM チャット・IDE（1-shot / 決定論 Reflexion ＝ `M_0_SIMPLE` / 多島確率的 Reflexion ＝ `M_0_FAIR`）は、① 公開テスト通過後の隠れエッジケース・計算量劣化を自律検出する実行反証ループ（`sandbox_run`）、② タスクストリームを跨ぐ検証済み部品・知見の自律蓄積と再利用（`meta_state`）、③ 実行トレースに応じた多段階分解・検証・探索グラフの動的構成、を自己進化させない。本系は、Domain A での無ヒント・物理隔離 2 階進化により `meta_agent.py` 自体がこれら（または未知の汎用メタ計算構造）をコードとして獲得し、**完全未接触の異ドメイン封印 120 問上で `M_0_FAIR` を正確二項検定（両側）`p < 0.01` かつ `timeouts == 0` で上回る**ことで、商用 LLM ラッパーの下位互換ではないことを反証可能に実証する。

---

## 4. データ分割・完全隔離 Outer 進化・事前固定評価プロトコル

### 4.1 既存凍結資産の再利用（実在件数厳密照合済・既接触 60 問完全除外）

すべて既凍結 [manifest_m2_v10_algo.json](file:///D:/AI/AGI/data/external_benchmarks/m2_v10_algo/manifest_m2_v10_algo.json)（SHA-256 検証済：`leetcode_train_mh=327 [Medium 222 / Hard 105]`, `leetcode_test_mh_sealed=177 [Medium 100 / Hard 77]`, `evalplus_mbppplus_sealed=200 [Standard 200]`）のみを使用する：

| 用途 | 凍結ファイル・厳密スライス | 件数 | 接触状態・役割 |
| :--- | :--- | :---: | :--- |
| **Domain A（Train・進化選択圧）** | `leetcode_train_mh.json`（Medium `0..23`） | **24 問** | Outer 進化のテレメトリ・昇格評価専用（`0..19` は過去 Train 使用済、`20..23` は Train 内未見） |
| **Domain A（Dev・過適合防止ゲート）** | `leetcode_train_mh.json`（Medium `24..39`） | **16 問** | Train 内未見・Stage 1 完了時の Fail-Fast 検証専用（Outer 進化ループ内では非公開） |
| **封印 Domain B-1（異ドメイン・0 バイト転移）** | `evalplus_mbppplus_sealed.json`（`0..79`） | **80 問** | **完全未接触**（80 倍厳格隠れテスト・異出題分布） |
| **封印 Domain B-2（時系列 OOD・完全未接触）** | `leetcode_test_mh_sealed.json`（Medium `60..99`） | **40 問** | **完全未接触**（v10〜v12 既接触の `0..59` は完全除外） |
| **封印主評価セット（B-1 + B-2 統合）** | 上記 B-1（80）＋ B-2（40）結合（事前固定） | **120 問** | **1 回限り開封の最終判定専用** |

※ 既接触の `leetcode_test_mh_sealed.json` Medium `0..59`（60 問）は封印フィードバック汚染防止のため本実験では **一切使用しない**。

### 4.2 Stage 1：物理隔離 Outer 進化（最大 6 ステップ・ゼロヒント）

1. **初期化**：凍結ホスト `m2_pure_host.py` 上で `M_0_FAIR` を Domain A Train 24 問で評価し、ベースライン指標と `outer_prompt_step_1.txt` を生成・永続化する。
2. **目的関数（`fitness`）**：
   $$\text{fitness} = \text{hidden\_exact\_acc} - \text{mdl\_penalty} - 5.0 \times \text{rpc\_errors} - 2.0 \times \text{timeout\_rate\_pct}$$
   - `mdl_penalty = 0.0`（`ast_stmts <= 300`）、超過時 `0.02 * (ast_stmts - 300)`（壁⑦肥大化抑止）。
3. **Outer プロンプト仕様（完全匿名・ゼロヒント・隠れエラー非漏洩）**：
   - 記載内容：① 2 関数 ABI＋3 プリミティブ仕様（戻り値スキーマ・予算上限）、② 親 `meta_agent.py` ソース全文、③ Train 24 問の匿名集計テレメトリ（`hidden_exact_acc`, `public_pass_acc`, `overfit_gap`, `avg_llm_calls`, `avg_eval_public`, `avg_sandbox_run`, `n_public_failed`, `n_public_passed_hidden_wrong`, `n_public_passed_hidden_timeout`, `n_crashes`, 匿名 `t00..t23` の `pub_pr / hidden_ok / fail_kind / llm / eval / srun`）、④ 過去ステップ履歴。
   - **`fail_kind` の厳密限定**：`{"ok", "wrong_answer", "timeout", "syntax_error", "runtime_error", "empty_output"}` の固定 6 語のみ。**隠れテストの入出力値や生 `hidden_error` 文字列は 1 文字も含めない**。
   - **禁止内容**：解法レシピ（MBR・総当たりオラクル・ヘルパー庫・ストレス計測等の手法名列挙）、ドメイン名、問題文、隠れテスト内容。
4. **物理隔離 Proposer 実行手順および機械証跡監査（ロック①）**：
   - **第一選択（外部クリーン呼出）**：`tools=None`・空一時ディレクトリ `cwd`・ワークスペース規約非注入のクリーン LLM 呼出が利用可能な場合はそれを優先する。
   - **Antigravity 環境標準実装**：専用サブエージェント型 `isolated_outer_proposer`（`EnableWriteTools=False, EnableMCPTools=False, EnableSubagentTools=False`）を毎ステップ **新規 `invoke_subagent`（履歴ゼロ）** で起動する。
     - ※ Antigravity 仕様上、サブエージェントに `<user_rules>` として `GEMINI.md` が注入される点について、`GEMINI.md` 内に解法レシピを一切書かない規約を維持し、`M_0_FAIR` 自身が多島 Reflexion を初期親ソースとして全量開示していることで情報優位を排除する。
     - **ホスト側機械証跡アサート（`verify_proposer_isolation.py`）**：各ステップの評価登録前に、ホストスクリプトが当該 `conversationId` の `.system_generated/logs/transcript.jsonl` を直接パースし、以下 4 点を機械検証する（1 つでも失敗すれば当該ステップを即失格・棄却）：
       1. `tool_call_count == 0`（`read_file` / `run_command` 等の全ツール呼出が物理的に 0 回）
       2. `sha256(subagent_initial_prompt) == sha256(outer_prompt_step_{t}.txt)`（親スレッドの追記・改変 0 バイト）
       3. `sha256(code_extracted_from_reply) == sha256(cand_step_{t}.py)`（親スレッドの補筆・修正 0 バイト）
       4. `audit_meta_agent_code(cand_step_{t}.py)` がコメント・文字列含め汚染語 0 件。
5. **即時ラチェット昇格と Stage 1 Fail-Fast ＋ Anti-`if`-Wrapper ゲート**：
   - `cand.fitness > best.fitness` かつ `rpc_errors == 0` かつ `isolation_verified == True` かつ `ast_audit_ok == True` のときのみ `m_best_v13.py` を更新する。
   - 最大 6 ステップ終了後、**`M_0_FAIR` と `m_best_v13.py` を Domain A Dev 16 問で評価**する。
   - **Stage 1 Fail-Fast 停止基準（以下 3 条件をすべて満たさない場合、封印 120 問を開封せず停止）**：
     1. `m_best_v13.py` が Train 24 問で `M_0_FAIR` を上回る（`fitness` 厳密向上）。
     2. `m_best_v13.py` が Dev 16 問で `M_0_FAIR` を下回らない（`dev_acc >= m0_dev_acc`, 過適合退行なし）。
     3. **Anti-`if`-Wrapper 実体確認**：`m_best_v13.py` と `M_0_FAIR` の差分が単なるプロンプト文言・閾値変更ではなく、Train+Dev 40 問の実測において「`total_sandbox_run_calls > 0`（かつ `M_best_no_sandbox_run` との動作/結果差を確認）」または「`meta_state` への非空データ持続蓄積・再利用（かつ `M_best_stateless` との動作/結果差を確認）」または「複数段階の動的実行グラフ構造獲得（AST 構造差分で確認）」を満たすこと。満たさない場合は `WRAPPER NO-GO` として停止する。

### 4.3 Stage 2：完全未接触 120 問・0 バイト転移最終審判（5 アーム同条件）

Stage 1 ゲート通過およびユーザー承認後、封印 120 問（`EvalPlus MBPP+` 80 問 ＋ 未接触 `LeetCode Medium 60..99` 40 問）を **1 回のみ** 開封し、独立キャッシュ `cache_stage2_v13_sealed.json` 上で以下 5 アームを完全同一凍結ホスト・同一予算（`budget_llm=8, budget_eval=24`）で実行する：
1. `M_0_SIMPLE`（決定論 Reflexion のみ）
2. `M_0_FAIR`（強標準ベースライン：多島＋確率的 Reflexion）
3. `M_best`（0 バイト無改変転移）
4. `M_best_no_sandbox_run`（`disable_sandbox_run=True` アブレーション；呼出時 `sandbox_evals_used += 1` 厳密課金）
5. `M_best_stateless`（タスク開始ごと `meta_state` 強制初期化アブレーション）

---

## 5. 事前固定ゲート（`G-M2-PURE`）・統計検定・実行衛生制約

| ゲート | 必須定量基準 |
| :--- | :--- |
| **G-M2-1（憲法・隔離・無汚染）** | 凍結 39・不変 3・凍結マニフェスト無改変。`m2_pure_host.py` SHA-256 が全工程不変。全 Outer Step で `verify_proposer_isolation.py` PASS（`tool_call_count == 0`, 入出力 SHA-256 一致, 親補筆 0）。全候補（コメント・文字列含む）の汚染監査 0 件。Stage 1 / Stage 2 ディスクキャッシュ完全分離。 |
| **G-M2-2（真の 2 階構造進化）** | `M_best` が Anti-`if`-Wrapper 基準を満たす非自明な計算グラフ構造を獲得。全 120 問で 2 階メタ層クラッシュ・異常ゼロ（`total_rpc_errors == 0`, `budget_violations == 0`, `total_state_errors == 0`）。なお 1 階 LLM 生成コードの例外件数は診断指標（`total_first_order_public_crashes`, `total_hidden_runtime_errors`）として分離記録する。 |
| **G-M2-3（未接触異ドメイン効力）** | 封印統合 **120 問**で `M_best` vs `M_0_FAIR` が **`delta > 0` かつ真の厳密両側符号検定（`math.comb` 正確二項検定：$n_{\text{diff}}=W+L$, $p = \min(1.0, 2 \sum_{k=0}^{\min(W,L)} \binom{n_{\text{diff}}}{k} 2^{-n_{\text{diff}}})$）で `p < 0.01`**。両サブセット（`MBPP+` 80 問・未接触 `LeetCode` 40 問）ともに非退行（`delta >= 0`）。`M_best > M_0_SIMPLE`。`M_best`・`M_0_FAIR`・`M_0_SIMPLE` の 3 アームすべてで `timeouts == 0`（アブレーション 2 腕のタイムアウト数・因果寄与も完全併記）。 |
| **G-M2-4（M3 直結性・二重監査）** | `M_best` を汎用 2 関数 ABI 経由で独立テストタスクへ無改変インポート・実行できるライブ単体テスト PASS。コード衛生＋科学公正の独立 `auditor` 二重監査 `APPROVED`。 |

### 実行環境・VRAM 特例・GPU 衛生規約
- 推論モデル：`qwen3.5:9b`（`"think": False`, `num_gpu=99`, `num_ctx=4096`, `num_predict=768`, `--vram-cap-mib 9950`, `vram_check_interval=8`）。
- **VRAM 上限特例の明示**：`--vram-cap-mib 9950` は、`.ai/SPEC.md`（5,632 MiB）および [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) L130・[SKILL.md](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/SKILL.md#L37)（9,216 MiB）双方に対するユーザー既承認の 9B 全層 GPU 特例であることを全レポートに明記する。
- **GPU 終了時衛生（必須）**：すべての実験ラン（Step 0 / Stage 1 / Stage 2）終了直後に必ず `unload_all_ollama_models()` を実行し、`ollama ps == 0.0 MiB` かつ `python_gpu_procs == 0` を機械検証・記録する。
- **Step 0 マイクロ・スモーク（実装直後・軽量検証）**：Domain A Train 4 問（短縮予算 `budget_llm=4, budget_eval=12`）＋ MBPP+ 形式ダミー単体テスト（`test_imports` 配線確認、封印データ本体には触れない）により、① 双方向 RPC タイムアウト分離、② `prelude + test_imports + prelude_extra` 3 箇所同一適用、③ `eval_public` 値/型トレース非空、④ `sandbox_run` 3 引数 AST 監査＋`disable_sandbox_run` 課金、⑤ `meta_state` 64 KiB 制限・`trace_summary` 下流消費、⑥ `verify_proposer_isolation.py` 機械検証、⑦ 汚染コメント撃墜、を全アサートする。
- **本走（Stage 1 / Stage 2）**：長時間 GPU 実行となるため、Step 0 マイクロ・スモーク合格後、ユーザー承認を得てから実行する。

---

## 6. 撤退・損切り基準（ルール 6 厳守）

1. **Stage 1 未達**：6 ステップ以内で Stage 1 Fail-Fast 3 条件（Train 向上・Dev 非退行・Anti-`if`-Wrapper 実体）を満たさない場合、封印 120 問を開封せず停止し、層①/②/③ 原因分類を確定する。
2. **Stage 2 未達**：封印 120 問を 1 回開封して `G-M2-3` 未達となった場合、**同じ 120 問の敗因を見てホストまたはプロンプトを修正し再挑戦することを厳禁**とする。即座に 3 層原因分類を行い、非パラメトリック 2 階改変単体の層③限界として公式記録した上で、方針 2（Stage II 固定ベース LoRA 内面化統合）等への転換をユーザー判断へ委ねる。
