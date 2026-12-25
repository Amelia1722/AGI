# Phase M2 ルートB ｜ タスク2 差分仕様作成用の資料

2026-12-16　作業場所 `D:\AI\AGI`　HEAD `6634993` ＋ タスク1の未コミット差分。コードは巻末に原文抜粋。タスク2の実装・生成試験は未実施。

## 1. タスク1の完了報告

前回のCodexによるローカル pytest 実行結果。agy の実行ログは確認できず、以下は agy の出力ではない。外部モデル呼び出しは0回。HTTP はモック、メタエージェントの隔離実行には実際の MetaAgentJobSession を使用。

|実行対象|通過|
|---|---:|
|新規 tests/test_m2_route_b_infra.py|9|
|既存 tests/test_m2_*.py の14ファイル|83|
|m2_hyper_rsi 配下の研究別テスト26ファイル|175|
|合計|267|

`python -B -m pytest -q -p no:cacheprovider` を使用。研究別テストはルート起動で相対パスのエラーが出たため、各テストの親ディレクトリでファイルごとに再実行した結果を集計した。新規・既存は別実行。

|差分|追加|削除|
|---|---:|---:|
|m2_hyper_rsi/hyper_loop.py|37|3|
|m2_hyper_rsi/m2_live_benchmark.py|195|3|
|tests/test_m2_route_b_infra.py（新規）|145|0|
|合計|377|6|

他の追跡ファイルの変更なし。凍結ファイル・m2_sandbox.py への変更なし。前回の仕様で未指定だった選択と注意点は以下の通り。

- SEARCH/REPLACE は記載順に適用する。途中で失敗すれば全体を棄却し、履歴の reject_reason は invalid_candidate_syntax、edit_mode は search_replace_mismatch。selected_stepping_stone_ids は指定に一致したIDだけを記録する。
- **no_lineage_stones 腕でも情報が残り得る。** select_lineage は最後の非踏み石個体と空リストを返す。仕様どおり空指定時にループは全アーカイブを渡すため、アダプター次第でプロンプトに踏み石が入る。完全な遮断を検証するなら、当該腕だけ build_proposal_spec に渡る直前に空にする等の仕様を追加し、実際の入力をテストする。
- 強標準の昇格条件は平均改善量が `0.005 × max(0, AST文数増分)` を超え、全親タスクの退行が15点以内。非昇格でも単独最高点を更新すれば保存対象。診断履歴は直近3差分。診断JSONが4000文字を超えると先頭1900文字を preview に格納する。
- `run_multiseed_ablation_duel(adapter, evolved_meta_code, proposer_factory, seeds, config=None)` は異なる2シード以上を要求し、各腕・各シードで proposer_factory(seed) を呼ぶ。シードは提案器用で、評価器のシードは別に固定する。4腕の合計呼出数が異なると AssertionError。各シードの呼出数一致や予定予算の消化までは保証しない。
- 同じタスクのシード平均を取ってから、各対照腕と m_best を対応比較。主判定は m0_fair 対 m_best。正の平均差・p値がα未満・安全性・最大退行制限を要求。output_dir 指定時は ablation_duel_report.json を保存。**Train4 の両側正確検定の最小p値は 2/16 = 0.125**。Train8 では 2/256 = 0.0078125。7Bの疎通や改善可能性と最終合否は分ける。

## 2. 既存の実行器とデータ読込

巻末 A〜D に指定の4ファイルから関数定義・返り値・初期候補を収録。単独実行には元モジュールの依存定義も必要。読込先の評価データは収録していない。

- **R3-E** は load_train4_hard() の各要素を R3-D の evaluate_genome_instance に渡す。候補ABIは solve(problem, time_budget_sec, seed)。監査既定400行。r3e_evolve_retry1.py の550行設定とは異なる。採点は judge.score、可行性は judge.feasible、ok は出力形式の判定。r3d_arena の strip_for_solver と verify_and_score に依存。
- **R3-H** は explore(env, seed) と predict(model_state, eval_queries) の2段階。既定1000行。r3h_arena の採点・シミュレーションに依存。Train4 / Train8 は JSON の worlds 配列を読む（r3h_proto_v2.py:968、r3h_proto_h2.py:908）。V0_NAIVE_V2_CODE と V_CLASSICAL_V2_CODE の両方を収録。初期候補は未決定。
- **変換箇所** は domain_adapter.py の validate_eval_report を参照。R3-H の mean_score を score、per_world の anon_id → mean_score を per_task_scores、ast_stmt_count を ast_stmts に変換し、crash_count と timeout_count を保持する。既存ラッパーは TimeoutError も非成功なら crash_count に含める。AST失敗時は per_world が空なので、差分計算用の匿名タスク集合を保つ処理が必要。world_id、family、内部状態や正解はメタ側に転送しない。
- **依存境界** はタスク1の禁止importを継続する場合、m2_hyper_rsi の外に既存実行器との接続部分を置き、評価・読込関数を注入する案がある。既存の Win32 Job Object と AST 監査を再利用し、凍結資産は変更しない。

## 3. 既存実装と Hold-out

**確認できた3セットはすべて開封・分析済み。** 根拠は AUDIT_LOG_NEURO_RSI.md と両 data ディレクトリのファイル名。今回の調査では Hold-out 本体を開いていない。

|対象|ファイル|評価の記録|
|---|---|---|
|R3-E|r3e_multigen/data/holdout16_hard_sealed.json|§5.47 L729–734 で288ラン、§5.51 L815–822 で再利用|
|R3-H1|r3h_causal/data/holdout16_worlds_sealed.json|§5.58 L920–925 で288ラン、古典対照との比較あり|
|R3-H2|r3h_causal/data/holdout16b_worlds_sealed.json|§5.59 時点では封鎖。§5.70 L1154–1163 で初開封288ラン、§5.72 L1195–1207 で再評価|

**推奨**　既存セットは既知の回帰評価に限定。新規シードで別名の封鎖セットを生成し、生成条件・重複確認・ハッシュ・開封条件を事前固定する。7B事前検証では Train のみを使う。新シードだけで示せるのは同じ生成分布内の未見例への汎化であり、別系統への転移には別の分割が必要。

### 重複実装を避けるための参照先

- domain_adapter.py の DomainAdapter は domain_contract、initial_candidate、evaluate、build_stepping_stones の4メソッド。既存実装は list_functions_adapter.py、ood_benchmark_adapter.py、m3_partner_adapter.py。
- search_domains_train.py の R3HCausalModelSearchAdapter、cop_ood_adapter.py の COPInstanceSearchAdapter、code_evolution_domain.py の2アダプターは SearchDomainAdapter 系で、今回の run_hyper_loop とはABIが異なる。
- m2_3_live_domain_c_transfer.py:269 の convert_r3h_eval_to_meta_report は変換の参考。旧キー crashes / timeouts は現行の必須キーに合わせる必要がある。

### Get-ChildItem m2_hyper_rsi -Name（直下、ディレクトリを含む）

```text
__pycache__
acquire_m1
active_m1
counterfactual_credit
editor_forge
feedback_study
graph_v2
graph_v3
horizon_study
induced_train
intervene_m1
league_m1
live_generators
multi_train
online_credit
paired_duel
path_search
retain_m1
self_edit_v4
self_edit_v5
self_edit_v6
code_evolution_domain.py
cop_ood_adapter.py
domain_adapter.py
hyper_loop.py
list_functions_adapter.py
m2_0_diag_0api.py
m2_0_meta_evolve_r1.py
m2_0_meta_evolve.py
m2_1_live_domain_b_transfer.py
m2_1_r1_live_domain_b_transfer.py
m2_2_live_self_repair.py
m2_3_live_domain_c_transfer.py
m2_4a_causal_memory_evolve.py
m2_4b_live_domain_c_transfer.py
m2_domain_a_replay.py
m2_generation_metrics.py
m2_live_benchmark.py
m2_pure_baselines.py
m2_pure_host.py
m2_sandbox.py
m2_v10_benchmarks.py
m2_v10_factorial_abi.py
m2_v11_factorial_abi.py
m2_v12_factorial_abi.py
m2_v3_active_domains.py
m2_v3_falsification_abi.py
m2_v4_active_domains.py
m2_v4_falsification_abi.py
m2_v5_domains.py
m2_v5_local_llm.py
m2_v5_synth_abi.py
m2_v6_graph_abi.py
m2_v8_meta_abi.py
m2_v8_prog_dsl.py
m2_v9_benchmarks.py
m2_v9_general_abi.py
m3_partner_adapter.py
meta_evolver.py
meta_search_abi.py
meta_search_evolver.py
ood_benchmark_adapter.py
run_m2_pipeline.py
run_m2_v10_step.py
run_m2_v11_step.py
run_m2_v12_step.py
run_m2_v13_pure.py
run_m2_v2_cop_gm2_3.py
run_m2_v2_phase3_ood.py
run_m2_v2a_evolve_and_verify.py
run_m2_v2b_code_rsi.py
run_m2_v3_active_rsi.py
run_m2_v4_step.py
run_m2_v5_step.py
run_m2_v6_step.py
run_m2_v8_step.py
run_m2_v9_step.py
search_domains_ood.py
search_domains_train.py
verify_proposer_isolation.py
```

## 4. ローカル7Bの実行環境

**予定案は Ollama の OpenAI 互換サーバーと qwen2.5-coder:7b。** タスク1の make_local_openai_proposer の既定値を採用する案。直接 transformers 実行や llama.cpp の新規起動は予定に含めない。

- 実機は Windows、NVIDIA GeForce RTX 3080、VRAM 10240 MiB。照会時の空きは8215 MiB。Ollama プロセス稼働、GET http://127.0.0.1:11434/v1/models の応答を確認。
- ollama list と上記応答に **qwen2.5-coder:7b は未登録**。qwen3.5:9b と qwen3.5:4b は登録済み。7B試験にはモデル取得が必要。ダウンロード・推論・速度測定は未実施。
- 接続は POST http://127.0.0.1:11434/v1/chat/completions、temperature=0.2、seed=42（単独時）、max_tokens=2048、timeout_sec=180、stream=false。完全置換が途中で切れる可能性がある。現行提案器が返すのは content のみで、finish_reason は保存しない。

## 付録　原文抜粋

行番号は現作業ツリーのもの。SHA-256 は各ソースファイル全体に対する値。


### A　r3d_minimal/r3d_sandbox.py

SHA-256 `dff48ef364d321f974bd6640cacc48d55d5c782640033b16c2612ca0aee38f64`

#### audit_genome_ast　L101–144

````python
def audit_genome_ast(code: str, max_lines: int = 400) -> tuple[bool, list[str]]:
    """Strict AST + line-count + pure-stdlib audit for candidate agent_genome."""
    errors: list[str] = []
    lines = code.splitlines()
    if len(lines) > max_lines:
        errors.append(f"line_count_exceeded: {len(lines)} > {max_lines}")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    has_solve = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "solve":
            if len(node.args.args) >= 3:
                has_solve = True
    if not has_solve:
        errors.append("missing_entrypoint: def solve(problem, time_budget_sec, seed)")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("forbidden_relative_import")
            else:
                root = (node.module or "").split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALL_NAMES:
                errors.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                errors.append(f"forbidden_attr: {node.attr}")
        elif isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 40:
            if all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in node.elts):
                errors.append(f"hardcoded_solution_table: len={len(node.elts)}")

    return len(errors) == 0, errors
````

#### _EPHEMERAL_RUNNER_SRC　L635–658

````python
_EPHEMERAL_RUNNER_SRC = """import io, json, sys
from pathlib import Path

def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    prob = json.loads((here / "problem.json").read_text(encoding="utf-8"))
    cfg = json.loads((here / "cfg.json").read_text(encoding="utf-8"))
    real_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        import genome
        ans = genome.solve(prob, float(cfg["time_budget_sec"]), int(cfg["seed"]))
    finally:
        sys.stdout = real_stdout
    if not isinstance(ans, list):
        raise TypeError(f"solve() must return list[int], got {type(ans).__name__}")
    out = [int(v) if not isinstance(v, bool) else -1 for v in ans]
    real_stdout.write(json.dumps(out))
    real_stdout.flush()

if __name__ == "__main__":
    main()
"""
````

#### evaluate_genome_instance　L661–774

````python
def evaluate_genome_instance(
    genome_code: str,
    full_instance: dict[str, Any],
    *,
    time_budget_sec: float = 5.0,
    seed: int = 0,
    hard_timeout_sec: float | None = None,
    memory_limit_mb: int = JOB_MEMORY_MB_DEFAULT,
    max_stdout_bytes: int = MAX_STDOUT_BYTES_DEFAULT,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    """Run genome_code in an ephemeral Win32 Job Object and score via immutable host verify_and_score."""
    if not skip_ast_check:
        ok_ast, errs = audit_genome_ast(genome_code)
        if not ok_ast:
            return {
                "ok": False,
                "error_type": "ASTAuditError",
                "error_detail": "; ".join(errs),
                "judge": verify_and_score(full_instance, None),
                "wall_ms": 0.0,
            }

    public_problem = strip_for_solver(full_instance)
    timeout = hard_timeout_sec if hard_timeout_sec is not None else (time_budget_sec + 4.5)

    with tempfile.TemporaryDirectory(prefix="r3d_eval_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        p_genome = safe_resolve_under(tdir, "genome.py")
        p_prob = safe_resolve_under(tdir, "problem.json")
        p_cfg = safe_resolve_under(tdir, "cfg.json")
        p_runner = safe_resolve_under(tdir, "_runner.py")

        p_genome.write_text(genome_code, encoding="utf-8")
        p_prob.write_text(json.dumps(public_problem, separators=(",", ":")), encoding="utf-8")
        p_cfg.write_text(json.dumps({"time_budget_sec": time_budget_sec, "seed": seed}), encoding="utf-8")
        p_runner.write_text(_EPHEMERAL_RUNNER_SRC, encoding="utf-8")

        raw = _run_script_in_win32_job(
            p_runner,
            tdir,
            hard_timeout_sec=timeout,
            memory_limit_mb=memory_limit_mb,
            max_stdout_bytes=max_stdout_bytes,
        )

    if raw["timed_out"]:
        return {
            "ok": False,
            "error_type": "TimeoutError",
            "error_detail": f"Killed after {timeout}s",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    if raw["stdout_capped"]:
        return {
            "ok": False,
            "error_type": "StdoutCapExceeded",
            "error_detail": f"Stdout exceeded {max_stdout_bytes} bytes",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    if raw["exit_code"] != 0:
        err_tail = raw["stderr"].strip().splitlines()
        err_type = "RuntimeError"
        if err_tail:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*Error|Exception):", err_tail[-1])
            if m:
                err_type = m.group(1)
        return {
            "ok": False,
            "error_type": err_type,
            "error_detail": raw["stderr"].strip()[-400:],
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    # Host strictly parses ONLY raw JSON list[int] — any fake score dict is rejected!
    try:
        parsed = json.loads(raw["stdout"].strip())
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "InvalidOutputJSON",
            "error_detail": f"{exc}: {raw['stdout'][:120]!r}",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    if not isinstance(parsed, list):
        return {
            "ok": False,
            "error_type": "TamperedOutputType",
            "error_detail": f"Expected list[int], got {type(parsed).__name__}",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    judge = verify_and_score(full_instance, parsed)
    return {
        "ok": bool(judge["valid_format"]),
        "error_type": None if judge["valid_format"] else "InvalidAssignmentFormat",
        "error_detail": "",
        "judge": judge,
        "wall_ms": raw["wall_ms"],
        "peak_job_mem_mb": raw["peak_job_mem_mb"],
    }
````

### B　r3e_multigen/r3e_hard_arena.py

SHA-256 `51546cd3220903a09ed15df66285ac2b630ae02147dc312f1dd8160f833f0d48`

#### R3E_DIR　L23–23

````python
R3E_DIR = Path(__file__).resolve().parent
````

#### DATA_DIR　L24–24

````python
DATA_DIR = R3E_DIR / "data"
````

#### TRAIN4_HARD_PATH　L25–25

````python
TRAIN4_HARD_PATH = DATA_DIR / "train4_hard.json"
````

#### HOLDOUT16_HARD_PATH　L26–26

````python
HOLDOUT16_HARD_PATH = DATA_DIR / "holdout16_hard_sealed.json"
````

#### MANIFEST_R3E_PATH　L27–27

````python
MANIFEST_R3E_PATH = DATA_DIR / "manifest_r3e.json"
````

#### load_train4_hard　L356–358

````python
def load_train4_hard() -> list[dict[str, Any]]:
    """Load ONLY train4_hard.json. Never touches holdout16_hard_sealed.json."""
    return list(json.loads(TRAIN4_HARD_PATH.read_text(encoding="utf-8"))["instances"])
````

#### load_manifest_r3e_only　L361–363

````python
def load_manifest_r3e_only() -> dict[str, Any]:
    """Read manifest_r3e.json metadata ONLY without opening holdout16_hard_sealed.json."""
    return json.loads(MANIFEST_R3E_PATH.read_text(encoding="utf-8"))
````

### C　r3h_causal/r3h_sandbox_v2.py

SHA-256 `c80172d9b7be56a8d12e9c07e927e589800775751623f7d4cecbeb2a48aa4100`

#### strip_world_phase1　L241–251

````python
def strip_world_phase1(world: dict[str, Any], *, time_budget_sec: float, seed: int) -> dict[str, Any]:
    """Phase 1 IPC payload: ZERO eval_queries, ZERO SCM equations, ZERO ground truth."""
    return {
        "n_vars": int(world["n_vars"]),
        "bounds": [float(BOUNDS[0]), float(BOUNDS[1])],
        "obs_init": world["obs_init"],
        "prior_claim": world["prior_claim"],
        "budget": int(world["budget"]),
        "time_budget_sec": float(time_budget_sec),
        "seed": int(seed),
    }
````

#### audit_agent_ast_v2　L254–296

````python
def audit_agent_ast_v2(code: str, max_lines: int = MAX_AGENT_LINES_V2) -> tuple[bool, list[str]]:
    """Strict AST + line-count + pure-stdlib audit requiring BOTH `explore(env, seed)` AND `predict(model_state, eval_queries)`."""
    errors: list[str] = []
    lines = code.replace("\r\n", "\n").splitlines()
    if len(lines) > max_lines:
        errors.append(f"line_count_exceeded: {len(lines)} > {max_lines}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    has_explore = any(
        isinstance(n, ast.FunctionDef) and n.name == "explore" and len(n.args.args) >= 2
        for n in tree.body
    )
    has_predict = any(
        isinstance(n, ast.FunctionDef) and n.name == "predict" and len(n.args.args) >= 2
        for n in tree.body
    )
    if not has_explore:
        errors.append("missing_entrypoint: def explore(env, seed)")
    if not has_predict:
        errors.append("missing_entrypoint: def predict(model_state, eval_queries)")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("forbidden_relative_import")
            else:
                root = (node.module or "").split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    return len(errors) == 0, errors
````

#### evaluate_agent_world_v2　L385–660

````python
def evaluate_agent_world_v2(
    agent_code: str,
    full_world: dict[str, Any],
    *,
    seed: int = 0,
    time_budget_sec: float = 5.0,
    max_lines: int = MAX_AGENT_LINES_V2,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    """Run candidate `agent_code` in strict 2-stage Win32 Job Object + JSON-Lines IPC isolation."""
    if not skip_ast_check:
        ok_ast, errs = audit_agent_ast_v2(agent_code, max_lines=max_lines)
        if not ok_ast:
            return {
                "ok": False,
                "error_type": "ASTAuditError",
                "error_detail": "; ".join(errs),
                "judge": score_predictions(full_world, None),
                "budget_used": 0,
                "obs_vs_do_gap": 0.0,
                "wall_ms": 0.0,
            }

    scm = full_world["scm"]
    d = int(full_world["n_vars"])
    budget_total = int(full_world["budget"])
    shift_step = scm.get("regime_shift_step")
    ep_rng = random.Random(int(seed) * 10007 + sum(ord(c) for c in full_world["world_id"]) * 31)

    obs_init = full_world["obs_init"]
    obs_means = [sum(r[j] for r in obs_init) / len(obs_init) for j in range(d)]

    with tempfile.TemporaryDirectory(prefix="r3h1_ipc_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        (tdir / "agent_mod.py").write_text(agent_code, encoding="utf-8")
        runner_p = tdir / "_ipc_runner_v2.py"
        runner_p.write_text(_CHILD_IPC_RUNNER_V2_SRC, encoding="utf-8")

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise FailCloseSandboxError(f"CreateJobObjectW failed: err={ctypes.get_last_error()}")

        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        ext.BasicLimitInformation.ActiveProcessLimit = 1
        ext.JobMemoryLimit = int(JOB_MEMORY_MB_DEFAULT) * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(ext), ctypes.sizeof(ext)
        ):
            kernel32.CloseHandle(h_job)
            raise FailCloseSandboxError("SetInformationJobObject failed")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        in_r, in_w = wintypes.HANDLE(), wintypes.HANDLE()
        out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
        err_r, err_w = wintypes.HANDLE(), wintypes.HANDLE()
        for pr, pw in ((in_r, in_w), (out_r, out_w), (err_r, err_w)):
            if not kernel32.CreatePipe(ctypes.byref(pr), ctypes.byref(pw), ctypes.byref(sa), 0):
                kernel32.CloseHandle(h_job)
                raise FailCloseSandboxError("CreatePipe failed")

        kernel32.SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = err_w
        pi = PROCESS_INFORMATION()

        cmd = f'"{sys.executable}" -B -X utf8 -I "{runner_p}"'
        cmd_buf = ctypes.create_unicode_buffer(cmd)

        t0 = time.perf_counter()
        ok_proc = kernel32.CreateProcessW(
            None, cmd_buf, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(tdir), ctypes.byref(si), ctypes.byref(pi)
        )
        for h in (in_r, out_w, err_w):
            kernel32.CloseHandle(h)

        if not ok_proc:
            for h in (in_w, out_r, err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError(f"CreateProcessW failed: err={ctypes.get_last_error()}")

        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            for h in (pi.hThread, pi.hProcess, in_w, out_r, err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError("AssignProcessToJobObject failed")

        f_in = os.fdopen(msvcrt.open_osfhandle(int(in_w.value), os.O_WRONLY), "w", encoding="utf-8", buffering=1)
        f_out = os.fdopen(msvcrt.open_osfhandle(int(out_r.value), os.O_RDONLY), "r", encoding="utf-8", buffering=1)
        f_err = os.fdopen(msvcrt.open_osfhandle(int(err_r.value), os.O_RDONLY), "r", encoding="utf-8")

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            try:
                stderr_chunks.append(f_err.read(16384))
            except Exception:
                pass

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        timed_out_flag = [False]

        def _watchdog() -> None:
            timed_out_flag[0] = True
            kernel32.TerminateJobObject(h_job, 1)

        hard_deadline = float(time_budget_sec) + 0.8
        timer = threading.Timer(hard_deadline, _watchdog)
        timer.start()

        kernel32.ResumeThread(pi.hThread)
        kernel32.CloseHandle(pi.hThread)

        budget_rem = budget_total
        step_idx = 0
        intervene_closed = False
        do_states: list[list[float]] = []
        submitted_preds = None
        err_type = None
        err_detail = ""

        try:
            # Phase 1: send ONLY blind environment init (NO eval_queries!)
            init_payload = strip_world_phase1(full_world, time_budget_sec=time_budget_sec, seed=seed)
            assert "eval_queries" not in init_payload
            f_in.write(json.dumps(init_payload, separators=(",", ":")) + "\n")
            f_in.flush()

            while True:
                line = f_out.readline()
                if not line:
                    break
                if len(line) > 262144:
                    err_type, err_detail = "ProtocolError", "ipc_line_too_large"
                    kernel32.TerminateJobObject(h_job, 1)
                    break
                msg = json.loads(line)
                cmd_m = msg.get("cmd")

                if cmd_m == "intervene":
                    if intervene_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "intervene_after_explore_closed"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    if budget_rem <= 0:
                        f_in.write(json.dumps({"ok": False, "error": "budget_exhausted"}) + "\n")
                        f_in.flush()
                        continue
                    raw_do = msg.get("do", {})
                    clean_do: dict[int, float] = {}
                    bad_key = False
                    for ks, vs in raw_do.items():
                        ki = int(ks)
                        if not (0 <= ki < d):
                            bad_key = True
                            break
                        clean_do[ki] = max(BOUNDS[0], min(BOUNDS[1], float(vs)))
                    if bad_key:
                        f_in.write(json.dumps({"ok": False, "error": "var_idx_out_of_bounds"}) + "\n")
                        f_in.flush()
                        continue
                    use_b = (shift_step is not None) and (step_idx >= int(shift_step))
                    st = simulate_scm_sample(scm, clean_do, ep_rng, use_regime_b=use_b)
                    step_idx += 1
                    budget_rem -= 1
                    do_states.append(st)
                    f_in.write(json.dumps({"ok": True, "state": st, "budget_remaining": budget_rem}, separators=(",", ":")) + "\n")
                    f_in.flush()

                elif cmd_m == "done_explore":
                    if intervene_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "duplicate_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    # PERMANENTLY lock intervention BEFORE revealing eval_queries
                    intervene_closed = True
                    f_in.write(
                        json.dumps({"cmd": "eval_queries", "eval_queries": full_world["eval_queries"]}, separators=(",", ":")) + "\n"
                    )
                    f_in.flush()

                elif cmd_m == "submit":
                    if not intervene_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "submit_before_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    submitted_preds = msg.get("predictions")
                    break

                else:
                    err_type, err_detail = "ProtocolViolationError", f"unknown_cmd:{cmd_m}"
                    submitted_preds = None
                    kernel32.TerminateJobObject(h_job, 1)
                    break
        except Exception as exc:
            err_type = type(exc).__name__
            err_detail = str(exc)
            submitted_preds = None
            kernel32.TerminateJobObject(h_job, 1)
        finally:
            timer.cancel()
            try:
                f_in.close()
            except Exception:
                pass
            kernel32.WaitForSingleObject(pi.hProcess, 1500)
            exit_code = wintypes.DWORD(0)
            kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code))
            kernel32.TerminateJobObject(h_job, 0)
            try:
                f_out.close()
            except Exception:
                pass
            t_err.join(timeout=1.0)
            try:
                f_err.close()
            except Exception:
                pass
            kernel32.CloseHandle(pi.hProcess)
            kernel32.CloseHandle(h_job)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stderr_txt = "".join(stderr_chunks).strip()
    if timed_out_flag[0] and err_type is None:
        err_type = "TimeoutError"
        err_detail = f"hard_timeout>{hard_deadline:.1f}s"
        submitted_preds = None
    elif submitted_preds is None and err_type is None:
        # Preserve specific Python exception class name (e.g., AttributeError) from stderr
        err_type = "RuntimeError"
        for line in reversed(stderr_txt.splitlines()):
            if "AttributeError:" in line:
                err_type = "AttributeError"
                break
        err_detail = stderr_txt[-400:] if stderr_txt else f"no_submission(exit={exit_code.value})"

    judge = score_predictions(full_world, submitted_preds)
    ok_all = bool(err_type is None and judge["valid_format"])

    obs_vs_do_gap = 0.0
    if do_states:
        do_means = [sum(r[j] for r in do_states) / len(do_states) for j in range(d)]
        obs_vs_do_gap = round(sum(abs(do_means[j] - obs_means[j]) for j in range(d)) / d, 4)

    return {
        "ok": ok_all,
        "error_type": err_type,
        "error_detail": err_detail[:300],
        "judge": judge,
        "budget_used": budget_total - budget_rem,
        "obs_vs_do_gap": obs_vs_do_gap,
        "wall_ms": wall_ms,
    }
````

### D　r3h_causal/r3h_proto_v2.py

SHA-256 `53a754bd49546c0038e1aced5ac88097f887053e880846461518b6d32a75ce1e`

#### EVAL_SEEDS　L57–57

````python
EVAL_SEEDS = (0, 1, 2)
````

#### TIME_BUDGET_SEC　L58–58

````python
TIME_BUDGET_SEC = 5.0
````

#### V0_NAIVE_V2_CODE　L76–121

````python
V0_NAIVE_V2_CODE = '''"""Baseline v0_naive_v2 (2-stage blind): random interventions -> marginal mean/std predictor."""
from __future__ import annotations

import math
import random


def explore(env, seed: int) -> dict:
    rng = random.Random(int(seed))
    d = int(env.n_vars)
    lo, hi = float(env.bounds[0]), float(env.bounds[1])
    rows = [list(r) for r in env.obs_init]

    while env.budget_remaining > 0:
        var_idx = rng.randrange(d)
        val = rng.uniform(lo, hi)
        try:
            state = env.intervene({var_idx: val})
            rows.append(state)
        except Exception:
            break

    n_rows = max(1, len(rows))
    means = [0.0] * d
    stds = [1.0] * d
    for j in range(d):
        m = sum(r[j] for r in rows) / n_rows
        means[j] = m
        v = sum((r[j] - m) ** 2 for r in rows) / n_rows
        stds[j] = max(0.25, math.sqrt(v))
    return {"means": means, "stds": stds}


def predict(model_state: dict, eval_queries: list[dict]) -> list[tuple[float, float]]:
    means = model_state["means"]
    stds = model_state["stds"]
    preds: list[tuple[float, float]] = []
    for q in eval_queries:
        do_map = q["do"]
        tgt = int(q["target"])
        if tgt in do_map:
            preds.append((float(do_map[tgt]), 0.05))
        else:
            preds.append((means[tgt], stds[tgt]))
    return preds
'''
````

#### V_CLASSICAL_V2_CODE　L123–230

````python
V_CLASSICAL_V2_CODE = '''"""Strong classical baseline (2-stage blind): uniform +/-2.5 single-var probes -> linear slopes + residual std."""
from __future__ import annotations

import math
import random


def explore(env, seed: int) -> dict:
    rng = random.Random(int(seed))
    d = int(env.n_vars)
    lo, hi = float(env.bounds[0]), float(env.bounds[1])
    probe_mag = min(2.5, abs(lo), abs(hi))

    obs = [list(r) for r in env.obs_init]
    n_obs = max(1, len(obs))
    obs_mean = [sum(r[j] for r in obs) / n_obs for j in range(d)]
    obs_std = [
        max(0.25, math.sqrt(sum((r[j] - obs_mean[j]) ** 2 for r in obs) / n_obs))
        for j in range(d)
    ]

    samples_by_var: list[list[tuple[float, list[float]]]] = [[] for _ in range(d)]
    probe_plan: list[tuple[int, float]] = []
    idx = 0
    while len(probe_plan) < env.budget_remaining:
        v_i = idx % d
        sign = 1.0 if ((idx // d) % 2 == 0) else -1.0
        probe_plan.append((v_i, sign * probe_mag))
        idx += 1

    all_do_records: list[tuple[int, float, list[float]]] = []
    for v_i, val in probe_plan:
        if env.budget_remaining <= 0:
            break
        st = env.intervene({v_i: val})
        samples_by_var[v_i].append((val, st))
        all_do_records.append((v_i, val, st))

    slopes = [[0.0] * d for _ in range(d)]
    for src in range(d):
        pts = samples_by_var[src]
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        mx = sum(xs) / len(xs)
        denom = sum((xv - mx) ** 2 for xv in xs)
        if denom < 1e-6:
            continue
        for tgt in range(d):
            if tgt == src:
                slopes[src][tgt] = 1.0
                continue
            ys = [p[1][tgt] for p in pts]
            my = sum(ys) / len(ys)
            cov = sum((xv - mx) * (yv - my) for xv, yv in zip(xs, ys))
            b = cov / denom
            if abs(b) < 0.08:
                b = 0.0
            slopes[src][tgt] = max(-2.5, min(2.5, b))

    base_mu = list(obs_mean)
    if all_do_records:
        for tgt in range(d):
            vals = [st[tgt] - slopes[v_i][tgt] * val for v_i, val, st in all_do_records if v_i != tgt]
            if vals:
                base_mu[tgt] = sum(vals) / len(vals)

    res_std = list(obs_std)
    if all_do_records:
        for tgt in range(d):
            errs = []
            for v_i, val, st in all_do_records:
                if v_i == tgt:
                    continue
                pred = base_mu[tgt] + slopes[v_i][tgt] * val
                errs.append((st[tgt] - pred) ** 2)
            if errs:
                res_std[tgt] = max(0.30, min(4.0, math.sqrt(sum(errs) / len(errs)) * 1.15))

    return {
        "d": d,
        "obs_mean": obs_mean,
        "slopes": slopes,
        "base_mu": base_mu,
        "res_std": res_std,
    }


def predict(model_state: dict, eval_queries: list[dict]) -> list[tuple[float, float]]:
    obs_mean = model_state["obs_mean"]
    slopes = model_state["slopes"]
    base_mu = model_state["base_mu"]
    res_std = model_state["res_std"]

    preds: list[tuple[float, float]] = []
    for q in eval_queries:
        do_map = q["do"]
        tgt = int(q["target"])
        if tgt in do_map:
            preds.append((float(do_map[tgt]), 0.05))
            continue
        mu = base_mu[tgt]
        for k, v in do_map.items():
            mu += slopes[int(k)][tgt] * (float(v) - obs_mean[int(k)])
        sig = min(5.0, res_std[tgt] * (1.0 + 0.15 * max(0, len(do_map) - 1)))
        preds.append((mu, sig))
    return preds
'''
````

#### evaluate_agent_suite_v2　L587–676

````python
def evaluate_agent_suite_v2(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_V2,
) -> dict[str, Any]:
    ok_ast, ast_errs = audit_agent_ast_v2(agent_code, max_lines=max_lines)
    if not ok_ast:
        return {
            "ok": False,
            "ast_errors": ast_errs,
            "mean_score": -100.0,
            "crash_count": len(worlds) * len(seeds),
            "timeout_count": 0,
            "line_count": len(agent_code.replace("\r\n", "\n").splitlines()),
            "ast_stmt_count": 0,
            "per_world": [],
        }

    per_world: list[dict[str, Any]] = []
    all_scores: list[float] = []
    crashes = 0
    timeouts = 0

    for idx, w in enumerate(worlds):
        eid = f"E{idx + 1}"
        runs = []
        for s in seeds:
            r = evaluate_agent_world_v2(
                agent_code,
                w,
                seed=s,
                time_budget_sec=TIME_BUDGET_SEC,
                max_lines=max_lines,
                skip_ast_check=True,
            )
            j = r["judge"]
            all_scores.append(float(j["score"]))
            if not r["ok"]:
                crashes += 1
            if r["error_type"] == "TimeoutError":
                timeouts += 1
            runs.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "error_detail": r["error_detail"],
                    "score": j["score"],
                    "mean_nll": j["mean_nll"],
                    "mean_abs_z": j["mean_abs_z"],
                    "overconf_rate": j["overconf_rate"],
                    "budget_used": r["budget_used"],
                    "obs_vs_do_gap": r["obs_vs_do_gap"],
                    "wall_ms": r["wall_ms"],
                }
            )
        per_world.append(
            {
                "anon_id": eid,
                "world_id": w["world_id"],
                "family": w["family"],
                "n_vars": w["n_vars"],
                "budget": w["budget"],
                "prior_claim_edges_count": len(w["prior_claim"].get("edges", [])),
                "mean_score": round(sum(x["score"] for x in runs) / len(runs), 4),
                "mean_nll": round(sum(x["mean_nll"] for x in runs) / len(runs), 4),
                "mean_abs_z": round(sum(x["mean_abs_z"] for x in runs) / len(runs), 4),
                "overconf_rate": round(sum(x["overconf_rate"] for x in runs) / len(runs), 4),
                "mean_budget_used": round(sum(x["budget_used"] for x in runs) / len(runs), 2),
                "mean_obs_vs_do_gap": round(sum(x["obs_vs_do_gap"] for x in runs) / len(runs), 4),
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs) / len(runs), 1),
                "runs": runs,
            }
        )

    lf = agent_code.replace("\r\n", "\n")
    return {
        "ok": (crashes == 0 and timeouts == 0),
        "ast_errors": [],
        "mean_score": round(sum(all_scores) / max(1, len(all_scores)), 4),
        "stdev_score": round(statistics.pstdev(all_scores), 4) if len(all_scores) > 1 else 0.0,
        "crash_count": crashes,
        "timeout_count": timeouts,
        "line_count": len(lf.splitlines()),
        "ast_stmt_count": count_ast_stmts(lf),
        "code_lf_sha12": sha12_text(lf),
        "per_world": per_world,
    }
````
