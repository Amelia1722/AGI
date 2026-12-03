# RFC_R2D_THINKING_REPL_Z3_CEGIS.md — Phase R2 Stage R2-D（`Qwen3-4B-Thinking-2507` × 対話型 Python REPL 実験観察 × 実 Z3 穴埋め CEGIS × Hybrid Test-Time Scaling）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN (v2.0 改訂)`（2026-11-30 制定・2026-12-01 v1.1 追補・2026-12-01 v2.0 改訂 — Stage R2-D Step 0v2 独立監査 §5.15 にて `Thinking-2507` ゼロショット短尺強制の Post-Think CoT Leakage が 2 回連続と確定したことを受け、ユーザー承認［案 1 で 15 分 REPL 実効性検証 → 通過時に案 2 本丸へ接続］により §4.5・§5 を改訂）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（§0 北極星・§1 6 大禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. アーキテクチャ全体像（科学実験 REPL × Thinking 構造発想 × 実 Z3 厳密穴埋め）

盲検 I/O 課題における「4B モデルの暗算ミスによる非多項式構造の誤発想」を解消するため、OS 隔離 Python 実験（CodeARC / Scientific REPL 原理）と思考特化 4B（`Qwen/Qwen3-4B-Thinking-2507`）と既存実証済みの実 Z3 穴埋め器（`rsi/z3_sketch_synthesizer.py`）を結合する。

```text
[Step 0: 15〜20 分 Fail-Fast A/B スモーク（本 RFC 初段・Train 8 問のみ・Hold-out 非接触）]
  ├─ (a) Qwen/Qwen3-4B-Thinking-2507 (4-bit NF4 + PagedAdamW8bit) 4-step QLoRA・VRAM・lora_scale=0.0・構文 6/6
  └─ (b) AirGapGuard ON (external_ai_calls_phase_b == 0) 下で Train 8 問 (実 Z3) A/B 直接比較：
         Arm A (REPL なし): Thinking 4B 並列 N=4 → 実 Z3 穴埋め＆検証フィルタ
         Arm B (REPL あり): Turn 1 科学実験プローブ (OS 隔離, stdout<=240字, 2.0s)
                           → 観察結果付き Turn 2 Thinking 4B 並列 N=4 → 実 Z3 穴埋め＆検証フィルタ
         → 最良 Arm で Train >= 4/8（うち非多項式 >= 2 問）達成時のみ Step 1/2 本進化へ進出
```

---

## 2. モデル契約および `<think>` 安全コード抽出仕様

1. **対象ローカルモデル**：`Qwen/Qwen3-4B-Thinking-2507`（4-bit NF4, `bnb_4bit_compute_dtype=bfloat16`, `bnb_4bit_use_double_quant=True`, `PureTorchLoRALinear rank=8/alpha=16.0`, `PagedAdamW8bit`, `gradient_checkpointing=True`, `enable_input_require_grads()`, Chunked CE）。
2. **`</think>` 以降優先のコード抽出器（重要欠陥防止）**：
   - `Thinking` モデルは `<think>...</think>` の内部にも試行錯誤のコード断片や ```python ブロックを出力する場合がある。
   - したがって、コード抽出時は必ず **`</think>` タグ以降の本文から最後の有効な ` ```python ... ``` ` ブロックを優先抽出** し、`</think>` が存在しない場合のみ全文末尾のブロックを抽出する関数を実装し、単体テストで検証する。
   - 停止基準（`stop_on_closed_fence`）は `<think>` 内の途中のフェンスで誤停止しないよう、**`</think>` 出力後にのみ閉じフェンス停止を発火させる**（または `max_new_tokens = 2048` まで自然停止させる）。
3. **VRAM・衛生制約（不変）**：`Peak Process VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、終了後 `python_gpu_procs_after_exit == 0`、サブプロセス CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`、`lora_scale=0.0` 誤差 `0.0`、`safetensors` 往復誤差 `0.0`。
4. **In-Sampler Thinking Budget Forcing（v1.1 追補 — 予算制御欠陥の根絶）**：
   - `rsi/local_lora_trainer.py` にバッチ行単位の **`ThinkingBudgetLogitsProcessor`**（`transformers.LogitsProcessor` 継承）を実装する。
   - **行別状態追跡（バッチ `B >= 1` 必須）**：生成開始位置 `prompt_len` 以降で各バッチ行 `b` が自力で `</think>` トークン（例：Qwen3 単一トークン `151668`）を出力済みかをデバイス上テンソル（毎ステップ `.item()` CUDA 同期禁止）で追跡する。
   - **強制注入条件**：`gen_steps >= max_thinking_tokens` かつ未閉鎖の行 `b` のみ、ロジットを上書きして強制終端列（`</think>` ID＋改行 ID、計 2 ステップ以内）を出力させ、注入完了後は通常サンプリングへ復帰して ` ```python ... ``` ` コードブロックを出力させる（既に自力で `</think>` を閉じた行のロジットには一切干渉しない）。
   - **v1.1 推奨トークン予算**（`</think>` 閉鎖率 100% と Fail-Fast 所要時間短縮の両立）：
     - Arm B Turn 1（REPL プローブ生成）：`max_thinking_tokens = 512`, `max_new_tokens = 896`（コード枠 384 tok 保証）。
     - Arm A および Arm B Turn 2（構造合成・`HOLE_k` スケッチ生成）：`max_thinking_tokens = 1024`, `max_new_tokens = 1536`（コード枠 512 tok 保証、`</think>` 後の閉じフェンス停止維持）。

---

## 3. 対話型 Python 科学実験 REPL 契約（Phase R1b の罠の事前封鎖）

ドメイン非依存の実験プローブ実行器（`rsi/r2d_repl_cegis_engine.py` 新設、既存 `rsi/scientific_repl.py` / `rsi/z3_sketch_synthesizer.py` / `rsi/airgap_guard.py` を再利用可能、`audit_rsi_core_purity` PASS 厳守）は以下 4 ロックを強制する：

1. **ゼロリーク隔離**：実験スクリプトへ渡すデータは可視 `train_examples`（`EXAMPLES = [(inp_i, out_i), ...]`）のみ。Hold-out・オラクル・カテゴリ名は 1 バイトも露出禁止（`EvalLeak == 0`, `holdout_touched == false`）。
2. **OS 隔離＆AST 安全**：`ToolExecutionProtocol`（Win32 Job Object, `timeout_sec = 2.0s`, `max_memory_mb = 256`, `allow_network = False`）で実行し、`audit_rsi_candidate_ast`（危険 import 禁止）を通過したプローブのみ実行する。
3. **`stdout` コンテキスト汚染の物理遮断**：プローブ実行結果の返却テキストは **`<= 240 文字`（改行正規化・末尾切り詰め）** にハード制限し、Phase R1b（§4.3）で発生した 400 文字汚染による性能劣化を防止する。
4. **直答フォールバック**：Turn 1 でモデルが実験プローブではなく直接 `def solve(x):`（または `HOLE_k` スケッチ）を出力した場合は、即座に Z3 穴埋め＋Train 実行検証へ回し、全訓練例通過なら Turn 2 をスキップする。実験プローブを実行した場合のみ、240 文字以内の観察結果を付与して Turn 2 で並列 `N = 4` スケッチ生成＋Z3 穴埋めを行う。

---

## 4. Step 0（Fail-Fast A/B 比較スモーク）厳密仕様＆定量 Go / No-Go ゲート

Step 1/2（GRPO 進化＋Sealed Hold-out 7 群本実証）の実装へ進む前に、必ず Step 0 を単独完了し、独立監査 `PASS` を取得する。

### 4.1 必須オフライン回帰テスト（`audit/test_rsi_r2d_repl_cegis.py` 新設、4 件以上・全 pytest 100 件以上 PASS）
1. **Test 1（純粋性・不可侵）**：新設・改修ファイルに `pickle`/`torch.save`/`torch.load`/`app/`・特定ベンチ語彙がゼロ、`audit_rsi_core_purity` PASS。
2. **Test 2（`</think>` 以降優先抽出＆誤停止防止）**：`<think>` 内部に誤った ` ```python def solve(x): return 0 ``` ` が含まれ、`</think>` 後に正しい ` ```python def solve(x): return x + 1 ``` ` がある応答から、後者のみを確実に抽出すること。
3. **Test 3（REPL プローブ隔離・`stdout <= 240 文字` 制限・危険操作遮断）**：OS 隔離実行で `EXAMPLES` の差分計算等の無害プローブが正常動作し、長大出力が `<= 240 文字` に切り詰められ、危険 import が拒否されること。
4. **Test 4（A/B ハーネス・`AirGapGuard`・ゼロリーク）**：モックモデルで Arm A（REPL なし）と Arm B（REPL あり）が同一 `N=4` 予算・`external_ai_calls_phase_b == 0`・`holdout_touched == false`・`EvalLeak == 0` で完走すること。

### 4.2 Step 0 実機計測（`rsi_r2d_0_thinking_repl_ab_smoke.py` 新設、出力：`sandbox_outputs/rsi_r2d/stage_r2d_0_ab_smoke_seed0.json`）
- **Phase A 資産再利用**：`--reuse-phase-a-from sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json`（SHA-256 `8dd24092c4d3` 照合・実 Z3 8/8 再確認・LILO 3 概念 `eval_polynomial`, `accumulate_prefix_scan`, `converge_state` 利用）。
- **項目 (a)**：`Qwen/Qwen3-4B-Thinking-2507` 4-step QLoRA スモーク（`batch_size=1`, `PagedAdamW8bit`, `lora_scale=0.0` 誤差 `0.0`, `safetensors` 往復 `0.0`, VRAM 上限確認）＋基礎構文回帰 `6 / 6`（`max_new_tokens=1024`）。
- **項目 (b)**：`AirGapGuard` ON（`external_ai_calls_phase_b == 0`）・`MathAlgoArena` Train 8 問（実 Z3 検証・LILO 3 概念＋Z3 穴埋め器有効）での A/B 直接対決：
  - **Arm A（REPL なし・並列 `N=4`, `temp=0.6`, `max_new_tokens=2048`）**
  - **Arm B（REPL あり・Turn 1 科学実験プローブ 1 回［`stdout <= 240 文字`, `timeout=2.0s`］→ Turn 2 並列 `N=4`, `temp=0.6`, `max_new_tokens=2048`）**
  - 各 Arm の `pass@1`・`pass@4`・非多項式突破数（`T0_03, T0_04, T1_01..T1_04`）・`concept_lib` 非 `None` 呼出数・Z3 SAT 数・トークン長分布（`p50/p95/max`）・`tokens_per_sec`・所要秒・Arm B の有効プローブ率を記録。

### 4.3 Step 0 定量 Go / No-Go ゲート（出力時点で必ず停止・独立監査提出）
- **GO（勝者 Arm を正式採用し Step 1/2 本進化へ進出）**：
  1. 凍結 39 ファイル差分 `0`、不変 3 ファイル・両マニフェスト・過去出力無改変、全 `pytest`（100 件以上）PASS。
  2. `Qwen/Qwen3-4B-Thinking-2507` QLoRA スモーク全通過（有限損失・非ゼロ勾配、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`、`PeakProc <= 5,632 MiB`、`PeakGPU <= 9,216 MiB`、`python_gpu_procs == 0`、サブプロセス差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`、構文 `6/6`）。
  3. `holdout_touched == false`、`EvalLeak == 0`、`external_ai_calls_phase_b == 0`。
  4. **Arm A または Arm B の最良側で、`MathAlgoArena` Train 8 問（実 Z3）の解決数が `>= 4 / 8` かつ非多項式課題（`T0_03, T0_04, T1_01..T1_04`）から `>= 2` 問を突破すること**。
- **NO-GO**：上記いずれか未達の場合は Step 1 へ進まず停止し、独立監査へ提出する。

### 4.4 Step 0v2 追補ゲート（v1.1 — カテゴリ A 未発火バグ修正・極小スモーク先行確認）
1. **追加必須単体テスト（Test 5）**：`audit/test_rsi_r2d_repl_cegis.py` に `ThinkingBudgetLogitsProcessor` のバッチ単体テストを追加し、`batch_size >= 2` で「自力閉鎖済みの行」には干渉せず「上限到達した未閉鎖行」のみに `</think>` 終端列を強制注入して通常サンプリングへ復帰することを確認する（全 pytest 101 件以上 PASS）。
2. **極小スモーク先行確認（ルール 2 カテゴリ A 義務：約 3〜5 分）**：Train 8 問全量 A/B を走らせる前に、非多項式 2 問（例：`T0_03`, `T1_01`, `N=2`）のみで Budget Forcing の実機疎通を確認し、`think_closed_rate == 100%` かつ `effective_probe_count >= 1/2` を確認してから全量 Step 0v2 へ進む（未達なら即停止）。
3. **成果物保全・出力パス**：旧出力 `sandbox_outputs/rsi_r2d/stage_r2d_0_ab_smoke_seed0.json`（`d6a775fa4c05`）は改変・上書き禁止とし、新規計測結果は `sandbox_outputs/rsi_r2d/stage_r2d_0v2_ab_smoke_seed0.json` へ保存する。§4.3 の Go / No-Go 定量ゲート基準（Train `>= 4/8` かつ非多項式 `>= 2/6`・VRAM・構文・外部遮断・Hold-out 非接触）は一切緩和しない。追加指標として各 Arm の `think_closed_rate`・`forced_think_close_count`・Arm B の `effective_probe_rate` を必ず JSON へ出力する。

### 4.5 Step 0-I（v2.0 — `Instruct-4B` × 多ターン対話型 REPL［最大 3 ターン］× 並列 `N=4` × 実 Z3 穴埋め 15 分実効性検証）
`Qwen/Qwen3-4B-Thinking-2507` のゼロショット短尺強制における Post-Think CoT Leakage（§5.15）を切り離し、対話型 Python REPL と実 Z3 穴埋めの実効性そのものを 10〜15 分（ルール 5 厳守）で直接検証する。

1. **対象モデル・生成契約**：
   - `Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4 + `StaticCache`、`<think>` ブロックなし、`stop_on_closed_fence=True` 有効、`ThinkingBudgetLogitsProcessor` は不使用）。
   - 基礎構文回帰 `6 / 6`（`max_new_tokens=512`）を実行し、QLoRA 4-step 疎通は既に独立監査済の R2-B0/B1v2/C 証跡（`307294c49f59` / `f15cb2cc55d9` / `4618718b316b`）を前提とする。
2. **A/B 公平比較設計（`AirGapGuard` ON・`external_ai_calls_phase_b == 0`・`holdout_touched == false`・`EvalLeak == 0`・Phase A 再利用 `8dd24092c4d3`）**：
   - **Arm A（REPL なし対照群）**：`max_turns = 1`・並列 `N = 4`（`temp = 0.6`, `max_new_tokens = 768`）→ 実 Z3 穴埋め＆可視 Train 検証フィルタ。
   - **Arm B（多ターン対話型 REPL 群・`max_turns = 3`）**：
     - **Turn 1（実験プローブ 1 または直答）**：`max_new_tokens = 512`, `temp = 0.2`。可視 `train_examples`（`EXAMPLES`）のみを渡し、診断スクリプトを実行（OS 隔離, `timeout = 2.0s`, `max_memory_mb = 256`, `stdout <= 240 文字`）または `def solve(x):` 直答（Z3 穴埋め＋全可視 Train 通過時は Turn 2/3 スキップ）。
     - **Turn 2（自己修正・追加実験 2 または直答）**：Turn 1 未解決課題のみ。Turn 1 のコードと観察 `stdout`（実行エラー時はエラー要約 `<= 240 文字` を返却し *ReTool* 型自己修正を許容）を提示し、追加プローブまたは `def solve(x):` 直答（`max_new_tokens = 512`, `temp = 0.3`）。直答が全可視 Train 通過なら Turn 3 スキップ。
     - **Turn 3（最終並列統合）**：Turn 1–2 未解決課題のみ。Turn 1・2 の全観察結果（各 `<= 240 文字`）を付与し、並列 `N = 4`（`temp = 0.6`, `max_new_tokens = 768`）で `concept_lib`＋`HOLE_k` スケッチを生成し、実 Z3 穴埋め＆可視 Train 検証フィルタへ投入する。
3. **追加必須単体テスト（Test 6）**：
   - `audit/test_rsi_r2d_repl_cegis.py` に **3 ターン多ターン REPL＋エラー自己修正テスト**（Turn 1 プローブが例外／エラーを返した際に Turn 2 へ `<= 240 文字` のエラー要約が渡り、Turn 2 で修正プローブが成功して Turn 3 へ観察結果が引き継がれ、かつ `EvalLeak == 0` であること）を追加し、全オフライン pytest（102 件以上）PASS を確認する。
4. **成果物保全・出力パス・定量 Go / No-Go ゲート**：
   - 過去出力 `stage_r2d_0_ab_smoke_seed0.json`（`d6a775fa4c05`）および `stage_r2d_0v2_micro_smoke_seed0.json`（`065b3ea8c660`）は改変・上書き禁止とし、新規計測結果は **`sandbox_outputs/rsi_r2d/stage_r2d_0i_instruct_repl_ab_seed0.json`** へ保存する。
   - **厳格 GO 基準（§4.3 無緩和＋REPL 実発火確認）**：
     1. 凍結 39 ファイル差分 `0`、不変 3 ファイル・両マニフェスト・過去出力無改変、全 pytest（102 件以上）PASS。
     2. `holdout_touched == false`、`EvalLeak == 0`、`external_ai_calls_phase_b == 0`。
     3. VRAM・衛生・構文：`PeakProc <= 5,632 MiB`、`PeakGPU <= 9,216 MiB`、`subproc_delta_median <= 32 MiB`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、構文 `6/6`。
     4. **突破基準**：最良 Arm で `MathAlgoArena` Train 8 問（実 Z3）が **`>= 4 / 8`** かつ非多項式（`T0_03, T0_04, T1_01..T1_04`）が **`>= 2 / 6`**（Arm B 勝者時は `effective_probe_rate >= 0.50`）。
   - JSON には `arm_b_strictly_beats_arm_a`・ターン別有効プローブ率（`turn1_effective_probe_rate`, `turn2_effective_probe_rate`, `overall_effective_probe_rate`）・自己修正成功数・非多項式別解決詳細・Z3 SAT 数を必ず記録し、Step 1 へ進まずここで停止して独立監査へ提出する。

---

## 5. Step 1 / Step 2（Step 0-I GO 後の本丸案［案 2］接続および無緩和出口基準）

Step 0-I で REPL 実効性と突破ゲート（`GO`）を確認後、ローカル RTX 3080 内で理論到達天井を最大化する **異種役割分離 × ReTool 型短尺 TIR Cold-Start SFT → オンポリシー GRPO（案 2 本丸）** の L2 細部を確定して Step 1/2 へ接続する：

1. **異種役割分離**：Turn 1〜2 の高速・無漏洩な多ターン Python REPL 実験係を `Qwen/Qwen3-4B-Instruct-2507` が担当し、得られた実測 `stdout` を受けて最終構造統合・`concept_lib` 再利用・`HOLE_k` 出力を **短尺思考適応済 `Qwen/Qwen3-4B-Thinking-2507`**（Phase A 資産から合成した 300〜700 tok の簡潔 `<think>...</think>`＋REPL 観察＋`HOLE_k` 軌跡で Cold-Start TIR-SFT した LoRA）が担当する（または Step 0-I の `Instruct-4B` 単体が十分高スコアなら単一モデル TIR-GRPO との比較で優位側を採用）。
2. **Step 1（未見非多項式 AZR 含む 2 段階ローカル進化プロファイル）** → **Step 2（Sealed Hold-out 8［Tier 2/3, 実 Z3］公平 7 群比較・無緩和出口基準）**：Tier 3 `>= 1/4`・`G_local_final > G_0_local`・`> ablation_sft_distill_only`・`> ablation_no_concept_lib`・`> ablation_no_weight_update`・`> no_llm_pure_search`・`>= agy_1shot_ref`・Gate 0/1/4 全 PASS。
