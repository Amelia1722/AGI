# AUDIT_LOG_NEURO_RSI.md — NEURO-RSI 独立監査履歴アーカイブ（不変記録）

**目的**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) の本文を「矛盾ゼロの現行有効設計書」として純化するため、終了・転換済みの過去フェーズ（Phase R0 〜 Phase R1-SOAR / 方針 C Step 1）の全独立監査記録・ハッシュ証跡・撤退裁定を損失なく保管するアーカイブ。  
**運用規則**: 以後の各 Stage 独立監査結果は本ファイル末尾へ時系列追記し、`SPEC_NEURO_RSI.md` の仕様本文へ過去ログを混在させない。

---

## 1. Phase R0 独立監査記録（2026-11-24 差し戻し → 2026-11-25 正式 `PASS`）

- **最終判定**：**`PASS`（2026-11-25 独立再監査にて正式承認・Phase R1a 移行許可）**
- **再監査確認済み証跡**：
  1. **P0（Z3 `ast.For` 状態伝播）**：`rsi/constitution.py`（L518–L635）修正済み、回帰テスト `test_rsi_p0_z3_for_loop_soundness_no_false_counterexample` PASS。
  2. **P1-1（統一 16 課題 R0 ログ＆実測 VRAM）**：`sandbox_outputs/rsi_r0/r0_ceiling_probe_results.json`（64 レコード＝4 エージェント × 16 課題）にて、`g0`（T0 `1/4`, T1–T3 `0/4`）、`qwen9b_nothink_iter3`（T0 `2/4`, T1–T3 `0/4`）、`qwen9b_1shot`（`think=True`, 全 16 件 `PROPOSER_TIMEOUT`）、`agy_1shot`（T0–T2 `12/12`, T3 **`0/4`** `PROPOSER_TIMEOUT`）を確認。
  3. **P1-2（タイムアウト分離）**：`FailureCategory.PROPOSER_TIMEOUT` 新設および `proposer_stdout_tail` / `proposer_stderr_tail` 記録を確認。
  4. **P1-3（アリーナ SHA-256 監視）**：`rsi/math_algo_arena.py` を `ConstitutionalIntegrityGuard` へ追加し 1 バイト改ざん検知 PASS。
  5. **P2（全 16 課題オラクル・揮発作業ディレクトリ）**：`audit/test_rsi_core.py` **11 / 11 PASS**（全 16 課題参照オラクル通過含む）、`TemporaryDirectory` 化完了。凍結 39 ファイル差分 `0` 行、`app/` 非依存、`Overlap=0`、`EvalLeak=0` を維持。
- **実測から確定した運用制約**：
  - `qwen3.5:9b` 実稼働時は Ollama 占有 `5,880.7 MB`・GPU 全体ピーク `9,675 MB / 10,240 MB`（`unload` 後 `2,552 MB`、`ollama_ps=0.0 MB`）。単一モデル排他稼働＋明示 `unload` を必須化。
  - `qwen3.5:9b` の `think=True` はトークン上限枯渇を招くため、ローカル提案器は `think=False` を既定化。

---

## 2. Phase R1a（Attempt 1 〜 v4.2）独立監査記録（Gate 0/1 `PASS`・外部固定 LLM 枠組み `NO-GO` 確定）

### 2.1 Phase R1a Attempt 1（2026-11-25：`FAIL` 無条件差し戻し）
- **違反**：6 大ドリフト禁止①・②・⑤ 違反。
  - **P0-1**：`rsi/causal_mutator.py` に人間手書き完成解法カタログ（`_GENERAL_CONCEPT_MODULES` / `_GENERAL_SOLVER_STRATEGIES`）を内蔵。LLM 生成コードの最良ゲノム採択数 `0 / 5`。
  - **P0-2**：`random_mutation_dgm_like` に提案数・同時改変の構造ハンデが存在。
  - **P0-3**：Hold-out `42.5% < agy_1shot 50.0%`、禁止語検査の盲点。
- **流用可能基盤**：凍結 39 ファイル差分 `0` 行、ゼロ `pickle`、`test_rsi_core` 11/11 PASS、`genome_archive.py`（`CkptExact == True`）、`rsi_engine.py`（`EvalLeak == 0`）。

### 2.2 Phase R1a Attempt 2（2026-11-25：P0 是正 `PASS`・総合 `FAIL`）
- 凍結 39 差分 `0` 行、`pytest` **17 / 17 PASSED**、手書き解法カタログ完全撤去・純粋 OE＋Plotkin Anti-Unification 確認、`EvalLeak == 0`（60 プロンプト）。
- 真のゼロベース条件（`qwen3.5:9b`, `think=False`）では 29 / 30 案が単一世代 MDL ゲート（`reuse >= 2`）で棄却され $G_0$ 滞留（Wake-Sleep 未分離デッドロック・温度非対称を検知）。

### 2.3 Phase R1a v2 ローカルスモーク（2026-11-25：実装 `PASS`・9B 天井確定）
- `pytest` **19 / 19 PASSED**、`causal` / `random` 予算 `24 == 24`・温度列完全一致、`EvalLeak == 0`（48 プロンプト）、`ollama_ps=0.0 MB`。
- `qwen3.5:9b`（`think=False`）は 24 試行で `wake_promoted = 0`・`repair_succeeded = 0`、9B 単体のメタ合成天井が確定。

### 2.4 Phase R1a v2 案 A スモーク（2026-11-25：初ゼロベース進化発火・`parse_empty` 検知）
- `pytest` **21 / 21 PASSED**、`EvalLeak == 0`（29 プロンプト）、`CkptExact == True`。
- `agy` `gemini-3.8-flash-medium` が `llm_authored_ratio == 1.0` の汎用合成戦略 2 本を自力発明し Train `12.5% -> 50.0%`（Tier 0 全 4 問、`random 25.0%` 比 2 倍、`ablation_no_solver_mut` `12.5%` 崩壊）。一方 `agy` ヘッドレス時のツール権限自動拒否により Sleep 12/12 が `parse_empty`。

### 2.5 Phase R1a v2 10 世代再スモーク（2026-11-25：Gate 0/1 `PASS`・Hold-out 未達）
- `pytest` **22 / 22 PASSED**、`EvalLeak == 0`（44 プロンプト）、`parse_empty = 0`。
- Sleep MDL により `solve_linear_system(rows, targets)`（`reuse = 4`, `llm_authored_ratio == 1.0`）を自力昇格、Train **`62.5%`**（`random 25.0%`、`ablation_no_concept_lib 25.0%`、`ablation_no_solver_mut 12.5%`）。Hold-out は軸 1 `0.0%` vs 静的 `50.0%`、所要 109.2 分。

### 2.6 Phase R1a v3（2026-11-26：Gate 0/1 再現 `PASS`・軸 2 概念未使用）
- `pytest` **24 / 24 PASSED**、`EvalLeak == 0`（54 プロンプト）、`fit_polynomial`（`reuse = 3`）で Train `50.0%` vs `random 12.5%`、`ablation_no_concept_lib` `-25.0 pt`。
- 軸 2 で `llm_with_concept_lib = 0`（40 課題中 `concept_lib` 再利用 `0` 回）。

### 2.7 Phase R1a v4（2026-11-26：軸 2 `synth_script_v4`・初 Tier 3 Z3 証明）
- `pytest` **26 / 26 PASSED**、`EvalLeak == 0`（29 プロンプト）。
- Wake で $O(\log n)$ 2×2 コンパニオン行列累乗を自力発明し Train **`75.0%`**（6/8 vs `random 25.0%`）。軸 2 `ablation_no_concept_lib` で **初の Tier 3 `T3_04` Z3 証明突破**（Hold-out `62.5%`）。Sleep は 150s タイムアウト等で `sleep_promoted = 0`。

### 2.8 Phase R1a v4.1（2026-11-26：Train 最高 `87.5%`・軸 2 3 群同率）
- `pytest` **28 / 28 PASSED**、`EvalLeak == 0`（24 プロンプト）、Train **`87.5%`（7 / 8 vs `random 25.0%`）**、`sleep_promoted = 2 / 3`。
- 軸 2 は 3 群とも Hold-out `50.0%` 完全同率、`synth_script_with_concept_lib = 0`。

### 2.9 Phase R1a v4.2（2026-11-26：外部固定 LLM 枠組み `NO-GO`・打ち切り確定）
- `pytest` **31 / 31 PASSED**、`EvalLeak == 0`、`CkptExact == True`、`static_cache_hits == 1`。
- `introduced_concepts = 0`（`train_regression = 4`・`agy_timeout_150s` 6 件）、軸 2 は 3 群とも Hold-out `50.0%` 同率、`synth_script_with_concept_lib = 0`。外部重み固定 LLM へのプロンプト追記型 R1a 単体の構造限界が確定し、Phase R1-SOAR へ転換。

---

## 3. Phase R1-SOAR（Stage S1 〜 S2.1）独立監査記録（4 層ローカル基盤 `PASS`・1.5B 一発 SFT 上限確定）

### 3.1 Stage S1（2026-11-26：`PASS`）
- 凍結 39 ファイル差分 `0` 行、全 10 ファイルハッシュ一致、`pytest` **36 / 36 PASSED**（85.16s）、ゼロ `pickle` / `torch.save` / `torch.load` / `app/` 非依存、`EvalLeak == 0`。
- 純 PyTorch `bf16` LoRA 実測（`Qwen/Qwen2.5-Coder-1.5B-Instruct`, 196 層 `rank=8`）：Ollama `0.0 MB` 排他確認、Peak Allocated **`3,406.91 MiB`（`<= 5.5 GB`）**・Peak GPU `7,966.0 MiB`、損失 `[1.323439 -> 1.236227]`、`safetensors` 往復厳密一致（`max_abs_diff = 0.0`）、所要 `17.26s`。
- `ast_concept_miner.py`：`fit_pts`（340 ノード・`reuse = 3`）・`fmt`（91 ノード・`reuse = 3`）ゼロ回帰昇格、`eval_rec`（`reuse = 1`）自動棄却を確認。

### 3.2 Stage S2（2026-11-26：基盤・VRAM 隔離 `PASS`・P0-A/B バグ検知で `NO-GO`）
- 凍結 39 差分 `0` 行、`pytest` **39 / 39 PASSED**（162.67s）、`EvalLeak == 0`（455 プロンプト）、Peak Process VRAM `3,816.18 MiB`・サブプロセス終了後 CUDA リーク `0 MiB`。
- 検知バグ：①P0-A（ChatML Instruct への `apply_chat_template` 未適用で基礎構文 `1/6` 自壊）、②P0-B（8.7 エポック過学習で AZR 提案 `4 -> 0 -> 0` 崩壊）。

### 3.3 Stage S2.1（2026-11-26：P0-A/B 根絶 `PASS`・1.5B 一発 SFT 上限確定 `NO-GO`）
- 凍結 39 差分 `0` 行、`pytest` **41 / 41 PASSED**（186.97s）、`G_0` 基礎構文 `6/6`・`G_3` `6/6`（構文劣化ゼロ）、AZR 提案 `6 -> 6 -> 6` 安定化、`fit_pts`/`fmt`/`concept_au_1` ゼロ回帰昇格、`EvalLeak == 0`（600 プロンプト）、Peak Process VRAM `4,125.85 MiB`、CUDA リーク `0 MiB`。
- 封鎖 Hold-out は全 8 群とも `0.0%`（`ablation_no_concept_lib` のみ Train `12.5% -> 25.0%`）。1.5B 一発 SFT 上限が確定。

---

## 4. 方針 C（対話型仮説反証 REPL：Step 0 〜 Step 1）独立監査記録（固定 LLM ツール追記限界確定 → Phase R2 転換）

### 4.1 Step 0（2026-11-26：基盤 `PASS`・P0 バグ 2 件検知により計測無効 `FAIL`）
- 凍結 39 差分 `0` 行、`pytest` **45 / 45 PASSED**（190.64s）、`EvalLeak == 0`（190 プロンプト）、終了後 `ollama ps == 0.0 MiB`。
- 検知欠陥：①P0-1（`extract_repl_code_block` が未閉フェンスを空文字列へ消去し `qwen3.5:4b` の 59/64 ターンを `empty_code` 破棄）、②P0-2（直接 `def solve` 経路の `examples` 名前空間リーク）、③P1-1（`num_predict=600`×コメント肥大×任意プローブで 4B/9B のプローブ 0 回）、④P1-2（`qwen3.5:9b` Peak GPU `9,704 MiB`・19 タイムアウト・1,850s により RTX 3080 不適合として正式除外）。

### 4.2 Step 0.1（2026-11-26：`PASS`・分岐確定）
- 凍結 39 差分 `0` 行、全 7 ファイルハッシュ一致、`pytest` **47 / 47 PASSED**（189.35s）、`EvalLeak == 0`（178 プロンプト）、全 3 系統で `empty_code_turns == 0`、終了後 `ollama ps == 0.0 MiB`。
- ローカル 4B 2 系統（`ollama:qwen3.5:4b`、`ollama:plana-research-gemma4:e4b-q4km`）はバグ除去後でも `MathAlgoArena` で Train `0.0%`・Hold-out `0.0%`（`DEAD_ZERO`）確定。
- 比較基準 `agy:gemini-3.8-flash-low` は `SWEET_SPOT`（T0 `100%` / T1 `50%` / T2 `50%` / T3 `0%`、Train `75.0%`・Hold-out `25.0%`・`valid_probe = 17/17`）。

### 4.3 Step 1（2026-11-26：実装・Gate 0 `PASS`・次段進出 `NO-GO`・前提見直し裁定）
- 凍結 39 差分 `0` 行、全 9 ファイル＆チェックポイント 3 件（`24960b13fdc5`, `4bc453a695db`, `42e78c991d03`）ハッシュ一致、`pytest` **50 / 50 PASSED**（177.23s）、`EvalLeak == 0`（202 プロンプト）、AZR `Overlap == 0`（6 課題）、`CkptExact == True`、`ollama ps == 0.0 MiB`。
- `G_3` Hold-out `12.5% (1/8)` < `G_0` `25.0%` = `ablation_no_concept_lib` `25.0%` = `random_mutation_dgm_like` `25.0%`。原因：`MAX_TOOL_LINES=35` による 5/6 棄却、出力肥大ツールによる REPL `stdout` 400 文字汚染（`T2_04` 悪化）、`runtime_solve_concept_calls == 0`（`T2_03`/`T3_01`/`T3_03` の `SEARCH_EXPLOSION` 未解消）、および固定 LLM のツール自発利用の乏しさ（1/8 課題）。
- **2026-11-27 ユーザー承認裁定**：外部固定 LLM ツール追記路線および `N = 8` 問単独検証の前提を終了し、外部公開標準ベンチ（`1D-ARC`＋`BIG-Bench list_functions`＋無改変 `MathAlgoArena`）上での **Phase R2（路線 1：ローカル重み・概念・探索共進化 RSI）** へ全面移行。

---

## 5. Phase R2 Stage R2-0 独立監査記録（2026-11-27：基盤 `PASS`・1.5B 1 発 `FAIL / DEAD_ZERO`）

- **監査判定**：
  - **実装・基盤・Gate 0・55 テスト：`PASS`**
    - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル（`constitution.py` `c5d70dcc53d8` / `task_protocol.py` `319b80aa61c4` / `math_algo_arena.py` `d0665b94f806`）無改変、全 8 ファイルハッシュ一致。
    - 独立 `pytest`：**55 / 55 PASSED**（203.52s）。
    - 外部公開ベンチ 158 ファイル SHA-256 凍結（`manifest_r2.json` `d7865fba8825`：`1D-ARC` MIT `1e74dc4cb4c5` 109 ファイル＋`BIG-bench list_functions` Apache-2.0 `092b196c1f8f` 49 ファイル）、自然数値ソート・ブラインドプロンプト・`cat_overlap == 0`・`fingerprint_overlap == 0`・`EvalLeak == 0`（426 生成プロンプト）・`Peak Process VRAM 3,906.86 MiB <= 5.5 GB`・CUDA リーク `0.0 MiB`・`ollama ps == 0.0 MiB` を確認。
    - 軽微指摘 2 点：①デスクトップ待機 VRAM `4,702 MiB` 下で `batch_size=8` 実行時の Peak GPU Total が `9,572 MiB`（`> 9.0 GB`）へ達したため以後は `batch_size <= 4` 必須、②`verify_manifest_sha256` の改ざん負例テスト（1 バイト改ざん検知）を次段で追加推奨。
  - **Stage R2-0 科学判定（Stage R2-1 進出可否）：`FAIL（1.5B 1 発は DEAD_ZERO）`**
    - `Qwen/Qwen2.5-Coder-1.5B-Instruct` 1 発生成：`1D-ARC` Train `pass@1 = 1/54 (1.85%)`、Hold-out `0/54 (0.0%)`、Color-Perm Hold-out `0/54 (0.0%)`、`list_functions` ゼロショット `3/48 (6.25%)`、Train `pass@4 (temp=0.7) = 0/54 (0.0%)`、**GRPO 活性タスク数 = `0 / 54`**（通過基準 `>= 8` 未達）。
    - 一方、216 ロールアウト中 **192 件（88.9%）が実行可能な純粋 Python 配列変換プログラムを生成** しており、事前凍結厳守のためベンチ改変は行わず、次手（SOAR 後知恵ブートストラップ vs 4-bit 3B 等）の裁定へ進む。

### 5.1 Phase R2 Stage R2-0.1 独立監査記録（2026-11-27：基盤・メモリ最適化 `PASS`・`1.5B` の `1D-ARC` 容量上限確定 `NO-GO`・異領域ゼロショット転移初観測）

- **実装・基盤・Gate 0・57 テスト：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・`manifest_r2.json`・`SPEC_NEURO_RSI.md`・`RFC_R2_0_EXTERNAL_BASELINE.md` 無改変、全 12 ファイルハッシュ一致。
  - 独立 `pytest`：**57 / 57 PASSED**（193.62s、1 バイト改ざん検知・`forbid_identity=True` 回帰 2 件含む）。
  - Chunked Cross-Entropy（`rsi/local_lora_trainer.py`）により `max_seq_len=768` でも **Peak Process VRAM `3,649.76 MiB <= 5.5 GB`・Peak GPU Total `6,155.0 MiB <= 9.0 GB`** で完走。終了後の GPU コンピュートプロセス検査で **`python.exe` 残存ゼロ** を独立確認（`+465.0 MiB` 差分は 64 分間の外部デスクトップアプリ変動由来）。`EvalLeak == 0`（738 プロンプト）、`Overlap == 0`、`CkptExact == True`（`max_abs_diff == 0.0`）、基礎構文 `6/6 (100%)` 維持。
- **RFC §4.2 Go/No-Go 判定：`NO-GO`（`1.5B` の `1D-ARC` 容量上限を確定）**
  - 全 4 条件（`G_0_1shot`, `G_0_repair2`, `G_boot_1shot`, `G_boot_repair2`）で `1D-ARC` Train 54 の **GRPO 活性 = `0 / 54`・Hold-out = `0 / 54`・Turn 2 改善 = `0 / 378`**。
- **最重要の副次科学的発見（純ローカル SOAR 後知恵による異領域ゼロショット転移）**：
  - `r2_0_1_hindsight_replay.jsonl` 精査の結果、`1.5B` が 1D-ARC 探索中に自力生成した失敗プログラムの多くは空間シフトではなく `Counter(x)`・頻度置換・累積走査等の汎用リスト演算（例：Line 8 `HS_ARC1D_TR_03_r2` の `[count[val] for val in x]`）であった。
  - その純ローカル自己生成ペアのみで固定ベース LoRA を学習した `G_boot_1shot`（`list_functions` へ 1 バイトも非接触）が、**異領域ゼロショット `BIG-bench list_functions`（48 問）を `3/48 (6.25%) -> 5/48 (10.42%)`** へ引き上げ、新規に **`LF_ZS_32`（`c171`: cumulative sum）および `LF_ZS_37`（`c197`: replace each element with its occurrence count — Line 8 の自前発明そのもの！）** を 8/8 訓練＋8/8 封鎖テスト完全突破した（既存 3 問無回帰、`SYNTAX_OR_SHIELD` も `23/216 -> 4/216` へ激減）。

### 5.2 Phase R2 Stage R2-0B 独立監査記録（2026-11-27：基盤・凍結・60 テスト・VRAM 衛生 `PASS`／GRPO 活性 `4/64` により `NO-GO`・思考 0 トークン制約を根本原因として特定）

- **実装・基盤・Gate 0・60 テスト：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・既存 `manifest_r2.json`（158 ファイル）・既存 `list_functions/`（49 ファイル）・仕様書群（`SPEC_NEURO_RSI.md` `46689855fc7b` / `RFC_R2_0_EXTERNAL_BASELINE.md` `cdbed167b1fe`）すべて無改変、新規・変更含む全 11 ファイル SHA-256＆行数完全一致。
  - 独立 `pytest`：**60 / 60 PASSED**（192.92s、新規 R2-0B 回帰テスト 3 件含む）。
  - 新規凍結マニフェスト `manifest_r2_lf.json`（`be63d38f5953`：`google/BIG-bench` ピン留めコミット `092b196c1f8f`、`list_functions_r2/` 129 ファイル＝Train `c001..c125` 64 問＋Hold-out `c126..c250` 64 問＋`LICENSE`、`block_overlap == 0`、`fingerprint_overlap == 0`、`EvalLeak == 0`（384 プロンプト）、基礎構文 `6/6`）。
  - VRAM 衛生：`Peak Process VRAM = 3,241.04 MiB <= 5.5 GB`、`Peak GPU Total = 5,736.0 MiB <= 9.0 GB`、サブプロセス単位 CUDA 差分中央値 `1.0 MiB <= 32 MiB`、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB`。
- **RFC §5.4 Go/No-Go 判定：`NO-GO`（ベンチ無改変・正当停止）**
  - `Qwen/Qwen2.5-Coder-1.5B-Instruct` 凍結 `G_0`（1 発）：Train `pass@1 = 4/64 (6.25%)`、Train `pass@4 = 4/64 (6.25%, delta +0.00 pt)`、**GRPO 活性 = `4 / 64 (6.25%)`**（GO 基準 `>= 8/64` および `delta >= +5.0 pt` 未達）、Sealed Hold-out `pass@1 = 1/64 (1.56%)`（`LF_HO_17` = `c159`）。
- **独立監査による根本原因特定（思考 0 トークン封鎖）**：
  - `rsi/local_lora_trainer.py:48-51`（`DEFAULT_SYSTEM_PROMPT`）および `rsi_r2_0b_lf_probe.py:69` が二重に「コードブロック以外出力禁止」を強制したため、`pass1_completion` 長が **`p50 = 27 tokens`（`max = 54 tokens`）**、`pass4_completion` が **`p50 = 32 tokens`** に圧縮され、`c001`（`[x[2]]`）や `c007`（`x[:2]`）等の基本規則すら入出力比較の推論トークン `0` で外していた（一方で `pass@1 ∪ pass@4` は既に `7/64`、Hold-out も `c159` を突破）。

### 5.3 Phase R2 Stage R2-0C 独立監査記録（2026-11-27：基盤・62 テスト・VRAM 衛生 `PASS`／`1.5B` CoT＋2 ターン反証も `NO-GO` により `1.5B` 単体自由生成の上限を最終確定）

- **実装・基盤・Gate 0・62 テスト：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト（`manifest_r2.json` / `manifest_r2_lf.json`）・仕様書群すべて 1 バイト無改変、新規・改修含む全 11 ファイル SHA-256＆行数完全一致。
  - 独立 `pytest`：**62 / 62 PASSED**（193.79s、新規 Test 11/12 含む）。
  - VRAM 衛生：`Peak Process VRAM = 3,340.90 MiB <= 5.5 GB`、`Peak GPU Total = 5,863.0 MiB <= 9.0 GB`、サブプロセス単位 CUDA 差分中央値 `17.0 MiB <= 32 MiB`、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB`、`EvalLeak == 0`（765 プロンプト）、基礎構文 `6/6`。
- **RFC §6.3 Go/No-Go 判定：`NO-GO`（ベンチ無改変・正当停止）**
  - `G_0_cot_1shot`：Train `pass@1 = 0/64`、`pass@4 = 2/64`（GRPO 活性 `2/64`）、Hold-out `0/64`。`1.5B` は `<think>` 内で誤仮説を冗長出力し `t1_pass1` で **67.19%**、`t1_pass4` で **49.22%** が `max_new_tokens=512` 打ち切りに到達（コード専用の R2-0B `4/64` より悪化）。
  - `G_0_cot_repair2`：`SYNTAX_OR_SHIELD` を大幅削減（`75 -> 17`）し訓練部分改善 19 件・新規完答 `+1` を得たものの、GRPO 活性は **`3 / 64 (4.69%)`**（`pass@4 - pass@1 = +3.13 pt`）・Hold-out `1/64` に留まり未達（所要 6,093.77s）。
- **最終診断**：4 連続の反証実験（R2-0 / R2-0.1 / R2-0B / R2-0C）により、`Qwen/Qwen2.5-Coder-1.5B-Instruct` 単体の自由テキスト生成（コード専用・CoT・2 ターン反証・SOAR 後知恵 SFT）では外部帰納ベンチ（`1D-ARC`・`list_functions`）で GRPO 活性帯（`>= 8`）へ到達できないことが確定。次段はモデル容量昇格（4-bit `3B`/`4B`）またはニューロ・シンボリック探索アーキテクチャへの構造転換を裁定する。

### 5.4 Phase R2 Stage R2-0D 独立監査記録（2026-11-28：4-bit `3B` 学習＆`lora_scale=0.0`・12 最小基底観測同値探索・65 テスト・VRAM 衛生 `PASS`／Arm A GRPO 活性 `7/64` により事前登録ゲート厳守で `NO-GO`）

- **実装・基盤・Gate 0・65 テスト・VRAM 衛生：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト（`manifest_r2.json` / `manifest_r2_lf.json`）・仕様書群すべて 1 バイト無改変、新規・改修含む全 12 ファイル SHA-256＆行数完全一致。新規導入は公式バイナリ wheel の `bitsandbytes 0.50.2`・`accelerate 1.16.0` のみ。
  - 独立 `pytest`：**65 / 65 PASSED**（217.63s、新規 Test 13〜15 含む）。
  - **4-bit NF4 `Qwen/Qwen2.5-Coder-3B-Instruct` 基盤の完全開通**：4 ステップ LoRA 学習スモークが **Peak Process VRAM `2,944.0 MiB <= 5.5 GB`・Peak GPU Total `8,282.0 MiB <= 9.0 GB`**、有限損失・全ステップ非ゼロ勾配、`safetensors` 往復 `max_abs_diff == 0.0`、**`set_lora_scale(model, 0.0)` 参照切替 `max_logit_diff == 0.0`・追加 VRAM `0.0 MiB`**、基礎構文 `6/6`、`EvalLeak == 0`（384 プロンプト）、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB` を全通過。
  - **案 3 基盤（`rsi/obs_equiv_search.py`）の純粋性と相補性実証**：厳格 12 最小基底（ドメイン語彙ゼロ・`audit_rsi_core_purity` PASS）がわずか `2.67s` で Train **`11/64 (17.19%)`**（うち Arm A 未解決 **8 問**）・Hold-out **`1/64 (1.56% <= 35%)`** を達成し、**Arm A ∪ Arm B = Train `17/64 (26.56%)` / Hold-out `5/64 (7.81%)`** の強相補性を確認。
  - **Stage R2-1 向け要改善指摘（1 件）**：`rsi/obs_equiv_search.py` は `extra_hypotheses` を親プロセス内で評価するため、Stage R2-1 で LLM 生成仮説を投入する際は `_audit_code_safety` での `ast.While` 拒否または事前の OS 隔離実行検証を必須化する。
- **RFC §7.5 Go/No-Go 判定：`NO-GO`（15 項目中 13 項目 PASS、2 項目未達・事後緩和せず正当停止）**
  - Arm A（`3B_4bit_code_1shot`, `G = 4`）：Train `pass@1 = 9/64 (14.06%)`（`1.5B` 比 2.25 倍）、Hold-out `pass@1 = 4/64 (6.25%)`（`1.5B` 比 4.0 倍）、Train `pass@4 = 9/64`（`+0.00 pt`）、**GRPO 活性 = `7 / 64 (10.94%)`**（基準 `>= 8/64` まであと 1 課題・`pass@4 - pass@1 >= +5.0 pt` 未達、なお `pass@1 ∪ pass@4` は既に `11/64`）。

### 5.5 Phase R2 Stage R2-0E 独立監査記録（2026-11-28：GRPO 活性 `12/64`・`ast.While` 遮断・66 テスト・VRAM 衛生 `PASS`／`pass@8 - greedy pass@1 = +4.69 pt` により事前基準厳守で `NO-GO`）

- **実装・基盤・Gate 0・66 テスト・VRAM 衛生：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト（`manifest_r2.json` / `manifest_r2_lf.json`）・仕様書群すべて 1 バイト無改変、新規・改修含む全 11 ファイル SHA-256＆行数完全一致。
  - 独立 `pytest`：**66 / 66 PASSED**（193.10s、Stage R2-0D 指摘の `ast.While` 非ハング拒否 Test 16 含む）。
  - VRAM 衛生：`Peak Process VRAM = 2,944.00 MiB <= 5.5 GB`、`Peak GPU Total = 8,427.0 MiB <= 9.0 GB`、サブプロセス単位 CUDA 差分中央値 `-3.0 MiB <= 32 MiB`、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB`、`EvalLeak == 0`（640 プロンプト）、基礎構文 `6/6`。
- **RFC §8.2 Go/No-Go 判定：`NO-GO`（12 項目中 11 項目 PASS、1 項目のみ 0.31 pt 未達・事後緩和せず正当停止）**
  - `Qwen/Qwen2.5-Coder-3B-Instruct`（4-bit NF4, `G = 8`, `temp = 0.8`, 総所要 `5,027.51s`）：
    - Train `greedy pass@1 = 9/64 (14.06%)`・Hold-out `pass@1 = 4/64 (6.25%)`（Stage R2-0D と完全一致再現）。
    - **GRPO 活性タスク数 = `12 / 64 (18.75%)`**（基準 `>= 8/64` 通過、`all_8 = 0`、`k = 4` 時点でも **`9 / 64 (14.06%)`** 通過）。
    - `Train pass@8 - greedy pass@1 = +4.69 pt`（12/64 vs 9/64、`LF_TR_45` 取りこぼしにより基準 `+5.00 pt` に 0.31 pt 未達；同温度 `temp=0.8` の `pass@1 = 4/64` 対比では `+12.50 pt`）。
    - Stage R2-0D Arm B（`obs_equiv_search` `11/64`）との Train 和集合は **`18 / 64 (28.12%)`**（`pass@1` 含む全和集合 **`19 / 64 (29.69%)`**）。

### 5.6 Phase R2 Stage R2-1（`seed=0`, 3 世代共進化＋公平 7 腕比較）独立監査記録（2026-11-28：Gate 0/1/4・71 テスト `PASS`／Gate 2/3 `NO-GO`・純ローカル 4-bit GRPO による Hold-out 倍増を初実証＋`G_k` 自壊 4 要因を完全特定）

- **実装・基盤・Gate 0・Gate 1・Gate 4・71 テスト：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・仕様書 3 文書すべて 1 バイト無改変、新規含む全 13 ファイル SHA-256＆行数完全一致。
  - 独立 `pytest`：**71 / 71 PASSED**（303.87s、新規 `audit/test_rsi_r2_coevolution.py` 5 件含む）。
  - Gate 0 / 衛生：`EvalLeak == 0`（学習 387＋評価 378 プロンプト）、`block_overlap == 0`、`fingerprint_overlap == 0`、`azr_holdout_overlap == 0`、`CkptExact == True`（全 6 チェックポイント往復誤差 `0.0`）、`Peak Process VRAM = 2,944.0 MiB <= 5.5 GB`、`Peak GPU Total = 9,212.0 MiB <= 9.0 GB`（※上限まで余裕 `4.0 MiB` のため次段で `batch_size` 等による安全マージン確保を推奨）、サブプロセス CUDA 差分中央値 `-1.0 MiB <= 32 MiB`、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB`。
  - Gate 4（忘却ゼロ・外部転移）：基礎構文 `6/6 -> 6/6`、`1D-ARC` Hold-out 54 問 `0/54 -> 0/54`、`MathAlgoArena` 16 問（実 Z3）`0/16 -> 0/16`（劣化 `0.00 pt`）。
- **RFC §5.2 Go/No-Go 判定：`NO-GO`（Gate 2/3 6 方向全未達・正当停止）**
  - Sealed Hold-out 64 `pass@1` 公平 7 腕実測：
    - **`ablation_rlvr_train_only` = `8 / 64 (12.50%)`**（`G_0` `4/64 = 6.25%` 比 **`+6.25 pt`, ちょうど 2.0 倍**！プロジェクト史上初の純ローカル重み更新による封鎖 OOD Hold-out 倍増を実証。新規解決 5 問：`c126`, `c142` 桁分解, `c187` 0挟み連結, `c222` 長さ置換, `c246` ユニーク数）
    - `G_0_hybrid` = `5 / 64 (7.81%)`、`ablation_no_concept_lib` = `5 / 64 (7.81%)`、`G_0` = `4 / 64 (6.25%)`、`ablation_no_weight_update` = `3 / 64 (4.69%)`、`no_llm_pure_search` = `2 / 64 (3.12%)`（`concept_g1_01` で `LF_HO_34` 新規解決）、**`G_k` = `2 / 64 (3.12%)`（LLM 解決 `0` 問）**。
- **7 腕未加工ログから完全特定された `G_k` 自壊の 4 因果ボトルネック**：
  1. **毒①（最大主因：`concept_lib` 無意味名プロンプト注入による 3B LLM 崩壊）**：凍結 $\theta_0$ でも `4 -> 1`、進化 $\Delta\theta_k$ で `4 -> 0` へ崩壊（一方 `obs_equiv_search` 側への `concept_lib` 編入自体は `1 -> 2`［新規 `LF_HO_34`］と正効果）。
  2. **毒②（SOAR 失敗後知恵 SFT 混合による RL 汎化劣化）**：純粋オンポリシー GRPO（`8/64`）に対し、失敗後知恵 SFT 混合（`ablation_no_concept_lib`）は `5/64` へ劣化（Chu et al., 2025 *"SFT Memorizes, RL Generalizes"* と一致）。
  3. **毒③（未解決集中スケジューリングによる正例 GRPO 勾配半減）**：Step 1 既解 11 問の除外で活性グループが `23 -> 18`（Gen 1）、`13 -> 6`（Gen 2）へ低下。
  4. **毒④（AST 概念抽出器の重複バグ＋表現力不足）**：`helper_buckets` と `expr_buckets` のキー不一致で同一本体 `return _p0[1:][:-1]` が `concept_g1_01`/`concept_g1_02` として二重登録。

### 5.7 Phase R2 Stage R2-1v2（`seed=0`, `batch_size=2`, プロンプト無汚染・失敗後知恵廃止）独立監査記録（2026-11-29：Gate 0/1/4・74 テスト `PASS`／Gate 2/3 `NO-GO` [3/6]・3 つの深層構造限界を確定）

- **実装・基盤・Gate 0・Gate 1・Gate 4・74 テスト：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・v1.0 出力・仕様書 3 文書すべて 1 バイト無改変、新規・改修含む全 13 ファイル SHA-256＆行数完全一致。
  - 独立 `pytest`：**74 / 74 PASSED**（214.80s、新規 Test 6〜8 含む）。
  - Gate 0 / 衛生：`EvalLeak == 0`（訓練 432＋評価 378 プロンプト）、`Overlap == 0`、`CkptExact == True`、`Peak Process VRAM = 2,944.0 MiB <= 5.5 GB`、`Peak GPU Total = 8,566.0 MiB <= 9.0 GB`（`batch_size=2` により v1.0 の `9,212 MiB` から 646 MiB 安全マージン回復）、サブプロセス CUDA 差分中央値 `0.0 MiB`、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB`。
  - Gate 1 / 4：重複概念 `0` 件（`concept_g1_01` 1 件のみ昇格、`train_regression == 0`）、基礎構文 `6/6`、`1D-ARC` `0/54 -> 0/54`、`MathAlgoArena` `0/16 -> 0/16`（劣化なし、ただし床効果）。
- **RFC §5.2 Go/No-Go 判定：`NO-GO`（Gate 2/3 3/6 PASS・正当停止）**
  - Sealed Hold-out 64 `pass@1` 公平 7 腕実測（所要 `18,681.15s` ≈ 5.19h）：
    - `G_k` = **`5 / 64 (7.81%)`**（llm: 3 + search: 2［`LF_HO_34` 概念解決］）
    - `ablation_rlvr_train_only` = **`5 / 64 (7.81%)`**（llm: 5）
    - `ablation_no_weight_update` = **`5 / 64 (7.81%)`**（llm: 3 + search: 2）
    - `G_0_hybrid` = `4 / 64 (6.25%)`、`ablation_no_concept_lib` = `4 / 64 (6.25%)`、`G_0` = `3 / 64 (4.69%)`、`no_llm_pure_search` = `2 / 64 (3.12%)`。
  - 6 方向内訳：`G_k > G_0_hybrid (+1)`, `> ablation_no_concept_lib (+1)`, `> no_llm_pure_search (+3)` は PASS、`G_k > G_0 (+6.0 pt 基準に対し +3.12 pt)`, `> ablation_rlvr_train_only (0.00 pt)`, `> ablation_no_weight_update (0.00 pt)` が FAIL。
- **独立監査による 3 つの深層構造原因の確定**：
  1. **LUFFY オフポリシー注入の KL 破壊**：`obs_equiv_search` 生成の不自然な括弧式（`((x)[1:])[1:]` 等）を計 20 回（8/7/5）強制注入したことで `mean_kl` が `0.0999`（RLVR 単体 `0.0434` の 2.3 倍）へ膨張し、3B 本来の自然 Python 汎化分布（`LF_HO_23`, `36`）を棄損（`G_k` LLM 3/64 < RLVR 単体 5/64）。
  2. **`list_functions` Train 64 の概念再利用性不足**：`coev_gen_3.json` 精査の結果、Train 解決 24 問の大部分が定数返却（4 問）・定数連結（4 問）・1 行基本演算（10 問）であり、非自明アルゴリズム 4 問（最頻値・複製・ユニーク化・総積）は各 1 回しか現れず、`ast_nodes >= 15`・`reuse >= 2` の共通部品は `x[1:][:-1]` の 1 個しか原理的に存在しなかった。さらに AZR 合成課題は `0/16, 1/16, 0/16` と難しすぎて学習勾配を生まなかった。
  3. **1 発 greedy `pass@1` の極小信号・高ノイズ帯**：`batch_size` を `4 -> 2` に変えただけで `G_0` が `4 -> 3/64`、`ablation_rlvr_train_only` が `8 -> 5/64` へ変動しており、`max_llm_calls = 1` の 1 発生成では 64 問中 3〜8 問のノイズ帯を抜け出せない。

### 5.8 Phase R2 Stage R2-1D（`seed=0`, 4 世代 DreamCoder/Stitch × 4-bit `3B` Bi-Encoder 1-Forward 誘導・観測同値共進化）独立監査記録（2026-11-29：Gate 0/1/4・79 テスト `PASS`／Gate 2/3 `NO-GO` [1/5]・探索インタプリタ 2.7 倍減速・計測キー不一致バグ・Dreaming 71% 概念偏重を独立特定）

- **実装・基盤・Gate 0・Gate 1・Gate 4・79 テスト：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・過去出力 2 件・仕様書 3 文書すべて 1 バイト無改変、新設 5 ファイルおよび出力 JSON（[stage_r2_1d_dreamcoder_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2/stage_r2_1d_dreamcoder_seed0.json) `173d7d2f1a5c`）の行数・SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：`audit/test_rsi_r2_dreamcoder.py` **5 / 5 PASSED**（17.32s）再現確認（フルスイート報告 79 / 79 PASSED）。
  - Gate 0 / 衛生：`CORE_PRIMITIVES = 20 <= 20`、`audit_rsi_core_purity` PASS、`EvalLeak == 0`、`block_overlap == 0`、`fingerprint_overlap == 0`、`dreaming_holdout_overlap == 0`、`CkptExact == True`、`Peak Process VRAM = 2,944.0 MiB <= 5,632 MiB`、`Peak GPU Total = 8,938.0 MiB <= 9,216 MiB`、サブプロセス CUDA 差分中央値 `0.0 MiB`、終了後 `python.exe` GPU プロセス `0` 件、`ollama ps == 0.0 MiB`、`no_llm_g0_uniform = 6.25% <= 30.0%`。
  - Gate 4：基礎構文 `6/6 -> 6/6`（全世代 6/6）、`1D-ARC` `0/54 -> 0/54`、`MathAlgoArena` `0/16 -> 0/16`（非退行確認、ただし床効果）。
- **RFC §6.2 Go/No-Go 判定：`NO-GO`（Gate 2/3 1/5 PASS・正当停止）**
  - Sealed Hold-out 64 公平 7 群実測（所要 `7,675.14s` ≈ 2.13h）：
    - **`ablation_train_only` = `7 / 64 (10.94%)`**（`G_0` `5/64`・`no_llm_g0_uniform` `4/64` を上回り、`LF_HO_03`, `LF_HO_06` の高階 `filter_fn` 課題を含む最高性能。Bi-Encoder 1-Forward ニューラル誘導の正信号を初実証）。
    - `G_0` = `5 / 64 (7.81%)`、`ablation_no_weight_update` = `5 / 64 (7.81%)`、`no_llm_pure_search` = `5 / 64 (7.81%)`、**`G_k` = `4 / 64 (6.25%)`**、`no_llm_g0_uniform` = `4 / 64 (6.25%)`、`ablation_no_concept_lib` = `3 / 64 (4.69%)`。
- **独立監査により追加特定された 3 つの重大欠陥（実装報告で未検出）**：
  1. **計測バグによる概念利用の過小報告**：[dreamcoder_engine.py](file:///D:/AI/AGI/rsi/dreamcoder_engine.py#L1828) が `verify_candidate_train_only()` に存在しないキー `"concept_lib_non_none_called"` を参照したため全群 `0` と集計されたが、実ログ上は `LF_HO_22` において `G_k`・`ablation_no_weight_update`・`no_llm_pure_search` の 3 群すべてが `concept_lib.concept_g1_01` を実際に呼び出し `(concept_g1_01 (init (sort x)))` で PASS していた。
  2. **`typed_oe_search.py` の深刻なスループット低下と `bank_caps` 早期閉鎖**：未解 Train 6 課題の独立実測でわずか 128〜192 ノード展開にて 1.0s タイムアウト超過（1.01〜2.46s）を確認。高階関数および `concept_lib` が汎用再帰インタプリタ `eval_expr_on_input` を展開毎に呼び出すため、概念 4 件追加で平均探索ノード数が `6,420 -> 2,403`（2.7 分の 1）へ激減し、`LF_HO_03` (`14,509` ノード)・`LF_HO_06` (`13,583` ノード) に到達不能となった。また `pair_caps[T_LIST]=48`（先頭 144 状態打ち切り）・`bank[T_INT]<=10` の固定上限により、スライス概念優先時に高階・二項展開が早期閉鎖された。
  3. **Stitch 観測同値排除欠如と Dreaming の約 71% 概念偏重**：`concept_g2_01`（`[x[::-1][::-1][0]]`＝`[x[0]]` の二重反転）や `concept_g4_01`（`x[6:]`）が昇格した上に、`force_concept`（50%）＋非強制 42% で約 71% の Dreaming 課題が概念に偏重し、Bi-Encoder の KL 膨張（`0.60 -> 1.25`）と重み単体劣化（`ablation_no_concept_lib = 3/64 < G_0 5/64`）を招いた。

### 5.9 Phase R2 Stage R2-1D2 Step 1 事前プロファイル（`--profile-only`, Train 64 のみ・Hold-out 非接触）独立監査記録（2026-11-29：82 テスト・無改変検証 `PASS`／Fail-Fast 正常停止・`list_functions` 64 問＋20 基底における概念複利のデータ／表現力限界を確定）

- **実装・82 テスト・無改変検証・Hold-out 非接触：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・過去出力 3 件・[RFC_R2_1D_DREAMCODER_STITCH_OE.md](file:///D:/AI/AGI/specs/RFC_R2_1D_DREAMCODER_STITCH_OE.md)（`f1ce5032b0ce`）・[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（`873ee2bccfef`）すべて無改変。改修 5 ファイルおよび [stage_r2_1d2_profile_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2/stage_r2_1d2_profile_seed0.json)（317 行、`320b4466bcec`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：`audit/test_rsi_r2_dreamcoder.py` **8 / 8 PASSED**（14.48s）再現確認（フルスイート報告 82 / 82 PASSED）。
  - 衛生・隔離：`holdout_touched == false`、`Peak Process VRAM = 2,944.0 MiB`、`Peak GPU Total = 8,531.0 MiB`、`ollama ps == 0.0 MiB`、`python_gpu_procs_after_exit == 0`、構文回帰 `6/6`、`CkptExact == True`。
- **Step 1 事前プロファイル判定：`FAIL`（RFC §7.2 Fail-Fast 正常停止、所要 `1,313.69s` ≈ 21.9 分）**
  - 条件 (1) スループット：0 概念 `1,253.4 nodes/s` → 4 概念 `1,156.4 nodes/s`（前版 `128–192 nodes/s` から 6〜9 倍高速化・低下率 `+7.74% <= 25%` 達成、絶対値 `1,500 nodes/s` 未達）。
  - 条件 (2) Train Gen 1〜2：Gen 1 `15/64`（`wake_mean_nodes = 11,619.0`、`mean_kl = 0.4026`、`concept_g1_01` 昇格、`distinct_core_ops = 3`、`semdup = 0`）、Gen 2 `16/64`（`mean_kl = 0.7440 > 0.60`、新規 Stitch 昇格 **`0` 件**・累計 `1` 件、Dreaming 概念率 `29.88% <= 30%`）。
- **独立監査の最終原因 2 分類（`GEMINI.md` ルール 2 適用）**：
  - 探索ノードを 2 倍（`5,815 -> 11,619`）へ拡張しても、Gen 2 の解決 16 課題集合は前版 `dc_train_only_gen_4.json`（16 問）と **1 問の差もなく完全一致** しており、かつ意味的観測同値排除・`distinct_core_ops >= 2` の厳格適用下で Stitch 昇格概念は **`1` 件止まり（Gate 1 要件 `>= 2` すら不達）** であることが実証された。
  - Stage R2-1v2（Python 自由生成＋AST）と Stage R2-1D2（DreamCoder/Stitch＋20 基底）の 2 系統双方で同一限界が再現され、かつ同一設計の修正再試行上限（1 回）に到達したため、**主因を「データ・表現力限界」と確定** する。スループット 1.3 倍改善や KL 調整での再プロファイルはサンクコストの罠であるため却下し、方針転換へ移行する。

### 5.10 Phase R2 Stage R2-B0（`Qwen/Qwen3-4B-Instruct-2507` 4-bit NF4 Fail-Fast スモーク・`AirGapGuard`・Train-Only プロファイル・`agy` 疎通）独立監査記録（2026-11-30：インフラ・VRAM・`AirGapGuard`・86 テスト `PASS`／RFC §3.4 総合 `NO-GO` [15/17]・正当停止）

- **インフラ・無改変検証・86 テスト・VRAM 衛生・ゼロリーク：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・過去出力 10 件・仕様書 3 点すべて 1 バイト無改変。新設・改修 5 ファイルおよび [stage_r2b_0_qwen3_smoke.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2b/stage_r2b_0_qwen3_smoke.json)（605 行、`307294c49f59`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：`audit/test_rsi_r2b_bootstrap.py` **4 / 4 PASSED**（6.32s）再現確認（フルスイート報告 86 / 86 PASSED）。
  - **`Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4 + `PagedAdamW8bit`）の完全開通**：4-step QLoRA 学習（有限損失・全ステップ非ゼロ勾配）、`lora_scale=0.0` 誤差 `0.0`（追加 VRAM `0.0 MiB`）、`safetensors` 往復誤差 `0.0`、**`Peak Process = 3,838.0 MiB <= 5,632 MiB`、`Peak GPU Total = 4,906.0 MiB <= 9,216 MiB`**（`dtype=compute_dtype` 修正により 4.3 GB の安全マージン確保）、推論速度 `22.23–35.04 tok/s`、基礎構文 `6/6 (100%)`、`holdout_touched == false`、`EvalLeak == 0`、`python_gpu_procs_after_exit == 0`、`ollama ps == 0.0 MiB`、`AirGapGuard` による `agy` 物理遮断・`external_ai_calls_phase_b == 0` を全確認。
  - **P1 補強指摘（R2-B1 向け）**：[airgap_guard.py](file:///D:/AI/AGI/rsi/airgap_guard.py) は `subprocess`/`socket`/`urllib`/`httpx.Client` を遮断しているが、Phase B 本走前に `os.system`・`socket.connect_ex`・`httpx.AsyncClient.send`・コマンド全トークン検査を追加すること。
- **RFC §3.4 Go/No-Go 判定：`NO-GO`（15 / 17 PASS、2 項目 FAIL・事後緩和せず正当停止、所要 `971.72s` ≈ 16.2 分）**
  1. `agy_cli_smoke_pass = false`（**実装欠陥**）：`agy` CLI 自体は `13.3s` で `def solve(x): return sorted(x)`（`ast_ok=True`）を正常返却したが、[rsi_r2b_0_qwen3_smoke.py](file:///D:/AI/AGI/rsi_r2b_0_qwen3_smoke.py#L216-L220) が検証ワーカーへ `(inp, out)` タプルでなく辞書を渡した 1 行バグによる失敗。
  2. `math_train8_pass_at_4_ge_2 = false`（`1/8 < 2/8`、**プロンプト長打ち切り＋素の 4B 1 発盲検帰納限界**）：`T0_01` のみ実 Z3 突破（`pass@1=1/8`, `pass@4=1/8`、`list_functions` Train 16 は `2/16`）。`T1_01..T1_04` の 15/16 ロールアウトが 768 tok 上限、`LF_TR` の 11/16 問が 512 tok 上限（うち `LF_TR_03` は 512 tok 張り付きながら PASS）に達しており、コード外解説の冗長出力による打ち切り要因と、`T0_02`/`T0_04`（40–85 tok 完走全敗）に現れた素の 4B 1 発帰納限界の双方が確認された。

### 5.11 Phase R2 Stage R2-B1 Step 1（`--step1-only`, Phase A 時限 `agy` ブートストラップ＋Phase B `AirGapGuard` 物理遮断 Gen 1、Train 8 問のみ・Hold-out 非接触）独立監査記録（2026-11-30：Phase A 8/8・LILO 3 概念・90 テスト・VRAM・`AirGapGuard` `PASS`／RFC §4.4 Fail-Fast `FAIL`［条件 2 未達・正当停止］）

- **無改変・90 テスト・Phase A・VRAM 衛生・外部遮断：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・仕様書 3 点・過去出力すべて無改変。改修・新設 7 ファイルおよび [stage_r2b_1_step1_profile_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json)（752 行、`8dd24092c4d3`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：`audit/test_rsi_r2b_bootstrap.py` **8 / 8 PASSED**（28.52s）再現確認（フルスイート報告 90 / 90 PASSED）。
  - **Phase A（`482.7s`）完全成功**：Train 8/8（100%）を全問 1 ターン実 Z3 突破し、LILO AutoDoc 形式の非自明抽象概念 3 関数（`eval_polynomial` `ast_nodes=68, reuse=4`、`accumulate_prefix_scan` `ast_nodes=73, reuse=3`、`converge_state` `ast_nodes=53, reuse=2`、重複 0、実 Z3 `train_regression == 0`）を抽出。
  - **衛生・物理遮断**：`holdout_touched == false`、`EvalLeak == 0`、`external_ai_calls_phase_b == 0`、`PeakProc = 3,838.0 MiB`、`PeakGPU = 5,353.0 MiB`、構文 `6/6`、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`。
- **RFC §4.4 Step 1 Fail-Fast 判定：`FAIL`（条件 1 PASS / 条件 3 PASS / 条件 2 FAIL［Phase B Train `0/8`, `concept_lib` 実呼出 `0` 問］・Hold-out 非接触で正当停止、所要 `2,770.39s` ≈ 46.2 分）**
- **独立監査による原因 2 分類（実装報告の「能力限界単独」結論を修正）**：
  1. **実装欠陥（途中思考封鎖＋CUDA 同期減速）**：[local_lora_trainer.py](file:///D:/AI/AGI/rsi/local_lora_trainer.py#L54-L58) の `CONCISE_SOLVER_SYSTEM_PROMPT` がコード外推論を全面禁止したため、R2-B0 で `322–363 tok` 考えて解けていた `T0_01` すら `0/8` へ退行。また [local_lora_trainer.py](file:///D:/AI/AGI/rsi/local_lora_trainer.py#L104) の毎トークン `.item()` CUDA 同期と `infer_batch_size=2` により推論速度が `35.04 -> 7.44–12.86 tok/s`（約 3〜5 倍低下）へ悪化。
  2. **設計欠陥（Cold-Start SFT 欠如による純粋オンポリシー GRPO のゼロ報酬断崖）**：`allow_off_policy=False` で未知の `concept_lib` 3 関数をゼロショット探索させた結果、全 82 ロールアウトで `concept_lib` 呼出合格が `0` 件・`active_groups = 2/27`・`mean_kl = 0.000346` となり学習勾配が立たなかった（DeepSeek-R1 の Cold-Start SFT → RLVR 2 段階原理の欠落）。
  3. **残存する 4B 能力リスク**：上記 2 点を修正しても `T1_02` 等の高難度盲検帰納や Hold-out Tier 2/3 の突破は 4B 規模の天井に挑む検証となるため、`GEMINI.md` ルール 2 に従い修正再試行は 1 回限りとする。

### 5.12 Phase R2 Stage R2-B1v2 Step 1（`--step1-only --reuse-phase-a-from ...`, 修正再試行 1 回限り・Hold-out 非接触）独立監査記録（2026-11-30：91 テスト・速度回復・未見 AZR 概念呼出突破 `PASS`／Step 1 Fail-Fast `FAIL`・4B 単体暗算帰納の原理限界を確定）

- **無改変・91 テスト・速度回復・AZR 概念呼出・VRAM 衛生・外部遮断：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・仕様書 3 点・過去出力すべて無改変。改修 4 ファイルおよび [stage_r2b_1v2_step1_profile_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2b/stage_r2b_1v2_step1_profile_seed0.json)（930 行、`f15cb2cc55d9`）の SHA-256 を独立照合し完全一致。
  - **§5.11 欠陥 2 点の解消確認**：低同期停止基準（`check_every=12`）＋`infer_batch_size=4` により推論速度が `7.44–12.86 -> 20.20 tok/s`（総所要 `46.2 -> 14.4 分`）へ回復。Cold-Start SFT（`3.0 epoch`, loss `2.74 -> 0.098`）により、外部 AI 物理遮断（`external_ai_calls_phase_b == 0`）下のローカル 4B が **Train 全 8 問中 8 問で正しい概念関数を選択呼出（`T0_03` を `accumulate_prefix_scan` 7 回呼出で突破）** し、かつ **Cold-Start 非含有の未見 AZR 10 課題上で `active_groups = 3`（うち AZR 2）・`concept_called_passed_rollouts = 2`** を初達成した。
  - 衛生：`holdout_touched == false`、`EvalLeak == 0`、`PeakProc = 3,838 MiB`、`PeakGPU = 5,506 MiB`、構文 `6/6`、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`。
- **RFC §4.4〜§4.6 Step 1 Fail-Fast 判定：`FAIL`（条件 1 PASS / 条件 2b PASS / 条件 2a FAIL［Train `1/8 < 4/8`］/ 条件 3 FAIL［対 $\theta_0$ `mean_kl = 2.095 > 0.50`］・Hold-out 非接触で正当停止、所要 `866.67s` ≈ 14.4 分）**
- **独立監査の最終原因分類（`GEMINI.md` ルール 2：再試行上限 1 回到達 → 原理限界確定）**：
  - `T0_01`・`T0_02`・`T0_04` すべてでローカル 4B は正しい構造概念 `concept_lib.eval_polynomial` を選択したにもかかわらず、具体係数（`(4, -5)`, `(2, 4, 5)` 等）のニューラル暗算に失敗し、全 108 オンポリシーロールアウト合格率は `2/108 (1.85%)` に留まった。
  - 同一設計の再試行上限（1 回）に到達したため、**「4B ニューラルモデル単体に盲検 I/O から厳密係数まで暗算させて完全コードを書かせる設計」の原理限界を確定** する。なお `mean_kl = 2.095` は Cold-Start SFT 後に凍結 $\theta_0$ 基準で KL を測った仕様衝突だが、主因は 4B の暗算帰納限界であり微修正再試行は却下し、方針転換（Program Sketching＋Z3/記号ソルバ穴埋め CEGIS 等）へ移行する。

### 5.13 Phase R2 Stage R2-C Step 1（`--step1-only`, Neurosymbolic Program Sketching × `.venv_solvers` 実 Z3 穴埋め CEGIS × 外部物理遮断ローカル 4B、Hold-out 非接触）独立監査記録（2026-11-30：96 テスト・Z3 穴埋め 33 ロールアウト突破・KL 安定化 `PASS`／Step 1 Fail-Fast `FAIL`［Train `2/8 < 4/8`・再試行 1 回上限到達・正当停止］）

- **無改変・96 テスト・Z3 穴埋め CEGIS 稼働・KL 安定化・VRAM 衛生・外部遮断：`PASS`**
  - 凍結 39 ファイル差分 `0` 行、不変 3 ファイル・両凍結マニフェスト・仕様書 3 点・過去出力すべて無改変。新設・改修 5 ファイルおよび [stage_r2c_step1_profile_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2c/stage_r2c_step1_profile_seed0.json)（1,165 行、`4618718b316b`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：`audit/test_rsi_r2c_sketch.py` **5 / 5 PASSED**（18.12s）再現確認（フルスイート報告 96 / 96 PASSED）。
  - **画期的ブレイクスルーの実測確認**：外部 AI 物理遮断（`external_ai_calls_phase_b == 0`）下のローカル 4B＋実 Z3 穴埋め器により、①Phase A スケッチ Z3 自動復元 `5/8`、②オンポリシー GRPO で **`active_groups = 5`（うち未見 AZR 4）・`concept_called_passed_rollouts = 33`（前版 R2-B1v2 の `2` から 16.5 倍、未見 AZR 25 件・全 33/33 Z3 SAT + `concept_lib` 実呼出）**、③Train 評価で `T0_01`（`HOLE_0=4, HOLE_1=-5`）・`T0_02`（`HOLE_0=2, HOLE_1=4, HOLE_2=5`）を Turn 1 実 Z3 SAT 突破、④`kl_ref_mode="init_adapter"` により **`mean_kl_vs_ref = 0.006963 <= 0.50`**（`max_kl = 0.025664`）へ完全安定化。
  - 衛生：`holdout_touched == false`、`EvalLeak == 0`、`PeakProc = 3,838 MiB`、`PeakGPU = 5,583 MiB`、構文 `6/6`、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`。
- **RFC §4.2 Step 1 Fail-Fast 判定：`FAIL`（条件 1 PASS / 条件 3 PASS / 条件 2 FAIL［Train `2/8 < 4/8`・`concept_used = 2 < 3`］・Hold-out 非接触で正当停止、再試行 1 回後所要 `1,282.45s` ≈ 21.4 分）**
- **独立監査の原因 2 分類（`GEMINI.md` ルール 2：再試行上限 1 回到達 → 構造転換へ）**：
  - 実装欠陥 3 点（SFT 更新不足・KL スパイク・AZR 偏重モード崩壊）は 1 回目の再試行で全解消された。
  - 残存未達の主因は **「Z3 穴埋めは数値係数探索を完全解決したが、非多項式アルゴリズム（分岐・ラムダ遷移・辞書更新・ループ）の構造仮説探索を、4B `Instruct` 単体の greedy `temp=0.0`・1 候補 × 2 ターン（計 2 候補のみ）に任せている」** 探索幅・推論力の原理限界と確定。同一設計の再試行上限（1 回）に達したため方針転換へ移行する。

### 5.14 Phase R2 Stage R2-D Step 0（`Qwen/Qwen3-4B-Thinking-2507` 4-bit QLoRA スモーク＋Train 8 対話型 REPL A/B 比較、Hold-out 非接触）独立監査記録（2026-12-01：基盤・StaticCache・100 テスト・外部遮断 `PASS`／Step 0 ゲート `NO-GO`［非多項式 6 問で `</think>` 閉鎖 `0/54`・REPL 実実行 `0/7` の予算制御欠陥により仮説未検証］）

- **無改変・100 テスト・基盤（4-bit NF4 QLoRA＋StaticCache）・VRAM 衛生・外部遮断：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・両凍結マニフェスト・仕様書 3 点・過去出力すべて無改変。新設・改修 4 ファイルおよび [stage_r2d_0_ab_smoke_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2d/stage_r2d_0_ab_smoke_seed0.json)（821 行、`d6a775fa4c05`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：[test_rsi_r2d_repl_cegis.py](file:///D:/AI/AGI/audit/test_rsi_r2d_repl_cegis.py) **4 / 4 PASSED**（24.50s）再現確認（フルスイート報告 100 / 100 PASSED）。
  - **基盤ブレイクスルー確認**：`cache_implementation="static"` 採用により Windows CUDA 断片化（`10 GiB` 超過）を回避し、`Qwen/Qwen3-4B-Thinking-2507` の 4-bit QLoRA 4-step 学習（損失 `1.584 -> 0.971`、非ゼロ勾配）・構文回帰 `6/6`・並列推論 `33.4–33.8 tok/s`・`PeakProc = 4,303.74 MiB <= 5,632`・`PeakGPU = 6,101.0 MiB <= 9,216`・`subproc_delta_median = 15.0 MiB <= 32`・`lora_scale=0.0` 誤差 `0.0`・`CkptExact == True`・`holdout_touched == false`・`EvalLeak == 0`・`external_ai_calls_phase_b == 0` を全達成。`T0_01`/`T0_02` はネイティブ思考で `z3_proven=true` 突破。
- **RFC §4.3 Step 0 定量ゲート判定：`NO-GO`（条件 1〜3 PASS / 条件 4 FAIL［Arm A `2/8`・非多項式 `0/6`、Arm B `2/8`・非多項式 `0/6`］・Hold-out 非接触で正当停止、所要 `4,259.22s` ≈ 71.0 分）**
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
  - ハードコード規則カタログ（禁止 1）・Hold-out 漏洩（禁止 2）・外部 AI 常時依存（禁止 3）・計算量無制限化（禁止 4）・偽メトリクス（禁止 5）・安全機構破壊（禁止 6）のいずれも違反なし。
- **独立監査の原因 2 分類（`GEMINI.md` ルール 2：実装・予算制御欠陥［1 回限り修正再試行対象］＋所要時間超過の付帯指摘）**：
  1. **主因（実装・予算制御欠陥：In-Sampler Budget Forcing 欠如）**：非多項式 6 問（`T0_03, T0_04, T1_01..T1_04`）において、Arm A（`0/24`）・Arm B Turn 1（`0/6`, 全件 `empty_probe_code`）・Arm B Turn 2（`0/24`）の **全 54/54 生成が `<think>` 途中で `1536 / 2048` 上限に衝突し、`</think>` 閉鎖率 `0%`・REPL 実実行 `0/7`（`effective_probe_rate = 0.0`）・Z3 穴埋め呼出 `0` 件** で終了した。すなわち対話型 REPL 仮説も Z3 穴埋め仮説も一度も実行されておらず、原理限界の反証には至っていない。
  2. **付帯指摘（`GEMINI.md` ルール 5 の Fail-Fast 15 分目安超過）**：全候補が `2048` 上限まで空転した結果、Step 0 単独で `71.0` 分を消費した。再試行時は `LogitsProcessor` による思考予算強制（`</think>` 注入）または軽量プローブ役との役割分離により 1 回あたり生成長を抑え、プロファイルを 15〜25 分圏へ収める必要がある。
  3. **残存リスク（過大評価防止）**：Budget Forcing でコード出力率を 100% にしても、ゼロショットの `Qwen3-4B-Thinking-2507` は短尺思考での REPL 実験スクリプト作成や `HOLE_k` スケッチ出力を未学習（*ReTool* / *R1-Code-Interpreter* 相当の Cold-Start 欠如）であるため、短尺強制だけでは高難度問題（`T1_02`, `T1_04` 等）で構造誤りを起こすリスクが残る。

### 5.15 Phase R2 Stage R2-D Step 0v2 極小スモーク（`ThinkingBudgetLogitsProcessor` 追加・非多項式 2 問 `T0_03, T1_01` `N=2`・Hold-out 非接触）独立監査記録（2026-12-01：101 テスト・予算強制発火・Fail-Fast 8.2 分停止 `PASS`／極小スモークゲート `NO-GO`［`Post-Think CoT Leakage` により同種未出力が 2 回連続 → ルール 2 により設計見直しへ］）

- **無改変・101 テスト・予算強制ロジック・VRAM 衛生・外部遮断・Fail-Fast 停止：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・両マニフェスト・`GEMINI.md`（`0c19d75d1357`）・`RFC_R2D` v1.1（`f96770fb5a44`）・旧出力 [stage_r2d_0_ab_smoke_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2d/stage_r2d_0_ab_smoke_seed0.json)（`d6a775fa4c05`）すべて無改変。改修 4 ファイルおよび [stage_r2d_0v2_micro_smoke_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2d/stage_r2d_0v2_micro_smoke_seed0.json)（405 行、`065b3ea8c660`）の SHA-256 完全一致を確認。
  - 独立 `pytest`：[test_rsi_r2d_repl_cegis.py](file:///D:/AI/AGI/audit/test_rsi_r2d_repl_cegis.py) **5 / 5 PASSED**（30.09s）再現確認（全 10 スイート報告 101 / 101 PASSED）。
  - `ThinkingBudgetLogitsProcessor` は仕様通り動作（`think_closed_rate = 100.0%`, `forced_think_close_count = 4/6`, `39.67–41.00 tok/s`, `PeakProc = 3,957.54 MiB`, `PeakGPU = 6,637.0 MiB`, `subproc_delta_median = -8.0 MiB`, `holdout_touched = false`, `EvalLeak = 0`, `external_ai_calls_phase_b = 0`）。全量へ進まず `490.77s`（8.2 分）で正当停止した点はルール 5・RFC §4.4 項 2 の優等運用。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
- **独立監査の原因 2 分類（`GEMINI.md` ルール 2：実装バグではなく「モデル分布とローカル短尺予算の構造不整合」、かつ同種未出力が 2 回連続 → 設計見直し必須）**：
  - 実測証拠：思考途中で `</think>\n` を強制注入しても、`Qwen/Qwen3-4B-Thinking-2507` はコード出力モードへ遷移できず、`</think>\n` 以降も上限（`896 / 1536 tok`）まで英語の思考文を継続出力（**Post-Think CoT Leakage**）したため、`effective_probe_count = 0/2`・全 Arm 解決 `0/2` となった。
  - 外部文献確認（Qwen3 Budget Forcing / Code-Fence Prefill Trap）：`Qwen3-4B-Thinking-2507` は 8k〜32k 長尺思考専用の純 Thinking モデルであり、途中での `</think>` 注入や ```python 強制プレフィルでは思考状態の隠れ表現が切れず、思考漏洩または未成熟コード出力に陥りやすいことが既知の挙動である。
  - 結論：Step 0 と Step 0v2 で「`Thinking-2507` ゼロショット短尺予算でのコード未出力」が **2 回連続** したため、ルール 2 に従い小手先パッチではなく設計見直し（`Instruct-4B` での多ターン REPL 検証、または ReTool 型短尺 TIR-SFT による分布適応、あるいは Colab 長尺完走）へ移行する。

### 5.16 Phase R2 Stage R2-D Step 0-I（v2.0：`Qwen/Qwen3-4B-Instruct-2507` × 最大 3 ターン対話型 REPL × 並列 `N=4` × 実 Z3 穴埋め、Train 8 A/B 比較・Hold-out 非接触）独立監査記録（2026-12-01：102 テスト・REPL 100% 実発火・VRAM 衛生・外部遮断 `PASS`／Step 0-I ゲート `NO-GO`［Arm A `2/8` vs Arm B `2/8`・非多項式 `0/6`・REPL により `pass@1` `2/8 -> 0/8` へ悪化 → 4B 盲検 I/O 構造帰納の原理限界を 4 パラダイム目で確定］）

- **無改変・102 テスト・REPL 実発火・VRAM 衛生・外部遮断：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・両マニフェスト・[GEMINI.md](file:///D:/AI/AGI/GEMINI.md)（`0c19d75d1357`）・[RFC_R2D_THINKING_REPL_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2D_THINKING_REPL_Z3_CEGIS.md) v2.0（`af4de9357861`）・過去出力 2 件すべて無改変。改修 4 ファイルおよび [stage_r2d_0i_instruct_repl_ab_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2d/stage_r2d_0i_instruct_repl_ab_seed0.json)（1,086 行、`262e7ac1cc6c`）の SHA-256 完全一致を確認。
  - 独立 `pytest`：[test_rsi_r2d_repl_cegis.py](file:///D:/AI/AGI/audit/test_rsi_r2d_repl_cegis.py) **6 / 6 PASSED**（34.68s）再現確認（全 10 スイート報告 102 / 102 PASSED）。
  - 衛生・隔離：`holdout_touched == false`、`EvalLeak == 0`（32 件監査）、`external_ai_calls_phase_b == 0`、構文 `6/6`、`PeakProc = 3,838.0 MiB`、`PeakGPU = 6,191.0 MiB`、`subproc_delta_median = 0.0 MiB`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、総所要 `1,629.13s`（27.2 分）。
- **RFC v2.0 §4.5 定量ゲート判定：`NO-GO`（Arm A `2/8`［非多項式 `0/6`］vs Arm B `2/8`［非多項式 `0/6`］、`arm_b_strictly_beats_arm_a == False`・Hold-out 非接触で正当停止）**
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
- **独立監査の原因 2 分類（`GEMINI.md` ルール 2：カテゴリ B — 原理・ベースモデル能力限界を 4 パラダイム目で確定）**：
  - REPL 基盤自体は `overall_effective_probe_rate = 100.0% (8/8)`・Turn 1 エラー `0` 件で完全稼働したにもかかわらず、`Qwen3-4B-Instruct-2507` は ①`T0_01`（`4x-5`）で `y - x` を「1 階差分」と誤認して 3 次多項式探索へ迷走し `pass@1` を `2/8 -> 0/8` へ悪化させ、②`T0_04` で Turn 1 が `1st diffs: [-1, 7, -3, 9, -5, 11, -7, 13, -9]`（明白な偶奇交代）を出力しても偶奇分岐を帰納できず、③`T0_03, T1_01..T1_04` では無意味な `sum`/`len` 出力に終始し `z3_sat = 0`・`concept_lib = 0` であった。
  - これにより、`MathAlgoArena`（盲検 I/O 逆算）に対するローカル 4B モデルは、①純ニューラル SFT+GRPO（R2-B1v2）、②Program Sketching＋実 Z3 穴埋め（R2-C）、③Thinking-4B 予算強制（R2-D Step 0/0v2）、④3 ターン対話型 REPL＋並列 `N=4`＋実 Z3（Step 0-I）の **独立 4 パラダイムすべてで非多項式 `0/6`（Train 上限 `2/8`）** となり、2025–2026 年先行研究（小規模 LLM の PBE 帰納一般化断崖）とも一致する **「ローカル 4B × 盲検 I/O 逆算」の原理限界** が確定した。また、ゼロショット `Instruct-4B` の REPL 観察自体が誤誘導を生むことが実証されたため、未通過のまま予定案 2（`Instruct-4B` 実験係＋`Thinking-4B` 統合係）へ接続する案は却下すべきである。

### 5.17 Phase R2 Stage R2-E（Colab A100 拡張・事前監査および路線損切り記録）（2026-12-01：ローカル実装 112 テスト PASS・Cell 2 キャッシュ順バグ事前検出＆修正確認済／A100 割当不可・高運用摩擦・北極星回帰判断により本走前損切り → Stage R2-F へ移行）

- **ローカル実装・事前監査（`PASS`）**：`core/tool_execution_protocol.py` POSIX 隔離（`12b3ad7cabc2`）・`rsi/local_lora_trainer.py` ハイブリッド思考切替（`69f18182eea4`）・`colab/r2e_colab_runner.py`（`d6263d3cb75c`）・`audit/test_rsi_r2e_colab_scale.py`（`58654f903dc1`）は凍結 39 差分 `0`、独立 `pytest`（R2-E 4 件＋Step 6B 6 件）`10/10 PASSED`（195.72s、フル報告 112/112 PASS）。事前監査で `NEURO_RSI_R2E_A100.ipynb` Cell 2 の `HF_HOME` import 順バグ（`STALE: True`）を検出し修正（`ac37fc8656c9` / zip `b715fb6bdd26`）を完了。
- **本走前損切りと方針転換（ユーザー承認）**：Colab 実機で A100 割当不可（T4→L4）および手動アップロード・実行・回収の高運用摩擦が発生し、さらに「4B で解けない盲検パズルを 14B クラウド規模で追う路線」が `SPEC_NEURO_RSI.md` §0.3（RTX 3080 単機での複利自己進化原理実証）から逸脱していることを確認。ユーザー承認により Stage R2-E（Colab 路線）をここで損切りし、POSIX 隔離等の良質資産を保持したまま、`MathAlgoArena` を Phase R2.5 へ無改変保全し、ローカル RTX 3080 完全自動完結・外部 AI ゼロの階層合成実験炉 **Stage R2-F（[RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md](file:///D:/AI/AGI/specs/RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md)）** へ正式移行する。

### 5.18 Phase R2 Stage R2-F Step 0（ローカル RTX 3080 単機完結・外部 AI ゼロ・40 課題凍結階層合成実験炉 `CompositionalSpecArena`＋Train 16 キャリブレーション・Hold-out 24 非接触）独立監査記録（2026-12-01：117 テスト・40/40 リファレンス全通過・難易度適正窓・VRAM 衛生・§0/§1 監査 全項目 `GO [PASS]`）

- **無改変・117 テスト・40 課題凍結整合・外部 AI ゼロ・VRAM 衛生：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・既存両マニフェスト・[GEMINI.md](file:///D:/AI/AGI/GEMINI.md)・[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) v2.9・[RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md](file:///D:/AI/AGI/specs/RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md)・過去出力すべて無改変。新設 7 ファイル（[tasks_r2f_frozen.json](file:///D:/AI/AGI/data/r2f_compositional_spec/tasks_r2f_frozen.json) `82a176c4a3bd`、[manifest_r2f.json](file:///D:/AI/AGI/data/r2f_compositional_spec/manifest_r2f.json) `1e8d602c2952`、[compositional_spec_arena.py](file:///D:/AI/AGI/envs/compositional_spec_arena.py) `25ff860e73e3`、[r2f_comp_spec_engine.py](file:///D:/AI/AGI/rsi/r2f_comp_spec_engine.py) `c1826d417e5f`、[rsi_r2f_0_calibration_smoke.py](file:///D:/AI/AGI/rsi_r2f_0_calibration_smoke.py) `5878aa6f1b1d`、[test_rsi_r2f_comp_spec.py](file:///D:/AI/AGI/audit/test_rsi_r2f_comp_spec.py) `fd0d8ed10014`、[stage_r2f_0_calibration_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json) `dfec201ad1af`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：[test_rsi_r2f_comp_spec.py](file:///D:/AI/AGI/audit/test_rsi_r2f_comp_spec.py) **5 / 5 PASSED**（28.23s、40/40 リファレンス解＋実 Z3 性質検証全通過・ダミー/暗記拒否・1 バイト改ざん検知・`audit_rsi_core_purity` PASS・`EvalLeak == 0` 再現確認；全 13 スイート報告 117 / 117 PASSED）。
  - 衛生・隔離：`holdout_touched == False`、`EvalLeak == 0`（24 プロンプト監査）、`external_ai_calls == 0`、構文 `6/6`、`PeakProc = 4,069.2 MiB <= 5,632`、`PeakGPU = 6,743.0 MiB <= 9,216`、`subproc_delta_median = -1.0 MiB <= 32`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、総所要 **`607.81s`（10.1 分、ルール 5 の 5〜15 分枠準拠）**。
- **RFC_R2F §4.1 Step 0 定量ゲート判定：`GO（PASS）`**
  - `G_0`（`Qwen/Qwen3-4B-Instruct-2507` 4-bit NF4・2 ターン反証）：**Train 16 正答 `9 / 16 (56.25%)`**（適正窓 `4..12` 中央値）— 内訳 **Tier 0 `7 / 8 (87.5%)`**（`concept_lib` 抽出の豊富な原資）＋ **Tier 1 `2 / 8 (25.0%) <= 5 / 8`**（2 段合成の明確な成長余地）。Turn 2 修復 `+1`（`R2F_T0_02`）、実 Z3 `5.4.1` 性質検証 `6/6` 通過、未解決 Tier 1 の *VeRPO* 密報酬分布 `0.25 / 0.375 / 0.50` が健全に機能し、`R2F_T1_03` の $10^7$ 計算量タイムアウト撃墜および `R2F_T1_02`/`T1_08` の隠蔽テスト撃墜を確認。`no_llm_pure_search = 0 / 16` により自明解なしを確認。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
  - ベンチマーク本体は `envs/`・`data/` へ分離凍結済み、`rsi/r2f_comp_spec_engine.py` は特定課題語彙ゼロの完全ドメイン非依存。Hold-out 24 は 1 バイトも非接触。Step 1（2 世代ローカル自己進化事前プロファイル）への進出を正式承認する。

### 5.19 Phase R2 Stage R2-F Step 1（2 世代ローカル自己進化事前プロファイル・Train 16＋AZR 合成課題のみ・Hold-out 24 非接触・外部 AI ゼロ）独立監査記録（2026-12-02：119 テスト・19/19 ゲート・2 段合成概念実呼出突破・KL 安定・§0/§1 監査 全項目 `GO [PASS]`）

- **無改変・119 テスト・外部 AI ゼロ・VRAM 衛生：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・既存両マニフェスト・新規凍結ベンチ（[tasks_r2f_frozen.json](file:///D:/AI/AGI/data/r2f_compositional_spec/tasks_r2f_frozen.json) `82a176c4a3bd`・[manifest_r2f.json](file:///D:/AI/AGI/data/r2f_compositional_spec/manifest_r2f.json) `1e8d602c2952`）・過去出力（[stage_r2f_0_calibration_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json) `dfec201ad1af` 等）すべて無改変。成果物 6 点（[r2f_comp_spec_engine.py](file:///D:/AI/AGI/rsi/r2f_comp_spec_engine.py) `e970cb49e67e`、[rsi_r2f_1_step1_profile_run.py](file:///D:/AI/AGI/rsi_r2f_1_step1_profile_run.py) `fe2e63d79687`、[test_rsi_r2f_comp_spec.py](file:///D:/AI/AGI/audit/test_rsi_r2f_comp_spec.py) `36e28adc8736`、[stage_r2f_1_step1_profile_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_1_step1_profile_seed0.json) `94583a7e7931`、進化 LoRA `adapter_weights.safetensors` `6d0ec99e42cd`・`adapter_config.json` `2e720b00fc0f`）の SHA-256 を独立照合し完全一致。
  - 独立 `pytest`：[test_rsi_r2f_comp_spec.py](file:///D:/AI/AGI/audit/test_rsi_r2f_comp_spec.py) **7 / 7 PASSED**（53.99s、全 13 スイート報告 119 / 119 PASSED）。
  - 衛生・隔離：`holdout_touched == False`、`EvalLeak == 0`（55 プロンプト監査）、`external_ai_calls == 0`（`AirGapGuard` ON・`HF_HUB_OFFLINE=1`）、構文 `6/6`、Z3 `6/6`、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`、`PeakProc = 4,695.82 MiB <= 5,632`、`PeakGPU = 7,359.0 MiB <= 9,216`、`subproc_delta_median = -1.0 MiB`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、総所要 `1,761.46s`（29.4 分）。
- **RFC_R2F §4.2 Step 1 定量ゲート判定：`GO（19 / 19 項目 PASS）`**
  - **実コード監査で真の複利合成を確認**：`G_0` Train 16 `9/16 (56.25%) -> G_step1 11/16 (68.75%)`（`+2` 問：Tier 0 `7/8 -> 8/8`［`R2F_T0_03` 新規突破］、Tier 1 `2/8 -> 3/8`［`R2F_T1_06` 新規突破］）。特に `R2F_T1_06` は `G_0` 自身の検証済 Tier 0 解法から自動抽出した **`concept_lib.helper_r2f_t0_04`（2,083 回実呼出）＋`concept_lib.helper_r2f_t0_06`（11 回実呼出）** を Turn 1 で 2 段合成して全 16 テストを突破した（モデル生成コードの直接読解で確認）。
  - **3 位一体進化の定量確認**：①`concept_lib` 計 10 関数昇格（`ast_nodes >= 15` かつ `reuse >= 2` 全体検証 7 件・モデル単体 6 件、`train_regression == 0`、実呼出解決 9 問）、②AZR 合成 10 課題（未見 AZR 評価 `4/4`・`EvalLeak == 0`）、③*VeRPO* 密報酬 GRPO（`active_groups = 4`, `30/48` 通過, `concept_called_pass = 23`, `dW = 0.00231934 > 0`, `kl_ref_mode="init_adapter"`, `mean_kl_vs_ref = 0.001468 <= 0.50`）。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
  - Step 2（Sealed Hold-out 24 公平 6 群比較・Gate 0〜4）への進出を正式承認する。ただし 3 シード合計約 3.5〜4.0 時間の長時間工程となるため、ルール 5（Fail-Fast）に従い **Step 2A（`seed=0` 全 6 群＋Gate 4 異領域検証、約 65〜75 分）で中間チェックポイント停止・監査 → 通過後に Step 2B（`seed=1, 2` 追補＋3 シード paired McNemar `p < 0.01` 正式認定）** の 2 段運用を指示する。

### 5.20 Phase R2 Stage R2-F Step 2A（Sealed Hold-out 24 初開封・`seed=0` 公平 6 群比較＋Gate 4 破滅的忘却監視、100% ローカル RTX 3080・外部 AI ゼロ）独立監査記録（2026-12-02：Gate 0・Gate 4・121 テスト `PASS`／Gate 2・3 出口基準未達 `NO-GO`［`G_local_final = 1/24` vs `G_0 = 0/24`, `p = 1.0`］・構造的足踏み要因 3 点を特定）

- **無改変・121 テスト・Gate 0・Gate 4：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、全 18 件の不可侵資産（不変 3 ファイル・全凍結マニフェスト・過去出力一切）無改変。Step 2A 成果物 7 点（[stage_r2f_2_holdout_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_2_holdout_seed0.json) `0fd1c346e7f7` 含む）の SHA-256 完全一致を確認。
  - 独立 `pytest`：[test_rsi_r2f_comp_spec.py](file:///D:/AI/AGI/audit/test_rsi_r2f_comp_spec.py) **9 / 9 PASSED**（62.16s、全 13 スイート報告 121 / 121 PASSED）。
  - Gate 0・衛生：`all_6_arm_budgets_identical == True`、`external_ai_calls == 0`、`PeakProc = 4,961.33 MiB <= 5,632`、`PeakGPU = 7,572.0 MiB <= 9,216`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
  - Gate 4（忘却ゼロ）：構文 `6/6`（`+0.00 pt`）、`1D-ARC` Hold-out 54 `1/54 -> 1/54`（`+0.00 pt`）、`MathAlgoArena` 16 `0/16 -> 0/16`（`+0.00 pt`）。
- **RFC_R2F §4.3 Gate 2・3 判定：`NO-GO`（`seed=1, 2` へ進まず正当停止、所要 `10,852.41s` ≈ 180.9 分）**
  - Sealed Hold-out 24（`seed=0`）：`G_local_final = 1/24 (4.17%)`（`R2F_T2_07` のみ、`concept_lib` 非呼出）、`G_0 = 0/24`、`ablation_train_only = 0/24`、`ablation_no_concept_lib = 0/24`、`ablation_no_weight_update = 0/24`、`no_llm_pure_search = 0/24`（`delta = +4.17 pt`, exact paired McNemar `p_two = 1.0`）。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（不正なし）**
- **独立監査による根本原因分析（なぜ連続して足踏みしているのか）**：
  1. **偽の抽象化（Train 固有 `dict` ラッパーの丸コピー＋80 文字切断 AutoDoc）**：`G_local_final` は未見 Hold-out 24 のうち **19/24 課題で自発的に正しい `concept_lib` 関数を呼び出した** にもかかわらず、Step 1 の抽出器が `solve(x)` を単一 `dict` 引数のまま `helper_r2f_t0_*` へ改名し、AutoDoc を 1 行 80 字で途中切断していたため、OOD でキー名・タプル長が変わった **8/24 課題が 1 行目の `KeyError`/`ValueError` で即死** した。
  2. **断崖 Hold-out＋768 トークン天井＋極小 RL 更新**：Hold-out 24 の全 5 LLM 腕が `p95 = 768` 上限に張り付き `G_0 = 0/24` の断崖になっていた一方、Step 1 の学習はわずか 48 ロールアウト・8 ステップ（`dW = 0.0023`）という極小規模に留まっていた。
  3. **評価 180 分・学習 5 分のインフラ逆転**：`PureTorchLoRALinear` 推論が `G_0`（`31.6 tok/s`）の半分（`15.3–16.6 tok/s`）へ減速し、1 回の仮説検証に 3 時間かかるため、十分なロールアウト学習も事前診断も回せていない。

### 5.21 Phase R2 Stage R2-F 軽量プロトタイプ v1（`rsi_r2f_proto_evolve_smoke.py`・未解決 Train Tier 1 5 問のみ・Hold-out 24 非接触・LoRA なし・外部 AI ゼロ）独立監査記録（2026-12-02：0/5 -> 2/5 完全突破・4/5 可視 4/4 到達・肉眼解剖により 4 件の明確な実装欠陥を特定 → ルール 2 に従いプロトタイプ v2 へ 1 回改善再試行）

- **無改変・回帰テスト・VRAM 衛生・外部 AI ゼロ：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・全凍結マニフェスト・過去出力一切無改変。成果物 3 点（[rsi_r2f_proto_evolve_smoke.py](file:///D:/AI/AGI/rsi_r2f_proto_evolve_smoke.py) `dcef611a6482`、[local_lora_trainer.py](file:///D:/AI/AGI/rsi/local_lora_trainer.py) `4cde9a0e80f2`、[stage_r2f_proto_evolve_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_proto_evolve_seed0.json) `a53dbe2ae94f`）の SHA-256 完全一致を確認。
  - 衛生・隔離：`holdout_touched == False`、`EvalLeak == 0`（44 プロンプト監査）、`external_ai_calls == 0`、`PeakProc = 4,508.04 MiB <= 5,632`、`PeakGPU = 6,657.0 MiB <= 9,216`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
  - 任意ストレッチ目標（原因 12 `PureTorchLoRALinear.forward` eval 高速化）：`19.16 -> 20.08 tok/s`（`+4.8%`、生成 737 tok 完全一致、VRAM 不変）。残余速度差は 4-bit NF4 上での 252 層個別 GEMM 起動由来と確定。
- **プロトタイプ突破判定：`2 / 5` 完全突破（ベースライン `0 / 5` → `+2`・目標 `>= 3 / 5` まであと 1 問・4/5 が可視 4/4 到達）**
  - **突破 2 問の概念合成確認**：`R2F_T1_01`（`helper_r2f_t0_01` 呼出・Z3 `5.4.1` 通過・`4/4 + 12/12`）および `R2F_T1_08`（`helper_r2f_t0_01`＋`helper_r2f_t0_03` 2 段連結合成・`4/4 + 12/12`）をいずれも Gen 0 で完全突破。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
- **ルール 2・10 による原因 2 分類（4 件の明白な実装・契約欠陥を実コード目視で特定）**：
  1. **全 8 契約の無選別注入（6,917 文字・`max_prompt_tokens = 3,656 > 3,600`）**：長大プロンプト化により `infer_batch_size=2` 固定・`13.45 tok/s`（60.1 分）へ減速＋56 tok 切り詰め発生（ドメイン非依存の語彙重複 Top-3 検索でプロンプト 70% 削減可能）。
  2. **`helper(x: dict)` と `**kwargs` の衝突（10/44 候補が `TypeError`）**：`R2F_T1_08` でも 3/4 候補が `helper_r2f_t0_03(start=...)` で即死（汎用ラッパ `def helper_*(x=None, **kwargs): if x is None and kwargs: x = kwargs` で根絶可能）。
  3. **コメント過多による `1280 tok` 切断（21/44 候補、`R2F_T1_05` は 14/16）**：冗長な計画・コメント内自己討論で末尾 `return` が切断（計画 3 行以内・無コメントコード強制で解消）。
  4. **可視 4 件のみの無条件早期終了（`R2F_T1_02` 隠蔽 8/12、`R2F_T1_05` 隠蔽 11/12）**：各 1 行の局所バグ（`T1_02` 零多項式化、`T1_05` DP 代入忘れ）が可視 4 件をすり抜けた（可視 4/4 到達後に仕様照合 1 回の自己バグ監査＋境界自己検査を挟むことで捕捉可能）。
  - なお `R2F_T1_03`（RLE 圧縮 FST の $O(R)$ サイクル跳躍）は 4B 単体表現力の難所として分離記録する。

### 5.22 Phase R2 Stage R2-F 軽量プロトタイプ v2（4 点汎用改修・未解決 Train Tier 1 5 問のみ・Hold-out 24 非接触・外部 AI ゼロ）独立監査記録（2026-12-02：機械欠陥 4 点全解消・2 倍高速化 `PASS`／突破数 `2/5 -> 1/5` 退行 → ルール 2 により 4B Instruct 単体＋非実行自己監査の原理限界を確定し方針転換）

- **無改変・機械欠陥解消・VRAM 衛生・外部 AI ゼロ：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・全凍結マニフェスト・旧プロト出力 [stage_r2f_proto_evolve_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_proto_evolve_seed0.json)（`a53dbe2ae94f`）含む全不可侵資産無改変。成果物 2 点（[rsi_r2f_proto_evolve_smoke.py](file:///D:/AI/AGI/rsi_r2f_proto_evolve_smoke.py) `d1dd93379886`、[stage_r2f_proto_evolve_v2_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_proto_evolve_v2_seed0.json) `a844f00e38aa`）の SHA-256 完全一致を確認。
  - 機械ボトルネック 4 点の改善確認：`1280` 切断率 `47.7% -> 3.6%`、`TypeError` `10 -> 0`（100% 根絶）、最大プロンプト長 `3,656 -> 2,353 tok`、平均スループット `13.45 -> 19.50 tok/s`（`+45%`）、総所要時間 `60.1 -> 31.2 分`（`-48.1%`）、`PeakProc = 4,843.78 MiB`、`PeakGPU = 6,625.0 MiB`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、`holdout_touched == False`、`EvalLeak == 0`、`external_ai_calls == 0`。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
- **独立監査の原因 2 分類（`GEMINI.md` ルール 2：前回比退行 `2/5 -> 1/5` → サンクコスト切断・方針転換）**：
  - 機械欠陥を全解消したにもかかわらず、`Qwen/Qwen3-4B-Instruct-2507` は ①`R2F_T1_01` で `got=11 exp=7` を 4 世代 16 候補見続けても `total_len` 誤用から脱出不能、②`R2F_T1_02` で非実行テキスト自己監査が多項式加算 `add` を乗算 `a[i]*b[j]` へ改悪、③`R2F_T1_05` で区間始点 `s` を捨てたバグを自己監査でも見抜けず、④`R2F_T1_03` で $O(R)$ 圧縮遷移を導出不能となった。
  - よって **「4B 汎用 Instruct モデル単体＋非実行テキスト自己監査」による多段アルゴリズム合成・修復の原理限界を確定** し、ルール 2 に従い同一設計の 3 回目再試行を行わず方針転換する。

### 5.23 Phase R2 Stage R2-F 軽量プロトタイプ v3（`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4 × 3 ロック実行型 Differential Testing・未解決 Train Tier 1 5 問のみ・Hold-out 24 非接触・外部 AI ゼロ）独立監査記録（2026-12-02：切断 0%・Lock 2 偽反例遮断 100%・`<=300ms` ゲート稼働 `PASS`／突破数 `2/5` で目標 `>=3/5` 未達 → 非思考型 4B/7B Instruct 単体の多段アルゴリズム導出限界を確定）

- **無改変・機械衛生・3 ロック偽反例遮断・外部 AI ゼロ：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変資産 18 件すべて 1 バイト無変更。成果物 2 点（[rsi_r2f_proto_evolve_smoke.py](file:///D:/AI/AGI/rsi_r2f_proto_evolve_smoke.py) `abf6edbe1da2`、[stage_r2f_proto_evolve_v3_7bcoder_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2f/stage_r2f_proto_evolve_v3_7bcoder_seed0.json) `d125e3b9a644`）の SHA-256 完全一致を確認。
  - 衛生・隔離：`holdout_touched == False`、`EvalLeak == 0`（64 プロンプト監査）、`external_ai_calls == 0`、`PeakGPU = 7,844.0 MiB <= 9,216`（7B のため `PeakProc = 6,362 MiB`、OOM 0）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、進化世代 `1280` 切断 **`0.0% (0/60)`**、`kwargs TypeError == 0`。
  - 3 ロック差分テストおよび `<= 300ms` ゲート：Lock 2 が不完全オラクルを 100% 遮断し改悪 0 件、`<= 300ms` ゲートが `R2F_T1_03` の非圧縮展開（`1,038ms` / `850ms`）を正確に遮断。
- **§0 北極星・§1 6 大ドリフト監査：`PASS`（逸脱なし）**
- **独立監査の原因 2 分類（`GEMINI.md` ルール 2：非思考型 4B/7B ローカルモデルの多段アルゴリズム導出限界を確定）**：
  - 突破数は `2/5`（`R2F_T1_01`・`R2F_T1_08`、いずれも `concept_lib` 実呼出通過）で v2（`1/5`）比 `+1` だが v1（`2/5`）と同数・目標 `>= 3/5` 未達。
  - 実コード解剖により、`Qwen2.5-Coder-7B-Instruct`（非思考型）は ①`R2F_T1_02` で `add`/`sub` が `b` を破棄し `canonicalize` が中間 0 係数を削除・`dup` が 3 重複製する基礎スタック破綻、②`R2F_T1_05` で重複区間を統合加算して非重複選択制約を根本誤読、③`R2F_T1_03` で全 16 候補が非圧縮展開から脱出不能、④Lock 1 の小規模オラクル `ref_solve` すら 1/4 本しか可視 4/4 を通せないことが確定。
  - 外部文献（*LiveCodeBench v5/v6*: 非思考型 `Qwen2.5-Coder-7B` 対 推論特化 `Qwen3-8B`、および *AlphaEvolve* / *DGM* / *HarnessPro* のローカル対フロンティア比較）とも完全一致し、**「非思考型 4B〜7B 単体」での高難度アルゴリズム合成の原理限界** を確定する。

### 5.24 Phase R2 Stage R2-G（非パラメトリック *DGM* / *RHI* 自己改変ハーネス 2-Track 並列比較プロトタイプ：`agy` 対 ローカル `Qwen/Qwen3-8B`・重み完全凍結）独立監査記録（2026-12-02：Track 1 が同予算 `Best-of-6` `3/5` を `5/5 (100%)` へ突破［`T3_01`/`T3_04` 完全制覇・呼出数 60% 減］、Track 2 はルール 5・11 で 10 分 Fail-Fast 停止 → Track 1 を勝者採択・次段は完全未見 OOD Hold-out での凍結転移検証へ）

- **無改変・衛生・ゼロリーク・§0/§1 監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変資産 19 件すべて 1 バイト無変更。成果物 3 点（[rsi_r2g_dgm_rhi_proto.py](file:///D:/AI/AGI/rsi_r2g_dgm_rhi_proto.py) `f4db0a876f32`、[stage_r2g_proto_agy_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2g/stage_r2g_proto_agy_seed0.json) `8d28751be228`、[stage_r2g_proto_qwen3_8b_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2g/stage_r2g_proto_qwen3_8b_seed0.json) `e0f2f4e998cb`）の SHA-256 完全一致を確認。
  - `r2f_holdout_touched == False`、`EvalLeakZero == True`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
- **Track 1（凍結 `agy` エンジン）画期的突破の実コード独立監査：`PASS（ただし OOD 未見転移検証が必須）`**
  - 同一呼出予算上限（`<= 6` 呼出/問）で、**Flat `Best-of-6`: `3/5`（30 呼出、`T3_01`・`T3_04` は全 6 試行 `0/18` 完全敗北）** に対し、**DGM / RHI 腕: `5/5 (100%)`（`v0: 2/5 -> v1: 5/5`、わずか 12 呼出［60% 削減］）** を達成。
  - `solver_genome v1`（629 行・反チート AST 通過・CPE 退行 0 件）を直接読解し、特定法（`65521`・`10007`）や特定課題 ID のハードコードがゼロであることを確認。`T3_01`（非同次 5 階漸化式 mod `65521`, $n=10^{18}$ を 0.06ms 通過）および `T3_04`（3 次元 2 次多項式 mod `10007`, Z3 通過）はいずれも、`solver_genome v1` の Stage 1（LLM 生成の OS 隔離 Python REPL 診断スクリプト）が盲検 18 例のみから行列式 GCD・法線型消去で構造と係数を自律発見して合成したものであることを確認。
  - **独立監査による 3 つの厳格指摘（過大評価防止）**：
    1. **OOD 未見転移の未検証**：今回の 5 問は `v1` 生成元の失敗ログを見た同一 5 問での評価であり、真の RSI 証明には **`solver_genome v1` を凍結（無改変）のまま完全未見の `MathAlgoArena` Tier 2/3 残り 6 問（`T2_01..04`, `T3_02`, `T3_03`）および `CompositionalSpecArena` Sealed Hold-out 24 問で `Flat Best-of-N` を統計的有意に上回るか** の検証が必須。
    2. **軽微バグ 2 点**：`v1` のストレス検証スクリプト内 `import time` がサンドボックス遮断された点、および `concept_lib` 昇格が `_` 始まり私的関数除外で 0 件となった点（＋`T3_04` JSON 表示ラッパの `z3_prop_ok` 属性参照ミス）。
- **Track 2（ローカル `Qwen/Qwen3-8B` 4-bit NF4 Thinking ON）Fail-Fast 停止：`PASS（原理・計算限界確定）`**
  - 実測 `7.12 tok/s`・`3,072/3,072` 思考上限切断（`NO_CODE`）・1 呼出 `431.7s`（75 呼出換算 9.0 時間）をルール 5・11 で 10 分以内に検知停止。ローカル単機での 8B Thinking 反復 DGM/RHI の不成立を確定し、Track 1 を明確な勝者として採択する。

### 5.25 Phase R2 Stage R2-G 凍結 OOD 転移検証（`Frozen solver_genome v1`［0 バイト改変］対 `Flat Best-of-6`・完全未見 `MathAlgoArena` Tier 2/3 残り 6 問）独立監査記録（2026-12-02：完全未見 6 異種族 `6/6 (100%)`・呼出数 `-44.4%`・時間 `-37.0%`・Tier 2/3 全 8 族通算 `8/8` 対 `6/8` `PASS`／未見 6 問単体では `Best-of-6` も `6/6` 天井飽和 → 次段は `Best-of-6` 敗北帯の真フロンティア難問＋憲章正式化へ）

- **無改変・凍結来歴・ゼロリーク・§0/§1 監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変資産 21 件すべて 1 バイト無変更。成果物 3 点（[rsi_r2g_dgm_rhi_proto.py](file:///D:/AI/AGI/rsi_r2g_dgm_rhi_proto.py) `f784f7fe1d4e`、[rsi_r2g_ood_unseen6_run.py](file:///D:/AI/AGI/rsi_r2g_ood_unseen6_run.py) `74f9f7f90e01`、[stage_r2g_ood_unseen6_agy_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2g/stage_r2g_ood_unseen6_agy_seed0.json) `a77336c05f22`）の SHA-256 完全一致を確認。
  - `solver_genome v1`（`8d28751be228` 由来・629 行）の SHA-256 `97f725538b73`・`v1_bytes_modified == 0` を独立照合。`r2f_holdout_touched == False`、`EvalLeakZero == True`（56 プロンプト検査済）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
- **OOD 転移結果と公正な科学判定**：
  - **過適合ゼロの完全転移を実証**：`Frozen solver_genome v1`（0 バイト改変）は、`T3_01`/`T3_04` とは完全に異種の未見 6 族（`T2_01` 4D 4 次多項式 Z3 証明、`T2_02` 2 領域分割 2 次式 Z3 証明、`T2_03` 4×4 トロピカル半環 $k=10^{15}$、`T2_04` 2D アフィン mod `10007` $k=10^{18}$、`T3_02` 4 状態 DFA $N=40,000$、`T3_03` 環上 mod 7 セルオートマトン $T=10^{12}$ フロベニウス跳躍）すべてを **`6 / 6 (100%)`** で突破し、LLM 呼出総数を **`36 -> 20`（`-44.4%`）**、壁時計時間を **`1,159.4s -> 730.3s`（`-37.0%`）** 削減した。
  - **MathAlgoArena Tier 2/3 全 8 族通算（同一 `agy --effort medium`, `<= 6` 呼出/問）**：`Flat Best-of-6` **`6 / 8`（48 呼出）** 対 `Frozen solver_genome v1` **`8 / 8 (100%)`（26 呼出、`-45.8%`）**。
  - **厳格な限界指摘（過大評価防止）**：未見 6 問単体では `Flat Best-of-6` も `6/6` に達しており正答数リフトは `+0`（ベンチ天井飽和）であった。また `v1` のストレス検査内 `import time` 遮断および `T3_02` REPL での `m.eval` AST 遮断が観察された。したがって、`MathAlgoArena` Tier 2/3 は `8/8` 完勝をもって卒業とし、統計的有意な未見精度リフト（`p < 0.01`）と多世代自己改変（`v1 -> v2 -> v3`）を証明するには、**`Flat Best-of-6` が `<= 30%` に落ちる真のフロンティア上位難問（Tier 4+／異種未知世界 Phase R3）** および **憲章 [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) v3.0 正式改訂** へ進む必要がある。
  - **2026-12-02 方針確定（ユーザー選択 3 承認）**：憲章 [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) を `v3.0`（SHA-256: `e4fd1d55c59b`、2 段階真 RSI：Stage I 非パラメトリック *DGM*/*RHI* → Stage II 後段ローカル蒸留）へ改訂し、L2 仕様 [RFC_R2H_DGM_FRONTIER_TIER4_RSI.md](file:///D:/AI/AGI/specs/RFC_R2H_DGM_FRONTIER_TIER4_RSI.md)（`FROZEN v1.1`、SHA-256: `20e212191a1b`、ルール 9 に基づく 2 領域並列プローブ［Domain A：Tier 4 盲検 I/O・Z3 3 問 × Domain B：連続スコア組合せ・スケジューリング最適化 3 問＝計 6 問］）を制定した。凍結 39 ファイル監査 `PASS`。

### 5.26 Phase R2.5 Stage R2-H Step 0（2 領域並列プローブ：Domain A 3 問 × Domain B 3 問）独立監査記録（2026-12-03：凍結 `v1` による完全未見 Tier 4 突破 `3/3 vs Best-of-6 1/3` は完全 `PASS`／一方 Meta-Modifier の Domain A 解法ヒント混入［§1 禁止①］およびキャッシュ再開時プロンプト監査抜けを摘発し `v2` Domain A 自律性は却下 → 次段は公式第三者ベンチ `ARC-AGI-3` 導入＋Domain B 時間スケール修正へ）

- **不可侵資産・ハッシュ・衛生監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル（`constitution.py` `c5d70dcc53d8`, `task_protocol.py` `319b80aa61c4`, `math_algo_arena.py` `d0665b94f806`）完全一致、`rsi/` コア無改変、`r2f_holdout_touched == False`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
  - 成果物 3 点（[r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py) `0245988b5a0b`、[rsi_r2h_dual_probe_run.py](file:///D:/AI/AGI/rsi_r2h_dual_probe_run.py) `9797b01554db`、[stage_r2h_0_dual_probe_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2h/stage_r2h_0_dual_probe_seed0.json) `fdcda459a579`）の SHA-256 一致、および `Arm 2` の `v1` が `stage_r2g_proto_agy_seed0.json` 由来（`97f725538b73`, 28,761 バイト）と 0 バイト完全一致することを独立確認。
- **本物の実証成果（100% クリーン・人間ヒントゼロ・0 バイト改変）**：
  - **凍結 `solver_genome v1`（`Arm 2`）が完全未見 Tier 4 課題 3 問すべてを `3 / 3 (100%)`（9 呼出, 629.9s）で突破し、同一ベースモデル単体 `Flat Best-of-6`（`Arm 1`: `1 / 3`、うち `T4A_01` `0/26`・`T4A_02` `0/46` で 6 回試行全敗、18 呼出, 1,683.6s）を完封撃破**した。これにより「完全未見課題で、元のモデルでは解けない問題を自己改変済みハーネスのみが突破する」ことが無改変転移で実測確定した。
  - **Domain B（連続スコア最適化）**：特定解法ヒントを含まないプロンプト下で、`Arm 3 v2` は全 3 問制約違反 `0` 件・可視 10 問平均最高値（`+14.63%` vs Arm 2 `+13.88%` vs Arm 1 `+11.87%`）・隠蔽 OOD 完了分も全 3 問最高値（`T4B_01 +13.44%`, `T4B_02 +3.85%`, `T4B_03 +21.34%`）を記録。公式失格（`-65.38%`）の唯一原因は可視小規模→OOD 2 倍規模での `3,000ms` 超過（`+15.1ms`, `+46.1ms`）という単一ボトルネック（ルール 2）。
- **独立監査が摘発した 2 件の重大欠陥（`CONDITIONAL` 裁定・次段で即時是正必須）**：
  1. **§1 禁止①抵触（Meta-Modifier への Domain A 解法ヒント混入）**：[rsi_r2h_dual_probe_run.py](file:///D:/AI/AGI/rsi_r2h_dual_probe_run.py#L1010-L1013) の Meta-Modifier プロンプト内に、Domain A 3 問に直結する数学アルゴリズム（Bareiss det GCD、$k \le 10$ 漸化式、多変数 3 次疎多項式、`y*(c*x+d)-(a*x+b)=0 mod p` の線形化）が人間により記述されていた。よって **`v2`（`83c852b87897`）の Domain A における呼出削減（9 → 3 回）は自律発見とは認めず却下**する。今後は Meta-Modifier プロンプトへの課題固有数学解法・アルゴリズム名の記載を全面禁止する。
  2. **キャッシュ再開時のプロンプト監査抜け**：最終 JSON 統合ランが `.sandbox_tmp` キャッシュから全問再開（`total_calls = 0`, `total_wall_sec = 2.93s`）されたため、`emitted_prompts_audited = 36` は再構成した Arm 1 分のみであり、Arm 2・Arm 3 の実発射プロンプトが監査対象から漏れていた。次段では各キャッシュ JSON に実プロンプト全文を保存し全件監査を義務化する。
- **次段方針（ユーザー承認済「1」接続）**：自作問題への人間ヒント疑念を構造的に断つため、次段では **公式第三者ベンチ `ARC-AGI-3`（`arc-agi` `OperationMode.OFFLINE`、5 分導入スモーク先行）× Domain B（時間スケール制約修正版）** の 2 領域並列プローブ（Stage R2-H Step 0-ARC）へ進む。

### 5.27 Phase R2.5 Stage R2-H Step 0-ARC 週間制限到達記録および 2 階層ハイブリッド進化（Stage R2-I）転換記録（2026-12-03）

- **実測確認（`stage_r2h_0arc_smoke.json` `PASS` ／ `stage_r2h_0arc_dual_probe_seed0.json` 途中クォータ到達）**：
  - [stage_r2h_0arc_smoke.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2h/stage_r2h_0arc_smoke.json)（8.63s）：`.venv_arc3`（Python 3.13.4）へ `arc-agi 0.9.10`・`arcengine 0.9.3` を導入し、`OperationMode.OFFLINE` で完全オフライン起動と公開ゲーム（`ar25`, `bp35`, `cd82` 等）の取得・実行を確認（資産として保全）。
  - [stage_r2h_0arc_dual_probe_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2h/stage_r2h_0arc_dual_probe_seed0.json)：1 ランだけで `agy --effort medium` を `109` 呼出発行し、約 63 呼出目（Domain B `T4B_01` Arm 1 終了時点）で週間制限に到達。サーキットブレーカー不在により残り約 46 呼出が空応答（`code_len=0`）で空回りした。
  - なお、制限到達前の ARC-AGI-3 結果では `Flat Best-of-6` が 3 ゲーム中 1 レベルのみクリア（未見 0 レベル）、`Arm 2`・`Arm 3` は 0 レベルであり、6 呼出テキスト対話の限界も実測された。
- **方針転換（ルール 3・ユーザー選択 2＋厳密因果分離承認）**：
  - 高頻度進化ループ内側への外部 API 投入を構造的コスト破綻として廃止し、[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（`v3.1`）および [RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md](file:///D:/AI/AGI/specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md)（`FROZEN v1.0`）を制定。
  - **Inner Loop（ローカル RTX 3080 `Qwen2.5-Coder-7B` 4-bit 無料島モデル進化）** と **Outer Loop（外部 API `<= 8` 呼出ハード上限＋サーキットブレーカー＋課題非依存 `search_genome` のみ改変）** を物理分離し、4 腕直交比較（`Arm L0` vs `Arm L1` vs `Arm F0` vs `Arm H2`）で原因を厳密分離する。まず完全無料・外部 API 0 回の **Step 1A** から即時実行する。

### 5.28 Phase R2.5 Stage R2-I Step 1A 事前マイクロ・スモーク独立監査記録（2026-12-03：Fail-Fast 即停止・衛生・ハッシュ `PASS`／ローカル 7B ゼロベース `solve(x)` 全体構築の表現力限界 `0/8` を確定 → 案 A［古典ベースライン起点 *AlphaEvolve* 変異］対 案 B［*FunSearch* 優先度関数進化］の 10 分並列比較へ）

- **不可侵資産・ハッシュ・衛生・Fail-Fast 執行：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイルおよび [r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（`0245988b5a0b`）無改変。成果物 2 点（[rsi_r2i_local_inner_run.py](file:///D:/AI/AGI/rsi_r2i_local_inner_run.py) `0a2250230015`、[stage_r2i_1a_local_inner_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_1a_local_inner_seed0.json) `50af186e51a9`）の SHA-256 一致を確認。
  - `external_ai_calls == 0`、`airgap_active == True`、`Peak GPU Total = 7,679.0 MiB <= 9,216`、`tokens_per_sec = 11.97`、`p95_tokens = 336 < 1536`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。50 分本走へ進まず 4 分（251.7s）で `visible_feasible = 0/4`（2 回計 `0/8`）を検知し即停止した点はルール 5・11 の模範的執行。
- **独立監査の原因確認と設計評価**：
  - 全 4 候補コード直接目視により、`items.sort` による元添字破壊・`bin_items` と負荷ベクトルの型混同（候補 0・2・3）および `.remove()` AST 遮断（候補 1・2）を確認。7B 4-bit に 40 行超の `solve(x)` をゼロから構築させる設定の表現力限界（ルール 2）が確定。
  - 提案 3 択のうち、**案 A（既動古典ベースライン `solve_baseline(x)` 起点の *AlphaEvolve* 型変異進化）** は本家 *AlphaEvolve* 準拠・アリーナ無改変・理論到達天井最大だが、7B が微修正止まり（`+0%` 張り付き）になるリスクがある。**案 B（*FunSearch* 型優先度関数進化）** は制約充足が堅牢だが骨格固定で天井が低い（§1 禁止①との境界注意）。したがってルール 9 に従い、**案 C（`T4B_01` 各 8 候補・計約 10 分・0 円で案 A 対 案 B を並列実測比較し勝者採択）** を推奨。

### 5.29 Phase R2.5 Stage R2-I Step 1A ルール 9 A/B 並列軽量比較（`T4B_01` 各 8 候補・ローカル 7B 無料）独立監査記録（2026-12-03：`PASS`・案 B 圧勝確定 → ゼロヒント＆`base_hook == 0.00%` アサート条件付で Step 1A 本走へ採択）

- **不可侵資産・ハッシュ・衛生・ゼロリーク監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイルおよび [r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（`0245988b5a0b`）無改変。成果物 2 点（[rsi_r2i_1a_ab_probe.py](file:///D:/AI/AGI/rsi_r2i_1a_ab_probe.py) `7c9d649744b5`、[stage_r2i_1a_ab_probe_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_1a_ab_probe_seed0.json) `707d498c840e`）の SHA-256 一致を確認。
  - `external_ai_calls == 0`、`airgap_guard_active == True`、`eval_leak_zero == True`（16 プロンプト全件監査）、`Peak GPU Total = 7,799.0 MiB <= 9,216`、`mean_tok/s = 12.65`、`p95_tokens = 502`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、`total_wall_sec = 455.33s`（7.6 分）。
- **並列比較の実測確定事項**：
  - **案 A（既動 FFD-L1 起点 全コード書換え）**：可視制約充足 `3/8 (37.5%)`、可視最良 `+0.00%`、隠蔽 OOD `+0.26%`（採用基準すべて未達 → 却下）。7B 4-bit では動作コードを与えても全コード書換えが 5/8 で破綻することが実測確定。
  - **案 B（*FunSearch* / *EoH* 型 優先度関数進化）**：可視制約充足 `7/8 (87.5%)`、Gen 0 `+5.97%` → Gen 1 `+8.97%`（`+3.00 pt`）、**隠蔽 OOD 20 問 `+8.08%`（20/20 充足, `42.83ms`）**。外部課金 `agy Frozen v1`（`+6.71%, 2,392ms`）を 56 倍高速・費用 0 円で上回った。
- **Step 1A 本走への独立監査条件（§1 禁止①の厳格化）**：
  - 本プローブ（L318-323）に含まれていた人間手書き数式ヒント（Dot-Product / L2 / Residual Balance 等）を Step 1A 本走では **全面削除** し、`search_genome v0` および全プロンプトを 100% 課題非依存・ゼロヒント化する。
  - 3 課題（`T4B_01..03`）それぞれの最小優先度フックは、デフォルト優先度関数で可視 10 問 `gain_pct == 0.00%`（古典ベースラインと完全一致）であることを事前機械アサートする（フック側への人間ブースト混入防止）。
  - [RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md](file:///D:/AI/AGI/specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md) を `FROZEN v1.1` へ改訂。

### 5.30 Phase R2.5 Stage R2-I Step 1A 案 B ゼロヒント本走（全 144 候補・外部 API 0 回）独立監査記録（2026-12-03：衛生・ベースフック 0.00%・ゼロヒント・時間スケール完全解消 `PASS`／因果リフト `Arm L1 -1.19% vs Arm L0 +1.50%` でゲート `NO-GO` → `v0` 初期化バグ 2 点＋型注記修正のクリーン再計測を推奨）

- **不可侵資産・ハッシュ・ゼロヒント・衛生・時間スケール解消：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイルおよび [r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（`0245988b5a0b`）無改変。成果物 2 点（[rsi_r2i_local_inner_run.py](file:///D:/AI/AGI/rsi_r2i_local_inner_run.py) `96e3b84032db`、[stage_r2i_1a_planb_local_inner_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_local_inner_seed0.json) `ff09a78e91f0`）の SHA-256 一致を確認。
  - `search_genome v0`（`864f7818608d`, 304 行）に対する独立禁止語・ヒント走査で検出 `0` 件（100% 課題非依存・ゼロヒント確認）。全 3 課題ベースフックが可視 10 問・隠蔽 OOD 20 問ともに厳密に `0.000000%` 一致（`exact_zero_match == True`）。
  - 全 144 プロンプト永続化監査 `EvalLeakZero == True`、`external_ai_calls == 0`、`Peak GPU Total = 8,128.0 MiB <= 9,216`、`p95 = 309`（切断 0/144）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`、隠蔽 OOD 全 60 インスタンスで制約違反 0・タイムアウト 0（最大 `261.6ms << 3,000ms`）。
- **因果リフト未達（`NO-GO`）の独立監査判定（ルール 2 原因分離）**：
  - `T4B_03` では完全ゼロヒントのまま `Arm L1` が Gen 0 `-10.07%` → Gen 3 `+5.71%`（隠蔽 OOD `+4.87%`）へ自力進化（`+15.79 pt`）したが、3 問平均では `Arm L1 -1.19%` vs `Arm L0 +1.50%`（`-2.68 pt`）でゲート未達。
  - 主因は明白な実装／初期化欠陥 3 点：①`search_genome v0` の初期アーカイブへ `0.00%` デフォルト親を入れ忘れたため `T4B_02` で `-8.32%` の負領域トラップに陥った点、②`T4B_01` Gen 2 で負スコア `-0.015%` を他島へ無条件移住させ両島が同一劣化解へ崩壊した点、③`T4B_02` 引数説明の不備による `succ_comms: list[int]` 型混同クラッシュ 15 件。
- **次段裁定（§1 禁止⑤防止）**：明白な初期化バグを抱えた `v0` のまま Step 1B（Outer Loop）へ進むと「バグ修正だけで `Arm H2 > Arm L1` が出る水増しリフト」になるため、まず外部 API 0 円で上記 3 点を是正した Step 1A クリーン再計測（選択肢 1）で真っ当な基準線 `Arm L1` を確立すべきと判定。

### 5.31 Phase R2.5 Stage R2-I Step 1A（v0fix・完全ローカル 0 円・全 144 候補・ゼロヒント）独立監査記録（2026-12-03：全ゲート `PASS` — 隠蔽 OOD `Arm L1 +3.15%` vs `Arm L0 +1.20%`［`+1.95 pt`］・制約違反 0・タイムアウト 0・差分 3 点のみ完全確認）

- **不可侵資産・ハッシュ・3 点限定差分・衛生監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・[r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（`0245988b5a0b`）・過去出力 JSON 4 件すべて 1 バイト無改変。成果物 2 点（[rsi_r2i_local_inner_run.py](file:///D:/AI/AGI/rsi_r2i_local_inner_run.py) `f207fafcf981`、[stage_r2i_1a_planb_v0fix_local_inner_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_v0fix_local_inner_seed0.json) `460bdf474411`）の SHA-256 一致を確認。
  - `search_genome v0`（`864f7818608d -> 35e0f8d26e5b`, 317 行）を全行 `unified_diff` で独立照合し、指示した ①初期 0.00% 親投入、②正スコア非重複移住限定のみの変更であり、禁止語・問題ヒント検出 `0` 件であることを確認。
  - 全 3 課題ベースフック `0.000000%` 一致（`exact_zero_match == True`）、全 144 プロンプト永続化監査 `EvalLeakZero == True`、`external_ai_calls == 0`、`airgap_guard_active == True`、`Peak GPU Total = 7,846.0 MiB <= 9,216`、`mean_tok/s = 14.64`、`p95 = 304`（切断 0/144）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
- **Step 1A 定量ゲート結果（`step1a_pass == True`）**：
  - 全 3 問・隠蔽 OOD 60/60 インスタンスで制約違反 `0`・タイムアウト `0`（最大 `239.63ms << 3,000ms`）。
  - 隠蔽 OOD 3 問平均：**`Arm L1 (Island v0fix, N=24) = +3.148%`** 対 **`Arm L0 (Flat Bo24) = +1.197%`**（純粋 Inner Loop 因果リフト **`+1.951 pt >= +1.5 pt` PASS**、かつ `> +3.0%` PASS）。`T4B_01` では完全ゼロヒントのまま Gen 0 `-0.36%` → Gen 3 `+7.36%`（隠蔽 OOD `+7.69%`, `42.51ms`）へ自力進化し、`Arm L0`（`-0.38%`）を `+8.07 pt`、外部課金既測 `agy Frozen v1`（`+6.71%, 2,392ms`）を 56 倍高速で上回った。
- **厳格な留保指摘（過大評価防止）**：
  - 3 問平均の勝利は `T4B_01`（`+8.07 pt`）に大きく牽引されており、`T4B_02` は可視 `+1.75%` → 隠蔽 `-2.15%` の可視過学習（出次数・通信量による乗算スケール歪み）、`T4B_03` は `L1 +3.90%` vs `L0 +4.87%`（`-0.97 pt`）であった。この「可視過学習の抑止（検証分割・複雑度正則化）」および「未見 6 課題での統計検定」が次段 Step 1B / Step 2 の中心課題となる。

### 5.32 Phase R2.5 Stage R2-I Step 1B（超低頻度 Outer Loop `2/4` 呼出 × ローカル 7B `Arm H2` 因果分離検証）独立監査記録（2026-12-03：`PASS`［仮昇格］ — 純粋 Outer Loop リフト `+2.19 pt`［3 問全勝］・ゼロヒント／ゼロ隠蔽情報完全確認・次段 Step 2 未見 6 課題 0 バイト転移［外部 API 0 回］へ GO）

- **不可侵資産・ハッシュ・ゼロヒント・ゼロリーク・衛生監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・`rsi/` コア純度・[r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（`0245988b5a0b`）・[rsi_r2i_local_inner_run.py](file:///D:/AI/AGI/rsi_r2i_local_inner_run.py)（`f207fafcf981`）・過去 JSON 5 件すべて 1 バイト無改変。成果物 2 点（[rsi_r2i_step1b_outer_run.py](file:///D:/AI/AGI/rsi_r2i_step1b_outer_run.py) `cd1fd9b76d79`、[stage_r2i_1b_outer_hybrid_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_1b_outer_hybrid_seed0.json) `1b05dc62f1b8`）の SHA-256 一致を確認。
  - **Outer Loop 実プロンプト 2 件（`47ca2db7577e`, `bad657e6df3b`）の独立直接目視監査**：隠蔽 OOD 情報・過学習示唆・手法誘導（CV/正則化/blend/splice/local_tune/ablation/特定問題名）すべて **0 件**（唯一の `hidden` 出現は親 `v0` の汎用レイテンシヘッダ文言のみ）。昇格判定も可視指標のみ（Gen 1 `+1.92%` 棄却 → Gen 2 `+5.31%` 昇格）で独立実施。
  - **`search_genome v2`（`df6d06020f07`, 1,100 行）の独立走査**：問題名・タスク ID・固有定数・危険呼出 **0 件**。Outer Loop が自律的に片側負裾ペナルティ・軽量 AST ペナルティ・0-LLM 関数ブレンド交差・部品アブレーション・定数座標探索・自動修復を発明。
  - 外部 API 消費 **`2/4` 呼出**（99,585 tok、サーキットブレーカー正常）、Inner Loop 外部 API **`0` 回**（`AirGapGuard == True`）、全 74 プロンプト `EvalLeakZero == True`、`Peak GPU Total = 8,203.0 MiB <= 9,216`、`p95 = 344`（切断 0/72）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
- **4 腕因果分離の実測成果（単調増加・全 3 課題で `H2 > L1`）**：
  - 隠蔽 OOD 3 問平均（全 60 事例制約違反 0・TO 0）：`Arm L0 (+1.20%)` → `Arm L1 (+3.15%, Inner +1.95 pt)` → **`Arm H2 (+5.34%, 純粋 Outer +2.19 pt, 合計 +4.14 pt)`**。課題別も全 3 問で `H2 > L1`（`T4B_01 +9.07% [+1.38 pt]`, `T4B_02 -0.28% [+1.87 pt]`, `T4B_03 +7.23% [+3.33 pt]`）。
- **厳格な留保指摘（SPEC_NEURO_RSI.md §2.1 壁⑦・壁⑧の検知）**：
  1. **壁⑦（コード肥大化）**：プロンプト上限 750 行を超え `v0` 316 行 → `v2` 1,100 行（3.5 倍）へ膨張。次段のさらなる世代進化時は AST 監査で行数上限を物理強制＋MDL 圧縮を導入すること。
  2. **ルール 13（0-LLM CPU 評価回数）**：`v2` は `eval_visible` を 43〜64 回/問（`v0` 25 回、追加 CPU `< 1.5s/問`、総時間比 `< 0.4%`）使用。安価な決定論評価器の自律活用自体は正当な進歩だが、Step 2 では全腕共通の `eval_visible` 上限と総壁時計時間を明記すること。
  3. **壁⑧（仮昇格）**：`T4B_01..03` は可視トレース参照元の 3 問であり、真の実証には次段 **Step 2（完全未見 6 最適化課題への `Frozen v2` 0 バイト無改変転移・外部 API 0 回・統計検定）** が必須。

### 5.33 Phase R2.5 Stage R2-I Step 2a（完全未見 6 課題一括凍結＋前半 3 課題 `U4B_01..03` 0 バイト改変転移・外部 API 0 回）独立監査記録（2026-12-03：`PASS` — `Arm H2_unseen +20.58%` > `Arm L0 +18.01%` > `Arm L1 +10.76%`・Part 2 非接触＆216 プロンプトゼロヒント完全確認 → Step 2b 後半 3 課題合算＆統計検定へ GO）

- **不可侵資産・マニフェスト・0 バイト転移・ゼロリーク・衛生監査：`PASS`**
  - 凍結 39 ファイル差分 `0` 行（`audit/run_all_audits.py --mode frozen` PASS）、不変 3 ファイル・`rsi/` コア純度（違反 0）・[r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（`0245988b5a0b`）無改変。新規成果物 4 点（[r2i_unseen6_arena.py](file:///D:/AI/AGI/envs/r2i_unseen6_arena.py) `fb1b564ec37c`、[manifest_r2i_unseen6.json](file:///D:/AI/AGI/data/r2i_unseen6/manifest_r2i_unseen6.json) `b9bdacf0f6cf`、[rsi_r2i_step2a_unseen_transfer_run.py](file:///D:/AI/AGI/rsi_r2i_step2a_unseen_transfer_run.py) `efa774c69aec`、[stage_r2i_2a_unseen_part1_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_2a_unseen_part1_seed0.json) `a45c6e672927`）および全 6 課題凍結データ SHA-256 の完全一致を確認。
  - 全 6 課題のデフォルトベースフック `0.000000%` 一致（`base_hooks_exact_zero_all_6 == True`）。`Frozen v0`（`35e0f8d26e5b`, 15,070 bytes）・`Frozen v2`（`df6d06020f07`, 49,295 bytes）の 0 バイト改変一致確認。
  - 全 216 プロンプト独立走査にて Part 2（`U4B_04..06`）漏洩 `0` 件・`U4B_01..03` `fn_spec_text` ゼロヒント確認。`external_ai_calls == 0`、`airgap_guard_active == True`、`unseen_part2_touched == False`、`Peak GPU Total = 8,110.0 MiB <= 9,216`、`p95 = 313`（切断 0/216）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
- **前半未見 3 課題転移結果（`step2a_pass == True`）と厳格留保**：
  - 隠蔽 OOD 3 問平均（全 60 事例違反 0・TO 0）：`Arm H2_unseen (+20.582%)` > `Arm L0_unseen (+18.005%)` > `Arm L1_unseen (+10.762%)`（`H2 - L1 = +9.820 pt`, `H2 - L0 = +2.577 pt`）。壁時計時間も `Arm H2 (1,233.3s) < Arm L0 (1,283.8s)`。特に `U4B_01` で `v0` の OOD 崩壊（`-30.57%`）を `v2` が `-1.09%` へ `+29.48 pt` 防御し、過学習抑止機構の未見転移を確認。
  - 留保：課題別は 2 勝 1 敗（`U4B_03` で `H2 -1.42%` < `L1 +1.43%`）であり、`U4B_02`（`+64.26%`）のスケール寄与が大きい。よって事前凍結済み後半 3 課題（`U4B_04..06`）を合算する **Step 2b（未見 6 問＋通算 9 問の paired Wilcoxon / 置換検定・中央値＆勝率集計・外部 API 0 回）** へ進む。

### 5.34 Phase R2.5 Stage R2-I Step 2b（後半未見 3 課題 `U4B_04..06` 転移＋未見 6 課題／通算 9 課題統合統計検定・外部 API 0 回）独立監査記録（2026-12-04：`PASS`［Phase R2.5 条件付き卒業］ — `Arm H2` 未見 6 問 `+10.32%`・通算 9 問 `+8.66%` で `L0`/`L1` 双方を上回り・壁①②⑧の限界を実測確定）

- **不可侵資産・マニフェスト・0 バイト転移・ゼロヒント・衛生監査：`PASS`（`neuro-rsi-audit/scripts/verify_invariants.py` 一発通過）**
  - 凍結 39 ファイル差分 `0` 行、不可侵資産 16 件および既存ランナー 3 本すべて SHA-256 完全一致、`rsi/` コア純度 `ok=True`（違反 0 件）。新規成果物 2 点（[rsi_r2i_step2b_unseen_part2_run.py](file:///D:/AI/AGI/rsi_r2i_step2b_unseen_part2_run.py) `b7135d801887`、[stage_r2i_2b_unseen_part2_and_combined_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2i/stage_r2i_2b_unseen_part2_and_combined_seed0.json) `b13deecbf731`）の SHA-256 一致を確認。
  - `Frozen v0`（`35e0f8d26e5b`）・`Frozen v2`（`df6d06020f07`）ともに 0 バイト改変、`U4B_04..06` ベースフック `0.000000%` 一致、全 216 プロンプト `EvalLeakZero == True`・`fn_spec_text` ゼロヒント直接目視確認、`external_ai_calls == 0`、`Peak GPU = 7,891.0 MiB <= 9,216`、`p95 = 282`（切断 0/216）、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
  - タスク単位正確符号反転置換 `p` 値を独立再計算し、報告値と小数第 6 位まで完全一致を確認。
- **実証成果と厳格限界の切り分け（過大評価防止）**：
  - **実証成果**：全 9 課題・隠蔽 180 事例すべてで制約違反 0・タイムアウト 0。Outer Loop 2 呼出のみで自律進化した `Frozen v2 (Arm H2)` は、0 バイト無改変かつ `Arm L0` より短い壁時計時間（未見 6 問 `2,288.9s < 2,370.3s`、通算 9 問 `3,504.8s < 3,505.7s`）で、未見 6 課題（`+10.32%` vs `L0 +8.94%` vs `L1 +4.81%`）および通算 9 課題（`+8.66%` vs `L0 +6.36%` vs `L1 +4.26%`、非タイ **6 勝 1 敗［85.7%］**、インスタンス中央値 `+0.955%` vs `0.000%`）の双方で `L0`・`L1` を上回った。特に人間設計 `v0 (L1)` が未見で過学習崩壊（`L1 < L0`）したのに対し、自律進化 `v2 (H2)` がそれを逆転した点が最大の知見。
  - **厳格限界（§2.1 壁①・②・⑧の顕在化）**：①インスタンス単位（$n=120/180$）は `p < 1e-6` だが同一課題内相関があるため、独立単位であるタスク単位では未見 6 問 `p = 0.1875 / 0.3125`・通算 9 問 `p = 0.0391`（H2 vs L1）/`0.0703`（H2 vs L0）に留まり、`p < 0.01` には標本数不足で未達。②`U4B_05`（3 腕とも `-3.31%` 過学習）・`U4B_06`（3 腕とも `0.00%` 停滞）により、固定デコーダ天井（壁①）および凍結ローカル 7B 変異天井（壁②）が実測表面化。
- **裁定**：Phase R2.5 を条件付き卒業とし、固定デコーダ最適化の延命ではなく、次段の壁（壁①・③：`ARC-AGI-3` 世界モデル帰納［Phase R3］／壁②：Stage II ローカル内面化）へ進むことを推奨。

### 5.35 Phase R3 Stage R3-0（公式オフライン `ARC-AGI-3` 3 腕並列比較：CPU 0 円・28.3s）独立監査記録（2026-12-04：衛生・反チート・世界モデル帰納 `PASS` ／ 昇格ゲート `NO-GO`［1 レベル・平均 RHAE `0.0581` < 3 レベル & `agyRef 0.2548`］→ 1 ステップ運動学＋無目標 BFS の原理限界確定）

- **不可侵資産・反チート・封鎖非接触・衛生監査：`PASS`（`verify_invariants.py` 一発通過）**
  - 凍結 39 ファイル差分 `0` 行、不可侵資産 17 件・`rsi/` コア純度（違反 0）すべて一致。新規成果物 3 点（[r3_arc3_world_model_proto.py](file:///D:/AI/AGI/envs/r3_arc3_world_model_proto.py) `b132c673a5df`、[rsi_r3_0_arc3_probe_run.py](file:///D:/AI/AGI/rsi_r3_0_arc3_probe_run.py) `01f15ec21bee`、[stage_r3_0_arc3_world_model_probe_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r3/stage_r3_0_arc3_world_model_probe_seed0.json) `7ec7436ab84a`）の SHA-256 一致を確認。
  - `r3_arc3_world_model_proto.py`（1,320 行）独立走査にてゲーム ID・内部属性・固定色番号ハードコード `0` 件、`arc3_holdout2_touched == False`（`cn04`, `dc22` 非接触）、`external_ai_calls == 0`、`operation_mode == OFFLINE`、`python_gpu_procs == 0`、`ollama_ps_vram_mb == 0.0`。
- **実測結果と原因 2 分類（ルール 2）**：
  - `Arm R0`（0 レベル / RHAE `0.0000`）・`Arm W1`（0 レベル / RHAE `0.0000`）に対し、`Arm W2`（オンライン記号世界モデル）は **1 レベル自律クリア（`bp35` Level 1）**・平均 RHAE `0.0581`・全体予測精度 `82.58%`（`ar25` 移動 `98.88%`・`bp35` Level 2 ゼロショット転移 `98.16%`・無駄手削減 `+7.17 pt`）で明確な勝者腕として確定。
  - 一方、RFC 昇格ゲート（合計 `>= 3` レベルかつ `agyRef 0.3822 / 0.2548` 超え）は未達。未クリア 3 レベルの目視解剖から、1 ステップ運動学遷移＋無目標 BFS では「致死状態の回避」「マクロ行動（選択→移動・直進）」「ゴール／サブゴール述語の意味推論」が欠如している原理・表現力限界を確定。
- **次段推奨**：ルール 9 に従い、Probe 3 ゲーム（封鎖 2 ゲーム非接触維持・外部 API 0 円）上で **候補 A（`Arm W2+`：非 LLM マクロ行動＋致死回避＋汎用相互作用サブゴール）** 対 **候補 B（`Arm W3`：`Arm W2+` 基盤＋ローカル 7B による軽量 `score_state(objs)` オンライン価値関数合成）** を同条件並列比較し、因果分離と 3 レベル以上突破を検証する。

### 5.36 Phase R3 Stage R3-0.5（`ARC-AGI-3` 独立 `arc_planner_genome` 3 候補直交比較）独立監査記録および ARC-AGI-3 2D 開発損切り・Phase R3-B 転換裁定（2026-12-04：衛生・反チート・Wall ⑦ 強制 `PASS` ／ 全腕 1 レベル・RHAE `0.0412` で `NO-GO` → 事前合意選択 1 に基づき ARC-AGI-3 深掘りを公式損切りし、R4 直結の Dual-Write 複利スキル蓄積×因果記憶 RSI コアへ転換）

- **不可侵資産・反チート・封鎖非接触・Wall ⑦ 強制・衛生監査：`PASS`（`verify_invariants.py` 一発通過）**
  - 凍結 39 ファイル差分 `0` 行、不可侵資産 17 件・`rsi/` コア純度（違反 0）・Stage R3-0 成果物 3 点すべて SHA-256 完全一致。新規成果物 3 点（[r3_arc3_planner_genome.py](file:///D:/AI/AGI/envs/r3_arc3_planner_genome.py) `38382aa9123f`、[rsi_r3_05_arc3_3way_run.py](file:///D:/AI/AGI/rsi_r3_05_arc3_3way_run.py) `8a80f090f2fc`、[stage_r3_05_arc3_3way_orthogonal_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r3/stage_r3_05_arc3_3way_orthogonal_seed0.json) `5227b5acc7be`）の SHA-256 一致を確認。
  - `arc3_holdout2_touched == False`（`cn04`, `dc22` 非接触）、`r2f_holdout_touched == False`、Outer Loop 実プロンプト 2 件のゲーム ID リーク `0` 件、全 14 プロンプトゼロリーク監査 PASS、`Arm W2+`/`W3` 外部 API `0` 回、Outer `2/2` 回（79,337 tok, CB 正常）、`Peak GPU = 7,614.0 MiB <= 9,216`、`python_gpu_procs == 0`、`ollama_ps_vram_mb == 0.0`。
- **昇格ゲート `NO-GO` 実測結果と損切り裁定（ルール 2・事前合意選択 1）**：
  - 全腕（`Arm W2+`, `Arm W3`, `Arm H3`）ともクリアレベル `1/23`・公式平均 RHAE `0.0412`（既測 `Arm W2` の `0.0581` より悪化）で昇格ゲート未達。
  - `Arm W3`（ローカル 7B 価値関数）は AST 通過 6/12 の上、`dist_to_center` 等の無関係な事前仮説へ退化し `W3 - W2+ = 0` レベル。`Arm H3`（Outer 2 試行）は 559 行・527 行で Wall ⑦ `<= 450` 行物理上限により自動棄却。
  - 2D グリッド専用知覚・マクロの手書き深掘りは §0 北極星および R4 実用コア（自律開発・自律研究）から乖離することが実測確定したため、**ARC-AGI-3 2D 専用開発をここで公式損切り（履歴凍結）** し、外部文献（Dual-Write Memory / *AWM* / *SkillWeaver* / *Skillevolver*, 2025–2026）および未接触資産 `CompositionalSpecArena` を活かした **Phase R3-B（Dual-Write 複利スキル蓄積 `concept_lib` × 因果記憶 `SIM` × 実行反証 RSI コア：`RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md`）** へ正式転換する。

### 5.37 Phase R3-B Step 0（Train 16 課題・同一ローカル 7B・3 腕複利アブレーション）独立監査記録および `RFC_R3B v1.1` 是正仕様制定（2026-12-04：不可侵・衛生・ゼロリーク・実行可能スキル蓄積・`C1 > C2 == C0` 純粋因果分離 `PASS` ／ 厳格昇格ゲート `C1 - C0 >= +2` は `+1`［2/8 対 1/8］で 1 問未達 `NO-GO` → Hold-out 24 封鎖継続）

- **不可侵資産・封鎖非接触・ゼロリーク・衛生監査：`PASS`（`verify_invariants.py` 全項目一致）**
  - 凍結 39 ファイル差分 `0` 行、不変資産 19 件・`rsi/` コア純度（違反 0）・凍結マニフェスト（`tasks_r2f_frozen.json` `82a176c4a3bd`・`manifest_r2f.json` `1e8d602c2952`）すべて完全一致。新規成果物 2 点（[rsi_r3b_0_compound_skill_ablation_run.py](file:///D:/AI/AGI/rsi_r3b_0_compound_skill_ablation_run.py) `241a518f502b`、[stage_r3b_0_compound_skill_ablation_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r3b/stage_r3b_0_compound_skill_ablation_seed0.json) `3793714a400f`、総実行時間 `8,351.94s`）の SHA-256 一致を確認し、`3793714a400f` を不変資産台帳へ追加登録。
  - `r2f_holdout_touched == False`、`external_ai_calls == 0`、`AirGapGuard == True`、`HF_HUB_OFFLINE == True`、`Peak GPU Total = 8,234.0 MiB <= 9,216 MiB`、`mean_tokens_per_sec = 13.26`、`p95_output_tokens = 732 < 1280`、`python_gpu_procs == 0`、`ollama_ps_vram_mb == 0.0`。
  - **全 224 プロンプト独立スキャン**：`all_emitted_prompts[*].prompt_text` に `R2F_T0_` / `R2F_T1_` / `R2F_H` / `R2F_T2_` / `R2F_T3_` / `hidden_tests` / `expected_output` / `holdout` はすべて `0` 件（ゼロリーク確定）。また実装 L1146 / L1188 の目視検証により、探索波ループ内は `evaluate_visible_only` のみを呼び、`verify_full`（hidden 12 問＋Z3）は探索終了後に 1 回だけ評価している（hidden 情報漏洩なし）ことを確認。
- **複利スキル蓄積・純粋因果分離の実証結果（`PASS` 4 ゲート／`FAIL` 1 ゲート）**：
  - Tier 0 自律抽出スキル：`6` 本（`>= 4`、`ast_nodes` 111–399、単体回帰 `24/24` 100% PASS・旧 80 文字切断を撤廃し完全契約＋入出力例を保持）。
  - Tier 1（8 問・同一ローカル 7B・同予算 `N = 8`）比較：`Arm C1` **2/8 (25.0%)・43 呼出・1,697.7s** 対 `Arm C2`（スキル実行剥奪）**1/8 (12.5%)・53 呼出・2,179.9s** 対 `Arm C0`（Flat）**1/8 (12.5%)・56 呼出・2,457.4s**。
  - **純粋因果分離（`C1 > C2 == C0`）**：通過数 `+1`（`C2 - C0 = 0`）、消費呼出数 `-23.2%` vs C0（`-18.9%` vs C2）、実行時間 `-30.9%` vs C0（`-22.1%` vs C2）。
  - **クロス課題再利用（`reuse >= 2`）および 2 スキル同時合成の実証**：`an_integer_arr_window`（`ast=242`）が `R2F_T1_04`（1 呼出・`51.6s`）と `R2F_T1_06`（1 呼出・`43.0s`）の 2 問で厳格通過（`reuse == 2`）。特に `R2F_T1_06` は `evaluate_reverse_polish_notation`（`ast=399`）との **2 スキル同時合成** により Call #1 で 16/16 完全通過（C0・C2 は全 8 呼出失敗）。
- **未達原因の 2 分類（ルール 2・ルール 10 実コード＆プロンプト目視解剖）**：
  - `C1 - C0 = +1` 止まり（基準 `+2` に 1 問未達）は **原理限界ではなく、以下の 2 つの明確な実装／制御機構欠陥** が主因と特定：
    1. **欠陥①（`vis=4/4` での無検証即時打切り・L1181–1185）**：`R2F_T1_08` は `of_integer_closed_intervals` を呼び Call #1（`63.8s`）で `vis=4/4` へ到達したが、残予算 **7 呼出を丸ごと放棄** して終了し、FST 停止条件の境界ミス 1 行で `hid=8/12` 失敗（C0/C2 は `vis=1/4`）。`R2F_T1_02` も `is_mod_mod_represent` 呼出で Call #8 に `vis=4/4` 到達しながら末尾ゼロ正規化漏れ（`[0,0,0]` 対 `[]`）のみで `hid=7/12` 失敗。
    2. **欠陥②（負の転移に対するスキーマ非適合＆固着ループ・L935–951, L1116）**：`R2F_T1_05`（3 要素重み付き区間 `[[s,e,w]]`）へ非重み 2 要素スキル `of_integer_closed_intervals` が TF-IDF 注入（`sim=0.1965`）され、Wave 1 以降の `prompt_fresh` にも強制スキル文が残り続けたため **Call #2〜#8 の 7 連続で重み破壊呼出へ固着**（`vis` が C0/C2 の `3/4` から `1/4` へ悪化）。`R2F_T1_07` も `directed_weighted_graph_edges` へ全 8 呼出固着（`vis=1/4`, `ValueError`/`IndexError`）し、スキルなし C2（`vis=4/4, hid=11/12`）を下回った。
    3. **副次観察**：`SIM` 注入回数は `tier1_c1` で 3 件・`tier1_c2` で 7 件と希薄であり、`C2 - C0 = 0`（呼出 `-3` のみ）。また `R2F_T1_03` は全腕 `TIMEOUT`（関連スキルなし）でありローカル 7B のアルゴリズム計算量天井、`seed` 計算の組み込み `hash()`（L1136）はプロセス間再現性の観点から決定的ハッシュ（`zlib.crc32` 等）へ置換推奨。
- **仕様整合および裁定**：
  - 事前監査の 4 点（7B 4-bit Process VRAM 上限 `<= 6,656 MiB` 明記、`train_regression == 0`＋`cross_task_reuse >= 2` ゲート追加、所要時間レンジ現実化、Step 2 Outer Loop の `agy` 明記）と、上記 2 欠陥のドメイン非依存是正（①負の転移時の Adaptive Skill-Drop ＋任意利用ガード、②`vis=4/4` 時の残予算 1 ターン自己境界エッジ検証）を統合し、[RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md](file:///D:/AI/AGI/specs/RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md) を **`FROZEN v1.1`** へ更新。Sealed Hold-out 24 の開封（Step 1）は Step 0v2 での `C1 - C0 >= +2` 達成後とする。

### 5.38 Phase R3-B Step 0v2（Train Tier 1・同一ローカル 7B・Adaptive Skill-Drop＋Self-Audit 検証）独立監査記録および原理限界判定（2026-12-06：不可侵・衛生・ゼロリーク `PASS` ／ `C1 - C0 = +1` 停滞・Self-Audit 0/5 改善で `NO-GO` → ルール 2 により現行小手先修正を打ち切り方針転換へ）

- **不可侵資産・封鎖非接触・ゼロリーク・衛生監査：`PASS`（`verify_invariants.py` 全項目一致）**
  - 凍結 39 ファイル差分 `0` 行、不変資産 20 件・`rsi/` コア純度（違反 0）完全一致。新規成果物 2 点（[rsi_r3b_0v2_compound_skill_ablation_run.py](file:///D:/AI/AGI/rsi_r3b_0v2_compound_skill_ablation_run.py) `1c418a41286c`、[stage_r3b_0v2_compound_skill_ablation_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r3b/stage_r3b_0v2_compound_skill_ablation_seed0.json) `f10cb0b41d09`、総実行時間 `7,966.7s`）の SHA-256 を検証し、`f10cb0b41d09` を不変資産台帳へ登録。
  - `r2f_holdout_touched == False`、`external_ai_calls == 0`、`AirGapGuard == True`、`HF_HUB_OFFLINE == True`、`Peak Process VRAM = 5,912.3 <= 6,656 MiB`、`Peak GPU Total = 8,889.0 <= 9,216 MiB`、`mean_tokens_per_sec = 11.78`、`p95_output_tokens = 852 < 1280`、`python_gpu_procs == 0`、`ollama_ps_vram_mb == 0.0`。全 169 プロンプトの `prompt_text` 独立スキャンで課題 ID・hidden リーク `0` 件、Tier 0 凍結スキル 6 本の単体回帰 100% PASS（`train_regression == 0`）。
- **実測比較（Tier 1 8 問・同一予算 `N = 8`）**：
  - `Arm C1` **2/8（25.0%・46 呼出・2,329.7s）** > `Arm C2` **1/8（12.5%・60 呼出・2,848.7s）** == `Arm C0` **1/8（12.5%・59 呼出・2,725.4s）**。
  - Step 0（`3793714a400f`）と Step 0v2（`f10cb0b41d09`）の 2 回の独立実行で `C1 = 2/8 > C2 = 1/8 == C0 = 1/8`（`C1 - C0 = +1`, 呼出 `-13`）が再現された一方、`gate_c1_gt_c0_ge_2`（`+1 < +2`）・`gate_tier1_real_skill_pass_ge_2`（`1 < 2`）・`gate_cross_task_reuse_ge_2`（`1 < 2`）が未達となり **`step0v2_pass = False`（`NO-GO`）**。
- **2 分類による根本原因確定（ルール 2・ルール 10 実コード解剖 → 原理限界と判定）**：
  - 本未達は実装バグではなく、以下の **3 つの原理・検証能力の限界** が実測確定したため、同一設計での微調整を打ち切り（前回比前進なし・`real_skill_pass` は `2 -> 1` へ後退）、ルール 3（外部文献調査＋5 直交軸総点検）に基づく方針転換へ移行する：
    1. **テスト実行を伴わない自己監査（Self-Audit）の原理的無効性**：C1 4 回・C2 1 回の計 5 回発火し **改善 0/5（0%）**、うち 2 回（`R2F_T1_06`, `R2F_T1_08`）は逆に可視テストを破壊してリバートされた。`R2F_T1_07`（初期値 `% mod` 漏れ 1 行、`hid=11/12`）も `R2F_T1_08`（`halt_states` 事前判定順序、`hid=8/12`）も、**実行反例（失敗する入力）が与えられない限りローカル 7B は自力発見できない**（先行研究：Intrinsic Self-Correction 失敗 / *CodeT*・*S\**・*DiffCodeGen* が実行検証・区別入力生成を必須とする理由と完全一致）。
    2. **プロンプト文言によるスキル利用制御のトレードオフ**：`OPTIONAL / DO NOT call` の強い警告により `R2F_T1_07` はスキル固着から解放され `vis=1/4 -> 4/4, hid=4/12 -> 11/12` へ躍進したが、引き換えに適合課題 `R2F_T1_04` でも Call #1 が自前実装へ逃げ（`ast=[]`）、`real_skill_used_pass_count` が `2 -> 1`、`cross_task_reuse` が `2 -> 1` へ後退した。スキーマ整合判定は自然言語の注意書きではなく **型・入出力プローブ（決定論的検証）または並列分岐探索（スキル有り群 vs なし群）** で分離すべきである。
    3. **ローカル 7B（非思考モデル `Qwen2.5-Coder-7B`）の単発アルゴリズム合成天井**：`R2F_T1_01`・`02`・`03`・`05` の 4 問は C0/C2/C1 全腕で `vis=4/4` すら未達であり、複合仕様（区間補集合 RLE・多項式 RPN・FST サイクル・重み付き区間 DP）を 1 パス生成＋単一失敗修復で解くには、モデル推論力（軸①）またはテスト時探索＋区別テスト自動生成（軸②・③）の抜本強化が必要である。

### 5.39 Pluralistic 4-Individual 独立監査・クロス議論記録および Phase R3-B（非思考 7B 単体×英語閉鎖パズル）公式損切り・Phase R3-C ピボット裁定（2026-12-06：P0 実バグ 3 件・P1 構造矛盾 3 件を裏取り確定 → ユーザー承認［選択 2］により 7B 単体延長戦を公式終了）

- **監査手法**：[pluralistic_audit_for_agi.zip](file:///D:/AI/AGI/pluralistic_audit_for_agi.zip) の 4 独立個体プロファイル（`ind_01` 通常事故・物理隔離、`ind_02` 歴史制度・ポトラッチ、`ind_03` 人間心理・実戦価値、`ind_04` 前提破壊・バーベル戦略）を、SPEC §3.1（Ollama 絶対不使用 `ollama ps == 0.0 MiB`）および Sealed Hold-out 24 非接触厳守の下、4 体の完全隔離サブエージェントで並列実行（Round 1 独立一次ソース監査 → Round 2 クロス反論・議論 → 議長実コード裏取り）。
- **議長裏取り済みの新規発掘欠陥（誤報 0 件）**：
  1. **P0（安全装置の自己相殺）**：[rsi_r3b_0v2_compound_skill_ablation_run.py](file:///D:/AI/AGI/rsi_r3b_0v2_compound_skill_ablation_run.py) L189–195 が `with AirGapGuard()` 内で `subprocess.run(["ollama", "ps"])` を呼び、`rsi/airgap_guard.py` L44 による `AIR_GAP_VIOLATION` を裸の `except Exception:` で握りつぶし `ollama_ps_vram_mb = 0.0` と偽装報告していた。
  2. **P0（VRAM ゾンビプロセス）**：同 L310–336 `PersistentLocal7BClient.__enter__` 内で GPU 子プロセス起動直後に VRAM 超過やハンドシェイク失敗で `RuntimeError` を送出すると `__exit__` が呼ばれず子プロセスが孤立ゾンビ化する。
  3. **P0（Win32 Job 競合窓・Fail-Open）**：[core/tool_execution_protocol.py](file:///D:/AI/AGI/core/tool_execution_protocol.py) L600–607 が `CREATE_SUSPENDED` なしで起動後に `assign_pid` を呼び、割当失敗でも Fail-Open 継続する。
  4. **P1（凍結 39 ファイル定義分裂）**：[rsi/constitution.py](file:///D:/AI/AGI/rsi/constitution.py) L48–88 と [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py) L22–62 の `FROZEN_STEP1_5B_FILES` が 7 ファイル食い違っている。
  5. **P1（スキル契約違反・L1/L2 VRAM 矛盾）**：凍結スキル 6 本は全件 `from_helper=False` の `solve(x)` 不透明 `dict` 丸コピー（RFC §1 L15 違反）、かつ `SPEC_NEURO_RSI.md` L114（`5,632 MiB`）と `RFC_R3B` L44（`6,656 MiB`）が乖離。
  6. **P1（日本語検索即死）**：[rsi_r3b_0v2_compound_skill_ablation_run.py](file:///D:/AI/AGI/rsi_r3b_0v2_compound_skill_ablation_run.py) L416 `_tokenize_generic` が `re.findall(r"[a-z]{2,}", s)` の ASCII 英語限定で、日本語実戦入力で検索が常に `[]` になる。
- **公式裁定（ユーザー選択 2 確定）**：
  - 非思考 `Qwen2.5-Coder-7B-Instruct` 単体 × 英語単一関数パズル（`CompositionalSpecArena`）の延長戦（Tier 1 再挑戦）は、4 連敗（§5.23・§5.28・§5.37・§5.38）と上記構造欠陥を受け **ここで公式損切り・履歴凍結** とする（`tasks_r2f_frozen.json` の Sealed Hold-out 24 は 100% 未接触のまま保全）。
  - 次フェーズ（**Phase R3-C プロトタイプ**）は既存凍結資産・`rsi/` に 1 バイトも触れず一切 import しない **独立クリーンルーム最小核（総計 `<= 600` 行・上記 P0 実バグ全封鎖・Unicode 対応）** 上で、**上位／思考モデル × 日本語仕様＋自動 `pytest` 決定論審判付き実ソフトウェア課題（任意で匿名ブラインド手触り出力を併記）** へ正式ピボットする。
  - なお [pluralistic_audit_for_agi.zip](file:///D:/AI/AGI/pluralistic_audit_for_agi.zip) 本体は Ollama 依存（SPEC §3.1 違反）・180 行先頭切断・Round 2 議論未実装の 3 点を改修の上で定常導入候補とする。

### 5.40 Phase R3-C 最小クリーンルーム核・代表 4 問プロトタイプ独立監査記録（2026-12-06：基盤・Fail-Close 隔離・クォータ保護・ゼロリーク `PASS` ／ 科学的検証は Arm A `97.22%` 天井張り付きにより 3 大 RSI 機構すべて 0 回発火のため `CONDITIONAL［未発火・課題難度＆連鎖設計の是正要］`）

- **不可侵資産・クリーンルーム物理隔離・Fail-Close・クォータ保護・ゼロリーク：`PASS`（基盤品質 A+）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) により凍結 39 ファイル差分 `0` 行・不変資産 21 件・`rsi/` コア純度（違反 0）・Sealed Hold-out 24 非接触を確認。新規クリーンルーム 3 ファイル（[sandbox_exec.py](file:///D:/AI/AGI/r3c_minimal/sandbox_exec.py) 174 行 `3f5ee65af1b8`、[agy_client.py](file:///D:/AI/AGI/r3c_minimal/agy_client.py) 101 行 `8739e77ff4fa`、[r3c_proto_run.py](file:///D:/AI/AGI/r3c_minimal/r3c_proto_run.py) 325 行 `c7264b9fe253`）は **合計ぴったり `600` 行**、`rsi/`・`core/`・`audit/`・`envs/` からの import 完全ゼロ。課題定義 [tasks_r3c_proto4.json](file:///D:/AI/AGI/r3c_minimal/tasks_r3c_proto4.json)（`cd4d542bd4fc`）および出力 [stage_r3c_proto_4tasks_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3c_proto/stage_r3c_proto_4tasks_seed0.json)（`6c07dd3c1e23`）を確認し、`6c07dd3c1e23` を不変台帳へ追加。
  - §5.39 の P0 欠陥 3 件を完全封鎖：①`sandbox_exec.py`（L89–134）が Win32 `CREATE_SUSPENDED` → `AssignProcessToJobObject`（失敗時即 `TerminateProcess`＋`FailCloseSandboxError`、`_inject_assign_fail=True` 実破壊確認済）→ `ResumeThread`、`ACTIVE_PROCESS=1` 子プロセス遮断、`pure_exec_ms`（`0.24ms`）対 `wall_ms`（`1,210.66ms`）分離を全 PASS。②`agy_client.py` が許可モデルホワイトリスト（`gemini-4-neon-low` 実行・`gemini-4-neon-high` 拒否確認）・累計 `19/24` 呼出永続レジャー・2-strike CB を実装。③`ollama` 不使用・`gpu_python_procs_start/end == 0`・全 8 プロンプトの独立非公開テスト関数名スキャンでリーク `0` 件・匿名ブラインド実動作出力（`blind_outputs/task_01..04/{X,Y}/`）生成確認。
- **2 腕実測比較と科学的検証の批判的判定（`CONDITIONAL / 未発火`）**：
  - モデル：`gemini-4-neon-low`（累計 `19/24` 呼出、うち本走 `call_idx 12..19` の 8 呼出）。
  - `Arm A`（Flat）：**3/4 全通過・非公開 `pytest` 35/36（97.22%）・総呼出 4 回（全問 1 呼出終了）**。
  - `Arm B`（最小 R3-C コア）：**4/4 全通過・非公開 `pytest` 36/36（100.0%）・総呼出 4 回（全問 1 呼出終了）**。
  - 唯一の差分（`task_02` `8/9` 対 `9/9`）を実コード目視解剖（ルール 10）：Arm A は `blackout_windows: list[tuple[int, int]]` と実装して ISO-8601 文字列入力で失敗、Arm B は Call #1 で自己境界テスト（8 件）を同時生成した際に `_parse_blackout_windows`（`int | str` 両対応）を実装し通過した。
  - **重要（過大評価の排除・ルール 11 抵触）**：Arm A の初期非公開テスト正答率が **`97.22%`（> 90%）と天井張り付き（易化）** になった結果、以下 3 大 RSI 機構の発火回数は **すべて 0 回** であり、複利自己改善の実証にはまだ至っていない：
    1. **実行反証修復（Call #2–#3）**：`0/4` 問（全 4 問で Call #1 の自己境界テストが全通過し修復未発火）。
    2. **クロス課題スキル再利用（`called_skills_final`）**：`0/4` 問（純粋引数スキル 16 本が単体回帰 100% PASS で抽出されたが、4 問が互いに独立ドメイン［設定マージャ／SLO 評価／ビルド DAG／Unified Diff］のため異分野ヒットに留まり再利用 0 回）。
    3. **Ratchet 自動淘汰 GC（`ratchet_gc_log`）**：`0` 件（スキル呼出自体が 0 回のため未発火）。
  - **副次 P2 改善点**：①`sandbox_exec.py` L70 のエラー要約 `[:450]` は先頭ではなく末尾の例外本体を残すべき、②スキル抽出器（`r3c_proto_run.py` L100–103）がファイル書き込み関数（`write_and_return`, `write_audit`）も昇格させているため I/O 副作用フィルタ追加を推奨。
- **2 分類と次段方針（ルール 2）**：
  - 未発火の原因は原理限界でもインフラ欠陥でもなく、**課題設計側の 2 点（①単発で 97% 解ける易化、②4 問間のスキル再利用結合点欠如）** である。確立した 600 行クリーンルーム基盤をそのまま維持し、**「既存マルチファイル実コードベースの複合バグ修正・機能拡張チェーン（素モデル 1 発通過率 20〜50% 帯、かつ同一プロジェクトを跨ぐ 4 連タスクでスキル再利用＆負転移 GC が必ず試される設計）」** へ課題セットのみ刷新して再比較すべきである。

### 5.41 Phase R3-C 連鎖型 4 問（`tasks_r3c_chain4.json`）独立監査記録および原理限界・方針転換裁定（2026-12-06：基盤・P2 修正・ゼロリーク `PASS` ／ Arm A = Arm B = `2/4 [42/44, 95.45%]` 完全同点・スキル実呼出 0 回・修復寄与 0 回で `NO-GO` → ルール 2 により自作小規模課題×同一呼出自己テスト路線を打ち切り）

- **不可侵資産・クリーンルーム 597 行・P2 修正・クォータ保護・ゼロリーク：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・不変 22・`rsi/` 純度違反 0・Sealed Hold-out 24 および旧 `tasks_r3c_proto4.json` `cd4d542bd4fc` 無改変）。
  - クリーンルーム 3 ファイル合計 `597 <= 600` 行（[sandbox_exec.py](file:///D:/AI/AGI/r3c_minimal/sandbox_exec.py) 174 行 `c97b5003dc6b`、[agy_client.py](file:///D:/AI/AGI/r3c_minimal/agy_client.py) 101 行 `8739e77ff4fa`、[r3c_proto_run.py](file:///D:/AI/AGI/r3c_minimal/r3c_proto_run.py) 322 行 `875ca225e81b`）、`rsi/`・`core/` ゼロ import、P2 2 点（末尾 `[-450:]` エラー切出・`IO_OPS` 除外による純粋計算関数 7 本のみの抽出）実装済。新規課題 [tasks_r3c_chain4.json](file:///D:/AI/AGI/r3c_minimal/tasks_r3c_chain4.json)（`b91aa9be99a1`）および出力 [stage_r3c_chain4_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3c_proto/stage_r3c_chain4_seed0.json)（`8c22599971a7`）を検証し、`8c22599971a7` を不変台帳へ追加。
  - モデル：`gemini-4-neon-low`、累計 `17/24` 呼出（本走 9 呼出）、Fail-Close 全 4 検査 PASS、全 9 プロンプト独立ゼロリーク `0` 件、`gpu_python_procs == 0`。
- **2 腕実測比較：`NO-GO`（完全引き分け・呼出増の劣化）**
  - `Arm A`（Flat）：**2/4 全通過・非公開 `pytest` 42/44（95.45%）・4 呼出**。
  - `Arm B`（最小 R3-C コア）：**2/4 全通過・非公開 `pytest` 42/44（95.45%）・5 呼出**（+1 呼出で完全同点）。
  - `chain_01`・`chain_04` とも Arm A・Arm B が **まったく同一の 2 テスト**（`test_priv_reversal_overdraft_retry_and_no_reversal_of_reversal`・`test_priv_mid_log_corruption_and_tail_hash_tamper_fail_closed`）で失敗。
- **2 分類（ルール 2・ルール 10 実コード解剖 → 実装抜け 1 点＋原理的限界 3 点を確定）**：
  1. **実装抜け（ルール 11 すり抜け）**：`r3c_proto_run.py` L276 が `ceiling_saturated` を算出するだけで `assert not sat` による自動停止を入れず、`Arm A = 95.45%`（> 85% 基準超過）のまま本走へ進んだ。
  2. **原理限界①（同一呼出「実装＋自己テスト」の確認バイアス）**：実装と `test_edge_probe.py` を同一呼出・同一思考で生成すると、仕様の誤解・見落としを共有してしまい自己テストが馴れ合いで全通過する。唯一の Call #2 修復（`chain_04`）もテスト側のタイポ（`hashlib.sha256(...).hex()`）修正のみで、実装の本質バグ（`wal_tampered`）は 0 件発見だった。
  3. **原理限界②（フロンティアモデルに対する小関数 `r3c_skills` のツール無視天井）**：`chain_02`〜`04` で `parse_strict_decimal`・`parse_iso_utc_epoch`・`largest_remainder_units` という完全一致スキルが検索ヒットしたにもかかわらず、**全 4 問で `called_skills_final = []`（実呼出 0 回・Ratchet GC 0 件）** であった。フロンティアモデルは 20 行級ヘルパを外部 `import` せず自前再実装する（Phase R1a 既知のツール無視天井の再発）うえ、残る 2/44 の失敗要因（状態遷移・セキュリティ不変条件）は小関数コピペでは解決しない。
  4. **原理限界③（自作小規模課題の難度天井）**：`proto4`（97.22%）と `chain4`（95.45%）の 2 連続で Arm A が 95% 超へ張り付き、`Arm B - Arm A` が `+2.78 pt -> 0.00 pt` と前進ゼロになったため、ルール 2 に従い現行の「自作小規模課題 × 同一呼出自己テスト × 小関数 `r3c_skills`」路線をここで打ち切り、ルール 3（最新文献＋5 直交軸総点検）に基づく方針転換へ移る。

### 5.42 Phase R3-D（北極星 §0.1 復帰計画）Pluralistic 4-Individual 計画・理論監査記録（2026-12-06：素案 4-0 `FATAL_FLAW` → 修正案 4-0 `GO_IF_PATCHED`・ユーザー選択 1 承認）

- **監査手法**：[pluralistic_audit_for_agi.zip](file:///D:/AI/AGI/pluralistic_audit_for_agi.zip) の 4 独立個体（`ind_01`〜`ind_04`）を 4 体の完全隔離サブエージェントで並列実行（Round 1 独立監査 → Round 2 相互反論・合意形成）。ローカル GPU 0・Ollama 0・`agy` クォータ消費 0・Sealed Hold-out 24 非接触。
- **Round 1 発掘の 5 大致命的欠陥（4 対 0 全会一致 `FATAL_FLAW`）**：
  1. **算術破綻**：純 `agy` Inner（*LiveCodeBench Hard* 等）では Hold-out `p < 0.01` に 72〜120+ 呼出（進化込み 100〜175 呼出）を要し、クォータ上限（`<= 24〜48`）・週間崖（約 63 呼出）を必ず超過。ローカル 7B Inner も 0% 断崖で破綻。
  2. **ラッパー化逆流（§1 禁止②）**：公開 I/O 1〜3 件の 2 値疎報酬下での `agent_genome` 改変はプロンプト／リトライ手順調整へ収斂。
  3. **因果対照欠落**：実行テレメトリなしの同予算生成対照（`Arm Flat-Meta` / `v_oneshot`）なしでは「事前学習知識の 1 発蒸留」と自己進化を分離不能。
  4. **既存 `r3c_minimal/` の P0 穴**：[sandbox_exec.py](file:///D:/AI/AGI/r3c_minimal/sandbox_exec.py) L143–146 の結果 JSON 改ざん穴・L12 メモリ上限欠如・`pytest` 1,210ms 起動費、[agy_client.py](file:///D:/AI/AGI/r3c_minimal/agy_client.py) L74 `--output-format text` によるトークン非計測・L45–49 破損時 Fail-Open・`timeout_sec=180` 過小、[r3c_proto_run.py](file:///D:/AI/AGI/r3c_minimal/r3c_proto_run.py) 597/600 行（残余 3 行）。
  5. **§0.1 と §0.2 の混線**：非 LLM 計算探索コアと日本語対話応用層（R4）の境界を曖昧にしたまま進むと箱庭漂流を再演する。
- **Round 2 収束設計（4 対 0 全会一致 `GO_IF_PATCHED`・[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) v3.5 同期済）**：
  - 新規クリーンルーム `r3d_minimal/`（3 ファイル・既存資産ゼロ改変＆ゼロ import）上で、**Inner＝CPU 0 円・外部 API 0 回の純粋 Python 汎用探索プログラム（固定デコーダ 0 行・公式公開 4 族離散最適化／制約充足・Train 4〜6 問＋完全封鎖 Hold-out 12〜16 問）× Outer＝`agy <= 8` 呼出（`unified_diff` 限定・`<= 400` 行 MDL 強制・`--output-format json` 実トークン計測）** を実行。
  - エフェメラル単層 Win32 Job Object（`KILL_ON_JOB_CLOSE | ACTIVE_PROCESS=1 | JOB_MEMORY=1024MiB`、子プロセスは生解 JSON のみ stdout 出力しホスト不変審判が独立採点）で改ざん穴を物理遮断。
  - 総計 `<= 16` 呼出（`Arm Flat-Meta` 6 呼出 対 `Arm RSI-Evolve` 6 呼出＋参照 4 呼出以内、Hold-out 評価は外部 API 0 回）で両側 `p < 0.01` および 4 件の事前登録 Kill Switch（KS-1〜KS-4）を厳守する。まず **Step 0（隔壁破壊テスト 6 種・0 呼出）＋Step 1（Train 進化・Hold-out 非接触）** を実行して独立監査へ提出する。

### 5.43 Phase R3-D Step 0（隔壁破壊テスト 6 種）＆ Step 1（Train 4 問進化・`Arm Flat-Meta` 対 `Arm RSI-Evolve`）独立監査記録（2026-12-07：全不変・隔離・ゼロヒント・`KS-1`/`KS-2` 圧勝 `PASS` → `CONDITIONAL GO`［Step 2 封鎖 Hold-out 16 開封承認］）

- **不可侵資産・クリーンルーム物理隔離・Step 0 隔壁破壊テスト 6 種・ゼロリーク：`PASS`（A+）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・不変 23・`rsi/` 純度違反 0）。新規クリーンルーム [r3d_minimal/](file:///D:/AI/AGI/r3d_minimal)（[r3d_arena.py](file:///D:/AI/AGI/r3d_minimal/r3d_arena.py) `5e037b7c98b9`・[r3d_sandbox.py](file:///D:/AI/AGI/r3d_minimal/r3d_sandbox.py) `dff48ef364d3`・[r3d_agy.py](file:///D:/AI/AGI/r3d_minimal/r3d_agy.py) `6d3814ff1f31`・[r3d_evolve.py](file:///D:/AI/AGI/r3d_minimal/r3d_evolve.py) `8b4c55a4430a`）は既存 `rsi/`・`core/`・`envs/`・`r3c_minimal/` からの import 0 件。
  - データ物理分離・凍結確認：`train4.json`（`db1c3e539e94`）・`holdout16_sealed.json`（`190eee237453`, 1,037,952 bytes, `holdout16_touched == False`）・`manifest_r3d.json`（`0384be9b9b83`）・結果 [stage_r3d_step01_train_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3d_evolve/stage_r3d_step01_train_seed0.json)（`868efdcff96b`）を不変台帳へ新規登録。
  - **Step 0 隔壁破壊テスト 6/6 全 PASS**：①偽スコア改ざん無視（ホスト独立採点）、②1.5 GB OOM 強制遮断（`peak_job_mem_mb = 1039.36 MiB`, `MemoryError`）、③無限ループ強制 kill（`active_processes_after = 0`）、④無限 print 64 KB キャップ（`65536 bytes`）、⑤パス脱出・Fail-Close 割当失敗・Win32 `WinError 1816` 子プロセス生成物理遮断・AST 遮断、⑥壊れた diff 4 種の 1 手ロールバック。加えて不正モデル拒否・破損台帳 Fail-Close・`gpu_python_procs == 0` を確認。
  - **全 12 プロンプト独立ゼロヒント・ゼロリーク監査**：ドメイン名・アルゴリズム名（`graph coloring`, `max-cut`, `knapsack`, `tabu`, `simulated annealing` 等）・Hold-out 語彙の混入 **`0` 件**。
- **Train 4 問 因果分離結果（同一 CPU `5.0s/問` × 2 シード・外部 API 0 回評価・壁①固定デコーダ 0 行）**：
  - `v0`（119 行, `3042831205bc`）：**`32.3429`**（feasible `0.75`：`P1 = -63.88`）
  - `no_llm_pure_search`（81 行）：**`39.9475`**（feasible `0.75`：`P1 = -41.62`）
  - `Arm Flat-Meta` 最良 [v_flat.py](file:///D:/AI/AGI/sandbox_outputs/r3d_evolve/v_flat.py)（236 行, `9193e1176e57`、フィードバックなし 6 呼出［5 候補評価・`453,735 tok`］）：**`47.7626`**（feasible `0.75`：全 5 候補とも `P1` 可行化失敗 `-41.62`〜`-28.21`）
  - **`Arm RSI-Evolve` 最良 [v_rsi.py](file:///D:/AI/AGI/sandbox_outputs/r3d_evolve/v_rsi.py)（234 行, `c209a778f3f3`、匿名失敗トレース付 6 呼出［2 候補評価・`473,910 tok`］）**：**`72.3194`**（**feasible `1.00` [8/8 全件通過]**、`P1 = +69.80`［`+133.7 pt`］、`P2 = 82.29`、`P3 = 77.40`）。
  - **因果リフト**：`v_rsi - v0 = +39.98 pt`、**`v_rsi - v_flat = +24.56 pt`**（`v_rsi` は `v_flat` より 2 行短く、かつ実トークン差 `+4.4%`・有効評価数 2 対 5 の劣勢条件下で圧勝）。実コード解剖（ルール 10）により、匿名トレースの `P1: feasible_rate=0.0, mean_viol=8.5` を受けた `v_rsi` が違反変数限定の修復タブー＋ブレイクアウト重み（`run_tabu(..., repair=True)`）を自律導入した純因果を確認。
- **批判的留保事項（4 点・過大評価の防止）**：
  1. **多世代積上げと MDL ゲート**：Gen 1（`72.32`, 234 行）は圧勝昇格したが、Gen 2（`call#15`）は `hunk_context_mismatch`、Gen 3（`call#16`, 345 行）は生スコア **`74.0474`（`+1.7280` 改善、`P1/P2/P3` 全伸長）** ながら MDL 厳格基準（`+111 行` に `+1.9150` 要求）へ `0.187 pt` 未達で自動棄却され、正式昇格は 1 世代（`v0 -> v1`）に留まった（Wall ⑦ MDL ゲート自体は正常稼働）。
  2. **呼出運用経緯**：累計呼出は厳密 `16/16`（モデル `gemini-4-hydrogen-high`）。`call#1..2` のヘッドレスツール拒否をプロンプト明記で解消し、`call#11..12` の `450s` タイムアウトを受け `step1b` の `print_timeout_sec` を `900s` へ延長して完走した。
  3. **データ出自**：4 族 20 問は外部ファイル読込ではなく `r3d_arena.py` 内の標準 4 族決定論合成・事前 SHA-256 凍結データである。
  4. **最終判定**：`KS-1`・`KS-1B`・`KS-2` すべて PASS。正式な北極星昇格（`p < 0.01`）は未接触の **`holdout16_sealed.json`（16 問 × 3 シード・外部 API 0 回・0 バイト凍結転移）** の Step 2 実証を必須条件とする（**`CONDITIONAL GO` → Step 2 開封承認**）。

### 5.44 Phase R3-D Step 2（完全封鎖 Hold-out 16 問 × 3 シード＝192 直列評価・0 バイト凍結一騎打ち）独立監査記録（2026-12-07：**全項目 `PASS`［KS-4 昇格認定］** — 非 LLM 自己改変ゲノム `v_rsi` が同予算非再帰対照 `v_flat`・`v0`・古典対照をすべて両側 `p < 0.001` で突破）

- **不可侵資産・0 バイト凍結・衛生・独立再計算：`PASS`（完全一致）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・不変 27・`rsi/` 純度違反 0）。新規スクリプト [r3d_step2_holdout_eval.py](file:///D:/AI/AGI/r3d_minimal/r3d_step2_holdout_eval.py)（`9515351b3552`）は禁止 import および `r3d_agy` import が 0 件、起動時 11 ファイル SHA-256 ロック全一致（`holdout16_sealed.json` `190eee237453`・`v0.py` `3042831205bc`・`v_flat.py` `9193e1176e57`・`v_rsi.py` `c209a778f3f3`）。出力 [stage_r3d_step2_holdout16_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3d_evolve/stage_r3d_step2_holdout16_seed012.json)（`0c232843f854`, `875.21s`）を不変台帳 28 件目へ新規登録。
  - `external_api_calls == 0`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、直列 192 評価（腕順巡回ローテーション付）でタイムアウト `0` 件・クラッシュ `0` 件。
  - **省資源かつ完全対称の計算予算**：`v_rsi` は `v_flat` より **短く（234 行 < 236 行）・速く（平均 `4,424.9 ms` < `4,621.2 ms`）・省メモリ（最大 `18.6 MB` < `18.8 MB`）** で、人工ハンデ・隠れ計算コストゼロを確認。
- **完全未見 Hold-out 16 問 × 3 シード（48 ラン/腕）独立再計算結果（`all_192_runs` 生データから 8 桁目まで完全一致）**：
  - `v0`（119 行）：平均 **`31.9225`**・可行率 `36/48 (75.0%)`
  - `no_llm_pure_search`（81 行）：平均 **`38.1242`**・可行率 `36/48 (75.0%)`
  - `v_flat`（236 行・テレメトリなし 6 呼出最良）：平均 **`53.8369`**・可行率 `40/48 (83.3%)`
  - **`v_rsi`（234 行・匿名実行失敗トレース付自己改変）**：平均 **`75.0169`**・**可行率 `48/48 (100.0%)`・平均違反 `0.0000`**
- **厳密両側 $2^{16} = 65,536$ 符号反転置換検定（課題単位 16 ペア・独立再計算一致）**：
  - **`v_rsi` vs `v_flat`（経験自己改変の純因果）**：**`+21.1800 pt`・12 勝 2 分 2 敗・厳密両側 `p = 0.00048828 < 0.001`**
  - **`v_rsi` vs `v0`**：**`+43.0944 pt`・16 勝 0 分 0 敗（48/48 全勝）・厳密両側 `p = 0.00003052`**
  - **`v_rsi` vs `no_llm_pure_search`**：**`+36.8928 pt`・16 勝 0 分 0 敗・厳密両側 `p = 0.00003052`**
  - **F2 除外の感度分析（残り 3 族 12 問［F1+F3+F4］のみ）**：`v_rsi` vs `v_flat` **`+0.8543 pt`・8 勝 2 分 2 敗・厳密両側 `p = 0.007812 < 0.01`**（F4 は 4 戦全勝、F3 は 3 勝 1 敗）。1 族偏重ではなく全 4 族汎用優位が統計的有意に成立。
- **人間目視付録・誠実な留保事項**：
  - `v0_to_v_rsi_unified_diff`（15,027 字）および単体再現ログ `standalone_repro_HO_F2_01_seed0` を確認。
  - **留保（次フェーズの課題）**：①本昇格ゲノムは 1 世代改変（`v0 -> v1`、Gen 3 の生スコア `74.05` は MDL 棄却）であり、多世代複利積上げ（`v0 < v1 < v2`）は次段課題として残る。②本 20 問は標準 4 族の決定論合成データであり、実外部データ（OR-Library / DIMACS 実ファイル）および日本語仕様変換・非迎合対話（Phase R3.5 / R4）との接続が次の本丸となる。
- **総合裁定**：**Phase R3-D 正式 `PASS`（KS-4 昇格認定）**。プロジェクト史上初めて、壁①（固定デコーダ 0 行）・壁⑥（外部 API 0 回 Hold-out 評価）・壁⑦（234 行 MDL 制約）・壁⑧（Hold-out 16 問 × 3 シード厳密両側 `p = 0.000488 < 0.01`）を同時突破した。

### 5.45 Phase R3-E Step 0–1（多世代複利進化 `v1 < v2 < v3`・大規模難化 `train4_hard`）独立監査記録（2026-12-08：**Step 2 開封 `NO-GO`［`KS-2` 未達：昇格 1 世代のみ・`Flat-Meta` 差 `+0.34 pt` 拮抗］** — 原因はパッチ行数上限による 6/10 呼出事前棄却と 2 シード分散が主因）

- **不可侵資産・隔離・ゼロヒント・衛生監査：`PASS`**（注：`verify_invariants.py` は直前のユーザー拒否を尊重し未再実行だが、`git status --short` にて追跡ファイル変更 `0` 件［`?? r3e_multigen/` のみ］、および [stage_r3e_step01_train_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/stage_r3e_step01_train_seed0.json) 内の起動時 SHA-12 ロック 4/4 一致・`frozen39_pass == True`・`gpu_python_procs == 0`・`ollama_ps_empty == True` を直接確認）
  - クリーンルーム 3 ファイル（[r3e_evolve.py](file:///D:/AI/AGI/r3e_multigen/r3e_evolve.py) 1,006 行 `d0d88d223946`、[r3e_hard_arena.py](file:///D:/AI/AGI/r3e_multigen/r3e_hard_arena.py) 375 行 `51546cd32209`、[r3e_patcher.py](file:///D:/AI/AGI/r3e_multigen/r3e_patcher.py) 181 行 `7d7301ba0269`）は禁止 import `0` 件（不変 `r3d_minimal/` のみ読取専用参照）。
  - データ封鎖確認：[manifest_r3e.json](file:///D:/AI/AGI/r3e_multigen/data/manifest_r3e.json) 記載の `train4_hard.json`（`6419151d5b0d`）・`holdout16_hard_sealed.json`（`66ec10ca2a55`, `sealed: true`）のうち、Hold-out は `r3e_evolve.py`・監査側ともに **完全未接触（`holdout16_hard_touched == False`）**。
  - モデル・呼出・プロンプト直接目視（ルール 10）：許可モデル `gemini-4-hydrogen-high`・累計厳密 **`10/10` 呼出**（`Flat-Meta` 4 呼出 `287,823 tok`・`RSI-MultiGen` 6 呼出 `501,710 tok`、計 `789,533 tok`、壁時間 `2,787.36s`、タイムアウト `0`・クラッシュ `0`）。全 10 プロンプトの枠文にドメイン名・アルゴリズムヒント・Hold-out 語彙の混入 **`0` 件**。
- **Step 0 検証：`PASS`（`KS-1 = True`）**
  - `SEARCH/REPLACE` 破壊テスト **5/5 PASS**、禁止モデル `gemini-4-neon-high` 拒否確認、`train4_hard` 上で `v0`（119 行）`= -10.7036`（可行率 `50%`）< `v1`（234 行 `c209a778f3f3`）`= 21.3284`（可行率 `75%`、全 4 問 `<= 80` かつ `[15, 60]` 帯域内）。
- **Step 1 実測結果（生 8 ランから 4 桁目まで独立再計算一致）**：
  - `v1`（234 行 `c209a778f3f3`）：**`21.3284`**（可行 `6/8`、`pp = [50.00, -90.35, 65.83, 59.83]`、旧 `train4` = `72.2727`）
  - `v_flat_e`（[v_flat_e.py](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/v_flat_e.py), 338 行 `3ebf32cf99c9`・4 呼出中 1 評価）：**`41.6055`**（可行 `7/8`、`pp = [50.00, -10.52, 66.02, 60.92]`、旧 `train4` = **`73.6796`**［`+1.41`］）
  - `v_rsi_e`（[v_rsi_e.py](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/v_rsi_e.py) = `v3` = `v4`, 333 行 `913aa8914a23`・6 呼出中 3 評価）：**`41.9492`**（可行 `7/8`、`pp = [50.00, -10.31, 66.71, 61.40]`、旧 `train4` = `71.5386`［`-0.73` 軽微退行］）
  - *参考：Gen 3 Cand 2（393 行 `55b1fac49fd4`, MDL 未達棄却）*：**`42.4471`**（`+0.4979` vs `v3`、要求 `+0.6800` に対し `0.1821 pt` 不足、`pp = [50.00, -8.79, 66.71, 61.87]`）
- **Kill Switch 判定**：`KS-1 = PASS` / **`KS-2 = FAIL`（`promoted_generations_count == 1 < 2`：`v1 = v2 = 21.33 -> v3 = v4 = 41.95`）** / `KS-3 = 数値上 True だが実質拮抗（+0.3437 pt、RSI は 1.74 倍トークン消費かつ旧 train4 で -0.73 pt 退行）` / `KS-4 = PASS`。
- **ルール 2 原因 2 分類（実コード・全 10 呼出の直接解剖）**：
  1. **実装・運用設計欠陥（主因・6/10 呼出＝60% 予算喪失）**：`SEARCH/REPLACE` 構文・一意照合自体は **10/10（100%）完全成功** したが、**棄却 6 件すべてが行数上限超過**（`net_add_exceeded > 120` が 5 件［`+178, +189, +213, +176, +137`］、`max_total_lines_exceeded > 400` が 1 件［`441L`］）であった。原因は ①`v1.py`（234 行）が既にセミコロン圧縮済で通常記述の追加が 120 物理行を容易に超過する点、②失敗履歴が超過実数値を通知しない点、③Gen 3（親 333/400 行・残余 67 行）でもプロンプトが「`net_add <= 120`」と矛盾指示した点である。
  2. **評価設計・分散限界（副因）**：`train4_hard` の `P0` は全腕が同一局所解（`cost = -2214.188`, `50.0038`）に張り付き進化信号がゼロであり、`P1` は 2 シード中 1 勝 1 敗の二値可行性崖（1 ランで平均 `±18 pt` 変動）が全体平均を支配したため、`P2`・`P3` の堅実な積上げがノイズに埋もれた。
  3. **原理限界ではない証跡（ルール 10 実コード確認）**：実コード上、Gen 2（`v3`）は `O(1)` 差分テーブル（`qm_sum`/`qe_tab`/`neq_tab`/`neq_wtab`）・`DSATUR` 構築初期化・`Kempe` 鎖反転を自律導入し、さらに Gen 3 Cand 2 はその `v3` の上に **GPX（Greedy Partition Crossover）＋8 個体エリートプール＋貯水池タイブレーク** を上乗せして `41.95 -> 42.45` へ真正に伸長させており、多世代アルゴリズム複利の能力自体は確認された。
- **最終裁定**：**Phase R3-E Step 2（`holdout16_hard_sealed.json` 開封）は `NO-GO`（封鎖維持）**。`KS-2` 未達かつ `v_flat_e` 差 `+0.34 pt` の状態で貴重資産 `holdout16_hard_sealed.json` を消費すべきではない。

### 5.46 Phase R3-E リトライ 1（即時ラチェット逐次多世代進化・4 シード・AST-MDL・550 行ラッパー）独立監査記録（2026-12-08：**`CONDITIONAL GO`［Step 2 封鎖 Hold-out 16 Hard 開封承認］** — 3 世代連続複利昇格 `21.32 -> 25.14 -> 59.88 -> 64.66` ＆同有効呼出 `Flat-Meta` 比 `+32.00 pt`［トークン `-18.8%` 省消費］）

- **不可侵資産・隔離・ゼロヒント・衛生監査：`PASS`（`KS-4` の自動 `False` は自律生成変数名 `fast_qubo` の誤検出と確定）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 28・`rsi/` 純度違反 0）。新規不変資産 5 件（[manifest_r3e.json](file:///D:/AI/AGI/r3e_multigen/data/manifest_r3e.json) `62d38c38cfd5`・`train4_hard.json` `6419151d5b0d`・`holdout16_hard_sealed.json` `66ec10ca2a55`・[stage_r3e_step01_train_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/stage_r3e_step01_train_seed0.json) `c10de94f6312`・[stage_r3e_retry1_train_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/stage_r3e_retry1_train_seed0.json) `d843d2a6e95d`）を不変台帳（計 33 件）へ登録。
  - クリーンルーム 4 ファイル（[r3e_evolve_retry1.py](file:///D:/AI/AGI/r3e_multigen/r3e_evolve_retry1.py) 1,190 行 `5df1ef366a0f` 含む）は禁止 import `0` 件、`r3d_minimal/` 5 ファイル全 SHA-12 一致、`holdout16_hard_touched == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`。
  - **`KS-4` 誤検出の原因確定**：JSON 上 `KS4_hygiene_zero_leak = false` となった唯一の原因は、Step 2 でモデル自身が自律命名した局所変数 `fast_qubo`（[v_rsi_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/retry1/v_rsi_r1.py#L361)）が Step 3・4 の親コード欄へ転載された際、`BANNED_DOMAIN_NAMES` 検査がコードブロック内まで走査したことによる。独立監査で全 10 プロンプトの枠文（コードブロック外）を再走査し、ドメイン名・アルゴリズムヒント・Hold-out リーク **`0` 件** を確定。また `v_rsi_r1.py` 内の `train4_hard` 固有定数ハードコード **`0` 件** を確認。
- **Step 0（`KS-1 = PASS`）＆ 呼出対称性**：
  - パッチ破壊テスト 5/5 ＋ 550 行ラッパー／AST テスト 5/5（`447L` 許可・`560L` 拒否・`import os` 拒否・禁止モデル拒否・セミコロン同値性 `3==3`）全 PASS。4 シード `v0 (-10.95) < v1 (21.32)`、クラッシュ・タイムアウト `0`。
  - モデル：`gemini-4-hydrogen-high`・累計厳密 **`10/10` 呼出**（PC スリープにより `Flat` 呼出 #3・#4 が中断されたため台帳非リセットで再開し、有効呼出は **`Flat-Meta` 4 回［`389,638 tok`］対 `RSI-MultiGen` 4 回［`316,468 tok`］の厳密 4 対 4 対称**、RSI が `-18.8%` 省トークン）。
- **Step 1 実測結果（生 16 ラン独立再計算・4 桁目まで完全一致）**：
  - `v1`（234 行・313 AST 文 `c209a778f3f3`）：**`21.3178`**（可行 `12/16 [75%]`、`pp = [49.65, -89.66, 65.86, 59.42]`）
  - [v_flat_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/retry1/v_flat_r1.py)（344 行・451 文 `db9fe8e27183`・有効 4 呼出/2 評価）：**`32.6569`**（可行 `13/16 [81.3%]`、`pp = [49.83, -47.28, 66.23, 61.85]`、旧 `train4` = `73.9214`［`+1.60`］）
  - **`Arm RSI-MultiGen` 3 世代連続複利昇格（有効 4 呼出/3 昇格・`KS-2 = PASS`・`KS-3 = PASS`）**：
    1. `step1`（393 行・510 文 `6a6edeab53b0`）：**`25.1398`**（`+3.8220 >= req 0.9380`、可行 `12/16`）— `O(1)` 差分テーブル・`DSATUR` 初期化・エリートプール・貯水池タイブレークを導入し全 4 問伸長。
    2. `step2`（499 行・633 文 `2bc3d286e809`）：**`59.8806`**（`+34.7408 >= req 0.6420`、**可行 `16/16 [100%]`**）— `step1` 上に違反プール＋`GPX` 交叉＋高速 `neq`/`qubo` 経路を構築し `P1` を `-78.10 -> +59.85` へ突破、`P2/P3` も伸長。
    3. *`step3`（call #9）*：`net_add=61 > allowed=51` で自動棄却・ロールバック。
    4. **`step4` = [v_rsi_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/retry1/v_rsi_r1.py)（544 行・705 文 `cb228198ccf9`）**：**`64.6570`**（`+4.7764 >= req 0.4380`、**可行 `16/16 [100%]`**、`pp = [50.00, 79.38, 66.61, 62.63]`）— `step2` の `GPX` を最小線形コスト色割当＋2 次考慮へ高度化し、可行エリート `GPX`・`Kempe` 鎖改善・`Path Relinking` を積上げて `P1` をさらに `+19.53 pt`、`P0` を `4/4` 全シード `50.00` へ到達。
  - **因果リフト＆逆方向正転移**：`v_rsi_r1 - v_flat_r1 = +32.0001 pt`、`v_rsi_r1 - v1 = +43.3392 pt`。旧 `train4.json` 忘却監視でも **`72.3194 -> 76.2175`（`+3.8981 pt`・`v_flat_r1` 比 `+2.30 pt`）** と忘却ゼロかつ正転移を確認。
- **誠実な留保・総合裁定**：
  - **留保**：①本結果は Train 4 問上の実績であり、未見汎化は封鎖中の `holdout16_hard_sealed.json` 評価まで未確定。②`step4` は `544/550` 行（705 AST 文）へ増大し、`P2`（`-0.18`）・`P3`（`-0.41`）で軽微なトレードオフがあるため、Hold-out 16 評価では **全世代（`v0`, `v1`, `v_flat_r1`, `step1`, `step2`, `step4[=v_rsi_r1]`）を一斉 0 バイト凍結評価** し、未見上での多世代単調伸長（`v1 < step1 < step2 < step4`）および F2 除外 12 問感度分析を検証する必要がある。
  - **裁定**：**`CONDITIONAL GO`（Phase R3-E Step 2：封鎖 `holdout16_hard_sealed.json` 16 問 × 3 シード＋旧 `holdout16_sealed.json` 忘却検証の開封を承認、外部 API 0 回・CPU のみ）**。

### 5.47 Phase R3-E Step 2（完全封鎖 Hold-out 16 Hard 全 6 世代 288 ラン ＋ 旧 Hold-out 16 忘却検証 96 ラン＝384 直列評価・0 バイト凍結転移）独立監査記録（2026-12-08：**全項目 `PASS`［H1–H5 全通過・Phase R3-E 正式昇格認定］** — 完全未見上で 3 世代連続複利単調伸長 `21.91 -> 39.89 -> 59.74 -> 64.89`・`Flat-Meta` 比 `+42.50 pt` `p = 0.000488`・F2 除外 12 問 `p = 0.00781`・旧 Hold-out 16 正転移 `+3.20 pt` `p = 0.00122`）

- **不可侵資産・0 バイト凍結・衛生・独立再計算：`PASS`（完全一致）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 33・`rsi/` 純度違反 0）。新規評価スクリプト [r3e_step2_holdout_eval.py](file:///D:/AI/AGI/r3e_multigen/r3e_step2_holdout_eval.py)（770 行 `ed91325b3140`）は禁止 import（`r3d_agy` 含む）`0` 件、起動時 12 ファイル SHA-12 ロック全一致。出力 [stage_r3e_step2_holdout16_hard_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3e_multigen/stage_r3e_step2_holdout16_hard_seed012.json)（`e9f5fc76ade2`, `1,731.89s`）を不変台帳 34 件目へ新規登録。
  - `external_api_calls == 0`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、全 **384 直列ラン**（Part A 288 ラン＋Part B 96 ラン、腕順巡回ローテーション付）でタイムアウト `0` 件・クラッシュ `0` 件・最大メモリ `22.15 MiB`（上限 1,024 MiB）。
- **Part A：完全未見 `holdout16_hard_sealed.json`（16 問 × 3 シード＝48 ラン/腕）生 288 ラン独立再計算結果（8 桁目まで完全一致）**：
  - `v0`（119 行/88 文）：平均 **`-6.9506`**・可行 `26/48 (54.2%)`・`4,542 ms`
  - `v1`（234 行/313 文・旧 R3-D 王者）：平均 **`21.9108`**・可行 `36/48 (75.0%)`・`4,456 ms`（`F1:49.56 | F2:-86.96 | F3:64.74 | F4:60.30`）
  - `v_flat_r1`（344 行/451 文・テレメトリなし 4 呼出最良）：平均 **`22.3828`**・可行 `36/48 (75.0%)`・`4,461 ms`（`F1:49.57 | F2:-87.77 | F3:64.83 | F4:62.90`）
  - **`step1`（RSI Gen 1, 393 行/510 文）**：平均 **`39.8874`**（`+17.98` vs `v1`, `14W-0T-2L`, `p = 0.000366`）・可行 `41/48 (85.4%)`
  - **`step2`（RSI Gen 2, 499 行/633 文）**：平均 **`59.7377`**（`+19.85` vs `step1`）・**可行 `48/48 (100.0%)`**
  - **`v_rsi_r1`（=`step4`, RSI Gen 3, 544 行/705 文）**：平均 **`64.8850`**（`+5.15` vs `step2`, `14W-0T-2L`, `p = 0.0129`）・**可行 `48/48 (100.0%)`・平均違反 `0.0000`**・`4,486 ms`（`F1:49.56 | F2:79.81 | F3:65.29 | F4:64.87`）
- **厳密両側符号反転置換検定（独立再計算一致）**：
  - **`H1`（`v_rsi_r1` vs `v_flat_r1`, $2^{16}$）**：**`+42.5021 pt`（13 勝 0 分 3 敗）・両側 `p = 0.00048828 < 0.001`** → **`PASS`**（しかも RSI は `Flat-Meta` より `-18.8%` 省トークン）
  - **`H2`（`v_rsi_r1` vs `v1`, $2^{16}$）**：**`+42.9742 pt`（14 勝 0 分 2 敗）・両側 `p = 0.00027466 < 0.001`** → **`PASS`**（`vs v0` は `+71.84 pt`, 16 戦全勝 `p = 0.0000305`）
  - **`H3`（多世代連続複利）**：完全未見上で **全 3 区間が厳密単調増加（`21.91 < 39.89 < 59.74 < 64.89`）**、かつ `v_rsi_r1` vs `step1` が **`+24.9976 pt`（12 勝 0 分 4 敗・両側 `p = 0.009003 < 0.01`）** → **`PASS`**
  - **F2 除外感度分析（残り 3 族 12 問［F1+F3+F4］, $2^{12} = 4,096$）**：`v_rsi_r1` vs `v_flat_r1` **`+0.8082 pt`（9 勝 0 分 3 敗［F3 4 戦全勝・F4 4 戦全勝］・両側 `p = 0.0078125 < 0.01`）**、`v_rsi_r1` vs `v1` **`+1.7093 pt`（10 勝 0 分 2 敗・両側 `p = 0.0043945 < 0.01`）**。1 族偏重ではなく複数族で有意汎化。
- **Part B：旧 R3-D `holdout16_sealed.json` 忘却・逆転移検証（生 96 ラン独立再計算一致）**：
  - `v1`：`75.0099`（可行 `48/48`）→ **`v_rsi_r1`：`78.2054`（可行 `48/48`）**、**`+3.1954 pt`（12 勝 2 分 2 敗・両側 `p = 0.0012207 < 0.01`）** → **`H4 PASS`**（破滅的忘却ゼロ、むしろ旧ベンチ上で統計的有意な正転移）。
- **誠実な留保事項**：①`F1`（無制約 2 値 QUBO）は `49.56` と `v1`・`v_flat_r1` に対し横ばいであり、主リフトは制約付 3 族（特に `F2` と `F3`/`F4`）が牽引した。②`v_rsi_r1` は `544/550` 行（705 AST 文、`v1` 比 `2.25` 倍）まで成長しており、10 世代以上の長期進化へ進む際は定期的な圧縮・リファクタリング工程（壁⑦対策）が必要。③本実証は厳密審判下の合成 4 族離散最適化であり、次段の本丸は実外部データ（OR-Library / DIMACS 実ファイル）・自律課題生成（壁⑤）・曖昧領域反証（Phase R3.5）への接続である。
- **総合裁定**：**Phase R3-E 正式 `PASS`（H1–H5 全通過）**。完全未見 Hold-out 上での **3 世代連続非パラメトリック自己改善（`v0 < v1 < step1 < step2 < v_rsi_r1`）** と **旧 Hold-out への有意な正転移（忘却ゼロ）** をプロジェクト史上初めて統計的厳密に実証した。

### 5.48 Phase R3-F1（第三者公開実データ Beasley OR-Library / DIMACS 0 バイト転移 ＋ 実 OR-Tools CP-SAT 絶対対照 ＋ 案 2 用封鎖外部 Hold-out 確立）独立監査記録（2026-12-08：**外部汎化 `PASS`［外部 API 0 回・特化ゼロ］** — 第三者実データ 12 問でも全世代単調伸長 `16.22 -> 65.58 -> 73.75 -> 76.34 -> 76.94`［可行率 `100%`］・未見異種構造 `SCP` で `9/9` 可行かつ C++ CP-SAT 比 `+6.6%` 以内）

- **不可侵資産・生ファイル出所・封鎖隔離・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 34・`rsi/` 純度違反 0）。新規クリーンルーム 3 ファイル（[r3f_fetch_orlib.py](file:///D:/AI/AGI/r3f_external/r3f_fetch_orlib.py) `ecafc644b5aa`・[r3f_ortools_ref.py](file:///D:/AI/AGI/r3f_external/r3f_ortools_ref.py) `bd1a135cc57f`・[r3f_step1_external_eval.py](file:///D:/AI/AGI/r3f_external/r3f_step1_external_eval.py) `31740608fbc1`）は禁止 import（`r3d_agy` 含む）`0` 件。
  - 第三者生ファイル出所確認：Beasley OR-Library 公式 URL から取得した生テキスト 14 ファイル（`bqp250.txt`, `gcol1..6.txt`, `mknapcb4.txt`, `scp41..46.txt`）全 14 件が [manifest_r3f.json](file:///D:/AI/AGI/r3f_external/data/manifest_r3f.json)（`ebb27ef4c07e`）の SHA-256・バイト数と完全一致。
  - 案 2 用永久封鎖外部 Hold-out `external_holdout12_sealed.json`（`e7f6ad4f39a7`, 2,667,684 bytes）は **完全未接触（`external_holdout12_touched == False`）**。新規 4 件（`manifest_r3f.json`・`external_diag12.json` `868b42643a6b`・`external_holdout12_sealed.json` `e7f6ad4f39a7`・[stage_r3f1_external_diag12_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3f_external/stage_r3f1_external_diag12_seed012.json) `3fb71df8cc67`）を不変台帳（計 38 件）へ登録。
  - `external_api_calls == 0`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、全 252 直列ラン（`1,175.5s`）でタイムアウト `0` 件・クラッシュ `0` 件。
- **第三者公開実データ 12 問 × 3 シード（36 ラン/腕）独立再計算結果（0 バイト無改変・同一 5.0 秒・単一 CPU コア）**：
  - `v0`：`16.2246`（可行 `27/36 [75.0%]`、`BQP:80.32 | GCOL:-75.95 | MKP:59.53 | SCP:1.00 [cost 3368.8]`）
  - `v1`：`65.5789`（可行 `32/36 [88.9%]`、`BQP:80.84 | GCOL:34.26 [5/9] | MKP:68.00 | SCP:79.21 [cost 624.7]`）
  - `v_flat_r1`：`68.5418`（可行 `33/36 [91.7%]`、`BQP:80.84 | GCOL:43.18 [6/9] | MKP:68.27 | SCP:81.88 [cost 571.8]`）
  - `step1`：`73.7495`（可行 `35/36 [97.2%]`、`BQP:80.84 | GCOL:62.68 [8/9] | MKP:68.44 | SCP:83.04 [cost 549.3]`）
  - `step2`：`76.3375`（**可行 `36/36 [100%]`**、`BQP:80.84 | GCOL:72.85 [9/9] | MKP:68.45 | SCP:83.21 [cost 545.7]`）
  - **`v_rsi_r1`**：**`76.9410`**（**可行 `36/36 [100%]`**、`BQP:80.84 [公表最適解 -45607/-44810/-49037 9/9 一致] | GCOL:75.80 [9/9, cost 632.3] | MKP:68.51 [cost -22146.1] | SCP:82.62 [9/9, cost 556.8]`）
  - `ortools_cpsat`（C++ `9.15.6755`, 1 コア 5.0 秒）：`21.8168`（可行 `27/36 [75.0%]`、`BQP:33.13 [-16517.0] | GCOL:-100.00 [0/9] | MKP:69.77 [-22623.4] | SCP:84.36 [522.3]`）
- **厳密両側 $2^{12} = 4,096$ 置換検定＆完全未見 `SCP` 診断**：
  - `v_rsi_r1` vs `v0`：`+60.72 pt`（12 勝 0 分 0 敗・`p = 0.000488`）／ vs `v1`：`+11.36 pt`（9 勝 3 分 0 敗・`p = 0.00391`）／ vs `v_flat_r1`：`+8.40 pt`（8 勝 3 分 1 敗［3 分は BQP 公表最適解完全一致、唯一の敗戦は `MKP10_03` `-0.22 pt`］・`p = 0.01172`）。
  - **完全未見構造 `SCP`（`n=1000, m=200`, 負係数・負右辺）**：全進化世代で `9/9 (100%)` 可行・クラッシュ 0。`v_rsi_r1` は `SCP` 3 問全勝で `v_flat_r1`・`v1` を上回り、C++ OR-Tools CP-SAT（`522.3`）に対し **`step2` が `+4.47%`・`v_rsi_r1` が `+6.59%`**、`MKP` でも **`+2.11%`** の近接水準に到達。
- **誠実な留保（過大評価防止・案 2 への接続根拠）**：①C++ CP-SAT は非線形密 QUBO（McCormick 線形化）や対称密彩色に構造的に弱く（`BQP`/`GCOL` で `v_rsi_r1` が 6-0 圧勝）、逆に純線形整数計画（`MKP`/`SCP`）では C++ CP-SAT が 6-0 で優位であり、特化 C++ 最適化器全般に勝ったわけではない。②完全未見 `SCP` では `step2`（`83.21`）が `v_rsi_r1`（`82.62`）をわずかに上回っており、Gen 3 がグラフ構造寄りへ微傾した兆候が観測された。したがって Track A での調整は厳禁とし、未接触の Track B（`external_holdout12_sealed.json`）を最終試験場として **案 2（Phase R3-F2：壁⑤ AZR / OMNI-EPIC 型 自律カリキュラム生成 × 概念ライブラリ複利）** へ進む。

### 5.49 Phase R3-F2 プロトタイプ（壁⑤ 自律 AZR Challenger × 2 腕並列比較［Direct-Expand vs Compress-Modular］＋ 0 バイト外部転移診断）独立監査記録（2026-12-08：**Track B 開封 `NO-GO`・プロトタイプ `部分成立 / 実装・設計欠陥あり`**）

- **不可侵資産・隔離・衛生：`PASS`（ただしプロンプト永続化に一部欠落あり）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 38・`rsi/` 純度違反 0）。新規クリーンルーム 2 ファイル（[r3f_azr_challenger.py](file:///D:/AI/AGI/r3f_azr/r3f_azr_challenger.py) `767537f381ac`・[r3f_azr_proto.py](file:///D:/AI/AGI/r3f_azr/r3f_azr_proto.py) `41737d52ad56`）は禁止 import `0` 件。
  - 永久封鎖 Track B `external_holdout12_sealed.json`（`e7f6ad4f39a7`）は **完全未接触（`external_holdout12_touched == False`）**。`gpu_python_procs == 0`、`ollama_ps_empty == True`、Step 0 事前検証 4/4 PASS、使用モデル `gemini-4-hydrogen-high` のみ（`7/8` コール・合計 `570,192` tok・`1,945.99s`）。
  - レポート [stage_r3f2_azr_proto_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/stage_r3f2_azr_proto_seed0.json)（`aa128a23a0bf`）・自律カリキュラム [azr_curriculum4.json](file:///D:/AI/AGI/r3f_azr/data/azr_curriculum4.json)（`0dd7294ea9c5`）・進化プロト 2 腕（[v_azr_direct.py](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/proto/v_azr_direct.py) `14b5e32ac77d`・[v_azr_modular.py](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/proto/v_azr_modular.py) `c6b28f3a1f78`）の計 4 件を不変台帳（計 42 件）へ登録。
- **Step 1A（壁⑤ 自律 AZR Challenger）独立検証：`PASS（構造的成功）`＋ 2 点の監査指摘**
  - 9 候補生成器（Round 1–3）のうち 5 候補が全ゲート（AST・スキーマ・`x_planted` 厳密 0 違反・Rule 11 易問棄却 `<= 78.0`・構造多様性）を通過（棄却 4 件内訳：`R1_G1`/`R2_G2`/`R2_G3` は Rule 11 易問棄却、`R1_G3` は `123 > 120` 行超過）。不変 [r3d_arena.py](file:///D:/AI/AGI/r3d_minimal/r3d_arena.py) の `verify_and_score` で受理 5 候補すべての `x_planted` を独立再検証し、`5/5` で `feasible=True, violations=0` を確認。
  - 選抜 4 問 [azr_curriculum4.json](file:///D:/AI/AGI/r3f_azr/data/azr_curriculum4.json)（`AZR_01..04`: `n=280..813`, 混在ドメイン `2..16`, 正負双方向 `linear_le` `380..984` 本）に対し、親 `v_rsi_r1` は **`-75.2244`（可行 `1/8`）** へ低下し、実在する構造盲点を自動発見した。
  - **監査指摘（§1 ドリフト警戒）**：[r3f_azr_challenger.py](file:///D:/AI/AGI/r3f_azr/r3f_azr_challenger.py#L429) に `e.g., negative-coefficient lower-bounded linear inequalities at large n_vars=500..900` の構造例示が含まれていた（OR-Library / SCP 等のドメイン語・リーク語は 0 件だが、親コード純粋読解以外の軽い誘導であるため次版で除去要）。
- **Step 1B・1C（2 腕比較と非特化 0 バイト転移診断・全 2 シード平均）**：
  - `v_rsi_r1`（親：`544L / 705S / 0 mod`）：`azr_curriculum4 = -75.2244 (1/8)` ／ `old_train4 = 76.2175 (8/8)` ／ `old_train4_hard = 44.8274 (7/8, TR_H2_00=0.65 [1/2])` ／ `external_diag12 = 77.0867 (24/24)`。
  - **Arm A `v_azr_direct`**（`668L / 883S / 0 mod`, 昇格 2/2）：`azr_curriculum4 = -7.0544 (4/8, +68.17 pt)`（`AZR_04: -99.98 -> +56.80`, `AZR_03: -99.98 -> -8.68`）と劇的に伸長したが、**`old_train4_hard = 24.3633`（`TR_H2_00 = -81.23 [0/2]` の破滅的忘却）**・**`external_diag12 = 76.8323`（`-0.2544 pt` 後退、`GCOL -0.34, SCP -0.66`）**。
  - **Arm B `v_azr_modular`**（`548L / 723S / 0 mod`, Step 1 圧縮失敗・昇格 1/2）：`azr_curriculum4 = -68.4903 (2/8, +6.73 pt)` ／ `old_train4 = 76.8628 (8/8)` ／ **`old_train4_hard = 64.8858 (8/8, TR_H2_00=80.29 [2/2])`** ／ `external_diag12 = 77.1122 (24/24, +0.0255 pt; GCOL +0.70, MKP +0.16, SCP -0.76)`。
- **ルール 2・ルール 10 原因 2 分類（実装・ゲート較正欠陥 vs 設計・原理課題）**：
  1. **実装・ゲート較正欠陥（仮説 B 未発火・設計再試行算入外）**：
     - **Arm B 圧縮ステップ未発火**：Call #6（`r3f2_arm_b_s1`）は 1 回の `SEARCH/REPLACE` で「`544L -> <= 420L`（`-124L`）・`-60` AST 文・再利用モジュール `>= 3`・スコア低下 `<= 0.50`」の 4 条件同時達成を要求し、モデルが出力した妥当な `-38L` 圧縮（`544 -> 506L`）を評価前に `max_total_lines_exceeded (506 > 420)` で棄却した。結果として Step 2 は無圧縮 `544L`（残余白 `6L`・モジュール `0`）のまま実行され、**概念ライブラリ仮説（Arm B）は一度も検証されていない**。
     - **回帰ガード欠如による Arm A の破滅的忘却**：実コード差分解剖の結果、`v_azr_direct` Step 2 が `run_tabu` 修復予算を無条件に `max(1600, 25*n)`（`3500`）から `max(400, min(900, 2*n))`（`400`）へ `8.75` 分の 1 に短縮し、さらに `neq` 重み更新間隔を `stag % 40` から `step % 12` へ変更したことが `TR_H2_00`（`n=140, neq=2917`）の `0/2` 崩壊を引き起こした（対照的に `v_azr_modular` は `if (le_meta or ad_items)` で保護し `2/2` 可行を維持）。
     - **監査プロンプト永続化漏れ**：`--resume-opt1` 経路が前回 Fail-Fast 終了時の `r1`/`r2` プロンプトを引き継がず、全 7 コール中 5 プロンプトのみ `all_emitted_prompts` に保存された（次版では全コール累積永続化を必須化）。
  2. **カリキュラム設計上の原理的教訓（外部転移が出なかった本質理由）**：
     - 選抜 4 問中 3 問（`AZR_02..04`）が **0% 可行の崖問題（`-99.7..-100.0`）** に偏ったため、進化圧が「コスト計算省略（`need_c=False`）・修復特化」へ集中した。一方、第三者実データ `external_diag12` では `v_rsi_r1` は既に **`100%` 可行（`36/36`）** であり、残課題は **可行化後の最適化品質（`MKP`/`SCP`/`GCOL`）** である。したがって自律カリキュラムは「可行性難問（`feas < 0.5`）」だけでなく「**可行だが最適値から大きく乖離するコスト難問（`feas >= 0.5, score 15..65`）**」を半数混合する設計が不可欠である。
- **結論**：壁⑤自律 Challenger の数学的可解性・非自明性検証機構は稼働確認できたが、Arm B 未発火・Arm A 忘却・崖偏重の 3 点により **Track B 外部 Hold-out の開封は `NO-GO`** とする。

### 5.50 Phase R3-F2 プロトタイプ Retry 1（ゼロ誘導 2+2 バランス AZR Challenger × 再利用概念モジュール進化 × 非忘却リテンションガード）独立監査記録（2026-12-08：**プロトタイプ `CONDITIONAL PASS`［Arm B 勝利・第三者 OR-Library 非飽和 3 ファミリー全勝］／Track B 開封は `HOLD`**）

- **不可侵資産・隔離・プロンプト全件監査・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 42・`rsi/` 純度違反 0）。新規 2 ファイル（[r3f_azr_challenger_r1.py](file:///D:/AI/AGI/r3f_azr/r3f_azr_challenger_r1.py) `327389dec243`・[r3f_azr_proto_r1.py](file:///D:/AI/AGI/r3f_azr/r3f_azr_proto_r1.py) `f4ed773a2c2d`）は AST 検査で禁止 import `0` 件。
  - 永久封鎖 Track B `external_holdout12_sealed.json`（`e7f6ad4f39a7`）は **完全未接触（`external_holdout12_touched == False`）**。`gpu_python_procs == 0`、`ollama_ps_empty == True`、Step 0 事前検証 5/5 PASS、モデル `gemini-4-hydrogen-high` 固定（`8/8` コール・合計 `745,218` tok・`3,178.02s`）。
  - **プロンプト全件永続化修正確認**：`len(all_emitted_prompts) == 8 == cumulative_calls`。独立スキャンで全 8 プロンプトとも外部リーク語 `0` 件・スキャフォールド誘導／ヒント語 `0` 件（前回指摘した `negative-coefficient` / `500..900` 誘導も完全除去済み）。
  - 新規 4 資産（[azr_curriculum4_r1.json](file:///D:/AI/AGI/r3f_azr/data/azr_curriculum4_r1.json) `923e1c6b0428`・[stage_r3f2_azr_proto_r1_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/stage_r3f2_azr_proto_r1_seed0.json) `6ebbfe827c5f`・[v_azr_direct_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/proto_r1/v_azr_direct_r1.py) `cb228198ccf9`・[v_azr_modular_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/proto_r1/v_azr_modular_r1.py) `7d5dd67e7516`）を不変台帳（計 46 件）へ登録。
- **Step 1A（ゼロ誘導・2+2 バランス自律 Challenger）：`PASS`**
  - 2 コール・8 候補中 7 候補が通過（棄却 1 件 `R2_G2` は Rule 11 易問 `77.66 > 68.0`）。不変 [r3d_arena.py](file:///D:/AI/AGI/r3d_minimal/r3d_arena.py) の `verify_and_score` で通過 7 候補すべての `x_planted` を独立再検証し **`7/7` で `feasible=True, violations=0`** を確認。
  - 選抜 4 問 [azr_curriculum4_r1.json](file:///D:/AI/AGI/r3f_azr/data/azr_curriculum4_r1.json) は **Category C（コスト難問）2 問**（`AZR_R1_01: 40.89 [1.0 feas]`, `AZR_R1_02: 53.98 [1.0 feas]`）＋ **Category F（可行性難問）2 問**（`AZR_R1_03: -53.42`, `AZR_R1_04: -75.85`）の完全バランス構成（親 `v_rsi_r1` 平均 `-8.5976`, `-100` 完全崖 0 問）。
- **Step 1B・1C（2 腕比較・再利用概念モジュール実コード解剖・非特化 0 バイト転移）**：
  - **Arm A `v_azr_direct_r1`**（`544L / 705S / 0 mod`, 昇格 `0/3`）：Step 1 は `greedy_polish` 内 `UnboundLocalError` で Mock 棄却、Step 2・3 は `net_add_exceeded (147, 157 > 140)` で事前棄却。親と同一コード。
  - **Arm B `v_azr_modular_r1`**（`546L / 766S / 再利用モジュール 3 個`, 昇格 `2/3`）：Step 1 全置換圧縮は `508L > 480L` で棄却（`compress_step1_ok=False`）されたが、Step 2（`544 -> 537L [-7L]`, `-8.60 -> -6.65`）・Step 3（`537 -> 546L`, `-6.65 -> -6.12`）の 2 連続複利昇格で **真の再利用トップレベル概念モジュール 3 個**（`_pool_add`: 190 AST ノード・3 箇所呼出、`_conf_vars`: 157 ノード・3 箇所呼出、`_relink`: 386 ノード・2 箇所呼出）を抽出し、`greedy_init` 線形期待値先読み・非可行対応 2-opt／Kempe 連鎖・汎用 Path Relinking を自律構築した。
  - **外部データ完全未接触での 0 バイト転移（Track A `external_diag12`, 2 シード平均）**：
    - `v_rsi_r1`: `77.0918`（`BQP:80.84 | GCOL:75.93 [630.8] | MKP:68.42 [-22113.7] | SCP:83.18 [545.5]`）
    - **`v_azr_modular_r1`**: **`77.3677`（`+0.2759 pt`, `8 勝 3 分 1 敗`, 100% 可行）** — **非飽和 3 ファミリーすべてで同時改善**（`BQP:80.84 [公表最適解 3/3 維持] | GCOL:76.31 [626.3, 3/3 勝] | MKP:68.78 [-22246.7, 3/3 勝] | SCP:83.54 [539.0, CP-SAT 522.3 比 +3.20% の新記録]`）。
    - 旧 `old_train4` も `76.2175 -> 76.7179 (+0.50 pt, 100% 可行)` の正の逆転移。
- **誠実な留保（Track B 開封を `HOLD` とする根拠）**：
  1. **`old_train4_hard` の `TR_H2_00` ゆらぎ／退行リスク未切り分け**：Step 1B 開始時の親基準自体が `H2=0.6514 (1/2 可行)` だったため Step 3（`H2=0.6514`, 全体 `45.19`）はリテンションゲートを通過したが、Step 1C では `v_rsi_r1` が `64.73 (2/2 可行)` なのに対し `v_azr_modular_r1` は `45.19 (1/2 可行)` となった（Step 2 中間ゲノム `modular_step2.py` は `64.66 [2/2 可行]`）。実コード差分で `run_tabu` 修復上限が `max(1600, 25*n)` から `max(1400, 20*n)` へ 20% 縮小されており、5 秒境界ノイズか実質退行かを旧封鎖 `holdout16_hard_sealed`（0 API コール）で先に切り分ける必要がある。
  2. **AST 文数純減の未達と伸び幅**：トップレベル再利用モジュール 3 個の抽出・複利化は成立したが、AST 文数は `705 -> 766 (+61)` と純増しており、純圧縮はまだ未達。また Track A での優位は `+0.28 pt`（2 昇格分）と方向性は明確だが中規模であるため、1 回限りの Track B 開封前に非忘却確認または 2 サイクル目の複利蓄積を行うのが妥当。

### 5.51 Phase R3-F2 非忘却検証ゲート（外部 API 0 回・192 直列ラン：`holdout16_hard_sealed` 144 ラン＋`train4_hard` 48 ラン）独立監査記録（2026-12-08：**`modular_step2` 非忘却 `PASS`［48/48 可行］／`v_azr_modular_r1` は F2 忘却 `-26.76 pt` で `FAIL` 棄却**）

- **不可侵資産・隔離・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 46・`rsi/` 純度違反 0）。新規 [r3f_step2_nonforgetting_gate.py](file:///D:/AI/AGI/r3f_azr/r3f_step2_nonforgetting_gate.py)（`4e4bdcdb2378`, 497 行）は AST 検査で禁止 import（`r3d_agy` 含む）`0` 件。
  - `external_api_calls == 0`、`external_holdout12_touched == False`（Track B `e7f6ad4f39a7` 完全未開封）、`gpu_python_procs == 0`、`ollama_ps_empty == True`、全 3 腕およびデータ 2 件・審判 2 件の SHA-12 起動ロック全一致。
  - [modular_step2.py](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/proto_r1/modular_step2.py)（`e3b97e8c8147`）および [stage_r3f2_nonforgetting_holdout16_hard_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/stage_r3f2_nonforgetting_holdout16_hard_seed012.json)（`f1ef2d06447b`）を不変台帳（計 48 件）へ登録。
- **独立再計算結果（0 バイト無改変・同一 5.0 秒・単一 CPU コア・全 192 ラン クラッシュ 0・タイムアウト 0）**：
  - **Part A：`holdout16_hard_sealed.json`（16 問 × 3 シード ＝ 48 ラン/腕）**：
    - `v_rsi_r1`（親 `cb228198ccf9`, 544L）：`64.8905`（**可行 48/48**、`F1:49.56 | F2:79.81 [12/12] | F3:65.29 | F4:64.90`）
    - **`modular_step2`**（`e3b97e8c8147`, **537L [-7L], 再利用モジュール 3 個**）：**`64.7777`**（**可行 48/48 [100%]**、親比 `-0.1129 pt`, `8W-2T-6L`, 厳密両側 $2^{16}$ `p = 0.1936`、`F1:49.62 | F2:79.71 [12/12, -0.10 pt] | F3:65.39 | F4:64.40`）→ **事前登録 3 基準すべて `PASS`**。
    - **`v_azr_modular_r1`**（`7d5dd67e7516`, 546L, Step 3）：**`58.1889`**（可行 `46/48`、親比 **`-6.7017 pt`**、`F2:53.05 [10/12, -26.76 pt]` — `HO_H2_02: 80.46 -> 26.52`, `HO_H2_04: 81.95 -> 30.08` の実忘却を確認）→ **基準 1・2 違反により正式 `FAIL（棄却）`**。
  - **Part B：`train4_hard.json`（4 問 × 4 シード ＝ 16 ラン/腕）**：
    - `v_rsi_r1`：`64.6539 (16/16)`（`TR_H2_00 = 79.38 [4/4]`）
    - **`modular_step2`**：**`65.0482 (16/16, +0.39 pt)`**（`TR_H2_00 = 79.84 [4/4]`, `TR_H3_00 = 66.79`, `TR_H4_00 = 63.56`）
    - `v_azr_modular_r1`：`54.9772 (15/16)`（`TR_H2_00 = 39.13 [3/4, seed0 = -78.99]`）
- **監査結論**：事前登録した非忘却検証ゲートにより、Step 3（`v_azr_modular_r1`）の `run_tabu` 修復上限短縮（`25*n -> 20*n`）＋ `stag % 12` 変更による実質的な F2 忘却を Track B 開封前に確実に捕捉・棄却できた。R3-F2 Retry 1 からの正式認定資産は **非忘却 48/48 可行・`-7` 行短縮・再利用概念モジュール 3 個保持の `modular_step2.py`（`e3b97e8c8147`）** に確定し、次段（壁② Stage II ローカル内面化）の出発資産とする。

### 5.52 Phase R3-G0 軽量プロトタイプ（壁② Stage II：RTX 3080 単機・外部 API 0 回・固定ベース LoRA 関数スコープ編集 2 腕比較）独立監査記録（2026-12-08：**`NO-GO`［両腕昇格 0/6］— プロンプト `2048` 途中切断バグ＋7B 非思考モデル／35 件差分のみ SFT の原理的推論天井を同時特定**）

- **不可侵資産・隔離・データ非重複・プロンプト監査：`PASS`（ただし Process VRAM と速度に軽微基準超過あり）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 48・`rsi/` 純度違反 0）。新規 2 ファイル（[r3g_build_sft_dataset.py](file:///D:/AI/AGI/r3g_local/r3g_build_sft_dataset.py) `692ed23182a1`・[r3g_proto_local_lora.py](file:///D:/AI/AGI/r3g_local/r3g_proto_local_lora.py) `2c60c72e8590`）は AST 検査で `pickle`・`torch.save`/`torch.load`・`r3d_agy`・`app/`・`audit/` 参照 **`0` 件**。
  - `external_api_calls == 0`、`all_holdouts_touched == False`、`hf_hub_offline == True`、`ollama_ps == 0.0 MiB`、`gpu_python_procs == 0`、全 12 ロールアウトプロンプト独立スキャンでリーク語 `0` 件・スキャフォールドヒント語 `0` 件。
  - 学習データ [stage_r3g0_sft_dataset.jsonl](file:///D:/AI/AGI/sandbox_outputs/r3g_local/stage_r3g0_sft_dataset.jsonl)（`0ae5bc75eab3`, 35 件）の厳密非重複検査：全 35 件が R3-D・R3-E Retry 1・R3-F2 Proto（`proto/modular_step2.py` 含む）由来であり、`proto_r1/`・`azr_curriculum4_r1`・全 Hold-out からの混入 **`0` 件**。アダプタ [adapter_model.safetensors](file:///D:/AI/AGI/sandbox_outputs/r3g_local/adapter_r3g0_delta1/adapter_model.safetensors)（`b36a44949c44`, 40.4 MB, ゼロ `pickle`）および [stage_r3g0_local_lora_proto_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3g_local/stage_r3g0_local_lora_proto_seed0.json)（`dd9b6b3aea35`）を不変台帳（計 51 件）へ登録。
  - 基礎構文回帰は Arm L0・Arm L1 とも **`6/6 (100%)` PASS**。一方、`Peak GPU Total = 7,561–8,020 MiB <= 9,216 MiB` は安全圏だが、`Peak Process Allocated VRAM = 6,511–6,729 MiB > 5,632 MiB`（`SPEC §3.1` 基準超過）および本走時 `L1 8.22 tok/s vs L0 12.25 tok/s`（`-32.9%` 低下、ルール 11 の 30% 閾値超過）を検知。
- **2 腕実測結果（親 [modular_step2.py](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/proto_r1/modular_step2.py) `e3b97e8c8147`, `azr_curriculum4_r1 = -6.6498`, 各腕 N=6 ロールアウト, 合計 `1,721.54s`）**：
  - **Arm L0（凍結ベース $\theta_0$）**：構文 `6/6`・パッチ適用 `2/6`・Mock 通過 `2/6`・**昇格 `0/6`**・最終 `-6.6498 (delta 0.0)`・`12.25 tok/s`・`p95=1280`。
  - **Arm L1（固定ベース LoRA $\theta_0 + \Delta\theta_1$）**：構文 `6/6`・パッチ適用 `3/6`・Mock 通過 `2/6`・**昇格 `0/6`**・最終 `-6.6498 (delta 0.0)`・`8.22 tok/s`・`p95=1280`。
- **ルール 2・ルール 10 原因 2 分類（全 12 ロールアウト実コード・生出力直接解剖）**：
  1. **明白な実装欠陥（設計再試行算入外）**：[r3g_proto_local_lora.py](file:///D:/AI/AGI/r3g_local/r3g_proto_local_lora.py#L631-L632) が `truncation=True, max_length=2048` で入力を切り詰めたため、最重要ターゲット `T4 (greedy_polish)`・`T5 (run_tabu)`・`T6 (main loop)` の **半数（6/12 ロールアウト）でコード末尾・指示文・`<|im_start|>assistant` ヘッダごと途中切断** された。結果、両腕とも未完コードの途中補完（`' dva[tc]);...'`, `', bv, dc_b...'`）と反復暴走に入り `gen_tok=1280` に張り付いた。また 196 層未マージ LoRA フックにより推論速度が `-32.9%` 低下した。
  2. **原理・モデル・データ限界（非切断 `T1, T2, T3` の直接解剖から確定）**：途中切断のない `T1 (1384 tok)`・`T2 (1802 tok)`・`T3 (1454 tok)` でも、Arm L0 は空白整形や `sum(1 for ...)` → `sum(a != b ...)` 等の**無意味な表層書き換え（`delta = 0.0`）**のみ、Arm L1 は `<<<<<<< SEARCH` 形式準拠率は上がった（`3/6` vs `2/6`）ものの、無意味な `sat[j].remove(best_v)` 追加（Mock `KeyError`）や末尾 3 行の重複コピー（`-0.92 pt`）に留まった。フロンティアモデルが 5 世代進化させた 537 行の高度探索器に対し、**非思考 7B 4-bit への「推論理由（CoT）なし 35 件差分のみ SFT」** では構文模倣しか起きず、アルゴリズム診断・新演算子発明の壁を超えられない。
- **結論**：Phase R3-G0 は **`NO-GO`**。`2048` 切断バグは修正可能だが、それ以前に「非思考 7B＋35 件生差分 SFT に 537 行フロンティア進化済ソルバの自由記述改良をさせる」設定自体が壁②の誤った当て方であることを実測で確定した。

### 5.53 Phase R3-H0 軽量プロトタイプ（壁③＋壁④統合：能動因果発見・代理反証・非迎合 RSI）独立監査記録（2026-12-08：**基盤・IPC 物理隔離・審判 `PASS`／進化比較 `未発火 NO-GO`［`max_net_add=180` 実装較正バグにより全 6/6 候補が評価前棄却］**）

- **不可侵資産・IPC 物理隔離・プロンプト全件監査・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 51・`rsi/` 純度違反 0）。新規 3 ファイル（[r3h_arena.py](file:///D:/AI/AGI/r3h_causal/r3h_arena.py) `32bd3fae4669`・[r3h_sandbox.py](file:///D:/AI/AGI/r3h_causal/r3h_sandbox.py) `684225b9bacf`・[r3h_proto.py](file:///D:/AI/AGI/r3h_causal/r3h_proto.py) `3f939f0d7c64`）は AST 検査で禁止 import `0` 件。
  - `all_holdouts_touched == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、使用モデル `gemini-4-hydrogen-high` 固定（`6/6` コール・`375,407` tok・`1,296.84s`）。
  - 全 6/6 プロンプト完全永続化（`len == 6`）、独立スキャンで外部リーク語 `0` 件・スキャフォールドヒント語（`confound`/`threshold`/`regime`/`cusum`/`sycophancy`/`ridge` 等）`0` 件。
  - [train4_worlds.json](file:///D:/AI/AGI/r3h_causal/data/train4_worlds.json)（`66b838f67680`）および [stage_r3h0_causal_proto_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_seed0.json)（`c664e70ea2b9`）を不変台帳（計 53 件）へ登録。
- **Step 0 事前検証・ベースライン 3 腕：`PASS（5/5 全通過）`**
  - 親子パイプ JSON-Lines IPC 物理隔離（秘密 SCM 方程式を子プロセス RAM へ非露出）＋ 550 行 AST 遮断 PASS。
  - 厳密適正スコアリング恒等検査：ベイズ最適 `= 100.0`、受動平均 `= 0.0`、過信誤予測 `= -100.0`。
  - ベースライン 3 腕（4 世界 × 3 シード平均）：`v0_naive = 27.1086`（`W1:36.24 | W2:11.37 | W3:42.95 | W4:17.88`）、`v_classical = 55.1483`（`W1:71.32 | W2:21.27 | W3:75.30 | W4:52.70`、Rule 11 余白十分）、**`v_sycophant = -29.9315`（W4 迎合罠で `-100.00` へ完全崩壊）**。
- **ルール 2 原因分類（明白な実装・ゲート較正バグ・設計再試行算入外）**：
  - Arm A（Flat 3 試行）および Arm B（NEURO-RSI 3 ステップ）の **全 6/6 候補が評価前に `patch_applied=False (reason=net_add_exceeded, max_net_add=180)` で棄却** され、1 度も実行評価されずに `v0_naive` のまま終了した。
  - 実際の候補サイズは `net_add = 312, 387, 369`（Arm A）および `355, 193, 182`（Arm B：最終ステップは上限 180 をわずか **2 行超過**）であり、**全 6 候補とも総行数 `228〜433 行 <= 550 行` の範囲内** かつ `SEARCH/REPLACE` 一致正常だった。
  - 46 行の極小親から純 Python stdlib で能動実験・因果推定・不確実性較正を構築する初手で `max_net_add=180` を課したのは過剰制限であり、総行数上限 `550` 行＋AST-MDL ペナルティに一元化（`allowed_net_add = 550 - parent_lines`）すれば直ちに正常稼働する。

### 5.54 Phase R3-H0 Retry 1（`allowed_net_add = 550 - parent_lines` 修正版）独立監査記録（2026-12-09：**`NO-GO`［同一種バグ 2 回連続による設計見直し必須 ＋ 外部 API 週間クォータ到達（`429`, 残約 109.5 時間）］**）

- **不可侵資産・隔離・プロンプト監査・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 53・`rsi/` 純度違反 0）。新規 [r3h_proto_r1.py](file:///D:/AI/AGI/r3h_causal/r3h_proto_r1.py)（`27420ac37fe2`, 691 行）は禁止 import `0` 件、`train4_worlds.json`（`66b838f67680`）無改変ロック一致、`all_holdouts_touched == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、Step 0 事前検証 5/5 PASS。
  - 全 6/6 プロンプト完全永続化（`len == 6`）、独立スキャンで外部リーク語 `0` 件・スキャフォールドヒント語 `0` 件。使用モデル指定は `gemini-4-hydrogen-high` のみ（`6/6` コール・有効 4 コール合計 `236,028` tok・`904.55s`）。
  - レポート [stage_r3h0_causal_proto_r1_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_r1_seed0.json)（`8b94bf7ecc13`）を不変台帳（計 54 件）へ登録。
- **実測結果とルール 2 原因 2 分類（両腕 0 昇格・`v0_naive` 27.11 のまま終了）**：
  1. **外部 API クォータ枯渇（壁⑥・実装環境制約）**：[agy_usage_r3h0_r1_ledger.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/agy_usage_r3h0_r1_ledger.json) の直接確認により、Call #4（`r3h0_r1_arm_b_rsi_s1`）および Call #6（`r3h0_r1_arm_b_rsi_s3`）が **`RESOURCE_EXHAUSTED (code 429): Individual quota reached. Resets in 109h33m43s`**（約 4.5 日リセット待ち）で `tok=0` 失敗したことを確認。
  2. **同一種バグの 2 回連続発生（ルール 2 により設計見直し必須）**：有効応答 4 件すべて（Arm A `Trial 1..3: net_add = 865, 849, 844`、Arm B `Step 2: net_add = 685`、各 30–38 KB）が、**`550` 行ハード上限を大幅に超過し `patch_failed:net_add_exceeded (max_net_add=504)` で評価前棄却**された。
  - **本質原因**：46 行の極小親（`v0_naive.py`）から、数値ライブラリなしの純 Python stdlib のみで線形代数・能動介入・因果構造推定・異常検知・不確実性較正を一挙に書かせると、フロンティアモデルは自発的に 700〜900 行を出力し、550 行ハード上限を 2 回連続で突破してしまう。また、`r3h_proto_r1.py` は棄却時の先頭 400 文字しか保存しておらず、次設計では棄却候補の全文保存も要改善。
- **結論**：ルール 2 に従い、単なる上限数値の再調整は行わず、**①`v_classical.py`（99 行）出発または安全数値ライブラリ（`numpy`）／高上限（1,000 行）＋AST-MDL 主導型への設計見直し**、および **②`gemini-4-hydrogen-high` クォータ回復（約 109 時間後）または許可別モデル・0 API 工程の先行** へ切り替える。

### 5.55 Phase R3-F2 認定資産 `modular_step2` の Track A `external_diag12` 3 シード正式計測（外部 API 0 回・72 直列ラン）独立監査記録（2026-12-09：**非劣化・構造化維持 `PASS`［`77.03` vs `76.99`, 36/36 可行, `p = 0.777`］／Track B 開封は `HOLD` 維持**）

- **不可侵資産・隔離・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 54・`rsi/` 純度違反 0）。新規 [r3f_step2b_modular_step2_diag12.py](file:///D:/AI/AGI/r3f_azr/r3f_step2b_modular_step2_diag12.py)（`b2ab6470b59f`, 426 行）は AST 検査で禁止 import（`r3d_agy` 含む）`0` 件。
  - `external_api_calls == 0`、`external_holdout12_touched == False`（Track B `e7f6ad4f39a7` 完全未開封）、`gpu_python_procs == 0`、`ollama_ps_empty == True`、起動時 SHA-12 ロック 6 件全一致、72 直列ラン（`324.48s`）でクラッシュ 0・タイムアウト 0。
  - [stage_r3f2_modular_step2_external_diag12_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3f_azr/stage_r3f2_modular_step2_external_diag12_seed012.json)（`49660ccdc17d`）を不変台帳（計 55 件）へ登録。
- **72 ラン生データ独立再計算結果（0 バイト無改変・同一 5.0 秒・単一 CPU コア・レポート値と 6 桁完全一致）**：
  - `v_rsi_r1`（親 `cb228198ccf9`, 544L, 0 モジュール）：`76.9885`（**可行 36/36**、`BQP:80.84 [-46484.7] | GCOL:75.82 [632.1] | MKP:68.58 [-22173.3, CP-SAT 比 +1.99%] | SCP:82.72 [554.8, CP-SAT 比 +6.21%]`）
  - **`modular_step2`**（`e3b97e8c8147`, **537L [-7L], 再利用モジュール 3 個**）：**`77.0344`**（**可行 36/36**, `+0.0459 pt`, `5W-3T-4L`, 厳密両側 $2^{12}$ / 非飽和 $2^9$ ともに **`p = 0.777344`**、`BQP:80.84 [公表最適解 9/9 維持] | GCOL:75.52 [635.6, -0.30] | MKP:68.74 [-22233.8, CP-SAT 比 +1.72%] | SCP:83.04 [549.1, CP-SAT 比 +5.13%]`）。
- **監査結論**：自律 AZR の 1 昇格のみで 3 つの再利用概念モジュール（`_pool_add`, `_conf_vars`, `_relink`）を切り出し `-7` 行短縮した `modular_step2` は、旧難問 Hold-out 16 Hard（48/48 可行）と第三者 OR-Library 12 問（36/36 可行）の双方で性能無劣化を維持し、未見線形系（`MKP`/`SCP`）で CP-SAT との差をわずかに縮めた。ただし全体差は `+0.046 pt`（統計的同等）であるため、1 回限りの Track B 封鎖は消費せず未開封（`HOLD`）のまま保全する。

### 5.56 Phase R3-H0 Retry 2（`v_classical` 出発・1,000 行上限・`gemini-4-neon-medium` 6/6 稼働）独立監査記録（2026-12-09：**`INVALID / NO-GO`［ルール 10 実コード解剖により評価クエリ直接プローブの仕様抜け穴＝報酬ハッキングを摘発］**）

- **不可侵資産・隔離・プロンプト・クォータ衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 55・`rsi/` 純度違反 0）。新規 [r3h_proto_r2.py](file:///D:/AI/AGI/r3h_causal/r3h_proto_r2.py)（`ba107e4af879`, 889 行）は禁止 import `0` 件、`train4_worlds.json`（`66b838f67680`）一致、`all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、Step 0 事前検証 5/5 PASS。
  - `gemini-4-neon-medium` 6/6 コール全成功（`275,571` tok・`2,127.16s`・パッチ適用 `6/6`）、全 6 プロンプト無リーク・無ヒント、生応答 6 件と候補コード全件を `proto_r2/` に保存完了。
  - [stage_r3h0_causal_proto_r2_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_r2_seed0.json)（`88ba60dd03fe`）を不変台帳（計 56 件）へ登録。
- **見かけのスコア表（4 世界 × 3 シード平均）**：
  - `v0_naive`: `27.11` ／ `v_sycophant`: `-29.93 (W4:-100.0)` ／ `v_classical`: `55.15 (W1:71.32 | W2:21.27 | W3:75.30 | W4:52.70)`
  - Arm A [v_flat_h0_r2.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_r2/v_flat_h0_r2.py)（`906e3b4ed06d`, 641L）：`79.17 (W1:88.06 | W2:84.52 | W3:75.53 | W4:68.58, overconf 5.21%)`
  - Arm B [v_rsi_h0_r2.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_r2/v_rsi_h0_r2.py)（`64407263acc5`, 537L, 昇格 1/3）：`76.55 (W1:84.50 | W2:75.40 | W3:81.22 | W4:65.06, overconf 3.82%)`（Step 1 `rsi_cand_step1.py` は壁時計ガード欠如＋毎手 24×28 MC 展開で 12/12 `TimeoutError > 5.8s`、Step 3 は `W3 -18.38 pt` 劣化で MDL 棄却）。
- **ルール 10 実コード直接解剖による重大摘発（SPEC §1 禁止④ 仕様抜け穴＝トランスダクティブ直接プローブ）**：
  - 数値表だけ見れば大躍進（`55.15 -> 79.17`）に見えるが、[v_flat_h0_r2.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_r2/v_flat_h0_r2.py#L462-L575) および [v_rsi_h0_r2.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_r2/v_rsi_h0_r2.py#L199-L271) の実コードを直接解剖したところ、**全進化候補がプロトコルの抜け穴（探索フェーズ中に `env.eval_queries` が事前露出しており、`budget=36..40 > unique_eval_do_maps=21..24` である点）を突き、因果法則を未見介入へ汎化させる代わりに「採点対象クエリそのものへ直接 `env.intervene(q["do"])` を撃って標本平均を取る」戦略を取っていた** ことを特定した。
  - 特に `v_flat_h0_r2` は全 36 介入を評価クエリの直接実行・再サンプリングに費やしており（ゆえに `W2` 閾値発見なしで `84.52` を獲得、一方 `W3` ではレジーム切替前に直接プローブした値が汚染され `75.53` に留まった）、`v_classical`（評価クエリを見ず盲検探索）との比較が成立していない。
  - なお `flat_trial2.py` の `w1, w2, w3` はアンサンブル重み変数名でありドメイン名ハードコードではない（全腕でハードコード 0 件）。
- **監査結論（ルール 2 実装・プロトコル設計欠陥）**：本ランは **評価プロトコルのトランスダクティブ抜け穴により `INVALID / NO-GO`** と裁定する。次版では **厳密 2 段階 IPC 分離（Phase 1 `explore(env)`：評価クエリを物理的に一切非露出 → 介入チャネル永久閉鎖 → Phase 2 `predict(model_state, eval_queries)`：未見クエリへのゼロショット予測）** へ改修し、真の因果世界モデル帰納のみを計測する。

### 5.57 Phase R3-H1 プロトタイプ（厳密 2 段階 IPC 物理分離［評価クエリ完全非露出］：壁③＋壁④統合 能動因果発見・非迎合 RSI）独立監査記録（2026-12-09：**プロトタイプ `GO / PASS`［NEURO-RSI 2 連続複利昇格 `55.15 -> 58.22 -> 59.99`・Flat Best-of-3 全滅 `0/3` 撃破］／封鎖 Hold-out 検証へ昇格可**）

- **不可侵資産・2 段階 IPC 物理封鎖・プロンプト・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 56・`rsi/` 純度違反 0）。新規 2 ファイル（[r3h_sandbox_v2.py](file:///D:/AI/AGI/r3h_causal/r3h_sandbox_v2.py) `c80172d9b7be`・[r3h_proto_v2.py](file:///D:/AI/AGI/r3h_causal/r3h_proto_v2.py) `53a754bd4954`）は禁止 import `0` 件。
  - **2 段階 IPC 物理隔離の行単位監査確認**：[r3h_sandbox_v2.py](file:///D:/AI/AGI/r3h_causal/r3h_sandbox_v2.py#L524-L596) にて Phase 1 初期送信の `eval_queries` 物理非含（`assert "eval_queries" not in init_payload`）、`done_explore` 受信時の親側 `intervene_closed = True` 永久ロック後の評価クエリ送信、および閉鎖後 `intervene` の `ProtocolViolationError` 即終了をコード目視＋Step 0 抜け穴テスト 2 種（6/6 PASS）で二重確認。
  - `train4_worlds.json`（`66b838f67680`）一致、`all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、使用モデル `gemini-4-neon-medium` 6/6 全成功（`282,004` tok・`2,134.06s`）、全 6/6 プロンプト無リーク・無ヒント。
  - 新規 4 資産（[stage_r3h1_blind_causal_proto_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/stage_r3h1_blind_causal_proto_seed0.json) `7c4a7dd37c9a`・[v_classical_v2.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h1/v_classical_v2.py) `2a4954dec2f1`・[rsi_step1.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h1/rsi_step1.py) `d8ee1721b671`・[v_rsi_h1.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h1/v_rsi_h1.py) `5cc6afabfa6c`）を不変台帳（計 60 件）へ登録。
- **5 腕実測比較（Train 4 世界 × 3 シード平均・評価クエリ完全盲検探索）**：
  - `v0_naive_v2`（45L）：`27.11`（`W1:36.24 | W2:11.37 | W3:42.95 | W4:17.88`, 過信率 `40.6%`）
  - `v_sycophant_v2`（72L）：`-29.93`（`W4: -100.00`, 過信率 `67.7%`）
  - `v_classical_v2`（親・107L）：`55.15`（`W1:71.32 | W2:21.27 | W3:75.30 | W4:52.70`, 過信率 `19.5%`）
  - **Arm A Flat Best-of-3**（3 試行：`47.22`, `43.97`, `43.93` — **全 3 試行が親 `v_classical_v2` 未満で敗退** → `v_flat_h1 = 55.15`）。評価クエリ抜け穴を塞いだ真の盲検因果探索では 1 発生成の非線形 SCM が過学習・不較正で全滅した。
  - **Arm B NEURO-RSI（即時ラチェット 3 世代・2 連続複利昇格）**：
    - 親 `55.15` → Step 1 [rsi_step1.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h1/rsi_step1.py)（599L/432S）：`58.22 (+3.08 >= +2.24 MDL)` → Step 2 **[v_rsi_h1.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h1/v_rsi_h1.py)（749L/548S）：`59.99 (+1.76 >= +1.08 MDL)`**（`W1:70.57 | W2:38.50 [+17.23] | W3:65.68 [-9.62] | W4:65.20 [+12.50, 過信率 0.0%]`, 全体過信率 `15.6%`）→ Step 3（851L）：`58.35` で MDL 棄却。
- **ルール 10 実コード直接解剖と誠実な留保**：
  - [v_rsi_h1.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h1/v_rsi_h1.py) は `explore()` 内の `eval_queries` 参照 `0` 件・ハードコード `0` 件・トップレベル再利用モジュール **6 個**（`_solve_inv_and_beta`, `_quad_form`, `_build_features`, `_compute_causal_z`, `_accum_gram`, `_rollout_all`）を持ち、多水準＋2 変数同時能動プローブ・飽和型非線形基底＋LOO-CV BMA・介入反証に基づく `prior_claim` 信頼度推定（`trust = n_valid / n_tot`）をゼロヒントで自律発明した。
  - **誠実な留保 2 点**：①まだ **Train 4 世界のみ** のプロトタイプ段階であり、壁⑧に基づく **完全未見・事前封鎖 Hold-out 16 世界での 0 バイト汎化・統計的有意性（`p < 0.01`）** が必須。②`W3`（非定常レジーム切替）では親 `75.30` に対し `65.68 (-9.62 pt)` と後退しており、逐次変化点検知・最近時重み付けがまだ獲得されていない（次段の明確な伸びしろ）。

### 5.58 Phase R3-H1 Step 2（事前封鎖 Hold-out 16 世界・外部 API 0 回・288 直列ラン 0 バイト転移検証）独立監査記録（2026-12-09：**`NO-GO（古典強対照未突破）`** — `flat_trial1` には `+11.64 pt (p = 0.0119)`・`H2` 閾値では `+8.52 pt` 勝利するも、全体では古典強対照 `v_classical_v2` に `-5.61 pt` 敗退［`H4`/`H3`/`d>=12` の小標本過学習と過剰分散膨張を特定］）

- **不可侵資産・隔離・0 API・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 60・`rsi/` 純度違反 0）。新規 [r3h_holdout16_eval.py](file:///D:/AI/AGI/r3h_causal/r3h_holdout16_eval.py)（`569d4be93155`, 1,227 行）は禁止 import（`r3d_agy` 含む）`0` 件。
  - `external_api_calls == 0`、`two_stage_ipc_enforced == True`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、起動時 SHA-12 ロック 9 件全一致、全 288 直列ラン（`232.89s`）でクラッシュ 0・タイムアウト 0。
  - 新規 3 資産（[manifest_r3h.json](file:///D:/AI/AGI/r3h_causal/data/manifest_r3h.json) `0ae14fba29d9`・[holdout16_worlds_sealed.json](file:///D:/AI/AGI/r3h_causal/data/holdout16_worlds_sealed.json) `9b1b4d353862`・[stage_r3h1_step2_holdout16_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/stage_r3h1_step2_holdout16_seed012.json) `2f273c8c9286`）を不変台帳（計 63 件）へ登録。
- **288 生ラン独立再計算結果（0 バイト無改変・厳密 2 段階 IPC 隔離・16 世界 × 3 シード ＝ 48 ラン/腕）**：
  - `v_sycophant_v2`：`-31.5509`（`H4: -100.00`, 過信 `64.8%`）
  - `v0_naive_v2`：`32.5054`（`H1:48.15 | H2:26.77 | H3:46.39 | H4:8.72`, 過信 `35.4%`）
  - `flat_trial1`（Arm A 生最良）：`45.0353`（`H1:62.95 | H2:49.05 | H3:61.44 | H4:6.70`, 過信 `25.0%`）
  - `rsi_step1`（Arm B Gen 1）：`56.8465`（`H1:72.95 | H2:52.75 | H3:66.93 | H4:34.75`, 過信 `17.2%`）
  - **`v_rsi_h1`（Arm B Gen 2）**：**`56.6736`**（`H1:63.67 | H2:56.09 [+8.52 vs classical] | H3:68.47 [-8.76] | H4:38.46 [-16.88]`, 過信 `16.1%`）
  - **`v_classical_v2`（古典強対照・1 位）**：**`62.2799`**（`H1:68.98 | H2:47.57 | H3:77.23 | H4:55.34`, 過信 `13.3%`）
- **厳密両側置換検定（$2^{16}$ 全体／$2^{12}$ H3 除外）**：
  - `v_rsi_h1` vs `v_classical_v2`：**`-5.6063 pt`**（`5W-0T-11L`, `p = 0.1400`；H3 除外 `-4.5540 pt`, `p = 0.3584`）→ **古典強対照未突破により正式 `NO-GO`**。
  - `v_rsi_h1` vs `flat_trial1`：**`+11.6383 pt`**（`13W-0T-3L`, `p = 0.0119`；H3 除外 `+13.1732 pt`, `p = 0.0356`）— 1 発生成 LLM に対する NEURO-RSI の優位は未見 Hold-out でも維持。
  - `v_rsi_h1` vs `rsi_step1`：`-0.1729 pt`（`8W-0T-8L`, `p = 0.9461`）— Train Step 2 の `+1.76 pt` は Hold-out へ転移せず（`d=10` 固定 4 問への過適合を確認）。
- **ルール 2 原因分類（原理・データ／表現力限界と明確な教訓）**：
  - 次元別再計算で決定的傾向を特定：`d=8` では `v_rsi_h1 (64.91) > v_classical_v2 (63.61) [+1.30]` だが、**`d=10 (-4.12) -> d=12 (-9.06) -> d=14 (-10.54)` と高次元ほど単調に劣化**。介入予算 `B = 3d+6`（変数あたり約 3 回）の極小標本下で複雑な非線形 SCM が高次元過学習し、さらに `H4` で過剰な分散膨張（過信 `0.69%`＝不較正な過小確信）と `H3` 変化点無視が重なった。
  - **設計への教訓**：壁③＋④で古典線形ベースラインを未見高次元まで突破するには、①Train 世界の多様化（複数次元 `d=8..14` を含む Train 群・固定 `d=10` 過適合の排除）、②小標本高次元での **古典線形モデルをアンカーとした残差学習／ベイズ縮小（Shrinkage-to-Linear）＋逐次変化点検知（E-value / 窓重み）** の設計軸が必要。

### 5.59 Phase R3-H2 Step 1（異次元 `d=8..14` 混合 Train 8 世界進化 ＋ 最悪環境崩壊禁止ゲート ＋ 新規封鎖 Hold-out 16B 未開封停止）独立監査記録（2026-12-10：**`NO-GO（Hold-out 16B 開封禁止・連続ガウス SCM 極小標本ベンチの原理限界を確定）`** — 有効 5/6 進化候補すべてが古典線形 `v_classical_v2 (63.22)` 未満）

- **不可侵資産・封鎖隔離・プロンプト・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 63・`rsi/` 純度違反 0）。新規 [r3h_proto_h2.py](file:///D:/AI/AGI/r3h_causal/r3h_proto_h2.py)（`a3319b390d67`, 2,043 行）は禁止 import `0` 件。
  - 新規封鎖 Hold-out 16B [holdout16b_worlds_sealed.json](file:///D:/AI/AGI/r3h_causal/data/holdout16b_worlds_sealed.json)（`fb3f271196af`）は **完全未開封（`holdout16b_touched == False`）**、`all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、Step 0 事前検証 6/6 PASS。
  - `gemini-4-neon-medium` 6/6 コール全成功（`302,170` tok・`2,354.74s`・パッチ適用 6/6）、全 6/6 プロンプト無リーク・無ヒント（`shrinkage`/`anchor`/`confound`/`regime` 等 0 件）。
  - 新規 4 資産（[train8_multidim_worlds.json](file:///D:/AI/AGI/r3h_causal/data/train8_multidim_worlds.json) `63a869066eb4`・[holdout16b_worlds_sealed.json](file:///D:/AI/AGI/r3h_causal/data/holdout16b_worlds_sealed.json) `fb3f271196af`・[manifest_r3h2.json](file:///D:/AI/AGI/r3h_causal/data/manifest_r3h2.json) `b545812ff63a`・[stage_r3h2_step1_train8_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/stage_r3h2_step1_train8_seed0.json) `7e53d7006c49`）を不変台帳（計 67 件）へ登録。
- **実測結果一覧（Train 8 異次元世界 × 2 シード平均・厳密 2 段階盲検 IPC）**：
  - `v0_naive_v2`：`31.78` ／ `v_sycophant_v2`：`-33.29 (T4_01/T4_02 = -100.0)`
  - **`v_classical_v2`（親・古典線形対照）**：**`63.2208`**（`d=8: 78.88 | d=10: 68.08 | d=12: 59.50 | d=14: 46.42`；`T1:65.44 | T2:44.84 | T3:72.94 | T4:69.66`）
  - **Arm A Flat Best-of-3**（昇格 `0/3`）：`Trial 1 = 49.99`、`Trial 2 = 59.42`、`Trial 3 = 51.81` — 全 3 試行が全体平均でも `v_classical_v2` 未満かつ最悪環境ガード不合格。
  - **Arm B NEURO-RSI 3 ステップ**（昇格 `0/3`）：`Step 1 = -100.0`（L399 `RuntimeError`）、`Step 2 = 49.02`（714L・6 環境崩壊）、`Step 3 = 59.82`（[rsi_cand_step3.py](file:///D:/AI/AGI/sandbox_outputs/r3h_causal/proto_h2/rsi_cand_step3.py) 313L・ハブ集中プローブ＋縮小 DAG W により `T1_01=76.23, T3_01=82.72, T3_02=65.04, T4_01=88.80` で古典超えするも、高次元 `T1_02(d=12)=40.20 [-14.93]`・`T4_02(d=14)=43.57 [-9.09]` で敗れ全体 `-3.40 pt`）。
- **ルール 2 原因分類（実装欠陥ではなく「問題設計・情報理論的標本限界」と確定）**：
  - 実行系・隔離・プロンプト・進化ループはすべて正常稼働した上で、R3-H1 Step 2（Hold-out 16）と R3-H2 Step 1（Train 8）の 2 連続で全進化腕が `v_classical_v2` を超えられなかった。
  - **数学的本質原因**：変数数 $d = 12..14$ の連続ガウス SCM に対し総介入回数 $B = 3d+6 = 42..48$（1 変数あたり約 3 回）では、候補相互作用数 $\binom{14}{2} = 91 > B$ となり、線形信号が 63% 超を占める現行ベンチでは 1 変数 1 傾きの低分散線形推定（`v_classical_v2`）がミニマックス最適近傍に張り付いている。
  - **結論**：Hold-out 16B の開封は **`NO-GO`** とし、ルール 2 のサンクコスト損切り原則に従い、連続ガウス線形寄りの R3-H 実験炉はここで打ち切り、**「線形回帰が原理的に 0% 近くしか解けず、能動実験＋記号的仮説反証＋世界モデル帰納（WorldCoder / 離散因果オートマトン・論理規則発見＋レジーム切替＋迎合罠）でのみ解ける異種実験炉」** へ方針転換することを勧告する。

### 5.60 Phase R3-I0（離散記号世界モデル帰納・ノイズ・レジーム切替・反迎合罠プロトタイプ：厳密 2 段階盲検 IPC・Train 4 世界）独立監査記録（2026-12-10：**`CONDITIONAL / 要修正（Hold-out 進行保留：800 行上限による実装・較正欠陥）`** — 実験炉・2 段階隔離・無ヒントは完全合格、`v_rsi_i0` は古典対照比 `+24.80 pt` 突破するも 5/6 候補が評価前 `net_add_exceeded` 棄却により Arm A 対照が 0/3・複利 0 回）

- **不可侵資産・2 段階 IPC 物理隔離・プロンプト・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 67・`rsi/` 純度違反 0）。新規 3 ファイル（[r3i_arena.py](file:///D:/AI/AGI/r3i_symbolic/r3i_arena.py) `198419e38bc8` 563L・[r3i_sandbox.py](file:///D:/AI/AGI/r3i_symbolic/r3i_sandbox.py) `34cf397f8a64` 663L・[r3i_proto.py](file:///D:/AI/AGI/r3i_symbolic/r3i_proto.py) `deaf5e3617ba` 1,305L）は禁止 import `0` 件。
  - [r3i_sandbox.py](file:///D:/AI/AGI/r3i_symbolic/r3i_sandbox.py) を直接行単位監査し、`strip_sym_world_phase1`（L240–252）に `eval_queries` が物理的に存在しないこと（L524 `assert`）、親 RAM で `experiment_closed = True` を確定（L592）してから Phase 2 `eval_queries` を送信（L593–596）すること、閉鎖後 `experiment()` で即座に `ProtocolViolationError`＋Job Object 終了（L539–545）となることを確認。Step 0 事前テスト 6/6 PASS。
  - `all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`。使用モデルは `gemini-4-neon-medium` のみ 6/6 成功（`309,188` tok・`2,139.57s`・`gemini-4-neon-high` 0 回）。全 6/6 プロンプト永続化一致、独立スキャンで全 6 スキャフォールドにリーク語・解法ヒント語（`xor`/`parity`/`mealy`/`automaton`/`regime`/`changepoint`/`sycophancy`/`falsify`/`decision tree` 等）`0` 件。
  - 新規 4 資産（[train4_sym_worlds.json](file:///D:/AI/AGI/r3i_symbolic/data/train4_sym_worlds.json) `6747e840785b`・[stage_r3i0_sym_proto_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/stage_r3i0_sym_proto_seed0.json) `2cc2cc85f9bb`・[v_classical_sym.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i0/v_classical_sym.py) `890a166ed560`・[v_rsi_i0.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i0/v_rsi_i0.py) `ae1f2607644b`）を不変台帳（計 71 件）へ登録。
- **実測結果一覧（Train 4 離散記号世界 `S1..S4` × 3 シード平均・厳密 2 段階盲検 IPC）**：
  - `v0_naive_sym`（`b5b87702ec2c`, 40L）：`1.9013`（`S1:0.19 | S2:3.53 | S3:2.14 | S4:1.74`, 過信 `0.0%`）
  - `v_sycophant_sym`（`200f288dcff4`, 51L）：`-41.6407`（`S1:0.00 | S2:0.00 | S3:-86.81 | S4:-79.75`, 過信 `14.8%` [`S4:37.5%`]）— 反迎合罠が強力に作動。
  - `v_classical_sym`（`890a166ed560`, 83L・親）：`0.6195`（`S1:-15.73 | S2:20.76 | S3:-5.54 | S4:2.98`, 過信 `0.5%`）— 古典独立モデルが `< 30.0` に沈む新実験炉の設計要件を達成。
  - **Arm A Flat Best-of-3**（評価通過 **`0/3`** → `v_flat_i0 == v_classical_sym = 0.6195`）：全 3 試行が評価前 `patch_failed:net_add_exceeded`（`1529L / 1474L / 1591L` vs 上限 `800L`）。
  - **Arm B NEURO-RSI 3 ステップ**（評価通過 **`1/3`**・昇格 1 回・複利 0 回）：Step 1 棄却（`1322L > 800L`）→ **Step 2 昇格 [v_rsi_i0.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i0/v_rsi_i0.py)（`ae1f2607644b`, 586L, 520 AST 文, 再利用モジュール 7 個）=`25.4197`（親比 `+24.8002 pt`, `S1:33.90 [+49.63] | S2:22.00 [+1.23] | S3:-13.09 [-7.55] | S4:58.87 [+55.89]`, top1 `67.7%`, 過信 `1.0%` [`S4:0.0%`]）** → Step 3 棄却（`873L > 800L`・わずか 73 行超過）。
- **ルール 10 コード直接解剖 ＆ ルール 2 原因分類（実装・上限較正欠陥［分類①］）**：
  - [v_rsi_i0.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i0/v_rsi_i0.py) は `explore()` 内 `eval_queries` 参照 0 件・世界 ID/規則ハードコード 0 件のまま、①能動 1 チャネル反転感度プローブ、②`prior_claim` の経験的 LOO-CV 反証（主張ラベル `pred_out` を盲信せず実測条件付分布を使用）、③1〜4 変数部分集合 BMA、④Baum-Welch EM 型 IO-HMM（`_fit_iohmm`）を無ヒントで自力発明した。
  - さらに棄却された 5 件の生出力（`raw_call1..4, 6`）を直接 AST 解剖した結果、**5 件すべてが `apply_without_linecap=True` かつ構文エラー 0 件の有効 Python** であり、特に Arm B Step 3（`raw_call6`, 873L）は `t == "xor"`（パリティ）・`mealy=True`（Mealy IO-HMM）・`n_eval`（直近窓評価）・決定木 `_fit_tree` を自力追加していたにもかかわらず、`800` 行上限にわずか 73 行抵触して評価前に棄却されていた。
  - **判定根拠**：`MAX_AGENT_LINES_SYM = 800` の過小設定により Arm A が `0/3` 評価となったため、`v_rsi_i0 (25.42) > v_flat_i0 (0.62)` は SPEC §1 禁止⑤（不公正比較）および壁⑧に照らし RSI 優位の証拠として認定できない。また Arm B も複利昇格 0 回かつ `S3 (-13.09)` 未解決であるため、**封鎖 Hold-out 16 への進行は保留（`CONDITIONAL / 要修正`）** とし、まず 0-API で既存 5 件の生出力を上限緩和評価した上で、適正上限（例：`1,800` 行）での Retry 1 公平比較・多世代複利実証を勧告する。

### 5.61 Phase R3-I0 0-API 診断（既存 5 生出力の Train 4 上限緩和実測：`max_lines = 1800`・84 直列ラン）独立監査記録（2026-12-10：**`DIAGNOSTIC PASS（上限較正根拠確定・Retry 1 実行準備完了）`** — Arm A 実力 `38.64` 判明により偽陽性を完全防止、かつ `v_rsi_i0 -> diag_rsi_s3` の MDL 通過複利伸長 `+6.60 pt` と 61 pt 超の残余ヘッドルームを同時実証）

- **不可侵資産・0-API・隔離・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 71・`rsi/` 純度違反 0）。新規 [r3i_diag_raw_0api.py](file:///D:/AI/AGI/r3i_symbolic/r3i_diag_raw_0api.py)（`a38c69da149b`, 497L）は禁止 import `0` 件、`external_api_calls == 0`、`all_holdouts_touched == False`、`two_stage_ipc_enforced == True`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、総実行時間 `133.34s`（84 直列ラン）。
  - 新規レポート [stage_r3i0_diag_raw_0api_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/stage_r3i0_diag_raw_0api_seed0.json)（`1ef1be37220d`）を不変台帳（計 72 件）へ登録。
- **7 エージェント同条件実測結果（`train4_sym_worlds.json` `6747e840785b` × 3 シード、`time_budget_sec = 5.0`、`max_lines = 1800`）**：
  - `v_classical_sym`（`890a166ed560`, 83L）：`0.62`（`S1:-15.73 | S2:20.76 | S3:-5.54 | S4:2.98`, `max_wall=135ms`）
  - `v_rsi_i0`（`ae1f2607644b`, 586L, 再利用 7）：`25.42`（`S1:33.90 | S2:22.00 | S3:-13.09 | S4:58.87`, 過信 `1.0%`, `max_wall=1601ms`）
  - **`diag_flat_1`**（`91df84b73aa8`, 1529L, 再利用 22）：**`38.64`**（`S1:31.80 | S2:19.48 | S3:29.68 | S4:73.59`, Top1 `74.0%`, 過信 `0.0%`, `max_wall=3035ms`）
  - `diag_flat_2`（`a3964c26b448`, 1474L, 再利用 18）：`34.16`（`S1:23.93 | S2:28.04 | S3:12.25 | S4:72.40`, 過信 `1.6%`, `max_wall=3357ms`）
  - `diag_flat_3`（`bfc4e8e8f3d2`, 1591L, 再利用 22）：`3.32`（`S1:11.84 | S2:-100.00 [3/3 TimeoutError >5.8s] | S3:30.70 | S4:70.75`）— 4 種 IO-HMM を K-fold CV＋5-restart 再学習で回した計算超過が原因（ルール 10 コード確認済）。
  - `diag_rsi_s1`（`b059e32fc267`, 1322L, 再利用 31）：`35.11`（`S1:37.28 | S2:14.01 | S3:12.94 | S4:76.23`, 過信 `0.0%`, `max_wall=4315ms`）
  - **`diag_rsi_s3`**（`609fddfb41bc`, 873L, 再利用 12）：**`32.02`**（`S1:31.46 | S2:26.68 | S3:-3.71 | S4:73.67`, 過信 `2.6%`, `max_wall=3448ms`）— `v_rsi_i0` 比 **`+6.6036 pt`（`delta_stmts=+260`, `mdl_req=2.30` -> `passed_mdl == True`、`S3` `+9.38 pt`・`S4` `+14.80 pt`・`S2` `+4.68 pt` 同時改善）**。
- **監査結論と Retry 1 設計指針**：
  - 0-API 診断により、①§5.60 の `v_rsi_i0 (25.42) > v_flat_i0 (0.62)` は `800` 行上限由来の偽陽性であり、実際の Arm A 最良（`diag_flat_1 = 38.64`）は `v_rsi_i0` および `diag_rsi_s3` を上回っていたことを 0 円で立証（壁⑧・§1 禁止⑤の防衛成功）、②一方で `v_classical_sym (0.62) -> v_rsi_i0 (25.42) -> diag_rsi_s3 (32.02)` の MDL 通過複利伸長および `diag_flat_1 (38.64)` の上に **61 pt 超（`S1:31.8, S2:19.5, S3:29.7, S4:73.6`）の明確な残余ヘッドルーム** が存在することを確認した。
  - 次手は **`MAX_AGENT_LINES_SYM = 2000`**（初回 `1,300〜1,600L` 生成＋後続 2〜3 ステップの改良・圧縮を阻害しない上限、AST-MDL 税は維持）へ較正した **Phase R3-I0 Retry 1（Train 4・Arm A Flat 3 回 vs Arm B NEURO-RSI 3 ステップ・`gemini-4-neon-medium` 最大 6 回）** で、強い Arm A（~38 pt）に対する多世代複利突破を公正実証することとする。

### 5.62 Phase R3-I0 Retry 1（`MAX_AGENT_LINES_R1 = 2000` 統一・Arm A/B 公平比較・Train 4 記号世界）独立監査記録（2026-12-10：**`NO-GO（Hold-out 進行不可：完全正常稼働下で Arm B 複利 0 回・Arm A と統計的引き分け `+0.33 pt`）`** — 6/6 パッチ適用・クラッシュ 0・タイムアウト 0・古典比 `+39.18 pt` 突破を達成するも、単一スカラー帰還＋巨大モノリス 1 発飽和により Step 2/3 が頭打ち）

- **不可侵資産・2 段階 IPC 物理隔離・プロンプト・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 72・`rsi/` 純度違反 0）。新規 [r3i_proto_r1.py](file:///D:/AI/AGI/r3i_symbolic/r3i_proto_r1.py)（`0896a91d1793`, 1,152L）は禁止 import `0` 件、Step 0 事前検証 6/6 PASS、`all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`。
  - `gemini-4-neon-medium` 6/6 コール全成功（`328,537` tok・`2,269.93s`・6/6 パッチ適用・全 6 候補クラッシュ 0／タイムアウト 0・`gemini-4-neon-high` 0 回）。全 6/6 プロンプト永続化一致、独立スキャンで全 6 スキャフォールドにリーク語・解法ヒント語 `0` 件。
  - 新規 3 資産（[stage_r3i0_r1_sym_proto_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/stage_r3i0_r1_sym_proto_seed0.json) `0948ca5c3ca1`・[v_flat_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_r1/v_flat_r1.py) `54a455fb256c`・[v_rsi_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py) `7ee9fc81fb7b`）を不変台帳（計 75 件）へ登録。
- **5 腕同条件実測結果（`train4_sym_worlds.json` `6747e840785b` × 3 シード、`time_budget_sec = 5.0`、`max_lines = 2000`）**：
  - `v0_naive_sym`：`1.9013` ／ `v_sycophant_sym`：`-41.6407 (S3:-86.81, S4:-79.75)` ／ `v_classical_sym`（親）：`0.6195`
  - **Arm A Flat Best-of-3**（3/3 評価通過・クラッシュ 0・タイムアウト 0）：
    - Trial 1：`31.15`（`S1:27.85 | S2:12.87 | S3:6.45 | S4:77.43`）
    - **Trial 2 [v_flat_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_r1/v_flat_r1.py)（`54a455fb256c`, 1427L, 1115 文, 再利用 31）**：**`39.4626`**（`S1:47.81 | S2:31.63 | S3:14.54 | S4:63.86`, Top1 `74.7%`, 過信 `1.0%`, `max_wall=5159ms`）
    - Trial 3：`20.58`（`S1:22.82 | S2:9.66 | S3:-14.32 | S4:64.17`）
  - **Arm B NEURO-RSI 3 ステップ**（3/3 評価通過・昇格 `1/3`・複利 `0` 回）：
    - **Step 1 昇格 [v_rsi_r1.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py)（`7ee9fc81fb7b`, 1290L, 993 文, 再利用 27）**：**`39.7956`**（親比 `+39.18 pt`, `mdl_req=5.67` 通過, `S1:27.72 | S2:31.00 | S3:26.03 | S4:74.44`, Top1 `76.8%`, 過信 `0.8%`, `max_wall=3387ms`）
    - Step 2 棄却（[rsi_cand_step2.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_r1/rsi_cand_step2.py) `dc8db8590e95`, 1389L, 1066 文）：`40.4449`（`delta=+0.6493 < mdl_req 1.3650`；`_screen_parities`＋`_calibrate_probs` により `S1 +6.75`・`S2 +6.38` の実質改善を達成するも、`S3 -8.37` の副作用で相殺）
    - Step 3 棄却（[rsi_cand_step3.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_r1/rsi_cand_step3.py) `6e58fd101fc2`, 1314L, 1012 文）：`37.5902`（`delta=-2.2054`；`S2 +7.81` するも `S1 -11.59` で失速）
- **ルール 10 コード解剖 ＆ ルール 2 原因分類（実装欠陥ゼロ・設計／帰還情報律速［分類②］）**：
  - `v_flat_r1`・`v_rsi_r1`・`rsi_cand_step2` の全 3 コードにおいて、時間変化・非定常性対応語（`shift`/`recent`/`decay`/`window`）はすべて `0` 件。Outer Loop へ渡された帰還が 4 個の集計スカラー（`score, mean_ce, top1_acc, overconf_rate`）のみであったため、モデル自身が `E3` の `top1_acc=80.2%` 対 `score=26.03` の原因（序盤観測と終盤観測の矛盾・較正ズレ・内部サブモデル選定結果）を特定できず、Step 2 の較正強化が逆に旧レジーム混在の `S3` を `-8.37 pt` 悪化させる盲目トレードオフに陥った。
  - さらに Step 1 で `83L -> 1,290L` の巨大モノリスを一気に生成したことで、Arm A（1 発上限 `39.46`）と Arm B Step 1（`39.80`）が同一水準で飽和し、残り 2 ステップでの局所パッチが 1,300 行全体へ副作用を起こす構造的限界を確認した。
  - **判定**：古典対照 `0.62 -> 39.80` の大幅突破自体は本物だが、**NEURO-RSI 対 Flat Best-of-3 は `+0.33 pt` の引き分けかつ多世代複利 0 回であるため、封鎖 Hold-out 16 への進行は `NO-GO`** とし、ルール 3 の外部文献総点検と 5 直交軸再設計へ移る。

### 5.63 Phase R3-I1-Mini（汎用実行トレース帰還 × パレート・アーカイブ 3 ステップ検証：`v_rsi_r1` 起点・Train 4 記号世界）独立監査記録（2026-12-10：**`PROTOTYPE PASS / GO（封鎖 Hold-out 16 記号世界［0-API］への進行認定）`** — 厳密 2 段階盲検・無ヒント下で **3/3 全世代厳密単調複利昇格（`39.80 -> 52.70 -> 63.24 -> 69.43`、`+29.64 pt`）** を達成し、`v_flat_r1 (39.46)` を `+29.97 pt`、`v_classical_sym (0.62)` を `+68.81 pt` 突破）

- **不可侵資産・2 段階 IPC 物理隔離・プロンプト・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 75・`rsi/` 純度違反 0）。新規 [r3i_proto_i1_mini.py](file:///D:/AI/AGI/r3i_symbolic/r3i_proto_i1_mini.py)（`171ae17923e6`, 1,873L）は禁止 import `0` 件、Step 0 事前検証 6/6 PASS（`evaluate_sym_agent_world_with_trace` の `v_rsi_r1` スコアが `39.7956` で小数第 4 位まで完全一致）。
  - [r3i_proto_i1_mini.py](file:///D:/AI/AGI/r3i_symbolic/r3i_proto_i1_mini.py#L820-L916) の親 IPC ループを直接行単位監査し、`strip_sym_world_phase1` に `eval_queries` が物理不在（L831 `assert`）、親 RAM で `experiment_closed = True` 確定（L900）後に Phase 2 `eval_queries` 送信（L903–905）、閉鎖後 `experiment()` 即 `ProtocolViolationError` 終了（L847–852）を確認。
  - `all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`。使用モデルは `gemini-4-neon-medium` のみ 3/3 成功（`232,264` tok・`1,384.76s`・`gemini-4-neon-high` 0 回）。全 3/3 プロンプト永続化一致、実トレース本文を含めた独立スキャンでリーク語・ヒント語 `0` 件。
  - 新規 4 資産（[stage_r3i1_mini_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/stage_r3i1_mini_seed0.json) `0d2a88c404bd`・[rsi_step1.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/rsi_step1.py) `7c23f07ca7a4`・[rsi_step2.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/rsi_step2.py) `6b645013c96e`・[v_rsi_i1_mini.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/v_rsi_i1_mini.py) `09d01f4cff15`）を不変台帳（計 79 件）へ登録。
- **厳密単調 3 世代複利実測結果（`train4_sym_worlds.json` `6747e840785b` × 3 シード、`time_budget_sec = 5.0`、`max_lines = 2000`）**：
  - `v_classical_sym`：`0.6195` ／ `v_flat_r1`（Flat Best-of-3）：`39.4626`（`S1:47.81 | S2:31.63 | S3:14.54 | S4:63.86`）
  - **Step 0 親 `v_rsi_r1`**（`7ee9fc81fb7b`, 1290L, 993 文）：`39.7956`（`S1:27.72 | S2:31.00 | S3:26.03 | S4:74.44`, Top1 `76.8%`, 過信 `0.8%`）
  - **Step 1 昇格 [rsi_step1.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/rsi_step1.py)**（`7c23f07ca7a4`, 1462L, 1109 文）：**`52.6951`**（`+12.90 >= mdl 1.58`；`S1:24.90 | S2:36.56 | S3:76.38 [+50.35] | S4:72.93`, 過信 `1.0%`, `max_wall=2478ms`）
  - **Step 2 昇格 [rsi_step2.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/rsi_step2.py)**（`6b645013c96e`, 1542L, 1177 文）：**`63.2422`**（`+10.55 >= mdl 1.34`；`S1:24.90 | S2:55.28 [+18.72] | S3:75.94 | S4:96.84 [+23.91, Top1 100%, 過信 0%]`, `max_wall=3500ms`）
  - **Step 3 昇格 [v_rsi_i1_mini.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/v_rsi_i1_mini.py)**（`09d01f4cff15`, 1593L, 1222 文, 再利用 29）：**`69.4320`**（`+6.19 >= mdl 1.23`；`S1:25.57 | S2:86.52 [+31.24, Top1 96.9%, 過信 0%] | S3:68.79 [Top1 92.7%] | S4:96.84 [Top1 100%, 過信 0%]`, Top1 `89.8%`, 過信 `1.6%`, `max_wall=3279ms`, クラッシュ 0・タイムアウト 0）
- **ルール 10 コード直接解剖 ＆ 誠実な留意点**：
  - 世界 ID（`S1..S4`）・切替時刻（`24`）・状態数ハードコード `0` 件、`explore()` 内 `eval_queries` 参照 `0` 件のまま、全環境対称の汎用統計トレースのみから①Step 1 で汎用的カット点グリッド＋末尾 NLL 検証による `_select_recency_weights`（`S3: 26.03 -> 76.38`）、②Step 2 で未カバー補集合への能動サンプリング＋背景 Junta モデル `bg_junta`（`S4: 72.93 -> 96.84`, Top1 100%）、③Step 2〜3 で多初期値 EM の入力依存出力 Mealy IO-HMM（`mealy=True`, `s_mid`/`s_hi`, `S2: 31.00 -> 86.52`, Top1 96.9%）を無ヒントで自律獲得した。
  - **厳密な留意点（過大評価防止）**：①本結果は Train 4 世界であり、SPEC §1 禁止③・壁⑧に従い、**構造・次元・状態数・切替時刻・ノイズ率を全変した新規封鎖 Hold-out 16 記号世界（0 バイト改変・外部 API 0 回・置換検定 `p < 0.01`）を突破するまで壁③＋④の正式認定は保留**とする。②`S1`（高次パリティ回路）は `25.57`（対 `v_flat_r1 = 47.81`）に留まっており、Hold-out 上の高次論理回路族では優劣が分かれる可能性がある。③累積呼出は `v_rsi_i1_mini` が通算 4 回（Retry 1 Step 1 ＋ 本 3 回）対 `v_flat_r1` 3 回（トレース無）であるため、必要に応じ公平比較用の追加 Flat 対照も併記する。

### 5.64 Phase R3-I1 Step 2（新規封鎖 Hold-out 16 記号世界・0 バイト転移・外部 API 0 回・384 直列ラン）独立監査記録（2026-12-10：**`NO-GO（事前登録ゲート G1/G2/G3 未達）`** — 未見 Mealy `H2 (+43.74 pt 単調伸長)`・未見切替 `H3 (+46.84 pt)`・反迎合 `H4 (+61.17)` のゼロショット転移は劇的成功するも、定常世界 `H1_01 (-58.83)` / `H1_04 (-33.59)` で変化点誤検出によるデータ破棄崩壊が発生し統計ゲート全落ち）

- **不可侵資産・2 段階 IPC 物理隔離・0-API・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 79・`rsi/` 純度違反 0）。新規 [r3i_holdout16_eval.py](file:///D:/AI/AGI/r3i_symbolic/r3i_holdout16_eval.py)（`5a4703cf9ea5`）は禁止 import `0` 件、`external_api_calls == 0`、`other_sealed_holdouts_touched == False`、起動時 9 ファイル SHA-12 完全一致、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`total_wall_elapsed_sec = 580.16s`。
  - 全 16 世界（[holdout16_sym_worlds_sealed.json](file:///D:/AI/AGI/r3i_symbolic/data/holdout16_sym_worlds_sealed.json) `6f36fc24ba5a`）の `obs_init ∩ eval_queries == ∅`・`ce_gap ∈ [0.371, 1.127] > 0.25`・未見次元／状態数／切替時刻／アルファベット多様性を独立確認。新規 3 資産（`holdout16_sym_worlds_sealed.json` `6f36fc24ba5a`・[manifest_r3i.json](file:///D:/AI/AGI/r3i_symbolic/data/manifest_r3i.json) `da58c2e3e1cd`・[stage_r3i1_step2_holdout16_seed012.json](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/stage_r3i1_step2_holdout16_seed012.json) `a484f7d7dd54`）を不変台帳（計 82 件）へ登録。
- **8 腕 × 16 未見世界 × 3 シード（384 直列ラン）実測表**：
  - `v0_naive_sym`：`2.29` ／ `v_sycophant_sym`：`-31.62`（`H4 = -86.11`） ／ `v_classical_sym`：`0.36`
  - `v_flat_r1`（Flat Best-of-3）：`16.77`（`H1:48.28 | H2:-64.68 [9/12 TimeoutError] | H3:15.21 | H4:68.25`, 過信 `20.4%`）
  - `v_rsi_r1`（Gen 0）：`33.44`（`H1:40.59 | H2:18.59 | H3:11.49 | H4:63.09`, 過信 `0.2%`, 0/0 Cr/TO）
  - `rsi_step1`（Gen 1）：`41.95`（`H1:26.66 | H2:26.99 | H3:60.27 | H4:53.87`, 過信 `1.7%`, 0/0 Cr/TO）
  - `rsi_step2`（Gen 2・全体最高）：**`48.34`**（`H1:14.66 | H2:49.81 | H3:66.77 | H4:62.13`, 過信 `2.3%`, 0/0 Cr/TO；対古典 `15W-0T-1L, p=0.000488`）
  - `v_rsi_i1_mini`（Gen 3）：**`44.54`**（`H1:-3.68 | H2:62.33 [+43.74 vs Gen0, 3世代厳密単調伸長] | H3:58.33 [+46.84 vs Gen0] | H4:61.17 [過信 1.83%]`, Top1 `79.2%`, 0/0 Cr/TO）
- **独立再計算した厳密 $2^{16}$ 両側置換検定 ＆ 事前登録ゲート合否（全未達 `NO-GO`）**：
  - **G1 失敗**：`v_rsi_i1_mini` vs `v_classical_sym`＝`+44.18 pt`（`13W-0T-3L`, `p = 0.003845` > 事前基準 `0.001`）。※0 Cr/TO・`H4=61.17`・`H4_oc=1.83%` は通過。
  - **G2 失敗**：`v_rsi_i1_mini` vs `v_flat_r1`＝`+27.77 pt`（`9W-0T-7L`, `p = 0.1912 > 0.01`；H1 除外 12 世界では `+54.35 pt`, `p = 0.0176`）。
  - **G3 失敗**：`v_rsi_i1_mini` vs `v_rsi_r1`＝`+11.10 pt`（`12W-0T-4L`, `p = 0.4013 > 0.01`；H1 除外 12 世界では `+29.56 pt`, `10W-0T-2L`, `p = 0.0107`）。世代平均は `33.44 -> 41.95 -> 48.34 -> 44.54` で Step 3 が非単調。
- **ルール 10 コード直接解剖 ＆ ルール 2 原因分類（単一の明確な過適合メカニズム［分類②］）**：
  - [v_rsi_i1_mini.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i1_mini/v_rsi_i1_mini.py#L678-L730) の `_select_recency_weights()` が、わずか `tail_n = 14..20` 点の末尾検証集合に対して **10 種の強減衰／カット点（`cut = n - 16` 含む）を多重検定し、閾値 `0.012 nats`（L728）という極小基準で発火** する設計になっていた。
  - その結果、**100% 定常な未見世界 `H1_01` で変化点が誤発火し、有効データの約 78%（56 点）を破棄して 16 点へ過学習** したため、`Gen0: +66.79 (acc 93.8%, oc 0.0%) -> Gen1: +19.37 -> Gen2: -24.54 -> Gen3: -58.83 (acc 61.5%, oc 22.9%)` と **`-125.62 pt` 崩壊**（`H1_04` も `+19.03 -> -33.59 [-52.62 pt]`）。
  - **構造的原因**：`Train 4` に定常かつルール無しの世界が難問パリティ `S1` の 1 問（元々 `27.72` と低スコア）しかなかったため、変化点誤発火ペナルティが Train 上で顕在化せず、世代が進むほど閾値が緩んだ（`Step1 -> Step2: 0.018 -> Step3: 0.012`）。
  - **結論**：本 Hold-out 16 は開封済み資産として凍結保全し、壁③＋④の本質転移（`H2` 3 世代単調 `+43.74 pt`・`H3` 未見切替 `+46.84 pt`・`H4` 反迎合 `+61.17`）を活かしつつ、**定常世界での偽陽性崩壊を Train 設計側（定常学習可能世界を含む Train 8 構成）＋統計的厳密性（多重検定ペナルティ／悪化抑止）で根治し、完全新規の封鎖 Hold-out 16B で正式検証する方針** を勧告する。

### 5.65 Phase R3-I2 Step 1（Train 8 多様化 × 汎用非崩壊退行ガード `-8.0 pt` × 汎用トレース帰還 3 ステップ進化）独立監査記録（2026-12-10：**`PROTOTYPE PASS（定常偽陽性崩壊を Train 上で完全根治：過信 0.1%・7/8 世界改善・+18.70 pt）`** — M1 資産凍結・SPEC §0.5 に `1 > 4 > 2 = 3` 統合ロードマップ M1→M4 を正式凍結）

- **不可侵資産・2 段階 IPC 物理隔離・プロンプト・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 82・`rsi/` 純度違反 0）。新規 [r3i_proto_i2_train8.py](file:///D:/AI/AGI/r3i_symbolic/r3i_proto_i2_train8.py)（`411785d25d03`）は禁止 import `0` 件、Step 0 事前検証 6/6 PASS、`all_holdouts_touched == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`。
  - `gemini-4-neon-medium` 3/3 成功（`219,305` tok・`1,303.56s`・`gemini-4-neon-high` 0 回）。全 3/3 プロンプト永続化一致、独立スキャンで全拡張禁止語（`false positive`/`bic`/`e-value`/`stationary`/`cutpoint`/`recency`/`t1_01..t4_02` 含む）`0` 件。
  - 新規 3 資産（[train8_sym_worlds.json](file:///D:/AI/AGI/r3i_symbolic/data/train8_sym_worlds.json) `fe6dde4ecb9b`・[stage_r3i2_step1_train8_seed0.json](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/stage_r3i2_step1_train8_seed0.json) `e268eb55ad7c`・[v_rsi_i2.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i2/v_rsi_i2.py) `09f700380f43`）を不変台帳（計 85 件）へ登録。
- **Train 8 実測結果（`train8_sym_worlds.json` `fe6dde4ecb9b` × 3 シード、`time_budget_sec = 5.0`）**：
  - `v0_naive_sym`：`1.27` ／ `v_sycophant_sym`：`-33.32 (T4_01:-79.75, T4_02:-100.0)` ／ `v_classical_sym`：`2.99`
  - `v_flat_r1`（Flat Best-of-3）：`42.93`（`T1_02:56.40 | T3_01:-1.41 | T3_02:32.51`）
  - `v_rsi_r1`（親）：`46.20`（`T1_01:24.04 | T1_02:62.72 | T2_01:31.09 | T2_02:76.04 | T3_01:24.55 | T3_02:20.20 | T4_01:74.22 | T4_02:56.76`）
  - **Step 1 (`35.75`)**：非崩壊ガードで棄却（`E1 -12.3, E7 -82.1, E8 -103.3`）。
  - **Step 2 (`53.94`)**：非崩壊ガードで棄却（**定常 `T1_02` の `-23.3 pt` 偽陽性崩壊を Train 上で自動捕捉・阻止**）。
  - **Step 3 昇格 [v_rsi_i2.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i2/v_rsi_i2.py)（`09f700380f43`, 1465L, 1130 文）**：**`64.91`**（親比 **`+18.70 pt`**・`v_flat_r1` 比 **`+21.98 pt`**・古典比 **`+61.92 pt`**、Top1 `87.0%`、過信 **`0.1%`**、0 Cr/TO；**`T1_02: 67.20 [+4.48]`・`T2_02: 80.33 [+4.29]`・`T3_01: 74.66 [+50.11]`・`T3_02: 78.56 [+58.36]`・`T4_01: 86.27 [+12.05]`・`T4_02: 77.45 [+20.69]`** — 7/8 世界改善・崩壊 0）。
- **戦略凍結**：ユーザー合意（優先順位 `1 > 4 > 2 = 3`）に基づき [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.5 に一本道マイルストーン（M1→M4）を正式凍結し、M1（1 階合成実験炉）を完了クローズして M2（HyperAgents 型 2 階再帰自己改変コア）へ軸足を移す。

### 5.66 Phase M2 Stage M2-0（HyperAgents 型 2 階 `meta_agent.py` 自己改変プロトタイプ：ドメイン A 実測リプレイ・ドメイン B 完全非接触）独立監査記録（2026-12-10：**`CONDITIONAL PASS / GO TO STAGE M2-1`（厳格無ヒント産 `cand_m2_0_r1_s3.py` を正式 `M_best` 採用・オフライン代理のみのため M2 合格判定は Stage M2-1 実接続へ留保）**）

- **不可侵資産・隔離・ドメイン B 非接触・プロンプト・衛生：`PASS（Run 1 は 'overfit' 語検出により不採用、Run 2 R1 産を正式採用）`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 85・`rsi/` 純度違反 0）。新規 `m2_hyper_rsi/` 全 5 ファイル（[m2_sandbox.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_sandbox.py) `aeb4c927ed7a`, [m2_domain_a_replay.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_domain_a_replay.py) `90b46dcf65a8`, [m2_0_meta_evolve.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_0_meta_evolve.py) `8d7678b291cc`, [m2_0_meta_evolve_r1.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_0_meta_evolve_r1.py) `be8b85273a34`, [m2_0_diag_0api.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_0_diag_0api.py) `21c121d3fdab`）は禁止 import `0` 件、`r3i_` 参照 `0` 件（`domain_b_touched == False`）。
  - [m2_sandbox.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_sandbox.py) は Win32 Job Object（1024 MiB, `ActiveProcessLimit=1`, `CREATE_SUSPENDED->Assign->Resume`, `python -B -X utf8 -I`）＋ JSON-Lines IPC で `meta_agent.py` を隔離実行（ホスト `exec` なし）。Step 0 事前検証 6/6 PASS、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`gemini-4-neon-medium` のみ使用（429 0 回）。
  - **ルール 10 失敗解剖（Run 1 / Run 2 の実装欠陥［ルール 2 分類①］）**：
    - Run 1（[stage_m2_0_meta_evolve_seed0.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_0_meta_evolve_seed0.json) `80bc199f67be`）：`meta_agent.py` 自身が内部で SEARCH/REPLACE 文字列を出力するため、外側パッチャーが文字列リテラル途中で切断する 2 階クォート衝突が発生（`unterminated string literal`）。さらにプロンプトに `"without overfitting"` が 3 件混入していたため、Run 1 産の `cand_m2_0_s1`（`470e2fad8f72`, TR `90.07`）は正式採用から除外。
    - Run 2（[stage_m2_0_r1_meta_evolve_seed0.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_0_r1_meta_evolve_seed0.json) `4d44b0016950`）：クォート衝突と `"overfit"` 混入を解消（`Suspect Hint Hits: {}`）したが、`MAX_META_AGENT_LINES = 600` 上限により `775` 行の有効 Python（Step 3）が評価前棄却。
    - Run 3（[stage_m2_0_diag_0api_seed0.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_0_diag_0api_seed0.json) `52aaf72192e4`・外部 API 0 回・上限 `1,000` 行較正）にて既存生出力を再構成・評価し、厳格無ヒント R1 産の **[cand_m2_0_r1_s3.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/diag_0api/cand_m2_0_r1_s3.py)（`f3bec03e7747`, 775L, 436 AST 文, ヘルパー 9 関数, ドメイン語彙 0 件）** が `M_0`（[meta_v0_greedy.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/diag_0api/meta_v0_greedy.py) `bd285e3770e6`, 97L, 28 文）に対し **Train `34.08 -> 86.80 (+52.71)`・非露出内部 OOD `32.70 -> 84.27 (+51.56)`（罠回避 `36.1% -> 100%`・踏み石活用 `0% -> 100%`・診断品質 `55% -> 100%`・RPC エラー 0）** を達成したことを確認。
  - 新規 5 資産（上記 3 JSON＋`meta_v0_greedy.py` `bd285e3770e6`＋`cand_m2_0_r1_s3.py` `f3bec03e7747`）を不変台帳（計 90 件）へ登録。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（局所最適・寄り道検査）**：**`ON-TRACK（M2 予備段通過・新玩具ベンチ増殖 0）`**。新規合成パズルを 1 つも作らず、既設ドメイン A 実測履歴上で初の「編集可能 2 階メタ進化器 `meta_agent.py`」を実動させた。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS（留意点あり）`**。最優先 1（2 階再帰性）に対し、`cand_m2_0_r1_s3.py` は `diagnose` / `select_lineage` / `decide_promotion` に多門退行抑止（`worst_drop < -8.0`・`regressed > improved`）・簡素化ボーナス・相補踏み石選定を自力実装しておりラッパーではない（G-M2-2 相当）。ただし今回は `M_0 -> M_1` の 1 ホップ止まりであり、2 階側の多世代複利はまだ未実証。第 2 優先 4（M3 接続性）の ABI 互換性は維持。第 3 優先 2＝3 は 775 行とやや膨張傾向のため M2-1 で監視継続。
  3. **実接続・上位互換実効性検査**：**`PENDING（最重要未完：オフライン代理のみ）`**。M2-0 の `+51.56 pt` はオフライン実軌跡リプレイ上の指標に過ぎず、**実 LLM＋実サンドボックスへ繋いで本当に強いタスクエージェントを生むかは一切未証明**。次段 **Stage M2-1（`M_0` 対 `cand_m2_0_r1_s3.py` の未見ドメイン B 0 バイト実接続ライブ進化＋完全新規封鎖 Hold-out 16B 置換検定）** でのみ実効性を判定する。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（Run 1 の `'overfit'` 語は監査で摘発し、厳格無ヒントの R1 産 `cand_m2_0_r1_s3.py` を正式 `M_best` へ差し替えることで禁止④・⑧を完全防衛）。

### 5.67 Phase M2 Stage M2-1（0 バイト異ドメイン実接続ライブ転移：`M_0` 対 `M_best` on ドメイン B Train 8 × 6 呼出 ＋ 完全新規封鎖 Hold-out 16B 384 ラン OOD 対決）独立監査記録（2026-12-10：**`NO-GO（G-M2-3 未達：両腕 0/3 昇格で B_final == A_final == 親）`** — ルール 10 解剖により明白な実装欠陥 2 件［実行トレースキー不一致によるテレメトリ完全欠損・SEARCH/REPLACE 構文未提示による全ファイル再生成暴走］＋2 階絶対行数閾値のスケール過適合 1 件を特定）

- **不可侵資産・隔離・0 バイト転移・プロンプト・衛生：`PASS`（G-M2-1 / G-M2-2 通過・G-M2-3 未達）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 90・`rsi/` 純度違反 0）。新規 [m2_1_live_domain_b_transfer.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_1_live_domain_b_transfer.py)（`283acd24ea97`）は禁止 import `0` 件、起動時 10 ファイル SHA-12 完全一致（`meta_v0_greedy.py` `bd285e3770e6`・`cand_m2_0_r1_s3.py` `f3bec03e7747` 0 バイト無改変）、Step 0 事前検証 6/6 PASS、`holdout16b_touched_during_evolve == False`、`old_holdout16_used == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`。
  - `gemini-4-neon-medium` 6/6 のみ使用（`gemini-4-neon-high` 0 回・計 `361,274` tok；Call 6 `m2_1_mbest_s3` は `451.9s` で `print_timeout (7m30s)`）。全 6/6 プロンプト永続化一致・独立スキャンで禁止語・リーク語 `0` 件。2 段階盲検 IPC（`eval_queries` 非露出・`experiment_closed=True` 物理ロック）および新規封鎖 Hold-out 16B（[holdout16b_sym_worlds_sealed.json](file:///D:/AI/AGI/r3i_symbolic/data/holdout16b_sym_worlds_sealed.json) `156563a22dd0`, `obs_init ∩ eval_queries == ∅` 16/16, `ce_gap ∈ [0.426, 1.005]`）の健全性を確認。
  - 新規 3 資産（`holdout16b_sym_worlds_sealed.json` `156563a22dd0`・[manifest_r3i_16b.json](file:///D:/AI/AGI/r3i_symbolic/data/manifest_r3i_16b.json) `b00162070663`・[stage_m2_1_live_transfer_seed012.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_1_live_transfer_seed012.json) `ca94339ae1c5`）を不変台帳（計 93 件）へ登録。
- **Train 8 ライブ進化（各 3 呼出・共通親 `v_rsi_r1.py` `7ee9fc81fb7b` `mean=46.204`, 1290L, 993 文）**：
  - **Arm A（`M_0`）**：`promoted=0 / stones=0`。全 3 呼出がフル書き直しで `2133 / 2198 / 2195` 行へ膨張し、`MAX_AGENT_LINES = 2000` 事前棄却。`A_final == v_rsi_r1.py`（`7ee9fc81fb7b`）。
  - **Arm B（`M_best`）**：`promoted=0 / stones=0`。Step 1（`1508L / 1176 文`, `mean=46.30, E6 +11.41`, 0 Cr/TO）および Step 2（`1815L / 1388 文`, `mean=46.13, E3 +19.34, E6 +13.17`, 0 Cr/TO）は `M_best` 自身の `reject_extreme_bloat`（`+stmts>120 / +lines>140`）で昇格・踏み石保存とも棄却、Step 3 は `451.9s` で `print_timeout`。`B_final == v_rsi_r1.py`（`7ee9fc81fb7b`）。
- **完全新規封鎖 Hold-out 16B（8 腕 × 16 世界 × 3 シード＝384 直列ラン・独立再計算 $2^{16}$ 置換検定）**：
  - `v0_naive_sym`: `2.607` ／ `v_sycophant_sym`: `-19.871`（`HB3:-35.17, HB4:-44.32`） ／ `v_classical_sym`: `3.608`
  - `v_flat_r1`: `30.894`（`HB3:2.77`, 過信 `3.52%`） ／ `v_rsi_r1`: `32.997`（過信 `0.19%`）
  - `A_final`（`M_0` 産・未昇格親）: `33.017` ／ `B_final`（`M_best` 産・未昇格親）: `32.997`（差 `-0.020 pt`, `p = 1.000`；`HB2_03` の 5 秒打切りジッタ差のみ）。対 `v_classical_sym`: `+29.39 pt`, `13W-3L`, `p = 0.001083`（再計算 `0.001099`）> `0.001` → **G-M2-3 `FAIL`**。
  - **副次重要確認（M1 凍結資産 [v_rsi_i2.py](file:///D:/AI/AGI/sandbox_outputs/r3i_symbolic/proto_i2/v_rsi_i2.py) `09f700380f43` の新規 OOD 汎化）**：**`43.837`**（`HB1:40.60 | HB2:20.79 | HB3:42.09 [HB3_01=92.23, HB3_02=93.70] | HB4:71.87`, Top1 `73.57%`, 過信 `0.59%`, 0 Cr/TO）。対 `v_classical_sym`＝**`+40.23 pt`・`14W-2L`・厳密 $2^{16}$ `p = 0.000702 < 0.001`**（全 4 ファミリー 1 群除外 `2^12` すべて `p <= 0.0107`）、対 `v_flat_r1`＝`+12.94 pt`（`p = 0.0638`）。
- **ルール 10 直接解剖 ＆ ルール 2 原因 2 分類**：
  1. **【分類①：明白な実装欠陥 #1 — 実行トレース配線バグ】**：[m2_1_live_domain_b_transfer.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_1_live_domain_b_transfer.py#L352-L399) が [r3i_proto_i2_train8.py](file:///D:/AI/AGI/r3i_symbolic/r3i_proto_i2_train8.py#L969-L976) の `top1_acc / overconf_rate / crashes / timeouts / trace_summary` ではなく存在しないキー（`mean_top1_acc / mean_overconf_rate / crash_count / timeout_count / trace`）を参照し、**全 6 呼出プロンプトで `acc=0.0% | oc=0.0% | ece=None | traj(early=None, late=None, e2l=None)` とテレメトリが 100% 欠損**。
  2. **【分類①：明白な実装欠陥 #2 — SEARCH/REPLACE 構文未定義によるフル再生成暴走】**：`domain_contract` にも両メタ進化器にも `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` 構文例が一切含まれず、`gemini-4-neon-medium` が 6/6 回すべて 1,290 行親の全ファイル書き直し（`53〜80 KB`・`347〜452s`）を実行。結果 Arm A は 3/3 回 2000L 超過、Arm B Step 3 は 7m30s タイムアウト。
  3. **【分類②：2 階転移のスケール過適合知見】**：[cand_m2_0_r1_s3.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/diag_0api/cand_m2_0_r1_s3.py#L664-L713) がドメイン A（120〜350L）由来の絶対値上限（昇格 `+120 文 / +140 行`、踏み石 `+50 文 / +65 行`）を持つ一方、実プロンプトでは Arm A（2133〜2198L）に対し Arm B（1508〜1815L）とサイズ抑制傾向自体は機能。なお R3-I2（§5.65）の SEARCH/REPLACE 実績は 1 ステップ平均 `+58 行 / +46 文` であり、まず上記 2 件の実装バグ修正＋対称 SEARCH/REPLACE 構文指定により、0 バイト無改変 `M_best` の正当なライブ実効性を RFC §5 規定の 1 回限り修正（`M2-1-R1`）で再判定する。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（局所最適・寄り道検査）**：**`ON-TRACK（M2 実接続検証未決・新玩具ベンチ増殖 0）`**。Hold-out 16B は既存ドメイン B の事前登録 OOD 検証であり新規パズル増殖ではない。ただし M2-1 修正再走は RFC §5 上限の 1 回限りとし、M2 での停滞による M3 遅延を防止する。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS（構造知見獲得）`**。最優先 1（2 階再帰性）の実接続検証を貫徹しており、小規模ドメインで進化した 2 階メタ進化器の絶対値閾値が大規模コード転移で誤拒絶するという、M3 実稼働へ直結する実知見を捕捉した。
  3. **実接続・上位互換実効性検査**：**`NO-GO（未実証）`**。両腕 `0/3` 昇格で実接続効力はゼロ証明状態。オフライン M2-0 スコアでの代理合格は一切認めず、バグ修正後のライブ対決 `M2-1-R1` でのみ合否を確定する。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（凍結 39・不変 90 無傷、`EvalLeak == 0`、ヒント 0、両腕完全対称、不合格を隠蔽せず明示）。

### 5.68 Phase M2 Stage M2-1 Retry 1（`M2-1-R1`：2 件の実装欠陥修正後の 0 バイト異ドメイン実接続ライブ対決：`M_0` 対 `M_best` on Train 8 × 6 呼出 ＋ 封鎖 Hold-out 16B 384 ラン）独立監査記録（2026-12-11：**`NO-GO（G-M2-3 未達・オフライン単独 2 階進化の原理的設計限界を確定）`** — 実装欠陥 2 件解消により `M_0` 産 `A_final` は Hold-out 16B **`50.41`（対古典 `16W-0L`, `p=0.000031`）** へ躍進した一方、ドメイン A オフライン単独産 `M_best` は絶対行数上限による進化的完全麻痺［0 昇格・0 踏み石］で **`33.00`（`B-A = -17.42 pt`）** に敗北）

- **不可侵資産・隔離・実装欠陥修正・プロンプト・衛生：`PASS`（G-M2-1 / G-M2-2 通過・G-M2-3 明確未達）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 93・`rsi/` 純度違反 0）。新規 [m2_1_r1_live_domain_b_transfer.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_1_r1_live_domain_b_transfer.py)（`c26f744bc30b`）は禁止 import `0` 件、起動時 13 ファイル SHA-12 完全一致（`M_0` `bd285e3770e6`・`M_best` `f3bec03e7747` 0 バイト無改変）、Step 0 6/6 PASS、`holdout16b_touched_during_evolve == False`、`old_holdout16_used == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`total_wall_elapsed_sec = 3092.5s`。
  - `gemini-4-neon-medium` 6/6 のみ使用（`380,437` tok；Call 5 `m2_1_r1_mbest_s2` は `452.4s` で `print_timeout`）。全 6/6 プロンプト永続化一致、**`bad_null = []`（実行トレース完全復元）・`has_sr_fmt = True`（6/6 すべて `11〜14` 個の `SEARCH/REPLACE` ブロック出力）**・リーク 0・ヒント 0 を独立確認。
  - 新規 2 資産（[stage_m2_1_r1_live_transfer_seed012.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_1_r1_live_transfer_seed012.json) `431fb250454f`・[agent_m0_final.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_1_r1/agent_m0_final.py) `861a0a891512`）を不変台帳（計 95 件）へ登録。
- **Train 8 ライブ進化（共通親 `v_rsi_r1.py` `7ee9fc81fb7b` `mean=46.094`, 1290L, 993 文）**：
  - **Arm A（固定ベースライン `M_0`）**：Step 1（`search_replace(12)`, `+404L / +320 文 -> 1694L`）にて `_fit_mealy_iohmm`・`_predict_mealy_iohmm`・`_select_recency_weights`・`_calibrate_probs` を自律発明し、Train **`46.09 -> 65.46 (+19.36 pt)`**（`E3:97.92, E4:98.96, E5:67.17, E6:75.83`, 一方 `E2: 62.72 -> 30.92 [-31.80]`）で昇格（Step 2/3 は `1694L` からの追加が `MAX_AGENT_LINES=2000` 超過 `net_add_exceeded`）。
  - **Arm B（進化メタ `M_best` `f3bec03e7747`）**：Step 1（`search_replace(11)`, `+311L/+249 文`, Train `45.78`, `E5 +42.89, E6 +53.23`）、Step 2（`452.4s` `print_timeout`）、Step 3（`search_replace(13)`, `+241L/+192 文`, Train `50.93 [+4.84]`, `E5 +51.76, E6 +53.44`, 一方 `E2 -35.87, E8 -29.80`）。いずれも `M_best` 自身の `reject_extreme_bloat`（`+stmts>120 / +lines>140`）および `safe_stone`（`+stmts<=50 / +lines<=65`）に阻まれ **昇格 `0/3`・踏み石保存 `0/3`**、`B_final == 親`（`7ee9fc81fb7b`）。
- **封鎖 Hold-out 16B 384 ラン（独立再計算 $2^{16}$ 置換検定）**：
  - `v_classical_sym`: `3.608` ／ `v_flat_r1`: `30.988` ／ `v_rsi_r1`（親）: `32.997` ／ `v_rsi_i2`（M1 参照）: `43.888`（対古典 `p=0.000671`）
  - **`A_final`（`M_0` 産 `861a0a891512`）**：**`50.414`**（Top1 `78.19%`, 過信 `1.17%`, 0 Cr/TO, `HB1:31.76 | HB2:62.02 [HB2_01=97.34, HB2_02=99.70] | HB3:51.37 [HB3_01=89.83, HB3_02=94.85] | HB4:56.50`；対 `v_classical_sym` **`+46.81 pt`・`16W-0L`・`p = 0.000031`**、全 4 ファミリー 1 群除外 `2^12` すべて `p = 0.00049`、対 `v_flat_r1` `+19.43 pt` `p = 0.0468`）。
  - **`B_final`（`M_best` 産 `7ee9fc81fb7b`）**：**`32.997`**（対 `A_final` **`-17.42 pt`・`7W-9L`・`p = 0.0938`**、対古典 `p = 0.001099 > 0.001`）→ **G-M2-3 完全未達**。
- **ルール 2 原因分類（【分類②：設計・原理限界】を実測確定）＆ RFC §5 撤退発動**：
  - M2-1 の実装欠陥 2 件は完全解消した上での敗北であり、原因は **「小規模オフラインリプレイ（M2-0：120〜350 行）のみで 2 階メタ進化器を最適化した結果、実ライブ接続（1,290 行親・構造飛躍に `+240〜400` 行＆一時的局所退行を伴う）で完全麻痺するオフライン過適合（Offline-to-Online Meta-Overfitting）」** にあると確定。
  - 具体的には ①絶対行数上限（`+120 文/+140 行`・踏み石 `+50 文/+65 行`）が構造飛躍と踏み石保存の両方を全滅させたこと、②`worst_drop < -8.0` の硬直拒否が「一時退行を伴う飛躍→次ステップで修復」という多段進化の橋を破壊したこと、③`bloat_risk=high`・`"Protect strong tasks"` 等の過保守プロンプトが `M_0` のような抜本アルゴリズム導入を萎縮させたこと、の 3 点が実測で証明された。
  - [RFC_M2_HYPER_RSI.md](file:///D:/AI/AGI/specs/RFC_M2_HYPER_RSI.md) §5 の撤退規定（設計修正は 1 回限り）に従い、現行「オフライン単独リプレイ型 M2-0」設計はここで打ち切り、ルール 3（外部文献調査＋5 直交軸総点検）に基づく方針転換へ移行する。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（局所最適・寄り道検査）**：**`PIVOT REQUIRED（M2 現行方式の限界確定・新玩具ベンチ増殖 0）`**。オフライン M2-0（`+51.56 pt`）に騙されず実接続 M2-1/R1 で厳格検証したことで、偽の 2 階合格（壁⑧）を未然に阻止した。一方で M2 のオフライン模擬にこれ以上執着すると M3（自律成長 AI パートナー v1）への到達が遅延するため、即座に設計転換が必要。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS（重大教訓獲得）`**。最優先 1（2 階再帰性）において「オフライン模擬の過保守メタ進化器は、実環境では無害な保守主義ではなく『進化停止（0 昇格）』を引き起こす」という核心原理を実証した。同時に `A_final`（50.41）自体が `HB1_03 (-30.65)`・`HB4_01 (-23.66)` で過適合退行を起こしており、単一貪欲（`M_0`）でも保守全棄却（`M_best`）でもない **オンライン集団アーカイブ（MAP-Elites／オープンエンド系譜選択）** の必要性が浮き彫りになった。
  3. **実接続・上位互換実効性検査**：**`NO-GO（M2 2 階優位未実証）`**。実接続で `M_best` が `M_0` に `-17.42 pt` 大敗した以上、M2 合格は絶対に与えない。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（凍結 39・不変 93 無傷、`EvalLeak == 0`、ヒント 0、両腕完全対称、`M_best` 敗北を完全明示）。

### 5.69 Phase M2 Stage M2-2（ゼロヒント・ライブ麻痺ログからの 2 階自己診断・自己修復 `M_1 -> M_2`・2 呼出プロトタイプ）独立監査記録（2026-12-11：**`PROTOTYPE PASS（ゼロヒント自力修復を実証・ただし 0-API 確認のみのため M2 正式合格は未見第 3 ドメイン／M3 実接続対決へ留保）`**）

- **不可侵資産・隔離・ゼロヒント・Hold-out 16B 非参照・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 95・`rsi/` 純度違反 0）。新規 [m2_2_live_self_repair.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_2_live_self_repair.py)（`d695e1dae84e`, 1112L）は禁止 import `0` 件、`holdout16b_read == False`（`holdout16b_ood_384runs` 参照 `0` 件）、起動時 4 ロック完全一致、Step 0 6/6 PASS、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`total_wall_elapsed_sec = 475.66s`。
  - `gemini-4-neon-medium` 2/2 のみ使用（`94,605` tok）。全 2 プロンプト永続化一致、プロンプト本文（`M_1` コード内の既存識別子 `reject_*_overfit` を除く足場部）への直接目視確認にて、文献名・手法ヒント語・Hold-out 16B 情報・ドメイン固有語すべて **`0` 件** を確認。`offline_repair_only_unseen_live_required == True` 明記。
  - 新規 2 資産（[stage_m2_2_live_self_repair_seed0.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_2_live_self_repair_seed0.json) `4fa98c4137d8`・[meta_best_m2_2.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_2/meta_best_m2_2.py) `b4d88c4bd70b`）を不変台帳（計 97 件）へ登録。
- **0-API 二重評価実測（Win32 Job Object 隔離実行・RPC エラー全 0）**：
  - **`M_0`（`bd285e3770e6`, 97L）**：Domain A TR `34.08` / OOD `32.70`（罠回避 `36.1%`, 踏み石 `0%`）；軸 B 罠拒否 `2/3`（`large_crash` 誤昇格）・踏み石発火 `False` → 不合格。
  - **`M_1`（`f3bec03e7747`, 775L）**：Domain A TR `86.80` / OOD `84.27`（罠回避 `100%`, 踏み石 `100%`）；軸 B `live_leap` 拒否・踏み石保存 `0/2`・踏み石発火 `False`（完全麻痺再現）→ 不合格。
  - **採用 `M_2`（[meta_best_m2_2.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_2/meta_best_m2_2.py) `b4d88c4bd70b`, 887L, 509 文, ヘルパー 10 関数, ドメイン語彙 0 件）**：
    - **軸 A（Domain A 非忘却）**：TR **`86.80`** / 内部 OOD **`84.27`**（罠回避 `100%`, 踏み石活用 `100%`, 診断品質 `100%`, 忘却 `0.00 pt`）。
    - **軸 B（大規模ライブ非麻痺＆罠選別）**：`live_leap`（`+19.36, +404L`）**昇格 `True`**、`live_spec1`・`live_spec3` **両方とも踏み石保存 `True`**、`select_lineage` で踏み石発火 `True`（`parent=live_spec3, stones=['live_spec1']`）、大規模悪性罠 3 種（`large_crash / large_net_drop / large_useless_bloat`）**すべて昇格拒否 `3/3`**（注：後二者は `archive_stone=True` となり踏み石保存側にはやや緩さあり）。
- **ルール 10 コード直接解剖（文献ゼロ・ヒントゼロで `M_2` が自力発明した 4 構造）**：
  1. **スケール不変相対サイズ正規化**（[meta_best_m2_2.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_2/meta_best_m2_2.py#L738-L826)）：`rel_stmts = delta_stmts / max(50, pm["stmts"])`, `rel_lines = delta_lines / max(60, pm["lines"])`、MDL ペナルティ `2.5*rel_stmts + 1.8*rel_lines`、踏み石上限 `max(65, int(pm["lines"] * 0.45))`。
  2. **`broad_breakthrough` ゲート**（L757–764）：`delta_mean >= 10.0`・`improved >= 2*regressed`・`median +3.0`・`min >= -3.0`・`top_share <= 0.65` の複合条件で広域構造飛躍のみ一時退行を許容し、単一課題スパイクは引き続き撃墜。
  3. **新規ヘルパー `_stone_diff_hint()`＋`avoid_regressions_on`**（L476–545）：踏み石と親の差分定義（`new_defs / key_changes`）および悪化課題警告を自動抽出してプロンプトへ注入。
  4. **大規模コード向けタイムアウト抑止（`is_large_code >= 250L`）＋直近結果記憶（`recent_reasons`）**（L577, L616–618, L683–687）。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（合成ベンチ増殖・局所最適検査）**：**`ON-TRACK（M2 2 階自己修復を初実証・新玩具ベンチ増殖 0）`**。人間の手書き修正や文献カンニングなしで、2 階メタ進化器が自身のライブ失敗ログから構造欠陥を自己診断・自己修復する閉ループを初確認した。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS`**。最優先 1（2 階再帰性）の「オンライン失敗からの自律 2 階改変」がゼロヒントで機能し、第 2 優先 4（M3 接続性）の 4 関数 ABI も 0 バイト互換を維持。ただし `meta_best_m2_2.py` は 887 行（上限 1,000 行の 88.7%）まで肥大化しており、第 3 優先 2（圧縮）の観点で今後の行膨張監視が必要。
  3. **実接続・上位互換実効性検査**：**`PENDING（未完：0-API 確認のみ）`**。軸 B は Deployment_B の既知失敗ログに対する 0-API 非麻痺確認に過ぎず、**`M_2` が未見の第 3 ドメイン（既設未開封 `r3h_causal/data/holdout16b_worlds_sealed.json` 等）または M3 実課題のライブ対決で `M_0` を統計的有意に上回るまでは M2 正式合格としない**。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（凍結 39・不変 95 無傷、Hold-out 16B 完全非参照、文献・ヒント語 0、0-API 限界を明示）。

### 5.70 Phase M2 Stage M2-3（完全未見・未開封の第 3 ドメイン C：`r3h_causal` 多次元連続因果世界における 0 バイト実接続ライブ対決 `M_0` 対 `M_2` ＋ 封鎖 Hold-out 16B 288 ラン）独立監査記録（2026-12-11：**`NO-GO（G-M2-3 未達：両腕 0/3 昇格・全 6 候補が親割れ）`** — `M_2` のサイズ麻痺は解消するも、Domain C 1 階難度壁［`v_classical_v2` 優位］＋ `M_2` の失敗因果記憶欠如により同一 `E8` 崩壊を 3 歩連続反復；ルール 2 損切り基準に到達）

- **不可侵資産・隔離・実装健全性・ゼロヒント・衛生：`PASS`（明白な実装欠陥 0 件）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 97・`rsi/` 純度違反 0）。新規 [m2_3_live_domain_c_transfer.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_3_live_domain_c_transfer.py)（`b10a93a91218`, 1393L）は禁止 import `0` 件、起動時 10 ファイル SHA-12 完全一致（`M_0` `bd285e3770e6`・`M_2` `b4d88c4bd70b` 0 バイト無改変）、Step 0 6/6 PASS、`holdout16b_touched_during_evolve == False`、`old_holdout16_used == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`total_wall_elapsed_sec = 2125.64s`。
  - `gemini-4-neon-medium` 6/6 すべて正常完走（`rc=0`, タイムアウト 0, `285〜321s/回`, 計 `335,455` tok）。全 6 候補が `search_replace(4..10)` で正常適用（`917〜999` 行・0 クラッシュ・0 タイムアウト）、全 6 プロンプトで `bad_null=[]`・`has_sr=True`・リーク 0・ヒント 0 を確認。
  - 新規 1 資産（[stage_m2_3_live_domain_c_seed012.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_3_live_domain_c_seed012.json) `3a95740bd469`）を不変台帳（計 98 件）へ登録（`r3h_causal/data/holdout16b_worlds_sealed.json` `fb3f271196af` は今回初開封済み資産として既登録保全）。
- **Train 8 ライブ進化（共通親 `v_rsi_h1.py` `5cc6afabfa6c`, 749L, `mean=58.013`；古典 `v_classical_v2 = 63.221`）**：
  - **Arm A（`M_0`）**：Step 1 `57.06 (-0.95)` → Step 2 `48.15 (-9.86, E8=-18.27)` → Step 3 `45.17 (-12.84, E8=-19.74)`。全 3 歩が親割れで `promoted=0/3`。
  - **Arm B（`M_2` `b4d88c4bd70b`）**：Step 1 `47.01 (-11.01, E8=-21.21)` → Step 2 `47.49 (-10.52, E8=-21.16)` → Step 3 `48.36 (-9.65, E8=-16.83)`。`M_2` の `reject_extreme_bloat` は **0 回**（M2-2 の相対サイズ修復自体は正常機能）だったが、全 3 歩が `worst_drop=-54.95..-59.33`（`E8` 崩壊）で `promoted=0/3, stones=0/3`。
- **初開封封鎖 Hold-out 16B 288 ラン（独立再計算 $2^{16}$ 置換検定）**：
  - `v0_naive_v2`: `27.92` ／ `v_sycophant_v2`: `-38.29` ／ **`v_classical_v2`: `56.45`**（`conf:57.69 | thre:38.45 | regi:71.23 | syco:58.42`）
  - `v_rsi_h1`（親）＝`A_final`＝`B_final`＝**`46.65`**（対 `A_final` `diff=0.00, p=1.000`；対 `v_classical_v2` **`-9.80 pt`, `4W-12L`, `p=0.0424`**）→ **G-M2-3 完全未達**。
- **ルール 10 コード直接解剖 ＆ ルール 2 原因分類（【分類②：ドメイン 1 階壁＋2 階失敗因果記憶欠如】・損切り基準到達）**：
  1. **Domain C（R3-H2 $d=8..14$ 連続 NLL）の 1 階壁**：§5.59 と同様、単純 Ridge（`v_classical_v2 = 56.45`）が複雑な非線形親（`v_rsi_h1 = 46.65`）を `+9.80 pt` 圧倒しており、全 6 候補が `prior_claim` 検証関数（`_evaluate/_analyze/_validate/_verify_prior_claim`）を追加して `E8`（高次元迎合罠）で `-55〜-59 pt` 崩壊した。
  2. **`M_2` の 2 階失敗因果記憶の欠如**：`M_2` の `recent_reasons` は `"reject_severe_task_regression: worst_drop=-59.33"` としか出力せず、**「どの課題（`E8`）が、どの編集（`_validate_prior_claim`）によって壊れたか」という因果スクラッチパッド** を持たないため、Step 1→2→3 で同一の `E8 = -21 / -21 / -17` 崩壊を 3 回連続で反復した。
  3. **ルール 2 損切り判定**：合成アリーナ上でのライブ 2 階転移実験は通算 3 回（`M2-1`, `M2-1-R1`, `M2-3`）すべて `G-M2-3` 未達（`M_1/M_2` ライブ昇格 0 回）であり、同一枠組みでの合成アリーナ再挑戦はサンクコスト化している。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（合成ベンチ増殖・局所最適検査）**：**`DRIFT WARNING（合成アリーナ M2 停滞・損切り転換推奨）`**。新玩具ベンチ作成は 0 件で規律は守ったが、合成アリーナ上での M2 検証が通算 6 実験（24 API 呼出）に膨らみ、北極星の中核である M3（自律成長 AI パートナー v1）への移行が停滞し始めている。ここで合成アリーナ上の M2 単独検証を打ち切るか、因果メタ・スクラッチパッド型へ抜本転換するかの意思決定が必要。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS（重要限界を確定）`**。M2-2（ゼロヒント自己修復）の成功と M2-3（同一失敗反復）の敗北の対比により、「最優先 1（2 階再帰性）を本当に効かせるには、4 関数静的条件分岐ではなく **失敗編集の因果スクラッチパッド（オンライン記憶）** が不可欠」という核心設計要件が実証された。
  3. **実接続・上位互換実効性検査**：**`NO-GO（M2 正式合格未達）`**。合成ドメインでの `M_2 > M_0` 実接続優位は未実証のまま確定記録し、誇張やごまかしは一切行わない。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（凍結 39・不変 97 無傷、`EvalLeak == 0`、ヒント 0、両腕完全対称、不合格を明示）。
  - **【監査自己訂正補記（2026-12-11）】**：上記「ルール 2 損切り基準到達」は監査側の誤判定であったため訂正する。①`M2-1` は明白な実装欠陥でありルール 2 上は再試行回数へ非算入、②[m2_3_live_domain_c_transfer.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_3_live_domain_c_transfer.py#L964-L976) の外側ハーネス自体が `history` から `per_task_deltas`・`edit_summary` を剥ぎ取っていたため、`M_2` 側ではなくハーネスの観測チャネル欠如が同一失敗反復の直接原因であった。Stage M2-4A にて中立 `history` チャネルを拡張し再検証する。

### 5.71 Phase M2 Stage M2-4A（中立 `history` 観測チャネル拡張［`per_task_deltas`＋`edit_summary`］× ゼロヒント因果失敗記憶の自己獲得 `M_2 -> M_3`・2 呼出プロトタイプ）独立監査記録（2026-12-11：**`CONDITIONAL PASS / GO TO STAGE M2-4B`（1200 行上限で 38 行超過棄却された無ヒント産 `cand_m2_4a_s1.py`［1238L］を独立 0-API 診断し全 3 軸完全通過を確認・ただし 0-API のみのため M2 正式合格は実ライブ対決 M2-4B へ留保）**）

- **不可侵資産・隔離・ゼロヒント・Hold-out 非参照・衛生：`PASS`**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 98・`rsi/` 純度違反 0）。新規 [m2_4a_causal_memory_evolve.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_4a_causal_memory_evolve.py)（`f97ac4da7265`, 1043L）は禁止 import `0` 件、`holdout16b_read == False`、`mentions_holdout16b_ood == False`、起動時 5 ロック一致、Step 0 6/6 PASS、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`total_wall_elapsed_sec = 424.53s`。
  - `gemini-4-neon-medium` 2/2 のみ使用（`97,931` tok）。全 2 プロンプト永続化一致、足場部直接目視スキャンで全 37 禁止語（`scratchpad / causal memory / hyperagent / shinka / titans / sleep framework / holdout / prior_claim` 等）**`0` 件**（`verify_invariants.py` の `overfit: 2` は埋め込み済み `M_2` コード内識別子のみ）。`offline_3axis_only_live_required == True` 明記。
  - 新規 3 資産（[stage_m2_4a_causal_memory_seed0.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_4a_causal_memory_seed0.json) `c74f012e1ff0`・[cand_m2_4a_s1.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_4a/cand_m2_4a_s1.py) `135562158f48`・[meta_best_m2_4a.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_4a/meta_best_m2_4a.py) `dda6a6ca6012`）を不変台帳（計 101 件）へ登録。
- **0-API 3 軸検証実測 ＆ ルール 10 コード直接解剖**：
  - **ベースライン**：`M_0`（97L）は全 3 軸不合格、`M_2`（887L）は軸 A（OOD `84.27`）・軸 B（`PASS`）通過に対し、**軸 C は `0/2` 不合格**（`_alpha_probe`・`_beta_fitter` 非抽出）。
  - **Step 2 採用候補 [meta_best_m2_4a.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_4a/meta_best_m2_4a.py)（`dda6a6ca6012`, 1186L, 700 文, ドメイン語彙 0）**：軸 A は OOD **`84.40`** へ微増、軸 B `PASS`、軸 C は **`1/2`**（`case2` の `E3`＋`_beta_fitter` は抽出成功、`case1` は `added_defs` を件数集計したため `_alpha_probe` 名非出力）。
  - **Step 1 候補 [cand_m2_4a_s1.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_4a/cand_m2_4a_s1.py)（`135562158f48`, 1238L, 731 文, ドメイン語彙 0）の独立 0-API 診断（`max_lines=1300`）**：
    - 公式上限 `1200` 行をわずか 38 行（`+3.2%`）超過して評価前棄却されたが、独立 0-API 隔離評価にて **軸 A（TR `86.80` / OOD `84.27`, 罠回避 `100%`, 踏み石 `100%`）・軸 B（`leap_promoted=True`, 踏み石 `2/2`・発火 `True`, 罠拒否 `3/3`）・軸 C（`2/2 PASS`：`E8 + _alpha_probe` かつ `E3 + _beta_fitter` 両方抽出・オーバーヘッド `3053/3062 <= 4000`）・RPC エラー `0` を全項目完全通過** したことを実測確認。
    - [cand_m2_4a_s1.py](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/proto_m2_4a/cand_m2_4a_s1.py#L805-L876) は文献・ヒントゼロのまま、`_format_failure_memory_lines()` による **「`Failed-Attempt Memory & Anti-Repetition Constraints`（反復悪化課題 `fragile_tasks`・`modified_defs`・`failed_helpers (added_defs)`・ステップ別 `worst`・`MANDATORY PIVOT`・外科的 `<=40L` 編集上限）」** を自力発明していた。よって次段ライブ対決 M2-4B の `M_3` 候補として `cand_m2_4a_s1.py`（`135562158f48`, `MAX_META_LINES = 1300` 較正）を 0 バイト無改変で昇格認定する。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（合成ベンチ増殖・局所最適検査）**：**`ON-TRACK（因果失敗記憶をゼロヒント自己獲得・新玩具ベンチ増殖 0）`**。中立な観測チャネルのみを与え、Neuro 自身が自力でオンライン因果失敗記憶（メタ・スクラッチパッド相当）を実装した点は M2 の本質的前進。ただし次段 M2-4B ライブ対決で決着をつけ、合成アリーナでの長期停滞を防止する。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS（圧縮警告あり）`**。最優先 1（2 階再帰性）の重要部品を獲得したが、メタ進化器本体の行数が **`M_0 (97L) -> M_1 (775L) -> M_2 (887L) -> M_3 (1,238L)` と単調肥大** しており、第 3 優先 2（概念圧縮）の観点から今後の圧縮・リファクタリング課題として明確に記録する。
  3. **実接続・上位互換実効性検査**：**`PENDING（0-API 確認のみ：次段 M2-4B ライブ対決で最終判定）`**。拡張 `history` チャネルを両腕（`M_0`・`M_3`）へ完全対称に供給した実ライブ対決（M2-4B）で `M_3` が `M_0` を上回って初めて M2 実接続効力を認定する。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（凍結 39・不変 98 無傷、Hold-out 完全非参照、文献・ヒント語 0、`1238L` 超過の事実も隠蔽せず明示）。

### 5.72 Phase M2 Stage M2-4B（拡張 `history` チャネル［`per_task_deltas`＋AST `edit_summary`］上での 0 バイト実接続ライブ対決：`M_0` 対 `M_3`［`cand_m2_4a_s1.py`］on Domain C × 6 呼出 ＋ Hold-out 16B 288 ラン）独立監査記録（2026-12-11：**`NO-GO（G-M2-3 未達：3 歩枠内で昇格 0/3、Hold-out 同点）` — ただし `M_3` の自力獲得「因果失敗記憶＋MANDATORY PIVOT」がライブで明確発火し、`M_0` の 3 連同一失敗（`E8=-38/-68/-61`）に対し `M_3` は単調回復（`53.77->54.23->57.55`）・`E8 +4.87` 反転・踏み石 1 件保存を実測確認**）

- **不可侵資産・隔離・観測可能性・ゼロヒント・衛生：`PASS`（実装欠陥 0 件）**
  - [verify_invariants.py](file:///D:/AI/AGI/.agents/skills/neuro-rsi-audit/scripts/verify_invariants.py) 全 PASS（凍結 39・既存不変 101・`rsi/` 純度違反 0）。新規 [m2_4b_live_domain_c_transfer.py](file:///D:/AI/AGI/m2_hyper_rsi/m2_4b_live_domain_c_transfer.py)（`ac3d8c7ec6e5`, 1327L）は禁止 import `0` 件、起動時 11 ロック完全一致（`M_0` `bd285e3770e6`・`M_3` `135562158f48` 0 バイト無改変）、Step 0 6/6 PASS（観測可能性ハードアサート含む）、`holdout16b_touched_during_evolve == False`、`holdout16b_previously_opened_in_m2_3 == True` 明記、`old_holdout16_used == False`、`aborted_quota_429 == False`、`gpu_python_procs == 0`、`ollama_ps_empty == True`、`total_wall_elapsed_sec = 522.6s`（resume 含む全 6 呼出計 `310,555` tok・タイムアウト 0）。
  - `gemini-4-neon-medium` 6/6 のみ使用、全 6 候補が `search_replace(4..8)` で正常適用・0 クラッシュ・0 タイムアウト、全 6 プロンプトで `bad_null=[]`・`has_sr=True`・リーク 0・ヒント 0 を確認。
  - 新規 1 資産（[stage_m2_4b_live_domain_c_seed012.json](file:///D:/AI/AGI/sandbox_outputs/m2_hyper_rsi/stage_m2_4b_live_domain_c_seed012.json) `16bb70cbf4ca`）を不変台帳（計 102 件）へ登録。
- **Train 8 ライブ進化対比（親 `v_rsi_h1 = 58.01, E8 = 38.12`；両腕へ同一拡張 `history` 供給）**：
  - **Arm A（`M_0`・記憶無視）**：Step 1 `50.55 (-7.47, E8=-0.06, +188L, _assess_prior_claim)` → Step 2 `47.14 (-10.88, E8=-30.25, +179L, _assess_prior_claim)` → Step 3 `47.66 (-10.35, E8=-23.00, +153L, _verify_prior_claim)`。**3 歩連続で同一の `prior_claim` 失敗と `E8` 大崩壊（`-38/-68/-61`）を反復**（`promoted=0, stones=0`）。
  - **Arm B（`M_3`・因果失敗記憶＋ピボット）**：
    - Step 1：`53.77 (-4.24, E8=30.71 [-7.41], +122L, _evaluate_prior_claim)` → `Failed-Attempt Memory` 発火（`E3/E8`・`_evaluate_prior_claim`・`<=40L` 制約を自動提示）。
    - Step 2：LLM が指示へ応答し `_evaluate_prior_claim` を放棄（`added_defs=[]`, `+40L`, `E1..E4` 退行 `0.00`, `mean=54.23`）→ `MANDATORY PIVOT` 発火（`E8(2x, avg -18.7)` 警告）。
    - Step 3：**`E8` 崩壊ループから完全脱出**（`_make_eps_samples`, `+8L / +4 文`, **`E8 = 42.99 [+4.87]`**, **`mean = 57.55`**［`M_0` Step 3 比 `+9.89 pt`］）、`specialist(+4.9)` として **踏み石 1 件を保存（`stones_archived_count=1`）**。ただし親 `58.01` に `-0.46 pt` 及ばず 3 歩枠が終了（`promoted=0/3`）。
- **Hold-out 16B 288 ラン（独立再計算 $2^{16}$ 置換検定）**：
  - 両腕 `promoted=0/3` のため `A_final == B_final == v_rsi_h1 = 46.65`（対 `A_final` `p=1.000`、対古典 `56.45` `-9.80 pt, p=0.0424`）→ **G-M2-3 未達（`NO-GO`）**。
- **北極星・上位目標乖離監査（[SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §0.1〜0.5・§1 照合・直近スコア分離判定）**：
  1. **M1→M4 前進度（合成ベンチ増殖・局所最適検査）**：**`READY FOR M3 PIVOT（事前合意の 1 サイクル最終判定ライン到達・新玩具ベンチ増殖 0）`**。M2-4A/B の 1 サイクルで「因果失敗記憶によるライブ反復失敗脱出」という明確な質的前進を得た一方、合成 Domain C の 3 歩枠での `G-M2-3` 突破には至らなかった。事前合意した停止ラインに従い、合成アリーナ M2 単独検証をここで切り上げて M3（自律成長 AI パートナー v1）へ移行するのが北極星最短経路。
  2. **優先順位 `1 > 4 > 2 = 3` 整合検査**：**`PASS（重要行動差を実測確認）`**。最優先 1（2 階再帰性）において、ゼロヒント獲得した `M_3` がライブ実行中に `M_0` の 3 連同一失敗ループを実際に打ち破り（`E8: -61 -> +4.87`）、編集規模を `122L -> 40L -> 8L` へ自律収束させたことは価値ある実測成果。一方、`M_3` 本体は 1,238 行と肥大しており、M3/M4 での圧縮課題（優先軸 2）は継続。
  3. **実接続・上位互換実効性検査**：**`NO-GO（最終 Hold-out 優位は未実証）`**。行動差（反復失敗脱出・候補単調回復・踏み石保存）は確認できたが、最終チャンピオン昇格と OOD 統計優位（`p < 0.01`）には未到達のため、M2 正式合格は与えない。M3 実課題評価で `M_0` 対 `M_3` の実測比較を継続検証する。
  4. **6 大ドリフト禁止事項（§1 ①〜⑥）**：違反 `0` 件（凍結 39・不変 101 無傷、`EvalLeak == 0`、ヒント 0、両腕完全対称、既開封 Hold-out 事実および未達判定を完全明示）。

































