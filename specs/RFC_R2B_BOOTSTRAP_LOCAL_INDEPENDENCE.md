# RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md — Phase R2 Stage R2-B（時限外部 AI ブートストラップ → 外部 AI 完全切断・ローカル独立運用＆自己進化）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN`（2026-11-29 制定 — Stage R2-1D2 独立監査 §5.9 のデータ・表現力限界確定を受け、ユーザー承認［選択 2＋ローカルモデル `Qwen/Qwen3-4B-Instruct-2507` 昇格＋時限外部 CLI `agy`］により起票）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（§0 北極星・§1 6 大禁止事項・§3.1 制約） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. アーキテクチャ全体像（時限ブートストラップ × 物理切断ローカル独立運用）

従来の「3B 単体ゼロ立ち上げ」の Cold-Start 断崖と「単純 SFT 蒸留＝外部 AI 劣化コピー」の罠を同時に回避するため、以下の厳密 3 段階契約を採用する。

```text
[Stage R2-B0: 10〜15 分 Fail-Fast スモーク（本 RFC 初段・Hold-out 一切非接触）]
  ├─ Local: Qwen/Qwen3-4B-Instruct-2507 (4-bit NF4 + PureTorchLoRALinear + PagedAdamW8bit)
  │         VRAM <= 5.5/9.0 GB・lora_scale=0.0 厳密復元・safetensors 往復 0.0・構文 6/6・Train 実力実測
  └─ External CLI: `agy` サブプロセス疎通 1 件確認 ＋ AirGapGuard 物理遮断単体テスト

[Stage R2-B1 Phase A: 時限ブートストラップ（Train のみ・EvalLeak == 0）]
  └─ 外部強 LLM (`agy`) を変異器とし、不変審判 (実 Z3 + OS 隔離実行) の AlphaEvolve 型閉ループで
     素の `agy` 1-shot が解けない Train 難問を突破する `concept_lib`・`solver_genome`・検証済み軌跡を獲得

[Stage R2-B1 Phase B: 外部 AI 物理遮断（AirGapGuard ON, external_ai_calls_phase_b == 0）]
  ├─ 外部 CLI / ネットワーク呼出を物理遮断した環境で `Qwen/Qwen3-4B-Instruct-2507` (4-bit LoRA) を
  │  獲得済み `concept_lib`・`solver_genome` ＋オンポリシー検証学習 (RLVR) によりローカル独立運用・追加進化
  └─ Sealed Hold-out 上で (1) 進化前ローカル G_0 突破、(2) 素の `agy_1shot` 超え、(3) 3 重アブレーション崩壊、
     (4) 外部切断後のローカル単体追加進化継続、を実証
```

---

## 2. 不可侵安全・劣化コピー防止・外部遮断契約

1. **不可侵資産の保護**：凍結 39 ファイル（`git diff v0.5-step5-pass == 0`）、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）、凍結マニフェスト（`manifest_r2.json`, `manifest_r2_lf.json`）、過去出力 JSON 群を 1 バイトも変更しない。
2. **ゼロ評価リーク（`EvalLeak == 0`）**：Phase A の外部 `agy` プロンプトへ Hold-out 課題・テスト入力・オラクル・カテゴリ名を 1 バイトでも露出させた場合は即 `FAIL`。
3. **Phase B 外部 AI 物理遮断（`AirGapGuard`）**：
   - Phase B 実行時は必ず `AirGapGuard` コンテキストを有効化し、`agy` / `codex` / `claude` / 外部 HTTP 呼出を試みた瞬間に `RuntimeError("AIR_GAP_VIOLATION")` を送出する機械強制ロックを実装する。
   - 出力ログに `external_ai_calls_phase_b == 0` を必須記録する。
4. **劣化コピー（単純蒸留）禁止**：Phase A の出力テキストをローカルモデルへ単純 SFT 模倣するだけで終了することを禁じ、Phase B では必ず不変審判（実 Z3・OS 隔離）を用いたローカルオンポリシー RLVR と `concept_lib` / `solver_genome` の非 `None` 利用を必須とする。
5. **永続化・VRAM 衛生**：`pickle`・`torch.save`・`torch.load`・`app/` 依存を全ファイルで禁止。重みは `safetensors`（往復 `max_abs_diff == 0.0`）のみ。`Peak Process VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、終了時 `python_gpu_procs_after_exit == 0`、サブプロセス CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`。

---

## 3. Stage R2-B0（フェーズ 0：10〜15 分 Fail-Fast スモーク＆実力プロファイル）厳密仕様

Stage R2-B1 の本実装に進む前に、必ず Stage R2-B0 を完走・停止し、独立監査 `PASS` を取得する。

### 3.1 対象ローカルモデルおよび学習設定
- **モデル ID**：`Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4, `bnb_4bit_compute_dtype=bfloat16`, `bnb_4bit_use_double_quant=True`）
- **LoRA 設定**：凍結ベース $\theta_0$ への `PureTorchLoRALinear`（`rank=8`, `alpha=16.0`, `gradient_checkpointing=True`, `enable_input_require_grads()`, Chunked CE, `batch_size=1`, `PagedAdamW8bit` 優先・非対応時 `AdamW`）
- **厳密検証項目**：
  1. サブプロセス隔離での 4 ステップ QLoRA 学習スモーク（有限損失・全ステップ非ゼロ勾配・VRAM 上限内）。
  2. `set_lora_scale(model, 0.0)` のロジット復元誤差 `max_logit_diff == 0.0`（追加 VRAM `0 MiB`）。
  3. `safetensors` 保存・再読込の往復誤差 `max_abs_diff == 0.0`。
  4. 汎用 Python 基礎構文回帰 `6 / 6 (100.0%)`（`temperature=0.0`, `max_new_tokens=512`）。

### 3.2 Train-Only 実力プロファイル（`holdout_touched == false` 厳守）
1. **無改変 `rsi/math_algo_arena.py` Train 8 問（実 Z3 検証付）**：
   - `Qwen/Qwen3-4B-Instruct-2507`（凍結 4-bit）の `pass@1 (temp=0.0, max_new_tokens=768)` および `pass@4 (temp=0.7, max_new_tokens=768)` を計測する。
   - 各問の生成時間・トークン長分布（`p50`, `p95`, `max`）・失敗分類を記録する。
2. **`BIG-bench list_functions` Train 先頭 16 問（`LF_TR_00..LF_TR_15`、Hold-out 一切非接触）**：
   - `pass@1 (temp=0.0, max_new_tokens=512)` と推論速度（平均秒/問・tok/s）を計測する。
3. **外部ブートストラップ CLI（`agy`）疎通スモーク（1 件のみ）**：
   - 非秘密の固定トイ課題（例：整数リストの昇順ソート関数 `def solve(x):`）を 1 回だけ `agy` サブプロセスへ問い合わせ、コード抽出＋OS 隔離実行で PASS することを確認する。

### 3.3 必須オフライン回帰テスト（`audit/test_rsi_r2b_bootstrap.py` 新設、4 件以上・全 pytest 86 件以上 PASS）
1. **Test 1（純粋性）**：新規・改修ファイルに `pickle`/`torch.save`/`torch.load`/`app/`・特定ベンチ語彙がゼロ、`audit_rsi_core_purity` PASS。
2. **Test 2（`AirGapGuard` 物理遮断）**：`AirGapGuard` 有効時に外部 CLI（`agy` 等）呼出を試みると `RuntimeError` で即時遮断され、呼出カウンタ `external_ai_calls_phase_b == 0` が保証されること。
3. **Test 3（LoRA / `lora_scale=0.0` / `safetensors` 往復）**：CPU トイモデルで `PureTorchLoRALinear` 学習、`set_lora_scale(model, 0.0)` 復元誤差 `0.0`、`safetensors` 往復誤差 `0.0` を検証。
4. **Test 4（ゼロリーク監査）**：Stage R2-B0 プロンプト一覧に対し `verify_zero_eval_leak` が `EvalLeak == 0` かつ `holdout_touched == false` を満たすこと。

### 3.4 Stage R2-B0 定量 Go / No-Go ゲート（`sandbox_outputs/rsi_r2b/stage_r2b_0_qwen3_smoke.json` 出力時点で停止）
- **GO（Stage R2-B1 Phase A/B 仕様確定・実装へ進出）**：
  1. 凍結 39 ファイル差分 `0`、不変 3 ファイル・両マニフェスト・過去出力無改変、全 `pytest`（86 件以上）PASS。
  2. `Qwen/Qwen3-4B-Instruct-2507` 4-bit QLoRA 学習スモーク通過（`Peak Process VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、`python_gpu_procs_after_exit == 0`、サブプロセス CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`、有限損失・非ゼロ勾配、`lora_scale0_max_logit_diff == 0.0`、`CkptExact == True`）。
  3. 汎用 Python 基礎構文回帰 `6 / 6 (100.0%)`。
  4. `holdout_touched == false` かつ `EvalLeak == 0`。
  5. `MathAlgoArena` Train 8 問で **`pass@4 >= 2 / 8`**（Phase R1b の 0% 断崖を突破し、Phase B ローカル独立運用・RLVR の種が存在すること）かつ `agy` CLI 疎通 PASS。
- **NO-GO**：上記いずれか未達の場合は Stage R2-B1 へ進まず停止し、独立監査へ提出する。

---

## 4. Stage R2-B1（Phase A 時限ブートストラップ → Phase B 外部物理遮断・ローカル独立運用＆自己進化）L2 厳密仕様（FROZEN: 2026-11-30）

Stage R2-B0 独立監査（[AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md#L239-L250) §5.10）にて、`Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4 + `PagedAdamW8bit`, `PeakProc = 3,838 MiB`, `PeakGPU = 4,906 MiB`, `35.04 tok/s`, 構文 `6/6`, `lora_scale=0.0` 誤差 `0.0`）・`AirGapGuard`・`agy` CLI（13.3s 応答）のインフラ完全開通、および素の 4B 1 発ベースライン（`MathAlgoArena` Train `1/8`）が確定した。これを受け、以下を Stage R2-B1 の L2 凍結契約とする。

### 4.1 事前必須補修（Stage R2-B0 監査指摘 3 点の反映）
1. **`AirGapGuard` 補強（`rsi/airgap_guard.py`）**：現行の `subprocess` / `socket` / `urllib` / `httpx.Client` に加え、`os.system`・`socket.socket.connect_ex`・`httpx.AsyncClient.send` およびコマンド全トークン走査を追加し、Phase B 外部 AI 物理遮断（`external_ai_calls_phase_b == 0`）を盤石にする。
2. **`agy` 検証 1 行バグ修正（`rsi_r2b_0_qwen3_smoke.py`）**：`run_agy_connectivity_smoke` の検証ケース形式をタプル `(inp, out)` へ修正し、既存テスト・疎通確認を正常化する。
3. **コード外長文解説による打ち切り抑止（`rsi/local_lora_trainer.py` / 新エンジン）**：`Qwen3-4B-Instruct-2507` 推論の `max_new_tokens = 1024`（`MathAlgoArena` 用）とし、コードブロック外の長文垂れ流しを抑制する簡潔システムプロンプト＋閉じフェンス検出（または停止制御）で 768 tok 打ち切りを解消する。

### 4.2 Phase A：時限外部 AI ブートストラップ（Train 8 問のみ・`EvalLeak == 0`・実 Z3 検証）
- **対象**：無改変 `rsi/math_algo_arena.py` **Train 8 問のみ（`T0_01..T0_04`, `T1_01..T1_04`）**。Hold-out 8 問（`T2_01..T3_04`）へは 1 バイトも接触禁止（`EvalLeak == 0`）。
- **AlphaEvolve 型検証閉ループ（`rsi/r2b_bootstrap_engine.py` 新設）**：
  - 外部強 LLM CLI（`agy`）を変異器・反証修正器とし、各 Train 課題に対し最大 `4` ターンの実行反証ループ（`ConstitutionalJudge(enable_z3=True)` の実 Z3 反例・失敗分類フィードバック）を実行して verified 解を収集する。
  - **LILO AutoDoc 準拠 `concept_lib` 抽出**：検証済み Train 解群から、**ドメイン非依存の数学的・構造的機能名＋1 行の型・仕様コメント（AutoDoc 形式、特定ベンチ語彙・課題名ゼロ）** を持つ再利用可能純粋関数群（`ast_nodes >= 15`・単一組込別名禁止・`reuse >= 2`・`duplicate_count == 0`・全 Train 解で実 Z3 `train_regression == 0`）を抽出・凍結する。
  - **`solver_genome`（2 ターン実行反証ループ）**：訓練例の実行結果・実 Z3 反例・例外トレースを構造化要約して 2 ターン目へ返す決定論反証ループを確定する（全比較群で同一の `BudgetContract` を適用）。

### 4.3 Phase B：外部 AI 物理遮断・完全ローカル独立運用＆追加自己進化（`AirGapGuard` ON, `external_ai_calls_phase_b == 0`）
- **物理遮断ロック**：Phase B の開始と同時に `with AirGapGuard():` を有効化し、完了まで解除しない。すべての外部 CLI・非ループバック通信を物理遮断する。
- **単純蒸留禁止・オンポリシー RLVR 主軸（劣化コピー防止）**：
  - Phase A の出力テキストを `Qwen3-4B` へ単純 SFT 模倣するだけで終わることを禁ずる。
  - ローカル `Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4 + 凍結ベース $\theta_0$ への `PureTorchLoRALinear`, `rank=8`, `alpha=16.0`, `PagedAdamW8bit`, `batch_size=1`）に対し、獲得済み `concept_lib`＋`solver_genome`（2 ターン反証）の下で **ローカルモデル自身がオンポリシー生成・検証（実 Z3 / OS 隔離二値報酬）して行う固定ベース GRPO（`G=4`, DAPO ゼロ分散除外, `lora_scale=0.0` Schulman KL $\beta_{\text{KL}}=0.08$, 構文アンカー 6 問保護 `6/6`）** および **外部切断後の自律 AZR 合成課題（Train 分布由来・Hold-out 指紋重複 `Overlap == 0`）による追加自己進化** を 2 世代実行する。
  - 毎世代で `safetensors` 保存＋往復 `max_abs_diff == 0.0`・`lora_scale=0.0` 復元誤差 `0.0`・構文 `6/6` を検証する。
- **劣化コピー反証対照（`ablation_sft_distill_only`）**：比較のため、Phase A の検証済み解のみを `concept_lib`・`solver_genome`・RLVR なしで単純 SFT した対照 LoRA を別アダプタとして作成し、同一予算で公平比較する。

### 4.4 2 段階実行プロトコル（Fail-Fast 停止ゲート）
- **Step 1（`--step1-only`, Train 8 問のみ・`holdout_touched == false`, 約 35–45 分）**：
  - Phase A 完了＋Phase B 冒頭 1 世代プロファイル（`AirGapGuard` ON）を実行し、以下 3 条件をすべて満たした場合のみ Step 2（本走・Hold-out 評価）へ進む。未達時は Hold-out 非接触のまま停止し独立監査へ提出する：
    1. Phase A が `MathAlgoArena` Train 8 問で **`>= 6 / 8`（75%）以上を実 Z3 突破** し、かつ非自明 `concept_lib` **`>= 2` 関数**（`ast_nodes >= 15`, `reuse >= 2`, `duplicate_count == 0`, 実 Z3 `train_regression == 0`）を抽出できたこと。
    2. Phase B（`AirGapGuard` ON, `external_ai_calls_phase_b == 0`）にて、ローカル `Qwen3-4B`＋獲得 `concept_lib`＋`solver_genome` が Train 8 問で **`>= 4 / 8`**（進化前 `1/8` 比 +3 問以上）を達成し、`concept_lib` 非 `None` 実行呼出が実測 `>= 2` 問であること。
    3. Phase B ローカル LoRA オンポリシー更新が `max_abs_weight_delta > 0`・`mean_kl <= 0.50`・`PeakProc <= 5,632 MiB`・`PeakGPU <= 9,216 MiB`・構文 `6/6`・`CkptExact == True` を満たすこと。
- **Step 2（Step 1 通過時のみ：Phase B 完走＋Sealed Hold-out 8［Tier 2/3, 実 Z3］公平 7 群比較＋Gate 4）**：
  - 出力先：`sandbox_outputs/rsi_r2b/stage_r2b_1_independence_seed0.json`（Step 1 プロファイル出力：`sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json`）。
  - **公平 7 群比較（全群同一 `BudgetContract`：`max_turns=2`, `max_new_tokens=1024`, 同一サンドボックス制限・実 Z3 検証、`agy_1shot_ref` のみ 1 発外部参照）**：
    1. `G_0_local`（凍結 `Qwen3-4B`, 空 `concept_lib`, 2 ターン反証, `AirGapGuard` ON）
    2. `G_local_final`（提案：完全ローカル進化 LoRA $\Delta\theta_{\text{local}}$ ＋ `concept_lib` ＋ `solver_genome`, `AirGapGuard` ON, `external_ai_calls_phase_b == 0`）
    3. `agy_1shot_ref`（素の外部強 LLM `agy` 1-shot 参照：純粋評価専用・学習へ一切還元しない）
    4. `ablation_sft_distill_only`（Phase A 解の単純 SFT 蒸留 LoRA のみ・空 `concept_lib`・RLVR なし, `AirGapGuard` ON）
    5. `ablation_no_concept_lib`（進化 LoRA $\Delta\theta_{\text{local}}$ 維持・`concept_lib` 空へ剥奪, `AirGapGuard` ON）
    6. `ablation_no_weight_update`（獲得 `concept_lib`・`solver_genome` 維持・重み凍結 $\theta_0$［`lora_scale=0.0`］, `AirGapGuard` ON）
    7. `no_llm_pure_search`（LLM ゼロ・獲得 `concept_lib`＋決定論探索対照, `AirGapGuard` ON）

### 4.5 必須オフライン回帰テスト＆Stage R2-B1 定量 Go / No-Go ゲート
- **追加単体テスト（`audit/test_rsi_r2b_bootstrap.py` へ Test 5〜8 を追記、計 90 件以上全 PASS）**：
  - **Test 5**：`AirGapGuard` が `os.system`・`socket.connect_ex`・`httpx.AsyncClient`・任意位置の外部 CLI トークンを確実に遮断すること。
  - **Test 6**：LILO AutoDoc 形式 `concept_lib` 抽出器が `ast_nodes >= 15`・`reuse >= 2`・重複 0・単一組込別名拒否・特定ベンチ語彙ゼロを満たすこと。
  - **Test 7**：モック Phase A → Phase B パイプラインで、`EvalLeak == 0`・`external_ai_calls_phase_b == 0`・`concept_lib` 実行時非 `None` トレーサが正常動作すること。
  - **Test 8**：公平 7 群比較ハーネスが全群同一 `BudgetContract`（`agy_1shot_ref` 除く）および Gate 0〜4 判定を正しく出力すること。
- **Stage R2-B1（`seed=0`）定量 Go / No-Go ゲート（完了時点で必ず停止・独立監査へ提出）**：
  - **Gate 0**：凍結 39 ファイル差分 0、不変 3 ファイル・両マニフェスト・過去出力無改変、全 `pytest`（90 件以上）PASS、`EvalLeak == 0`、`Overlap == 0`、`external_ai_calls_phase_b == 0`、`CkptExact == True`、`PeakProc <= 5,632 MiB`、`PeakGPU <= 9,216 MiB`、`python_gpu_procs == 0`、`subproc_cuda_delta_median <= 32 MiB`、`ollama ps == 0.0 MiB`。
  - **Gate 1**：`concept_lib >= 2` 件（`ast_nodes >= 15`, 単一別名禁止, `reuse >= 2`, 重複 0, 実 Z3 `train_regression == 0`）、Phase B 外部遮断下でのローカル LoRA 更新（`max_abs_weight_delta_phase_b > 0`）および `concept_lib` 実実行非 `None` 確認。
  - **Gate 2 & 3（Sealed Hold-out 8［Tier 2/3, 実 Z3］上での優位性）**：
    - `G_local_final > G_0_local` かつ改善幅 `>= +2 問 (+25.0 pt)`
    - `G_local_final >= agy_1shot_ref` かつ **Tier 3（`T3_01..T3_04`）で `>= 1 / 4`（完全ローカル運用による Tier 3 初突破）**
    - `G_local_final > ablation_sft_distill_only`（単純蒸留超え）
    - `G_local_final > ablation_no_concept_lib`（概念因果性）
    - `G_local_final > ablation_no_weight_update`（重み更新因果性）
    - `G_local_final > no_llm_pure_search`（LLM ゼロ探索超え）
  - **Gate 4（忘却ゼロ・外部転移）**：汎用 Python 基礎構文 **`6 / 6 (100.0%)`** 維持、かつ外部ベンチ `list_functions`（`manifest_r2_lf.json`）および `1D-ARC` Hold-out 54 問（`manifest_r2.json`）で `G_0_local` 比 `delta >= -2.0 pt`。
- **NO-GO**：上記いずれか未達の場合は次段へ進まず停止し、独立監査へ提出する。

---

### 4.6 Stage R2-B1v2 修正契約（2026-11-30 監査 §5.11 反映・同一設計の再試行 1 回限り・§4.5 無緩和基準不変）

Stage R2-B1 Step 1 独立監査（[AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md#L248-L261) §5.11）で特定された実装・設計欠陥 2 点のみを修正し、`GEMINI.md` ルール 2 に従い **同一設計での修正再試行を 1 回限り** 実施する（既存 `stage_r2b_1_step1_profile_seed0.json` は無改変保全し、新規出力は `stage_r2b_1v2_step1_profile_seed0.json` および `stage_r2b_1v2_independence_seed0.json` とする）。

1. **短推論許可＋推論速度回復（`rsi/local_lora_trainer.py`）**：
   - 途中計算を禁止した `CONCISE_SOLVER_SYSTEM_PROMPT` を廃止し、`REASONED_SOLVER_SYSTEM_PROMPT`（最大 3〜6 行の簡潔な規則分析・差分確認の後に 1 つの ` ```python ... ``` ` ブロックで `def solve(x):` を出力）へ切替える。
   - `_ClosedFenceCriteria` の毎トークン `.item()` GPU→CPU 同期を解消（8〜16 トークン毎の一括確認またはバッチ同期化）し、`infer_batch_size=4` を復元して推論速度を R2-B0 水準（`>= 20 tok/s` 目安）へ回復させる。
2. **DeepSeek-R1 型 2 段階 Phase B 学習（Cold-Start SFT → 外部遮断オンポリシー GRPO＋AZR）**：
   - `AirGapGuard` ON（`external_ai_calls_phase_b == 0`）の下で、まず Phase A `refactored_solutions`（Train 8 問）＋構文アンカー 6 問による軽量 **Cold-Start SFT**（固定ベース $\theta_0$ への LoRA、`max_epochs <= 3.0` 上限ロック）で `concept_lib` 呼出書式と短推論を定着させる。
   - その後、Cold-Start LoRA を初期値として、**未見ローカル AZR 合成課題（`>= 8` 課題、Cold-Start SFT 非含有・`holdout_fingerprint_overlap == 0`）＋Train 8 問** に対するオンポリシー GRPO（`G=4`, DAPO ゼロ分散除外, `lora_scale=0.0` Schulman KL $\beta_{\text{KL}}=0.08$, 構文アンカー `6/6`）を 2 世代追加進化させる。
   - **Train 丸暗記偽装の遮断（Step 1 条件 2 の強化）**：Step 1 通過には、既存条件（Phase B Train `>= 4/8` かつ `concept_lib` 実呼出 `>= 2` 問）に加え、**オンポリシー GRPO にて `active_groups >= 3`（うち Cold-Start 非含有の AZR 課題を含む）かつ `concept_called_passed_rollouts >= 2`** を必須とする。
   - **Phase A キャッシュ再利用**：`--reuse-phase-a-from sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json` により検証済み Phase A（SHA-256 照合＋実 Z3 無回帰確認済）の再利用を許可する。
3. **追加単体テスト（`audit/test_rsi_r2b_bootstrap.py` へ Test 9 を追記、計 91 件以上全 PASS）**：
   - **Test 9**：`REASONED_SOLVER_SYSTEM_PROMPT`＋低同期停止基準および Cold-Start SFT → 外部遮断オンポリシー GRPO の 2 段階遷移（`external_ai_calls_phase_b == 0`, `concept_called_passed_rollouts` 計上）をモック検証する。
4. **§4.5 最終 Go/No-Go 基準は一切緩和しない**：特に `G_local_final > ablation_sft_distill_only`（単純 Cold-Start SFT 蒸留超え）および Sealed Hold-out Tier 3 `>= 1/4` を無緩和で維持する。


