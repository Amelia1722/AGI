# RFC_R2_1_LOCAL_COEVOLUTION.md — Phase R2 Stage R2-1v2 / R2-2 ローカル共進化 厳密詳細設計仕様（L2 FROZEN v2.0）

**ステータス**: `FROZEN (v2.0)`（2026-11-28 改訂確定 — Stage R2-1 実測・独立監査の 4 因果ボトルネックを完全切除した Stage R2-1v2 実装・独立監査照合基準）  
**親仕様**: [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md) / [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)  
**v1.0 → v2.0 改訂根拠（Stage R2-1 独立監査 2026-11-28）**:
- Stage R2-1（v1.0）実測により、①純ローカル 4-bit `3B` オンポリシー GRPO（`ablation_rlvr_train_only`）が封鎖 Hold-out 64 を **`4/64 (6.25%) -> 8/64 (12.50%)`（+6.25 pt, 倍増）** へ初突破したこと、②`obs_equiv_search` への `concept_lib` 編入も正効果（`1/64 -> 2/64`, 新規 `LF_HO_34`）を示したことが確定した。
- 同時に `G_k` が `2/64` へ自壊した 4 要因が 7 腕比較から完全分離特定された：①`concept_lib` 無意味名プロンプト注入による 3B LLM 崩壊（`4->1` / `4->0`）、②失敗後知恵 SOAR SFT 混合による RL 汎化劣化（Chu et al., 2025 *"SFT Memorizes, RL Generalizes"*）、③Step 1 既解 11 問の GRPO 除外による正例勾配不足、④AST 概念抽出の重複バグ（`concept_g1_01 == concept_g1_02`）＋表現力不足。
- v2.0 ではベースモデル・データ分割・最終合格ゲート（6 方向全勝）を **一切緩和せず固定したまま**、上記 4 要因のみを外科切除した **「プロンプト無汚染（Prompt-Clean）ニューロ・シンボリック疎結合共進化」** へ昇格する。

---

## 1. ロック済みベース環境・ハイパーパラメータ・VRAM 安全収支（`[R2-1v2-LOCK]`）

| 項目 | 確定値（変更禁止） | 実測根拠 |
| :--- | :--- | :--- |
| `base_model_id` | `Qwen/Qwen2.5-Coder-3B-Instruct`（`quantize_4bit=True`, NF4 double quant, `bf16` compute） | Stage R2-1 同一モデルで因果厳密比較 |
| `system_prompt` / ユーザープロンプト | `DEFAULT_SYSTEM_PROMPT`＋**純粋ブラインドプロンプト統一（全腕で `concept_lib` 文言注入 `0` 文字）** | v1.0 で 188 文字注入が 3B LLM を崩壊（毒①根絶） |
| `batch_size` | **`2`**（推論・学習とも `batch_size <= 2` 厳守） | v1.0 `Peak GPU = 9,212 MiB`（残 4 MiB）の安全マージン確保 |
| `max_new_tokens` / `max_seq_len` | `512` / `1024`（Chunked CE + `gradient_checkpointing=True` + `enable_input_require_grads()`） | Stage R2-0E/R2-1 実証済み |
| `group_size G` / `temperature` | **`G = 4`, `temperature = 0.8`, `top_p = 0.95`**（DAPO Dynamic Sampling） | `ablation_rlvr_train_only` で Hold-out 倍増実証済み |
| `num_generations` | Stage R2-1v2：`3` 世代（`seed = 0`）／Stage R2-2：`3` 世代 × `3` シード（`seed ∈ {0, 1, 2}`） | 各世代 JSON チェックポイント再開対応 |
| LoRA / GRPO / 補助 SFT | `rank = 8`, `alpha = 16.0`, `grpo_epochs = 2`, `eps = 0.2`, `beta_kl = 0.04`, **`lambda_sft = 0.05`（汎用 Python 構文アンカー 6 問のみ、失敗後知恵 SOAR SFT は完全廃止）**, `luffy_gamma = 0.1`, `lr = 5e-5`, `weight_decay = 0.01`, `grad_clip_norm = 1.0` | Chu et al. (2025)＋v1.0 実測（毒②根絶） |
| 参照方策 $\pi_{\text{ref}}$ | 同一モデル上の `set_lora_scale(model, 0.0)`（追加 VRAM **`0 MiB`**） | Stage R2-0D/R2-1 実証済み |
| VRAM / 衛生上限 | `Peak Process <= 5,632 MiB`, `Peak GPU Total <= 9,216 MiB`（目標 `<= 8,500 MiB`）, `python_gpu_procs_after_exit == 0`, サブプロセス CUDA 差分中央値 `<= 32 MiB`, `ollama ps == 0.0 MiB` | `SPEC_NEURO_RSI.md` §3.1 |

---

## 2. 純粋検証報酬 GRPO＋検証済み限定 LUFFY 混合方策（`rsi/grpo_trainer.py`）

1. **厳格二値検証報酬（変更なし）**：AST 暗記検閲通過＋全訓練例一致＋時間内 = `1.0`、AST 妥当かつ `def solve(x)` 定義あり = `0.05`、その他 = `0.0`。
2. **Train 64 全問＋非自明 AZR フロンティアでのオンポリシー GRPO（毒③根絶）**：
   - 主共進化ブランチ `G_k` は **Train 64 全問（Step 1 既解 11 問を絶対に除外しない！）** および **Step 2 の非自明 AZR フロンティア課題（最大 `16` 問/世代）** のすべてに対し、`G = 4, temp = 0.8` のオンポリシー・ロールアウトを生成する。
   - これにより `G_k` のオンポリシー GRPO 活性基盤は最低でも `ablation_rlvr_train_only` と同等以上（＋非自明 AZR フロンティアの正の上乗せ）となる。
3. **検証済み正解限定の LUFFY オフポリシー注入**：
   - 同一課題 $x$ に対しオンポリシー 4 本が全敗（$0/4$）であっても、純ローカルの `obs_equiv_search`（＋現世代 `concept_lib`）が検証済み正解プログラム $y_{\text{off}}$（$r_{\text{off}} = 1.0$）を発見している場合のみ、$y_{\text{off}}$ を 1 本グループへ混合し LUFFY 正則化シェーピング（$\gamma = 0.1$）で更新する。
   - **失敗後知恵 SOAR SFT ペア（未解決コードの強制再ラベル化）は GRPO 補助 SFT バッチへ一切混合しない**（毒②根絶）。補助 SFT（$\lambda_{\text{SFT}} = 0.05$）は破滅的忘却防止のための汎用 Python 構文アンカー 6 問のみに限定する。
4. **DAPO Dynamic Sampling & Schulman 非負 KL（変更なし）**：$\sigma_r < 10^{-6}$ のゼロ分散グループを除外し、`set_lora_scale(model, 0.0)` の Schulman 非負 KL（$\beta_{\text{KL}} = 0.04$）と固定ベース単一 LoRA・`safetensors` 往復 `max_abs_diff == 0.0` を厳守する。

---

## 3. プロンプト無汚染 3 位一体共進化エンジン（`rsi/r2_coevolution_engine.py` v2.0 改修仕様）

### 3.1 4 大改修点（すべてドメイン非依存・禁止①完全遵守）
1. **プロンプト無汚染原則（毒①根絶）**：
   - `G_k`・`ablation_no_weight_update` を含む全腕で、LLM へ渡すプロンプトは **常に純粋ブラインドプロンプト（`concept_summary=""`）に固定** する。`concept_lib` は LLM テキストプロンプトではなく、**`obs_equiv_search` の演算子言語（DSL）拡張と `extra_hypotheses` 合成修復** にのみ使用する。
2. **AST 概念抽出器の重複バグ根絶＋Anti-Unification 表現力拡張（毒④根絶）**：
   - **単一正規化キー重複排除（必須修正）**：`helper_buckets`・`expr_buckets`・`anti_unify_buckets` の全候補を **正規化関数本体 AST ダンプ（`_alpha_normalize_fn_body` の出力）単一キー** で統合管理し、候補生成時および昇格直後に `existing_dumps` へ即時登録することで、**同一本体関数の二重昇格を物理的に不可能** とする。
   - **汎用 Anti-Unification（定数抽象化による 2 引数/1 引数純粋関数抽出）**：2 つ以上の検証済み解が「同一の構文木構造を持ち、定数リテラルのみ異なる」場合（例：定数リスト・定数整数だけが異なる同型変換）、異なる定数部分を引数または汎用純粋ヘルパーへ抽象化し、`ast_nodes >= 15`・単一組込別名禁止・`reuse >= 2`・`train_regression == 0`・`ast.While` 禁止の全 5 条件を通過した純粋関数のみを `concept_lib.py` へ昇格する。
   - **探索演算子化に有効な概念の優先採択**：`obs_equiv_search.py` が 1 引数・2 引数の純粋関数として直接組み込める形式（`def concept_g{t}_{i}(_p0): ...` または `def concept_g{t}_{i}(_p0, _p1): ...`）のみを登録し、`BASE_PRIMITIVES`（12 最小基底）と直交する多様な新規概念を毎世代最大 `4` 件まで昇格する。
3. **非自明 AZR フロンティア自己生成（DreamCoder / Stitch 合成カリキュラム）**：
   - Step 2 の AZR 課題生成は、前世代の検証済み成功解（特に `obs_equiv_search` 単体では解けなかった非自明 LLM 解 $f_a$ と別の検証済み解 $f_b$ の **関数合成 $f_b(f_a(x))$ または $f_a(f_b(x))$** および AST 摂動）から候補を生成し、OS 隔離検証（決定論・非恒等・非定数・高速・`Overlap == 0` 対 Hold-out 指紋）に加え、**「最小 12 基底 `obs_equiv_search`（`concept_lib=""`）単体で即解できない非自明課題のみをフロンティアとして採択」** する（最大 `16` 問/世代）。
   - これにより、AZR が ①GRPO 重みに合成的汎化圧力を与え、かつ ②解かれた AZR 合成解の中で非自明部品 $f_a$ が `reuse >= 2` となって `concept_lib` へ自律昇格する **真の複利成長ループ（Stepping Stones）** が閉じる。
4. **ハイブリッド `solver_genome`（プロンプト無汚染 3 段構成）**：
   - 全腕同一 `BudgetContract`（`max_llm_calls = 1`, `max_new_tokens = 512`, `temp = 0.0`, `obs_equiv_search` 総上限 `timeout_sec = 2.0s / task, max_nodes = 2000`）の下で：
     1. 進化済み `concept_lib` を動的編入した `obs_equiv_search` を実行（予算の最大 50% = `1.0s` / `1000` ノード）。
     2. 未解決なら、**無汚染ブラインドプロンプト** で進化済み 4-bit `3B` から 1 発生成し OS 隔離検証。
     3. それでも訓練不一致の場合、LLM が出力した AST 妥当・`ast.While` 非含有の候補関数／部分式を `extra_hypotheses` として、残余探索予算（`1.0s` / `1000` ノード）内の **`obs_equiv_search`（進化済み `concept_lib` 編入）** へ注入し合成修復を試みる。

---

## 4. 厳格公平 7 腕比較契約（v1.0 基準を 1 ミリも緩和しない完全継承）

全腕完全同一 `BudgetContract`（`max_llm_calls = 1`, `temp = 0.0` greedy, `max_new_tokens = 512`, `obs_equiv_search` 総上限 `timeout = 2.0s, max_nodes = 2000`）、全 LLM 腕でプロンプト無汚染（`concept_summary = ""`）。

| 腕 ID | 重み | `concept_lib` | 探索 / `solver_genome` | 検証する因果仮説 |
| :--- | :--- | :--- | :--- | :--- |
| **`G_0`** | 凍結 $\theta_0$ | 空 | LLM 1 発のみ | 静的ベースライン（実測 `4/64 = 6.25%`） |
| **`G_0_hybrid`** | 凍結 $\theta_0$ | 空 | 最小 12 基底探索＋LLM 1 発＋`extra_hypotheses` 修復 | 初期ハイブリッド対照（探索追加のみの効果を分離） |
| **`G_k`（提案）** | 進化 $\Delta\theta_k$（Train全問＋非自明AZR 純粋GRPO＋検証済LUFFY） | 進化 AST `concept_lib`（重複ゼロ・Anti-Unify） | 進化ハイブリッド `solver_genome` | **提案手法（プロンプト無汚染 3 位一体 RSI）** |
| **`ablation_rlvr_train_only`** | 進化 $\Delta\theta_{\text{rlvr}}$（Train 64 のみ・同一 3 世代オンポリシー GRPO） | 空 | LLM 1 発のみ（AZR/探索/LUFFY なし） | **「普通の RLVR 単体」との厳密分離**（v1.0 実測 `8/64 = 12.50%`） |
| **`ablation_no_concept_lib`** | 進化 $\Delta\theta_k$ 維持 | **空へ剥奪** | ハイブリッド枠組み維持 | **AST `concept_lib` の因果必然性証明** |
| **`ablation_no_weight_update`** | **凍結 $\theta_0$（`lora_scale=0.0`）へ剥奪** | 進化 `concept_lib` 維持 | 進化ハイブリッド維持 | **ローカル重み自己進化の因果必然性証明** |
| **`no_llm_pure_search`** | **LLM ゼロ** | 進化 `concept_lib` 編入 | `obs_equiv_search` のみ（`timeout=2.0s`） | **既存 LLM 暗記依存の分離測定（§1 禁止②）** |

※**計算時間の公正再利用（決定論キャッシュ）**：v1.0 の `ablation_rlvr_train_only` は同一モデル・同一 `seed=0`・同一 Train 64 の純粋オンポリシー 3 世代で既に完了済みだが、`batch_size` を `4 -> 2` へ変更して GPU マージンを確保するため、Stage R2-1v2 では **新規チェックポイントディレクトリ `sandbox_outputs/rsi_r2/stage_r2_1v2_ckpts/` にて全 7 腕・`ablation_rlvr_train_only` を含む全条件を同一 `batch_size=2` で完全クリーン再計測** する（既存 `stage_r2_1_coevolution_seed0.json` と `stage_r2_1_ckpts/` は履歴として無改変保持！）。

---

## 5. 回帰テスト追加要件＆Stage R2-1v2（`seed=0`）定量 Go / No-Go ゲート

### 5.1 回帰テスト追加（`audit/test_rsi_r2_coevolution.py` へ 3 件追加、計 74 件以上全 PASS）
- **Test 6（AST 重複登録禁止テスト）**：同一本体の関数が `helper` と `expr` 双方に現れても **厳密 1 件のみ昇格（重複 0 件）** されること。
- **Test 7（Anti-Unification＋非自明 AZR フロンティアテスト）**：定数のみ異なる 2 つの検証済み解から汎用抽象関数が抽出されること、および AZR フロンティアフィルタが最小 12 基底 `obs_equiv_search` で即解できる自明課題を弾き、非自明合成課題のみ採択すること。
- **Test 8（プロンプト無汚染・SOAR 失敗後知恵ゼロ保証テスト）**：Stage R2-1v2 の全 LLM プロンプトに `concept_lib` 要約が 0 文字であり、GRPO 補助 SFT バッチに失敗後知恵ペアが 0 件（構文アンカーのみ）であることを機械検証。

### 5.2 Stage R2-1v2（`seed=0`）定量 Go / No-Go ゲート（`sandbox_outputs/rsi_r2/stage_r2_1v2_coevolution_seed0.json` 出力時点で必ず停止）
- **GO（Stage R2-2：3 シード本実証 `seed ∈ {0, 1, 2}` へ進出）**：v1.0 と完全同一の無緩和基準をすべて満たすこと：
  1. **Gate 0**：凍結 39 ファイル差分 0、不変 3 ファイル・両マニフェスト・v1.0 出力無改変、全 `pytest`（74 件以上）PASS、`EvalLeak == 0`、`Overlap == 0`、`CkptExact == True`、`Peak Process VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、`python_gpu_procs_after_exit == 0`、サブプロセス CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`。
  2. **Gate 1**：`concept_lib` 重複ゼロで昇格 `>= 1` 件（全 5 条件通過）、4-bit LoRA 重み更新確認（`max_abs_weight_delta > 0`）、ハイブリッド `solver_genome` 稼働。
  3. **Gate 2 & 3（封鎖 Hold-out 64 `pass@1` での 6 方向全勝）**：
     - `G_k > G_0` かつ改善幅 **`>= +6.0 pt`**（Stage R2-2 正式基準：3 シード計 192 評価で paired McNemar `p < 0.01` かつ `>= +10.0 pt`）
     - **`G_k > G_0_hybrid`**
     - **`G_k > ablation_rlvr_train_only`**
     - **`G_k > ablation_no_concept_lib`**
     - **`G_k > ablation_no_weight_update`**
     - **`G_k > no_llm_pure_search`**
  4. **Gate 4**：基礎構文 `6/6 (100%)`、`1D-ARC` Hold-out 54 および `MathAlgoArena` 16（実 Z3）で `G_0` 比 `delta >= -2.0 pt`。
- **NO-GO**：上記いずれか未達の場合は Stage R2-2 へ進まず停止し、独立監査へ提出する。
