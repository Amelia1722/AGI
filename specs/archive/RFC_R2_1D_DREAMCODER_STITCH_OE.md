# RFC_R2_1D_DREAMCODER_STITCH_OE.md — Phase R2 Stage R2-1D DreamCoder/Stitch 型 ニューラル誘導・観測同値共進化 厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN`（2026-11-29 制定 — Stage R2-1v2 独立監査の 3 深層限界を受けて構造刷新、Stage R2-1D 実装・独立監査照合基準）  
**親仕様**: [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md) / [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)  
**制定根拠（Stage R2-1v2 独立監査 2026-11-29）**:
- Stage R2-1（v1・v2 計 9.2 時間の実測）により、「4-bit `3B` の 1 発自由 Python 文字列生成＋完全一致 AST マイニング」では ①Python 書き方揺れと再利用不足で概念が 3 世代で 1 関数しか生まれない、②1 発 `pass@1` が 3〜8/64 の極小ノイズ帯を抜け出せない、③1 ラン 5.2 時間を要する、という 3 つの構造限界が確定した。
- ユーザー承認（案 1）に基づき、**DreamCoder（Ellis et al., PLDI 2021）＋Stitch（Bowers et al., POPL 2023）** の原理を NEURO-RSI の不変憲章（凍結ベース 4-bit `3B` LoRA・ゼロドメイン語彙・不変審判 `ConstitutionalJudge`・公平 6 群比較・無緩和ゲート）へ厳密統合する。

---

## 1. アーキテクチャ全体像（3 層共進化 × 不変審判）

```text
[Wake Phase]  Task I/O (Blind) ──► 4-bit 3B Bi-Encoder (θ₀ + Δθ_t) [1 forward / task]
                                        │ 演算子・概念の優先対数確率 log P(op | x)
                                        ▼
                         Best-First 観測同値探索 (rsi/typed_oe_search.py)
                         (汎用ラムダ計算基底 + 進化 concept_lib、OS 隔離検証)
                                        │ 検証済み正規化式プログラム群 (Python コンパイル済)
                                        ▼
[Sleep 1: Abstraction]  Stitch 型トップダウン λ-圧縮 (rsi/stitch_compressor.py)
                         → ΔMDL > 0, reuse >= 2, train_regression == 0 の抽象概念を concept_lib へ昇格
                                        │
[Sleep 2: Dreaming/RL]  PCFG Dreaming (AZR 自己生成 300〜500 本, Overlap == 0, EvalLeak == 0)
                         + Train 実解群で 4-bit 3B LoRA Δθ_t を Bi-Encoder 対照学習 + KL (lora_scale=0.0)
                         + 汎用構文アンカー 6 問維持 (6/6)
```

---

## 2. ドメイン非依存・型付き汎用計算基底と重み付き観測同値探索（`rsi/typed_oe_search.py`）

### 2.1 禁止①（特化ツール・固定オペレータカタログ禁止）の絶対ロック
1. `rsi/typed_oe_search.py` 内に特定ベンチマーク名・カテゴリ名・ルール語彙は 1 語も記述禁止（`audit_rsi_core_purity` PASS）。
2. 初期基底 `CORE_PRIMITIVES` は、ドメイン非依存の **最小汎用関数型計算基底（厳格上限 `<= 20` 個の原始演算子のみ）** に限定する：
   - **定数・入力（3）**：`x`（入力）, `0`, `1`
   - **整数基本演算・述語（6）**：`inc (a+1)`, `dec (a-1)`, `add (a+b)`, `sub (a-b)`, `mod (a%b)`, `eq (a==b)`, `lt (a<b)`（計 7 なら全体 20 以内に収める）
   - **汎用シーケンス基本（7）**：`head (a[0])`, `tail (a[1:])`, `init (a[:-1])`, `last (a[-1])`, `rev (a[::-1])`, `sort (sorted(a))`, `len (len(a))`, `min`, `max`, `singleton ([a])`, `concat (a+b)` の中から厳格に合計 **`<= 20` 個** に収める
   - **汎用高階コンビネータ（3）**：`map_fn(f, seq)`（単項関数適用）, `filter_fn(pred, seq)`（述語フィルタ）, `scanl_fn(op, seq)` または `fold_fn(op, seq)`（左畳み込み／累積走査）
   - **厳禁**：特定ベンチ特有の複合ルール（例：出現頻度置換、桁分解、重複除去、n 番目削除専用関数等）を初期基底へ 1 つでも書くことを絶対禁止する。
   - **反チート定量上限（機械強制）**：初期一様探索 **`no_llm_g0_uniform`**（空 `concept_lib`・重みなし・同一予算）の Sealed Hold-out 64 解決率が **`<= 30.0%`** に収まることをゲートで強制検証する。

### 2.2 型付き Best-First 観測同値探索契約
- 各式ノードは型タグ（`INT`, `BOOL`, `LIST_INT`, `FN_I2I`, `FN_I2B`, `FN_II2I` 等）と正規化 S 式木（`ExprNode`）を保持する。
- **優先度関数（ニューラル誘導の接点）**：
  $$\text{cost}(e) = \sum_{\text{op} \in e} w_{\text{op}}, \quad w_{\text{op}} = -\log P_{\text{guide}}(\text{op} \mid x) + \alpha_{\text{size}}$$
  - 一様探索（`no_llm_pure_search`）では全利用可能演算子に対して一様分布 $P_{\text{unif}}(\text{op}) = 1 / |\mathcal{O}|$ を用いる。
  - ニューラル誘導探索（`G_0`, `G_k`, `ablation_*`）では、認識モデルが出力した $P_{\theta}(\text{op} \mid x)$ を用いて **高確率の基底・獲得概念ほど優先的に展開（Best-First Priority Queue）** する。
- **観測同値枝刈り（Observational Equivalence）**：同一型かつ訓練例入力列 `(x_1, ..., x_m)` 上の評価出力タプルが一致する部分木は、最小優先度コストの代表 1 個のみ保持し冗長探索を枝刈りする（`ast.While` 不使用・有界サイズ・例外安全）。
- **Python コンパイルと不変審判検証**：発見された全 `ExprNode`（および使用した `concept_lib` 抽象関数）は **100% 標準の純粋 Python コード（`def solve(x): ...`＋`import concept_lib`）へ決定論コンパイル** し、不変審判 `ConstitutionalJudge.verify_candidate(task, code)`（OS 隔離＋AST 暗記検閲＋封鎖 8 テスト全一致）で最終採点する。

---

## 3. Stitch 型トップダウン $\lambda$-圧縮器（`rsi/stitch_compressor.py`）

### 3.1 アルゴリズム仕様（Bowers et al., POPL 2023 準拠・ドメイン非依存）
- 入力：現世代の Train 検証済み正規化式コーパス $\mathcal{C} = \{e_1, \dots, e_M\}$（すべて distinct な課題指紋）＋既存 `concept_lib`。
- **トップダウン $\lambda$-抽象化探索**：
  - コーパス内の全部分木に対し、0〜2 個の引数スロット（`#0`, `#1`）を持つ抽象パターン $\lambda \#0\,(\#1).\, B$ をトップダウンに展開・分岐限定（Branch-and-Bound）し、厳密な MDL 圧縮利得：
    $$\Delta\text{MDL}(\Lambda) = \left(\sum_{e \in \mathcal{C}} \text{size}(e)\right) - \left(\text{size}(\Lambda) + \sum_{e \in \mathcal{C}} \text{size}(\text{rewrite}(e, \Lambda))\right)$$
    を最大化する非自明抽象概念を機械発見する。
- **5 条件厳格昇格ゲート（Gate 1 準拠・重複ゼロ）**：
  1. `delta_mdl > 0`（厳密なコーパス圧縮利得が正）かつ `body_size >= 3`（単一プリミティブ別名禁止、Python コンパイル後 `ast_nodes >= 15` または式木非自明ノード数 `>= 4` かつ単一演算子ラッパー禁止 — 監査ログへ `expr_size` と Python `ast_nodes` の双方を記録）。
  2. `reuse >= 2`（2 課題以上の検証済み解で実際に置換・非 `None` 貢献）。
  3. `train_regression == 0`（書き換え後の全 Train 解が `ConstitutionalJudge` で無回帰一致）。
  4. 正規化ラムダ本体ダンプによる **重複ゼロ保証（`duplicate_count == 0`）**・`audit_rsi_candidate_ast` PASS・`ast.While` 禁止。
  5. 2 世代連続で新規解・書き換えへの貢献が `0` の死蔵概念は自動枝刈り。

---

## 4. 固定ベース 4-bit `3B` Bi-Encoder 認識モデル＋Dreaming エンジン（`rsi/dreamcoder_engine.py`）

### 4.1 固定ベース Bi-Encoder 認識アーキテクチャ（高速 1-Forward・動的 `concept_lib` ゼロショット対応）
- **ベースモデル**：凍結 4-bit NF4 `Qwen/Qwen2.5-Coder-3B-Instruct`（$\theta_0$, `quantize_4bit=True`, `batch_size <= 2`, Chunked CE, `gradient_checkpointing=True`, `enable_input_require_grads()`）＋単一 `PureTorchLoRALinear`（`rank=8`, `alpha=16.0`, $\Delta\theta_t$）。
- **Bi-Encoder 演算子・概念スコアリング（出力層固定の限界を突破）**：
  - 課題側表現：$h_{\text{task}}(x) = \text{Normalize}(\text{MeanPoolLastHidden}_{\theta_0 + \Delta\theta_t}(\text{blind\_prompt}(x)))$（**1 課題につき 1 回の forward パスのみ・自己回帰生成 0 回！**）。
  - 演算子／概念側表現：各基底演算子および動的に昇格された各 `concept_lib` 抽象概念の正規化コード表現 $c_{\text{op}}$ に対し $h_{\text{op}} = \text{Normalize}(\text{MeanPoolLastHidden}_{\theta_0 + \Delta\theta_t}(c_{\text{op}}))$ を計算。
  - 認識分布：
    $$P_{\theta_0 + \Delta\theta_t}(\text{op} \mid x) = \operatorname{softmax}_{\text{op} \in \mathcal{O}_t}\!\left(\frac{h_{\text{task}}(x)^\top h_{\text{op}}}{\tau}\right) \quad (\tau = 0.07)$$
  - **重要利点**：①Sleep 1 で新しい概念 `fn_k` が増えてもモデル形状変更ゼロで即座に優先確率を算出可能、②`set_lora_scale(model, 0.0)` により凍結ベース $\theta_0$ への厳密切替（`ablation_no_weight_update` および KL 正則化）が追加 VRAM `0 MiB` で成立、③`lm_head` 自体は構文アンカー 6 問の補助損失（$\lambda_{\text{SFT}} = 0.05$）で保護し基礎構文 **`6/6 (100%)`** を毎世代維持！

### 4.2 Dreaming（Helmholtz / AZR 自律課題生成）と認識モデル学習
- **Sleep 2（Dreaming / AZR）**：現世代の確率文法（基底＋獲得済み `concept_lib`）から、CPU 上で **300 本／世代** のランダム合成プログラムをサンプリングし、Train 64 の入力集合上で評価して決定論・非恒等・非定数・型整合・**Hold-out 指紋重複 `Overlap == 0`**・`EvalLeak == 0` を満たす合成課題（最大 `200` 問／世代）を自動生成する（所要数秒）。
- **認識重み更新（独立サブプロセス隔離実行）**：
  - 実解集合（Train 64 で発見された全プログラム：重み $w_{\text{real}} = 3.0$）＋Dreaming 合成集合（最大 200 問：重み $w_{\text{dream}} = 1.0$）に対し、各プログラムが使用した演算子・概念の多ラベル負の対数尤度（または正規化頻度分布との交差エントロピー）＋`set_lora_scale(model, 0.0)` との KL 正則化（$\beta_{\text{KL}} = 0.04$）＋汎用構文アンカー 6 問の補助 CE（$\lambda_{\text{SFT}} = 0.05$）で 4-bit LoRA $\Delta\theta_t$ を更新し、`safetensors`＋SHA-256 検証＋往復 `max_abs_diff == 0.0` を保存する。

---

## 5. 厳格公平 6 群比較契約（全群同一 `BudgetContract`・禁止⑤完全遵守）

評価時の探索予算は全群で完全統一する：**`max_nodes = 15,000`, `timeout_sec = 3.0s / task`**（全 64 問で CPU 1〜3 分）。すべての候補は Python コンパイル後に不変審判 `ConstitutionalJudge` で採点する。

| 群 ID | 認識重み | `concept_lib` | Dreaming / AZR | 検証する因果仮説 |
| :--- | :--- | :--- | :--- | :--- |
| **`G_0`** | 凍結 $\theta_0$ Bi-Encoder（1 forward） | 空 | なし | 進化前ベースライン（凍結 3B 誘導＋初期基底のみ） |
| **`G_k`（提案）** | 進化 $\Delta\theta_k$（4 世代 Wake-Sleep） | 進化 Stitch `concept_lib` | あり（毎世代 200 問） | **提案手法（重み × Stitch 概念 × 観測同値探索 × Dreaming）** |
| **`ablation_train_only`** | 進化 $\Delta\theta_{\text{tr}}$（Train 64 実解のみ 4 世代学習） | 空 | なし | **通常 Train のみ学習対照（Dreaming/概念なし）** |
| **`ablation_no_concept_lib`** | 進化 $\Delta\theta_k$ 維持 | **空へ剥奪** | （学習時あり） | **Stitch `concept_lib` の因果必然性証明** |
| **`ablation_no_weight_update`** | **凍結 $\theta_0$（`lora_scale=0.0`）へ剥奪** | 進化 `concept_lib` 維持 | （学習時あり） | **ニューラル重み自己進化の因果必然性証明** |
| **`no_llm_pure_search`** | **LLM ゼロ（一様優先度）** | 進化 `concept_lib` 編入 | なし | **LLM ゼロ純粋探索対照（§1 禁止②）** |
| **`no_llm_g0_uniform`（反チート監視）** | **LLM ゼロ（一様優先度）** | 空 | なし | **禁止①反チート監視（Hold-out `<= 30.0%` 強制）** |

---

## 6. オフライン単体テスト要件＆Stage R2-1D（`seed=0`）定量 Go / No-Go ゲート

### 6.1 必須オフライン回帰テスト（`audit/test_rsi_r2_dreamcoder.py` 新設、5 件以上・計 79 件以上全 PASS）
1. **Test 1（Gate 0 純粋性＆基底上限）**：`rsi/typed_oe_search.py`・`rsi/stitch_compressor.py`・`rsi/dreamcoder_engine.py`・`rsi_r2_1d_dreamcoder_run.py` に `pickle`/`torch.save`/`torch.load`/`app/`・特定ベンチ語彙がゼロ、`len(CORE_PRIMITIVES) <= 20`、`audit_rsi_core_purity` PASS。
2. **Test 2（型付き観測同値探索＆Python コンパイル検証）**：高階コンビネータ（`map`/`filter`/`scanl`）と観測同値枝刈りが動作し、発見式が `ConstitutionalJudge` 通過可能な純粋 Python へコンパイルされること、および高優先度誘導で探索ノード数が一様探索より有意に減少すること。
3. **Test 3（Stitch トップダウン $\lambda$-圧縮＆重複ゼロ検証）**：共通部分木（定数・引数スロット `#0` 含む）から $\Delta\text{MDL} > 0$・`reuse >= 2`・`train_regression == 0` の抽象概念が昇格し、重複 0 件・単一別名拒否・2 世代ゼロ貢献自動枝刈りが機能すること。
4. **Test 4（Bi-Encoder 認識モデル＋`lora_scale=0.0`＋`safetensors` 往復検証）**：CPU トイモデルで動的追加概念へのゼロショットスコア計算・対照/CE 損失の非ゼロ勾配・`set_lora_scale(model, 0.0)` 厳密復元・`safetensors` 往復 `max_abs_diff == 0.0` を検証。
5. **Test 5（オフライン 3 世代モック Wake-Sleep＆全 7 群・ゼロリーク検証）**：Dreaming `Overlap == 0`・`EvalLeak == 0`・全 7 群同一 `BudgetContract` 出力・Gate 4 構造を検証。

### 6.2 Stage R2-1D（`seed=0`, 4 世代）定量 Go / No-Go ゲート（`sandbox_outputs/rsi_r2/stage_r2_1d_dreamcoder_seed0.json` 出力時点で必ず停止）
- **GO（Stage R2-2：3 シード本実証 `seed ∈ {0, 1, 2}` へ進出）**：
  1. **Gate 0**：凍結 39 ファイル差分 0、不変 3 ファイル・両マニフェスト・過去出力無改変、全 `pytest`（79 件以上）PASS、`EvalLeak == 0`、`Overlap == 0`、`CkptExact == True`、`Peak Process VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、`python_gpu_procs_after_exit == 0`、サブプロセス CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`、**`no_llm_g0_uniform` Hold-out `<= 30.0%`（反チート上限）**。
  2. **Gate 1**：Stitch `concept_lib` 昇格 **`>= 2` 件**（`duplicate_count == 0`, $\Delta\text{MDL} > 0$, `reuse >= 2`, `train_regression == 0`）、4-bit LoRA 重み更新（`max_abs_weight_delta > 0`）、重み誘導探索稼働。
  3. **Gate 2 & 3（Sealed Hold-out 64 上での 5 方向全勝）**：
     - **`G_k > G_0` かつ改善幅 `>= +6.0 pt`**（Stage R2-2 正式基準：3 シード計 192 評価で paired McNemar **`p < 0.01`** かつ **`>= +10.0 pt`**）
     - **`G_k > ablation_train_only`**
     - **`G_k > ablation_no_concept_lib`**
     - **`G_k > ablation_no_weight_update`**
     - **`G_k > no_llm_pure_search`**
  4. **Gate 4（破滅的忘却ゼロ・外部異領域転移）**：汎用 Python 基礎構文回帰 **`6 / 6 (100.0%)`** 維持、かつ外部異領域 **`1D-ARC` Hold-out 54 問**・**無改変 `MathAlgoArena` 16 問（実 Z3）** で `G_0` 比 `delta >= -2.0 pt`。
- **NO-GO**：上記いずれか未達の場合は Stage R2-2 へ進まず停止し、独立監査へ提出する。

---

## 7. Stage R2-1D2 実装欠陥修正契約（2026-11-29 独立監査 §5.8 反映・§6.2 無緩和基準不変）

Stage R2-1D（`seed=0`）の独立監査（[AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md#L208-L224) §5.8）で特定された **4 件の実装欠陥のみを修正** し、§6.2 の定量 Go/No-Go 基準・`CORE_PRIMITIVES <= 20`・公平 7 群 `BudgetContract` は **一切緩和せず** 再検証する（既存出力 `sandbox_outputs/rsi_r2/stage_r2_1d_dreamcoder_seed0.json` は無改変保全し、新規出力は `sandbox_outputs/rsi_r2/stage_r2_1d2_dreamcoder_seed0.json` とする）。

### 7.1 必須修正 4 項目
1. **探索スループット高速化＋`pair_caps` 早期閉鎖解消（`rsi/typed_oe_search.py`）**：
   - `EvolvedConcept` および `lam1`/`lam2`（`FN_I2I`, `FN_I2B`, `FN_II2I`）を探索開始時・バンク登録時に安全な事前コンパイル済クロージャへ変換し、`_eval_op_on_entries` 内の `eval_expr_on_input` 再帰呼出しを排除する（`ast.While` 禁止・`_MAX_SEQ_LEN`/`_MAX_INT_ABS` 有界・例外安全を維持）。
   - `pair_caps` および `bank[T_INT]` ラムダ生成上限の早期閉鎖を解消し、単項スライス概念の優先度上昇時でも二項・高階演算の展開経路が閉鎖されない構造にする。
   - タイムアウト監視間隔を `(nodes_explored & 15) == 0` へ精緻化する。
2. **Stitch 意味的観測同値排除＋単一演算子連鎖禁止（`rsi/stitch_compressor.py`）**：
   - Train プローブ入力集合（16 件）上で、候補概念の出力が単一コア演算子・サイズ `<= 3` の基本式・または既存 `concept_lib` 概念と完全一致する場合は昇格拒否する（例：`[x[::-1][::-1][0]]` の二重反転迂回を排除）。
   - 基底プリミティブへ完全展開した際の異なる実演算子種類数 `distinct_core_ops >= 2` を必須とし、同一演算子の単純反復（例：`tail` の 6 重適用）を昇格拒否する。
3. **Dreaming 71% 概念偏重の撤廃と KL 抑制（`rsi/dreamcoder_engine.py`）**：
   - `force_concept`（50% 強制注入）を廃止し、Dreaming での概念選択確率は有界（上限 `<= 0.20`、Dream 全体での概念含有率 `<= 30%`）とする。
   - Bi-Encoder 学習ミニバッチは実解と Dream の層化サンプリング（実解の総勾配寄与 `>= 50%`）とし、`beta_kl` を `0.12` へ引き上げて KL 膨張を抑制する。
4. **`concept_lib` 非 `None` 呼出トレーサ修正（`rsi/dreamcoder_engine.py`）**：
   - 存在しないキー `"concept_lib_non_none_called"` への参照を修正し、OS 隔離実行下で `concept_lib.<fn>` が実際に呼び出され非 `None` 値を返却したことを正確に計測・記録する。

### 7.2 2 段階実行ゲート（10 分 Train-Only 事前プロファイル → 本走）
- **Step 1（`--profile-only`, Train 64 のみ・Hold-out 一切非接触, 約 10 分）**：以下 2 条件を両方満たした場合のみ Step 2（本走）へ進む。未達時は本走せず停止し報告する。
  1. 未解 Train 6 課題の 1.0 秒ベンチマークで、概念 4 件導入時でも **`>= 1,500` ノード/秒** かつ概念なし比のスループット低下 **`<= 25%`**。
  2. Train 64 の Gen 1〜2 試験で、昇格概念が `distinct_core_ops >= 2`・意味的重複 `0` を満たし、かつ Bi-Encoder 学習の **`mean_kl <= 0.60`**。
- **Step 2（本走 `seed=0`, 4 世代＋公平 7 群＋Gate 4）**：§6.2 の全無緩和基準で最終 Go / No-Go を判定し停止する。
- **追加オフライン回帰テスト（`audit/test_rsi_r2_dreamcoder.py` へ 3 件追記、計 82 件以上全 PASS）**：
  - **Test 6**：コンパイル済概念クロージャ評価が `eval_expr_on_input` と 100% 出力一致し、かつ未解課題の概念あり探索スループット低下が許容範囲内であること。
  - **Test 7**：Stitch が意味的等価な二重反転迂回（`concept(rev(#0))` 等）および単一演算子連鎖（`tail(tail(...))`）を確実に拒否すること。
  - **Test 8**：`concept_lib` 呼出トレーサが実際の非 `None` 呼出で `True`、未呼出で `False` を正確に返すこと、および Dreaming の概念含有率が `<= 35%` に収まること。

