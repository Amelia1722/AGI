# RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md — Phase R2 Stage R2-F（ローカル RTX 3080 単機完結 × 厳密仕様・単体テスト・Z3 性質検証による階層合成実験炉 × 3 位一体複利自己進化）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN`（2026-12-01 制定 — Stage R2-D §5.16 によるローカル 4B × 盲検 I/O 限界確定および Stage R2-E Colab A100 割当不可・高運用摩擦を受け、ユーザー承認［選択 1：Colab 路線損切り・ローカル RTX 3080 完全自動完結の本丸回帰］により起票）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（v2.9、§0 北極星・§1 6 大禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. 設計理念と北極星への回帰（なぜ「厳密仕様＋階層合成」か）

1. **盲検 I/O 逆算の罠からの脱却**：`MathAlgoArena`（無改変保全・Phase R2.5 へ送付）は「数点の数字から未説明アルゴリズムを当てさせる盲検パズル」が律速となり、ローカル 4B が 4 パラダイム連続で入口（Train 2/8）を越えられず、肝心の **世代進化・概念複利・重み更新・3 重アブレーション** の検証に到達できなかった。
2. **北極星（§0.3）への正面挑戦**：2025–2026 年先行研究（*CLEVER* / *BigCodeBench* / *VeRPO* / *HPRL*）の知見を統合し、**「自然言語＋数学的厳密仕様 → 隠蔽単体テスト＋OOD 極値テスト＋実 Z3 性質検証」で評価される 4 層階層合成実験炉（`CompositionalSpecArena`）** を凍結構築する。
3. **100% ローカル RTX 3080・外部 AI ゼロ・人間手動操作ゼロ**：
   - 使用モデル：`Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4 + `StaticCache` + `PureTorchLoRALinear rank=8/alpha=16.0` + `PagedAdamW8bit` + Chunked CE、`PeakProc <= 5,632 MiB`, `PeakGPU <= 9,216 MiB`）。
   - 外部 AI 呼出：**全フェーズを通じて `0` 回（`external_ai_calls == 0`、`AirGapGuard` 常時 ON）**。Colab・Google Drive・Ollama 一切不使用。

---

## 2. 凍結ベンチマーク仕様：`CompositionalSpecArena`（全 40 課題・SHA-256 凍結）

- **不可侵保全**：凍結 39 ファイル、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）、既存マニフェスト（`manifest_r2.json`, `manifest_r2_lf.json`）は 1 バイトも変更禁止。
- **配置とドメイン純粋性**：
  - ベンチ定義データ：`data/r2f_compositional_spec/tasks_r2f_frozen.json` および SHA-256 マニフェスト `data/r2f_compositional_spec/manifest_r2f.json`（Step 0 実行前に生成・凍結し以後改変禁止）。
  - 環境アダプタ：`envs/compositional_spec_arena.py`（`rsi/` コア外に配置し、`rsi/` コアへ特定課題語彙や解法を一切書かない。`audit_rsi_core_purity` PASS 厳守）。
- **4 層階層構成（事前固定・変更厳禁・Hold-out は Step 2 まで完全封鎖）**：
  - **Train（16 課題：学習・概念抽出・自己進化に使用）**：
    - **Tier 0（基礎抽象プリミティブ・8 課題）**：明確な仕様を持つ非自明アルゴリズム部品（例：閉区間集合の正規化・統合、法 $m$ 上の多項式演算、決定性有限状態トランスデューサ遷移、RPN／括弧付き式スタック評価、半環上の疎ベクトル演算、単調エンベロープ走査、ランレングス符号化・復号、重み付き DAG トポロジカル緩和）。各課題に可視例 4 件＋隠蔽単体テスト 12 件（境界・極値・大規模 $N$ 含む）＋可能な課題に実 Z3 性質検証を付与。
    - **Tier 1（2 段合成仕様・8 課題）**：Tier 0 の 2 種のアルゴリズム概念を結合し、境界条件・不変量・計算量制約を課した 2 段合成課題。
  - **Sealed Hold-out（24 課題：Step 2 最終評価まで 1 バイトも非接触、`EvalLeak == 0`）**：
    - **Tier 2（未見 3 段 OOD 合成・12 課題）**：Train に出現しない 3 概念の未見組合せ＋未見パラメータ／法／記号命名変更（暗記無効化）。
    - **Tier 3（深層 4 段 OOD＋計算量／Z3 性質ストレス・12 課題）**：4 段合成または大規模 $N$（$O(N^2)$ 素朴解をタイムアウト撃墜）・実 Z3 性質反証を含む高難度課題。
- **審判契約**：すべての候補コードは OS 隔離（`ToolExecutionProtocol`, `timeout=3.0s`, `max_memory_mb=512`, `allow_network=False`）＋`audit_rsi_candidate_ast`（危険操作・暗記テーブル拒否）＋12 件隠蔽テスト全通過＋対象課題の実 Z3 性質検証（`.venv_solvers`）で厳密判定する。

---

## 3. 3 位一体 NEURO-RSI 自己進化アルゴリズム（Stage R2-F 本系）

1. **概念ライブラリ複利進化（`concept_lib`）**：
   - 検証通過した Train（および AZR）解法から、AST 機械抽出＋重複排除＋AutoDoc 要約により非自明関数（`ast_nodes >= 15`、単一組込別名禁止、`reuse >= 2`、全既解 Train 回帰 0 件）を `concept_lib` へ昇格する。
   - **世代間複利**：Gen 1 で Tier 0 から抽出した検証済み部品を Gen 2 の Tier 1・AZR 合成で呼び出して再帰的に高次部品を積み上げる。
2. **思考・実行反証ループ（`solver_genome`）**：
   - 既検証の OS 隔離 2 ターン実行反証ループ（Turn 1 生成 → 可視 Train 例 4 件＋Z3 性質の実行失敗要約 `<= 240 文字` → Turn 2 自己修正）を、全比較群で同一の `BudgetContract` にて運用する。
3. **固定ベース LoRA 重み更新（*VeRPO* 型密検証報酬 GRPO ＋ AZR 合成カリキュラム）**：
   - **密報酬設計（0/1 断崖の解消）**：各ロールアウトの報酬を
     $$R = 0.5 \cdot r_{\text{visible\_pass\_frac}} + 1.0 \cdot \mathbb{I}[\text{all\_train\_pass}] + 0.25 \cdot \mathbb{I}[\text{all\_train\_pass} \land \text{concept\_lib\_used}] + 0.15 \cdot \mathbb{I}[\text{z3\_prop\_ok}]$$
     とし、完全未解決グループでも部分単体テスト通過率の差分から有効な GRPO 勾配（`active_groups`）を立たせる（ただし昇格・テスト合格判定は常に厳格 100% 全通過のみ）。
   - **AZR 合成カリキュラム**：検証済み `concept_lib` 関数群から未見の合成仕様と検証済み入出力テストを自律生成（Train のみ・`EvalLeak == 0`）し、オンポリシー GRPO の訓練分布を拡張する。
   - **KL・破滅的忘却制御**：`kl_ref_mode="init_adapter"`（`mean_kl_vs_ref <= 0.50`）、固定ベース LoRA 原則（`lora_scale=0.0` 誤差 `0.0`、`safetensors` 往復誤差 `0.0`）、毎世代汎用構文回帰 `6 / 6` 維持。

---

## 4. 段階ゲート（Fail-Fast 厳守・各 Step 完了時に停止し独立監査提出）

### 4.1 Step 0：ベンチマーク凍結・オフラインテスト・難易度キャリブレーション（所要目安 10〜15 分・Hold-out 非接触）
1. **必須オフライン回帰テスト（`audit/test_rsi_r2f_comp_spec.py` 新設・5 件以上、全 pytest 117 件以上 PASS）**：
   - Test 1（純粋性・不可侵）：凍結 39 差分 `0`、不変 3 ファイル・既存マニフェスト無改変、`audit_rsi_core_purity` PASS、ゼロ `pickle`/`torch.save`/`app/`。
   - Test 2（40 課題リファレンス解全通過）：全 40 課題の公式リファレンス解が OS 隔離実行＋隠蔽テスト 12 件＋実 Z3 性質検証を `40 / 40 (100%)` 通過し、ダミー解（`return None` / 暗記テーブル）が全件拒否されること。
   - Test 3（凍結マニフェスト整合＆ゼロリーク）：`manifest_r2f.json` の SHA-256 完全一致、Train 16 と Hold-out 24 の ID・仕様・テスト重複が `0`、`BlindSpecView` に隠蔽テストやリファレンス解が 1 バイトも露出しないこと（`EvalLeak == 0`）。
   - Test 4（密報酬 GRPO・`concept_lib` 昇格契約）：モックモデルで *VeRPO* 密報酬が部分通過差分から非ゼロ advantage を生成し、かつ昇格は全通過のみに限定されること。
   - Test 5（`AirGapGuard`・`no_llm_pure_search` 対照）：`external_ai_calls == 0` 下で純粋探索対照が同一 `BudgetContract` で動作すること。
2. **Step 0 実機キャリブレーション（Train 16 問のみ・`holdout_touched == False`、`sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json`）**：
   - 素の `Qwen/Qwen3-4B-Instruct-2507`（`G_0`、4-bit NF4 + `StaticCache`、2 ターン実行反証付）を **Train 16 問のみ** で計測する。
   - **Step 0 厳格 GO 基準（ベンチ弱体化・0% 断崖の両方を機械封鎖）**：
     - 凍結 39 差分 `0`、全 pytest PASS、`40/40` リファレンス全通過、`holdout_touched == False`、`EvalLeak == 0`、`external_ai_calls == 0`、構文 `6/6`、VRAM 上限遵守（`PeakProc <= 5,632 MiB`, `PeakGPU <= 9,216 MiB`, `python_gpu_procs == 0`, `ollama ps == 0.0 MiB`）。
     - **難易度適正窓**：`G_0` の Train 16 問正答数が **`>= 4 / 16 (25.0%)` かつ `<= 12 / 16 (75.0%)`**、かつ **Tier 1（2 段合成 8 問）の `G_0` 正答数が `<= 5 / 8 (62.5%)`** であること（簡単すぎ・難しすぎを即検知して停止）。

### 4.2 Step 1：2 世代ローカル自己進化事前プロファイル（Step 0 GO 後・Train 16 + AZR のみ・Hold-out 非接触、所要目安 15〜25 分）
- Gen 1 → Gen 2 のローカル自己進化（`concept_lib` 抽出＋AZR 合成課題＋*VeRPO* 密報酬 GRPO）を実行し、以下を確認して停止・独立監査提出：
  - `concept_lib` 非自明昇格関数 `>= 3` 件（`ast_nodes >= 15`, `reuse >= 2`, `train_regression == 0`）。
  - GRPO `active_groups >= 4`、`dW > 0`、`mean_kl_vs_ref <= 0.50`、構文 `6/6`、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`。
  - Train 16 正答数が `G_0` から明確前進（`>= G_0 + 2` 問、かつ `concept_lib` 実呼出解決 `>= 3` 問）。

### 4.3 Step 2：Sealed Hold-out 24（Tier 2/3）公平 6 群実証・統計検定（Step 1 GO 後・無緩和出口基準）
- 初めて封鎖 Hold-out 24 課題（3 シード計 72 評価）を開封し、全群同一 `BudgetContract`・`external_ai_calls == 0` で 6 群比較を実施する：
  1. `G_0`（ベース 4B）
  2. `ablation_train_only`（Train 16 通常 SFT/GRPO のみ、`concept_lib`・AZR なし）
  3. `ablation_no_concept_lib`（進化 LoRA 維持、`concept_lib` 剥奪）
  4. `ablation_no_weight_update`（進化 `concept_lib`＋`solver_genome` 維持、LoRA `scale=0.0`）
  5. `no_llm_pure_search`（LLM ゼロ純粋探索対照）
  6. `G_local_final`（3 位一体 NEURO-RSI フル構成）
- **Phase R2 正式 PASS 出口基準（無緩和）**：
  - **Gate 0**：不可侵・`EvalLeak == 0`・VRAM・`CkptExact`・`external_ai_calls == 0` 全 PASS。
  - **Gate 1**：`concept_lib`（`ast_nodes >= 15`, `reuse >= 2`, `train_regression == 0`）× `solver_genome` × 固定ベース LoRA 重み更新の 3 位一体実証。
  - **Gate 2**：Sealed Hold-out 24（3 シード計 72 評価）にて `G_local_final > G_0` かつ **paired McNemar `p < 0.01`・改善幅 `>= +10.0 pt`**。
  - **Gate 3**：3 重アブレーション崩壊（`G_local_final > ablation_train_only`・`> ablation_no_concept_lib`・`> ablation_no_weight_update`）および `> no_llm_pure_search` を同時実証。
  - **Gate 4**：構文回帰 `6/6 (100%)` 維持、および無改変 `1D-ARC` Hold-out（`manifest_r2.json`）/`MathAlgoArena` 監視での破滅的忘却ゼロ（`delta >= -2.0 pt`）。
