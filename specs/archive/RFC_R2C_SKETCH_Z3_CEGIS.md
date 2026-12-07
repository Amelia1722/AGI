# RFC_R2C_SKETCH_Z3_CEGIS.md — Phase R2 Stage R2-C（Neurosymbolic Program Sketching × ローカル実 Z3 穴埋め CEGIS × 外部物理遮断ローカル独立運用）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN`（2026-11-30 制定 — Stage R2-B1v2 独立監査 §5.12 にて「4B は構造概念選択を 8/8 当てるが数値係数暗算のみ失敗する」原理限界が確定したことを受け、ユーザー承認［選択肢 1］により構造転換起票）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（§0 北極星・§1 6 大禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. アーキテクチャ全体像（System 1 ローカル 4B 構造スケッチ × System 2 ローカル実 Z3 厳密穴埋め）

Stage R2-B1v2 の実測（[AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md#L263-L274) §5.12）で、ローカル 4B は「どの抽象概念（`eval_polynomial` / `accumulate_prefix_scan` / `converge_state`）を使うべきか」の構造選択は高精度に行える一方、厳密な数値係数の暗算同定（`(4, -5)`, `(2, 4, 5)` 等）で原理限界に達することが確定した。本仕様では役割を以下の通り厳密分離する：

```text
[Phase A: 検証済み記号資産（既存 Stage R2-B1 Phase A キャッシュ再利用可）]
  └─ LILO AutoDoc `concept_lib`（3 関数, Dup=0, 実 Z3 TrainReg=0）
     + AST 決定論変換による「係数リテラル → HOLE_0..K」自動スケッチ化（外部 AI 追加呼出 0）

[Phase B: 外部 AI 物理遮断（AirGapGuard ON, external_ai_calls_phase_b == 0）]
  Task I/O (Blind) ──► Local Qwen3-4B (4-bit LoRA, System 1)
                         │ 構造スケッチ生成（例: concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)）
                         ▼
                       Local Z3 Sketch Solver (`.venv_solvers`, System 2, OS 隔離)
                         │ Train 可視例のみから HOLE_0..K を Z3 SMT で厳密求解
                         │ → HOLE ゼロの 100% 純粋 Python `def solve(x):` へ決定論確定
                         ▼
                       Immutable ConstitutionalJudge (実 Z3 形式反証 + OOD 検査)
                         │ 厳格二値報酬 (1.0 / 0.05 / 0.0)
                         ▼
                       2 段階ローカル進化: Sketch Cold-Start SFT → オンポリシー GRPO (+未見 AZR 課題)
```

---

## 2. ドメイン非依存 Z3 穴埋め合成器（`rsi/z3_sketch_synthesizer.py` 新設）

### 2.1 禁止①・禁止④（特化ルール禁止・暗記禁止）の機械強制
1. `rsi/z3_sketch_synthesizer.py` 内に特定ベンチマーク名・課題 ID・問題固有の分岐ロジックを 1 行も記述禁止（`audit_rsi_core_purity` PASS）。
2. **汎用穴プロトコル**：
   - Python スケッチ中の未定整数パラメータを識別子 `HOLE_0`, `HOLE_1`, ..., `HOLE_K` として表現する。
   - 過適合・補間暗記を防ぐため、**穴個数ハード上限を `1 <= num_holes <= min(8, max(1, len(train_examples) - 1))`** とする（訓練例数以上の自由度を禁止）。
3. **実 Z3（`.venv_solvers`）による記号実行＆穴埋め（OS 隔離サブプロセス）**：
   - `ToolExecutionProtocol.execute_python_json(..., use_solver_venv=True)` 経由で `.venv_solvers` の実 Z3 を起動する（1 スケッチあたり `timeout_sec = 3.0s`, `max_memory_mb = 512`, `allow_network = False`）。
   - `concept_lib` 関数および基本 Python 式（算術・比較・条件分岐・固定長ループ・タプル/リスト走査・剰余）を `z3.Int` 記号変数 `HOLE_k` に対して記号評価し、全 `train_examples` 上で `output == expected` を満たす整数モデルを Z3 で厳密求解する。
   - 解が得られた場合、AST 置換により全 `HOLE_k` を具体整数リテラルへ置き換えた **100% 純粋 Python コード（`HOLE` 残存 0・`z3` import 0）** を生成し、`audit_rsi_candidate_ast(code, allow_concept_lib=True, forbid_memorization=True)` を通過した候補のみ返却する。
   - **非穴コードの透過サポート**：4B が `HOLE_k` を含まない完全コードを出力した場合はそのまま透過検証する。
4. **決定論 AST スケッチ抽象化器（`abstract_program_to_sketch`）**：
   - 検証済み解コード（Phase A `refactored_solutions` 等）から、関数呼出引数・算術定数（ただし `0`/`1` の構造的インデックスやループ歩幅等の最小境界を除く、または規則的に選定された非自明係数リテラル）を自動で `HOLE_0..K` へ置換し、実際に Z3 穴埋め器で元プログラムと機能同値に復元できるものだけをスケッチ学習ペアとして採択する。

---

## 3. Phase B 外部物理遮断ローカル進化契約（`AirGapGuard` ON, `external_ai_calls_phase_b == 0`）

1. **Stage 2A：Sketch Cold-Start SFT（固定ベース $\theta_0$ への LoRA、`max_epochs <= 2.5`）**
   - Phase A 検証済み解のスケッチ抽象化ペア（具体係数を `HOLE_k` 化した構造スケッチ＋短推論）＋構文アンカー 6 問のみを用い、`Qwen/Qwen3-4B-Instruct-2507`（4-bit NF4, `PureTorchLoRALinear rank=8/alpha=16.0`, `PagedAdamW8bit`, `batch_size=1`）をウォームスタートする。
   - 具体係数を隠してスケッチ構造のみを学ばせることで、Train 数値の丸暗記を構造的に防止する。
2. **Stage 2B：オンポリシー Sketch-CEGIS GRPO＋未見 AZR 追加進化（2 世代）**
   - **KL 基準点の適正化（§5.12 課題の解消）**：GRPO の参照方策 $\pi_{\text{ref}}$ は、凍結 $\theta_0$ ではなく **Cold-Start 完了時点の LoRA（`init_adapter_dir`）の事前キャッシュ対数確率（追加 VRAM `0 MiB`）** とし、`mean_kl_vs_ref <= 0.50` を監視する。凍結ベース $\theta_0$ への非破壊性は、毎世代の `set_lora_scale(model, 0.0)` 誤差 `0.0` および汎用 Python 構文回帰 `6 / 6 (100%)` により独立保証する。
   - **オンポリシー探索＆厳格二値報酬**：未見ローカル AZR 合成課題（`>= 10` 課題、多様な係数・構造、`holdout_fingerprint_overlap == 0`）＋Train 8 問に対し、`G = 4` のロールアウトを生成（`REASONED_SOLVER_SYSTEM_PROMPT`＋低同期停止基準 `check_every=12`、`infer_batch_size=4`）。各候補は Z3 穴埋め器で具体 Python へ確定した後、OS 隔離検証（厳格二値報酬 `1.0 / 0.05 / 0.0`）で採点し、DAPO ゼロ分散除外 GRPO（`allow_off_policy=False`, $\beta_{\text{KL}} = 0.08$）で更新する。
   - **2 ターン CEGIS 実行反証（`solver_genome`）**：Turn 1 で Z3 穴埋め失敗（`UNSAT`）または訓練不一致だった場合、失敗種別（`Z3_UNSAT` / 反例 I/O / 例外）を構造化フィードバックして Turn 2 で別構造スケッチを生成させる（全比較群同一 `BudgetContract`）。

---

## 4. 2 段階 Fail-Fast 実行プロトコル＆定量 Go / No-Go ゲート

### 4.1 必須オフライン回帰テスト（`audit/test_rsi_r2c_sketch.py` 新設、5 件以上・全 pytest 96 件以上 PASS）
1. **Test 1（純粋性＆穴数上限）**：新規・改修ファイルに `pickle`/`torch.save`/`torch.load`/`app/`・特定ベンチ語彙がゼロ、`audit_rsi_core_purity` PASS、`num_holes > min(8, len(train)-1)` の過自由度スケッチを確実に拒否すること。
2. **Test 2（実 Z3 穴埋め＆具体 Python 確定）**：`.venv_solvers` の実 Z3 を用いて `concept_lib.eval_polynomial((HOLE_0, HOLE_1, HOLE_2), x)` や分岐付きスケッチから `(2, 4, 5)` 等の厳密整数解を復元し、確定コードに `HOLE`・`z3` が残らず `ConstitutionalJudge(enable_z3=True)` を通過すること。
3. **Test 3（AST スケッチ抽象化器＆無回帰復元）**：具体プログラムを `HOLE_k` スケッチへ抽象化し、Z3 穴埋め器で元の訓練例全一致コードへ決定論復元できること。
4. **Test 4（GRPO の Cold-Start 参照 KL 算出）**：CPU トイモデルで `init_adapter_dir` 参照対数確率による `mean_kl_vs_ref` が初期ステップ `0.0` 近傍から有限・安定に推移し、`set_lora_scale(model, 0.0)` 復元誤差 `0.0`・`safetensors` 往復誤差 `0.0` を維持すること。
5. **Test 5（モック Phase B `AirGapGuard` 遮断＋公平 7 群構造）**：`external_ai_calls_phase_b == 0`、`EvalLeak == 0`、全 7 群同一 `BudgetContract` 出力を検証。

### 4.2 Step 1（`--step1-only`, Train 8 問＋未見 AZR 10 問のみ・`holdout_touched == false`, 約 20–25 分）
出力先：`sandbox_outputs/rsi_r2c/stage_r2c_step1_profile_seed0.json`。以下 3 条件すべて PASS 時のみ Step 2 へ進出し、未達時は Hold-out 非接触のまま停止して独立監査へ提出する：
1. **条件 1（Phase A 再利用＆Z3 スケッチ復元）**：検証済み Phase A（`stage_r2b_1_step1_profile_seed0.json` SHA-256 照合・実 Z3 8/8 再確認・`concept_lib` 3 関数 Dup=0/TrainReg=0）から生成したスケッチを Z3 穴埋め器が **`>= 4 / 8`** 復元できること。
2. **条件 2（Phase B 外部遮断下での CEGIS 突破＆未見 AZR 活性）**：`AirGapGuard` ON（`external_ai_calls_phase_b == 0`）下にて、ローカル 4B＋Z3 穴埋め CEGIS が **Train 8 問で `>= 4 / 8`**（`concept_lib` 非 `None` 実呼出合格 `>= 3` 問）、かつオンポリシー GRPO で **`active_groups >= 3`（Cold-Start 非含有 AZR 含む）** および **`concept_called_passed_rollouts >= 3`**。
3. **条件 3（重み更新・KL・VRAM・衛生）**：`max_abs_weight_delta > 0`、`mean_kl_vs_ref <= 0.50`、`PeakProc <= 5,632 MiB`、`PeakGPU <= 9,216 MiB`、構文 `6/6`、`CkptExact == True`、`lora_scale=0.0` 誤差 `0.0`、`EvalLeak == 0`、`holdout_touched == false`。

### 4.3 Step 2（Step 1 通過時のみ：Phase B 2 世代完走＋Sealed Hold-out 8［Tier 2/3, 実 Z3］公平 7 群比較＋Gate 4）
出力先：`sandbox_outputs/rsi_r2c/stage_r2c_sketch_cegis_seed0.json`（完了時点で必ず停止・独立監査提出）。
- **公平 7 群（全群同一 `BudgetContract`：`max_turns=2`, `max_new_tokens=1024`, Z3 穴埋め `<= 3.0s/cand`, 実 Z3 最終審判）**：
  1. `G_0_local`（凍結 `Qwen3-4B`, 空 `concept_lib`, Z3 穴埋め有効, 2 ターン, `AirGapGuard` ON）
  2. `G_local_final`（提案：完全ローカル進化 LoRA＋LILO `concept_lib`＋Z3 穴埋め CEGIS, `AirGapGuard` ON, `external_ai_calls_phase_b == 0`）
  3. `agy_1shot_ref`（素の外部強 LLM `agy` 1-shot 参照：純粋評価専用）
  4. `ablation_sft_distill_only`（単純 Cold-Start SFT LoRA のみ・RLVR なし・空 `concept_lib`, `AirGapGuard` ON）
  5. `ablation_no_concept_lib`（進化 LoRA 維持・`concept_lib` 空へ剥奪, `AirGapGuard` ON）
  6. `ablation_no_weight_update`（獲得 `concept_lib`＋Z3 穴埋め維持・重み凍結 $\theta_0$［`lora_scale=0.0`］, `AirGapGuard` ON）
  7. `no_llm_pure_search`（LLM ゼロ・獲得 `concept_lib`＋汎用スケッチ候補のみの Z3 穴埋め対照, `AirGapGuard` ON）
- **無緩和 Go / No-Go ゲート（Stage R2-C `seed=0`）**：
  - **Gate 0**：凍結 39 ファイル差分 0、不変 3 ファイル・両マニフェスト・過去出力無改変、全 `pytest`（96 件以上）PASS、`EvalLeak == 0`、`Overlap == 0`、`external_ai_calls_phase_b == 0`、`CkptExact == True`、`PeakProc <= 5,632 MiB`、`PeakGPU <= 9,216 MiB`、`python_gpu_procs == 0`、`subproc_cuda_delta_median <= 32 MiB`、`ollama ps == 0.0 MiB`。
  - **Gate 1**：`concept_lib >= 2`（`ast_nodes >= 15`, 単一別名禁止, `reuse >= 2`, 重複 0, 実 Z3 `train_regression == 0`）、Phase B 外部遮断下でのローカル LoRA 更新（`max_abs_weight_delta > 0`）および `concept_lib` 実実行非 `None` 確認。
  - **Gate 2 & 3（Sealed Hold-out 8［Tier 2/3, 実 Z3］全勝）**：
    - `G_local_final > G_0_local` かつ改善幅 `>= +2 問 (+25.0 pt)`
    - `G_local_final >= agy_1shot_ref` かつ **Tier 3（`T3_01..T3_04`）で `>= 1 / 4`**
    - `G_local_final > ablation_sft_distill_only`
    - `G_local_final > ablation_no_concept_lib`
    - `G_local_final > ablation_no_weight_update`
    - `G_local_final > no_llm_pure_search`
  - **Gate 4**：汎用 Python 基礎構文 **`6 / 6 (100.0%)`** 維持、`list_functions`・`1D-ARC` 転移監視で `G_0_local` 比 `delta >= -2.0 pt`。
- **NO-GO**：いずれか未達の場合は次段へ進まず停止し、独立監査へ提出する。
