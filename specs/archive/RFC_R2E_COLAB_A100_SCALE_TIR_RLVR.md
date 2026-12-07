# RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md — Phase R2 Stage R2-E（Colab A100 × `Qwen/Qwen3-14B` 自然長尺ハイブリッド思考 × 多ターン REPL × 実 Z3 穴埋め × ReTool 型 TIR-RLVR）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN`（2026-12-01 制定 — Stage R2-D Step 0-I 独立監査 §5.16 にてローカル 4B × `MathAlgoArena` 盲検 I/O 逆算の原理限界が独立 4 パラダイム目で確定したことを受け、ユーザー承認［選択 1 → `3, 1, 2`：Colab A100 ＋ Google Drive ノートブック ＋ Colab 上 `AirGapGuard` 完結・`Qwen3-14B` 起点］により起票）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（v2.8、§0 北極星・§1 6 大禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. アーキテクチャ全体像（14B ハイブリッド自然思考 × OS 隔離 REPL × 実 Z3 × A100 学習）

Stage R2-B〜R2-D で実証された 2 つの限界（①4B モデルの盲検 I/O 構造帰納断崖、②`Thinking-2507` に対する 1k 強制切断による Post-Think CoT Leakage）を同時に突破するため、**Colab A100（40 GB / 80 GB）** 上でハイブリッド思考対応モデル **`Qwen/Qwen3-14B`**（4-bit NF4 + `bfloat16` compute）を単一ロードし、同一重みのまま思考モードを切替えて運用する。

```text
[ローカル Windows 開発・監査機]
  ├─ 実装・オフライン回帰テスト全 PASS（凍結 39・不変 3・両マニフェスト無改変）
  └─ Google Drive (/MyDrive/NEURO_RSI_R2E/) へ同期 → Colab 成果物を回収し独立監査

[Colab A100 ランタイム（Linux, GPU 40/80 GB, 実 Z3 インストール済）]
  ├─ Setup（Phase B 開始前のみオンライン）：Drive マウント・z3-solver/deps 導入・Qwen/Qwen3-14B 事前キャッシュ
  ├─ AirGap ロック：HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, AirGapGuard ON (external_ai_calls_phase_b == 0)
  ├─ [Step 0: 10〜15 分 Fail-Fast A/B スモーク（Train 8 問のみ・Hold-out 非接触）]
  │    ├─ (a) Qwen/Qwen3-14B 4-bit QLoRA 4-step スモーク＋構文 6/6 (enable_thinking=False)
  │    └─ (b) Phase A 再利用 (8dd24092c4d3, 実 Z3 8/8, 3 概念) 下で Train 8 問 A/B 比較：
  │           Arm A (REPL なし): enable_thinking=True, 自然完走 max_new_tokens=4096, N=4 → 実 Z3 穴埋め
  │           Arm B (3 ターン REPL): Turn 1-2 (enable_thinking=False, 512 tok, OS 隔離 REPL, stdout<=240字)
  │                                → Turn 3 (enable_thinking=True, 自然完走 4096 tok, N=4) → 実 Z3 穴埋め
  │    → 最良 Arm で Train >= 4/8 かつ非多項式 >= 2/6 達成時のみ独立監査を経て Step 1/2 へ進出
  └─ [Step 1/2（Step 0 GO 後）]: ReTool 型 TIR-SFT → オンポリシー GRPO → Sealed Hold-out 8 公平 7 群実証
```

---

## 2. モデル・OS 互換・Colab 実行契約

1. **対象モデル（単一ロード・ハイブリッド思考切替）**：
   - 主候補：**`Qwen/Qwen3-14B`**（4-bit NF4, `bnb_4bit_compute_dtype=bfloat16`, `bnb_4bit_use_double_quant=True`, `PureTorchLoRALinear rank=8/alpha=16.0`, `PagedAdamW8bit`, `gradient_checkpointing=True`, Chunked CE, `StaticCache` 互換）。
   - `enable_thinking=False`（Turn 1–2 REPL プローブ・構文 6/6 回帰：`<think>` 漏洩ゼロ）と `enable_thinking=True`（Arm A / Turn 3 構造統合：自然完走 `max_new_tokens=4096`、強制 `</think>` 切断なし）を同一モデル重みで切替える。
   - A100 80 GB 環境では、Step 0 で 14B 未達かつ 80 GB 余裕ありの場合に限りオプション `--model Qwen/Qwen3-32B` へ拡張可能とする（同一インターフェース）。
2. **Linux / Colab クロスプラットフォーム隔離（不変ファイル無改変の厳守）**：
   - **凍結 39 ファイル・不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）・両マニフェストは 1 バイトも変更禁止**。
   - Step 6B 資産である [core/tool_execution_protocol.py](file:///D:/AI/AGI/core/tool_execution_protocol.py)（凍結 39 ファイル外）のみ、Windows 挙動を 100% 不変のまま POSIX/Linux 分岐を追加する：
     - `sys.platform == "win32"`：現行 Win32 Job Object＋`.venv_solvers/Scripts/python.exe` を完全維持（既存 `audit/test_step6b_tool_solver.py` 全 PASS 必須）。
     - `sys.platform != "win32"`：`ctypes.wintypes` インポートを条件分岐で回避し、`resource.setrlimit(RLIMIT_AS / RLIMIT_CPU)`＋`start_new_session=True`＋タイムアウト時 `os.killpg` による OS 隔離を実装する。`SOLVER_VENV_PYTHON` は `.venv_solvers/bin/python` → 環境変数 `NEURO_RSI_SOLVER_PYTHON` → `Path(sys.executable)`（Colab の `z3-solver` 導入済 Python）の順で解決する。
3. **Colab 同期・物理遮断・VRAM 衛生契約**：
   - 構成ファイル：`colab/r2e_colab_runner.py`（全ロジック集約）＋ `colab/NEURO_RSI_R2E_A100.ipynb`（Drive マウント・依存導入・事前キャッシュ・ランナー起動のみの薄いセル構成）。
   - **Phase B 物理遮断**：Setup でのモデル事前キャッシュ完了後、`HF_HUB_OFFLINE=1`・`TRANSFORMERS_OFFLINE=1`・`AirGapGuard` ON を強制し、推論・学習・評価中の外部通信および外部 AI 呼出を物理的に `0` 回（`external_ai_calls_phase_b == 0`）とする。
   - **A100 VRAM・永続化衛生**：`Peak Process Allocated VRAM <= 36,864 MiB`（A100 40 GB 基準、80 GB 時は自動記録）、ゼロ `pickle` / `torch.save` / `torch.load`、`safetensors`＋JSON（全成果物 SHA-256 マニフェストを Google Drive `/content/drive/MyDrive/NEURO_RSI_R2E/` へ自動保存）。

---

## 3. Step 0（Fail-Fast 10〜15 分 A/B スモーク）厳密仕様＆定量 Go / No-Go ゲート

Step 1/2（TIR-SFT → GRPO＋Sealed Hold-out 8 本実証）へ進む前に、必ず Step 0 のみを完了し、成果物 JSON をローカル `sandbox_outputs/rsi_r2e/stage_r2e_0_a100_ab_seed0.json` へ回収して独立監査 `PASS` を取得する。

### 3.1 必須ローカルオフライン回帰テスト（`audit/test_rsi_r2e_colab_scale.py` 新設・4 件以上、全 pytest 106 件以上 PASS）
1. **Test 1（純粋性・不可侵）**：新設・改修ファイルに `pickle`/`torch.save`/`torch.load`/`app/`・特定ベンチ語彙がゼロ、`audit_rsi_core_purity` PASS。
2. **Test 2（クロスプラットフォーム隔離契約）**：`core/tool_execution_protocol.py` が Windows 現行挙動を壊さず（`test_step6b_tool_solver.py` PASS）、POSIX 側ソルバパス解決および `RLIMIT` 構築ヘルパが単体テストで検証されること。
3. **Test 3（ハイブリッド思考切替＆`</think>` 抽出）**：同一モデル契約で Turn 1–2 が `enable_thinking=False`、Arm A / Turn 3 が `enable_thinking=True` のチャットテンプレート生成へ分岐し、post-`</think>` 優先抽出が正常動作すること。
4. **Test 4（Colab Step 0 ドライラン・`AirGapGuard`・ゼロリーク）**：モックモデルで `HF_HUB_OFFLINE=1`・`AirGapGuard` ON・`holdout_touched == false`・`EvalLeak == 0`・SHA-256 マニフェスト生成が完走すること。

### 3.2 Step 0 実機計測（Colab A100 実行 → ローカル回収：`sandbox_outputs/rsi_r2e/stage_r2e_0_a100_ab_seed0.json`）
- **Phase A 再利用**：`sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json`（SHA-256 `8dd24092c4d3` 照合・Colab 上の実 Z3 で 8/8 再確認・3 概念 `eval_polynomial`, `accumulate_prefix_scan`, `converge_state` 利用）。
- **項目 (a)**：`Qwen/Qwen3-14B` 4-bit QLoRA 4-step スモーク（有限損失・非ゼロ勾配、`lora_scale=0.0` 誤差 `0.0`、`safetensors` 往復誤差 `0.0`）＋基礎構文回帰 `6 / 6`（`enable_thinking=False`, `max_new_tokens=512`）。
- **項目 (b)**：`AirGapGuard` ON・`MathAlgoArena` Train 8 問（実 Z3 検証・LILO 3 概念＋Z3 穴埋め器有効）での A/B 対決：
  - **Arm A（REPL なし）**：`enable_thinking=True`, `max_new_tokens=4096`, `N=4`, `temp=0.6`（`ThinkingBudgetLogitsProcessor` 不使用の自然完走）。
  - **Arm B（3 ターン REPL）**：Turn 1–2（`enable_thinking=False`, `max_new_tokens=512`, `temp=0.2/0.3`, OS 隔離 REPL `stdout <= 240 文字`, エラー自己修正付）→ Turn 3（`enable_thinking=True`, `max_new_tokens=4096`, `N=4`, `temp=0.6`）。
- **必須記録項目**：実行環境メタ（GPU 名・VRAM 総量・PyTorch/CUDA/Z3 バージョン・Git コミット・入力ファイル SHA-256）、各 Arm の `pass@1`/`pass@4`/非多項式突破数/`think_closed_rate`/`z3_sat_candidate_count`/`concept_used_solved_count`/トークン長分布/`tokens_per_sec`/所要秒、Arm B のターン別有効プローブ率・自己修正数。

### 3.3 Step 0 定量 Go / No-Go ゲート（ここで停止し独立監査へ提出）
- **GO（勝者 Arm を採用し Step 1/2 へ進出）**：
  1. ローカル監査で凍結 39 ファイル差分 `0`、不変 3 ファイル・両マニフェスト・過去出力無改変、全オフライン pytest（106 件以上）＋`test_step6b_tool_solver.py` PASS、回収 JSON の SHA-256 一致。
  2. `Qwen/Qwen3-14B` QLoRA 4-step 全通過（有限損失・非ゼロ勾配、`lora_scale=0.0` 誤差 `0.0`、`CkptExact == True`、`PeakProc <= 36,864 MiB`、構文 `6/6`）。
  3. `holdout_touched == false`、`EvalLeak == 0`、`external_ai_calls_phase_b == 0`、実 Z3 8/8 再確認 PASS。
  4. **突破基準（無緩和）**：最良 Arm で `MathAlgoArena` Train 8 問（実 Z3）が **`>= 4 / 8`** かつ非多項式（`T0_03, T0_04, T1_01..T1_04`）が **`>= 2 / 6`**（かつ自然思考の `think_closed_rate >= 0.75`）。
- **NO-GO**：上記いずれか未達時は Step 1 へ進まず停止し、実測 JSON をローカルへ回収して独立監査へ提出する。

---

## 4. Step 1 / Step 2（Step 0 GO 後に L2 細部確定・無緩和出口基準）

Step 0 `GO` 取得後、勝者構成を用いて Colab A100 上で **Step 1（未見非多項式 AZR を含む ReTool 型 TIR Cold-Start SFT → オンポリシー GRPO 事前プロファイル）** → **Step 2（`AirGapGuard` ON・Sealed Hold-out 8［Tier 2/3, 実 Z3］公平 7 群比較：Tier 3 `>= 1/4`・`G_local_final > G_0`・`> ablation_sft_distill_only`・`> ablation_no_concept_lib`・`> ablation_no_weight_update`・`> no_llm_pure_search`・`>= agy_1shot_ref`・Gate 0/1/4 全 PASS）** を実施し、全 LoRA `safetensors` とログを Google Drive 経由でローカル独立監査へ提出する。
