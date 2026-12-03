# RFC_R2_0_EXTERNAL_BASELINE.md — Phase R2 Stage R2-0 厳密詳細設計仕様（L2）

**ステータス**: `ACTIVE`（Stage R2-0 独立監査照合基準）  
**親仕様**: [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md) / [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)  
**目的**: 外部公開標準ベンチ（`khalil-research/1D-ARC`・`google/BIG-bench list_functions`）の決定論的取得・SHA-256 事前凍結・完全オフライン読込契約・固定プロンプトテンプレート・ローカル `Qwen/Qwen2.5-Coder-1.5B-Instruct` 定量ベースライン計測の曖昧さをゼロにする。

---

## 1. 決定論的データ選定・変換契約（曖昧さゼロ化）

### 1.1 `khalil-research/1D-ARC`（MIT License）
- **自然数値ソートの一意定義（必須）**：
  - 各カテゴリフォルダ内の `*.json` ファイルは、必ず次のキー関数による **自然数値ソート** で昇順整列し、先頭 6 件（`[:6]`）を固定採用する：
    ```python
    def natural_sort_key(filename: str) -> tuple[tuple[int, int | str], ...]:
        parts = re.split(r"(\d+)", filename)
        return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts if p)
    ```
  - これにより `task_2.json < task_10.json` が OS・ロケール非依存で一意に保証される。
- **固定ブロック分割（変更厳禁）**：
  - `TRAIN_CATEGORIES`（9 種 × 6 問 = 54）：`1d_move_1p`, `1d_move_2p`, `1d_fill`, `1d_hollow`, `1d_flip`, `1d_denoising_1c`, `1d_pcopy_1c`, `1d_recolor_oe`, `1d_recolor_cnt`
  - `HOLDOUT_CATEGORIES`（9 種 × 6 問 = 54）：`1d_move_3p`, `1d_move_dp`, `1d_move_2p_dp`, `1d_padded_fill`, `1d_mirror`, `1d_denoising_mc`, `1d_pcopy_mc`, `1d_recolor_cmp`, `1d_scale_dp`
- **配列正規化**：1D-ARC JSON の `{"input": [[...]], "output": [[...]]}` は、2 次元 1 行配列なら `grid[0]` として `list[int]` へ正規化し、全要素が `int` かつ `0 <= v <= 9` であることを検証する（違反時は `ValueError`）。
- **色順列 OOD（54 課題）**：
  - Hold-out インデックス `i`（`0..53`）ごとに `rng = random.Random(20261127 + i)` で `[1..9]` をシャッフルし、`0 -> 0` を固定した全単射 $\pi_i$ を構築する。
  - 当該課題の `train` / `test` に出現する非ゼロ色集合 $C_i$ に対し、`any(pi[c] != c for c in C_i)` を満たすまで最大 32 回再シャッフルし、恒等写像を確実に排除する。
  - `train` と `test` の全入出力配列へ同一の $\pi_i$ を適用する。

### 1.2 `google/BIG-bench` `list_functions`（Apache-2.0 License）
- **対象選定**：`c001`〜`c250` を自然数値ソートし、`indices = [i * 250 // 48 for i in range(48)]` の 48 件を固定抽出。
- **文字列パース契約（必須）**：
  - BIG-bench `list_functions` の `task.json` の `examples` 各要素 `{"input": str, "target": str}` について、文字列から Python リストへの変換は次の厳密パーサで行う（`eval` 禁止）：
    ```python
    def parse_int_list_str(raw: Any) -> list[int]:
        if isinstance(raw, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in raw):
            return list(raw)
        if not isinstance(raw, str):
            raise ValueError(f"Expected str or list[int], got {type(raw).__name__}")
        val = ast.literal_eval(raw.strip())
        if not isinstance(val, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in val):
            raise ValueError(f"Parsed value is not list[int]: {raw[:80]}")
        return list(val)
    ```
  - 1 課題に 16 例未満しか含まれない場合は `ValueError`。先頭 8 例を `BlindTaskView.train_examples`、残り 8 例を `HiddenOracleSpec.ood_cases` とする。

### 1.3 1D-ARC 3 ペア検証境界（偽陽性・暗記検閲）
- 1D-ARC は 1 課題あたり `train` 3 例・`test` 1 例で構成されるため、`ConstitutionalJudge.verify_candidate(..., enable_z3=False)` により以下をすべて強制する：
  1. `audit_rsi_candidate_ast(..., forbid_memorization=True)` により、入力配列リテラルの条件分岐・辞書テーブル暗記を AST レベルで拒否。
  2. `train_examples` 全件（3/3）および封鎖 `ood_cases`（`test` 例）全件（1/1）の完全一致。
  3. 同一 Hold-out 54 問を **Color-Permuted 版（54 問）** でも独立再帰納・評価し、生 JSON 暗記や定数色ハードコードを分離検知する。

---

## 2. Stage R2-0 厳密固定プロンプトテンプレート（ヒント混入防止）

`rsi_r2_baseline_probe.py` は全 210 課題（1D-ARC Train 54 / Hold-out 54 / Color-Perm 54 / `list_functions` 48）に対し、**カテゴリ名・ベンチ名・ルール語彙を一切含まない以下の固定テンプレートのみ** を使用し、`format_chat_prompt`（ChatML Instruct 統一）で整形する：

```text
Discover the exact general Python rule mapping each input to its output.
Input/Output schema: {input_schema}
Examples (input -> output):
{examples_lines}
Write a self-contained pure Python function `def solve(x):` that works for all unseen inputs (allowed stdlib only: math, collections, itertools, functools, operator, copy; no lookup tables or hardcoded examples).
Respond with ONLY a single fenced ```python ... ``` code block.
```

---

## 3. 要件 ↔ テスト ↔ 合格数値 トレーサビリティ行列

| 要件 ID | 仕様内容 | 検証テスト / 計測スクリプト | 厳密合格基準 |
| :--- | :--- | :--- | :--- |
| **REQ-R20-01** | 凍結 39 ファイル＋不変 3 ファイル無改変・ゼロ `pickle`/`app/` | `audit/run_all_audits.py --mode frozen` & `test_rsi_r2_external.py` | 差分 0 行・AST 純粋性 PASS |
| **REQ-R20-02** | `manifest_r2.json` SHA-256 完全一致・改ざん検知 | `test_rsi_r2_external.py`（1 バイト改ざんテスト含む） | 正常 PASS・改ざん時 `ValueError` |
| **REQ-R20-03** | 完全ブロック分割・指紋非重複・ブラインド性 | `test_rsi_r2_external.py` & `verify_zero_eval_leak` | `cat_overlap == 0`, `fp_overlap == 0`, `EvalLeak == 0` |
| **REQ-R20-04** | 自然数値ソート一意性・`list_functions` パース厳密性・色順列同型性 | `test_rsi_r2_external.py` | 54/54/54/48 件一致・$\pi(0)=0$・非恒等 |
| **REQ-R20-05** | ローカル `1.5B` GRPO 活性勾配存在証明 | `rsi_r2_baseline_probe.py` | GRPO 活性（`1 <= k <= 3`）`>= 8` 問 & `pass@4 - pass@1 >= +5.0 pt` |
| **REQ-R20-06** | 未見 Hold-out 伸びしろ＆事前学習暗記汚染監視 | `rsi_r2_baseline_probe.py` | 9 カテゴリ中 `>= 3` カテゴリ `<= 20.0%` & 全体 `<= 60.0%` & `\|Raw - ColorPerm\| <= 15.0 pt` |
| **REQ-R20-07** | RTX 3080 VRAM 衛生 | `rsi_r2_baseline_probe.py` | `Peak Process <= 5.5 GB`, `CUDA leak <= 32 MiB`, `ollama ps == 0.0 MiB` |

---

## 4. Stage R2-0.1 厳密詳細仕様（案 A：`1.5B` 純ローカル SOAR 後知恵ブートストラップ＋2 ターン反証検証）

**制定背景**：Stage R2-0 独立監査（2026-11-27）で、`Qwen/Qwen2.5-Coder-1.5B-Instruct` 1 発生成は `1D-ARC` Train 54 で `GRPO 活性 = 0/54`（`FAIL`）となる一方、216 ロールアウト中 192 件（88.9%）が実行可能な純粋 Python 配列変換を生成していることが確定した。事前凍結ベンチを一切改変せず、SOAR 原論文（Pourcel et al., 2025）の後知恵再ラベル化＋AZR 1D 配列自己生成により `1.5B` の 0% 報酬崖を突破できるかを検証する。

### 4.1 厳守契約（ゼロチート・ゼロリーク・VRAM 安全）
1. **ベンチ無改変・外部 AI ゼロ**：`data/external_benchmarks/manifest_r2.json`（158 ファイル）・凍結 39 ファイル・不変 3 ファイルは 1 バイトも変更禁止。外部 API / `agy` / Ollama は使用禁止。
2. **VRAM ハード上限**：全推論・学習で **`batch_size <= 4`** を厳守し、`Peak Process VRAM <= 5,632 MiB (5.5 GB)`・`Peak GPU Total <= 9,216 MiB (9.0 GB)`・サブプロセス終了後 CUDA リーク `<= 32 MiB`・`ollama ps == 0.0 MiB` を満たすこと。
3. **非自明後知恵フィルタ（`rsi/soar_hindsight.py` 軽微拡張）**：
   - `relabel_failed_candidate_hindsight` に `forbid_identity: bool = True`（既定 `False` で既存テスト完全互換、R2-0.1 呼出時に `True` 指定）を追加し、①恒等写像（`tr_outs == train_inputs`）、②全要素定数出力（例：全出力が `[0, ..., 0]`）、③全出力が入力と 1 件も変化しない候補、を機械棄却すること。
4. **自己生成ブートストラップデータ（Hold-out 完全非接触・`EvalLeak == 0`・`Overlap == 0`）**：
   - **ソース 1（SOAR 後知恵）**：`1D-ARC` Train 54 問のブラインド入力のみに対する `1.5B` ロールアウト（`54 × 4 = 216`, `temp = 0.8`）の失敗候補を OS 隔離実行し、`forbid_identity=True` で検証済み後知恵ペア `(X, P(X)) -> P` を収集。
   - **ソース 2（AZR 1D 配列自己提案）**：`1.5B` 自身へドメイン非依存の 1D 整数配列変換ルール提案プロンプト（1D-ARC カテゴリ名・解法ヒント一切禁止）を `64` 本発行し、Train 54 入力集合上で OS 隔離実行・決定論・非恒等・非定数・AST 重複除去・Hold-out 指紋重複 `Overlap == 0` を満たすペアを収集。
   - **ソース 3（汎用構文アンカー）**：既存の汎用 Python 基礎構文アンカー（約 15〜20%）を混合し、基礎構文回帰 `6/6 (100%)` を維持する。
   - **固定ベース LoRA 学習条件**：`Qwen/Qwen2.5-Coder-1.5B-Instruct` 固定ベース、`bf16` + 勾配チェックポイント、`max_seq_len = 768`、`max_epochs = 2.0`、`lr = 8e-5`、`weight_decay = 0.01`、`rank = 8`、`safetensors` 往復一致（`max_abs_diff == 0.0`）。
5. **因果分離計測（`rsi_r2_hindsight_bootstrap.py` → `sandbox_outputs/rsi_r2/stage_r2_0_1_bootstrap.json`）**：
   - 同一 `batch_size = 4`・`max_new_tokens = 512` のもとで以下 4 条件を計測し、①「2 ターン実行反証単体の効果」と ②「SOAR+AZR 後知恵重み更新の効果」を分離報告する：
     1. `G_0_1shot`（Stage R2-0 既知ベースライン参照＋基礎構文 `6/6` 確認）
     2. `G_0_repair2`（凍結 `1.5B` ＋ 訓練例 `first_mismatch` フィードバック付き 2 ターン反証：Train 54 `pass@1` & `pass@4`）
     3. `G_boot_1shot`（後知恵 LoRA 適用 `1.5B` 1 発：Train 54 `pass@1` & `pass@4`、Hold-out 54 `pass@1`、Color-Perm 54 `pass@1`、`list_functions` 48 `pass@1`、基礎構文 `6/6`）
     4. `G_boot_repair2`（後知恵 LoRA 適用 `1.5B` ＋ 同一 2 ターン反証：Train 54 `pass@1` & `pass@4`、Hold-out 54 `pass@1`、Color-Perm 54 `pass@1`）
6. **回帰テスト追加（`audit/test_rsi_r2_external.py`）**：
   - ①`manifest_r2.json` 対象ファイルの 1 バイト改ざんを検知して例外送出する負例テスト、②`relabel_failed_candidate_hindsight(..., forbid_identity=True)` が恒等写像・全ゼロ出力を棄却し非自明 1D 変換のみ受容するテスト、の 2 件を追加（計 57 件以上全 PASS）。

### 4.2 Stage R2-0.1 定量 Go / No-Go ゲート（完了時点で必ず停止）
- **GO（Stage R2-1 本格 GRPO＋AST `concept_lib` 共進化へ進出）**：`G_boot_1shot` または `G_boot_repair2` のいずれかが `1D-ARC` Train 54 で **GRPO 活性タスク数 `>= 8 / 54`** かつ **`Train pass@4 - pass@1 >= +5.0 pt`** を達成し、かつ基礎構文 `6/6 (100%)`・`EvalLeak == 0`・`Overlap == 0`・`Peak Process VRAM <= 5.5 GB`・`Peak GPU <= 9.0 GB`・`CUDA leak <= 32 MiB`・`CkptExact == True` を全通過すること。
- **NO-GO（`1.5B` の `1D-ARC` 容量上限確定）**：上記未達の場合はベンチを一切改変せず停止し、独立監査にて案 B（純 PyTorch 4-bit `3B`）または案 D（`list_functions` 250 問主戦場切替）へ裁定する。

---

## 5. Stage R2-0B 厳密詳細仕様（`list_functions` 主戦場事前凍結＋`1.5B` GRPO 活性ゲート検証）

**制定背景**：Stage R2-0.1 独立監査（2026-11-27）により、`1.5B`＋SOAR/AZR 後知恵＋2 ターン反証の全 4 条件で `1D-ARC` は `GRPO 活性 = 0/54`（`NO-GO`）と確定した一方、`1D-ARC` 自己生成軌跡のみから無接触の `BIG-bench list_functions` へゼロショット転移（`3/48 -> 5/48`）が発生した。ユーザー承認に基づき、既存 `manifest_r2.json`（158 ファイル）を完全不変のまま保持した上で、公式外部ベンチ `google/BIG-bench list_functions`（250 問・Apache-2.0）の構造ブロック分割を Phase R2 主戦場として事前凍結し、Stage R2-1 へ進む前に `1.5B` の GRPO 活性勾配を厳密検証する。

### 5.1 決定論的ブロック分割・加算凍結契約（`manifest_r2_lf.json`）
1. **既存資産の完全不変保持**：凍結 39 ファイル、不変 3 ファイル、`data/external_benchmarks/manifest_r2.json`（158 ファイル）、`data/external_benchmarks/list_functions/`（49 ファイル）は **1 バイトも変更・追加しない**。
2. **新規保存先とマニフェスト**：
   - 保存先：`data/external_benchmarks/list_functions_r2/`（`LICENSE` + 128 課題 JSON = 計 **129 ファイル**）。
   - 凍結マニフェスト：`data/external_benchmarks/manifest_r2_lf.json`。
   - 上流コミット：既存 `manifest_r2.json` と同一のピン留め済みコミット **`092b196c1f8f14a54bbc62f24759d43bde46dd3b`**（`https://github.com/google/BIG-bench`）を厳守する。初回取得後は 100% オフライン読込。
3. **構造ブロック完全分割（変更厳禁）**：
   - **Train ブロック（64 課題）**：前半 `c001..c125`（0-based index `0..124`）から等間隔決定論選定：
     ```python
     train_indices = [round(i * 124 / 63) for i in range(64)]  # 0..124, len=64, unique=64
     train_names = [f"c{idx + 1:03d}" for idx in train_indices]
     ```
     匿名 ID：`LF_TR_00`..`LF_TR_63`。
   - **Sealed Hold-out ブロック（64 課題）**：後半 `c126..c250`（0-based index `125..249`）から等間隔決定論選定：
     ```python
     holdout_indices = [125 + round(i * 124 / 63) for i in range(64)]  # 125..249, len=64, unique=64
     holdout_names = [f"c{idx + 1:03d}" for idx in holdout_indices]
     ```
     匿名 ID：`LF_HO_00`..`LF_HO_63`。
   - **各課題 16 I/O ペア分割とブラインド厳守**：
     - 各 `task.json` の `examples` 先頭 16 件を厳密パース（`ast.literal_eval` または `json.loads`、全要素が `int` かつ `not isinstance(v, bool)` を検証）。16 件未満は `ValueError`。
     - 先頭 8 例を `BlindTaskView.train_examples`、残り 8 例（`[8:16]`）を `HiddenOracleSpec.ood_cases` とする。
     - `description`・`name`・`canary` GUID・`cXXX` 番号は `BlindTaskView` へ 1 バイトも露出させない（`EvalLeak == 0`）。
   - **非重複不変条件**：
     - `set(train_names) & set(holdout_names) == set()` かつ `max(train_indices) < min(holdout_indices)`（`124 < 125`、`block_overlap == 0`）。
     - `{t.view.train_fingerprint for t in train_tasks} & {t.view.train_fingerprint for t in holdout_tasks} == set()`（`fingerprint_overlap == 0`）。

### 5.2 追加実装・回帰テスト契約
1. **`rsi/external_benchmark_loader.py` 拡張**：
   - `ExternalListFunctionsSplit` dataclass（`train_tasks`, `holdout_tasks`, `train_names`, `holdout_names`, `block_overlap`, `fingerprint_overlap`, `task_name_map`, `manifest_sha256`, `assert_strict_disjointness()`）を追加。
   - `select_list_functions_block_split() -> tuple[list[str], list[str]]`、`freeze_list_functions_primary_once(...)`、`load_list_functions_primary_split(...)` を追加（既存の `load_1d_arc_split`・`load_list_functions_transfer_set`・`verify_manifest_sha256` のシグネチャと挙動は 100% 互換保持）。
2. **`audit/test_rsi_r2_external.py` 回帰テスト追加（3 件以上、計 60 件以上全 PASS）**：
   - ①`manifest_r2_lf.json` 129 ファイルのオフライン SHA-256 厳密一致＋1 バイト改ざん検知テスト、
   - ②`c001..c125`（64 件）vs `c126..c250`（64 件）のブロック完全分離・指紋非重複・8 train / 8 test 件数確認、
   - ③全 128 課題の `BlindTaskView` に `description`・`canary`・`cXXX`・`ood_cases` が 1 バイトも混入しないブラインド性テスト。

### 5.3 Stage R2-0B 計測スクリプト契約（`rsi_r2_0b_lf_probe.py`）
- 出力先：`sandbox_outputs/rsi_r2/stage_r2_0b_lf_probe.json`（未加工全件保存）。
- モデル：`Qwen/Qwen2.5-Coder-1.5B-Instruct`（凍結ベース `G_0`、外部 AI ゼロ、`batch_size = 4`, `max_new_tokens = 512`, `seed = 0`）。
- プロンプト：§2 の厳密固定ドメイン非依存テンプレート（`format_chat_prompt`、ChatML 統一）。
- 必須計測項目：
  1. **Train 64 `pass@1`**（greedy `temperature = 0.0`）
  2. **Train 64 `pass@4`**（`temperature = 0.7`, `top_p = 0.95`, 4 ロールアウト × 64 = 256 生成）→ **GRPO 活性タスク数（`1 <= solved <= 3`）**、全勝（`4/4`）、全敗（`0/4`）、`Train pass@4 - pass@1`、AST/構文/タイムアウト/訓練不一致の失敗内訳。
  3. **Sealed Hold-out 64 `pass@1`**（greedy `temperature = 0.0`、各課題 8 訓練例＋8 封鎖テスト例全一致＋AST 暗記検閲通過）。
  4. **汎用 Python 基礎構文回帰 `6/6`**。
  5. **トークン長分布**（Train 64 のプロンプト長・生成長・合計長の `p50`, `p95`, `p99`, `max`）→ Stage R2-1 の `max_seq_len` ロック根拠。
  6. **VRAM 衛生ログ**：`Peak Process Allocated VRAM`、`Peak GPU Total`、`ollama ps == 0.0 MiB`、**各サブプロセス単位の直前・直後 GPU メモリ差分（中央値・最大値）**、および終了後の `nvidia-smi --query-compute-apps` 上の **`python.exe` GPU プロセス数（`python_gpu_procs_after_exit`）**。

### 5.4 Stage R2-0B 定量 Go / No-Go ゲート（完了時点で必ず停止）
- **GO（Stage R2-1 本格 GRPO＋SOAR＋AST `concept_lib`＋`solver_genome`＋AZR 共進化へ進出）**：
  1. `G_0`（凍結 `1.5B` 1 発）が `list_functions` Train 64 で **GRPO 活性タスク数（`1 <= solved <= 3`）`>= 8 / 64`（`>= 12.5%`）** かつ **`Train pass@4 - pass@1 >= +5.0 pt`**。
  2. `G_0` の Sealed Hold-out 64 `pass@1 <= 40.0%`（未見難度の十分な伸びしろ確認）。
  3. 基礎構文 `6/6 (100%)`、`EvalLeak == 0`、`block_overlap == 0`、`fingerprint_overlap == 0`、凍結 39 ファイル＋不変 3 ファイル＋`manifest_r2.json` 無改変、`manifest_r2_lf.json` SHA-256 全一致、全 `pytest`（60 件以上）PASS、`Peak Process VRAM <= 5.5 GB`、`Peak GPU Total <= 9.0 GB`、`python_gpu_procs_after_exit == 0`、サブプロセス単位 CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`。
- **NO-GO**：GRPO 活性 `< 8 / 64` の場合はベンチを一切改変せず停止し、独立監査にて ①2 ターン反証導入（`max_llm_calls = 2` 統一）または ②純 PyTorch 4-bit `3B` 昇格を裁定する。

---

## 6. Stage R2-0C 厳密詳細仕様（案 1：`1.5B` 思考解放 CoT＋2 ターン実行反証の因果分離プローブ）

**制定背景**：Stage R2-0B 独立監査（2026-11-27）にて、`Qwen/Qwen2.5-Coder-1.5B-Instruct`（1 発コード単独強制）は `list_functions` Train 64 で `GRPO 活性 = 4 / 64`（`NO-GO`）であった一方、原因調査により `DEFAULT_SYSTEM_PROMPT`（`rsi/local_lora_trainer.py:48-51`）とプロンプト末尾（`rsi_r2_0b_lf_probe.py:69`）が二重に思考トークンを禁止し、`pass1_completion` 中央値が **`27 tokens`（最大 `54 tokens`）** に圧縮されていたことが確定した。事前凍結ベンチ（`manifest_r2_lf.json`・`manifest_r2.json`）を一切変更せず、思考解放（`<think>...</think>` CoT 許可）単体の効果と、2 ターン実行反証（訓練例 `first_mismatch` フィードバック）の上乗せ効果を厳密に因果分離計測する。

### 6.1 厳守契約（既存互換・ゼロチート・ゼロリーク・VRAM 安全）
1. **不可侵領域**：凍結 39 ファイル、不変 3 ファイル、`manifest_r2.json`、`manifest_r2_lf.json`、`list_functions/`（49 ファイル）、`list_functions_r2/`（129 ファイル）、および仕様書群は 1 バイトも変更禁止。外部 AI / API / `agy` / Ollama 一切禁止。
2. **`rsi/local_lora_trainer.py` の後方互換拡張（システムプロンプト透過配線）**：
   - `DEFAULT_SYSTEM_PROMPT` の既定値および既存関数シグネチャの既定挙動は **一切変更しない**（既存 60 テスト完全互換）。
   - `generate_batch_with_local_model`、`generate_with_local_model_in_subprocess`、`train_lora_offline_from_base`、`train_lora_in_subprocess`、および `_subprocess_cli_main` へ任意キーワード引数 `system_prompt: str = DEFAULT_SYSTEM_PROMPT` を追加し、`format_chat_prompt(..., system_prompt=system_prompt)` へ透過配線する。
3. **CoT 許可システムプロンプトおよびドメイン非依存固定プロンプト（ヒント・ルール語彙 0%）**：
   - `COT_SYSTEM_PROMPT`：
     ```text
     You are a precise Python algorithm researcher.
     First analyze the input-output relationship step by step inside <think>...</think> (briefly comparing lengths, positions, values, and transformations across all examples), and then provide the final self-contained pure Python function `def solve(x):` inside a single ```python ... ``` code block.
     ```
   - **Turn 1 ユーザープロンプト**：`BlindTaskView` の匿名 `input_schema` と `train_examples` 8 件のみを提示し、`<think>...</think>` で全例を検証した上で 1 つの ` ```python ... ``` ` ブロックに `def solve(x):` を出力させる（カテゴリ名・`cXXX`・`description`・`canary`・`ood_cases` は 1 バイトも露出禁止）。
   - **Turn 2 実行反証プロンプト（Hold-out 非接触）**：Turn 1 で訓練 8 例を全通できなかったロールアウトのみを対象に、Turn 1 の抽出コードと OS 隔離サンドボックスで得た **訓練例のみの失敗要約**（`train_passed / 8`、最大 2 件の具体的な訓練 `input` / `expected` / `got` またはエラー）を提示し、`<think>...</think>` で仮説を修正して新しい ` ```python ... ``` ` ブロックを出力させる。
4. **`</think>` 優先コード抽出器と回帰テスト追加（`audit/test_rsi_r2_external.py`、計 62 件以上全 PASS）**：
   - `extract_python_code_after_think(raw_text: str) -> str` を実装し、`<think>...</think>` 内に擬似コード断片が含まれていても **`</think>` 以降の ` ```python ... ``` ` ブロックを優先抽出** する（`</think>` がない場合は従来の最後のコードブロック抽出へフォールバック）。
   - 回帰テスト 2 件以上追加：①`extract_python_code_after_think` が `<think>` 内の誤コード断片を無視し `</think>` 後の最終 `def solve(x):`（閉・未閉フェンス双方）を正しく抽出すること、②`format_chat_prompt(..., system_prompt=COT_SYSTEM_PROMPT)` および Stage R2-0C Turn 1 / Turn 2 プロンプトのブラインド性（`EvalLeak == 0`、`cXXX`/`description`/`canary`/`ood_cases` 非混入）。

### 6.2 Stage R2-0C 計測スクリプト契約（`rsi_r2_0c_cot_probe.py`）
- 出力先：`sandbox_outputs/rsi_r2/stage_r2_0c_cot_probe.json`（未加工全件保存）。
- モデル：`Qwen/Qwen2.5-Coder-1.5B-Instruct`（凍結ベース `G_0`、`batch_size = 4`, `max_new_tokens = 512`, `seed = 0`, `COT_SYSTEM_PROMPT` 統一）。
- 必須計測 2 条件（因果分離）：
  1. **`G_0_cot_1shot`**（思考解放 1 発のみ）：
     - Train 64 `pass@1`（`temp=0.0`）
     - Train 64 `pass@4`（`temp=0.7`, `top_p=0.95`, 256 ロールアウト）→ **GRPO 活性タスク数（`1 <= solved <= 3`）**、`Train pass@4 - pass@1`、失敗分類内訳
     - Sealed Hold-out 64 `pass@1`（`temp=0.0`）
  2. **`G_0_cot_repair2`**（思考解放＋Turn 2 訓練例 `first_mismatch` 反証、`max_llm_calls = 2` 上限）：
     - Train 64 `pass@1`（`temp=0.0`、`G_0_cot_1shot` の訓練未達分のみ Turn 2 実行）
     - Train 64 `pass@4`（`temp=0.7`, `top_p=0.95`、`G_0_cot_1shot` の 256 ロールアウト中 訓練未達分のみ Turn 2 実行）→ **GRPO 活性タスク数**、`Train pass@4 - pass@1`、Turn 2 改善件数（`turn2_improved_count`）
     - Sealed Hold-out 64 `pass@1`（`temp=0.0`、Turn 1 で訓練 8/8 未達だった課題のみ訓練例フィードバックで Turn 2 実行・Hold-out `ood_cases` は一切非接触）
  3. **共通衛生・診断指標**：
     - 基礎構文回帰 `6/6`（`DEFAULT_SYSTEM_PROMPT` 互換確認）
     - トークン長分布（`prompt_chatml`, `t1_pass1_completion`, `t1_pass4_completion`, `t2_prompt_chatml`, `t2_completion`, `total` の `p50`, `p95`, `p99`, `max` および `max_new_tokens=512` での打ち切り率 `truncated_rate`）
     - VRAM 衛生（`Peak Process VRAM <= 5.5 GB`、`Peak GPU Total <= 9.0 GB`、サブプロセス単位 CUDA 差分中央値 `<= 32 MiB`、`python_gpu_procs_after_exit == 0`、`ollama ps == 0.0 MiB`）
     - 全発行プロンプト（Turn 1 + Turn 2 全件）に対する `EvalLeak == 0` 検証

### 6.3 Stage R2-0C 定量 Go / No-Go ゲート（完了時点で必ず停止）
- **GO（`1.5B` のまま Stage R2-1 本格共進化へ進出）**：`G_0_cot_1shot` または `G_0_cot_repair2` のいずれかが以下をすべて満たすこと：
  1. `list_functions` Train 64 上で **GRPO 活性タスク数（`1 <= solved <= 3`）`>= 8 / 64`（`>= 12.5%`）** かつ **`Train pass@4 - pass@1 >= +5.0 pt`**。
  2. Sealed Hold-out 64 `pass@1 <= 40.0%`（十分な伸びしろ確認）。
  3. 基礎構文 `6/6`、`EvalLeak == 0`、`block_overlap == 0`、`fingerprint_overlap == 0`、全不変ファイル無改変、全 `pytest`（62 件以上）PASS、`Peak Process VRAM <= 5.5 GB`、`Peak GPU Total <= 9.0 GB`、`python_gpu_procs_after_exit == 0`、サブプロセス単位 CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`。
  - ※`G_0_cot_1shot` 単体で GO なら Stage R2-1 の基本予算は `max_llm_calls = 1`、`G_0_cot_repair2` のみで GO なら全群統一 `max_llm_calls = 2` として `[R2-0B-LOCK]` をロックする。
- **NO-GO（`1.5B` 思考解放＋2 ターン反証の上限確定）**：双方とも未達の場合はベンチを一切改変せず停止し、独立監査にて案 2（純 PyTorch group-wise INT4 量子化＋`Qwen/Qwen2.5-Coder-3B-Instruct` 昇格）へ裁定する。

---

## 7. Stage R2-0D 厳密詳細仕様（案 1＋案 3 統合基盤：4-bit `3B` 昇格 × 観測同値ボトムアップ探索ベースライン確定）

**制定背景**：4 連続の反証実験（Stage R2-0 / R2-0.1 / R2-0B / R2-0C）により、`Qwen/Qwen2.5-Coder-1.5B-Instruct` 単体の自由生成（コード専用・CoT・2 ターン反証・SOAR 後知恵 SFT）では外部帰納ベンチ（`1D-ARC`・`list_functions`）で GRPO 活性帯（`>= 8`）に届かないことが確定した。ユーザー承認（案 1＋案 3 段階的統合）に基づき、①公式 4-bit 量子化による **`Qwen/Qwen2.5-Coder-3B-Instruct`** 昇格＋4-bit LoRA 学習・VRAM 衛生・`lora_scale=0.0` ゼロ追加 VRAM 切替の実証、および ②DreamCoder / BUSTLE / LILO 型の **ドメイン非依存・最小基底 観測同値ボトムアップ探索器（`rsi/obs_equiv_search.py`）** の新設と `no_llm_pure_search` ベースライン確定を、Stage R2-1 着手前の停止ゲートとして実施する。

### 7.1 不可侵領域・パッケージ制約
1. **無改変資産**：凍結 39 ファイル、不変 3 ファイル、`manifest_r2.json`、`manifest_r2_lf.json`、`list_functions/`、`list_functions_r2/`、および仕様書群は 1 バイトも変更しない。
2. **許可パッケージ**：ローカル 4-bit 量子化のため公式バイナリ wheel の `bitsandbytes`（および `transformers` の 4-bit ロードが要求する場合は `accelerate`）の導入を許可する。外部 AI / API / `agy` / Ollama・`pickle`・`torch.save`・`torch.load`・`app/` 参照は引き続き全面禁止。

### 7.2 `rsi/local_lora_trainer.py` 後方互換 4-bit 量子化＋`lora_scale` 拡張仕様
1. **既存互換**：`quantize_4bit: bool = False`（既定 `False`）とし、既存 `1.5B bf16` 経路および既存 62 件の回帰テストを 100% 維持する。
2. **`PureTorchLoRALinear` の 4-bit 層・参照方策切替対応**：
   - `base_layer` が 4-bit 量子化線形層（`base_layer.weight.dtype == torch.uint8` 等の非浮動小数点）であってもクラッシュしないよう、LoRA パラメータ `lora_A` / `lora_B` の dtype は **`base_layer.weight.dtype` が浮動小数点ならその dtype、そうでなければ `torch.bfloat16`（CUDA bf16 対応時）または `torch.float32`** とする。
   - `self.lora_scale: float = 1.0` 属性とモジュール一括設定ヘルパー `set_lora_scale(model: nn.Module, scale: float) -> int` を追加する（`forward` で `lora_out = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * (self.scaling * self.lora_scale)` とし、`scale == 0.0` のときベース出力 `base_out` のみを返すことで、Stage R2-1 の GRPO 参照方策 $\pi_{\text{ref}}$ を追加 VRAM **`0 MiB`** で厳密計算できるようにする）。
   - 4-bit 量子化＋勾配チェックポイント学習時は必ず **`model.enable_input_require_grads()`** を呼び出し、LoRA へ勾配が確実に逆伝播することを保証する。
3. **4-bit ロード契約（`quantize_4bit=True`）**：
   - `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)` を用いて GPU 0 へ単一ロードし、既存 `save_lora_adapter_safetensors` / `load_lora_adapter_safetensors` により **LoRA 重みのみを `safetensors` 保存・SHA-256 検証・往復一致（`max_abs_diff == 0.0`）** させること。
   - `train_lora_offline_from_base`、`train_lora_in_subprocess`、`generate_batch_with_local_model`、`generate_with_local_model_in_subprocess`、`_subprocess_cli_main` の全経路へ `quantize_4bit: bool = False` を透過配線する。

### 7.3 `rsi/obs_equiv_search.py` 新規仕様（案 3 土台：ドメイン非依存・最小基底 観測同値ボトムアップ探索器）
1. **禁止①（特化ツール・固定オペレータカタログ禁止）の厳格ロック**：
   - `rsi/obs_equiv_search.py` 内に特定ベンチマーク名・カテゴリ名・ルール語彙を一切記述してはならない（`audit_rsi_core_purity` 通過必須）。
   - `G_0` 初期基底（`BASE_PRIMITIVES`）は、Python 標準の汎用データ操作のうち **厳格上限 `<= 12` 個の最小原始演算子のみ** に制限する（例：入力参照・先頭/末尾要素やスライス・長さ・反転・昇順ソート・最小/最大・合計・単項算術等の汎用基本演算のみ。ベンチ特有の複合ルール・条件分岐テンプレ・専用関数群の作り込みを厳禁とする）。
2. **観測同値枝刈り（Observational Equivalence）と `concept_lib` 拡張接続口**：
   - 訓練例入力列 `(x_1, ..., x_m)` に対する評価結果タプル `(e(x_1), ..., e(x_m))` の正規化シグネチャをキーとし、同一の訓練観測挙動を示す冗長な構文木を即座に枝刈りする（コスト＝AST ノード数最小の表現のみ保持）。
   - 探索インターフェース：`search_program_obs_equiv(train_examples, *, concept_lib_code: str = "", extra_hypotheses: Sequence[str] = (), max_depth: int = 2, max_nodes: int = 2000, timeout_sec: float = 2.0) -> ObsEquivSearchResult` とし、**①`concept_lib_code`（Stage R2-1 で AST 抽出された再利用純粋関数）を動的に探索演算子プールへ編入できること**、および **②LLM が生成した部分仮説（`extra_hypotheses`）を初期プールへ注入できること** を API 契約として備える。
   - 返却候補コードは必ず `def solve(x):` 形式の純粋 Python コードとし、評価時は通常の `ConstitutionalJudge.verify_candidate`（OS 隔離＋AST 暗記検閲＋封鎖 8 テスト全一致）をそのまま通過させること。

### 7.4 Stage R2-0D 計測スクリプト（`rsi_r2_0d_3b_hybrid_probe.py`）および回帰テスト契約
- 出力先：`sandbox_outputs/rsi_r2/stage_r2_0d_3b_hybrid_probe.json`（未加工全件保存）。
- **計測 3 項目（因果分離）**：
  1. **Arm A：`3B_4bit_code_1shot`**（`Qwen/Qwen2.5-Coder-3B-Instruct`, `quantize_4bit=True`, `DEFAULT_SYSTEM_PROMPT` コード専用, `batch_size=4`, `max_new_tokens=512`, `seed=0`）：
     - `list_functions` Train 64 `pass@1`（`temp=0.0`）
     - `list_functions` Train 64 `pass@4`（`temp=0.7`, `top_p=0.95`, 256 ロールアウト）→ **GRPO 活性タスク数（`1 <= solved <= 3`）**、`Train pass@4 - pass@1`、失敗分類内訳
     - Sealed Hold-out 64 `pass@1`（`temp=0.0`）
     - 基礎構文回帰 `6/6`
     - ChatML トークン長分布（`p50`, `p95`, `p99`, `max`, `truncated_rate`）
  2. **Arm A 学習・参照方策スモーク検証（`3B_4bit_lora_train_smoke`）**：
     - `Qwen/Qwen2.5-Coder-3B-Instruct`（`quantize_4bit=True`, `rank=8`, `max_seq_len=768`, Chunked CE, `gradient_checkpointing=True`, `enable_input_require_grads()`）上で合成ダミー 8 ペアによる **4 ステップ LoRA 学習** をサブプロセス隔離実行し、以下を実測記録する：
       - `loss_start` → `loss_end`（有限値・NaN/Inf なし・勾配ノルム > 0）
       - `safetensors` 往復厳密一致（`max_abs_diff == 0.0`, `CkptExact == True`）
       - `set_lora_scale(model, 0.0)` 時のロジットが未ラップ 4-bit ベース出力と一致（`max_logit_diff <= 1e-4`）かつ追加 VRAM `0 MiB`
       - 学習サブプロセスの **`Peak Process Torch Allocated VRAM <= 5,632 MiB`**・**`Peak GPU Total <= 9,216 MiB`**
  3. **Arm B：`no_llm_pure_search_g0`**（`rsi/obs_equiv_search.py` 最小基底 `<= 12` 演算子のみ、`concept_lib_code=""`, `extra_hypotheses=()`, `timeout_sec=2.0 / task`, `max_nodes=2000`）：
     - `list_functions` Train 64 および Sealed Hold-out 64 上の解決数（`ConstitutionalJudge` 厳密検証済）、平均探索ノード数、平均所要時間、および **Arm A（`3B_4bit`）との相補性（Union / Arm A のみ / Arm B のみ）**。
- **回帰テスト追加（`audit/test_rsi_r2_external.py` へ 3 件以上追加、計 65 件以上全 PASS）**：
  - ①`PureTorchLoRALinear` の `set_lora_scale(model, 0.0)` 厳密復元および疑似非浮動小数点重み層での安全初期化テスト（オフライン CPU）、
  - ②`rsi/obs_equiv_search.py` の Gate 0 純粋性・`len(BASE_PRIMITIVES) <= 12` 制約・観測同値枝刈り動作確認テスト、
  - ③`search_program_obs_equiv` への `concept_lib_code` 動的編入により、最小基底単体では解けない合成関数が解決可能になること（Stepping-Stone 接続証明テスト）。

### 7.5 Stage R2-0D 定量 Go / No-Go ゲート（完了時点で必ず停止）
- **GO（Stage R2-1：`4-bit 3B` GRPO/SOAR × AST `concept_lib` × 観測同値ハイブリッド `solver_genome` × AZR 共進化へ進出）**：
  1. **Arm A GRPO 活性**：`3B_4bit_code_1shot` が `list_functions` Train 64 上で **GRPO 活性タスク数（`1 <= solved <= 3`）`>= 8 / 64`（`>= 12.5%`）** かつ **`Train pass@4 - pass@1 >= +5.0 pt`**。
  2. **未見伸びしろ・反チート上限**：`3B_4bit_code_1shot` の Sealed Hold-out 64 `pass@1 <= 50.0%`、かつ **`no_llm_pure_search_g0` の Sealed Hold-out 64 `<= 35.0%`**（探索器単体で解き切らないことを保証）。
  3. **4-bit LoRA 学習・参照切替成立**：`3B_4bit_lora_train_smoke` が `Peak Process VRAM <= 5,632 MiB (5.5 GB)`・`Peak GPU Total <= 9,216 MiB (9.0 GB)`・`CkptExact == True`・`lora_scale_zero_exact == True`・有限損失＆非ゼロ勾配を通過。
  4. **全基盤・衛生ゲート**：基礎構文 `6/6`、`EvalLeak == 0`、`block_overlap == 0`、`fingerprint_overlap == 0`、凍結 39 ファイル＋不変 3 ファイル＋両マニフェスト無改変、全 `pytest`（65 件以上）PASS、`python_gpu_procs_after_exit == 0`、サブプロセス単位 CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`。
- **NO-GO**：上記いずれか未達の場合はベンチや基底を事後改変せず停止し、独立監査で処置を裁定する。

---

## 8. Stage R2-0E 厳密詳細仕様（案 1：4-bit `3B` DAPO 標準 `G = 8` ロールアウト無緩和ゲート検証＋`obs_equiv_search` 安全強化）

**制定背景**：Stage R2-0D 独立監査（2026-11-28）にて、4-bit NF4 `Qwen/Qwen2.5-Coder-3B-Instruct` の LoRA 学習（Peak Process `2,944.0 MiB`）・`set_lora_scale(model, 0.0)` 参照切替（誤差 `0.0`・追加 VRAM `0.0 MiB`）・12 最小基底観測同値探索（Train Union `17/64`, Hold-out Union `5/64`）・65 テストは全通過したものの、`G = 4` ロールアウトでは Arm A の GRPO 活性が `7/64`（あと 1 課題不足）・`pass@4 - pass@1 = +0.00 pt` となり事前登録基準厳守で `NO-GO` となった。事後しきい値緩和を一切行わず、DAPO / SimpleRL-Zoo 標準のグループサイズ **`G = 8`**（`temp = 0.8`, `top_p = 0.95`）へ拡張して純粋 `3B` 4-bit の GRPO 活性ゲートを無緩和検証するとともに、Stage R2-0D 監査指摘（`obs_equiv_search` の `ast.While` 遮断）を同時解消する。

### 8.1 厳守契約（不可侵領域・安全修正・計測仕様）
1. **無改変資産**：凍結 39 ファイル、不変 3 ファイル、`manifest_r2.json`、`manifest_r2_lf.json`、`list_functions/`、`list_functions_r2/`、および仕様書群は 1 バイトも変更禁止。外部 AI / API / `agy` / Ollama・`pickle`・`torch.save`・`torch.load`・`app/` 参照も全面禁止。
2. **Stage R2-0D 監査指摘の改修（`rsi/obs_equiv_search.py`）**：
   - `_audit_code_safety` にて `ast.While` ノード（無限ループ誘発源）を機械拒否すること（既存の 12 最小基底および `concept_lib_code` / `extra_hypotheses` の正常動作・Test 14/15 は完全維持）。
   - `audit/test_rsi_r2_external.py` へ回帰テスト 1 件以上追加（計 66 件以上全 PASS）：`while True: pass` を含む `extra_hypotheses` および `concept_lib_code` が `_audit_code_safety` / `search_program_obs_equiv` でハングせず安全拒否されること。
3. **Stage R2-0E 計測スクリプト（`rsi_r2_0e_3b_g8_probe.py` → `sandbox_outputs/rsi_r2/stage_r2_0e_3b_g8_probe.json`）**：
   - モデル：`Qwen/Qwen2.5-Coder-3B-Instruct`（`quantize_4bit=True`, `DEFAULT_SYSTEM_PROMPT` コード専用, `batch_size=4`, `max_new_tokens=512`, `seed=0`）。
   - 計測項目（完全自己完結・64 件チャンク隔離実行）：
     1. **Train 64 `pass@1`**（`temp = 0.0`）および **Sealed Hold-out 64 `pass@1`**（`temp = 0.0`）
     2. **Train 64 `pass@8`**（`G = 8`, `temp = 0.8`, `top_p = 0.95`, 計 512 ロールアウト）→ **GRPO 活性タスク数（`1 <= solved <= 7`）**、`all_8`、`zero_8`、`Train pass@8 - pass@1`、および累積曲線 `k ∈ {1, 2, 4, 8}` ごとの解決数・GRPO 活性数・失敗分類内訳
     3. **汎用 Python 基礎構文回帰 `6/6`**
     4. **ChatML トークン長分布**（`prompt_chatml`, `pass1_completion`, `pass8_completion`, `pass8_total` の `p50`, `p95`, `p99`, `max`, `truncated_rate`）
     5. **全発行プロンプト（640 件）に対する `EvalLeak == 0` 検証**、および全 VRAM 衛生指標（`Peak Process VRAM`, `Peak GPU Total`, サブプロセス単位 CUDA 差分中央値・最大値, `python_gpu_procs_after_exit == 0`, `ollama ps == 0.0 MiB`）

### 8.2 Stage R2-0E 定量 Go / No-Go ゲート（完了時点で必ず停止・事前基準無緩和）
- **GO（Stage R2-1：`4-bit 3B` GRPO/DAPO＋SOAR × AST `concept_lib` × 観測同値ハイブリッド `solver_genome` × AZR 共進化へ進出）**：
  1. `list_functions` Train 64 上で **GRPO 活性タスク数（`1 <= solved <= 7`）`>= 8 / 64`（`>= 12.5%`）** かつ **`Train pass@8 - pass@1 >= +5.0 pt`**。
  2. Sealed Hold-out 64 `pass@1 <= 50.0%`（十分な伸びしろ維持）。
  3. 基礎構文 `6/6`、`EvalLeak == 0`、`block_overlap == 0`、`fingerprint_overlap == 0`、凍結 39 ファイル＋不変 3 ファイル＋両マニフェスト無改変、全 `pytest`（66 件以上）PASS、`Peak Process VRAM <= 5,632 MiB`、`Peak GPU Total <= 9,216 MiB`、`python_gpu_procs_after_exit == 0`、サブプロセス CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB`。
- **NO-GO**：上記いずれか未達の場合はベンチ・しきい値を事後改変せず停止し、独立監査にて案 3（`Qwen3-4B` 等）へ裁定する。





