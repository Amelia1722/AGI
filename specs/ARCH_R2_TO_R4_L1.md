# ARCH_R2_TO_R4_L1.md — NEURO-RSI R2〜R4 貫通 不変アーキテクチャ＆プロトコル契約書（L1）

**ステータス**: `L1 FROZEN`（2026-11-27 制定・Phase R2〜R4 全段に適用）  
**上位憲章**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（§0 元来の北極星・§1 6 大ドリフト禁止事項）  
**目的**: Phase R2（静的厳密帰納）→ R2.5（最強他社 LLM 超え）→ R3（ARC-AGI-3 等の未知対話環境への無改変転移）→ R3.5（曖昧・遅延・非定常環境）→ R4（自律探求・人間協働パートナー）を、**`rsi/` コアを 1 行もドメイン特化改変せずに接続するための不変 ABI（Application Binary Interface）・4 層自己進化コア契約・全段定量昇格ゲート** を厳密に定義する。

> **設計原則（2 層分離）**: 本書は実測前に不変であるべき **L1（境界・型契約・安全不変条件・数学的昇格基準）** のみを固定する。前段の実測値に依存する **L2（具体モデル・学習率・探索木細部）** は各フェーズの RFC（`specs/RFC_*.md`）にて前段監査 `PASS` 後にのみ `FROZEN` へ昇格させる。

---

## 1. 全体レイヤ構造（ドメイン非依存コア vs 差し替え可能世界アダプタ）

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    Immutable Constitutional Kernel                      │
│  OS Isolation (Win32 Job) | AST Shield | SHA-256 Guard | EvalLeak == 0  │
│  Temporal Leak == 0 | Fact-vs-Preference Lock | Hard Compute Budget Cap │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ enforces invariants on all layers
┌───────────────────────────────▼─────────────────────────────────────────┐
│              4-Layer Self-Evolving Core (`rsi/` — Zero Domain Code)     │
│  1. ConceptStore (K)    : AST-verified reusable pure primitives (MDL)   │
│  2. SolverGenome (S)    : Self-modifying search / falsification loop    │
│  3. WeightAdapter (Δθ)  : Fixed-base θ₀ + LoRA Δθ_t (safetensors only)  │
│  4. DualMemory (M)      : Episodic traces + Semantic beliefs (JSON+SHA) │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ interacts strictly via WorldAdapter ABI
┌───────────────────────────────▼─────────────────────────────────────────┐
│                     Pluggable WorldAdapter (External)                   │
│  R2: 1D-ARC / list_functions / MathAlgoArena (EXACT_REFUTATION)         │
│  R3: ARC-AGI-3 64×64×16 Turn-Based World (INTERACTIVE_RHAE)             │
│  R3.5: Noisy Preference & Walk-Forward Time-Series (STATISTICAL_RESID)  │
│  R4: Autonomous Inquiry & Human Co-Creation World (HYBRID_CONSTITUTION) │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 統一 `WorldAdapter` ABI（R2〜R4 貫通インターフェース契約）

すべての実験炉・応用世界は以下の抽象インターフェース（Python `Protocol` 準拠）を実装し、`rsi/` コアは世界固有の型・語彙を一切インポートしてはならない（禁止①）。

```python
from typing import Any, Literal, Protocol, Sequence
from dataclasses import dataclass

FalsificationMode = Literal[
    "EXACT_REFUTATION",      # R2 / R2.5: 1 件の反例・OOD・Z3 で即棄却
    "INTERACTIVE_RHAE",      # R3: ARC-AGI-3 ターン制対話＋行動効率評価
    "STATISTICAL_RESIDUAL",  # R3.5: 事前登録分布に対する適正スコア・SPRT/ECE
    "HYBRID_CONSTITUTION",   # R4: 事実層（厳密反証）× 選好層（遅延実利）
]

@dataclass(frozen=True)
class BudgetContract:
    max_llm_calls: int          # 1 課題／1 エピソードあたり推論呼出上限（全群同一）
    max_sandbox_execs: int      # OS 隔離コード実行回数上限
    max_env_actions: int        # 対話環境アクション上限（静的帰納では 0）
    timeout_sec_per_call: float # 1 推論あたりタイムアウト
    max_vram_mb: int            # プロセス割当 VRAM ハード上限（RTX 3080 = 5632）

@dataclass(frozen=True)
class Observation:
    task_id: str                # 匿名化 ID（カテゴリ名・ルール名禁止）
    step: int                   # 0 = 初期観測、>= 1 = 対話／反証後の観測
    schema: str                 # 例: "list[int] -> list[int]", "grid[64x64,0..15]"
    payload: Any                # JSON 直列化可能な観測データのみ
    public_feedback: str        # 訓練・公開フィードバックのみ（Hold-out オラクル禁止）
    timestamp_utc: str | None   # R3.5 時系列タスク用（未来情報遮断の基準時刻）

@dataclass(frozen=True)
class Action:
    kind: Literal["EMIT_PROGRAM", "RUN_PROBE", "ENV_STEP", "REGISTER_PREDICTION"]
    content: Any                # プログラム文字列 / 行動コマンド / 事前登録分布

@dataclass(frozen=True)
class FalsificationSignal:
    mode: FalsificationMode
    passed: bool
    exact_score: float                  # [0.0, 1.0]（R2 は二値検証報酬）
    failure_category: str               # PASS / EXPRESSIVITY_GAP / SEARCH_EXPLOSION / OVERFIT_FALSIFIED / ...
    counterexample: dict[str, Any] | None
    # R3 拡張（任意）
    rhae_score: float | None = None     # (human_actions / agent_actions)^2
    # R3.5 / R4 拡張（任意）
    proper_score_delta: float | None = None  # ベースライン比 Skill Score
    significance_p: float | None = None      # 逐次検定（SPRT 等）p 値
    regime_shift_suspected: bool | None = None
```

### 不変条件（ABI レベルで機械強制）
1. **ブラインド不変条件**：`Observation` に Hold-out テスト入力・正解オラクル・カテゴリ名・未来タイムスタンプ（`t > timestamp_utc`）を含めてはならない。
2. **予算対称不変条件**：進化個体 $G_k$ と全対照群（`G_0`, `ablation_*`, `no_llm_pure_search`）へ渡す `BudgetContract` はビット単位で完全同一とする。
3. **ゼロ `pickle` 不変条件**：`Observation`, `Action`, `FalsificationSignal` はすべて厳密 JSON 直列化可能であること。

---

## 3. 4 層自己進化コア契約（`rsi/` 内部責務と改変境界）

| 層 | 永続化形式 | 改変許可条件（Pre-Commit Gate） | 忘却・汚染防止不変条件 |
| :--- | :--- | :--- | :--- |
| **1. `ConceptStore` ($K$: `concept_lib.py`)** | Python ソース + JSON メタ + SHA-256 | AST 安全・`ast_nodes >= 15`・単一組込別名禁止・`reuse >= 2`・`train_regression == 0` | 2 世代連続非 `None` 貢献 `0` の死蔵概念は自動枝刈り。特定入力定数テーブル禁止。 |
| **2. `SolverGenome` ($S$: `solver_genome.py`)** | Python ソース + JSON メタ + SHA-256 | AST 安全・`BudgetContract` 厳守・Train＋AZR 検証スコア非回帰＋改善（またはパレート前進） | プロンプト文字列長ハード上限ロック（プロンプト長文化への逃避を防止）。 |
| **3. `WeightAdapter` ($\Delta\theta_t$)** | `safetensors` + `adapter_config.json` (SHA-256) | **固定ベース原則**：常に不変ベース $\theta_0$ への LoRA $\Delta\theta_t$ として管理し、破壊的連続上書きを禁止 | 毎世代で汎用 Python 構文回帰 `6/6 (100%)` 必須。GRPO 参照方策は `lora_scale = 0.0` で追加 VRAM `0 MiB`。 |
| **4. `DualMemory` ($M$: `memory_store.json`)** | JSONL + SHA-256 | **事実記憶（Semantic Fact）** と **目標選好（User Preference $p_{\text{goal}}$）** を物理的に別ファイル・別名前空間へ分離 | R3.5/R4 において、ユーザー選好フィードバックによる事実世界モデルの書き換えを憲法カーネルが禁止する。 |

---

## 4. R2 〜 R4 全フェーズ定量昇格ゲート一覧（L1 不変基準）

前フェーズの全ゲートを独立監査 `PASS` するまで次フェーズの実装へ進まない。

| Phase | 対象世界・目的 | 必須定量昇格ゲート（Exit Criteria） | 撤退・方針見直し条件 |
| :--- | :--- | :--- | :--- |
| **R2** | 外部公開標準ベンチ（`BIG-bench list_functions` ブロック分割：`c001..c125` Train 64 / `c126..c250` 封鎖 Hold-out 64・各 8 未見テスト）上のローカル完結共進化（固定ベースモデル構成は L2 RFC 委譲） | ①Gate 0 完全合格（`EvalLeak == 0`, `block_overlap == 0`, `VRAM <= 5.5 GB`, `python_gpu_procs == 0`, 凍結 39 無改変）、②3 シード Hold-out（計 192 評価）で `G_k > G_0`（paired McNemar `p < 0.01`, `>= +10.0 pt`）、③3 重アブレーション優位（`G_k > ablation_train_only`, `> ablation_no_concept_lib`, `> ablation_no_weight_update`）＋`no_llm_pure_search` 併記、④忘却ゼロ（基礎構文 `6/6`、`1D-ARC` Hold-out 54 問 & `MathAlgoArena` 16 問で `delta >= -2.0 pt`） | 失敗原因を「実装欠陥」か「原理・データ限界」かで 2 分類し、同一設計での修正再試行は原則 1 回（最大 2 回）上限とする。`ablation_train_only` を超えられない場合は結合構造または段階マイルストーン設計を見直す。 |
| **R2.5** | スケール・探索増幅による最強他社 LLM 直接撃破（§0.1 の直接到達） | 無改変 `MathAlgoArena`（特に Tier 3）および高難度外部未見課題群において、同一予算の素の最強他社 LLM 単体に対し `G_k` が統計的有意勝利（3 シード以上、`p < 0.05`）かつアブレーション崩壊を維持。 | 同一予算で静的上位 LLM へ肉薄できない場合、探索アルゴリズム（`SolverGenome`）と重みスケールのボトルネックを分離診断。 |
| **R3** | 異種世界へのコア無改変転移（**ARC-AGI-3**：64×64×16 色・説明ゼロ対話環境） | ①**`rsi/` コア差分 0 行**（環境アダプタ追加のみ）、②未見レベル群で静的ベースライン対比 **$\text{RHAE} = (\text{Human}/\text{Agent})^2$ およびクリア率の統計的有意向上（`p < 0.01`）**、③`ablation_no_concept_lib`・`ablation_no_weight_update` 双方の下落、④レベル跨ぎの不要スクリプト枝刈りと汎用概念保持を実証。 | `rsi/` コアへ ARC-AGI-3 固有分岐を 1 行でも要求した時点で即 `FAIL`（汎用原理未成立）。 |
| **R3.5** | 曖昧・ノイズ・遅延・非定常環境（3 層代理反証＋迎合防止） | ①20〜30% 確率ノイズ下で `concept_lib` 非崩壊＆95% CI 優位、②事前登録予測の適正スコア（対数損失 Skill Score > 0）・較正誤差 ECE 基準内、③**非迎合バランス**：誤前提追従率が静的 LLM 未満かつ根拠なき誤否定（過剰逆張り）率も上限以下、④**`Temporal EvalLeak == 0`**（Walk-Forward 時間遮断＋前向き検証）。 | 迎合または過剰逆張りのどちらか一方へ偏った場合、非対称スコア関数の再設計まで R4 進行禁止。 |
| **R4** | 元来の理想像への合流（自律探求 × 人間協働パートナー） | ①待機時自律探求が **予算・安全・サンドボックス憲法** の範囲内で世界モデルの空白・矛盾を継続解消し外部未見テストで単調進歩、②人間指示時に `p_goal`（選好記憶）を保持しつつ事実世界モデルへ迎合混入ゼロ、③既存商用 AI 単体に対する実務タスク品質・手直し最小化・構造的新規性の同時優位。 | 事実世界モデルへの選好汚染・憲法境界逸脱が 1 件でも発生した場合は自動ロールバック＆凍結。 |

---

## 5. RFC 管理索引（トレーサビリティ台帳）

| 文書 | 対象範囲 | ステータス | 凍結条件 |
| :--- | :--- | :--- | :--- |
| [RFC_R2_0_EXTERNAL_BASELINE.md](file:///D:/AI/AGI/specs/RFC_R2_0_EXTERNAL_BASELINE.md) | Stage R2-0〜R2-0E：外部公開ベンチ取得・凍結・ローカル 1.5B 天井確定・4-bit 3B 基盤開通 | `COMPLETED / FROZEN` | 2026-11-28 Stage R2-0E 監査にて完了確定 |
| [RFC_R2_1_LOCAL_COEVOLUTION.md](file:///D:/AI/AGI/specs/RFC_R2_1_LOCAL_COEVOLUTION.md) | Stage R2-1 / R2-1v2：4-bit `3B` 1 発 GRPO＋AST 共進化（履歴凍結・3 構造限界確定） | `SUPERSEDED` | 2026-11-29 Stage R2-1v2 監査にて履歴凍結 |
| [RFC_R2_1D_DREAMCODER_STITCH_OE.md](file:///D:/AI/AGI/specs/RFC_R2_1D_DREAMCODER_STITCH_OE.md) | Stage R2-1D / R2-1D2：DreamCoder/Stitch 型 $\lambda$-圧縮 × 4-bit `3B` Bi-Encoder 誘導（履歴凍結・データ／表現力限界確定） | `SUPERSEDED` | 2026-11-29 Stage R2-1D2 監査 §5.9 にて履歴凍結 |
| [RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md](file:///D:/AI/AGI/specs/RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md) | Stage R2-B0〜R2-B1v2：`Qwen3-4B` 開通・Phase A 8/8・LILO 3 概念・4B 単体暗算限界確定（履歴凍結） | `SUPERSEDED` | 2026-11-30 Stage R2-B1v2 監査 §5.12 にて履歴凍結 |
| [RFC_R2C_SKETCH_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2C_SKETCH_Z3_CEGIS.md) | Stage R2-C：Program Sketching × 実 Z3 穴埋め CEGIS（33 ロールアウト突破・非多項式 greedy 限界確定により履歴凍結） | `SUPERSEDED` | 2026-11-30 Stage R2-C 監査 §5.13 にて履歴凍結 |
| [RFC_R2D_THINKING_REPL_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2D_THINKING_REPL_Z3_CEGIS.md) | Stage R2-D：`Qwen3-4B-Thinking-2507` × 対話型 Python REPL 実験 × 実 Z3 穴埋め CEGIS × Hybrid Test-Time（Step 0 A/B スモーク先行） | `FROZEN` | 2026-11-30 確定ロック済み |
| [RFC_R2_5_TO_R4_ROADMAP_CONTRACTS.md](file:///D:/AI/AGI/specs/RFC_R2_5_TO_R4_ROADMAP_CONTRACTS.md) | Phase R2.5 / R3 / R3.5 / R4：L1 契約・数式・安全境界詳細 | `L1 FROZEN / L2 DRAFT` | 各前段 Phase の独立監査 `PASS` 後に個別 L2 RFC を起票・凍結 |
