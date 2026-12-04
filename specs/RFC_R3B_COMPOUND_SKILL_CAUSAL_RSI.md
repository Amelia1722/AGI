# RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md — Phase R3-B（R4 直結・ドメイン非依存 Dual-Write 複利スキル蓄積 `concept_lib` × 因果記憶 `SIM` × 実行反証 RSI コア）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN (v1.0)`（2026-12-04 制定 — Stage R3-0.5 独立監査［§5.36：全腕 1 レベル・RHAE `0.0412` で `NO-GO`］および 2D グリッド専用ソルバー化・複利ループ後景化の批判的監査を受け、ユーザー承認［選択 1：ARC-AGI-3 深掘り損切り → R4 直結の複利スキル蓄積×因果記憶 RSI コアへ軸足回帰］により起票）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（v3.4、§0 北極星・§1 6 大禁止事項・§2.1 8 大構造的壁） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. 原理と是正の核心（2025–2026 先行研究：Dual-Write Procedural & Causal Memory）

1. **何を是正するか（ARC-AGI-3 損切りと北極星 §0 への再照準）**：
   - Stage R3-0/0.5 により、2D グリッド専用の知覚・マクロを人間が足し込む路線は §1 禁止①（設計者過適合）かつ R4 非転用（自律ソフトウェア開発・研究へ繋がらない）の沼であることが確定した。
   - 本フェーズでは 2D 専用コードを一切捨て、**100% ソフトウェア／プログラム空間（R4 の自律開発・研究コアへそのまま直結するドメイン非依存構造）** へ戻り、これまで未実証だった **「世代・課題をまたぐ検証済みスキルの複利蓄積（Stepping Stones）」** を同一モデル同士の厳密アブレーションで証明する。
2. **Dual-Write RSI コア構造（*AWM* / *SkillWeaver* / *ReasoningBank* / *Skillevolver* 2025–2026 準拠）**：
   - **Write Path A（追記型 因果記憶台帳 `SIM`: Causal / Episodic Memory）**：失敗時の実行トレース・例外種別・制約反例・修復成功差分をドメイン非依存のコンパクトな失敗教訓として蓄積し、類似エラー再発時に検索注入する（履歴は書き換えず追記保存）。
   - **Write Path B（検証済み実行可能スキルライブラリ `concept_lib`: Procedural Memory）**：単体テスト＋OOD＋実 Z3 性質検証を通過したコードから、非自明な汎用 Python 関数（`ast_nodes >= 15`、単一組込別名禁止、先頭 `_` 除去、完全な関数署名・docstring・入出力例・単体回帰テストを保持 — **かつて Stage R2-F Step 2A を壊した 80 文字切断・不透明 `dict` ラッパを全面撤廃**）を自動抽出し、実行可能モジュールとして後続課題へ直接インポート・合成利用させる。
   - **実行反証＆テスト駆動修復ループ（Execution-Driven Verify-Repair）**：候補コードは OS 隔離サンドボックスで即座に可視単体テスト＋300ms 遅延検査へ掛け、具体的な失敗ケース・例外行と、検索された関連スキル契約・因果記憶を返して次候補を修復・合成する。

---

## 2. 不可侵制約・公平比較・アブレーション契約（§1 禁止①〜⑥厳守）

1. **不可侵資産の完全保護**：凍結 39 ファイル、不変 3 ファイル、`rsi/` コアディレクトリ（本 Step 0 プロトタイプ中は無改変）、全凍結マニフェスト（`data/r2f_compositional_spec/tasks_r2f_frozen.json` `82a176c4a3bd`・`manifest_r2f.json` `1e8d602c2952` 含む）、過去出力 JSON 一切を 1 バイトも変更禁止。
2. **Sealed Hold-out 24 の絶対非接触（Step 0 厳守）**：
   - Step 0 プロトタイプでは、`CompositionalSpecArena` の **Train 16 課題（Tier 0: 8 問 → Tier 1: 8 問）のみ** を使用し、**Sealed Hold-out 24 課題（Tier 2–3）には 1 バイトも接触禁止（`r2f_holdout_touched == False`）** とする。Hold-out 24 は Step 0 PASS・独立監査承認後の Step 1 で 0 バイト凍結転移実証に初めて開封する。
3. **同一モデル・同一総予算・完全無料（外部 API 0 回・ルール 13）**：
   - すべての腕を **同一の凍結ローカルモデル（`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4、`AirGapGuard` ON、`HF_HUB_OFFLINE=1`、`external_ai_calls == 0`）**、**同一の総生成予算（`N = 8` 候補/問、`max_new_tokens = 1280`）**、**同一の OS 隔離審判** で比較する（モデルサイズ差のノイズを 0 にし、認知コア自身の純粋価値を証明）。
   - **ゼロヒント・反チート契約**：プロンプトや検索器に特定課題 ID（`R2F_T0_*`/`R2F_T1_*`）や人間手書きの正解解法・対応表を 1 バイトも埋め込んではならない。スキル検索はタスク仕様テキストと関数署名・docstring の汎用字句／TF-IDF 類似度のみで機械的に行う。
4. **3 腕直交アブレーション（Execution vs Guidance Separation 準拠）**：
   - **Arm C0（コアなし Flat Best-of-8）**：`concept_lib` 空・`SIM` 空・修復フィードバックなしの独立 8 候補サンプリング（Tier 0: 8 問 → Tier 1: 8 問）。
   - **Arm C1（Dual-Write RSI コア：実行可能 `concept_lib` ＋ `SIM` 因果記憶 ＋ 実行反証修復・同一予算 `N = 8`/問）**：
     - まず **Stage A（Tier 0: 8 問）** を順次解き、全検証通過解から汎用関数（`ast_nodes >= 15`、完全シグネチャ＋単体テスト通過確認済）を **`concept_lib`** へ自動登録、失敗修復事例を **`SIM`** へ追記する。
     - 続けて **Stage B（Tier 1: 8 問）** を、Stage A で自律蓄積された **`concept_lib`（実際に `import concept_lib` で呼出可能な Python コード）＋ `SIM` 因果記憶 ＋ 実行反証修復** を用いて解く（`<= 8` 候補/問、早期完全通過時はそこで停止し消費呼出数の削減量も測定）。
   - **Arm C2（スキル実行剥奪アブレーション：`SIM` 因果記憶＋実行反証修復あり／実行可能 `concept_lib` なし・同一予算 `N = 8`/問）**：
     - `Arm C1` と完全同一の実行反証修復ループと `SIM` 因果記憶を維持しつつ、**実行可能な `concept_lib` モジュールとスキル契約注入だけを剥奪** して Tier 1（8 問）を解く。
     - これにより **`C1 - C2` ＝ 「単なるデバッグ反復やプロンプト記憶ではなく、検証済み実行可能スキルの複利再利用」の純粋寄与** を 100% 因果分離する！

---

## 3. 段階実行プロトコル（ルール 5・9・11 Fail-Fast 厳守）

### 3.1 Step 0：Train 16 課題（Tier 0 → Tier 1）3 腕複利アブレーション・プロトタイプ（Hold-out 24 非接触・外部 API 0 回・所要目安 45〜55 分）

新規ファイル：`rsi_r3b_0_compound_skill_ablation_run.py`（既存 `envs/compositional_spec_arena.py` および凍結 `data/r2f_compositional_spec/tasks_r2f_frozen.json` を無改変再利用）。

- **事前マイクロ・スモーク（ルール 5・11・所要 5〜7 分）**：
  - 本走前に Tier 0 先頭 2 問のみ（各 2 候補＝計 4 候補）で ①`p95 >= 1280` 切断張り付き、②`tok/s < 10.0`、③`Peak GPU > 9,216 MiB`、④スキル抽出・単体回帰テスト動作を機械検査し、異常時は即停止する。
- **本比較（`seed=0`、外部 API 0 回、全プロンプト永続化＆`EvalLeakZero` 機械監査）**：
  - Tier 0（8 問）で `Arm C0` 対 `Arm C1` を計測し、Tier 0 完了時の抽出スキル一覧（関数名・`ast_nodes`・単体回帰 PASS・完全シグネチャ）を凍結記録。
  - Tier 1（8 問）で `Arm C0` 対 `Arm C2`（スキル剥奪）対 `Arm C1`（Dual-Write 複利コア）の 3 腕を同予算（`<= 8` 呼出/問）で評価。
- **Step 0 定量 Go / No-Go ゲート（ここで停止し独立監査へ提出）**：
  1. **不可侵・衛生（必須）**：凍結 39・不変 3・`rsi/`・全凍結マニフェスト無改変、`r2f_holdout_touched == False`、`external_ai_calls == 0`、`AirGapGuard == True`、`EvalLeakZero == True`（全プロンプト永続化監査）、`Peak GPU <= 9,216 MiB`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
  2. **実行可能スキル蓄積の実証**：Tier 0 から非自明な検証済み汎用スキル（`ast_nodes >= 15`、単体回帰 100% PASS）が **`>= 4` 本** 自律抽出され、Tier 1 の完全通過解の中で **実際に `concept_lib` 関数を呼び出して通過した課題が `>= 2` 問** あること（ダミー import 排除・AST 呼出検査）。
  3. **複利因果分離リフト**：Tier 1（8 問）の完全通過数（OOD＋実 Z3 含む）または解決効率（消費生成呼出数）において、**`Arm C1 > Arm C0`（差 `>= +2` 問）** かつ **`Arm C1 >= Arm C2`（理想は `Arm C1 > Arm C2` または同正答で呼出数明確削減）** を達成すること。
  4. **出力 JSON**：`sandbox_outputs/rsi_r3b/stage_r3b_0_compound_skill_ablation_seed0.json`（SHA-256、3 腕比較表、抽出スキル全文＆単体回帰結果、Tier 1 の実スキル呼出内訳、`SIM` 因果記憶エントリ全文、失敗実コード 3 例以上の目視解剖［ルール 10］、全プロンプト監査結果）。

### 3.2 Step 1・Step 2（Step 0 PASS・独立監査後に展開）
- **Step 1（Sealed Hold-out 24 への 0 バイト凍結転移＋統計検定）**：Train 16 で自律蓄積された `concept_lib`（Tier 0→1 の 2 段蓄積）＋`SIM`＋制御コアを凍結し、**未接触の Sealed Hold-out 24 課題（Tier 2–3）** で `Arm C1` vs `Arm C2` vs `Arm C0`（同一モデル・同一予算）を評価し、paired McNemar 検定と多段スキル再利用（Tier 0 → Tier 1 → Tier 2/3 の 3 段複利鎖）を実証する。
- **Step 2（超低頻度 Outer Loop 自己改変＋R4 自律開発コア統合）**：必要に応じて制御コア（スキル検索・抽出・修復戦略）自体を Outer Loop（`<= 4` 呼出）で自己改変し、汎用 `rsi/` コアへ統合して実ソフトウェア開発タスク（SWE / ツール自律開発：Phase R4）へ直結させる。
