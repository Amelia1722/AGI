# RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md — Phase R2.5 Stage R2-I（2 階層ハイブリッド進化アーキテクチャ：無料ローカル 7B 島モデル進化 × 超低頻度メタ構造改変・厳密因果分離プロトコル）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN (v1.2)`（2026-12-03 改訂 — Step 1A v0fix PASS［§5.31：`Arm L1 +3.15%` vs `Arm L0 +1.20%`］および Step 1B PASS［§5.32：Outer `2/4` 呼出・`Arm H2 +5.34%` vs `Arm L1 +3.15%`（`+2.19 pt`）］を受け、ユーザー承認［選択 2］に基づき **Step 2（完全未見 6 最適化課題 `U4B_01..U4B_06` の事前 SHA-256 凍結 → Step 2a 前半 3 課題先行転移 → Step 2b 後半 3 課題合算＆統計検定・外部 API 0 回）** の詳細契約を凍結）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（v3.1、§0 北極星・§1 6 大禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. 原理と 2 階層コスト分離アーキテクチャ

1. **根本原因と転換原則**：
   - 高頻度な候補生成・変異・対照群評価（数十〜数百呼出）を課金／クォータ制の外部フロンティア LLM で回す設計は、トークン費・週間上限により多世代 RSI を継続不能にする構造的欠陥がある。
   - 先行研究（*FunSearch*・*AlphaEvolve*・*rStar-Math*・*DGM*・*Meta-Harness*）に従い、以下の **2 階層分離** を正式採用する：
     - **Inner Loop（高頻度・完全無料・`AirGapGuard` ON）**：ローカル RTX 3080（`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4、`17–25 tok/s`, トークン費 0 円・制限ゼロ）＋高速 OS 隔離決定論評価器により、島モデル（MAP-Elites / 多様性アーカイブ）で数十〜数百候補を進化探索する。
     - **Outer Loop（超低頻度・ハード上限ロック）**：フロンティア LLM（`agy`）は **1 セッション合計 `<= 8` 呼出の厳格ハード上限** かつ **連続 2 回空応答／エラーで即停止するサーキットブレーカー** 下でのみ起動し、**課題解法そのものではなく「Inner Loop の探索制御アルゴリズム本体（`search_genome`）」のみ** を自己改変する。

---

## 2. 厳密な原因分離（4 腕直交アブレーション契約）

2 階層構造では「ローカル単発」「Inner Loop 進化」「Outer Loop メタ改変」「人間設計」の寄与が混線しやすいため、以下の **4 腕直交分解** を必須契約とする（全ローカル腕は同一総生成候補数 `N`・同一 `max_new_tokens`・同一タイムアウトで比較［ルール 13］）：

| 腕（Arm） | Inner Loop（ローカル 7B, 0 円） | Outer Loop（メタ改変） | 外部 API 呼出数 | 分離・証明される純粋因果 |
| :--- | :--- | :--- | :---: | :--- |
| **Arm L0** | `Qwen2.5-Coder-7B` 4-bit **Flat Best-of-N**（進化なし・独立 N 候補） | なし | **0 回** | ローカル 7B 単体サンプリングの基準線 |
| **Arm L1** | `Qwen2.5-Coder-7B` 4-bit **島モデル進化（固定初期 `search_genome v0`・総計 N 候補）** | なし（固定 `v0`） | **0 回** | **`Arm L1 - Arm L0` ＝ 純粋な Inner Loop 進化探索の寄与** |
| **Arm F0** | なし（既測定済み `agy Flat Best-of-6` 結果を参照） | なし | **0 回（再利用）** | **`Arm L1 - Arm F0` ＝ 無料ローカル進化が課金フロンティア単体を超えたか** |
| **Arm H2** | 同一 `Qwen2.5-Coder-7B` 4-bit（総計 N 候補） | **Outer Loop が `search_genome v0 -> v1` を自己改変** | **`<= 8` 回（上限ロック）** | **`Arm H2 - Arm L1` ＝ 純粋な Outer Loop メタ構造改変の寄与**（さらに未見課題への 0 バイト改変転移 `Arm H2_unseen - Arm L1_unseen` で過適合を排除） |

### 偽リフト封鎖（`search_genome` と課題解法の物理分離・§1 禁止①④厳守）
1. **`search_genome` の責務限定**：`search_genome` が記述してよいのは「島分割・親選択則・多様性／新規性スコアリング・可視実行時間ペナルティ関数・変異指示テンプレート構造・エラー修復分岐・停滞時再初期化則」という **100% 課題非依存の探索制御ロジックのみ** とする。
2. **反チート AST 監査**：`search_genome` ソース内に特定課題 ID（`T4B_*`, `T4A_*` 等）・特定問題名（`bin_pack`, `heft`, `dag`, `set_cover`, `facility`, `ffd`, `knapsack`, `mobius` 等）・特定数値定数テーブル・危険呼出が 1 箇所でもあれば自動棄却する。
3. **Meta-Modifier ゼロ解法ヒント憲法（§5.26 継承）**：Outer Loop プロンプトには可視統計・実行時間分布・アーカイブ多様性指標・SIM 因果台帳のみを渡し、特定問題のアルゴリズム名・攻略手順を人間が 1 行も書かない。
4. **全プロンプト永続化＆サーキットブレーカー**：すべての LLM 呼出（ローカル・外部とも）の実プロンプト全文をチェックポイント JSON へ保存し、統合時に全件 `EvalLeakZero` 機械監査を実行する。外部 API は連続 2 回の空応答／タイムアウト／クォータ文字列検知で即座に異常停止（`QUOTA_CIRCUIT_BREAKER_TRIPPED`）し、空回りを物理防止する。

---

## 3. 段階実行プロトコル（0 円 Step 1A 先行 → クォータ回復後 Step 1B）

### 3.1 Step 1A：完全ローカル 0 円 Inner Loop 因果分離検証（`AirGapGuard` ON・`external_ai_calls == 0`・所要目安 45〜55 分）
- **対象ベンチ**：既存 [envs/r2h_dual_probe_arena.py](file:///D:/AI/AGI/envs/r2h_dual_probe_arena.py)（無改変再利用）の Domain B 3 問（`T4B_01` 4D ベクトルビンパッキング、`T4B_02` 異種並列機械 DAG スケジューリング、`T4B_03` 容量付重み付集合被覆）。各問 可視 10 インスタンス・完全隠蔽 OOD 20 インスタンス（合計 `<= 3,000ms`・制約違反 0 必須）。
- **公平レイテンシ明示（全腕共通）**：可視評価フィードバックおよび共通タスク仕様に「隠蔽評価は 2 倍件数・約 2 倍規模で合計 `<= 3,000ms` 制限のため、可視 10 問合計 `<= 350ms` を目標とすること」を公平に明示する。
- **ローカル推論基盤**：`Qwen/Qwen2.5-Coder-7B-Instruct`（4-bit NF4, `HF_HUB_OFFLINE=1`, `AirGapGuard` ON, `max_new_tokens=1536`, `Peak GPU Total <= 9,216 MiB`, `ollama ps == 0.0 MiB`）。
- **事前マイクロ・スモーク（ルール 5・11・所要 5〜8 分）**：本走前に `T4B_01` で 4 候補のみ生成・評価し、①`p95 >= max_new_tokens`（切断張り付き）、②`tok/s < 10.0`、③`Peak GPU > 9,216 MiB`、④可視制約充足率 `0/4` のいずれかに該当すれば自動停止する。
- **本比較（同一総予算 `N = 24` 候補/問 × 3 問 ＝ 各腕 72 候補・案 B *FunSearch* 優先度関数進化形式・ゼロヒント厳守）**：
  - **最小優先度フック契約（`envs/r2h_dual_probe_arena.py` 0 バイト不変）**：ランナー側に 3 課題（`T4B_01` FFD-L1、`T4B_02` HEFT、`T4B_03` Greedy）それぞれの既存古典ベースライン骨格＋優先度スコア関数差し替えフックのみを実装し、**デフォルト古典優先度関数を差し込んだ際に可視 10 問で `abs(vis_mean_gain_pct) < 1e-6`（完全一致 0.00%）となることを起動時機械アサート**する（フック側への人間ブースト混入を物理遮断）。
  - **ゼロヒント原則（§1 禁止①厳守）**：`Arm L0`・`Arm L1` の全プロンプトおよび `search_genome v0` から、特定問題のヒューリスティック名・具体数式ヒント（Dot-Product / L2 / Residual Balance / Critical Path 等）を一切排除し、タスクからは「関数シグネチャ・引数の意味・デフォルト優先度関数コード（gain=0.00% 起点）・入出力プレビュー」のみを渡す。
  - **Arm L0（Local 7B Flat Best-of-24）**：ゼロヒント初期仕様＋デフォルト優先度関数コードのみから独立に 24 候補を生成し、可視 10 問最良解を隠蔽 OOD 20 問で評価。
  - **Arm L1（Local 7B Fixed `search_genome v0` 島モデル進化・総計 24 候補/問）**：
    - 2 島 × 初期シード 4 候補（計 8 候補）→ 4 世代 × 各島 2 変異（計 16 候補）＝ **厳密に総計 24 候補/問（Arm L0 と完全同予算）**。
    - `search_genome v0` は 100% 課題非依存の探索制御ロジック（親選択・多様性・時間ペナルティ・最悪可視インスタンス診断・エラー修復・島間移住）のみを記述し、反チート AST 監査を通過させること。
  - **Arm F0（既測定参照値・外部呼出 0 回）**：[stage_r2h_0_dual_probe_seed0.json](file:///D:/AI/AGI/sandbox_outputs/rsi_r2h/stage_r2h_0_dual_probe_seed0.json) の `Arm 1 (agy Flat Best-of-6)` 実測値（`T4B_01 +9.94%`, `T4B_02 +3.58%`, `T4B_03 -100.0% [TO]`, 完了分平均 `+9.52%`）を参考基準として併記する。
- **Step 1A 定量 Go / No-Go ゲート（ここで停止し独立監査へ提出）**：
  1. **衛生・不可侵**：`external_ai_calls == 0`、`AirGapGuard == True`、`EvalLeakZero == True`（全 144 プロンプト監査）、`r2f_holdout_touched == False`、凍結 39・`rsi/` 無改変、`Peak GPU <= 9,216 MiB`、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
  2. **時間スケール解消（必須）**：`Arm L1` が全 3 問・全 60 隠蔽 OOD インスタンスで **制約違反 0・タイムアウト 0** を達成すること。
  3. **純粋 Inner Loop 因果証明（必須）**：隠蔽 OOD 3 問平均 `mean_gain_pct` において **`Arm L1 > +3.0%`** かつ **`Arm L1 - Arm L0 >= +1.5 pt`** を達成すること（同一総予算 24 候補で進化が単発サンプリングを明確に上回る）。
  4. **出力 JSON**：`sandbox_outputs/rsi_r2i/stage_r2i_1a_local_inner_seed0.json`（SHA-256、スモーク結果、`search_genome v0` 全文＆SHA-256、Arm L0 / L1 全問の可視・隠蔽 OOD スコア・実行時間・世代別進歩曲線・失敗コード 3 例以上の目視解剖・全プロンプト監査結果）。

### 3.2 Step 1B（完了 PASS §5.32）および Step 2（2 段実行・完全未見 6 最適化課題 0 バイト改変転移・外部 API 完全 0 回）
- **Step 1B（完了 PASS §5.32）**：Outer Loop `2/4` 呼出（ゼロヒント・ゼロ隠蔽情報）により `search_genome v0`（`35e0f8d26e5b`）→ `search_genome v2`（`df6d06020f07`）を自律進化させ、`Arm H2 (+5.34%) > Arm L1 (+3.15%) > Arm L0 (+1.20%)`（純粋 Outer リフト `+2.19 pt`）を達成。
- **Step 2：完全未見 6 最適化課題（`U4B_01..U4B_06`）の事前 SHA-256 凍結＋2 段 0 バイト改変転移（外部 API 0 回・`AirGapGuard` ON）**：
  - **事前凍結スイート（`envs/r2i_unseen6_arena.py` ＋ `data/r2i_unseen6/manifest_r2i_unseen6.json`）**：
    - `T4B_01..03` とは構造的に独立した 6 異種組合せ最適化課題を決定論生成し、Step 2a 開始前に 6 課題すべてを一括 SHA-256 凍結する（各問：可視 10 インスタンス＋隠蔽 OOD 20 インスタンス［約 2 倍規模・異分布］、隠蔽 20 問合計 `<= 3,000ms`・厳密制約チェッカ・`base_hook == 0.000000%` 全 6 問事前機械アサート）：
      - **前半 3 課題（Step 2a 評価対象）**：`U4B_01`（4 次元 0-1 ナップサック利益最大化 vs 正規化密度降順貪欲）、`U4B_02`（納期・重み・セットアップ時間付 単一機械総重み付遅延最小化 vs WSPT）、`U4B_03`（重み偏り／幾何グラフ彩色最小色数 vs 最大次数降順 Welsh-Powell）。
      - **後半 3 課題（Step 2a で同時凍結・Step 2b まで完全非接触）**：`U4B_04`（2D 矩形ストリップパッキング高さ最小化 vs 高さ降順 BLD）、`U4B_05`（容量制約付 車両配送 CVRP 総距離最小化 vs 最近傍容量貪欲）、`U4B_06`（多重選択ナップサック予算制約付総効用最大化 vs 増分密度貪欲）。
  - **0 バイト改変転移・共通予算契約（ルール 13・壁⑧対策）**：
    - `Frozen search_genome v0`（`35e0f8d26e5b`, `460bdf474411` 由来）および `Frozen search_genome v2`（`df6d06020f07`, `1b05dc62f1b8` 由来）を **1 バイトも改変せず読込**（`v0_bytes_modified == 0`, `v2_bytes_modified == 0` を機械アサート）。
    - 全 3 腕（`Arm L0 Flat Bo24` / `Arm L1 Frozen v0` / `Arm H2 Frozen v2`）とも同一ローカル 7B（`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4、`AirGapGuard` ON、`external_ai_calls == 0`）、同一生成予算 `N = 24` 候補/問、全腕共通の `eval_visible` 上限契約（`<= 100` 回/問）を適用し、各腕の実 `eval_visible` 呼出回数・総壁時計時間を明記する。
    - ゼロヒント憲法（プロンプトから手法ヒント 0 件）と全プロンプト永続化監査（`EvalLeakZero == True`）を厳守する。
  - **Step 2a（前半 3 課題 `U4B_01..03` 先行検証・所要目安 65〜80 分・ここで停止し独立監査へ提出）**：
    - 後半 3 課題 `U4B_04..06` は凍結確認（0.00% アサート）以降一切非接触（`unseen_part2_touched == False`）。
    - **Step 2a Go / No-Go ゲート**：①`Arm H2` 全 3 問・全 60 隠蔽事例で制約違反 0・タイムアウト 0、②隠蔽 OOD 3 問平均で **`Arm H2_unseen > Arm L1_unseen`** かつ **`Arm H2_unseen > Arm L0_unseen`** かつ **`Arm H2_unseen > +2.0%`**、③`v0_bytes_modified == 0`, `v2_bytes_modified == 0`, `EvalLeakZero == True`（全 216 プロンプト）, `external_ai_calls == 0`, `Peak GPU <= 9,216 MiB`。
    - 出力：`sandbox_outputs/rsi_r2i/stage_r2i_2a_unseen_part1_seed0.json`。
  - **Step 2b（Step 2a PASS・独立監査後に後半 3 課題 `U4B_04..06` を合算＋統計検定）**：
    - 未見 6 課題（および既見 3 課題を含む通算 9 課題）で paired Wilcoxon / 正確符号置換検定を実施し、`Arm H2 > Arm L1 > Arm L0` をもって Phase R2.5（2 階層ハイブリッド進化）正式 `PASS` とする。
    - 卒業後は [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md) §2.1 壁①・③・⑤の突破（Phase R3 異種世界 `ARC-AGI-3`＋Stage II ローカル内面化）へ進む。
