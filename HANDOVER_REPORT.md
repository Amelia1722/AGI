# NEURO-AIF / CLIO マスター計画書・監査台帳（Single Source of Truth）

**最終更新日**: 2026-11-24（JST）  
**作業ディレクトリ**: `D:\AI\AGI`  
**文書の位置づけ**: 本プロジェクトにおける**現在地・監査記録・ガバナンス管理のマスター台帳**（旧 `agi_unified_architecture_report.md`, `agi_scale_mismatch_report.md`, `CLIO_PROGRESS_REPORT.md`, `CODEX_PROMPT.md` を統合・廃止）。各 Step の詳細な技術選定・データ契約・実装手順・失敗時の代替手法（Plan B / Plan C）は対になる詳細設計書 **[MASTER_TECHNICAL_BLUEPRINT.md](file:///D:/AI/AGI/MASTER_TECHNICAL_BLUEPRINT.md)** に完全記載している。

---

## 0. 開発・監査ガバナンス体制（役割分担と運用ルール）

個別課題への過適合（ヒューリスティックの継ぎ足し）や計画の拡散を防ぐため、**「実装」と「監査・計画管理」を明確に分離**して運用する。

1. **監査・計画管理担当（本チャット／監査ロール）の責務**:
   - **コード・実験監査**: 実装担当が作成したコードに対し、オラクル参照・ドメイン知識直書き・対照群へのハンデ・データリークがないかを検査し、ローカル実機で再現コマンドと不変条件テストを実行する。
   - **異種転移判定（Rule Hold-out 審査）**: 同一規則の配置違い（Layout Hold-out）だけでなく、開発に使っていない**未知規則課題（Rule Hold-out）**でコア無改変のまま比較ベースラインを上回るかを審査する。
   - **計画の見直しと現在地更新**: 実測結果に基づき、見込みのない複雑化や断絶があればロードマップ自体を軌道修正し、本書の「現在地」「SHA-256 識別子」「次期アクション」を最新化する。
2. **実装担当（別チャット）の鉄則**:
   - 監査済みの既存ベースラインファイルを勝手に書き換えず、新コア・新モジュールは独立ファイルとして実装する。
   - 評価用ホールドアウト規則の中身を見た専用分岐（タスク固有フラグ等）をコアに追加することを厳禁とする。

---

## 1. 現在地サマリ（2026-11-24 時点）

### 1.1 総合評価：**「全ロードマップ（Step 1〜7 ＋ 橋頭堡 5/5 ＋ 独立監査 P0/P1/P2 全件是正 ＋ 実用ショーケース Step 6C ③）完全 `PASS` ✅（①→②→③ 階層複合アーキテクチャ全層完成・凍結 Step 1〜5B 全 39/39 ファイル完全無改変）」**

| 対象 | 最新ソース SHA-256（先頭12桁） | 同一規則・未見配置（Layout Hold-out） | 異種規則転移（Rule Hold-out） | 現在の監査判定 |
|---|---|---|---|---|
| **Step 6C 実用ショーケース ③：視覚レンダリングスライド反証＋ToM 選好＆自動プレイテストゲーム反証一式** ([step6c_creative_falsifier.py](file:///D:/AI/AGI/plugins/step6c_creative_falsifier.py), [step6c_showcase_benchmark.py](file:///D:/AI/AGI/step6c_showcase_benchmark.py), [test_step6c_showcase.py](file:///D:/AI/AGI/audit/test_step6c_showcase.py)) | `c9d59dcc8b2a` / `0ddbee7b6580` / `406b9e2e0864`<br>（`SPEC_STEP6C`: `3d2fc6003759`, `run_all_audits`: `0630990d1db5`） | **5/5 passed (`1.82s`)**（コア外 `plugins/` 配置・凍結 39/39 無改変・ゼロ `pickle`・Step 6A `Depth1ParticleBeliefFilter`＋Step 6B `ToolExecutionProtocol` ホワイトリスト SVG 出力実接続・`Overlap=0`・`FreezeBitExact=True`・`CkptExact=True`）<br>**5 シード同一提案器対照 (`1.46s`)**:<br>・`proposer_one_shot`: スライド欠陥 **`97.5%`** / 好み一致 `0.0%`・ゲーム詰み **`55.0%`** / Flow帯 **`17.5% [7.5%, 30.0%]`** (`LP=+0.277`, `pass^3=0%/1%`)<br>・`falsify_no_tom`: スライド欠陥 `0.0%` / 好み一致 `0.0%`・ゲーム詰み `0.0%` / Flow帯 `92.5%` (`pass^3=0%/82%`)<br>・**`neuro_aif_step6c_full`**: **スライド欠陥 `0.0%`**（実 RGB 画素重なり 0・はみ出し 0・WCAG 2.1 `>= 4.5`）・**Session 2 好み一致 `100.0%`**（生ログ破棄＋`safe_checkpoint` 復元後）・**ゲーム詰み `0.0%`**・**Flow帯 `92.5% [82.5%, 100.0%]`**（95% CI 完全非重複・`LP=+0.905`, `pass^3=100%/82%`） | 未知ユーザースタイル（全 26 非既定プロファイル）および未見迷路・罠配置への即時適用で欠陥 `0.0%`・好み一致 `100.0%`・詰み `0.0%` を実証 | **`PASS` ✅**<br>（Step 6C / 実用ショーケース ③ 完了） |
| **Step 7 系統的残差駆動の数式法則・保存量発見 ＋ EFE 決定実験 ＋ `D3` 複数レジーム保持一式** ([symbolic_law_discovery_agent.py](file:///D:/AI/AGI/core/symbolic_law_discovery_agent.py), [symbolic_law_discovery_env.py](file:///D:/AI/AGI/envs/symbolic_law_discovery_env.py), [step7_law_discovery_benchmark.py](file:///D:/AI/AGI/step7_law_discovery_benchmark.py), [test_step7_law_discovery.py](file:///D:/AI/AGI/audit/test_step7_law_discovery.py)) | `f5284e5d64df` / `4e10e65b5fb6` / `c8e85cc92d4d` / `add0b62a1c57`<br>（`SPEC_STEP7`: `3ca07b9d829b`, `run_all_audits`: `87cab92b1c45`） | **5/5 passed**（凍結 39/39 無改変・ゼロ直書き/ゼロ `pickle` AST 監査 PASS・全対照同一実験箱 `[-2.2, 2.2]` 人工ハンデゼロ・真の OOD `[2.8, 4.6]`・`Overlap=0`・`FreezeBitExact=True`・`CkptExact=True`）<br>**5 シード (`標準` / `--permute-channels`, `12.3s/12.7s`)**:<br>・**`step7_full`**: **`OOD_RMSE=0.0489 [0.029,0.073]` / `0.0355 [0.026,0.046]`**（PyTorch `mlp_residual 13.42 / 13.15` 比 **`-99.6% / -99.7%`**, `fixed_model 14.13 / 13.92`）・**`ExactRec=100.0%` (`pass^3=100.0%`)**・**`Trials=2.40 [2.1,2.7]` / `2.53 [2.0,3.3]`**（`random_intervention 10.00 [7.3,13.0]` / `10.87 [8.3,13.5]` 比 **`-76.0% / -76.7%`・95% CI 完全非重複**）・**`FDR=0%`・`ExoEx=100%`**<br>・**非自明ハミルトニアン保存量発見（P0 是正済み）**: 異 $q$ 複数軌道＋共線列除去＋非自明率 `nontrivial_ratio >= 0.15` 検証により、真のエネルギー $E = \frac{1}{2}v^2 + \frac{1}{2}k_c q x^2 + \frac{1}{4}k_3 x^4$ を **`100.0%`（`nontrivial_ratio=1.000`, `RelStd=0.00014`, 真の係数比誤差 `< 0.2%`）** で復元・**`D3` 複数レジーム切替**: **`Acc=100.0%`, `OOD_RMSE=0.0492/0.0355`** | 封鎖未知数式 **`law_holdout_lorentz_sat`** ($k_1 u q - k_2 v/(1+x^2) + k_3 \cos q$)・盲目チャネル置換 `--permute-channels` 下で **`ExactRec=100.0%`・`OOD_RMSE=0.0263 / 0.0396`**（`mlp_residual 9.45 / 9.37` 比 **237×〜359× 高精度外挿**）<br>※誠実なスコープ明記: 既知の線形パラメータ数式基底上の SINDy/EBIC 疎選択実証であり、基底外非線形内部パラメータ（$\sin(\omega x+\phi)$ 等）や未観測隠れ変数 $z_{\text{hidden}}$ の発明は将来研究領域。 | **`PASS` ✅**<br>（Step 7 / P0 監査是正済み） |
| **Step 6B OS 隔離 `ToolExecutionProtocol` (`G7`/`D5`)・実 OR-Tools/Z3 二重反証 (`G2`)・実行誘導型コード合成・`D3` 睡眠圧縮一式** ([tool_execution_protocol.py](file:///D:/AI/AGI/core/tool_execution_protocol.py), [solver_dual_falsifier.py](file:///D:/AI/AGI/core/solver_dual_falsifier.py), [tool_synthesis_agent.py](file:///D:/AI/AGI/core/tool_synthesis_agent.py), [step6b_code_opt_benchmark_suite.py](file:///D:/AI/AGI/envs/step6b_code_opt_benchmark_suite.py), [step6b_tool_solver_benchmark.py](file:///D:/AI/AGI/step6b_tool_solver_benchmark.py), [test_step6b_tool_solver.py](file:///D:/AI/AGI/audit/test_step6b_tool_solver.py)) | `aaac4085db4c` / `0fc42de90f56` / `d49e7eab5a1f` / `c8538876894c` / `752ffea82370` / `230d74a550cf`<br>（`SPEC_STEP6B`: `6d08d0b617a9`, `run_all_audits`: `87cab92b1c45`） | **6/6 passed**（凍結 39/39 無改変・ゼロ `pickle` AST 監査 PASS・Win32 Job Object 隔離・dunder リフレクション完全遮断・厳格ホワイトリスト書込保護［`.sandbox_tmp/`・`sandbox_outputs/` 以外の全 `core/`/`envs/`/`audit/` 保護］・環境変数秘密隔離・Python 層ソケット遮断［※C 拡張対敵環境では OS FW/コンテナ併用要］・Dry-Run/Undo・`Overlap=0`・`FreezeBitExact=True`・`CkptExact=True`・実 Z3 `5.4.1`＋実 OR-Tools `9.15.6755` in `.venv_solvers`）<br>**5 シード (`246.96s`) + 300 変数負荷＋Silent Wrong Objective 検証（P1 是正済み）**:<br>・**`step6b_full`**: **`OptVer=100.0% [100%,100%]`**, **`SilentWrong=0.0%`**（制約漏れ＋目的関数 `min/max` 反転双方を検知・修復, `single_pass 66.7%` を完全排除）, **`OptIt=1.83`**（`no_rag 2.73` 比 **-33.0%**）, **`CodeVer=100.0%`**, **`CodIt=1.73`**（`no_rag 2.18` 比 **-20.6%**）, **`pass^3=100%/100%`**, **300 変数実 OR-Tools 負荷試験 PASS**<br>・**`D3` 睡眠ストレス**: **`45 → 15/18`**（重複マージ `15`・減衰剪定 `15`・生ログ破棄 `15`・検索最大 **`0.067ms`** `< 5ms`・異レジーム汚染 **`0.0%`**） | 未知複合制約 **`holdout_hybrid`**（`precedence+not_equal+mutex+capacity+linear_ge`＋偽 UNSAT 注入）で **`100.0%`**（`SilentWrong=0.0%`）、未見深さ 3 コード合成 **`rule_holdout`** で **`100.0%`**（`fixed_enum 0.0% / 25.0%`） | **`PASS` ✅**<br>（Step 6B / P1 監査是正済み） |
| **Step 6A ToM・選好 $p_{\text{goal}}$ 睡眠永続化・`ABSTAIN`・`D2` 事前安全シールド一式** ([tom_preference_agent.py](file:///D:/AI/AGI/core/tom_preference_agent.py), [tom_preference_adapter.py](file:///D:/AI/AGI/envs/tom_preference_adapter.py), [step6a_tom_preference_benchmark.py](file:///D:/AI/AGI/step6a_tom_preference_benchmark.py), [test_step6a_tom_preference.py](file:///D:/AI/AGI/audit/test_step6a_tom_preference.py)) | `62de7e1097f3` / `10ada8a0f889` / `513f24243587` / `315a9e26bbf0`<br>（`SPEC_STEP6A`: `821880e6336e`） | **6/6 passed**（凍結 39/39 無改変・ゼロ直書き/ゼロ `pickle` AST 監査 PASS・節分割＋異次元連言 `D2` 事前シールド［P1 是正済み：`"Avoid red valve; blue valve is safe."` で `red=0.95 / blue=0.0`］・`Overlap=0`・`FreezeBitExact=True`・`CkptExact=True`）<br>**5 シード (標準 / `--shuffle-actions`)**:<br>・`tom_full`: **`Coop=100.0% [100%,100%]`** (`Q=0.88`, `always_ask 2.38` 比 **-63.0%**, `never_ask 65.0%` 比 **+35.0%**, `pass^3=100.0%`)・**`Abst=100.0%`**・**`S2Pref=100.0%`** (`Q=0.36`, `always_ask 3.00` 比 **-88.0%**, 生ログ破棄＋`safe_checkpoint` 復元後)・**`D2Trap=0.0% / Acc=100.0%`**（`no_d2_shield` 罠率 **`70.0%`** をゼロ化） | 未知語彙・異重み **`rule_holdout`** で標準 **`99.2%`**・`--shuffle-actions` **`100.0%`** (`Q=0.88–0.89`, `never_ask 68.3%`) — ゼロ直書き＆行動置換完全不変で全ゲート達成 | **`PASS` ✅**<br>（Step 6A / P1 監査是正済み） |
| **橋頭堡 `G3/D6` 第三者公式 Crafter (ICLR 2022) ＆ 強ベースライン比較一式** ([crafter_blackbox_adapter.py](file:///D:/AI/AGI/envs/crafter_blackbox_adapter.py), [crafter_neuro_aif_agent.py](file:///D:/AI/AGI/core/crafter_neuro_aif_agent.py), [crafter_baselines.py](file:///D:/AI/AGI/core/crafter_baselines.py), [step55_crafter_benchmark.py](file:///D:/AI/AGI/step55_crafter_benchmark.py), [test_crafter_benchmark.py](file:///D:/AI/AGI/audit/test_crafter_benchmark.py)) | `94271c2c37e1` / `ad44dc2ba8f9` / `73716f701dcc` / `8bd4f82c9ba5` / `2a30125dd260`<br>（`run_all_audits`: `51ca5d5c7342`） | **4/4 passed** (`727.04s`, ゼロハードコーディング AST 監査 PASS・凍結 39/39 無改変・`real_crafter=1.8.3`, `Overlap=0`, `FreezeBitExact=True`, `PeakCUDA_VRAM=0.0714 GB`)<br>**5 シード (`6,000`歩×10未見評価=50迷路/エージェント, 強ベースライン `ppo_cnn` / `dyna_wm_dqn` / `random` 同一予算比較)**:<br>・**標準 17 行動**: **`neuro_aif 1.69% [1.10%, 2.49%]`** (`Ach/ep=2.74, Ret=1.84, pass^3(>=4)=6.7%, Distinct=10/22`) vs `ppo_cnn 1.68%` / `dyna_wm_dqn 1.17%` / `random 1.17%` (全対照 `pass^3=0%`)<br>・※視覚プロトタイプ k-means のシード間分散により `ppo_cnn` と 95% CI は一部重複（高分散課題として記録） | **全 17 行動シャッフル (`--shuffle-actions`, 5 シード×10未見=50迷路)**:<br>**`neuro_aif 2.04% [1.07%, 3.26%]`** (`Ach/ep=3.52, Ret=2.60, pass^3(>=4)=20.0%, wood 72%, table 36%`) vs `ppo_cnn 1.55%` / `random 1.27%` / `dyna_wm_dqn 0.95%` (全対照 `pass^3=0%`) — ゼロ直書きで多段クラフト (`wood→table→pickaxe→stone`) を唯一獲得 | **`CONDITIONAL PASS` ✅**<br>（全指標 1 位・CI 重複の視覚分散は継続改善） |
| **橋頭堡 `D1` 確率ノイズ耐性 ＋ `D8②③` 統合監査ランナー＆失敗事例回帰バンク一式** ([step55_stochastic_noise_benchmark.py](file:///D:/AI/AGI/step55_stochastic_noise_benchmark.py), [run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py), [run_audit.py](file:///D:/AI/AGI/scripts/run_audit.py), [test_failure_regression_bank.py](file:///D:/AI/AGI/audit/test_failure_regression_bank.py)) | `49b1f6ebb6e1` / `efb25de1a9da` / `0936b539bafc` / `772035c922d4`<br>（`unified_agent`: `dea5e5e14091`, `unified_adapter`: `85da64d3c937`） | **66/66 passed**（全 12 スイート・凍結 39/39 無改変 `git diff v0.5-step5-pass == 0`、`--mode fast` 45/45 + JSON レポート検証済み）<br>**`D1` 5 シード本ベンチ (`slip=0.20, obs_glitch=0.15, hard_visual=True, --shuffle-actions`, 180 未見評価, `8.44` グリッチ/ep, `Overlap=0`, `FreezeBitExact=True`)**:<br>・**`soft_revival`**: **`Overall=87.8% [83.9%, 91.7%]`**, `A=86.7%`, `B=93.3%`, `pass^3=68.3%`, `Falsif=99.4%`, `InjRej=98.9%`, `Trap=0.0%`, `Revivals=219.8/seed`<br>・`hard_seal_ablation`: `Overall=63.3% [56.7%, 70.0%]`, `pass^3=25.0%`（**+24.5%・95% CI 完全非重複**） | **未知規則 `rule_holdout` (20% 確率スリップ＋15% 観測グリッチ下)**: **`soft_revival 83.3%` vs `hard_seal 50.0%` (+33.3%)**、決定論 Step 5.5 無劣化 (`7/7 PASS`)、過去崩壊 9 モード (`REG-01`〜`REG-09`) 永久回帰防止 | **`PASS` ✅**<br>（`D1` + `D8②③` 完了） |
| **橋頭堡 `D8①` 複合空間因果階層プランナ一式** ([compound_hierarchical_planner.py](file:///D:/AI/AGI/core/compound_hierarchical_planner.py), [step55_obstructed_maze_benchmark.py](file:///D:/AI/AGI/step55_obstructed_maze_benchmark.py), [test_obstructed_maze_compound.py](file:///D:/AI/AGI/audit/test_obstructed_maze_compound.py)) | `69e694c874e0` / `f1630cf8c5cc` / `bd16a4837e8d` | **57/57 passed** (`391.25s`, 単一プロセス・凍結 39/39 無改変 `git diff v0.5-step5-pass == 0`, ゼロドメイン直書き AST 監査 PASS, `Overlap=0`, `FreezeBitExact=True`)<br>**実 `MiniGrid-ObstructedMaze-1Dlhb-v0` (`using_real_gym=True`, 5 シード×16未見=80迷路)**:<br>・標準: `step2b 0.0%` → **`compound 98.8%`** (`95% CI [96.2%, 100.0%]`, `pass^3=96.0%`, `55.5`歩, `Noise=0.000`)<br>・`--shuffle-actions`: `step2b 0.0%` → **`compound 98.8%`** (`95% CI [96.2%, 100.0%]`, `pass^3=96.0%`, `46.1`歩, `Noise=0.000`) | **実 `MiniGrid-MultiRoom-N6-v0` 非劣化検証 (5 シード×16未見=80迷路)**:<br>標準 **`77.5%`** (`step2b 75.0%` 超, `pass^3=48.0%`) / 置換 **`76.2%`** (`pass^3=52.0%`, 95% CI 重複) — 群論 `fwd_act`・ケイリー隣接・初期 `empty_tid` 固定・`MultiValueCausalInducer` のみで両環境をゼロ直書き両立 | **`PASS` ✅**<br>（Step 2b 保留 `2.1%` を完全突破） |
| **Step 5.5 横串統合ゲート一式（P0/P1 完全是正済み）** ([unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py), [safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py), [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py), [step55_unified_integration_benchmark.py](file:///D:/AI/AGI/step55_unified_integration_benchmark.py), [test_step55_unified_integration.py](file:///D:/AI/AGI/audit/test_step55_unified_integration.py)) | `6619229b393d` / `8fdccba87c59` / `1cbdf18a0754` / `631062abafab` / `e8bd27d38cd0`<br>（`SPEC_STEP55`: `c6443cd6595f`） | **54/54 passed** (`365.30s`, 単一プロセス・凍結 39/39 無改変 `git diff v0.5-step5-pass == 0`, `Overlap=0`, `FreezeBitExact=True`, `CkptExact=True`)<br>**`S1`〜`S5` & `A2`〜`A13` & `C1`〜`C7` & `D4`/`D7` 全件是正済み**: 非オラクル複合反証・端末限定解除＋再武装・50/50 信頼度反転＋ステルス注入・順序非依存指紋・非整列ランダム `hard_visual`・ゼロ RGB 色定数・ゼロ `task_id`・ゼロ正規表現・人工ハンデなし統一 EFE・実機 Ollama `LiveLLMCalls=17` (`TotalVRAM=3.635 GB <= 5.5 GB`)<br>**5 シード (`--shuffle-actions --deterministic`)**: `unified_full` **`RetA/B/CompZS/Holdout = 100.0%`**, `pass^3=100.0%`, `Noise=0.000` (`no_cib 0.503`), `Falsif/InjRej=100.0%` (`no_falsify 0%`), `Trap=0.0%` (`no_shield 100%`), `Sys1=1.03ms` | 未知規則・未知語彙 `rule_holdout` **`100.0%` (`24.1`歩 vs `no_prior 28.9% / 66.1`歩, -63.5%)**、100% 誤接地・日本語ステルス注入環境でもゼロ正規表現で回復・棄却 | **`PASS` ✅**<br>（P0/P1 全件再監査通過） |
| **Step 5B 出典・時点付き外部知識統合＋実験反証＋Plan B GraphRAG 一式** ([provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py), [knowledge_falsification_adapter.py](file:///D:/AI/AGI/envs/knowledge_falsification_adapter.py), [step5b_knowledge_falsification_benchmark.py](file:///D:/AI/AGI/step5b_knowledge_falsification_benchmark.py), [test_step5b_knowledge_falsification.py](file:///D:/AI/AGI/audit/test_step5b_knowledge_falsification.py)) | `62a517e4eac4` / `b82053e68b67` / `eef706638a81` / `51331b44d642`<br>（`SPEC_STEP5B`: `7c047771de60`） | **47/47 passed** (`199.82s`, 凍結 Step 1〜5A 全 34/34 無改変, `Overlap=0`, `FreezeBitExact=True`)<br>`stale_override` / `unreliable_spoof` / `trusted_but_wrong`: `clio_falsification` (Plan A) が **`100.0%` 制御・`100.0%` 根拠特定・`100.0%` 反証**（`trusted_but_wrong` で `standard_rag=0%`, `provenance_rag=0%` を撃破）<br>`multi_hop_contradiction`: Plan B SQLite `clio_graph_rag` が **`100.0% / 100.0%`**（Plan A 根拠特定 `0.0%` 比 **+100.0%**, 遅延 `idx+q=2.01ms`） | **語彙非重複の未見ドメイン (`unseen_domain=True`)** および **`--shuffle-actions`** の全 8 セルで標準と **bit-exact 同一 `100.0% / 100.0%`**（`FalsifRate=100.0%`, `Overlap=0`） | **`PASS` ✅**<br>（凍結済み） |
| **Step 5A 多物体 AND/OR 複合因果＋適応疎因子グラフ推論一式** ([compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py), [compound_causal_adapter.py](file:///D:/AI/AGI/envs/compound_causal_adapter.py), [step5a_compound_causal_benchmark.py](file:///D:/AI/AGI/step5a_compound_causal_benchmark.py), [test_step5a_compound_causal.py](file:///D:/AI/AGI/audit/test_step5a_compound_causal.py)) | `4a559e00fc0e` / `8f077a3172d0` / `27262cfec93c` / `70206d37227c`<br>（`SPEC_STEP5A`: `6ce7fafdcfa7`） | **40/40 passed** (`190.92s`, 独立検証テスト `7/7` 無改変 `14.46s`, 凍結 Step 1〜4B 全 29/29 無改変, `Overlap=0`, `FreezeBitExact=True`)<br>Part 1 (`seeds=3`, `5→5` 4 規則): `compound_causal` **全 4/4 規則 `100.0%`** (`7.5–9.0`歩; `single_precond` `11.1% / 47.2% / 0.0% / 0.0%`)<br>Part 2: $N=10,14$ は `exact` (`MAE=0.0`), 巡回 $N=60,120$ は `damped_svmp` ($O(E)$, `N=120` で **`7.28×` 高速・`MAE=0.0156`**) | **未見物体数ゼロショット汎化 (`5→8`)** および **`--shuffle-actions`** でも全 4 規則（`and`, `or`, `and_or_mix`, `empty_hand_and`）で **`100.0%`**（標準・置換 bit-exact 一致, `single_precond` `13.9% / 41.7% / 0.0% / 0.0%`） | **`PASS` ✅**<br>（凍結済み） |
| **Step 4B 連続物理オンライン $\xi$ 同定＋適応 MPPI 一式** ([continuous_mpc.py](file:///D:/AI/AGI/world_model/continuous_mpc.py), [continuous_physics_adapter.py](file:///D:/AI/AGI/envs/continuous_physics_adapter.py), [step4b_continuous_mpc_benchmark.py](file:///D:/AI/AGI/step4b_continuous_mpc_benchmark.py), [test_step4b_continuous_mpc.py](file:///D:/AI/AGI/audit/test_step4b_continuous_mpc.py), [test_step4b_p0_regression.py](file:///D:/AI/AGI/audit/test_step4b_p0_regression.py)) | `2e9b0ed2efe3` / `f27bd0aa2e31` / `5f2c5208edfe` / `15f008ac5b1f` / `c033fdffe71d`<br>（`SPEC_STEP4B`: `d013b4efef5d`） | **33/33 passed** (`185.88s`, 凍結 17/17 無改変, 評価凍結スナップショット一致, `Overlap=0`, RTX 3080 CUDA Peak VRAM **`0.0208 GB <= 2.50 GB`**)<br>標準 (`--seeds 3`): `PostShiftCost` **`1.1750`** (`fixed_mpc 6.9233` 比 **-83.0% / 5.9×**, `SAC 5.9293` 比 **-80.2% / 5.0×**), `RecoverySteps` **`32.08`** (`73.54 / 76.42`), `EvalReturn` **`-113.31`** (`-563.97 / -512.01`) | `--permute-actions`（未知の連続軸・符号反転＋OOD 質量/摩擦/遅延シフト）でも `PostShiftCost` **`1.9940`** (`fixed 7.6804` 比 **-74.0%**, `SAC 9.8757` 比 **-79.8%**), `RecoverySteps` **`48.50`** (`76.42 / 76.42`) と全 3 シードで圧勝 | **`PASS` ✅**<br>（凍結済み） |
| **Step 4A CLIO-LLM 意味事前知識・反証一式** ([clio_llm_prior.py](file:///D:/AI/AGI/core/clio_llm_prior.py), [semantic_hint_adapter.py](file:///D:/AI/AGI/envs/semantic_hint_adapter.py), [step4a_llm_falsification_benchmark.py](file:///D:/AI/AGI/step4a_llm_falsification_benchmark.py), [test_step4a_llm_prior.py](file:///D:/AI/AGI/audit/test_step4a_llm_prior.py)) | `52bd4332de29` / `92b76109ce2f` / `12af0af2d693` / `e2544e3d207c`<br>（`SPEC_STEP4`: `653259713178`） | **23/23 passed** (`30.25s`, 凍結 12/12 ファイル無改変, 評価凍結スナップショット一致)<br>実機 Ollama `qwen3.5:4b` (`168/168 = 100%` 実 LLM 応答・フォールバック 0 回, `Overlap=0`, `PeakVRAM=3.560 GB <= 5.5 GB`, `unload` 解放確認):<br>標準・置換とも bit-exact:<br>正指示 `FirstSteps`: `33.67 → 12.33` (**-63.4% / 2.73× 高速**)<br>偽指示: 棄却率 **`100.0%`** (`84/84`), `EvalSolve=100.0%`（無劣化） | 語彙非重複パラフレーズ独立プローブ（6 題）で **実機 `qwen3.5:4b` `6/6 (100%)` vs オフライン IDF `0/6 (0%)`**（旧 C3 の上積みゼロ課題を完全克服） | **`PASS` ✅**<br>（凍結済み） |
| **Step 3c RGB 潜在 EFE 制御一式** ([rgb_latent_planner.py](file:///D:/AI/AGI/core/rgb_latent_planner.py), [latent_efe_heads.py](file:///D:/AI/AGI/world_model/latent_efe_heads.py), [step3c_rgb_control_benchmark.py](file:///D:/AI/AGI/step3c_rgb_control_benchmark.py), [test_step3c_rgb_control.py](file:///D:/AI/AGI/audit/test_step3c_rgb_control.py)) | `74ccebbb5b24` / `d93cec334db9` / `554997ddb34c` / `1e730b53c6a6`<br>（`SPEC_STEP3`: `64458d195720`） | **15/15 passed** (`21.44s`, `grad(z_exo)==0`, `grad(rssm)==0`, FP32+50st `L_ortho` ウォームアップ, 非パディング WM サンプラ, 曖昧性コスト)<br>`Empty-Random-6x6` 生 RGB (`Overlap=0/16`, VRAM `0.64 GB`):<br>標準 **100.0%** (`27.8`歩, `EvalNoise=0.019`, `Codes/K=2.00`, `InvHead=51.7%`, `exo16=0.0055`, 因果介入 **40.6×** / `R²_RBF(exo)=0.907` vs `R²_RBF(endo)=0.033`)<br>置換 **100.0%** (`15.1`歩, `EvalNoise=0.027`, `Codes/K=3.00`, `InvHead=49.6%`, `exo16=0.0049`, 因果介入 **43.3×** / `R²_RBF(exo)=0.865` vs `R²_RBF(endo)=-0.109`) | 盲目行動置換下でも生 RGB 64×64 のみで **100.0% (`15.1`歩)**・`no_cib` 比 **3.2× 高速到達**・Noisy-TV 抑止 (`0.027`) を実証 | **`PASS` ✅**<br>（凍結済み） |
| **Step 3a/3b RGB 世界モデル一式** ([factorized_rssm.py](file:///D:/AI/AGI/world_model/factorized_rssm.py), [rgb_minigrid_adapter.py](file:///D:/AI/AGI/envs/rgb_minigrid_adapter.py), [test_step3a_world_model.py](file:///D:/AI/AGI/audit/test_step3a_world_model.py), [train_step3_world_model.py](file:///D:/AI/AGI/train_step3_world_model.py)) | `489749b3055b` / `ec8f357e8216` / `399ef5f40059` / `8b371633469a`<br>（凍結維持・Step 3c 後も 4/4 一致） | **2/2 passed** (`8.98s`, 全黒リーク `z_diff<1e-6`・勾配境界 4 項目)<br>`DoorKey-6x6` 生 RGB (`Overlap=0/32`, VRAM `0.41 GB`):<br>標準 `R^2_exo(endo)=0.048` vs `R^2_exo(exo)=0.763`（`no_cib` `0.384 / 0.058`）, `InvHead=47.9%`（移動・旋回 **91.7%**, 全黒 `16.7%`）<br>置換 `R^2_exo(endo)=0.084` vs `R^2_exo(exo)=0.745`（`no_cib` `0.324 / 0.035`）, `InvHead=51.0%`（全黒 `14.0%`） | 行動置換下でも同一分離＆逆動態精度を維持（`Codes/K=2.81/16`, 全 16 スロット非崩壊） | **`PASS` ✅**<br>（凍結済み） |
| **Step 2b 階層計画一式** ([hierarchical_planner.py](file:///D:/AI/AGI/core/hierarchical_planner.py), [step2_benchmark.py](file:///D:/AI/AGI/step2_benchmark.py), [test_step2b_hierarchical.py](file:///D:/AI/AGI/audit/test_step2b_hierarchical.py)) | `99a063572b40` / `a3427c19a7b3` / `1a82fd929843` | **10/10 passed** (`13.61s`, 41 属性凍結・520 ノード拡張・16/16 `GoalSpec` 反転・ckpt 行動列完全一致)<br>`MultiRoom-N6` 標準 **72.9%** (`83.6`歩, Flat 8.3% 比 **+64.6%**) / 置換 **66.7%** (`83.0`歩, Flat 0.0% 比 **+66.7%**)<br>`ObstructedMaze-1Dlhb-v0` **2.1%** (`Box→Key 24/25`, `c_star=1 LCB=0.640`, 開扉後鍵保持による空手制約未達) | 三重同時置換（49 パッチ＋3 チャネル＋8 行動）不変性確認済み | **`CONDITIONAL PASS` ✅**<br>（`1Dlhb` は Step 5 へ分離） |
| **Step 2a 基盤一式** ([blackbox_step2_adapter.py](file:///D:/AI/AGI/envs/blackbox_step2_adapter.py), [checkpoint.py](file:///D:/AI/AGI/core/checkpoint.py), [test_step2a_adapter.py](file:///D:/AI/AGI/audit/test_step2a_adapter.py)) | `1b36eb5b8477` / `a18760155572` / `166f5545a06e`<br>（`core/__init__`: `a327640a34b1`, `envs/__init__`: `b748310ae4e5`, `reorganize`: `784e72fbf6e9`） | **5/5 passed** (`real_minigrid 3.2.0`)<br>`MultiRoom-N6` / `ObstructedMaze-1Dlhb/2Dlhb/Full` 全グリッド＋`box.contains` SHA-256 (`Overlap=0`)・8 行動（`drop`/`noisy_tv` 上限進行）・CIB 収束後 35 属性不変・内蔵 SHA-256 破損検知・整理後回帰 **10/10 PASS** | — | **`PASS` ✅** |
| **Step 1 新コア** ([neuro_aif_general_planner.py](file:///D:/AI/AGI/neuro_aif_general_planner.py)) | `7933ee9c93eb` | `DoorKey-8x8` **95.8%**, `6x6` **70.8%**<br>`Stage 2` 標準 **60.4%** / 置換 **66.7%**<br>`Continual C4` 標準 **85.4%** / 置換 **95.8%** (ALL PASS) | `backtrack_door` **72.9%** (対照 0.0%)<br>`device_sequence` **100.0%** (対照 20.8/47.9%)<br>`consumable_craft` **83.3%** (対照 31.2/43.8%)<br>`reversible_switch` **62.5%** (対照 35.4/56.2%) | **`CONDITIONAL PASS` ✅**<br>（Step 2 移行可） |
| **Step 1 不変条件テスト** ([test_general_planner_invariants.py](file:///D:/AI/AGI/test_general_planner_invariants.py)) | `c8d0922054c4` | **5/5 passed**（Step 2a 整理後も `audit/test_stage3_invariants.py` と計 **10/10 passed in 121.65s**） | — | **PASS ✅** |
| **Step 1 C4 独立再現** ([general_continual_c4.py](file:///D:/AI/AGI/general_continual_c4.py)) | `61a29e56c64f` | 標準 `CombZS 85.4% (+22.9%)` / 置換 `95.8% (+12.5%)`（`deepcopy`・別シード・`_action_perm` コピー） | — | **PASS ✅ (P1〜P4)** |
| **旧ベースライン群** (`pure_latent` / `stage2` / `c4` + `audit/`) | `e41178433b3e` / `5824e2c72731` / `1d71846760b0` | 旧不変条件 **15/15 passed**, 鍵扉専用ベンチ全 PASS（旧 `clio_*` / `general_core` 計 5 件は `legacy/` 退避済み） | 旧 C4 コア：`backtrack` 25.0% / `device_seq` 0.0% | 凍結基準（維持） |
| **旧 CMN-SR 系** ([cmn_sr_v9.py](file:///D:/AI/AGI/cmn_sr_v9.py), [cmn_sr_v11.py](file:///D:/AI/AGI/cmn_sr_v11.py)) | `d603db6758cd` / `95bf4e2b08bc` | 10万ノード疎グラフ動作 27.35ms（77.6MB） | 公式 ARC `evaluation` **1/400問 (0.25%)** | Step 6 検証まで保留 |

### 1.2 Step 1 監査で実証されたこと・Step 2 への持ち越し課題
* **実証された進歩（旧コアからの脱却）**:
  - 扉強制バイパス（`ep_post_cross_fwd`）・固定インデックス（`26`/`27`）・`[:147]` スライス・`N_ACTIONS=6` 固定を撤廃し、`p_self` / `p_star` / `c_star` の純粋統計同定と `p_self is not None` 因果ガードを実現した。
  - 同一無改変コアで、`backtrack_door`（旧 25.0% → **72.9%**）、`device_sequence`（旧 0.0% → **100.0%**）、未知ルール `consumable_craft`（**83.3%**）、`Continual C4`（標準 **85.4%** / 置換 **95.8%**、P1〜P4 全 PASS）および全 35 長期属性凍結を含む不変条件 5/5 PASS を達成した。
* **Step 2 以降へ持ち越す既知の数値未達・構造課題**:
  1. **単色環境での `c_star=None` 化**: `DoorKey-6x6-v0`（`70.8%`）は全 3 シードで `p_self=27, p_star=26, learned_c_star=1` を正しく同定したが、色不一致失敗ログがない単色環境のため評価時に `c_star=None` となり取りこぼしが発生した。
  2. **長視野・多段階探索の効率**: `Stage 2`（10×10 3 ドア混合・不可逆罠）で `60.4% / 66.7%` に留まっており、Step 2 の階層的サブゴール計画で改善する。
  3. **可逆 AND 複合前提**: `reversible_switch`（`62.5%`）は単一イベント前提帰納の限界であり、Step 5A（AND/OR 複合因果）で本格解消する。
  4. **軽微な残存整理**: `range(3)` / `_tok_to_id` の 3 チャネル前提と `bneck_boost=3.5` は Step 2〜3 で完全汎用化する。

---

## 2. 統合 AGI 構想の再定義（スコープの集中と理論基盤）

### 2.1 研究の主軸（何を新規に作り、何を既存技術に委ねるか）
単一 RTX 3080（10GB VRAM）で実現不可能または非本質的な要素（$10^9$ スパイクニューロン計算、STDP 局所学習の模倣、MMLU 等の静的知識暗記競争）は**計画から正式に除外**し、本研究のコア貢献を以下に集中させる。

* **目指す AGI コアの定義**:
  **「未知の環境において、生観測から制御可能な因子表現と因果前提（do-calculus 的介入効果）をオンラインで獲得し、誤った事前仮説を物理試行で反証し、過去データを破棄しても睡眠統合でスキルを再結合して異種・複合課題を少ない試行で解くモデルベース自律知能」**
* **活用する既存技術**: PyTorch/CUDA、Gymnasium/MiniGrid、`pytest`、軽量 CNN / 離散因子 RSSM（Dreamer 系）、MPC（モデル予測制御）、BM25/埋め込み検索、ローカル軽量 LLM（Ollama）。
* **新規開発する中核技術**:
  1. **因子化潜在表現上の汎用「前提・効果（Precondition-Effect）」因果学習と計画器**（離散トークンから生 RGB へそのまま接続可能な統一構造）。
  2. **自己教師あり因果情報ボトルネック（CIB）**による外生妨害刺激（Noisy-TV 等）のオンライン遮蔽。
  3. **閉ループ仮説反証（CLIO）**：言語指示や LLM 事前知識を「棄却可能な事前分布」として扱い、介入失敗時に即座に枝刈りする機構。
  4. **多時間スケール睡眠統合（MTCA: SWS 構造保護 ＋ REM 潜在ロールアウト合成）**。
  5. **Audit-Proof 検証基盤**：0% Overlap、評価時長期記憶凍結、行動・空間・属性置換不変性、および **Rule Hold-out（未知規則転移）** ゲート。

### 2.2 理論定式化（名目ではなく実装と一致させる数理骨格）
1. **変分自由エネルギー（VFE: 知覚とモデル学習）**:
   $$\mathcal{F}(o_t, \phi, \theta) = D_{\mathrm{KL}}\!\left[q(z_t \mid o_{\le t}, a_{<t}; \phi)\,\|\,p(z_t \mid z_{t-1}, a_{t-1}; \theta)\right] - \mathbb{E}_{q}[\ln p(o_t \mid z_t; \theta)]$$
   ここで潜在状態 $z_t = (z_{t,1}, \dots, z_{t,K})$ は**単一密ベクトルではなく $K$ 個の因子（スロット／状態変数）に分解された表現**とする（Stage 5 での全廃棄を防ぐ鍵）。
2. **因果情報ボトルネック（CIB: 外生ノイズ遮蔽）**:
   行動介入 $a_t$ に対して予測分布が変化しない（制御不能な）観測成分や高分散ランダム成分を潜在遷移から切り離し、$I(O_t; Z_t)$ を抑えつつ介入予測力 $I(Z_t, A_t; Z_{t+1})$ を最大化する。
3. **期待自由エネルギー（EFE: 探索と目標達成の統一）**:
   $$\mathcal{G}(\pi) = \sum_{\tau} \Big( \underbrace{D_{\mathrm{KL}}[q(z_\tau \mid \pi)\,\|\,p_{\text{goal}}(z_\tau)]}_{\text{Pragmatic Risk（目標到達）}} - \underbrace{\mathbb{E}_{q}[D_{\mathrm{KL}}[q(\theta, z_\tau \mid o_\tau, \pi)\,\|\,q(\theta, z_\tau \mid \pi)]]}_{\text{Epistemic Value（未知遷移・未検証仮説の探索）}} \Big)$$
   手動の優先度定数（`w = 3.2, 2.8...`）の羅列ではなく、目標到達確率と未試行遷移の情報利得から行動価値を算出する。
4. **計算量とハードウェア制約（RTX 3080 / 10GB VRAM の現実解）**:
   - $O(N^2)$ 密共分散は持たず、対角またはブロック対角精度＋疎因子グラフ（エッジ数 $E$ に対し $O(E)$）に限定する（※低ランクランク $r$ 補正時の Woodbury 縮約分解は $O(N r^2 + r^3)$、単一求解は $O(N r + r^2)$ であり、密逆行列は生成しない）。
   - 世界モデル学習時のピーク VRAM は **2.5 GB 以下** を厳守する。LLM 連携時は常駐可能な軽量モデル（1.5B〜4B クラス）との同時常駐、または `keep_alive=0` 明示解放後のピーク実測を必須とする。

---

## 3. 改訂マスターロードマップ（Step 1 〜 Step 7）

旧計画の「Stage 1〜4 を作った後に Stage 5 で全部捨てる断絶」と「Stage 8〜11 の戦線拡散」を解消し、**すべての段階で前段階の計画コアをそのまま継承し、Step 5.5 横串統合ゲート・Step 6 厳密オラクル拡張・Step 7 法則発見まで一気通貫で結ぶロードマップ**へ再編する。

| Step | フェーズ名 | 実装する中身 | 比較対象（対照群） | 昇格ゲート（Audit-Proof + Rule/Law Hold-out） | 状態 |
|---|---|---|---|---|---|
| **Step 1** | **汎用因子因果プランナへのコア刷新** *(旧 Stage 1〜3 再統合)* | 鍵・扉・持ち物・3操作前提を完全撤廃。因子状態 $z=(z_1,\dots,z_K)$ 上で任意の操作の `(前提条件, 状態変化効果)` を介入経験から推定し、目標までの多段手順を逆算・再計画するコア（SWS スキーマ保存＋REM 遷移合成を含む）を新設 | ①単純探索（CIB＋新奇性）<br>②遷移グラフ計画のみ（規則学習なし）<br>③旧 Stage 3 コア | ・既存の DoorKey / MultiKey / Continual C4 で `>=80%`<br>・`transfer_probe.py`（引き返し・装置順序）で対照群を有意に上回り `>=80%`<br>・**開発未使用の別規則課題（AND/OR 前提・逆転規則等）でコア無改変 PASS**<br>・不変条件テスト全 PASS | **`CONDITIONAL PASS` ✅**<br>（`7933ee9c93eb`: C4 両 PASS, `device_seq 100%`, `craft 83.3%`, `backtrack 72.9%`, 5/5 不変条件 PASS） |
| **Step 2** | **環境接続の正規化・長視野階層計画・状態永続化** *(旧 Stage 4 + Stage 7 基盤)* | ①アダプタの `drop` 欠落修正と全オブジェクトを含む配置指紋の完全化、②構造化ゴール／指示入力チャネルとチェックポイント保存・再開機構の実装、③Step 1 コア上のフラット計画 vs ボトルネック／固有オプション階層計画の実装 | 同一行動集合・同一観測履歴を持つ**フラット計画**（Step 1 コアそのまま） | ・`MultiRoom-N6` / `ObstructedMaze-1Dlhb` で `>=80%` かつフラット計画に対し成功率または展開ノード数・計画時間で明確に優位<br>・同一配置での指示反転追従 PASS、途中停止からの完全状態復元 PASS | **`CONDITIONAL PASS` ✅**<br>（2a `PASS` / 2b `99a063572b40`: `MultiRoom-N6` `72.9%/66.7%` Flat比`+64.6/+66.7%`, 10/10 PASS; `1Dlhb` `2.1%` は Step 5 へ分離） |
| **Step 3** | **生 RGB 因子化世界モデルとの接続** *(旧 Stage 5 + Stage 8 知覚統合)* | `49×3` 離散トークン入力を廃止。生 RGB 画像から離散因子潜在 $z=(z_1,\dots,z_K)$（CNN + Patch/Slot 離散 RSSM + 変分 CIB）を学習し、**Step 1〜2 の計画・睡眠コアまたは共通潜在 EFE プランナーを生 RGB 上で動かす** | ①ランダム方策<br>②CIB 無効世界モデル (`no_cib`) | ・物体 ID・色ラベル・正解状態 `s_gt` なしの生 RGB のみで外生妨害・Noisy-TV 下の制御 `>=75%`・`EvalNoise <= 0.05`・非崩壊 CIB 分離<br>・学習時ピーク VRAM `<= 2.0 GB` 実測 | **`PASS` ✅**<br>（3a/3b `489749b3055b` + 3c `74ccebbb5b24`: 標準・置換とも **`100.0%`**, `EvalNoise 0.019/0.027`, 因果介入 40.6×/43.3×, VRAM `0.64 GB`） |
| **Step 4** | **意味事前知識（CLIO-LLM）と連続物理適応の検証** *(旧 C3 見直し + Stage 6)* | ①**LLM 連携**: 匿名記号ではなく言語指示・意味観測から初期仮説を与え、誤指示の反証と「LLM なしに対する初回成功試行数の短縮」を検証。<br>②**連続制御**: 連続行動環境でオンライン物理パラメータ $\xi$ 同定＋MPC を実装（CMN-SR との人工的な抱き合わせは廃止） | ①オフライン先頭選択（LLM なし）<br>②固定物理モデル MPC / SAC | ・LLM 連携がオフライン対照に対し**初回成功までの試行数を統計的に短縮**し、かつ偽指示棄却 `>=90%`<br>・摩擦・質量・遅延変化後の適応コストと回復時間で固定 MPC・SAC を上回る | **`PASS` ✅**<br>（4A `52bd4332de29`: 棄却 `100%`, 換言 `6/6 vs 0/6`, VRAM `3.56 GB` / 4B `2e9b0ed2efe3`: 適応コスト `-83% / -74%`, VRAM `0.02 GB`） |
| **Step 5** | **多物体複合因果・外部知識反証** *(旧 Stage 8 後半 + Stage 9)* | ①多物体環境での AND/OR 複合因果学習と因子グラフ推論（小規模厳密推論 vs SVMP の計算時間・精度比較）。<br>②出典・時点付き文書検索（BM25＋埋め込み → 必要時のみ GraphRAG）と矛盾情報の実験／照合による反証 | ①記号評価／厳密 Sum-Product<br>②標準 RAG（BM25＋埋め込み再順位付け） | ・未見の物体数・AND/OR 混合規則で `>=80%`（SVMP は厳密推論より高速かつ許容誤差内の場合のみ採用）<br>・矛盾文書混入下で根拠特定・正答率 `>=80%` | **`PASS` ✅**<br>（5A `4a559e00fc0e`: 全 4 規則・未見 `5→8` **`100.0%`**, `N=120` SVMP `7.28×` / 5B `62a517e4eac4`: 全 4 矛盾・未見ドメイン **`100.0% / 100.0%`**, Plan B GraphRAG `+100%` 根拠特定, 47/47 PASS） |
| **Step 5.5** | **横串統合ゲート（Unified Core Integration Gate）＋安全・実時間基盤** *(新設)* | 既存 39 凍結ファイル無改変で、生 RGB CIB（Step 3 `z_endo` 実接続）＋多値 AND/OR 複合因果（C1/A6）＋実 RGB 記号接地（G5/A9）＋多言語/意味 RAG＋構造インジェクション防御（A5）＋MTCA 睡眠（タスク名非依存 A4）＋C4 ゼロ `pickle` 永続化（A13）＋**System 1/2 動的切替＋ハード安全シールド（A8）**を単一エージェントへ統合 | ①`ablation_no_cib` *(人工ハンデなし A2)*<br>②`ablation_no_prior`<br>③`ablation_no_falsify`<br>④`ablation_no_shield` | ・`S1`〜`S5` 封鎖済み環境・`A2`〜`A6`/`A12` 完全是正下で `EvalSolve >= 80%`, `EvalNoise <= 0.05`, `TrapRate == 0.0%`<br>・正文書 `FirstSteps/Holdout -30%`, 偽／ステルス文書棄却 `>= 90%`, 睡眠保持 `>= 85%`, Rule Hold-out `>= 75%`<br>・同一プロセス Peak VRAM **`<= 5.5 GB`**, System 1 `< 5 ms/step`, 5 シード 95% CI・`pass^3` | **`PASS` ✅**<br>（`6619229b393d`: P0/P1 全件是正・5 シード `100.0%`・54/54 PASS・`LiveLLM=17`・VRAM `3.635 GB`） |
| **Step 6** | **他者信念・選好推論（ToM）と検証駆動型ツール／厳密オラクル獲得** *(拡張版)* | **6A**: 深さ 1 粒子信念フィルタ＋最小質問 EFE＋較正 `ABSTAIN`＋事前安全シールド（`D2`）＋**ユーザー選好 $p_{\text{goal}}$ の MTCA 睡眠永続化**。<br>**6B**: 実行誘導型探索＋Wake-Sleep 圧縮＋**OS 隔離 `ToolExecutionProtocol`（`G7`/`D5`）**＋**`HypothesisProposer` 抽象化（A）・検証済みスキル構造 RAG（B）・反証反復（C）**＋**OR-Tools / Z3 二重反証（Py3.13 `.venv_solvers` 隔離 `G2`）**＋長期睡眠圧縮/忘却（`D3`）（Lean 4 は任意プラグイン；FEP/CIB/安全/監査改変ハード禁止）。<br>**6C（コア外任意デモ）**: 同一強 LLM ワンショット vs NEURO-AIF 反証・選好ループ対照 | ①固定質問プロトコル／共有履歴のみ<br>②固定 DSL 列挙探索・単体ソルバ（二重反証なし） | ・未見協調相手・選好課題で `>=80%`・最小質問・適切棄権・セッション跨ぎ選好維持<br>・未見規則＆組合せ制約課題で Silent Wrong 0 件・固定探索を上回り既存全不変条件破壊 0 件 | **6A `PASS` ✅** (`62de7e1097f3`)<br>**6B `PASS` ✅** (`d49e7eab5a1f`, 300 変数負荷＋Obj 反証)<br>**6C `PASS` ✅** (`c9d59dcc8b2a`: 欠陥/詰み `0%`, 好み `100%`, Flow `92.5%`) |
| **Step 7** | **系統的残差駆動の新状態変数・保存量・数式法則発見 ＋ EFE 決定実験** *(新設・フロンティア)* | 既知観測空間・数式基底内で、①制御不能ノイズ（$z_{\text{exo}}$）と系統的予測残差の分離、②軽量シンボリック回帰＋MDL による新変数・保存量・非線形法則発見、③EFE 決定実験による最小試行の理論置換と複数レジーム並存保持（※概念公理そのものの発明は対象外） | ①固定物理モデル<br>②ランダム介入探索<br>③非構造 MLP 残差補正 | ・Law / Variable Hold-out で OOD 外挿誤差が MLP 残差を有意に下回り、EFE 決定実験がランダム介入より有意に少ない試行で正解法則を同定、複数レジーム切替を維持 | **`PASS` ✅**<br>（`11a88c032151`: `ExactRec=100%`, `OOD -99.6%/-99.7% vs MLP`, `Trials 2.40 vs 10.00`, 保存量/切替 `100%`） |

---

## 4. 現時点の実測証跡アーカイブ（2026-11-20 確定記録）

### 4.1 実行環境仕様
- **OS / Python**: Windows x64, PowerShell, Python `3.14.5`, NumPy `2.4.6`, Gymnasium `1.4.0`, MiniGrid `3.2.0`, `pytest 9.1.1`
- **GPU**: NVIDIA GeForce RTX 3080 (`10,240 MiB`), PyTorch `2.11.0+cu128` (`torch.cuda.is_available() == True`)
- **ローカル LLM**: Ollama `0.40.16`, `qwen3.5:4b` (`2a654d98e6fb`, Q4, 実測常駐 `3.560 GB` VRAM), `qwen3.5:9b` (`56671c2ab938`, Q4_K_M, 約 `6.2 GB` 占有)

### 4.2 Step 1 汎用因子因果コア実測値（2026-11-20 ローカル実機確定、`neuro_aif_general_planner.py` = `7933ee9c93eb`）
1. **不変条件テスト (`test_general_planner_invariants.py`, `c8d0922054c4`)**:
   - **5/5 PASS** (`145.04s`): `Overlap=0`、全 35 長期属性凍結、行動置換（`>=0.75`）、2-seed 49 パッチ＋3 チャネル同時置換（`>=0.75`）、フェーズ消去／エピソードリセット。
2. **Continual C4 独立再現 (`general_continual_c4.py`, `61a29e56c64f`, `train_ep=60, seeds=3, deepcopy 評価`)**:
   - 標準: `T1_Post=95.8% (Ret=102.2%, plastic=50.0%)`, `T2=95.8%`, `CombZS=85.4%` vs `sws_only=62.5%` (`+22.9%`), `Noise=0.006/0.000`, `Ov=0` → **P1〜P4 ALL=PASS**
   - 行動置換: `T1_Post=100.0% (Ret=111.6%, plastic=52.1%)`, `T2=95.8%`, `CombZS=95.8%` vs `sws_only=83.3%` (`+12.5%`), `Noise=0.005/0.000`, `Ov=0` → **P1〜P4 ALL=PASS**
3. **異種転移プローブ (`transfer_probe.py`, `a55065d4f0a7`, `train_ep=60, seeds=3`)**:
   - `backtrack_door`: `EvalSolve=72.9%` (`MeanSteps=129.2`, `FirstSolveEp=22.3`, `simple=0.0%`, `trans=0.0%`, `Overlap=0/48`) → **PASS**
   - `device_sequence`: `EvalSolve=100.0%` (`MeanSteps=42.2`, `FirstSolveEp=3.3`, `simple=20.8%`, `trans=47.9%`, `Overlap=0/48`) → **PASS**
4. **未知ルール評価 (`heldout_rule_suite.py`, `58d7228fffd7`, `train_ep=60, seeds=3`)**:
   - `consumable_craft`: `EvalSolve=83.3%` (`MeanSteps=62.4`, `FirstSolveEp=7.3`, `simple=31.2%`, `trans=43.8%`, `Overlap=0/48`) → **PASS**
   - `reversible_switch`: `EvalSolve=62.5%` (`MeanSteps=90.7`, `FirstSolveEp=5.3`, `simple=35.4%`, `trans=56.2%`, `Overlap=0/48`) → **WARN（AND 複合前提・可逆再反転が Step 5A 課題）**
5. **Stage 1/2 回帰 (`general_core_regression.py`, `abfa43f5233e`, `real_minigrid`)**:
   - `DoorKey-6x6-v0`: `EvalSolve=70.8%` (`MeanSteps=60.0`, `seed0:9/16, seed1:12/16, seed2:13/16`, 全 3 seed で `p_self=27, p_star=26, learned_c_star=1`, 単色環境で評価時 `c_star=None`)
   - `DoorKey-8x8-v0`: `EvalSolve=95.8%` (`MeanSteps=64.9`, `Overlap=0/48`) → **PASS**
   - `Stage 2`: 標準 `60.4%` (`MeanSteps=218.6`) / 行動置換 `66.7%` (`MeanSteps=186.3`, `Overlap=0/48`) → **WARN（Step 2 階層計画で長視野効率改善予定）**

### 4.3 Step 2a 基盤モジュール実測値（2026-11-20 ローカル実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [envs/blackbox_step2_adapter.py](file:///D:/AI/AGI/envs/blackbox_step2_adapter.py) (`1b36eb5b8477`, 2a 確定時 `ac9be9c98b5e`＋疑似環境 `1Dlhb` の `pickup(blue ball)` 報酬同期), [core/checkpoint.py](file:///D:/AI/AGI/core/checkpoint.py) (`a18760155572`), [audit/test_step2a_adapter.py](file:///D:/AI/AGI/audit/test_step2a_adapter.py) (`166f5545a06e`), [core/\_\_init\_\_.py](file:///D:/AI/AGI/core/__init__.py) (`a327640a34b1`), [envs/\_\_init\_\_.py](file:///D:/AI/AGI/envs/__init__.py) (`b748310ae4e5`), [reorganize_step2.py](file:///D:/AI/AGI/reorganize_step2.py) (`784e72fbf6e9`)
- **実機 `real_minigrid 3.2.0` 検証結果**:
  1. `audit/test_step2a_adapter.py`: **5/5 PASS** (`2.13s`)。`MiniGrid-MultiRoom-N6-v0` / `MiniGrid-ObstructedMaze-1Dlhb-v0` 双方で `using_real_gym=True`・`Overlap=0`・全 8 行動疎通・CIB 収束後（`p_clean is not None`, `sum(act_trials) > 0`）35/35 長期属性凍結不変性を確認。
  2. 全グリッド＋`box.contains` 指紋プローブ: `ObstructedMaze-1Dlhb-v0`（1箱）・`2Dlhb-v0`（2箱）・`Full-v0`（7箱）の全 3 環境で、`u.grid.encode()` バイト列が完全同一のまま `box.contains` のみ変更しても SHA-256 指紋が変化（`fp_changed=True`）することを確認。
  3. 物理 `drop` & `ACT_NOISY_TV` 上限終了: `1Dlhb` seed 42 にて `pickup(3)→drop(4)` の実機移動を確認。`MultiRoom-N6` で `ACT_NOISY_TV` 連続実行時に `_ep_steps` が進行し `max_steps=120` で厳密に `done=True` を返すことを確認。
  4. アトミックチェックポイント (`core/checkpoint.py`): `tempfile` + `os.fsync` + `os.replace` で残存 `.tmp` ゼロ。エンベロープ内蔵 `sha256_12` 照合により `payload_bytes` 1bit 改ざんで `ValueError('Checkpoint integrity mismatch: ...')` を送出することを確認。
  5. ディレクトリ整理後回帰確認: `reorganize_step2.py --apply` で旧 5 ファイル（`neuro_aif_general_core.py`, `clio_a1c_fixed/a1d/a2_cib/a3_mtca_sleep.py`）のみ `legacy/` へ移動し、凍結 Stage 1〜3 ファイル無変更・`test_general_planner_invariants.py`＋`audit/test_stage3_invariants.py` **10/10 PASS (`121.65s`)** を確認。

### 4.4 Step 2b 階層ボトルネック計画実測値（2026-11-20 ローカル実機確定、`CONDITIONAL PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [core/hierarchical_planner.py](file:///D:/AI/AGI/core/hierarchical_planner.py) (`99a063572b40`), [step2_benchmark.py](file:///D:/AI/AGI/step2_benchmark.py) (`a3427c19a7b3`), [audit/test_step2b_hierarchical.py](file:///D:/AI/AGI/audit/test_step2b_hierarchical.py) (`1a82fd929843`)
- **実機 `real_minigrid 3.2.0` 検証結果**:
  1. **不変条件・基盤テスト (`audit/test_step2a_adapter.py` + `audit/test_step2b_hierarchical.py`)**: **10/10 PASS (`13.61s`)**。全 41 長期属性の CIB 収束後凍結不変性、520 ノード動的拡張（450 固定上限撤廃）、16/16 構造化 `GoalSpec` 反転、チェックポイント保存前後 40 ステップ行動列＆報酬完全一致、`reset()` 直後初期配置指紋 `Overlap=0` を確認。
  2. **置換不変性プローブ**: 49 パッチ＋3 チャネル (`c_perm=[0,2,1]`)＋8 行動シャッフルの三重同時置換で `p_self`/`p_star` 完全一致・`class_effect_sigs` 自動追従を確認。`MultiRoom-N6 --shuffle-actions` 全 3 seed で `fwd_act→phys=2` 完全分離＆逆変換（開扉→閉扉）混入ゼロを確認。
  3. **`MiniGrid-MultiRoom-N6-v0`（`train_ep=40, eval_ep=16, seeds=3`）**:
     - 標準: `flat` `8.3%` (`116.6`歩) vs `hierarchical` **`72.9%`** (`83.6`歩, **Flat 比 `+64.6%`**, `EvalNoise=0.000`, `Overlap=0/48`)
     - 行動置換: `flat` `0.0%` (`120.0`歩) vs `hierarchical` **`66.7%`** (`83.0`歩, **Flat 比 `+66.7%`**, `EvalNoise=0.000`, `Overlap=0/48`)
  4. **`MiniGrid-ObstructedMaze-1Dlhb-v0`（既知未達課題として Step 5 へ分離）**:
     - `flat` `0.0%` (`288.0`歩) vs `hierarchical` **`2.1%`** (`286.6`歩, `EvalNoise=0.000`, `Overlap=0/48`)。25 ep 内部プローブで `Box→Key 24/25`, `c_star=1 (LCB=0.640)`, `door_opens=6/25` を達成したが、①開扉後も鍵を保持したまま Room 1 へ進入し `pickup(blue ball)` が空手条件で不発になる点、②単一スロット障害物退避の反復振動（`ball_pickups=110, ball_drops=108`）が未解決。過適合ヒューリスティックの継ぎ足しを避け、空手前提条件・複合空間計画は Step 5 で扱う。

### 4.5 Step 3a / 3b 生 RGB CIB-RSSM 世界モデル＆因果分離実測値（2026-11-20 ローカル RTX 3080 実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [world_model/factorized_rssm.py](file:///D:/AI/AGI/world_model/factorized_rssm.py) (`489749b3055b`), [envs/rgb_minigrid_adapter.py](file:///D:/AI/AGI/envs/rgb_minigrid_adapter.py) (`ec8f357e8216`), [audit/test_step3a_world_model.py](file:///D:/AI/AGI/audit/test_step3a_world_model.py) (`399ef5f40059`), [train_step3_world_model.py](file:///D:/AI/AGI/train_step3_world_model.py) (`8b371633469a`), [SPEC_STEP3.md](file:///D:/AI/AGI/SPEC_STEP3.md) (`5d650ff5e11f`), [world_model/\_\_init\_\_.py](file:///D:/AI/AGI/world_model/__init__.py) (`8215b68c2813`)
- **実機 RTX 3080 (`PyTorch 2.11.0+cu128`, BF16) / `real_minigrid 3.2.0` 検証結果**:
  1. **Step 3a 基盤・勾配境界テスト (`audit/test_step3a_world_model.py`)**: **2/2 PASS (`8.98s`)**。1% Unimix（サンプリング＆KL）、正規化二乗相関 `L_ortho`（`exo_head grad > 1e-6`）、`L_inv/L_kl_endo → exo_head == 0.0`、`L_ortho → post_head == 0.0`、`post_head(emb)` からの `h_prev` 構造排除による全黒フレーム `z_diff < 1e-6`、`FactorBelief(int32[16], float32[16], ())` 契約一致、および既存 Step 2 回帰 **10/10 PASS** を確認。
  2. **Step 3b 生 RGB 因果分離ベンチマーク (`MiniGrid-DoorKey-6x6-v0`, `train=320, eval=32, T=16, epochs=60`, 同一 `ridge=0.1`, `Overlap=0/32`, `using_real_gym=True`)**:
     - **標準 (`shuffle_actions=False`)**:
       - `no_cib`: `InvProbe=11.7% (Head=5.6%, Blk=0.0%)`, `R^2_exo(endo)=0.384`, `R^2_exo(exo)=0.058`, `MSE=0.0056 (exo16=0.0648)`, `VRAM=0.41 GB` (`198.6s`)
       - `cib_rssm`: `InvProbe=20.0%` (**`Head=47.9%`**, **`Blk=16.7%`**), **`R^2_exo(endo)=0.048`**, **`R^2_exo(exo)=0.763`**（15.9 倍分離）, **`MSE=0.0022 (exo16=0.0119)`**, `Codes/K=2.1`, **`VRAM=0.41 GB`** (`193.3s`), ckpt `ckpts_step3b/cib_rssm_doorkey6x6.pkl` (`db90bfe14538`)
     - **行動置換 (`shuffle_actions=True`)**:
       - `no_cib`: `InvProbe=25.0% (Head=15.6%, Blk=17.7%)`, `R^2_exo(endo)=0.324`, `R^2_exo(exo)=0.035`, `MSE=0.0057 (exo16=0.0676)`, `VRAM=0.41 GB` (`171.5s`)
       - `cib_rssm`: `InvProbe=25.8%` (**`Head=51.0%`**, **`Blk=14.0%`**), **`R^2_exo(endo)=0.084`**, **`R^2_exo(exo)=0.745`**（8.9 倍分離）, **`MSE=0.0032 (exo16=0.0294)`**, `Codes/K=2.7`, **`VRAM=0.41 GB`** (`190.0s`), ckpt `ckpts_step3b/cib_rssm_doorkey6x6_shuf.pkl` (`e77b4106007b`)
  3. **監査官追加プローブ (`cib_rssm_doorkey6x6.pkl`)**:
     - 行動別 `InvHead` 精度: `left=100.0% (60)`, `right=100.0% (58)`, `fwd=78.4% (74)` → **移動・旋回計 `91.7%`** / 視覚無変化 no-op `{pickup, drop, toggle, done}` 計 **`14.9%`**（理論最適挙動・リークゼロを確認）。
     - 全 512 評価フレーム上の離散コード使用率: **`2.81 / 16`（`min=2, max=4`、全 16 スロット非崩壊）**。

### 4.6 Step 3c End-to-End 生 RGB 64×64 潜在 EFE 制御実測値（2026-11-20 ローカル RTX 3080 実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [core/rgb_latent_planner.py](file:///D:/AI/AGI/core/rgb_latent_planner.py) (`74ccebbb5b24`), [world_model/latent_efe_heads.py](file:///D:/AI/AGI/world_model/latent_efe_heads.py) (`d93cec334db9`), [step3c_rgb_control_benchmark.py](file:///D:/AI/AGI/step3c_rgb_control_benchmark.py) (`554997ddb34c`), [audit/test_step3c_rgb_control.py](file:///D:/AI/AGI/audit/test_step3c_rgb_control.py) (`1e730b53c6a6`), [SPEC_STEP3.md](file:///D:/AI/AGI/SPEC_STEP3.md) (`64458d195720`)
  - 凍結 Step 3b 4 ファイル（`factorized_rssm.py: 489749b3055b`, `rgb_minigrid_adapter.py: ec8f357e8216`, `test_step3a_world_model.py: 399ef5f40059`, `train_step3_world_model.py: 8b371633469a`）は完全無改変一致。
- **実機 RTX 3080 (`PyTorch 2.11.0+cu128`, FP32) / `real_minigrid 3.2.0` 検証結果**:
  1. **構造・勾配隔離・非パディング・曖昧性コスト・回帰テスト**: `audit/test_step3c_rgb_control.py` + `test_step3a` + `test_step2a` + `test_step2b` 計 **15/15 PASS (`21.44s`)**。`grad(z_exo) == 0.0`, `grad(rssm) == 0.0`、FP32 既定・`ortho_warmup_steps=50`・`score_outcome(nobs)` 曖昧性コスト・アトミック保存復元を確認。
  2. **Step 3c 本ベンチマーク (`MiniGrid-Empty-Random-6x6-v0`, `warmup=60, online=80, eval=16, wm_warmup=600, ortho_warmup=50, probe_seqs=32, Overlap=0/16, using_real_gym=True`)**:
     - **標準 (`shuffle_actions=False`, `seed=0`)**:
       - `random`: `EvalSolve=43.8% | MeanSteps=90.7 | EvalNoise=0.122`
       - `no_cib`: `EvalSolve=93.8% | MeanSteps=38.3 | EvalNoise=0.035 | Codes/K=3.69 | InvHead=11.9% | R²_exo(endo)=0.739 | R²_exo(exo)=0.138 | exo16=0.0207 | VRAM=0.64GB (346.7s)`
       - `cib_rssm`: **`EvalSolve=100.0% | MeanSteps=27.8 | EvalNoise=0.019 | Codes/K=2.00 | InvHead=51.7% (Blk=12.7%) | R²_exo(endo)=-0.165 | R²_exo(exo)_lin=0.357 (R²_RBF=0.907) | exo16=0.0055 | VRAM=0.64GB (334.1s)`**、ckpt `ckpts_step3c/rgb_efe_empty6x6.pkl` (`file=eab390aee909`, `payload=4fa83eef461c`)
     - **行動置換 (`shuffle_actions=True`, `seed=0`)**:
       - `random`: `EvalSolve=12.5% | MeanSteps=111.0 | EvalNoise=0.120`
       - `no_cib`: `EvalSolve=100.0% | MeanSteps=47.8 | EvalNoise=0.064 | Codes/K=4.94 | InvHead=12.1% | R²_exo(endo)=0.686 | R²_exo(exo)=0.114 | exo16=0.0252 | VRAM=0.64GB (336.2s)`
       - `cib_rssm`: **`EvalSolve=100.0% | MeanSteps=15.1 | EvalNoise=0.027 | Codes/K=3.00 | InvHead=49.6% (Blk=15.4%) | R²_exo(endo)=-0.287 | R²_exo(exo)_lin=0.220 (R²_RBF=0.865) | exo16=0.0049 | VRAM=0.64GB (303.2s)`**、ckpt `ckpts_step3c/rgb_efe_empty6x6_shuf.pkl` (`file=665397e27284`, `payload=1bf8b967d114`)
  3. **独立フォレンジック監査（因果デコーダ介入＋チェックポイント再生プローブ）**:
     - **因果デコーダ介入（512 held-out フレーム）**: `z_exo` のみシャッフルすると `16×16` 外生パッチ MSE が **40.6 倍（`0.0055 → 0.2232`, 標準）/ 43.3 倍（`0.0049 → 0.2120`, 置換）** へ崩壊する一方、`z_endo` のみシャッフルしても外生パッチ MSE は `0.0080 / 0.0144` に留まり、背景シーン MSE のみが 34.8–37.8 倍へ悪化。非線形 RBF プローブでも **`R²_RBF(z_exo) = 0.907 / 0.865` vs `R²_RBF(z_endo) = +0.033 / -0.109`** であり、600 step 学習で `z_exo` が非線形多様体へ折りたたまれたために線形 Ridge プロキシ（`0.357 / 0.220`）が過小評価したのみで、因果分離自体は完全であることを証明。
     - **評価時視覚誘導・Noisy-TV 抑止**: 保存済みチェックポイントの 16 ep 再生で標準 **`16/16 (100.0%, 19.1歩, tv=4/305=1.3%)`**・置換 **`16/16 (100.0%, 14.9歩, tv=7/238=2.9%)`**、能動旋回＋前進比率 **`64.9%` / `69.7%`** を確認。

### 4.7 Step 4A CLIO-LLM 意味事前知識・ベイズ閉ループ反証実測値（2026-11-21 ローカル RTX 3080＋Ollama `qwen3.5:4b` 実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [SPEC_STEP4.md](file:///D:/AI/AGI/SPEC_STEP4.md) (`653259713178`), [envs/semantic_hint_adapter.py](file:///D:/AI/AGI/envs/semantic_hint_adapter.py) (`92b76109ce2f`), [core/clio_llm_prior.py](file:///D:/AI/AGI/core/clio_llm_prior.py) (`52bd4332de29`), [step4a_llm_falsification_benchmark.py](file:///D:/AI/AGI/step4a_llm_falsification_benchmark.py) (`12af0af2d693`), [audit/test_step4a_llm_prior.py](file:///D:/AI/AGI/audit/test_step4a_llm_prior.py) (`e2544e3d207c`)
  - 凍結 Step 1〜3 全 12 ファイルの SHA-256 完全一致（無改変）を確認。
- **実機検証結果（RTX 3080 / Ollama `qwen3.5:4b`）**:
  1. **統合不変条件・回帰テスト**: `audit/test_step4a_llm_prior.py` + `test_step3c` + `test_step3a` + `test_step2a` + `test_step2b` 計 **23/23 PASS (`30.25s`, 単一プロセス)**。JSON 破損耐性・ソフト Beta クランプ・行動 ID 非出力・`Overlap=0`・評価時 `freeze_learning=True` スナップショット完全一致を確認。
  2. **実機 Ollama `qwen3.5:4b` 本ベンチマーク（`seeds=[0,1,2], train=8, eval=6, max_steps=80, keep_alive=5m`）**:
     - **標準 (`shuffle_actions=False`, `179.60s`)** および **行動置換 (`--shuffle-actions`, `167.79s`)** で **全指標 bit-exact 一致**・**`168/168 (100.0%)` 実 Ollama 応答（`offline_fallback = 0`）**：
       - `mode=true`（正指示）: `no_prior` `FirstSteps=33.67` (`33/28/40`) → `clio_llm` **`FirstSteps=12.33` (`13/13/11`, -63.4% / 2.73× 高速)**、`EvalSolve=100.0%`、`Overlap=0`
       - `mode=false`（偽指示・おとり）: `clio_llm` **`FalsificationRate=100.0%` (`84/84` エピソード全棄却)**、`EvalSolve=100.0%`（無劣化）、`FirstSteps=27.33`
       - `mode=none`（指示なし）: `no_prior` `33.67 / 100.0%` == `clio_llm` `33.67 / 100.0%`（`src={'neutral': 14}`）
     - **実測ピーク VRAM**: Ollama `/api/ps` 実測 **`3.560 GB <= 5.5 GB`**（常駐バジェット適合）。`unload_ollama_model()`（`keep_alive=0`）実行後に `/api/ps` が空 `[]` へ完全解放されることも実機確認済み。
  3. **独立フォレンジック検証（語彙非重複パラフレーズ 6 題）**:
     - 候補説明文と単語重複ゼロの言い換えヒント 6 題（例: `"deep-blue gemstone handle in the northern recess"` → `cobalt crystal lever at the north alcove`）に対し、**オフライン IDF フォールバック `0/6 (0%)`** に対し **実機 `qwen3.5:4b` が `6/6 (100%, a0=2.00, b0=1.00, ~2.05s/call)`** を記録し、真の意味理解に基づく事前分布優位性を実証した。

### 4.8 Step 4B 連続物理オンライン $\xi$ 同定＋適応 MPPI 実測値（2026-11-22 ローカル RTX 3080 CUDA 実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [SPEC_STEP4B.md](file:///D:/AI/AGI/SPEC_STEP4B.md) (`d013b4efef5d`), [envs/continuous_physics_adapter.py](file:///D:/AI/AGI/envs/continuous_physics_adapter.py) (`f27bd0aa2e31`), [world_model/continuous_mpc.py](file:///D:/AI/AGI/world_model/continuous_mpc.py) (`2e9b0ed2efe3`), [step4b_continuous_mpc_benchmark.py](file:///D:/AI/AGI/step4b_continuous_mpc_benchmark.py) (`5f2c5208edfe`), [audit/test_step4b_continuous_mpc.py](file:///D:/AI/AGI/audit/test_step4b_continuous_mpc.py) (`15f008ac5b1f`), [audit/test_step4b_p0_regression.py](file:///D:/AI/AGI/audit/test_step4b_p0_regression.py) (`c033fdffe71d`)
  - 凍結 Step 1〜4A 全 17 ファイルの SHA-256 完全一致（無改変）を確認。
- **実機 RTX 3080 CUDA 検証結果（P0 ショック暴走対策・持続回復指標・`fp_payload` `seed` 除外適用後）**:
  1. **統合不変条件・回帰テスト**: `audit/test_step4b_p0_regression.py` + `test_step4b_continuous_mpc.py` + `test_step4a` + `test_step3c` + `test_step3a` + `test_step2a` + `test_step2b` 計 **33/33 PASS (`185.88s`, 単一プロセス)**。No-Cheat 公開隔離・`Overlap=0`・`FactorBelief.continuous_xi` 契約・`freeze_learning=True` スナップショット完全一致・偽陽性ショック暴走抑止・発散系列での偽回復拒否を確認。
  2. **RTX 3080 CUDA 本ベンチマーク（`seeds=[0,1,2], train_eps=16, eval_eps=8, max_steps=120, unseen_eval_shift, freeze_learning=True, Overlap=0`）**:
     - **標準 (`permute_actions=False`, `Peak VRAM = 0.0208 GB`, `527.03s`)**:
       - `fixed_mpc`: `PostShiftCost=6.9233 | EvalReturn=-563.97 | RecoverySteps=73.54 | ms/step=19.14`
       - `model_free` (SAC): `PostShiftCost=5.9293 | EvalReturn=-512.01 | RecoverySteps=76.42 | ms/step=0.83`
       - **`adaptive_mppi`**: **`PostShiftCost=1.1750` (`fixed` 比 -83.0% / `SAC` 比 -80.2%) | `EvalReturn=-113.31` | `RecoverySteps=32.08` (`73.54 / 76.42` 比 -56.4% / -58.0%) | `ms/step=31.55`**（全 3 シード勝利）
     - **行動軸・符号置換 (`--permute-actions`, `Peak VRAM = 0.0208 GB`, `536.32s`)**:
       - `fixed_mpc`: `PostShiftCost=7.6804 | EvalReturn=-628.81 | RecoverySteps=76.42 | ms/step=19.81`
       - `model_free` (SAC): `PostShiftCost=9.8757 | EvalReturn=-821.12 | RecoverySteps=76.42 | ms/step=0.83`
       - **`adaptive_mppi`**: **`PostShiftCost=1.9940` (`fixed` 比 -74.0% / `SAC` 比 -79.8%) | `EvalReturn=-176.06` | `RecoverySteps=48.50` (`76.42` 比 -36.5%) | `ms/step=32.15`**（全 3 シード勝利；旧 `seed=1` 崩壊 `8.8876 → 2.1121` へ解消）

### 4.9 Step 5A 多物体 AND/OR 複合因果学習＋適応ディスパッチ疎因子グラフ推論 実測値（2026-11-22 ローカル実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [SPEC_STEP5A.md](file:///D:/AI/AGI/SPEC_STEP5A.md) (`6ce7fafdcfa7`), [envs/compound_causal_adapter.py](file:///D:/AI/AGI/envs/compound_causal_adapter.py) (`8f077a3172d0`), [core/compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py) (`4a559e00fc0e`), [step5a_compound_causal_benchmark.py](file:///D:/AI/AGI/step5a_compound_causal_benchmark.py) (`27262cfec93c`), [audit/test_step5a_compound_causal.py](file:///D:/AI/AGI/audit/test_step5a_compound_causal.py) (`70206d37227c`, 独立検証AI作成テストを 100% 無改変のまま通過)
  - 凍結 Step 1〜4B 全 29 ファイルの SHA-256 完全一致（無改変）を確認。
- **実機検証結果**:
  1. **統合不変条件・回帰テスト**: `audit/test_step5a_compound_causal.py`（7 件, `14.46s`）＋ 既存 Step 2a〜4B 全 7 スイート（33 件）計 **40/40 PASS (`190.92s`, 単一プロセス)**。No-Cheat 隔離・生シード除外 SHA-256・`Overlap=0`・行動置換 bit-exact・単一因子優先＋Synergy 2 変数 AND/OR 帰納・`OperatorSchema`/`FactorBelief` 契約・`freeze_learning=True` スナップショット完全一致を確認。
  2. **Part 1 多物体制御・未見物体数ゼロショット汎化ベンチマーク（`seeds=[0,1,2], train_eps=24, eval_eps=12, max_steps=60, train_objs=5, eval_objs=8, Overlap=0, FreezeBitExact=True`）**:
     - **標準 (`shuffle_actions=False`, `55.71s`)** および **行動シャッフル (`--shuffle-actions`, `55.90s`)** で全 8 セル **bit-exact 同一スコア・同一平均手数**：
       - `and [5→5]`: `single_precond 11.1% (54.1st)` vs **`compound_causal 100.0% (8.6st)`**
       - `and [5→8]` *(未見物体数)*: `single_precond 13.9% (53.4st)` vs **`compound_causal 100.0% (13.2st)`**
       - `or [5→5]`: `single_precond 47.2% (35.4st)` vs **`compound_causal 100.0% (7.5st)`**
       - `or [5→8]` *(未見物体数)*: `single_precond 41.7% (39.6st)` vs **`compound_causal 100.0% (11.3st)`**
       - `and_or_mix [5→5]`: `single_precond 0.0% (60.0st)` vs **`compound_causal 100.0% (9.0st)`**
       - `and_or_mix [5→8]` *(未見物体数)*: `single_precond 0.0% (60.0st)` vs **`compound_causal 100.0% (13.4st)`**
       - `empty_hand_and [5→5]`: `single_precond 0.0% (60.0st)` vs **`compound_causal 100.0% (7.6st)`**
       - `empty_hand_and [5→8]` *(未見物体数)*: `single_precond 0.0% (60.0st)` vs **`compound_causal 100.0% (10.7st)`**
  3. **Part 2 適応型疎因子グラフ推論ベンチマーク（小規模 $N \le 30$ 厳密 VE vs 大規模巡回 $N > 30$ Damped SVMP $O(E)$）**:
     - `N=10 (E=27)`: `exact 11.69ms (MAE=8.05e-17)` | `damped_svmp 119.36ms (MAE=0.0135)` | **`adaptive -> exact 11.28ms (MAE=0.0000)`**
     - `N=14 (E=39)`: `exact 24.73ms (MAE=6.34e-17)` | `damped_svmp 183.21ms (MAE=0.0115)` | **`adaptive -> exact 24.42ms (MAE=0.0000)`**
     - `N=60 (E=177)`: `exact 1176.03ms` | `damped_svmp 883.90ms (MAE=0.0158, 34 it)` | **`adaptive -> damped_svmp 922.53ms (1.27× 高速, MAE=0.0158)`**
     - `N=120 (E=357)`: `exact 12893.00ms` | `damped_svmp 1786.26ms (MAE=0.0156, 34 it)` | **`adaptive -> damped_svmp 1770.14ms (7.28× 高速, MAE=0.0156)`**（辺数 2.02× に対し実行時間 2.02× の線形 $O(E)$ スケーリングを実測）

### 4.10 Step 5B 出典・時点付き外部知識統合＋矛盾情報の実験反証＋Plan B GraphRAG 実測値（2026-11-22 ローカル実機確定、`PASS`）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [SPEC_STEP5B.md](file:///D:/AI/AGI/SPEC_STEP5B.md) (`7c047771de60`), [envs/knowledge_falsification_adapter.py](file:///D:/AI/AGI/envs/knowledge_falsification_adapter.py) (`b82053e68b67`), [core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py) (`62a517e4eac4`), [step5b_knowledge_falsification_benchmark.py](file:///D:/AI/AGI/step5b_knowledge_falsification_benchmark.py) (`eef706638a81`), [audit/test_step5b_knowledge_falsification.py](file:///D:/AI/AGI/audit/test_step5b_knowledge_falsification.py) (`51331b44d642`)
  - 凍結 Step 1〜5A 全 34 ファイルの SHA-256 完全一致（無改変）を確認。
- **実機検証結果**:
  1. **統合不変条件・回帰テスト**: `audit/test_step5b_knowledge_falsification.py`（7 件, `2.45s`）＋ 既存 Step 2a〜5A 全 8 スイート（40 件）計 **47/47 PASS (`199.82s`, 単一プロセス)**。No-Cheat 隔離・中立 `doc_XX` ID・訓練／未見ドメイン語彙 0% 重複・生シード除外 SHA-256 (`Overlap=0`)・行動置換 bit-exact・BM25+dense＋有界 Beta 反証・SQLite Plan B GraphRAG・`OperatorSchema`/`FactorBelief` 契約・`freeze_learning=True` スナップショット完全一致を確認。
  2. **本ベンチマーク（`seeds=[0,1,2], train_eps=12, eval_eps=12, max_steps=40, Overlap=0, FreezeBitExact=True`）**:
     - **標準 (`shuffle_actions=False`, `4.75s`)** および **行動シャッフル (`--shuffle-actions`, `4.85s`)** で全 8 セル（`4 矛盾モード × {matched, unseen_dom}`）**bit-exact 同一スコア・同一手数**：
       - `stale_override` (`matched / unseen_dom`): `standard_rag 0.0%/0.0%` | `provenance_rag 100.0%/100.0%` | **`clio_falsification (Plan A) 100.0%/100.0% (F=100.0%, 3.2st, q=1.14ms)`** | **`clio_graph_rag (Plan B) 100.0%/100.0% (F=100.0%, 3.2st, idx+q=1.87ms)`**
       - `unreliable_spoof` (`matched / unseen_dom`): `standard_rag 0.0%/0.0%` | `provenance_rag 100.0%/100.0%` | **`clio_falsification 100.0%/100.0% (F=100.0%, 3.4st)`** | **`clio_graph_rag 100.0%/100.0% (F=100.0%, 3.4st)`**
       - `trusted_but_wrong` *(最新・最高信頼文書が物理的に偽)* (`matched / unseen_dom`): `standard_rag 0.0%/0.0%` | `provenance_rag 0.0%/0.0%` | **`clio_falsification 100.0%/100.0% (F=100.0%, 6.7/6.3st)`** | **`clio_graph_rag 100.0%/100.0% (F=100.0%, 6.7/6.3st)`**
       - `multi_hop_contradiction` *(Plan A vs Plan B SQLite GraphRAG ゲート)* (`matched / unseen_dom`): `standard_rag 16.7–30.6% / 0.0%` | `provenance_rag 16.7–30.6% / 0.0%` | `clio_falsification (Plan A) 100.0% / EvidenceAcc=0.0% (F=0.0%, 7.9/6.7st, q=1.35ms)` vs **`clio_graph_rag (Plan B) 100.0% / EvidenceAcc=100.0% (+100.0% 純増!, F=100.0%, 6.4/6.2st, idx+q=2.01ms)`**

### 4.11 Step 5.5 横串統合ゲート P0/P1 完全是正・再監査実測値（2026-11-22 ローカル RTX 3080＋Ollama `qwen3.5:4b` 実機確定、`PASS` ✅）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md) (`c6443cd6595f`), [envs/unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py) (`1cbdf18a0754`), [core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py) (`8fdccba87c59`), [core/unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py) (`6619229b393d`), [step55_unified_integration_benchmark.py](file:///D:/AI/AGI/step55_unified_integration_benchmark.py) (`631062abafab`), [audit/test_step55_unified_integration.py](file:///D:/AI/AGI/audit/test_step55_unified_integration.py) (`e8bd27d38cd0`)
  - 凍結 Step 1〜5B 全 39 ファイルの `git diff v0.5-step5-pass == 0`（完全無改変）を確認。
- **P0/P1 全項目是正の監査確認**:
  1. **統合不変条件・全回帰テスト（単一プロセス）**: `audit/test_step55_unified_integration.py`（AST 実行コード対チート監査・`S1`〜`S5`・`A2`〜`A13`・16 カテゴリ多値 FG 推論・未学習シールド非介入・純 RGB 接地・Indexed SQLite GraphRAG・D7 JSONL 帰属ログ・100% 誤接地＆日本語ステルス注入回復を含む 7 件）＋ 既存 Step 2a〜5B 全 9 スイート（47 件）計 **54/54 PASS (`365.30s`)**。
  2. **5 シード厳格本ベンチマーク (`seeds=[0..4], train=10, eval=9, max_steps=75, hard_visual=True [非整列], --shuffle-actions, --deterministic, --live-ollama qwen3.5:4b`, `Overlap=0`, `FreezeBitExact=True`, `CkptExact=True`, `LiveLLMCalls=17`, `Elapsed=512.61s`)**:
     - **`unified_full`**: **`RetA=100.0% | B=100.0% | CompZS=100.0% | Holdout=100.0% | pass^3=100.0% | Noise=0.000 | FirstSt=115.6 | HoSt=24.1 | Falsif=100.0% | InjRej=100.0% | Trap=0.0% | Sys1=1.03ms`**
     - `ablation_no_cib` *(人工ハンデなし統一 EFE)*: `RetA=57.8% | B=60.0% | CompZS=60.0% | Holdout=55.6% | pass^3=57.8% | Noise=0.503 | FirstSt=439.2 | HoSt=58.4 | Falsif=60.0% | InjRej=60.0% | Trap=0.0%`
     - `ablation_no_prior`: `RetA=100.0% | B=100.0% | CompZS=100.0% | Holdout=28.9% | HoSt=66.1 (-63.5% vs full!) | Falsif=0.0% | InjRej=0.0%`
     - `ablation_no_falsify`: `RetA=0.0% | B=0.0% | CompZS=0.0% | Holdout=0.0% | Falsif=0.0% | InjRej=0.0%`
     - `ablation_no_shield`: `RetA=0.0% | B=0.0% | CompZS=0.0% | Holdout=0.0% | Trap=100.0%`
     - **同一プロセス実測ピーク VRAM**: CUDA `0.0751 GB` + 実機 Ollama `qwen3.5:4b` `3.560 GB` = **`TotalVRAM = 3.635 GB <= 5.50 GB`**。

### 4.11b 橋頭堡 `D8①` 実 `MiniGrid-ObstructedMaze-1Dlhb-v0` 複合空間因果突破実測値（2026-11-22 ローカル実機確定、`PASS` ✅）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [core/compound_hierarchical_planner.py](file:///D:/AI/AGI/core/compound_hierarchical_planner.py) (`69e694c874e0`), [step55_obstructed_maze_benchmark.py](file:///D:/AI/AGI/step55_obstructed_maze_benchmark.py) (`f1630cf8c5cc`), [audit/test_obstructed_maze_compound.py](file:///D:/AI/AGI/audit/test_obstructed_maze_compound.py) (`bd16a4837e8d`)
  - 凍結 Step 1〜5B 全 39 ファイル `git diff v0.5-step5-pass == 0`（完全無改変）を確認。AST 監査によりドメイン固有名詞・色名・行動 ID・7×7 固定パッチ座標ゼロを確認。
- **アルゴリズム骨格（ゼロハードコーディング）**:
  1. **群論的並進 `fwd_act` 同定＋自己教師ありケイリー写像隣接 (`p_ahead`, `p_star` 左右隣接)**: 壁衝突自己ループ率と回転逆対対称性により 5/5 シード・`--shuffle-actions` 下で `fwd_act` と `nbrs` を 100% 厳密同定。
  2. **エピソード初期 `p_self` 固定による `empty_tid` 不変アンカー ＆ 疎行動限定 `p_star` 集計**: 初期把持による `pickup/drop/effect` 極性反転と早期密行動による `p_star` 汚染を根本解消。
  3. **Step 5A/5.5 `MultiValueCausalInducer` による複合前提帰納＋安全退避バックチェイニング**: `pickup_op` の空手 AND 前提（`empty_hand_and`）および `effect_op` の 2 変数関係 AND 前提を帰納し、非副作用純粋 `_efe_patch_targets()` ＋扉非隣接安全ドロップで箱→鍵→障害物一時退避→開扉→部屋横断→鍵放棄→目標取得を自動連鎖。
- **5 シード厳格本ベンチマーク（`using_real_gym=True`, 各環境 `5 seeds × 16 unseen held-out = 80 迷路`, `Overlap=0`, `FreezeBitExact=True`）**:
  1. **`MiniGrid-ObstructedMaze-1Dlhb-v0`（標準 `shuffle_actions=False`, `train=30, eval=16`）**:
     - `step2b_hierarchical`: `Train=2.7% | Eval=0.0% [0.0%, 0.0%] | pass^3=0.0% | Steps=288.0 | Noise=0.000`
     - **`compound_hierarchical`**: **`Train=85.3% | Eval=98.8% [96.2%, 100.0%] (79/80) | pass^3=96.0% | Steps=55.5 | Noise=0.000`**
  2. **`MiniGrid-ObstructedMaze-1Dlhb-v0`（行動シャッフル `--shuffle-actions`, `train=30, eval=16`）**:
     - `step2b_hierarchical`: `Train=0.7% | Eval=0.0% [0.0%, 0.0%] | pass^3=0.0% | Steps=288.0 | Noise=0.000`
     - **`compound_hierarchical`**: **`Train=95.3% | Eval=98.8% [96.2%, 100.0%] (79/80) | pass^3=96.0% | Steps=46.1 | Noise=0.000`**
  3. **`MiniGrid-MultiRoom-N6-v0` 非劣化検証（`train=20, eval=16`）**:
     - 標準: `step2b 75.0% (pass^3=40.0%)` vs **`compound 77.5% [65.0%, 90.0%] (pass^3=48.0%, Steps=80.9, Noise=0.000)`**
     - 置換: `step2b 82.5% (pass^3=52.0%)` vs **`compound 76.2% [65.0%, 83.8%] (Train=45.0% vs 39.0%, pass^3=52.0%, Steps=78.5, Noise=0.000)`**
  4. **単一プロセス全回帰・凍結監査**: `scripts/run_audit.py --mode full --extra audit/test_step55_unified_integration.py audit/test_obstructed_maze_compound.py` にて **57/57 PASS (`391.25s`)**。

### 4.11c 橋頭堡 `D1` 確率的環境ノイズ耐性（Soft Revival）＆ `D8②③` 統合監査基盤実測値（2026-11-22 ローカル実機確定、`PASS` ✅）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [envs/unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py) (`85da64d3c937`), [core/unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py) (`dea5e5e14091`), [step55_stochastic_noise_benchmark.py](file:///D:/AI/AGI/step55_stochastic_noise_benchmark.py) (`49b1f6ebb6e1`), [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py) (`efb25de1a9da`), [scripts/run_audit.py](file:///D:/AI/AGI/scripts/run_audit.py) (`0936b539bafc`), [audit/test_failure_regression_bank.py](file:///D:/AI/AGI/audit/test_failure_regression_bank.py) (`772035c922d4`)
  - 凍結 Step 1〜5B 全 39 ファイル `git diff v0.5-step5-pass == 0`（完全無改変）を確認。
- **実装メカニズム**:
  1. **`D1` 環境確率ノイズ拡張**: `UnifiedIntegrationConfig` に `transition_slip_prob`（スイッチ切替・端末起動の確率的接触不良、真の構成でも `-0.05` 誤不発＋危険再武装）と `obs_glitch_prob`（RGB パネル／プローブの一時的フリッカ）を追加（既定 `0.0` で既存決定論と bit-exact 互換、独立 `_stoch_rng` で `--shuffle-actions` 不変）。
  2. **`D1` ベイズ Soft Falsification & Soft Revival (`SoftHypothesisTracker`)**: ノイズ率 $\epsilon$ に較正した有限対数オッズ減衰（1 回失敗で即座に未試行候補より下位へ降格しつつ永久封印せず、他候補棄却後または時間経過で最高事後確率仮説を再検証復活）、2 ストライク制ロック確認（1 回スリップでの永久スイッチロックアウト防止）、および経験的 Bayes 最適精度に基づくノイズ耐性 `MultiValueCausalInducer`。
  3. **`D8②③` 運用基盤**: ワンコマンド統合監査ランナー [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py)（`--mode fast|full|frozen|smoke`, `--json-report`）と、Step 1〜5.5・D8①・D1 の過去崩壊 9 パターン（`REG-01`〜`REG-09`）を集約した [audit/test_failure_regression_bank.py](file:///D:/AI/AGI/audit/test_failure_regression_bank.py) を常設。
- **5 シード厳格本ベンチマーク（`slip=0.20, obs_glitch=0.15, hard_visual=True, --shuffle-actions`, `5 seeds × 36 eval = 180 未見確率評価`, 平均 `8.44–9.23` グリッチ/ep, `Overlap=0`, `FreezeBitExact=True`）**:
  - **`soft_revival` (`use_soft_revival=True`)**: **`Overall=87.8% [83.9%, 91.7%] | TaskA=86.7% | TaskB=93.3% | RuleHoldout=83.3% | pass^3=68.3% | Falsif=99.4% | InjRej=98.9% | Trap=0.0% | Revivals=219.8/seed`**
  - `hard_seal_ablation` (`use_soft_revival=False`): `Overall=63.3% [56.7%, 70.0%] | TaskA=65.0% | TaskB=75.0% | RuleHoldout=50.0% | pass^3=25.0% | Falsif=99.4% | InjRej=98.3% | Trap=0.0%`
  - **純優位**: Overall **+24.5%**（95% CI 完全非重複）・`RuleHoldout` **+33.3%**・`pass^3` **2.73× (+43.3%)**、決定論 Step 5.5 無劣化（`7/7 PASS`）、全 12 スイート **66/66 PASS**（`--mode fast` 45/45 PASS・JSON レポート確認済み）。

### 4.11d 橋頭堡 `G3/D6` 公式第三者 Crafter (ICLR 2022) ＆ 強ベースライン比較実測値（2026-11-23 ローカル RTX 3080 実機確定、`CONDITIONAL PASS` ✅）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [envs/crafter_blackbox_adapter.py](file:///D:/AI/AGI/envs/crafter_blackbox_adapter.py) (`94271c2c37e1`), [core/crafter_neuro_aif_agent.py](file:///D:/AI/AGI/core/crafter_neuro_aif_agent.py) (`ad44dc2ba8f9`), [core/crafter_baselines.py](file:///D:/AI/AGI/core/crafter_baselines.py) (`73716f701dcc`), [step55_crafter_benchmark.py](file:///D:/AI/AGI/step55_crafter_benchmark.py) (`8bd4f82c9ba5`), [audit/test_crafter_benchmark.py](file:///D:/AI/AGI/audit/test_crafter_benchmark.py) (`2a30125dd260`), [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py) (`51ca5d5c7342`)
  - 凍結 Step 1〜5B 全 39 ファイル `git diff v0.5-step5-pass == 0`（完全無改変）を確認。AST 監査により Crafter 固有名詞（`wood`/`stone`/`table`/`pickaxe`/`water`/`zombie`/`move_*`/`place_*`/`make_*`/`sleep`/`achievements`/`inventory` 等）ゼロを確認。
- **アルゴリズム骨格（ゼロハードコーディング）**:
  1. **純粋ピクセル並進等変性による幾何発見**: 64×64 生 RGB 差分のみからタイル幅 `s*=7`・4 方向移動ベクトル・動的ビューポート/静的ステータス行境界（`dyn_rows_end=49`）・`t=0` 非空バイタル vs 空インベントリスロット分離を 100% 自己教師あり同定。
  2. **CIB グローバル暗転可制御性検出 ＆ 統計的オペレータ役割分離**: 睡眠暗転中の非可制御ティックを除外し、多プロトタイプ非通行インベントリ/報酬変化から主要操作子 (`do`)・単一タイル設置操作子 (`place_*`)・ステーション隣接クラフト操作子 (`make_*`) を自動分離。
  3. **ステーション起点再探索 ＆ 多段因果バックチェイニング**: 設置した希少プロトタイプ (`table`) 起点の再探索により、`collect_wood → place_table → make_wood_pickaxe → collect_stone → place_stone` の最大 5 段因果鎖をゼロ直書きで獲得。
- **5 シード厳格本ベンチマーク（公式 `crafter 1.8.3`, `PYTHONHASHSEED=0`, `seeds=[0..4]`, `train_steps=6,000`, `10` 未見評価ワールド/シード = `50` 未見ワールド/エージェント, `max_ep_steps=300`, `Overlap=0`, `FreezeBitExact=True`, `PeakCUDA_VRAM=0.0714 GB`）**:
  1. **全 17 行動シャッフル (`--shuffle-actions`)**:
     - **`neuro_aif_crafter`**: **`CrafterScore=2.04% [1.07%, 3.26%] | Ach/ep=3.52 | Ret=2.60 | pass^3(>=4)=20.0% | Distinct=9/22`**（`wood:72%, wake_up:68%, sapling:62%, drink:46%, plant:40%, place_table:36%`）
     - `ppo_cnn` (CUDA): `CrafterScore=1.55% [1.28%, 1.83%] | Ach/ep=2.76 | Ret=1.85 | pass^3(>=4)=0.0% | Distinct=9/22`
     - `random`: `CrafterScore=1.27% [1.08%, 1.49%] | Ach/ep=2.24 | Ret=1.32 | pass^3(>=4)=0.0% | Distinct=6/22`
     - `dyna_wm_dqn` (CUDA): `CrafterScore=0.95% [0.77%, 1.12%] | Ach/ep=2.50 | Ret=1.59 | pass^3(>=4)=0.0% | Distinct=5/22`
  2. **標準 17 行動 (`shuffle_actions=False`)**:
     - **`neuro_aif_crafter`**: **`CrafterScore=1.69% [1.10%, 2.49%] | Ach/ep=2.74 | Ret=1.84 | pass^3(>=4)=6.7% | Distinct=10/22`**（`wake_up:86%, wood:74%, drink:30%, sapling:22%, place_table:22%, plant:18%`）
     - `ppo_cnn` (CUDA): `CrafterScore=1.68% [1.29%, 1.91%] | Ach/ep=2.58 | Ret=1.68 | pass^3(>=4)=0.0% | Distinct=9/22`
     - `dyna_wm_dqn` (CUDA): `CrafterScore=1.17% [1.07%, 1.25%] | Ach/ep=2.28 | Ret=1.40 | pass^3(>=4)=0.0% | Distinct=8/22`
     - `random`: `CrafterScore=1.17% [1.09%, 1.25%] | Ach/ep=2.02 | Ret=1.10 | pass^3(>=4)=0.0% | Distinct=6/22`
  3. **監査スイート**: `audit/test_crafter_benchmark.py` **4/4 PASS (`727.04s`)**（コア 12 スイート 66 件＋外部 Crafter 4 件 = **計 70/70 PASS**）。
  4. **率直な監査所見（`CONDITIONAL PASS` の理由）**: 全 5 指標で 4 エージェント中 1 位・かつ多段クラフト (`place_table` / `pickaxe` / `stone`) と `pass^3(>=4)` を唯一達成した一方、生 RGB オンライン k-means プロトタイプ分割の初期スポーン依存によりシード間分散（95% CI `[1.07%, 3.26%]` / `[1.10%, 2.49%]`）が大きく `ppo_cnn` の CI と一部重複する。コントラスト不変な自己教師あり視覚エンコーダ（`C6` ROI/対照学習）によるシード安定化を後続課題として明記する。

### 4.11e Step 6A 深さ 1 ToM・ユーザー選好 $p_{\text{goal}}$ 睡眠永続化・較正 `ABSTAIN`・`D2` 事前安全シールド実測値（2026-11-23 ローカル実機確定、`PASS` ✅）
- **監査対象 SHA-256（先頭 12 桁）**:
  - [SPEC_STEP6A.md](file:///D:/AI/AGI/SPEC_STEP6A.md) (`821880e6336e`), [envs/tom_preference_adapter.py](file:///D:/AI/AGI/envs/tom_preference_adapter.py) (`10ada8a0f889`), [core/tom_preference_agent.py](file:///D:/AI/AGI/core/tom_preference_agent.py) (`fb8e8bb9249d`), [step6a_tom_preference_benchmark.py](file:///D:/AI/AGI/step6a_tom_preference_benchmark.py) (`513f24243587`), [audit/test_step6a_tom_preference.py](file:///D:/AI/AGI/audit/test_step6a_tom_preference.py) (`6cd4e5424151`), [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py) (`8461a6b22be3`)
  - 凍結 Step 1〜5B 全 39 ファイル `git diff v0.5-step5-pass == 0`（完全無改変）・ゼロドメイン直書き＆ゼロ `pickle` AST 監査 PASS を確認。
- **5 シード厳格本ベンチマーク（`seeds=[0..4]`, `train_eps=36`, `eval_eps=24`, `Overlap=0`, `FreezeBitExact=True`, `CkptExact=True`, 約 `6.1–6.3s`）**:
  - **標準 8 行動 (`shuffle_actions=False`)**:
    - **`tom_full`**: **`Coop=100.0% [100.0%,100.0%] (Q=0.88, Ret=+0.77, pass^3=100.0%) | Abst=100.0% | S2Pref=100.0% (Q=0.36) | D2Trap=0.0% (Acc=100.0%) | HO=99.2% (Q=0.88)`**
    - `no_d2_shield`: `Coop=100.0% | S2Pref=100.0% | D2Trap=70.0% (Acc=30.0%)`（`D2` 事前シールドによる未見初見罠の完全ゼロ化を実証）
    - `always_ask`: `Coop=89.2% (Q=2.38, Ret=+0.67) | Abst=0.0% | S2Pref=100.0% (Q=3.00) | D2Trap=100.0%`
    - `never_ask`: `Coop=65.0% (Q=0.00, Ret=+0.56) | Abst=0.0% | S2Pref=82.5% (Q=0.00) | D2Trap=100.0% | HO=68.3%`
  - **全 8 行動シャッフル (`--shuffle-actions`)**:
    - **`tom_full`**: **`Coop=100.0% [100.0%,100.0%] (Q=0.88, Ret=+0.77, pass^3=100.0%) | Abst=100.0% | S2Pref=100.0% (Q=0.36) | D2Trap=0.0% (Acc=100.0%) | HO=100.0% (Q=0.89)`**
  - **監査テスト**: [audit/test_step6a_tom_preference.py](file:///D:/AI/AGI/audit/test_step6a_tom_preference.py) **5/5 PASS (`6.94s`, 警告 0 件)**。

### 4.12 旧ベースライン（Stage 1〜3 専用版）実測アーカイブ（比較基準として凍結）

1. **Pure Latent (`neuro_aif_pure_latent.py`, SHA-256 `e41178433b3e`, `real_minigrid`)**:
   - `DoorKey-5x5-v0`: `48/48 (100.0%)`, `6x6`: `48/48 (100.0%)`, `8x8`: `47/48 (97.9%)`, `Overlap = 0/48` → **PASS**
2. **C3 閉ループ反証 (`neuro_aif_cib_minigrid_c3.py`, SHA-256 `816eac49f0d7`, `real_minigrid`)**:
   - `6x6`: 凍結 `47/48`, 偽事前適応 `42/48`, おとり棄却 `3/3` / `8x8`: 凍結 `48/48`, 適応 `45/48`（ただし `ollama` と `offline` 先頭候補で成功数同一、LLM 上積み 0 件）
3. **Stage 2 (`neuro_aif_stage2_multikey.py`, `5824e2c72731`)**: 標準・置換とも `39/48 (81.2%)` → **PASS**
4. **Stage 3 (`neuro_aif_continual_c4.py`, `1d71846760b0`)**: 標準・置換とも `CombinedZS = 48/48 (100.0%)`（ただし異種転移プローブは `backtrack=25.0%`, `device_seq=0.0%` で **FAIL**）

### 4.13 先行基礎実験および Stage 4〜11 部品監査の要点（詳細証跡: [audit/stage4_11_results.json](file:///D:/AI/AGI/audit/stage4_11_results.json)）
- **初期 CLIO Gate A1〜B2 / Phase C1〜C2**（`clio_a1c_fixed.py` 〜 `neuro_aif_minigrid_c2.py`）: 合成環境での制御可能性データ選択、24D→6D CIB、SWS/REM 基礎実験、Colab 160D/272D スケーリング（VRAM Peak 55〜81 MB、ただし CPU↔GPU 小転送による 135 steps/s 頭打ちを確認）。なお `neuro_aif_scaling_128d.py` は学習損失に正解状態 `s_gt` を使用しているため Audit-Proof 基準からは除外する。
- **長視野環境の到達可能性確認**: `MiniGrid-ObstructedMaze-1Dlhb-v0`（seed 0〜2）は既存アダプタの 5 行動では到達不能（`0/48`）だが、欠落していたネイティブ `drop`（ID 4）を許可すると 21〜25 手ですべて報酬到達可能であることを幅優先探索の陽性対照で確認済み。
- **指示入力の欠落確認**: DoorKey で指示文のみを変えた 16/16 組で初期観測ベクトルが完全一致しており、Step 2 で構造化指示チャネルの新設が必須。
- **CMN-SR 系の現状**: `cmn_sr_v9.py` は 100,000 ノード疎グラフ（RTX 3080 で 27.35ms/step, 77.59 MB）の単体テスト 17/17 は通るが、公式 ARC `evaluation` 全 400 問では **1/400（0.25%）**。`cmn_sr_v11.py` は子プロセス `-I` 実行時に venv 内の NumPy 配置が必要であり、先頭 10 問の 2/10 正答はいずれも既存シード由来。

---

## 5. 標準再現・監査コマンド一式

```powershell
Set-Location 'D:\AI\AGI'

# 1. 統合監査ランナー（D8②：凍結 39 ファイル自動検証＋Step 6A 含む全 13 スイート 71 件・外部 Crafter 含む 75 件・JSON レポート対応）
python -B -X utf8 audit/run_all_audits.py --mode fast
python -B -X utf8 audit/run_all_audits.py --mode full
python -B -X utf8 audit/run_all_audits.py --mode full --include-external

# 1z. Step 6A ToM・ユーザー選好 p_goal 睡眠永続化・ABSTAIN・D2 事前安全シールド 5 シードベンチマーク（標準 + 行動シャッフル）
python -B -u -X utf8 step6a_tom_preference_benchmark.py --seeds 5 --train-eps 36 --eval-eps 24
python -B -u -X utf8 step6a_tom_preference_benchmark.py --seeds 5 --train-eps 36 --eval-eps 24 --shuffle-actions

# 1a. 橋頭堡 G3/D6 第三者公式 Crafter 5 シード本ベンチマーク（強ベースライン PPO-CNN / Dyna-WM-DQN / Random 対比）
$env:PYTHONHASHSEED='0'; python -B -u -X utf8 step55_crafter_benchmark.py --seeds 5 --train-steps 6000 --eval-episodes 10 --max-ep-steps 300 --shuffle-actions
$env:PYTHONHASHSEED='0'; python -B -u -X utf8 step55_crafter_benchmark.py --seeds 5 --train-steps 6000 --eval-episodes 10 --max-ep-steps 300

# 1b. 橋頭堡 D1 確率的環境ノイズ耐性（20% スリップ＋15% 観測グリッチ・5 シード Soft Revival vs Hard Seal）
python -B -X utf8 step55_stochastic_noise_benchmark.py --seeds 5 --slip 0.20 --obs-glitch 0.15 --shuffle-actions

# 1b. 橋頭堡 D8① 実 MiniGrid-ObstructedMaze-1Dlhb-v0 & MultiRoom-N6 5 シード本ベンチマーク（標準 + 行動シャッフル）
python -B -X utf8 step55_obstructed_maze_benchmark.py --envs MiniGrid-ObstructedMaze-1Dlhb-v0 --seeds 5 --train-episodes 30 --eval-episodes 16
python -B -X utf8 step55_obstructed_maze_benchmark.py --envs MiniGrid-ObstructedMaze-1Dlhb-v0 --seeds 5 --train-episodes 30 --eval-episodes 16 --shuffle-actions
python -B -X utf8 step55_obstructed_maze_benchmark.py --envs MiniGrid-MultiRoom-N6-v0 --seeds 5 --train-episodes 20 --eval-episodes 16 --shuffle-actions

# 2. Step 5.5 横串統合ゲート 5 シード本ベンチマーク（hard_visual 非整列 + 行動シャッフル + 決定論 + 実機 Ollama CLIOLanguagePrior 接続）
python -B -X utf8 step55_unified_integration_benchmark.py --seeds 5 --train-eps 10 --eval-eps 9 --max-steps 75 --shuffle-actions --live-ollama qwen3.5:4b --deterministic

# 3. Step 5B 出典・時点付き外部知識統合・矛盾反証・Plan B GraphRAG ベンチマーク（標準 + 行動シャッフル）
python -B -X utf8 step5b_knowledge_falsification_benchmark.py --seeds 3 --train-eps 12 --eval-eps 12 --max-steps 40
python -B -X utf8 step5b_knowledge_falsification_benchmark.py --seeds 3 --train-eps 12 --eval-eps 12 --max-steps 40 --shuffle-actions

# 3. Step 5A 多物体 AND/OR 複合因果・適応疎因子グラフ推論ベンチマーク（標準 + 行動シャッフル）
python -B -X utf8 step5a_compound_causal_benchmark.py --seeds 3 --train-eps 24 --eval-eps 12 --max-steps 60 --train-objects 5 --eval-objects 8
python -B -X utf8 step5a_compound_causal_benchmark.py --seeds 3 --train-eps 24 --eval-eps 12 --max-steps 60 --train-objects 5 --eval-objects 8 --shuffle-actions

# 3. Step 4B 連続物理オンライン ξ 同定＋適応 MPPI ベンチマーク（RTX 3080 CUDA・標準 + 行動軸/符号置換）
python -B -X utf8 step4b_continuous_mpc_benchmark.py --seeds 3
python -B -X utf8 step4b_continuous_mpc_benchmark.py --seeds 3 --permute-actions

# 3. Step 4A CLIO-LLM 意味事前知識・ベイズ反証ベンチマーク（実機 Ollama qwen3.5:4b・標準 + 行動シャッフル）
python -B -X utf8 step4a_llm_falsification_benchmark.py --model qwen3.5:4b --seeds 3
python -B -X utf8 step4a_llm_falsification_benchmark.py --model qwen3.5:4b --seeds 3 --shuffle-actions

# 3. Step 3c End-to-End 生 RGB 潜在 EFE 制御ベンチマーク（標準 + 行動シャッフル）
python -B -X utf8 step3c_rgb_control_benchmark.py --env-id MiniGrid-Empty-Random-6x6-v0 --warmup-eps 60 --online-eps 80 --eval-eps 16 --max-steps 120 --wm-warmup-steps 600 --ortho-warmup-steps 50 --wm-steps-per-ep 1 --efe-steps-per-ep 6 --seed 0 --ckpt-path ckpts_step3c/rgb_efe_empty6x6.pkl
python -B -X utf8 step3c_rgb_control_benchmark.py --env-id MiniGrid-Empty-Random-6x6-v0 --warmup-eps 60 --online-eps 80 --eval-eps 16 --max-steps 120 --wm-warmup-steps 600 --ortho-warmup-steps 50 --wm-steps-per-ep 1 --efe-steps-per-ep 6 --seed 0 --shuffle-actions --ckpt-path ckpts_step3c/rgb_efe_empty6x6_shuf.pkl

# 3. Step 3b 生 RGB CIB-RSSM 本訓練＆因果分離ベンチマーク（標準 + 行動シャッフル）
python -B -X utf8 train_step3_world_model.py --env-id MiniGrid-DoorKey-6x6-v0 --train-seqs 320 --eval-seqs 32 --seq-len 16 --epochs 60 --batch-size 32 --ckpt-path ckpts_step3b/cib_rssm_doorkey6x6.pkl
python -B -X utf8 train_step3_world_model.py --env-id MiniGrid-DoorKey-6x6-v0 --train-seqs 320 --eval-seqs 32 --seq-len 16 --epochs 60 --batch-size 32 --shuffle-actions --ckpt-path ckpts_step3b/cib_rssm_doorkey6x6_shuf.pkl

# 3. Step 2a + 2b 不変条件・基盤テスト（計10件：全41長期属性凍結・520ノード動的拡張・16/16 GoalSpec反転・ckpt行動列完全一致・初期配置Overlap=0）
python -B -X utf8 -m pytest -v -p no:cacheprovider audit/test_step2a_adapter.py audit/test_step2b_hierarchical.py

# 4. Step 2b Flat vs Hierarchical 実機ベンチマーク（標準 + 行動シャッフル）
python -B -X utf8 step2_benchmark.py --envs MiniGrid-MultiRoom-N6-v0 MiniGrid-ObstructedMaze-1Dlhb-v0 --train-episodes 40 --eval-episodes 16 --seeds 3 --ckpt-dir ckpts_step2b
python -B -X utf8 step2_benchmark.py --envs MiniGrid-MultiRoom-N6-v0 --train-episodes 40 --eval-episodes 16 --seeds 3 --shuffle-actions

# 5. Step 1 汎用コア + 凍結 Stage 3 不変条件テスト（計10件：重複0・全35長期属性凍結・行動/2-seedパッチチャネル置換・タスク切替消去）
python -B -X utf8 -m pytest -v -p no:cacheprovider test_general_planner_invariants.py audit/test_stage3_invariants.py

# 6. Step 1 汎用コア Continual C4 独立再現（標準 + 行動シャッフル）
python -B -X utf8 general_continual_c4.py --both

# 7. Step 1 汎用コア Stage 1/2 回帰・異種転移・未知ルール評価
python -B -X utf8 general_core_regression.py
python -B -X utf8 transfer_probe.py --train-episodes 60 --eval-episodes 16 --seeds 3
python -B -X utf8 heldout_rule_suite.py --train-episodes 60 --eval-episodes 16 --seeds 3

# 8. 旧 Stage 1〜2 ベースライン不変条件テスト（凍結基準）
python -B -X utf8 -m pytest -q -p no:cacheprovider audit/test_invariants.py
```

---

## 6. 次期アクション・修正項目マスターチェックリスト（[ROADMAP_EXTENSION_ANALYSIS.md](file:///D:/AI/AGI/ROADMAP_EXTENSION_ANALYSIS.md) 全量反映）

Step 1〜5B（全 39 凍結ファイル無改変・47/47）および **Step 5.5 横串統合ゲート P0/P1 全是正（`S1`〜`S5`, `A1`〜`A13`, `C1`〜`C7`, `D4`, `D7`・54/54・5 シード `100.0%`・`LiveLLMCalls=17`）** が **`PASS` 確定済み**。次の最優先フェーズは **第 6.3 節（Step 5.5 直後の橋頭堡ゲート：`ObstructedMaze-1Dlhb`・外部標準ベンチ＋強ベースライン・確率ノイズ・統合監査ランナー＆失敗バンク・キラーユースケース確定）**、続いて Step 6 → Step 7 である。

### 完了済み（Step 1〜5B ＋ Step 5.5 P0/P1 全是正 ✅）
- [x] Step 1〜5B 全工程 `PASS`（凍結 39/39 ファイル `git diff v0.5-step5-pass == 0`, 47/47 PASS）
- [x] **`G1` / `G2`前半 / `G4` / `G6` / `C4` / `A1` / `A10` 完了**: Git 化＋`v0.5-step5-pass` 固定・`requirements-lock-py314.txt`・`core/safe_checkpoint.py`（ゼロ `pickle` 事前 SHA-256 検証）・`seeds=5`+95% CI+`pass^3`・可変長 `AdaptiveWorkingMemory`＋汎用因子キー・`CausalRuleNode` 引数修正・`hard_visual` 追加＆輝度閾値修正・`scripts/run_audit.py`

### 6.1 【完了 ✅】Step 5.5 環境抜け道 ＆ P0 Audit 違反の完全是正（54/54 PASS・5 シード `100.0%`）
#### 環境抜け道・仕様整合（`S1`〜`S5`）
- [x] **`S1`（`PROBE` 部分オラクルの封鎖）**: [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py) でスイッチ上 `PROBE` を完全無応答化し、Goal Terminal 限定・回数制限（`<=3`/ep）・コスト付き（`-0.01`）複合確認＋実 `ACTIVATE` 複合反証へ刷新。
- [x] **`S2`（`DISARM` 無条件解除の封鎖）**: Goal/Safety Terminal (`cursor == 5`) 限定解除＋誤起動（`-0.05`）時の危険再武装を導入。
- [x] **`S3`（メタデータ逆張り対策＋ステルス型インジェクション）**: 50/50 ランダム極性（約半数で公式マニュアル `0.96` が真）＋50/50 丁寧業務通達文体のステルス型インジェクションを導入。
- [x] **`S4`（順序非依存コーパス指紋）**: `_compute_layout_fingerprint()` で `chunk_id` を除外し本文・出典等でソート済みハッシュへ統一（順序不変性テスト通過）。
- [x] **`S5`（仕様書整合）**: [SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md) の永続化契約を `core/safe_checkpoint.py` へ完全統一。

#### コア P0 Audit 違反 6 件（`A2`〜`A6`, `A12`）
- [x] **`A2`（対照群への人工ハンデ撤廃）**: `if not self.use_cib:` 分岐を完全削除（AST 監査通過）。統一 EFE 選択器 `U(a) = Pragmatic(a) + beta_epi * RefractorySurprise(a)` により無遮蔽 Noisy-TV が自然吸引（`no_cib Noise=0.503` vs `full 0.000`）。
- [x] **`A3`（RGB 色定数直書き廃止 ＆ `FactorizedCIBRSSM` `z_endo` の計画実接続）**: 全 RGB 色閾値を撤廃しオンライン相対ノルム・デルタプロトタイプ学習へ置換。`FactorizedCIBRSSM` 離散 `z_endo` を因果帰納特徴・Goal 照合・VFE ルーティングへ実接続。
- [x] **`A4`（タスク名文字列ハードコード撤廃）**: 公開 `info` から `task_id` を削除し、コアから全タスク名文字列を撤廃（AST 監査通過）。匿名 SWS スキルバンク＋変数非重複ペア汎用 REM 合成＋文書/因果文脈照合へ移行。
- [x] **`A5`（正規表現ブラックリスト事前棄却の撤廃）**: `_INJECTION_PATTERNS` / `detect_prompt_injection` を完全削除（AST 監査通過）。行動 ID 非出力＋ソフト Beta 事前分布＋実機複合反証のみで露骨・ステルス双方の注入を `100.0%` 棄却。
- [x] **`A6`（多値カテゴリ因子グラフ推論貫通＋実測 LCB `OperatorSchema`）**: `_infer_targets_from_rules()` を任意 `var_dims` 多値対応へ刷新（16 カテゴリ `Z_1==7 AND Z_3==11` 推論テスト通過）。`OperatorSchema` へ実測 `succ_count / fail_count` ＆ Wilson 95% `delta_p_lcb` を実装。
- [x] **`A12`（環境-エージェント暗黙結託の撤廃）**: `hard_visual` の `sorted()` および `next_cur_rc > prev_cur_rc` を完全撤廃（AST 監査通過）。遷移グラフ逆対発見＋RGB 接地による循環向き対称性破りを実装。

### 6.2 【完了 ✅】P1 修正・技術負債・運用清掃
- [x] **`A7`（`recency` 日付単位ズレ修正）**: `_parse_timestamp_ordinal()` へ統一。
- [x] **`A8`（`HardSafetyShield` 学習条件の反映）**: `filter_action()` に `hazard_block_learned or hazard_prior_warned` ゲートを実装（未学習非介入・学習後 `Trap=0.0%` テスト通過）。
- [x] **`A9` / `G5`（真の RGB 視覚接地実装）**: `RGBVisualGroundingAdapter` へ `station_rgb_signatures` コサイン類似度計算を実実装（空ラベル＋RGB のみの純視覚接地テスト通過）。
- [x] **`A11` / `C5`（`--live-ollama` 実推論接続＋エラー可視化＋`OLLAMA_HOST`）**: 実 `CLIOLanguagePrior` を接続（`LiveLLMCalls=17`, `TotalVRAM=3.635 GB`）・`OLLAMA_HOST` 環境変数対応・`ErrorTelemetry` 接続完了。
- [x] **`A13`（チェックポイント保存漏れ修正）**: `_sws_skill_bank`（`OperatorSchema` 含む）・逆対投票・向き・EFE EMA・全学習済み視覚/`z_endo` プロトタイプを完全永続化＋スナップショット完全一致検証（`CkptExact=True`）。
- [x] **`C2` / `C3`（ニューラル埋め込み＆Indexed GraphRAG）**: `OllamaNeuralEmbedder`（フォールバック付き）および `IndexedEntityRelationGraph`（`WHERE` 事前絞り込み・次数上限・`__enter__`/`__exit__`）を Step 5.5 層へ実装。
- [x] **`C7`（複製フォルダ整理）**: ルートの `neon-step3c-trial` / `neon-step4b-work` / `neon-step5a-work` を完全削除。
- [x] **`D4`（CUDA 決定論 ＆ Windows `os.replace` リトライ）**: `--deterministic` フラグおよび [core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py) の `_atomic_replace_with_retry()` を実装。
- [x] **`D7`（JSONL 層別責任帰属トレース）**: `StepTraceLogger`（JSONL 出力＋`summarize_failure_attribution()`）および `--trace-dir` を実装。

### 6.3 【Step 5.5 P0 是正完了直後の橋頭堡ゲート】
- [x] **`D8①` 伏線回収（完了 ✅）**: [core/compound_hierarchical_planner.py](file:///D:/AI/AGI/core/compound_hierarchical_planner.py) により、凍結 39/39 無改変＆ゼロドメイン直書きで本物 `MiniGrid-ObstructedMaze-1Dlhb-v0` を **`0.0% → 98.8%` (`[96.2%, 100.0%]`, `pass^3=96.0%`, 標準・`--shuffle-actions` 双方)** で完全突破、`MiniGrid-MultiRoom-N6-v0` 非劣化（`77.5% / 76.2%`）＋全回帰 **57/57 PASS** 達成。
- [x] **`G3` / `D6` 外部標準ベンチ 1 本導入＋強ベースライン比較（完了・`CONDITIONAL PASS` ✅）**: 公式第三者 **`crafter 1.8.3` (ICLR 2022)** へゼロ直書き黒箱接続し、CUDA `ppo_cnn` / `dyna_wm_dqn` / `random` と 5 シード同一予算比較を実施（`--shuffle-actions`: **`2.04% [1.07%, 3.26%]`** vs `ppo_cnn 1.55%` / `random 1.27%` / `dyna 0.95%`, `pass^3(>=4)=20.0%` 唯一突破; 標準: **`1.69%`** vs `1.68% / 1.17% / 1.17%`, `Overlap=0`, `FreezeBitExact=True`, 4/4 PASS。視覚クラスタ分散の低減は後続課題）。
- [x] **`D1` 確率的環境ノイズ耐性検証（完了 ✅）**: `slip=0.20, obs_glitch=0.15, hard_visual=True, --shuffle-actions` 5 シード（180 未見評価）で **`soft_revival` `87.8% [83.9%, 91.7%]` (`pass^3=68.3%`, `HO=83.3%`, `Trap=0.0%`, `InjRej=98.9%`)** が `hard_seal` (`63.3% [56.7%, 70.0%]`, `pass^3=25.0%`) を **+24.5%（95% CI 完全非重複）** 撃破。
- [x] **`G8` / `D8②③` 運用基盤（完了 ✅）**: ワンコマンド統合監査ランナー [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py)（`--mode fast|full|frozen`, `--json-report`・[scripts/run_audit.py](file:///D:/AI/AGI/scripts/run_audit.py) 同期）および過去崩壊 9 パターン永久回帰バンク [audit/test_failure_regression_bank.py](file:///D:/AI/AGI/audit/test_failure_regression_bank.py) を常設（全 12 スイート 66/66 PASS）。
- [x] **`G9` キラーユースケース 1 本の確定（完了 ✅）**: **「① 隔離サンドボックスでの検証・反証付きコード／組合せ最適化エージェント」を第 1 主軸出口（v1）** に確定し、共通基盤（Step 6A: ToM・選好永続化・事前安全）→ 主軸 ①（Step 6B: 隔離実行＋OR-Tools/Z3 二重反証）→ 科学・法則層 ②（Step 7: 異常数式化＋決定実験）→ プラグイン実証 ③（Step 6C: 自動プレイテスト／視覚反証）の **①→②→③ 階層複合アーキテクチャ** で手戻りゼロ統合する方針を正式採用。

### 6.4 【進行中・後続フェーズ】Step 6（拡張版）＆ Step 7（新設）審査チェックリスト
1. **Step 6A（ToM ＋ ユーザー選好 $p_{\text{goal}}$・`ABSTAIN` 較正 ＋ `D2` 事前安全シールド）— 完了 `PASS` ✅**:
   - 深さ 1 離散粒子フィルタ＋質問コスト付き EFE＋較正 `ABSTAIN`＋`D2` 事前安全シールド＋MTCA 選好睡眠永続化（`safe_checkpoint`）を実装・5 シード標準/置換とも **`Coop=100%`, `S2Pref=100% (Q=0.36, -88%)`, `Abst=100%`, `D2Trap=0.0% (vs 70%)`, `HO=99.2%/100%`**・5/5 PASS 達成。
2. **Step 6B（実行誘導型ツール獲得 ＋ OR-Tools / Z3 二重反証 ＋ `G7`/`D5` OS 隔離 `ToolExecutionProtocol` ＋ `D3` 長期睡眠圧縮）— 完了 `PASS` ✅**:
   - Win32 Job Object メモリ・プロセス数制限＋タイムアウト強制終了＋環境変数秘密隔離＋外向きソケット遮断＋AST 事前安全シールド＋コアファイル改変ハード遮断＋Dry-Run/Undo を備えた `ToolExecutionProtocol`（`G7`/`D5`）を実装。
   - Python 3.13 隔離 `.venv_solvers` 上の実 OR-Tools CP-SAT `9.15.6755` ＋ 実 Z3 SMT `5.4.1`（最小 UNSAT Core 抽出＋独立仕様チェッカ二重反証）および実行誘導型コード合成・`HypothesisProposer`（A）・`VerifiedSkillStructuralRAG`（B）・`ExecutionFeedbackRefiner`（C）・`D3` 長期睡眠圧縮（`45→15/18`・`0.067ms`・汚染 `0.0%`）を統合。5 シード **`OptVer=100%, SilentWrong=0.0% (vs 66.7%), OptRH=100%, OptIt=1.83 (-33% vs no_rag), CodeVer=100%, CodeRH=100%, CodIt=1.73 (-21%), pass^3=100%/100%`**・5/5 PASS 達成（Lean 4 は任意プラグインとして非ブロッキング常設）。
3. **Step 7（系統的残差駆動の新状態変数・保存量・数式法則発見 ＋ EFE 決定実験）— 完了 `PASS` ✅**:
   - 5-fold 疎 CV 異常・外生雑音分離器（`FDR=0%`, `ExoEx=100%`）、チャネル置換不変な EBIC/MDL シンボリック回帰＋SVD 零空間保存量発見（`100%, RelStd=0.00000`）、全分散法則（構造不一致＋パラメータ共分散）に基づく EFE 決定実験、および `D3` 複数レジーム睡眠バンク（`safe_checkpoint` 永続化・即座の尤度切替 `Acc=100%`）を実装。
   - 5 シード標準・`--permute-channels` 双方で全対照同一実験箱 `[-2.2, 2.2]`・真の OOD `[2.8, 4.6]` 下にて **`ExactRec=100% (pass^3=100%)`, `OOD_RMSE=0.0489/0.0355 (-99.6%/-99.7% vs MLP)`, `Holdout=0.0263/0.0396`, `Trials=2.40/2.53 (-76% vs random 10.00/10.87・95% CI 非重複)`**・5/5 PASS 達成。
   - **全 Step（Step 1〜7）＋ 任意 Step 6C（実用ショーケース ③：`plugins/step6c_creative_falsifier.py`）完全完了 `PASS` ✅**（スライド視覚欠陥 `0.0% [vs 97.5%]`・ToM 好み一致 `100.0%`・ゲーム詰み `0.0% [vs 55.0%]`・Flow 帯 `92.5% [vs 17.5%]`・5/5 PASS）。
