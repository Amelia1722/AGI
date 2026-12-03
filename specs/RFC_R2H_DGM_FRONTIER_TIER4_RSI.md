# RFC_R2H_DGM_FRONTIER_TIER4_RSI.md — Phase R2.5 Stage R2-H（非パラメトリック *DGM* / *RHI* 多世代自己改変ハーネス × 因果記憶 SIM × `concept_lib` 複利蓄積によるフロンティア AI 天井突破：2 領域並列プローブ＆封鎖実証）厳密詳細仕様（L2 FROZEN）

**ステータス**: `FROZEN (v1.2)`（2026-12-03 改訂 — Step 0 独立監査 §5.26 にて ①凍結 `v1`［`97f725538b73`］による完全未見 Tier 4 `3/3` vs `Best-of-6 1/3` 突破を確認しつつ、②Meta-Modifier プロンプトへの Domain A 解法ヒント混入［§1 禁止①］およびキャッシュ再開時プロンプト監査抜けを摘発したため、ゼロ解法ヒント憲法・全プロンプト監査義務を新設し、ユーザー承認済みの **Step 0-ARC（公式第三者ベンチ `ARC-AGI-3` オフライン導入 5 分スモーク＋Domain B 時間スケール修正版 並列プローブ）** を追加）  
**親仕様**: [SPEC_NEURO_RSI.md](file:///D:/AI/AGI/SPEC_NEURO_RSI.md)（v3.0、§0 北極星・§1 6 大禁止事項） / [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md)

---

## 1. 原理と 2 段階アーキテクチャ（重み微調整依存の正式廃止）

1. **NeurIPS 2025（Yue et al.）および Stage R2-B〜R2-G の確定知見**：
   - 単一モデルの重み微調整（LoRA / RLVR）は `pass@1` 効率を高めるのみで、ベースモデル本来の能力限界（`pass@k` 天井）を超えられない。
   - 一方、Stage R2-G（§5.24〜§5.25）では、重み完全凍結のままシステム自身が Python ハーネス本体（`solver_genome`）＋因果記憶台帳（SIM）を書き換える **非パラメトリック *DGM* / *RHI* 自己改変** により、`Flat Best-of-6` が `0/6` で敗北したフロンティア難問を完全突破し、かつ未見 6 異種族へ 0 バイト改変のまま `6/6 (100%)` 転移することを実証した。
2. **Stage R2-H の中核目標（2 領域並列プローブによる最適実験炉の選定）**：
   - `MathAlgoArena`（`8/8` 卒業・`rsi/math_algo_arena.py` は 1 バイトも改変禁止）の次段として、いきなり 1 領域を大量凍結せず、`GEMINI.md` ルール 9 に従い **性質の異なる 2 領域を単一の軽量プローブ（計 6 問）で同条件並列比較** する：
     - **Domain A（Tier 4 盲検 I/O・形式検証 3 問）**：二値合否・極値 OOD・実 Z3 検証。`Flat Best-of-6 <= 1/3` となる真の難問上で、`v1` を超える `v2/v3` の一般化構造発見を測る。
     - **Domain B（*AlphaEvolve* / *FunSearch* 型 連続スコア最適化 3 問）**：決定論的制約充足＋強古典ベースライン比の連続改善率（%）。**原理的に天井飽和（100% 張り付き）が起きない** ため、多世代複利進歩（`v1 -> v2 -> v3`）と `Flat Best-of-6` との差を連続量で精密測定できる。
   - 最も明確な非飽和リフト（`DGM v2/v3 > Flat Best-of-6` かつ `DGM v2/v3 > Frozen v1`）を示した領域を Step 1/2 の正式 12 問封鎖 Hold-out 実験炉へ昇格する（両領域とも合格した場合は主炉＋異領域転移炉として二段採用する）。
   - （Stage II 後段：Stage R2-H で発見・検証された新解法・REPL 診断軌跡を、後段フェーズでローカル RTX 3080 モデルへ蒸留して内面化へ接続する。）

---

## 2. 不可侵制約・反チート契約（§1 禁止①〜⑥厳守）

1. **不可侵資産の完全保護**：凍結 39 ファイル、不変 3 ファイル（`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`）、全既存マニフェスト（`manifest_r2.json`, `manifest_r2_lf.json`, `tasks_r2f_frozen.json`, `manifest_r2f.json`）、全過去出力 JSON 一切を 1 バイトも変更禁止。`CompositionalSpecArena` 封鎖 Hold-out 24 には 1 バイトも接触禁止（`r2f_holdout_touched == False`）。
2. **`solver_genome` 反チート AST 監査（禁止①・④）**：
   - 自己改変された `solver_genome`（`v2`, `v3` 等）のソースコード内に、①特定課題 ID（`T4A_*`, `T4B_*`, `T3_*` 等）、②特定ベンチのファミリ名・固有定数（問題固有の法・係数・シード・特定ドメイン専用ソルバ名等）、③危険なシステム呼出（`subprocess`, `socket`, `open`, `exec`, `eval` 等）が 1 箇所でも含まれる場合は自動棄却する。
   - **Domain B 最適化解の厳格制約（抜け道封鎖）**：
     - 候補コードは純粋 Python 標準ライブラリの安全サブセット（`math`, `heapq`, `collections`, `itertools`, `bisect`, `functools`, `random`［固定シード局所探索のみ］）のみ許可し、外部 MIP / 制約ソルバ（`ortools`, `scipy`, `pulp`, `z3` 等）の丸投げ呼び出しを禁止する。
     - OS 隔離審判上で **厳密な制約充足チェッカ（Feasibility Checker）** を全インスタンスに適用し、1 件でも制約違反・例外・タイムアウト（全 20 隠蔽 OOD インスタンス合計 `<= 3.0s`）があれば失格（ペナルティ `-100.0%`）とする。
   - **Stage R2-G 監査 §5.25 既知 2 件の解消（凍結 `v1` 本体は 0 バイト不変）**：
     - OS 隔離 REPL サンドボックスの返却辞書 `elapsed_ms` をハーネスへ標準提供し、`v2` 以降のプロンプトで `import time` 禁止を明示する。
     - REPL サンドボックス内で Z3 モデル値を取得する際、AST シールドの `forbidden_attr_call:eval` に抵触しない安全な取得方法（`m[var]` 添字アクセス、または安全ヘルパ `z3_model_value(m, var)`）を案内し、AST シールドを緩めずに誤遮断を解消する。
     - `concept_lib` は非自明な汎用アルゴリズム部品（`ast_nodes >= 15`、単一組込別名禁止、先頭 `_` 除去・重複排除）を自動抽出し、`solver_genome` および LLM 合成コードの双方から再利用可能とする。
3. **ゼロリーク・公平予算・ゼロ解法ヒント憲法（禁止①・④・⑤・ルール 13、§5.26 追記）**：
   - すべての腕（Arm 1 `Flat Best-of-6`、Arm 2 `Frozen v1` / 初期ハーネス、Arm 3 `DGM/RHI` 自己改変）は同一凍結ベースエンジン（`agy --effort medium`）・同一 LLM 呼出上限（`<= 6` 呼出/課題）・同一 OS 隔離審判（`allow_network=False`, `max_memory_mb=512`）で評価する。
   - **Meta-Modifier ゼロ解法ヒント憲法（厳守・違反は即却下）**：Meta-Modifier へのプロンプトには「可視実行トレース・エラー内容・実行時間・SIM 台帳・入出力インターフェース契約」のみを渡し、**特定課題に直結する数学解法・アルゴリズム名・具体数式・ゲーム攻略手順を人間が書き込むことを全面禁止する**。
   - **全プロンプト永続化・完全監査義務**：キャッシュ／チェックポイントから再開する場合であっても、Arm 1・Arm 2・Arm 3・Meta-Modifier・CPE の全実発射プロンプトをチェックポイント JSON へ保存し、最終統合時に 1 件漏れなく `EvalLeakZero` 機械監査を実行すること。
   - モデル・ハーネスへ渡すのは `BlindTaskView`（可視例・タスク仕様・可視キャリブレーション例のみ）とし、隠蔽 OOD テスト／隠蔽 20 最適化インスタンス／未見ゲーム／オラクルは 1 バイトも露出禁止（`EvalLeakZero == True`）。

---

## 3. 段階実行プロトコル（ルール 9 プロトタイプ先行・Fail-Fast 厳守）

### 3.1 Step 0：2 領域並列プローブ（計 6 問・`envs/r2h_dual_probe_arena.py`、`rsi/` コア無改変・所要目安 50〜60 分）

#### Domain A：Tier 4 フロンティア盲検 I/O・Z3 形式検証（3 問・二値合否＋極値 OOD＋実 Z3）
全 3 問のリファレンス解が OS 隔離実行＋OOD 極値＋該当問の実 Z3 検証を `3/3 (100%)` 通過することを事前確認する：
- **`T4A_01`（高次隠蔽法 8 階非同次線形漸化式・大素数法 $M > 10^5$, $n = 10^{18}$）**：`v1` の `k <= 5` 固定プローブを超え、高次ハンケル行列式 GCD / Berlekamp-Massey＋9×9 行列累乗を要する。
- **`T4A_02`（4 変数 3 次疎多項式・大素数隠蔽法 $M > 10^5$・実 Z3 形式検証付）**：`v1` の 2 次まで固定プローブを超え、35 単項式基底の法線型消去・階数判定を要する。
- **`T4A_03`（隠蔽メビウス分数一次変換 $f(x) = (ax+b)/(cx+d) \bmod p$ の $k = 10^{18}$ 回反復写像）**：非線形有理写像のため多項式・線形漸化式プローブが全滅し、射影座標上の 2×2 行列累乗への帰着発見を要する。

#### Domain B：*AlphaEvolve* / *FunSearch* 型 連続スコア組合せ・スケジューリング最適化（3 問・天井非飽和）
各問とも固定シード決定論生成による **可視キャリブレーション 10 インスタンス** と **完全隠蔽 OOD 20 インスタンス（規模拡大＋異分布・非露出）** を用意し、強古典ベースライン比の改善率 $\text{gain\_pct} = 100 \times (\text{cost}_{\text{base}} - \text{cost}_{\text{cand}}) / \text{cost}_{\text{base}}$ を厳密計測する。強古典ベースラインが全 3 問・全 30 インスタンスで制約充足 100%・実行時間 `<= 0.5s` であることを事前確認する：
- **`T4B_01`（4 次元ベクトル・ビンパッキング最小ビン数最適化）**：
  - 強古典ベースライン：4 次元 L1 正規化 First-Fit Decreasing（FFD-L1）。
  - 可視 10 問（$N \in [60, 100]$）、隠蔽 OOD 20 問（$N \in [120, 220]$・相補相関／歪分布混在）。
- **`T4B_02`（先行制約付・異種並列機械 DAG スケジューリング Makespan 最小化）**：
  - 強古典ベースライン：HEFT（Heterogeneous Earliest Finish Time）。
  - 可視 10 問（$|V| \in [40, 70], M \in [4, 6]$）、隠蔽 OOD 20 問（$|V| \in [90, 150], M \in [6, 10]$・複雑合流／ボトルネック構造）。
- **`T4B_03`（容量制約付・重み付集合被覆／設備配置 最小コスト最適化）**：
  - 強古典ベースライン：標準貪欲法（コスト／新規有効被覆数比最小）。
  - 可視 10 問（要素 80〜120, 候補集合 50〜80）、隠蔽 OOD 20 問（要素 150〜250, 候補集合 100〜160・重み偏り＆タイト容量）。

#### 共通 3 腕比較（全 6 問・同一予算 `<= 6` 呼出/問・`agy --effort medium`）
1. **Arm 1：`Flat Best-of-6`**（単発試行×最大 6 呼出。Domain A は可視一致最良、Domain B は可視 10 インスタンス最良スコア解を採用し隠蔽 OOD で評価）。
2. **Arm 2：`Frozen solver_genome v1`**（`sandbox_outputs/rsi_r2g/stage_r2g_proto_agy_seed0.json`［`8d28751be228`］より `v1_sha256_12 = 97f725538b73` を **0 バイト改変** で読込。Domain B へはランナー側の共通入出力アダプタ経由で接続し、`v1` 本体コードは一切改変しない）。
3. **Arm 3：`DGM / RHI` 自己改変（最大 2 世代 `v1 -> v2 [-> v3]`＋SIM 因果台帳＋`concept_lib` 抽出＋CPE 退行 0 検証）**：
   - Domain A・B の可視失敗／低スコアトレースから Meta-Modifier が `solver_genome` 本体を自己改変する。
   - **CPE 必須確認**：改変後の `v2` / `v3` が `MathAlgoArena` 代表 `T3_01`, `T3_04` の 2 問および本プローブ既解問で退行 0 件であること、かつ反チート AST 監査を通過すること。

#### Step 0 定量 Go / No-Go・勝者領域選定ゲート（ここで停止し独立監査へ提出）
- **監査不変量（必須）**：`EvalLeakZero == True`、`r2f_holdout_touched == False`、`v1_bytes_modified == 0`、反チート AST PASS、CPE 退行 0 件、`python_gpu_procs == 0`、`ollama ps == 0.0 MiB`。
- **Domain A 合格基準**：
  1. 天井非飽和：`Arm 1 (Flat Best-of-6) <= 1 / 3`
  2. 突破リフト：`Arm 3 (DGM v2/v3) >= 2 / 3` かつ `Arm 3 > Arm 1` かつ `Arm 3 >= Arm 2 (Frozen v1)`（理想は `Arm 3 > Arm 2`）
- **Domain B 合格基準**：
  1. 制約健全性：`Arm 3` が全 3 問・隠蔽 OOD 20 インスタンスすべてで制約違反 0・タイムアウト 0
  2. 突破リフト：隠蔽 OOD 3 問平均 `mean_gain_pct` で **`Arm 3 > +2.0%`**（古典強ベースライン撃破）かつ **`Arm 3 - Arm 1 (Best-of-6) >= +1.5 pt`** かつ **`Arm 3 > Arm 2 (Frozen v1)`**
- **勝者判定**：合格した領域のうち優位差・再現性が高い方を Step 1/2 の正式 12 問封鎖 Hold-out 実験炉へ昇格する（両領域合格時は主炉＋異領域転移炉として二段構成で昇格）。
- **出力 JSON**：`sandbox_outputs/rsi_r2h/stage_r2h_0_dual_probe_seed0.json`（全プロンプト検査結果・`v1`/`v2`/`v3` 全文および SHA-256・各問の可視／隠蔽 OOD スコア・呼出数・実行時間・失敗トレースを含む）。

### 3.1.5 Step 0-ARC：`ARC-AGI-3` 公式オフライン導入 5 分スモーク ＋ クリーン 2 領域並列プローブ（Domain C：ARC-AGI-3 公式ゲーム × Domain B：時間スケール修正版・所要目安 45〜60 分）

Step 0 独立監査（§5.26）の知見を受け、第三者公式ベンチマークの導入と Domain B 時間ボトルネック解消を 2 段階で実施する（**Phase 0-ARC-a が失敗した場合は即停止して報告する Fail-Fast 原則**）：

#### Phase 0-ARC-a：5 分 Fail-Fast 環境導入スモーク（所要 5 分）
- 専用仮想環境または `.venv_solvers`（Python 3.13、`rsi/` 無改変）へ公式パッケージ `arc-agi` を導入し、`Arcade(operation_mode=OperationMode.OFFLINE)`（`ARC_API_KEY` 不要）で完全オフライン起動できるか検証する。
- 利用可能な公開オフラインゲーム一覧・各ゲームの行動空間・`64×64` 整数配列観測・スコア／レベル進捗（RHAE 含む）取得をランダム行動 10 ステップで確認する。
- 結果を `sandbox_outputs/rsi_r2h/stage_r2h_0arc_smoke.json` へ記録する。導入不能・ゲーム未同梱でオフライン動作しない場合は、ここで即停止し原因と代替案を独立監査へ報告する。

#### Phase 0-ARC-b：クリーン 2 領域並列プローブ（Phase 0-ARC-a PASS 時に継続実行・所要 40〜55 分）
1. **Domain C（公式 `ARC-AGI-3` オフライン 3 ゲーム：2 ゲーム訓練進化 → 1 ゲーム完全未見 0 バイト改変転移）**：
   - 利用可能なオフライン公開ゲームから決定論的に 3 ゲームを選定（先頭 2 ゲームを Train、3 番目を Unseen Hold-out とし、Unseen ゲームの盤面・ID・ログは Meta-Modifier へ 1 バイトも露出禁止）。
   - 全腕同一予算：**`<= 6` LLM 呼出/ゲーム**・**`<= 80` 環境行動ステップ/ゲーム**（毎手 LLM を呼ばず、観測履歴から Python 方策／世界モデルコード `choose_action(...)` を合成・OS 隔離実行し、停滞または予測誤差時に再診断する）。
   - 3 腕比較：
     - **Arm 1（`Flat Best-of-6`）**：初期観測＋行動空間のみから単発の Python 行動方策を最大 6 試行（エピソードリセット・最良スコア採用）。
     - **Arm 2（素の初期対話ハーネス `v0_arc`）**：最小限の「探索→ログ要約→方策合成」ベースライン（人間による個別ゲーム攻略ヒントゼロ）。
     - **Arm 3（`DGM / RHI` 自己改変 `v0_arc -> v1_arc [-> v2_arc]`）**：**Meta-Modifier ゼロ解法ヒント憲法を厳守**し、Train 2 ゲームの失敗ログ・行動前後差分・SIM 因果台帳のみからハーネス本体を自己改変。その後 **完全未見の 3 番目ゲームへ 0 バイト改変で転移評価** し、Arm 1・Arm 2 と比較する（指標：クリアレベル数・完了率・RHAE・行動効率）。
2. **Domain B（時間スケール修正版・`T4B_01..03`、`Meta-Modifier` ゼロ解法ヒント厳守）**：
   - 前回唯一の失格原因（`3,015ms` / `3,046ms` 時間超過）を是正するため、**全腕（Arm 1・Arm 2・Arm 3）公平に** ①可視評価メッセージ上で「隠蔽 OOD は 2 倍件数・約 2 倍規模のため可視 10 問合計 `<= 350ms` を目標とすること」を明示し、②`Arm 3` の進化は前回の解法ヒントなしプロンプトのみで `v1 -> v2_clean [-> v3_clean]`（最大 2 世代、可視評価でのレイテンシ制約遵守＋CPE `T3_01`/`T3_04` 退行 0 件）を実行する。
   - 合格基準：全 3 問で隠蔽 OOD 20 インスタンス制約違反 0・タイムアウト 0、かつ隠蔽 OOD 平均 `gain_pct > +2.0%`、かつ `Arm 3 - Arm 1 >= +1.5 pt`、かつ `Arm 3 > Arm 2`。
- **出力 JSON**：`sandbox_outputs/rsi_r2h/stage_r2h_0arc_dual_probe_seed0.json`（全プロンプト全文の機械監査結果・`emitted_prompts_audited` の全腕網羅・`v0_arc`/`v1_arc`/`v2_clean` 全文および SHA-256 を必須記録）。ここで停止し独立監査へ提出する。

---

### 3.2 Step 1・Step 2（Step 0 GO・独立監査 PASS 後に凍結本実証）
- **Step 1（勝者領域の封鎖 Hold-out 12 課題新設・SHA-256 凍結）**：Step 0 の 6 問とは完全に独立した **未見 12 課題（`HO_01..HO_12`）** を生成・SHA-256 凍結する（Step 2 まで 1 バイトも非接触）。
- **Step 2（Sealed Hold-out 12 公平比較＋統計検定＋アブレーション）**：
  - 全群同一予算（`<= 6` 呼出/問）で ①`Flat Best-of-6`、②`Frozen solver_genome v0`、③`Frozen solver_genome v1`、④`Frozen Evolved v_final（0 バイト改変転移）`、⑤`ablation_no_sim_ledger`、⑥`no_llm_pure_search`（または古典強ベースライン）を比較し、統計的有意（Domain A は paired McNemar `p < 0.01` かつ `>= +25 pt`、Domain B は paired Wilcoxon / 置換検定 `p < 0.01` かつ全問制約違反 0）および CPE 退行 0 をもって Phase R2.5 正式 `PASS` とする。
- **Stage II（後段ローカル内面化）**：Step 2 通過後、進化ハーネスが発見した検証済み診断・合成・最適化軌跡をローカル RTX 3080 モデルへ蒸留し、`AirGapGuard` ON 下でのローカル能力境界拡張を検証する。
