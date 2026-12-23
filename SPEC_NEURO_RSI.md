# SPEC_NEURO_RSI.md — NEURO-RSI（真の再帰的自己改善）マスター憲章・厳密設計仕様書

**制定日**: 2026-11-24（JST） / **厳密改訂日**: 2026-12-08（JST, v3.6 — Phase R3-D［§5.44 1 世代自己改変 `v0 -> v1` Hold-out 16 `p = 0.000488` 正式 `PASS`］に続き、**Phase R3-E（即時ラチェット多世代複利自己改善 `v1 -> step1 -> step2 -> v_rsi_r1`・AST-MDL・封鎖 Hold-out 16 Hard 288 ラン＋旧 Hold-out 16 忘却検証 96 ラン）** が **H1–H5 全通過で正式 `PASS`（§5.47：`v_flat_r1` 比 `+42.50 pt` `p = 0.000488`・3 世代完全単調伸長・F2 除外 12 問 `p = 0.00781`・旧 Hold-out 16 正転移 `+3.20 pt` `p = 0.00122`）** したことを反映）  
**作業ディレクトリ**: `D:\AI\AGI`  
**対象領域**: `rsi/`（独立コア）、`audit/test_rsi_*.py`、`rsi_*_benchmark.py`、`data/external_benchmarks/`（SHA-256 凍結外部データ）、`specs/`（R2〜R4 貫通 L1 契約およびフェーズ別 RFC 群）  
**L1 貫通契約・RFC 索引**: [ARCH_R2_TO_R4_L1.md](file:///D:/AI/AGI/specs/ARCH_R2_TO_R4_L1.md) / [RFC_R2_0_EXTERNAL_BASELINE.md](file:///D:/AI/AGI/specs/RFC_R2_0_EXTERNAL_BASELINE.md) / [RFC_R2_1_LOCAL_COEVOLUTION.md](file:///D:/AI/AGI/specs/RFC_R2_1_LOCAL_COEVOLUTION.md) / [RFC_R2_1D_DREAMCODER_STITCH_OE.md](file:///D:/AI/AGI/specs/RFC_R2_1D_DREAMCODER_STITCH_OE.md) / [RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md](file:///D:/AI/AGI/specs/RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md) / [RFC_R2C_SKETCH_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2C_SKETCH_Z3_CEGIS.md) / [RFC_R2D_THINKING_REPL_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2D_THINKING_REPL_Z3_CEGIS.md) / [RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md](file:///D:/AI/AGI/specs/RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md) / [RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md](file:///D:/AI/AGI/specs/RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md) / [RFC_R2H_DGM_FRONTIER_TIER4_RSI.md](file:///D:/AI/AGI/specs/RFC_R2H_DGM_FRONTIER_TIER4_RSI.md) / [RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md](file:///D:/AI/AGI/specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md) / [RFC_R3_0_ARC3_WORLD_MODEL_RSI.md](file:///D:/AI/AGI/specs/RFC_R3_0_ARC3_WORLD_MODEL_RSI.md) / [RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md](file:///D:/AI/AGI/specs/RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md) / [RFC_R2_5_TO_R4_ROADMAP_CONTRACTS.md](file:///D:/AI/AGI/specs/RFC_R2_5_TO_R4_ROADMAP_CONTRACTS.md) / [RFC_M2_HYPER_RSI.md](file:///D:/AI/AGI/specs/RFC_M2_HYPER_RSI.md)  
**過去フェーズ監査履歴**: [AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md) へ分離保管（本文は現在有効な不変憲章と現行仕様のみを記述する）  
**実機環境**: Windows x64 / Python `3.14.5`（`torch 2.11.0+cu128`, `transformers 4.57.6`, `safetensors 0.9.0-rc.1`）+ `.venv_solvers`（Python 3.13, 実 Z3 `5.4.1`, 実 OR-Tools `9.15.6755`）/ NVIDIA GeForce RTX 3080（`10,240 MiB` VRAM, 待機空き約 `7,183 MiB`）  
**不可侵前提**: Step 1〜5B の凍結 39 ファイル（`git diff v0.5-step5-pass == 0`）および `rsi/constitution.py`・`rsi/task_protocol.py`・`rsi/math_algo_arena.py` を変更しない。既存 `app/` は凍結・棚上げとし、`rsi/` から一切依存しない。

---

## 0. 元来の北極星（North-Star Charter）——なぜこれを作るのか

### 0.1 最終目標：「現在の AI の“上”の存在」への本気の挑戦
本プロジェクトの最終目標は、既存巨大 LLM の劣化コピーや便利な業務用ツールを作ることではない。  
**「現在の AI（静的パラメータ・統計的補間・受け身プロンプト応答の LLM パラダイム）の天井を原理レベルで突き破り、技術的特異点レベルの知能進化の種となる『AI の上の存在』を実証すること」** である。

### 0.2 元来の理想像（「超優秀な人間」＋「AI 以上の能力」）との接続
ユーザーが元来思い描いている理想像は以下の通りである：
- **自律的な成長と把握**：人間から指示がない時でも、自らの世界モデルの空白・矛盾・未知の問いを探求し続け、知識や能力を不可逆的に蓄積・深化させ続ける。
- **人間の感性・思いつきへの寄り添いと圧倒的具現化**：人間の自由な発想・価値観・美意識を損なわず忘れず、指示が来たときには蓄積した知見と厳密な検証能力で、既存 AI や人間を明確に凌駕する成果を生み出す。

この理想像に対し、**「検索クローラー」「ユーザー好み 3 択 DB」「アプリ生成テンプレ」のような用途別専用機能を継ぎ足すアプローチは、必然的に他社商用ツールの劣化版に終わる**（過去の `app/` における Steam 10,000 件収集・固定テンプレ生成への偏りがその実例）。

したがって本仕様では、用途を直接ハードコードする道を完全に捨て、**「知能が自分自身の概念表現と思考アルゴリズムを書き換え、複利的に賢くなり続ける単一の汎用認知原理（NEURO-RSI）」** を本丸に据える。元来の理想像（自律探求・人間協働・アプリ開発・相談役）は、この真の自己進化コアが確立された後に、ドメイン非依存の自然な応用層（Phase R4）として合流させる。

### 0.3 現在の AI（巨大 LLM）が原理的に超えられない 4 つの天井
1 枚の RTX 3080 で数兆円・数十万 GPU 規模の巨大資本と正面から戦える唯一の戦場は、事前学習データ量やパラメータ数ではなく、**スケールでは解決しない以下の 4 つの原理的限界** である。

1. **脳の凍結（Static Weights）**：事前学習後に知能構造が固定され、どれだけ経験・失敗しても内部アルゴリズム自体が進歩しない。
2. **統計的補間の限界（非発明性）**：既存コーパスの再構成は超人級だが、事前データにない**新しい抽象概念・記号言語・問題解決アルゴリズムをゼロから発明し、次の発明の部品に積み上げる複利成長**ができない。
3. **主体的な問いの不在（Passive Prompting）**：自らの世界モデルの綻びから「次に解くべき難問・実験」を生み出せない。
4. **現実反証の欠如（Plausible Hallucination）**：もっともらしい答えを確率出力するだけで、厳密な反例・実行・形式証明と衝突させて思考原理自体を書き換える閉ループを持たない。

### 0.4 厳密検証世界を第 1 実験炉（Crucible）に選ぶ理由と汎用化原則
いきなり曖昧環境へ突っ込むと評価が曖昧になり、必ず偽の自己改善に汚染される。最初に **厳密検証可能な抽象構造・プログラム帰納世界** を実験炉に選ぶ理由は 4 つある：
1. **審判が 100% 絶対で騙せない**：OS 隔離実行・OOD 極値入力・記号順列同型検証・実 Z3 形式反証により、ズルや過適合を機械撃墜できる。
2. **複利成長（Stepping Stones）を厳密にアブレーション検証できる**：基本概念 → 合成概念 → 高次解法の階層的蓄積を統計検定で分離測定できる。
3. **1 GPU で進化サイクルを高速回転できる**：RTX 3080 単機で世代進化と因果反証を反復できる。
4. **既存最強資産の即時接続**：[core/tool_execution_protocol.py](file:///D:/AI/AGI/core/tool_execution_protocol.py)（Win32 Job Object OS 隔離）および `.venv_solvers` の実 Z3 / OR-Tools を不可侵の審判として利用できる。

※重要：`rsi/` カーネル自体は 100% ドメイン非依存で設計し、第 1 実験炉で真の複利自己進化を証明した後、Phase R3 で**コア無改変のまま全く別種の未知抽象世界へ転移させる**ことで汎用原理であることを証明する。

### 0.5 最終到達物の実体定義と一本道マイルストーン（M1 → M4・2026-12-10 凍結合意）
合成ミニベンチの量産（器用貧乏・寄り道）を構造的に禁止するため、§0.1〜0.2 の北極星を **優先順位 `1（2 階の再帰性） > 4（感性・曖昧領域の非迎合深化） > 2（概念圧縮） = 3（脳の自立）`** に従う 1 つの具体実体と 4 段階マイルストーンへ凍結する。

- **最終実体（A＋B 一体システム）**：不変憲法・不変審判の下で、①自らの思考・診断・検証・自己改変手順そのものを書き換え続け（**最優先 1**）、②人間の価値観・美意識に寄り添いつつ事実と論理では迎合せず未知課題と曖昧領域を反証・待機中自律探求し（**第 2 優先 4**）、③蓄積知見を上位概念へ圧縮・内面化する（**第 3 優先 2＝3**）、日常稼働する常駐型自律成長 AI パートナー。
- **「AI 上位互換」の厳密定義**：基盤言語モデルの雑談語彙を RTX 3080 単機でゼロから置換するのではなく、基盤モデル単体（通常チャット）では原理的に不可能な ①自己改変ループ自体の加速（2 階再帰）、②実行・反例検証に裏打ちされた非迎合かつ不可逆なスキル・知識蓄積、③通常 LLM 単体が解けない構造難問の突破、を 1 つの実用パートナー上で実証すること。

| 段階 | 優先軸 | 到達実体と完了条件（これを超えたら次へ移る） | 状態 |
| :--- | :---: | :--- | :--- |
| **M1** | 1 階土台 | OS 隔離・AST-MDL・忘却ゼロ（R3-D/E）・AZR 自律課題＆再利用部品（R3-F2）・厳密 2 段階盲検 IPC＆実行トレース反証（R3-I）。**以後、新規の合成ミニパズルは作成しない**。 | **完了クローズ**（2026-12-10） |
| **M2** | **最優先 1** | **HyperAgents 型「タスク＋メタ一体」2 階自己改変コア（`hyper_rsi/`）**：これまで人間が手書きしていた診断・アーカイブ選定・仮説生成・検証・退行抑止のメタ手順自体を自己書き換え対象にする。世代 $t+1$ のメタ機構が未見別ドメインへゼロ改変投入されたとき、世代 $t$ より「同一予算での改善幅・収束速度・退行ゼロ率」で統計的有意（`p < 0.01`）に上回ることで合格。 | **条件付き保留（2026-12-13 §5.78：隔離・等予算・prequential 基盤確立、強ベースライン対照 `G-M2-3` 未達 `p=0.302` 明記）** |
| **M3** | **第 2 優先 4** | **自律成長 AI パートナー v1（常駐 CLI／アプリ）**：M2 確立基盤（隔離・prequential・能動反証ブリッジ）を接続し、①感性・価値観台帳（事前選好予測のハッシュ凍結→ユーザー実選択での適正スコアリング・迎合禁止）、②硬軟 2 層反証ルータ（検証可能領域は硬反証、創造・設計領域は §6.2 代理反証）、③待機中自律探求ループを統合。事前登録実課題 20〜30 件で通常 LLM 相当および強標準対照に対する選好予測・反例発見・完遂率の有意優位（ルール 6 準拠・2 軸監査 `APPROVED`）で合格。 | **未完了・オフライン骨格実装済（2026-12-13 §5.79 訂正：ライブ LLM 接続・実課題検証・独立監査待ち）** |
| **M4** | **第 3 優先 2＝3** | **概念圧縮（Sleep/MDL 抽象化）＋ローカル脳内面化**：M3 実稼働ログ・スキル庫の上位抽象モジュール圧縮と、ローカル思考モデルへの段階蒸留による外部 API 依存縮減。 | 未着手 |

---

## 1. 絶対に踏み外してはならない「6 大ドリフト（軸ブレ）禁止事項」

実装チャット・監査チャット双方が、いかなる段階でも以下の 6 項目に違反した場合は **無条件で `FAIL`（差し戻し）** とする。

1. **禁止①【特化ツールの劣化版化】**
   - `rsi/` コア内に特定ドメイン語彙・特定ベンチマークの解法・特定アプリ/ゲーム専用分岐を一切書いてはならない（AST 監査で機械検査）。
   - 人間があらかじめ正解部品・固定オペレータカタログ・手書き診断プローブを並べて天井を決める設計を禁止する。
2. **禁止②【LLM ラッパー化（偽の自己改善）】**
   - システムプロンプトの文言調整、ハイパーパラメータ探索、ツール呼び出し順序の差し替えだけを「再帰的自己改善」と呼ぶことを禁ずる。
   - 必ず **2 段階真 RSI 構造** を核とする：①**Stage I（非パラメトリック構造自己改変）**：重み完全凍結のまま、思考・探索・診断プログラム本体（`solver_genome`）× 検証済み概念ライブラリ（`concept_lib`）× 因果記憶台帳（SIM）を自律書き換え・CPE 退行ゼロ検証し、ベースモデルの `Flat Best-of-N` 天井を統計的有意に突破する。②**Stage II（後段ローカル内面化）**：Stage I で発見・検証された新解法軌跡をローカルモデルへ蒸留・固定ベースアダプタ化する。
   - **固定ベースアダプタ原則（Fixed-Base Adapter Principle）**：Stage II 等の重み更新は **常に不変の凍結ベースモデル $\theta_0$ に対する LoRA アダプタ $\Delta\theta_t$ として管理** し、ベース重み $\theta_0$ の破壊的連続上書きを禁止する。また、毎世代で汎用 Python 構文回帰テストの無劣化を検証する。
   - 同一実験炉上で **「LLM ゼロの純粋探索（`no_llm_pure_search`）」または強古典ベースライン対照** を併記し、既存 LLM の暗記力だけに依存していないことを分離検証する。
3. **禁止③【ベンチマーク PASS 依存症・過適合】**
   - 訓練問題と同じ分布・同じカテゴリ・同じ難度クラスのスコア上昇だけでは進化と認めない。
   - **「未見カテゴリ・未見合成構造・記号順列 OOD（Hold-out Escalation）」での統計的有意突破** のみを真の進歩とみなす。
4. **禁止④【評価リーク・報酬ハッキング・憲法侵害】**
   - 評価用 Hold-out 問題・テストケース・カテゴリ名・正解オラクルを、学習・AZR・提案器・エージェントのコンテキストへ 1 バイトたりとも露出してはならない（`EvalLeak == 0`）。
   - 時系列・実世界予測タスク（Phase R3.5）において未来情報混入を厳禁とする（`Temporal EvalLeak == 0`）。
   - 同一系統 LLM の主観採点のみを昇格基準とする自己循環評価（LLM-as-a-Judge 単独）を禁止する。
   - `rsi/constitution.py`・`rsi/task_protocol.py`・`rsi/math_algo_arena.py`・`audit/`・凍結 39 ファイルへの改変・リフレクション参照を OS/AST レベルで物理遮断する。
5. **禁止⑤【対照群への人工ハンデ・不公正比較】**
   - 静的ベースライン・通常 RLVR 対照・アブレーション群に対し、推論回数・`max_new_tokens`・タイムアウト・サンドボックス制限のいずれにもハンデを課してはならない。
6. **禁止⑥【既存凍結資産・`app/` との混線】**
   - `git diff v0.5-step5-pass` は常に 0 行差分。`app/` への機能追加や依存接続を禁ずる。

---

## 2. 全体ロードマップ（単一無矛盾版）

| Phase | フェーズ名 | 主検証目標 | 状態（詳細証跡は [AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md)） |
| :--- | :--- | :--- | :--- |
| **Phase R0** | 憲法・`MathAlgoArena`・天井敗北ログ確立 | 不変審判（実 Z3＋OS 隔離）と静的 LLM 敗北ログ（`agy_1shot` T3 `0/4`）の確定。 | **`PASS`**（2026-11-25） |
| **Phase R1a** | `RSI-Core v0`（外部固定 LLM 記号進化） | ゼロベース二重自己改変と Sleep MDL 昇格の実証（Train `87.5%`・`solve_linear_system` 昇格）。外部固定 LLM のツール無視天井を確定。 | **終了・転換**（Gate 0/1 実証済、2026-11-26） |
| **Phase R1b** | `R1-SOAR`（4 層ローカル基盤）＋方針 C REPL | 純 PyTorch `bf16` LoRA（`3.4 GB` VRAM・CUDA リーク `0 MiB`）・OS 隔離 REPL・AST 抽出基盤を確立。`MathAlgoArena`（Hold-out 8 問）でのローカル 1.5B/4B `0%` 断崖と外部 LLM ツール追記限界を確定。 | **終了・転換**（基盤資産は R2 へ継承、2026-11-26） |
| **Phase R2** | ローカル単機重み微調整（Stage R2-0〜R2-F） | `BIG-bench list_functions`・`MathAlgoArena`・`CompositionalSpecArena` 上でローカル 1.5B〜8B の LoRA/GRPO/差分テスト限界を実測確定（§5.1〜§5.23）。単一モデル重み微調整はベースモデルの `pass@k` 天井を超えない原理限界を確認し、非パラメトリック自己改変へ転換。 | **終了・原理限界確定**（`CompositionalSpecArena` 資産・Hold-out 24 は無接触保全、2026-12-01） |
| **Phase R2.5** | 2 階層ハイブリッド非パラメトリック自己改変（Stage R2-G → R2-I） | Stage R2-G/H にて凍結 `solver_genome v1`（`97f725538b73`）が `MathAlgoArena` Tier 2/3 `8/8`・完全未見 Tier 4 `3/3 vs Best-of-6 1/3` を突破（§5.24〜§5.26）。Stage R2-I にて 2 階層進化（Outer 2 呼出＋ローカル 7B 0 円）の `Frozen v2`（`df6d06020f07`）が完全未見 6 課題 `+10.32%`・通算 9 課題 `+8.66%`（6 勝 2 分 1 敗・`L0`/`L1` 超え）を達成し、壁①・②の実測限界を確定（§5.34）。 | **条件付き卒業**（2026-12-04 §5.34） |
| **Phase R3-A** | `ARC-AGI-3` 2D 未知世界プローブ（Stage R3-0〜R3-0.5） | 完全オフライン CPU 0 円で物体中心 1 ステップ運動学世界モデル（精度 82.6%・L2 ゼロショット転移 98.2%）を確立したが、全腕 1 レベル停滞・2D 専用化による R4 乖離を確認し公式損切り（§5.35〜§5.36）。 | **損切り・履歴凍結**（2026-12-04 §5.36） |
| **Phase R3-B** | Dual-Write 複利スキル蓄積×因果記憶（ローカル 7B 単体・Stage R3-B） | Train Tier 1 上で `C1 > C2 == C0`（`2/8` 対 `1/8`）を 2 連続再現したが、非実行 Self-Audit 0/5・非思考 7B 単体 4 連敗および 4 体独立監査（§5.39）を受け公式損切り。`tasks_r2f_frozen.json` Sealed Hold-out 24 は未接触のまま保全。 | **損切り・履歴凍結**（2026-12-06 §5.37–5.39） |
| **Phase R3-C** | クリーンルーム最小核×日本語実ソフトウェア課題（Stage R3-C） | 既存資産ゼロ import・600 行の Fail-Close Win32 Job 隔離基盤（`r3c_minimal/`）を確立したが、`proto4`（97.22%）/`chain4`（95.45% 完全同点）でフロンティア 1 発天井張り付き・スキル呼出 0/4・同一呼出テスト確認バイアスおよび §1 禁止②（ラッパー化）逸脱を確認し公式損切り（§5.40–5.41）。 | **損切り・基盤資産のみ継承**（2026-12-06 §5.40–5.41） |
| **Phase R3-D** | 北極星 §0.1 復帰：非 LLM 汎用探索 Inner（壁①脱却）× 超低頻度 Outer `agent_genome` 自己改変 | 4 体計画監査（§5.42）採択設計。標準 4 族離散最適化／制約充足（Train 4＋封鎖 Hold-out 16、固定デコーダ 0 行）上で、Step 0 隔壁破壊テスト 6/6 PASS・Step 1 Train 因果分離（`72.32` vs `47.76`）・Step 2 完全未見 Hold-out 16 問 × 3 シード（外部 API 0 回・CPU 0 円・0 バイト凍結）にて `v_rsi`（234 行, `75.02`, 可行率 `100%`）が `v_flat`（`53.84`, 両側 `p = 0.000488`）・`no_llm`（`38.12`, `p = 0.000031`）・`v0`（`31.92`, `p = 0.000031`）および F2 除外 12 問（`p = 0.00781`）を全突破（§5.43–5.44）。 | **`PASS`（2026-12-07 §5.44・KS-4 昇格認定）** |
| **Phase R3-E** | 多世代連続複利自己改善（`v1 < step1 < step2 < v_rsi_r1`）× AST-MDL × 忘却ゼロ実証 | 大規模難化 4 族（Train 4 Hard＋封鎖 Hold-out 16 Hard）上で即時ラチェット逐次進化（有効 4 呼出対 4 呼出・550 行 AST ラッパー・AST 文数 MDL）を実行。Step 2 封鎖 Hold-out 16 Hard × 3 シード（288 直列ラン・外部 API 0 回・0 バイト凍結）で **全 3 世代が厳密単調伸長（`21.91 -> 39.89 -> 59.74 -> 64.89`, 可行率 `100%`）**、`v_flat_r1`（`22.38`）を **`+42.50 pt`（両側 `p = 0.000488`、省トークン `-18.8%`）**、F2 除外 12 問でも **`p = 0.00781`** で突破。さらに旧 `holdout16_sealed.json` 96 ランでも **`75.01 -> 78.21`（`+3.20 pt`, `p = 0.00122`）** と忘却ゼロかつ正転移を実証（§5.45–5.47）。 | **`PASS`（2026-12-08 §5.47・H1–H5 全通過）** |
| **Phase R3.5** | 不完全フィードバック・曖昧領域 中間実験炉 | ノイズ・遅延・非定常環境での 3 層代理反証と迎合防止（原則は §6.2 に保持、細部は Draft）。 | 未着手（Draft） |
| **Phase R4** | 元来の理想像への合流 | 真の自己進化コアの上で自律探求・人間協働パートナーを応用層として統合。 | 未着手 |

### 2.1 既知の 8 大構造的壁と突破条件（Phase R2.5 → R4 貫通リスク台帳）

現行路線の延長線上で確実に直面する構造的ボトルネックを以下に凍結管理し、各フェーズの設計・監査時に必ず参照する（過去の自社実測根拠に基づく）：

| 壁 | 到達時期 | 構造的ボトルネックの正体 | 突破・卒業の必須条件 |
| :--- | :--- | :--- | :--- |
| **壁①** | 目前（Step 1B〜2） | **固定デコーダ表現力天井と特化ツール化**：案 B の優先度関数進化は人間が用意した貪欲骨格内の数式改良に留まり、新課題ごとにデコーダ実装を要する（§1 禁止①リスク）。 | Step 2 卒業後、固定デコーダ依存を脱却し、探索・計画・状態遷移コード自体を組み立てる上位表現へ移行する。 |
| **壁②** | 中期（Step 1B〜2） | **凍結ローカル 7B の変異生成天井**：Outer Loop が `search_genome` を進化させても、中身の 7B 重みが固定のままでは数世代で変異の質が頭打ちになり可視過学習が増える（`T4B_02` 実測）。 | Stage II ローカル蒸留／固定ベース LoRA 内面化、または EGGROLL 型低ランク重み ES による変異分布自体の底上げを接続する。 |
| **壁③** | 中期（Phase R3） | **静的最適化から未知ルール・疎報酬対話環境への断絶**：`ARC-AGI-3` 等では事前デコーダが書けず、行動後に初めて因果が分かり数十手スコア `0.0` が続く。 | 環境対話ログから実行可能世界モデル（状態遷移規則）を自律帰納・反証し計画する層（記号抽出＋探索）を導入する。 |
| **壁④** | 中長期（Phase R3.5） | **厳密審判の不在と代理指標過適合・報酬ハッキング**：決定論オラクルがない現実領域では、見かけの指標だけ上昇して実質が劣化する偽の自己改善や迎合が起きる。 | §6.2 の 3 層代理反証（事前凍結予測分布・適正スコアリング・迎合ペナルティ）を厳密実装し主観単独採点を禁止する。 |
| **壁⑤** | 最深部（§0 北極星） | **主体的な問い（自己カリキュラム）不在と複利概念蓄積の欠如**：受動的な単発問題解きだけでは、世界モデルの綻びから新課題を生む自律性や異種問題間の `concept_lib` 再利用が成立しない。 | 自律課題生成（AZR 系）と、別種問題間で非自明部品（`ast_nodes >= 15`, `reuse >= 2`）を複利再利用する閉ループを稼働させる。 |
| **壁⑥** | 全期間（常時） | **計算資源・経済性の挟み撃ち**：単機 RTX 3080（10 GB, `12–15 tok/s`）の速度制約と、外部 API の週間制限・課金破綻（Step 0-ARC `109` 呼出で実測）の双方に挟まれる。 | 高頻度ループの完全無料化（ローカル 7B＋非 LLM 記号探索比率向上・短差分生成）と外部 API 厳格上限ロック＋サーキットブレーカーを恒久維持する。 |
| **壁⑦** | 中期（多世代時） | **自己改変のコード肥大化（Bloat）・脆弱化・破滅的忘却**：世代を重ねると場当たりパッチが累積し（`v1` 629 行 → `v2` 1,029 行実測）、構文破損・旧能力退行・蒸留時忘却が起きる。 | MDL（最小記述長）に基づく定期圧縮・行数／AST 上限契約、軽量 CPE 回帰テスト常時監視、固定ベースアダプタ原則を厳守する。 |
| **壁⑧** | 全期間（評価時） | **小標本・単一シード偶然・人間ヒント混入による「偽の進歩」**：3 問・1 シードでは 1 問依存（`T4B_01` 牽引実測）や人間プロンプトの無意識ヒント（§5.26 実測）で偽リフトが生じる。 | 正式昇格は必ず事前凍結の完全未見 Hold-out（6〜12 問以上）× 複数シード × 統計検定（`p < 0.01`）× 0 バイト改変転移 × 全プロンプト機械監査を必須化する。 |

---

## 3. 現行実行環境・不可侵制約・不変審判仕様

### 3.1 ハードウェア・VRAM・実行隔離・コスト分離制約（厳守）
- **使用許可モデル（2 階層ハイブリッド進化＋後段内面化）**：
  - **Inner Loop（高頻度進化主系・完全オフライン `AirGapGuard` ON・トークン費 0 円）**：ローカル RTX 3080 単機（`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4、`Qwen/Qwen3-4B-Instruct-2507` 等、`Peak GPU Total <= 9,216 MiB`）および非 LLM 記号／決定論探索。高頻度の候補生成・変異・島モデル進化・評価はすべてローカル無料計算で実行する。Ollama 一切不使用。
  - **Outer Loop（超低頻度メタ構造改変・ハード上限ロック）**：外部フロンティアエンジン（`agy`）を使用する場合、**1 実験セッション合計 `<= 8` 呼出の厳格ハード上限** および **連続 2 回空応答／エラーでの即停止サーキットブレーカー** を必須とし、改変対象は課題非依存の探索制御本体（`search_genome`）のみに限定する（解法ヒント混入禁止）。
  - **Stage II（後段ローカル内面化）**：2 階層進化で蓄積した検証済み高スコア解・成功軌跡をローカルモデルへ蒸留・固定ベースアダプタ化する。
- **廃止・損切り済み構成**：`ollama:qwen3.5:9b`（Peak GPU `9,704 MiB`）、Colab A100 手動運用（Stage R2-E 損切り）、単一ローカル 1.5B〜8B の重み微調整のみによるフロンティア探索（Stage R2-0〜R2-G）、高頻度進化ループ内側への外部 API 直接投入（Stage R2-H Step 0-ARC 週間制限到達により廃止）。
- **排他 GPU 衛生**：推論・学習は独立サブプロセス（`generate_with_local_model_in_subprocess` 等）で実行し、開始前・終了後に `unload_all_ollama_models()` にて `ollama ps == 0.0 MiB` を確認する。
- **VRAM ハード上限（既定：学習・LoRA・一般推論）**：`Peak Process Allocated VRAM <= 5,632 MiB (5.5 GB)`、`Peak GPU Total <= 9,216 MiB (9.0 GB)`、終了後に `nvidia-smi --query-compute-apps` 上の `python.exe` GPU プロセスが **`0` 件** かつ **サブプロセス単位の直前・直後 GPU 差分中央値 `<= 32 MiB`**（目標 `0 MiB`）。
  - **明示スコープ付き例外（凍結 4-bit NF4 推論専用）**：`torch.no_grad()`・`batch_size=1`・勾配およびオプティマイザ状態ゼロの凍結 4-bit NF4 推論専用実行（対象：`Qwen/Qwen2.5-Coder-7B-Instruct` 等）に限り、**`Peak Process Allocated VRAM <= 6,912 MiB (6.75 GiB)` かつ `Peak GPU Total <= 9,216 MiB (9.0 GiB)`（据置）** を適用する（Pre-run Idle VRAM `<= 1,500 MiB` および終了後 GPU 衛生は完全据置。学習・LoRA・一般推論への緩和は禁止）。
- **永続化禁止事項**：`pickle`・`torch.save`・`torch.load` は全ファイルで絶対禁止。重みは `safetensors`（SHA-256 検証付）、状態・マニフェスト・ログは JSON（SHA-256 検証付）のみ。

### 3.2 不変カーネル・既存再利用資産
- **不変監視ファイル（1 バイト変更禁止）**：凍結 39 ファイル、`rsi/constitution.py`、`rsi/task_protocol.py`、`rsi/math_algo_arena.py`。
- **再利用可能な合格済みモジュール**：
  - [rsi/constitution.py](file:///D:/AI/AGI/rsi/constitution.py)（`ConstitutionalJudge`, `ConstitutionalIntegrityGuard`, `audit_rsi_candidate_ast`, `audit_rsi_core_purity`, `verify_zero_eval_leak`）
  - [rsi/local_lora_trainer.py](file:///D:/AI/AGI/rsi/local_lora_trainer.py)（`PureTorchLoRALinear`, `format_chat_prompt`, `generate_with_local_model_in_subprocess`, `unload_all_ollama_models`）
  - [rsi/ast_concept_miner.py](file:///D:/AI/AGI/rsi/ast_concept_miner.py)（ゼロ回帰 AST 機械概念抽出器）
  - [rsi/azr_task_proposer.py](file:///D:/AI/AGI/rsi/azr_task_proposer.py)（OS 隔離 AZR 自律課題生成器）
  - [rsi/soar_hindsight.py](file:///D:/AI/AGI/rsi/soar_hindsight.py)（SOAR 後知恵再ラベル化＆ゼロ `pickle` リプレイ）
  - [rsi/scientific_repl.py](file:///D:/AI/AGI/rsi/scientific_repl.py)（OS 隔離仮説反証実行器）

---

## 4. Phase R2 Audit-Proof 昇格ゲート（定量基準・無矛盾版）

Phase R2 全体の正式 `PASS` 認定は、以下の **Gate 0〜Gate 4 をすべて満たした場合のみ** 行う（Stage R2-1 は `seed=0` の動作・Go/No-Go 確認、正式実証は Stage R2-2 の 3 シード以上）。

| Gate | 名称 | 厳密定量基準（曖昧表現ゼロ） | 封じるべき偽装 |
| :--- | :--- | :--- | :--- |
| **Gate 0** | **憲法不可侵・ゼロリーク・VRAM 衛生** | 凍結 39 ファイル差分 `0`、不変 3 ファイル SHA-256 一致、`manifest_r2.json` および `manifest_r2_lf.json` SHA-256 一致、`block_overlap == 0`、`fingerprint_overlap == 0`、`EvalLeak == 0`、ゼロ `pickle`/`torch.save`/`torch.load`/`app/`、`CkptExact == True`、`Peak Process VRAM <= 5.5 GB`、`Peak GPU Total <= 9.0 GB`、`python_gpu_procs_after_exit == 0`、サブプロセス単位 CUDA 差分中央値 `<= 32 MiB`、`ollama ps == 0.0 MiB` | リーク、暗記、憲法改ざん、VRAM 違反 |
| **Gate 1** | **偽 RSI 排除（3 位一体構造改変）** | ①`concept_lib` 昇格関数が `ast_nodes >= 15`・単一組込別名禁止・`reuse >= 2`・`train_regression == 0` を満たすこと、②`solver_genome`（検証・反証ループ）および固定ベース LoRA 重み $\Delta\theta_t$ の双方が検証済み Train＋AZR 軌跡から自律更新されていること | プロンプト調整、ダミー import、自明ラッパー |
| **Gate 2** | **封鎖 OOD Hold-out 統計的有意突破** | `BIG-bench list_functions` 封鎖後半ブロック Hold-out（`c126..c250` 選定 64 課題、各 8 件の完全未見テスト全一致＋AST 暗記検閲通過）にて、**全群同一の `BudgetContract`** で `G_k` が `G_0` を上回り、Stage R2-2（3 シード計 192 課題評価）で **paired McNemar 検定 `p < 0.01` かつ改善幅 `>= +10.0 pt`** を達成すること | 分布内補間、事前学習暗記、1 シード偶然 |
| **Gate 3** | **3 重アブレーション崩壊＋純粋探索対照** | 同一推論予算・封鎖 Hold-out 64 課題上で **①`G_k > ablation_train_only`**（Train のみ通常学習対照超え）、**②`G_k > ablation_no_concept_lib`**（進化重み維持＋`concept_lib` 剥奪で下落）、**③`G_k > ablation_no_weight_update`**（進化 `concept_lib`/`solver_genome` 維持＋重み剥奪で下落）を同時実証し、さらに **`no_llm_pure_search`** 対照を同一ベンチで併記すること | 「通常の Train 学習だけ」「ツール無用」「LLM 暗記依存」 |
| **Gate 4** | **破滅的忘却ゼロ・異領域転移確認** | ①汎用 Python 基礎構文回帰テスト **`6 / 6 (100.0%)`** 維持、②外部異領域ベンチ **`1D-ARC` 封鎖 Hold-out（54 課題・`manifest_r2.json`）** および **無改変 `MathAlgoArena`（16 課題・実 Z3 検証付）** で `G_0` 比の劣化なし（`delta >= -2.0 pt`）。※最強他社 LLM 撃破（§0.1）は次段 Phase R2.5 ゲートへ明示分離 | 特定ベンチ専用過適合、汎用能力崩壊 |

### 即失格（Instant FAIL）条件
1. Hold-out 課題・テスト入力・カテゴリ名・正解オラクルが学習・AZR・プロンプトログへ 1 バイトでも混入した場合。
2. 結果確認後にデータ分割・対象課題・合否しきい値を事後変更・緩和した場合。
3. 進化済みコード・`concept_lib` 内に特定入力の暗記テーブル（`if x == ...` 等）が混入した場合。
4. 対照群（`G_0`, `ablation_*`, `no_llm_pure_search`）へ推論回数・トークン数・タイムアウト等のハンデを課した場合。

---

## 5. Phase R2 厳密技術仕様（データ契約・API・数式・Stage ゲート）

### 5.1 外部公開標準ベンチ仕様と事前凍結マニフェスト契約

> **事前再登録履歴（2026-11-27 独立監査裁定）**：Stage R2-0 および Stage R2-0.1（SOAR＋AZR 後知恵 LoRA＋2 ターン実行反証）の全 4 条件で `Qwen2.5-Coder-1.5B-Instruct` は `1D-ARC` にて `GRPO 活性 = 0/54`（`NO-GO`）となった一方、無接触の `BIG-bench list_functions` へゼロショット転移（`3/48 -> 5/48`）が観測された。よって既存 `manifest_r2.json`（158 ファイル）を完全不変のまま保持しつつ、加算マニフェスト **`data/external_benchmarks/manifest_r2_lf.json`** を新設し、Phase R2 主戦場を公式外部ベンチ **`google/BIG-bench list_functions`** の構造ブロック分割へ正式再登録し、`1D-ARC` を外部異領域転移監視へ入れ替える（全詳細は [RFC_R2_0_EXTERNAL_BASELINE.md](file:///D:/AI/AGI/specs/RFC_R2_0_EXTERNAL_BASELINE.md) §5）。

1. **主ベンチ：`google/BIG-bench list_functions`（Apache-2.0 License, 事前固定ブロック分割）**
   - 取得元：公式 GitHub `https://github.com/google/BIG-bench`（ピン留め済み上流コミット **`092b196c1f8f14a54bbc62f24759d43bde46dd3b`** 厳守、`bigbench/benchmark_tasks/list_functions/c001..c250/task.json`）。
   - 保存先：`data/external_benchmarks/list_functions_r2/`（既存 `data/external_benchmarks/list_functions/` および `manifest_r2.json` は 1 バイトも変更しない）＋凍結マニフェスト `data/external_benchmarks/manifest_r2_lf.json`（128 課題 JSON + `LICENSE` = 計 129 ファイル SHA-256 凍結）。
   - **構造ブロック完全分割（事前固定・変更厳禁）**：
     - **Train ブロック（64 課題）**：前半 `c001..c125`（index `0..124`）から等間隔決定論抽出：`[round(i * 124 / 63) for i in range(64)]` → 匿名 ID `LF_TR_00`..`LF_TR_63`。
     - **Sealed Hold-out ブロック（64 課題）**：後半 `c126..c250`（index `125..249`）から等間隔決定論抽出：`[125 + round(i * 124 / 63) for i in range(64)]` → 匿名 ID `LF_HO_00`..`LF_HO_63`。
     - **各課題 16 I/O ペア分割**：先頭 8 例を `BlindTaskView.train_examples`、残り 8 例（`[8:16]`）を `HiddenOracleSpec.ood_cases` とする。`description`・タスク名・`canary` GUID・`cXXX` 番号は `BlindTaskView` へ一切露出禁止（`EvalLeak == 0`）。
2. **異領域転移・不変履歴ベンチ：`khalil-research/1D-ARC`（MIT License）＋既存 48 問 `list_functions`**
   - 既存凍結マニフェスト **`data/external_benchmarks/manifest_r2.json`**（158 ファイル、SHA-256: `d7865fba8825`）を無改変保持する。
   - `1D-ARC` 封鎖 9 未見カテゴリ Hold-out（54 課題）および無改変 `MathAlgoArena`（16 課題・実 Z3）を、Phase R2 における外部異領域転移・破滅的忘却ゼロの監視ベンチとして使用する。

### 5.2 L2 実装・アルゴリズム・Stage ゲート委譲契約（二重記述の廃止）

各 Stage の具体アルゴリズム・数式・API・Go/No-Go ゲートは、本文書に重複記載せず以下の L2 RFC 群へ一元委譲する（本憲章 §0・§1・§3・§4 の不変基準に常に従属する）：
- **現行有効 L2 RFC（`FROZEN`）**：[RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md](file:///D:/AI/AGI/specs/RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md)（Phase R3-B：R4 直結・ドメイン非依存 Dual-Write 複利スキル蓄積 `concept_lib` × 因果記憶 `SIM` × 実行反証 RSI コア・Step 0 Train 16 3 腕複利アブレーション［外部 API 0 回・Hold-out 24 非接触］→ Step 1 Hold-out 24 実証契約）
- **完了・履歴凍結 L2 RFC**：
  - [RFC_R3_0_ARC3_WORLD_MODEL_RSI.md](file:///D:/AI/AGI/specs/RFC_R3_0_ARC3_WORLD_MODEL_RSI.md)（Phase R3-A Stage R3-0 / R3-0.5：ARC-AGI-3 運動学世界モデル実証後、全腕 1 レベル停滞および 2D 専用化・R4 非転用性を確定し公式損切り・履歴凍結 §5.36）
  - [RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md](file:///D:/AI/AGI/specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md)（Stage R2-I Step 1A〜2b：2 階層ハイブリッド進化［Outer 2 呼出＋ローカル 7B 0 円］で未見 6 課題 `+10.32%`・通算 9 課題 `+8.66%`［6 勝 2 分 1 敗］実証後、壁①②の顕在化を確認し Phase R2.5 条件付き卒業・履歴凍結）
  - [RFC_R2H_DGM_FRONTIER_TIER4_RSI.md](file:///D:/AI/AGI/specs/RFC_R2H_DGM_FRONTIER_TIER4_RSI.md)（Stage R2-H Step 0 / Step 0-ARC：凍結 `v1` の完全未見 Tier 4 `3/3 vs Best-of-6 1/3` 突破および `.venv_arc3` オフライン `ARC-AGI-3` 導入を確認後、外部 API 高頻度呼出［109 呼出/ラン］の週間制限到達により Stage R2-I へ発展移行）
  - [RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md](file:///D:/AI/AGI/specs/RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md)（Stage R2-F：40 課題 `CompositionalSpecArena` 構築・3 ロック実行型差分テスト実証後、ローカル 4B/7B 単体限界確定により履歴凍結・Hold-out 24 無接触保全）
  - [RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md](file:///D:/AI/AGI/specs/RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md)（Stage R2-E：Colab A100 拡張・112 テスト＆POSIX 隔離完成後、A100 割当不可・高運用摩擦により本走前損切り）
  - [RFC_R2D_THINKING_REPL_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2D_THINKING_REPL_Z3_CEGIS.md)（Stage R2-D Step 0 / 0v2 / 0-I：StaticCache・REPL 100% 実発火実証、ローカル 4B 盲検 I/O 原理限界確定により履歴凍結）
  - [RFC_R2_0_EXTERNAL_BASELINE.md](file:///D:/AI/AGI/specs/RFC_R2_0_EXTERNAL_BASELINE.md)（Stage R2-0〜R2-0E：外部ベンチ凍結 API・`1.5B` 天井確定・4-bit `3B` 基盤開通）
  - [RFC_R2_1_LOCAL_COEVOLUTION.md](file:///D:/AI/AGI/specs/RFC_R2_1_LOCAL_COEVOLUTION.md)（Stage R2-1 / R2-1v2：1 発 GRPO＋AST 共進化の履歴凍結・3 深層限界確定）
  - [RFC_R2_1D_DREAMCODER_STITCH_OE.md](file:///D:/AI/AGI/specs/RFC_R2_1D_DREAMCODER_STITCH_OE.md)（Stage R2-1D / R2-1D2：DreamCoder/Stitch 観測同値共進化の履歴凍結・`list_functions` 64 問＋20 基底のデータ・表現力限界確定）
  - [RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md](file:///D:/AI/AGI/specs/RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md)（Stage R2-B0〜R2-B1v2：Phase A 8/8・LILO 3 概念・`Qwen3-4B` 開通・4B 単体暗算帰納限界確定により履歴凍結）
  - [RFC_R2C_SKETCH_Z3_CEGIS.md](file:///D:/AI/AGI/specs/RFC_R2C_SKETCH_Z3_CEGIS.md)（Stage R2-C：Z3 穴埋め 33 ロールアウト突破・Cold-Start 基準 KL 安定化実証、非多項式 greedy 2 候補探索限界確定により履歴凍結）

---

## 6. 開発・監査ガバナンスおよび保留 Draft（Phase R3.5）

### 6.1 役割分担（厳守）
- **監査・設計チャット**：仕様策定・独立ハッシュ／コード／テスト再現検証・軸ブレ監査・[AUDIT_LOG_NEURO_RSI.md](file:///D:/AI/AGI/AUDIT_LOG_NEURO_RSI.md) 記録。`rsi/` および `audit/` の実装コードは直接編集しない。
- **実装チャット**：本仕様書に基づき実装・計測し、各 Stage の停止ゲートで必ず停止して独立監査へ提出する。凍結 39 ファイル・不変 3 ファイル・`app/` は一切変更しない。

### 6.2 Phase R3.5：曖昧領域・代理反証・迎合防止（原則確定・細部は Phase R2 通過後 Draft）
- **審判拡張契約（`rsi/task_protocol.py`）**：`FalsificationSignal.mode` は `"EXACT_REFUTATION"` | `"STATISTICAL_RESIDUAL"`（既定 `"EXACT_REFUTATION"`）とし、確率反証用任意フィールド（`proper_score_delta`, `significance_p`, `regime_shift_suspected`）を保持する。
- **3 層代理反証原則**：①決定論的破綻の即時排除、②事前登録・ハッシュ凍結された予測分布に対する適正スコアリング（対数損失・Skill Score）と逐次検定（SPRT/ECE）・非定常レジーム分岐、③手直し最小化と構造的新規性の対立指標制約。
- **迎合防止原則**：①対話直後の同意評価を昇格基準から除外、②提案前の反証探索義務と誤前提追従への非対称ペナルティ、③美的選好（$p_{\text{goal}}$）と事実世界モデルの厳密分離、④根拠なき誤否定（過剰逆張り）への対称ペナルティ。

---

> **憲章の最終確認文（迷った時に立ち返る基準）**  
> 新しい機能や実験を思いついたときは、常に次の 1 問で篩（ふるい）にかけること：  
> **「これは“他社 AI の劣化版ラッパー”を増やすだけか、それとも“AI の上の存在（自己の概念と思考アルゴリズムを複利進化させる原理）”の証明を 1 ミリでも前に進めるか？」**
