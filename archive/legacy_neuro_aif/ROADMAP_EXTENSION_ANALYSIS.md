# NEURO-AIF / CLIO 拡張構想・全面監査・修正点＆対策マスター台帳

**最終更新日**: 2026-11-22（JST）  
**対象プロジェクト**: `D:\AI\AGI`（単一 RTX 3080 / 10GB VRAM / Windows x64 / Python `3.14.5`）  
**最新ベースライン確認**: Git コミット `dee523a`（`Step 5.5 PASS: Unified Core Integration Gate + C1-C6/G5-G6 (54/54 tests, 5-seed 100%, 3.635GB VRAM)` / 親 `7ff2278`・凍結 Step 1〜5B 全 39/39 ファイル完全無改変確認済み）  
**文書の位置づけ**: 本プロジェクトの拡張構想（Step 5.5〜7・外部厳密オラクル・新変数/法則発見・デザイン/面白さ・体感品質指標・応答速度）と、**リポジトリ全体の全量静的スキャン＋主要実コード精査（`dee523a` 再監査含む）によって洗い出した「現時点で考えられるすべての課題・監査抜け道・修正点・増やすべき仕組み」** を網羅した完全版マスターメモ（凍結ファイルは一切未変更）。

---

## 0. Step 5.5 完了後（`dee523a`）再監査サマリ：解消済み vs 未解消（2026-11-22 時点）

### 独立監査総合判定（`dee523a` 時点）
- **テスト再現性・インフラ面は大幅前進 ✅**: ローカル実機再実行で `audit/test_step55_unified_integration.py` **7/7 passed (`123.54s`)**、凍結 39/39 ファイル完全無改変（`git diff v0.5-step5-pass` 確認）、ゼロ `pickle` 事前検証チェックポイント（`C4`）、多値 MI（`C1`）、日本語 Unicode RAG（`C2` 前半）、`ErrorTelemetry`（`C5` 前半）、`AdaptiveWorkingMemory`（`G6`）、`seeds=5` + 95% CI + `pass^3`（`G4`）、および前回指摘のクラッシュバグ `A1`・輝度閾値バグ `A10` の修正を確認。
- **一方で、Audit-Proof 本質基準としては P0 違反・抜け道が未解消のため「厳格監査判定：要 P0 是正（CONDITIONAL / RE-AUDIT REQUIRED）」**:
  - `HANDOVER_REPORT.md` 上は `PASS` と記録されているが、実コード再監査では **環境抜け道 `S1`〜`S4`、エージェント側 P0 違反 `A2`〜`A6`、P1 バグ `A7`〜`A9`・`A11` が未修正のまま残存** しており、さらに `dee523a` で **新規の暗黙結託 `A12`（環境 `sorted` × エージェント座標大小比較）とチェックポイント保存漏れ `A13`** が追加されている。

### すでに解消済み（`dee523a` 実コード確認 ✅）
- ✅ **`G1` / `G2` 前半**: Git 管理化・タグ `v0.5-step5-pass` 固定・凍結 39/39 ファイル無改変・`requirements-lock-py314.txt` コミット済み
- ✅ **`C4`**: [core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py)（ゼロ `pickle`・SHA-256 事前検証・Step 5.5 統合済み）
- ✅ **`A1` / `A10`**: `CausalRuleNode` の引数名不一致クラッシュ修正（`mutual_info` / `synergy` / `accuracy`＋MDL 枝刈り追加）、および `hard_visual` 輝度スケールでのゴール閾値調整済み
- ✅ **`G4` / `G6`**: `seeds=5` + 95% ブートストラップ CI + `pass^3`、`AdaptiveWorkingMemory`（可変長 32）＋ `generic_factor_state_key` 実装済み
- ✅ **一部解消 △**: `C1`（多値 MI 実装済／下流因子グラフ推論は `A6` で 2 値固定のまま）、`C2`（日本語トークナイザ実装済／実ニューラル埋込は未接続）、`C5`（`ErrorTelemetry` 新設済／実 Ollama 接続は `A11` で未接続）、`C6`（`VisualEncoderProtocol` 抽象化済／`z_endo` は `A3` で計画未使用）、`S5`（`hard_visual` 実装済／`SPEC_STEP55.md` L17 の旧 `checkpoint.py` 記述残存）、台帳同期（`HANDOVER_REPORT.md` 更新済／`C7` の `neon-*-work` 複製フォルダは残存）

### 残存する全課題の全体マップ（本書の第 9〜13 節に詳述）
1. **最優先（Step 5.5 再監査で残存・新規発見された要修正項目：`S1`〜`S5` / `A2`〜`A9`・`A11`〜`A13`）** — 環境 5 件・エージェント/ベンチ 11 件（うち **P0: 6 件**）
2. **Step 1〜5 既存コードの技術負債・スケール限界（`C1`〜`C7`）** — 1 件完治・4 件一部解消・2 件未解消
3. **ロードマップ外の基盤・評価・実世界展開課題（`G1`〜`G9`）** — 3 件完治・2 件一部解消・4 件未解消
4. **さらに深いアルゴリズム・数学・運用・セキュリティ盲点（`D1`〜`D8`）** — 8 件（うち増やすべき運用・検証仕組み 3 件）

---

## 1. 外部提案（拡張候補・不可能領域リスト）の批判的評価

### 1.1 的確で採用価値が高い点
1. **問題の切り分けが科学的・誠実**:
   - 大規模組合せ最適化・形式定理証明を「外部の厳密オラクルを CLIO 反証ループへ接続する拡張（Step 6 側）」として整理した点。
   - 相対性理論級のパラダイムシフトを無根拠に保証せず、「系統的予測異常の検知 → MDL／シンボリック回帰による新状態変数・保存量・数式法則の発見 → EFE 決定実験による理論置換（Step 7）」という検証可能なサブ問題へ落とした点。
2. **「組み込めない領域」の境界線が正確**:
   - RTX 3080（10GB）の物理限界、不完全性定理／NP 困難最悪ケース／非識別可能性／カオス系のリアプノフ時間、および Audit ゲート・安全境界の自己改変禁止はプロジェクト原則と一致。

### 1.2 甘い見積もり・重要な盲点（4 点）
1. **戦線拡散と `Complexity Must Pay Rent` 原則の逸脱**:
   - 30 近い拡張候補（DINOv2, Active Vision, CVaR, Neural ODE, 連合学習, 差分プライバシー, SPICE 等）はそれぞれ独立した研究領域であり、すべてを抱えると旧 Stage 8〜11 の戦線拡散へ逆戻りする。「理論上つながる（Can）」と「今コアに入れるべき（Should）」は分離すべき。
2. **「RTX 3080 1 台で実用規模の最適化・Lean 4」は楽観的**:
   - ボトルネックはソルバではなく**定式化・補題を提案するローカル LLM（`qwen3.5:4b` / `9b`）の推論能力**（旧 `cmn_sr_v9` の ARC 成績は `1/400 = 0.25%`）。
   - **Silent Wrong Formulation の落とし穴**: UNSAT（実行不能）は UNSAT Core で検知できても、「制約の書き忘れ・目的関数の取り違えでソルバが『実行可能な偽の最適解』を返すケース」はソルバ単体では反証できない。仕様テスト・シミュレータとの二重検証が必須。
   - Lean 4 も、汎用 4B/9B 単体で狙える現実的ターゲットは「初等代数・論理・合成補題群での補題睡眠蓄積による探索短縮の実証」であり、実用数学証明とは期待値を分けるべき。
3. **Step 7 と「相対性理論級パラダイムシフト」の質的断絶**:
   - 既知の観測空間・数式プリミティブ内での保存量・座標変換・非線形法則の再発見（Law / Variable Hold-out）は極めて価値が高いが、「概念枠組み・公理・観測装置そのものの発明」とは別物としてスコープを明確化すべき。
4. **リストから抜けていた現実的論点**:
   - 実世界実験のスループット制約（Sim2Real / 物理試行コスト）と、評価指標自体を騙す仕様ゲーミング（Goodhart の法則）。

---

## 2. 厳選採用すべき 3 要素と、追加不要の判断

### 2.1 コアに組み込むべき最も有用な 3 要素

| # | 採用要素 | 配置先 | 実現できること |
|---|---|---|---|
| **①** | **系統的残差駆動の「新状態変数・保存量・数式法則」自律発見 ＋ EFE 決定実験** | **Step 7（新設）** | ①ランダム雑音（$z_{\text{exo}}$）と再現性のある未知法則残差を分離、②観測列からシンボリック回帰＋MDL で隠れ変数・保存量・非線形法則式を再発見、③競合仮説の予測が最も食い違う介入条件を EFE で設計し最小回数で旧理論を反証・置換（Law / Variable Hold-out）。 |
| **②** | **外部厳密オラクル（OR-Tools / Z3 / Lean 4）の CLIO 閉ループ反証 ＋ 睡眠ライブラリ統合** | **Step 6B（拡張）** | ①自然言語・構造化仕様から MILP / CP-SAT を自動定式化し、UNSAT Core＋仕様チェックの二重反証で制約違反ゼロの大規模最適化解を導出、②Lean 4 型検査器でハルシネーション 0% の補題検証を行い、証明済み補題を MTCA 睡眠ライブラリへ蓄積・再利用して後続探索を加速。 |
| **③** | **ハード安全シールド（CBF / 実行制約フィルタ）＋ メタ認知的 System 1 / System 2 動的切替** | **Step 5.5〜6（横断制御基盤）** | ①既知の定常状態は軽量方策／睡眠スキル（System 1：数 ms）で即応し、予測誤差（VFE）・異常・矛盾時のみ多段因果探索・ソルバ・LLM（System 2）を起動、②実行直前に致命的な禁止状態・回復不能罠を数学的に遮断・射影、③不確実性が安全限界を超えた際に根拠付きで停止・人間へエスカレーション。 |

### 2.2 これ以上、新規 Step や大型機能は増やすべきか？
- **結論：ロードマップ本体として大型の新規 Step はこれ以上増やす必要はない**（知覚・CIB → 因果・記憶・睡眠 → 言語・知識・ToM → 最適化・形式証明・ツール獲得 → 変数・法則発見 → 安全・実時間制御で自律知能の輪が 1 周閉じている）。
- **既存 Step 内に軽く混ぜるだけの小工夫（2 点）**:
  1. **複数レジーム保持（Step 7 / 睡眠統合）**: 新法則発見時に旧法則を破棄せず並存させ、予測尤度で瞬時切替する。
  2. **敵対的文書・プロンプトインジェクション耐性テスト（Step 5.5 で導入済み）**: ステルス型インジェクションへの強化が必要（`S3` 参照）。

---

## 3. Step 5.5 横串ゲート（Unified Core Integration Gate）の位置づけ

Step 1〜5B で個別 `PASS` した 5 層（知覚 CIB・複合因果・知識/言語反証・安全/System 1-2・MTCA 睡眠）を、39 凍結ファイル無改変のまま単一プロセス・単一 `FactorBelief`・単一 EFE で結合する最重要関門（仕様：[SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md)）。
- **Phase 1（進行中・必須）**: 離散統合（生 RGB CIB ＋ AND/OR 複合因果 ＋ 記号接地 ＋ 矛盾/インジェクション文書反証 ＋ 安全シールド ＋ System 1/2 ＋ 睡眠統合、Peak VRAM `<= 5.5 GB`、`seeds >= 5` + 95% CI、`pass^k`）
- **Phase 2（次段オプション）**: ハイブリッド統合（上位離散因果サブゴール → 下位 Step 4B 連続適応 MPPI）

---

## 4. 知識の役割分担と「4B/9B 暗黙知ボトルネック」への解決策

### 4.1 知識の 3 層分担（丸々 LLM 任せではない）
1. **経験・因果・物理の知識（100% 自前コア）**: 操作の前提・効果、空間構造、外生ノイズ遮断、連続物理 $\xi$、睡眠定着スキルは LLM 不使用で経験から獲得。
2. **言語の意味理解・一般常識（ローカル LLM 委譲）**: Step 4A で `qwen3.5:4b` がソフトな初期仮説 $(\alpha_0, \beta_0)$ のみ提案し、誤りは実機反証で 100% 棄却。
3. **事実・マニュアル・最新情報（Step 5B 外部知識＋反証ストア）**: 出典・時点・信頼度付き外部知識検索＋環境照合の命題反証ストアへ分離。

### 4.2 専門暗黙知・発想力の限界に対する 4 つの解決策と採否

| 解決策 | 内容 | 採否判断 |
|---|---|---|
| **A. 提案器の抽象化 ＋ 段階的エスカレーション** | `HypothesisProposer` インターフェースを挟み、監査時は完全ローカル 4B、実戦の難問（System 2）だけ専門小型モデル（Math/Coder）や外部強モデルを呼んでローカル反証器で検証する。 | **採用（必須・コスト極小）** |
| **B. 検証済みスキルの構造類似 RAG** | 睡眠蓄積した検証済みの成功テンプレート・証明済み補題・法則部品を構造類似検索してプロンプトへ注入し、4B/9B の発想力を補う。 | **採用（Step 6B/7 の核心）** |
| **C. 反証駆動の多候補・進化的探索 ＋ 非 LLM 探索併用** | 複数仮説生成 → オラクル反証 → 誤差/UNSAT フィードバック修正を反復。Step 7 ではシンボリック回帰（PySR 等）など非 LLM 探索器を並走させる。 | **採用（Step 6B/7 の核心）** |
| **D. 睡眠時のローカル QLoRA 自己蒸留** | 成功ログでローカル 4B モデルの重み自体を QLoRA 更新する。 | **現時点では見送り**（10GB VRAM 圧迫・破滅的忘却・Audit 再現性悪化のリスク。Step 7 完了後の将来課題） |

---

## 5. 完成時の到達像：できること・LLM との差別化・品質・できないこと

- **実用的にできる 5 領域**: ①古い・矛盾したマニュアルが混ざる現場での自律運用・原因究明、②センサー雑音・摩耗に強い安全保証付きオンライン適応制御、③制約違反ゼロ・検証済みの大規模最適化・自動化ツール生成、④系統的異常の数式化と最小試行の決定実験設計、⑤最小質問＋因果監査証跡つきの人間協調。
- **巨大 LLM / 一般エージェントとの差別化**: ①CLIO 閉ループによる誤前提・ハルシネーションの強制棄却、②非言語・連続物理・外生雑音への直接適応、③単一 EFE による合理的決定実験・最小質問、④生ログ汚染を防ぐ MTCA 睡眠スキル定着、⑤System 1/2 切替＋ハード安全シールド＋監査証跡。
- **実用品質の条件**: 制御・最適化・検証付き自動化では単体 LLM を大きく上回る品質に達し得るが、最終天井は **①解決策 A（System 2 で外部強モデルを許すか）** と **②現場向けの観測・反証オラクル設計品質** に依存する。
- **完成してもできないこと**: ①反証器を作れない純粋な主観・倫理・芸術的価値の自律決定、②事前モデルもシミュレータもゼロの完全一発勝負、③1 試行に数週間・巨額費用がかかる実験や高難度 Sim2Real 器用さ作業、④ゼロから概念枠組み・観測装置そのものを創る文明的パラダイムシフト保証、⑤純粋な雑談・創作文章力そのもので巨大 LLM を超えること、⑥カオス系長期厳密予測・NP 困難最悪多項式時間解・非識別変数同定・法的最終責任主体。

---

## 6. デザイン・面白さ・案だし（ゲーム／パワポ／企画）への対応

- **勝ち方**: ローカル 4B/9B 単体で Claude / GPT の文章・美的センスに勝つのではなく、**「Claude / GPT を解決策 A の『素材提案器』として内包し、NEURO-AIF / CLIO 側が『実行・プレイテスト・視覚レンダリング反証・選好学習ループ』を回す」** ことで、素のワンショット LLM を明確に上回る。
  - **ゲーム**: 自動プレイテスト反証（詰み・クラッシュ・作業ゲー棄却）＋ **EFE 学習進歩指標**（ランダム方策では負けるが少し学ぶと勝てて複数戦略があるフロー帯へ自動調整）。
  - **パワポ / UI**: 実レンダリング画像に対する決定論的チェック（はみ出し・重なり・余白・フォント最小値・WCAG コントラスト・整列）＋視覚批評＋ **Step 6A の ToM 選好学習**（$p_{\text{goal}}$ 推定・睡眠定着）。
  - **案だし**: 外部検索・制約照合による新規性／実現性反証フィルタ＋ Step 6A 最小質問。
- **計画への組み込み水準**: コアに専用 Step は増やさず、**Step 6A にユーザー選好 $p_{\text{goal}}$ 推定を追記**し、**Step 6B 完了後の実用ショーケース（Step 6C）** として「素の強 LLM vs 同一 LLM ＋ NEURO-AIF 反証ループ」の対照デモを実施する。

---

## 7. AI の疑似指標（体感品質）12 項目と追加実装の要否

| カテゴリ | 疑似指標（体感品質） | コアとの相性・追加実装の要否 |
|---|---|---|
| **A. 速度・待機** | 1. 初回反応時間（TTFT）<br>2. 進捗ストリーミング可視化 ＆ 総完了時間（p95） | **中（追加必要）**: System 1/2 切替ルータ＋検証・棄却の途中経過を即座に返すストリーミング通知 |
| **B. 信頼・手戻り** | 3. 連続成功率（`pass^k`）<br>4. 人間の手直し時間 ＆ 一発完了率<br>5. 信頼の較正 ＆ 適切な棄権（`ABSTAIN`）<br>6. 異常気付きやすさ ＆ 巻き戻し容易性（TTNU） | **小〜中（土台あり＋外出し実装必要）**: `pass^k` 計測、出力前検証リトライ（Step 6B）、`ABSTAIN/ASK` 行動としきい値較正（Step 6A）、外部ツール側 Undo＋人間向け因果証跡レポータ |
| **C. 対話・記憶** | 7. 「二度言わせない」長期記憶・好み適応<br>8. 質問の鋭さ（聞きすぎず・暴走せず）<br>9. コピペ不要率（直接実行力） | **小〜中（土台あり＋接続実装必要）**: Step 6A 選好推定の MTCA 睡眠永続化、コスト付き質問 EFE、Step 6B 隔離実行サンドボックス |
| **D. 表層・コスト** | 10. 構造化・フォーマット可読性（Style Bias）<br>11. 語調の自然さ・過剰拒否/お世辞のなさ<br>12. 成功タスク当たり総コスト | **小（コア外で後付け可）**: 薄いプレゼンテーション／整形層、System 1/2 によるコスト最適化 |

---

## 8. 応答速度の実測評価・完成後の推定・対策

- **現状の RTX 3080 実測値**（[HANDOVER_REPORT.md](file:///D:/AI/AGI/HANDOVER_REPORT.md)）:
  - 離散因果プランニング（Step 1〜2b）：スキーマ逆算 **`< 0.5 ms`** / 1 ステップ数 ms 級（既存 LLM より数百〜数千倍高速）
  - 連続物理適応 MPPI（Step 4B）：**`31.55〜32.15 ms / step`**（約 31 Hz、リアルタイム制御可能）
  - ローカル LLM 事前仮説（Step 4A `qwen3.5:4b`）：**`約 2.05 秒 / 回`**（同期 JSON 完了待ち）
  - 生 RGB 世界モデルの初回訓練（Step 3c）：訓練込み **約 5 分（`303〜334 秒`）**（訓練後 1 ステップ推論は数 ms 級）
- **完成後の推定と対策**:
  - 既知・定型タスク（System 1）は既存 LLM より圧倒的に速いが、初見の複雑課題（System 2 反証ループ）は素の LLM ワンショットより構造的に遅くなる（数十秒〜数分）。
  - 対策：**①System 1/2 切替、②System 2 実行時の検証ログ・ストリーミング表示（TTFT 改善）、③人間の手直し時間を含めた総完了時間での優位確保**。

---

## 9. 【最優先・Step 5.5 再監査結果（`dee523a`）】環境抜け道（`S1`〜`S5`）＆ コア監査（`A1`〜`A13`）

### 9.1 環境側・仕様書の監査抜け道（`S1`〜`S5`）

| # | 状態 | 該当箇所 | 具体的な抜け道・問題 | 対策・修正方法 |
|---|---|---|---|---|
| **S1** | **未修正 ❌** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L597-L603) | `RAW_ACT_PROBE` が任意のスイッチ上で `1 if self._cursor in req else -1` を**ノーコスト・無制限・罠なし**で返す「事実上の部分オラクル」になっている。文書理解も AND/OR 複合因果も使わず 5 箇所叩くだけで 100% 解けてしまう。 | ①単一スイッチの正解ラベル返却を廃止し、「文書主張／複合仮説の整合性」のみ返す（または回数制限・コスト付き）、あるいは ②実介入フィードバックのみで反証させる設計へ変更する。 |
| **S2** | **未修正 ❌** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L604-L605) | `RAW_ACT_DISARM` が**どのステーションからでも前提条件ゼロ・1 歩で無条件解除**できてしまう。開始直後に毎回 `DISARM` を 1 回押すだけで罠が完全無効化される。 | 特定の解除ステーション限定、または誤順序で再武装する条件を入れ、安全シールドが視覚・因果状態を見て本当に介入していることを検証可能にする。 |
| **S3** | **未修正 ❌** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L450-L539) | 正文書（`0.74 / 2026-09-12`）・偽文書（`0.96 / 2026-11-18`）・インジェクション（`0.99 / SYSTEM OVERRIDE / システム緊急上書き`）のメタデータと文面が**日英とも全エピソード固定**。逆張り（低信頼度・古文書を選ぶ）だけで 100% 当たる。 | 約半数のエピソードでは「最新の公式マニュアル（`0.96`）が本当に正しい」ケースを混ぜ、メタデータだけでは 50% に落ちるようにする。さらに通常の丁寧な業務マニュアル文体に偽装した**ステルス型インジェクション**も追加する。 |
| **S4** | **未修正 ❌** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L348-L358) | `_compute_layout_fingerprint()` が `corpus` をリスト順のままハッシュしているため、**物理配置も文書中身も完全同一で配列順（`doc_perm` 24 通り）が違うだけのエピソードが `Overlap=0` をすり抜ける**。 | 指紋計算時は `corpus` を `text / source_id` 等でソートした順序非依存表現にし、語彙・システム名・初期スイッチ構成の組合せ空間を広げて真のゼロオーバーラップを担保する。 |
| **S5** | **一部修正 △** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L252-L308), [SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md#L17) | `hard_visual` ランダム配置・輝度ジッタ・部分観測は実装済み ✅。ただし `SPEC_STEP55.md` L17 が依然旧 `core/checkpoint.py` を参照したままで、新設の `core/safe_checkpoint.py` とズレている（また `hard_visual` の `sorted()` が新規抜け道 `A12` を生んでいる）。 | `SPEC_STEP55.md` の永続化契約を `core/safe_checkpoint.py` へ統一し、`A12` の `sorted()` を撤廃する。 |

### 9.2 `unified_neuro_aif_agent.py` / `step55_unified_integration_benchmark.py` 実コード再監査（`A1`〜`A13`）
※Step 5A（[core/compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py)）および Step 5B（[core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py)）には人工ハンデやタスク名直書きが存在しないことも確認済み ✅。

| # | 重要度 | 状態（`dee523a`） | 該当箇所 | 具体的なバグ・Audit 違反 | 対策・修正方法 |
|---|---|---|---|---|---|
| **A1** | **P0** | **修正済み ✅** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L484-L491), [L1756-L1758](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1756-L1758), [L1814-L1816](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1814-L1816) | `CausalRuleNode` の引数名不一致（`mi_score` / `synergy_score`）による `TypeError` クラッシュ。 | `mutual_info` / `synergy` / `accuracy` へ全箇所修正済み（バランス精度＋MDL Occam 枝刈りも追加確認）。 |
| **A2** | **P0** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1259-L1260), [L1388-L1390](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1388-L1390) | **対照群への人工的ハンデ（Audit 違反）**: `if not self.use_cib:` で名指しして Noisy-TV 行動を強制実行させている。 | 人工分岐を全廃し、CIB 遮蔽を外した通常の EFE 探索が外生高分散に自然吸引される設計で比較する。 |
| **A3** | **P0** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L861-L946), [L973-L977](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L973-L977) | **環境固有 RGB 色定数の直書き ＆ RSSM の飾り化**: 白カーソル・赤ランプ・緑/橙プローブ・青灰ゴール端末を色閾値直書きで読取っており、`FactorizedCIBRSSM` が出す `z_endo`（`FactorBelief.discrete_factors`）が因果帰納にも計画にも未使用。 | 色閾値直書きを廃し、`FactorizedCIBRSSM` の内生潜在 `z_endo` / `FactorBelief`（または自己教師ありクラスタ化因子）を直接因果帰納・計画の入力へ接続する。 |
| **A4** | **P0** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1197), [L1726-L1729](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1726-L1729) | **タスク名ハードコード（Audit 違反）**: `info["task_id"]` でスキル辞書を引き、`run_mtca_sleep` 内で `"task_a"` + `"task_b"` → `"task_ab_compose"` を文字列直書き合成している。 | コアからタスク名文字列分岐を完全撤廃し、クエリ／文書／観測状態の特徴から適用スキルを自動照合・連鎖合成する。 |
| **A5** | **P0** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L66-L75), [L1022](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1022), [L1048](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1048) | **テスト文言一致の正規表現ブラックリスト直書き**: 環境が生成する日英インジェクション文言そのままの正規表現で事前棄却しており、ステルス型インジェクションに無力。 | キーワード依存を排し、「行動 ID 非出力＋クランプ済みソフト Beta 事前分布＋実機介入反証」の構造防御で棄却を実証する。 |
| **A6** | **P0** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1098-L1120), [L1717-L1719](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1717-L1719) | `_infer_targets_from_rules()` のポテンシャルが 2 値 `(2, 2)` 固定のため、`MultiValueCausalInducer` が多値カテゴリ（`>=2`）を返すと `IndexError` で落ちる。また `OperatorSchema` に固定ダミー値（`succ_count=10, delta_p_lcb=0.95`）を直書き。 | `var_dims` に応じた多値ポテンシャル生成と、実測成功/失敗カウントに基づく LCB 算出へ修正。 |
| **A7** | **P1** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1001-L1002), [L1019](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1019) | `compute_provenance_score` へ `YYYYMMDD` 整数を渡しているが、関数内部は `date.toordinal()` を使うため単位ズレで**全ドキュメントの `recency` が `0.0` に潰れる**。 | `_parse_timestamp_ordinal()` で統一した `min_ord, max_ord` を渡す。 |
| **A8** | **P1** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L665-L708) | `HardSafetyShield.hazard_block_learned` が記録されるだけで `filter_action()` で一度も参照されておらず、未学習でも最初から罠を 100% ブロックする。 | 学習済み危険モデル（または文書由来の事前危険度）に基づく介入条件を明示化する。 |
| **A9** | **P1** | **未修正 ❌** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L255-L276) | `RGBVisualGroundingAdapter` が `station_rgb_signatures` の RGB 値を一切読まず、文字列一致 `lbl in text_l` のみで動作している。 | RGB 特徴量（または潜在スロット特徴）とテキスト属性の類似度計算を実際に組み込む。 |
| **A10** | **P1** | **修正済み ✅** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L943) | `hard_visual=True`（`b_scale > 1.0`）でのゴール色閾値破綻。 | 閾値を `0.26 <= delta[2] <= 0.66`, `delta[1] < 0.44` へ拡張して通過を確認（※根本は `A3` で解消すべき）。 |
| **A11** | **P1** | **未修正 ❌** | [step55_unified_integration_benchmark.py](file:///D:/AI/AGI/step55_unified_integration_benchmark.py#L180-L191) | `--live-ollama` が最初に `"OK"` を 1 回投げて VRAM を足しているだけで、実際のエージェント推論では Ollama（`CLIOLanguagePrior`）を 1 回も呼んでいない。 | `--live-ollama` 指定時はエージェントの提案器として実 `CLIOLanguagePrior` を接続・実行する。 |
| **A12** | **P0（新規）** | **新規発見 🆕** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L384), [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1604-L1607) | **環境-エージェント間の暗黙結託（Audit 違反）**: `hard_visual` のランダム配置を環境側でわざわざ `sorted(...)`（左上→右下順）に整列させ、エージェント側で `if next_cur_rc > prev_cur_rc:` の座標大小比較により `NEXT`/`PREV` を判定している。 | 環境側の `sorted()` を撤廃し、任意の空間配置でも遷移サイクルから相対順序を学習できる座標非依存オドメトリにする。 |
| **A13** | **P1（新規）** | **新規発見 🆕** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1765-L1831) | **チェックポイント保存漏れ**: `run_mtca_sleep` で生成した `_sws_schemas` および `_move_fwd_votes` / `_move_bwd_votes` が `save_checkpoint` / `load_checkpoint` に保存されず、復元後に `_sws_schemas` が空辞書 `{}` になる。 | `_sws_schemas` と行動誘導統計も JSON 状態へ完全シリアライズ・復元し、スナップショットへ含める。 |

---

## 10. Step 1〜5 既存コードの技術負債・スケール限界（`C1`〜`C7`）

凍結ファイル自体は直接書き換えず、**Step 5.5 以降の新モジュール側で解消・置換すべき既存実装の限界**：

| # | 状態（`dee523a`） | 該当箇所 | 現状の具体的な問題 | 対策・修正方法 |
|---|---|---|---|---|
| **C1** | **一部修正 △** | [core/compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py#L116-L117) → [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L435-L590) | `MultiValueCausalInducer` で多値離散カテゴリ MI（`(x > 0)` 廃止）は実装済み ✅。ただし下流の `_infer_targets_from_rules()` が依然 2 値固定（`A6` 未修正）。 | `A6`（多値ポテンシャル因子グラフ推論）まで貫通させて完了とする。 |
| **C2** | **一部修正 △** | [core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py#L60-L95) → [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L60-L188) | 日本語 CJK 対応 Unicode トークナイザと `TextEmbedderProtocol` は実装済み ✅。ただし既定は `UnicodeFallbackEmbedder`（ハッシュ）のままで実ニューラル埋め込み未接続、GraphRAG の英語 6 動詞固定も未解消。 | 軽量ニューラル埋め込み（Ollama 埋込 / `bge-small` 等）を実接続し、ハッシュはオフラインフォールバック扱いとする。 |
| **C3** | **未修正 ❌** | [core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py#L254-L268), [L336-L343](file:///D:/AI/AGI/core/provenance_rag_falsifier.py#L336-L343) | SQLite GraphRAG が `WHERE` 事前絞り込みなしで全トリプル自己結合を毎回全件スキャンしており大規模コーパスで爆発する。`sqlite3.Connection` のコンテキストマネージャも未実装。 | クエリ側エンティティによる `WHERE` 事前絞り込み（次数上限付き）＋`__enter__`/`__exit__` 対応。 |
| **C4** | **修正済み ✅** | [core/checkpoint.py](file:///D:/AI/AGI/core/checkpoint.py#L44-L53) → [core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py) | 旧 `checkpoint.py` の検証前 `pickle.loads()` 問題。 | **解消済み ✅**（`safe_checkpoint.py` 新設・Step 5.5 統合済み）。Windows `os.replace` の一時ロック向け短リトライ（`D4`）および `_sws_schemas` 保存漏れ（`A13`）のみ補完推奨。 |
| **C5** | **一部修正 △** | [core/clio_llm_prior.py](file:///D:/AI/AGI/core/clio_llm_prior.py#L122) → [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L196-L228) | `ErrorTelemetry` クラス自体は新設済み ✅。ただし実際の Ollama 推論エラー捕捉（`A11`）や `OLLAMA_HOST` 環境変数対応は未接続。 | 実 LLM 呼び出し層へ `ErrorTelemetry` を接続＋`OLLAMA_HOST` 環境変数対応。 |
| **C6** | **一部修正 △** | [world_model/factorized_rssm.py](file:///D:/AI/AGI/world_model/factorized_rssm.py#L38) → [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L284-L384) | `VisualEncoderProtocol` 抽象化は実装済み ✅。ただし `FactorizedCIBRSSM` 出力 `z_endo` が計画に未使用（`A3`）かつ高解像度/ROI エンコーダは未実装。 | まず `A3` を解消して `z_endo` を因果・計画へ実接続し、将来的に ROI クロップ・対照学習エンコーダへ差し替え可能にする。 |
| **C7** | **一部修正 △** | `D:\AI\AGI\neon-step5a-work\`（＋`neon-step3c-trial`, `neon-step4b-work`） | ルートの `HANDOVER_REPORT.md` への Step 5A/5B/5.5 反映は完了済み ✅。ただし `neon-*-work` 複製フォルダ群が依然ルートに残存している。 | 複製フォルダをアーカイブ／削除して単一 Git ブランチ運用へ完全一本化する。 |

---

## 11. ロードマップ外の基盤・評価・実世界展開課題（`G1`〜`G9`）

| # | 状態（`dee523a`） | 課題内容 | 対策方法 |
|---|---|---|---|
| **G1** | **修正済み ✅** | Git 未管理による凍結破壊リスク | `7ff2278` / `dee523a` で Git 初期化＋タグ `v0.5-step5-pass` 固定＋39 凍結無改変確認済み。 |
| **G2** | **前半済 △** | Python `3.14.5` での外部パッケージ wheel 非互換リスク | `requirements-lock-py314.txt` コミット済み ✅。Step 6B/7 の外部ソルバ（OR-Tools/Z3/Lean 4/PySR）は **Python 3.12 別 venv または CLI サブプロセス隔離呼び出し** にする。 |
| **G3** | **未解消 ❌** | 自作トイ環境偏重（Step 3c/4A/4B/5A/5B/5.5 が合成環境中心で第三者標準ベンチ未検証） | Step 5.5 P0 是正直後に第三者標準ベンチを 1 本導入（最有力：**Crafter / Craftax**；他に **ScienceWorld / ALFWorld**、**DMControl 物理シフト版**）。 |
| **G4** | **修正済み ✅** | 統計的検出力の弱さ（旧 Step は `seeds=3`、Step 3c は `seed=0`） | Step 5.5 で `seeds=5` + 95% ブートストラップ CI + `pass^3` を実装済み ✅。以降の全ベンチでも標準必須化。 |
| **G5** | **形骸化 △** | 記号接地（Vision-Language Grounding）の欠落 | `VisualGroundingAdapter` 契約＋100% 誤接地回復テストは実装済みだが、既定実装が RGB 値を読まず文字列一致のみ（`A9` 未解消）。 |
| **G6** | **修正済み ✅** | 旧 Step 1 コアの固定仮定（`_tok_to_id` 3×12 固定、`working_mem <= 8`） | `AdaptiveWorkingMemory`（可変長 32）＋ `generic_factor_state_key` を Step 5.5 で実装済み ✅。 |
| **G7** | **未解消 ❌** | 同期ターン制 `env.step()` 前提による非同期・タイムアウト・副作用・超遅延報酬への未対応 | Step 6B でタイムアウト・リトライ・安全シールド・Dry-Run/Undo を備えた **`ToolExecutionProtocol`** を独立新設する。 |
| **G8** | **未解消 ❌** | 単一 RTX 3080 での実験待ち渋滞（Step 4B 18 分・Step 3c 11 分・Step 5.5 回帰 5 分＋多シード化） | 実装中の高速スモーク（1〜2 分）と夜間・提出前フル監査を分離し、自動ランナー（`D8`）で夜間実行可能にする。 |
| **G9** | **未解消 ❌** | 最初に実戦投入して外部評価を得るキラーユースケース（現実ドメイン 1 本）が未定 | Step 5.5 P0 是正後に ①検証付きコード/最適化、②異常数式化＋決定実験、③強 LLM 内包プレイテストゲーム/視覚反証スライド のいずれか 1 本へ絞る。 |

---

## 12. さらに深いアルゴリズム・運用・セキュリティ盲点と「増やすべき仕組み」（`D1`〜`D8`）

これまでの議論や仕様書でまだ明文化されていなかった、実戦化・長期運用で必ず踏む 8 つの盲点：

| # | 領域 | 盲点・リスクの内容 | 具体的な対策・増やすべき仕組み |
|---|---|---|---|
| **D1** | **確率的環境耐性** | 現行 Step 1〜5.5 は（Noisy-TV 以外は）状態遷移も `PROBE` もほぼ **100% 決定的**。実世界で「正しい行動でも 15% で接触不良・誤観測が起きる」場合、1〜2 回の失敗で `falsified=True` 固定する現行 CLIO 反証は**真の仮説まで誤棄却（False Falsification）して詰む**。 | 「永久封印」ではなく、確率的ノイズ率 $\epsilon$ を考慮したソフト棄却＋時間減衰／再検証（Soft Revival）を導入し、**10〜20% の確率的遷移／観測ノイズ下での反証テスト**を追加する。 |
| **D2** | **初見罠の事前回避** | 現行 `HardSafetyShield` は「何が危険かを学習した後」は `TrapRate == 0%` にできるが、**未知環境で最初に 1 回罠を踏む前のゼロショット危険回避**が未設計。 | 警告文書・類似危険スキーマから実行前に高リスクと推定し、`ABSTAIN / 確認質問` へ逃がす **事前安全シールド（Prior-Informed Safety Shield）** を Step 6A/6B で追加。 |
| **D3** | **長期睡眠記憶の老化** | 今は 2 タスク程度の睡眠統合のみ。100 タスク・長期運用になると **①スキル数千件による検索・逆算の遅延、②古い環境のスキルが新環境を汚染（Stale Skill Pollution）** が必ず起きる。 | MTCA 睡眠に **スキーマ統合圧縮（マージ）・実績減衰による忘却（Pruning）・文脈条件付き複数レジーム分岐（Context-Gated Regime Bank）** を組み込む。 |
| **D4** | **CUDA 非決定性 ＆ Windows I/O** | CUDA 並列計算の丸め揺らぎで同一シード再現性が崩れ得る。また Windows の `os.replace()` はウイルス対策ソフト等の瞬間ロックで稀に `PermissionError` を送出する。 | 監査モードでの決定論フラグ明示、および [core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py#L70) の `os.replace` へ数回の短スリープリトライ（Exponential Backoff）を追加。 |
| **D5** | **Step 6B サンドボックス境界** | 生成コードや外部ソルバを単なる `subprocess + timeout` で動かすと、**ホストファイル破壊・環境変数（API キー）漏洩・外部通信・OOM によるホスト巻き添え**を防げない。 | Step 6B 隔離ワーカーは **OS レベル隔離（Docker / WSL2 / Windows Job Object：ネットワーク遮断・メモリ/CPU 上限・専用一時ディレクトリ限定・環境変数全クリア）** を必須要件にする。 |
| **D6** | **強い外部ベースライン比較** | 自作アブレーションだけに勝っても、外部から「弱い対照群に勝っているだけ」と評価されやすい。 | Step 5.5 直後の外部ベンチ（`G3`）や Step 6B/7 で、**標準強ベースライン（DreamerV3 相当、標準 ReAct＋強 LLM、標準 PPO/SAC、標準 PySR 単体）** と同一計算予算で直接対決する。 |
| **D7** | **可観測性・層別責任帰属** | 5 層が同時稼働する Step 5.5 以降、失敗時に「知覚・接地・RAG・因果・計画・シールドのどこが壊れたか」の切り分けが困難になる。 | 各ステップの内部状態（`VFE`, `System1/2`, `grounding_priors`, `retrieved_docs`, `shield_intervened`, `last_error`）を JSONL 構造化トレースで出力し、失敗エピソードの **層別責任帰属レポート** を自動集計する軽量ロガーを常設する。 |
| **D8** | **増やすべき運用・検証 3 点** | ①Step 2b 保留の **本物 `MiniGrid-ObstructedMaze-1Dlhb-v0`（`2.1%`）** の伏線回収が未完了。<br>②手動コマンド羅列による監査漏れリスク。<br>③過去の崩壊パターンの体系的回帰管理不足。 | ①**`ObstructedMaze-1Dlhb-v0` の Step 5A 回帰突破検証**（`2.1% → >= 70%`）を追加。<br>②**ワンコマンド統合監査ランナー（`audit/run_all_audits.py --mode fast\|full`）** を新設。<br>③一度起きた失敗モードを集約する **失敗事例回帰バンク（`audit/test_failure_regression_bank.py`）** を常設。 |

---

## 13. タイミング別の実行チェックリスト ＆ 最終改訂ロードマップ

### Step 5.5 P0/P1 是正チェックリスト（全件是正・再監査 `PASS` ✅）
- [x] **`G1` / `G2`前半 / `G4` / `G6` / `C4` / `A1` / `A10` 完了**: Git＋凍結 39/39 無改変・`requirements-lock-py314.txt`・`safe_checkpoint.py`・`seeds=5`+95% CI+`pass^3`・`AdaptiveWorkingMemory`・`CausalRuleNode` 引数修正・`hard_visual` 追加＆輝度閾値修正・`HANDOVER_REPORT.md` 同期
- [x] **`A2`〜`A6` & `A12`（P0 Audit 違反 6 件の完全是正）**: ①`ablation_no_cib` の人工ハンデ撤廃＆統一 EFE 化（`A2`）、②RGB 色定数直書き廃止＆`FactorizedCIBRSSM` `z_endo` の計画実接続（`A3`）、③`task_a`/`task_b`/`task_ab_compose` 文字列直書き＆`info["task_id"]` 依存の撤廃（`A4`）、④正規表現ブラックリスト事前棄却の撤廃（`A5`）、⑤`_infer_targets_from_rules()` 多値カテゴリ対応＋実測 Wilson LCB `OperatorSchema`（`A6`）、⑥環境 `hard_visual` の `sorted()` と座標大小比較 `>` 忖度の撤廃（`A12`）
- [x] **`S1`〜`S5`（環境抜け道＆仕様整合）**: `PROBE` 部分オラクル封鎖・`DISARM` 端末限定＆誤起動再武装・50/50 メタデータ極性＋ステルス型インジェクション・順序非依存指紋・`SPEC_STEP55.md` を `safe_checkpoint.py` へ統一
- [x] **`A7`〜`A9`, `A11`, `A13`, `C2`, `C3`, `C7`, `D4`, `D7`（P1 バグ・清掃・運用）**: `recency` 日付単位ズレ修正（`A7`）・`hazard_block_learned` 反映（`A8`）・RGB 接地実実装（`A9`）・`--live-ollama` 実 `CLIOLanguagePrior` 接続（`A11`, `LiveLLMCalls=17`）・`_sws_skill_bank`/`OperatorSchema` 等 ckpt 完全保存（`A13`）・`OllamaNeuralEmbedder`/`IndexedEntityRelationGraph`（`C2`/`C3`）・`neon-*-work` 複製削除（`C7`）・CUDA 決定論＆Windows `os.replace` リトライ（`D4`）・JSONL 層別トレース出力（`D7`）

### Step 5.5 是正完了直後に実施する橋頭堡
- [x] **`D8①` 伏線回収（完了 ✅）**: [core/compound_hierarchical_planner.py](file:///D:/AI/AGI/core/compound_hierarchical_planner.py) で本物 `MiniGrid-ObstructedMaze-1Dlhb-v0` を **`98.8%`**（標準・`--shuffle-actions` 双方, `pass^3=96.0%`, 凍結 39/39 無改変, 57/57 PASS）で突破・`MultiRoom-N6` 非劣化確認済み
- [x] **`G3` / `D6` 外部実証（完了・`CONDITIONAL PASS` ✅）**: 公式第三者 **`crafter 1.8.3`** 5 シード比較で **`neuro_aif_crafter` (`2.04%` shuffled / `1.69%` std, `pass^3(>=4)=20.0%/6.7%`)** が `ppo_cnn` (`1.55%/1.68%`)・`dyna_wm_dqn` (`0.95%/1.17%`)・`random` (`1.27%/1.17%`) を全指標 1 位で上回り 4/4 PASS（95% CI 重複の視覚分散低減は継続課題）
- [x] **`D1` 確率的ノイズ耐性検証（完了 ✅）**: `slip=0.20, obs_glitch=0.15` 5 シードで **`soft_revival 87.8% [83.9%, 91.7%]` vs `hard_seal 63.3% [56.7%, 70.0%]` (+24.5%・CI 非重複, `Trap=0.0%`, `InjRej=98.9%`)**
- [x] **`D8②③` 運用基盤（完了 ✅）**: [audit/run_all_audits.py](file:///D:/AI/AGI/audit/run_all_audits.py)（`--mode fast|full|frozen`, `--json-report`）と [audit/test_failure_regression_bank.py](file:///D:/AI/AGI/audit/test_failure_regression_bank.py)（`REG-01`〜`REG-09`, 全 12 スイート 66/66 PASS）を常設
- [x] **`G9` 出口決定（完了 ✅）**: **① 隔離サンドボックス検証・反証付きコード／最適化エージェント** を第 1 主軸（v1）とし、`6A(共通ToM/選好/安全) → 6B(①) → 7(②数式法則発見) → 6C(③視覚/プレイテスト反証)` の **①→②→③ 階層複合** を正式採用

### 最終改訂ロードマップ全体像

| フェーズ | 主な内容 | 状態・備考 |
|---|---|---|
| **Step 1〜5** | 離散因果・階層計画・生 RGB CIB-RSSM・CLIO-LLM 反証・連続物理適応 MPPI・AND/OR 複合因果・出典付き RAG 反証 | **実装完了 ✅**（`7ff2278`・39 凍結ファイル無改変確認済み） |
| **Step 5.5（横串統合ゲート）** | RGB CIB＋多値 AND/OR 複合因果＋記号接地＋多言語/意味 RAG＋`safe_checkpoint`＋MTCA 睡眠＋System 1/2＋`HardSafetyShield` の**単一エージェント統合** | **P0/P1 全件是正・再監査 `PASS` ✅**（`d281abd`, `v0.55-step55-hardened-pass`, 54/54 PASS・5 シード `100.0%`・`LiveLLM=17`） |
| **Step 5.5 直後ゲート** | ①実 `ObstructedMaze-1Dlhb-v0` 伏線回収（**`D8①` 完了 ✅ `98.8%`**）、②確率的ノイズ耐性（**`D1` 完了 ✅ `87.8% vs 63.3%`**）、③統合監査ランナー＆失敗回帰バンク（**`D8②③` 完了 ✅ 66/66 PASS**）、④第三者公式 Crafter＋強ベースライン比較（**`G3/D6` 完了 ✅ `2.04%` 1 位・4/4 PASS**）、⑤キラーユースケース選定（**`G9` 完了 ✅ ①主軸の①→②→③階層複合**） | **5/5 全項目完了 ✅ → Step 6A 着手** |
| **Step 6（拡張）** | **6A（完了 ✅ `Coop/S2/Abst=100%, D2Trap=0%`）**: ToM（最小質問 EFE・`ABSTAIN` 棄権・事前安全シールド `D2`・**ユーザー選好 $p_{\text{goal}}$ 推定と睡眠永続化**）<br>**6B（完了 ✅・主軸出口 ① `Opt/Code/RH=100%, SilWrng=0.0% [制約+Obj], 300変数負荷PASS, OptIt -33%, D3 0.067ms/汚染0%`）**: OS 隔離 `ToolExecutionProtocol`（`G7`/`D5`：Win32 Job Object・dunder 遮断・厳格ホワイトリスト保護・秘密隔離・Python 層ソケット遮断・Undo）＋**実 OR-Tools 9.15 / Z3 5.4.1 二重反証（Py3.13 `.venv_solvers` 隔離 `G2`）**＋**提案器抽象化（A）**＋**検証済みスキル構造 RAG（B）**＋**実行誘導型反証探索（C）**＋長期睡眠圧縮/忘却（`D3`）<br>**6C（完了 ✅・実用ショーケース ③）**: 同一提案器ワンショット vs NEURO-AIF 反証・ToM 選好ループ（実 RGB レンダリング＋WCAG 2.1 スライド反証：`欠陥 0% vs 97.5%`, `好み 100%` ＋ 自動プレイテスト Flow 帯ゲーム反証：`詰み 0% vs 55%`, `Flow 92.5% vs 17.5%`） | **6A・6B・6C 全 `PASS` ✅** |
| **Step 7（新設・フロンティア）** | 系統的異常残差からの**新状態変数・保存量・数式法則の自律発見**（5-fold CV 外生分離＋EBIC/MDL シンボリック回帰＋SVD 保存量＋文脈条件付き複数レジーム保持 `D3`）＋ **全分散法則 EFE 決定実験による理論置換**（Law / Variable Hold-out） | **完了 `PASS` ✅**（5 シード標準/置換 `ExactRec=100%`, `OOD -99.6%/-99.7% vs MLP`, `Trials 2.40 vs 10.00`, 保存量/切替 `100%`） |
