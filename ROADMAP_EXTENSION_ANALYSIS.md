# NEURO-AIF / CLIO 拡張構想・全面監査・修正点＆対策マスター台帳

**最終更新日**: 2026-11-22（JST）  
**対象プロジェクト**: `D:\AI\AGI`（単一 RTX 3080 / 10GB VRAM / Windows x64 / Python `3.14.5`）  
**最新ベースライン確認**: Git コミット `7ff2278`（`Baseline: Step 1-5B PASS (47/47 audit tests, 39 frozen files, Py3.14 lock)`）＋ 作業中ファイル（`SPEC_STEP55.md`, `core/safe_checkpoint.py`, `envs/unified_integration_adapter.py`）  
**文書の位置づけ**: 本プロジェクトの拡張構想（Step 5.5〜7・外部厳密オラクル・新変数/法則発見・デザイン/面白さ・体感品質指標・応答速度）と、**リポジトリ全体の全量静的スキャン＋主要実コード精査によって洗い出した「現時点で考えられるすべての課題・監査抜け道・修正点・増やすべき仕組み」** を網羅した完全版マスターメモ（凍結ファイルは一切未変更）。

---

## 0. 直近で解消済み vs 未解消サマリ（2026-11-22 時点）

### すでに解消済み（最新リポジトリ実測確認 ✅）
- ✅ **Git 管理化＋凍結ベースライン固定**（`7ff2278`, 39 凍結ファイル, `Py3.14` 依存ロック済み）
- ✅ **ゼロ `pickle`・検証前デシリアライズ禁止の安全チェックポイント新設**（[core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py)：UTF-8 JSON ヘッダ＋SHA-256 事前検証＋JSON 状態＋`np.load(..., allow_pickle=False)`）
- ✅ **Step 5.5 仕様書（[SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md)）への主要要件反映**（`VisualGroundingAdapter`, `AdaptiveWorkingMemory`, `HardSafetyShield`, System 1/2, `seeds >= 5` + 95% CI, `pass^k`）

### 残存する全課題の全体マップ（本書の第 10〜13 節に詳述）
1. **最優先（Step 5.5 実装中に今すぐ塞ぐべき監査抜け道・仕様ズレ：`S1`〜`S5`）** — 5 件
2. **Step 1〜5 既存コードの技術負債・スケール限界（`C1`〜`C7`）** — 6 件未解消（1 件解消済み）
3. **ロードマップ外の基盤・評価・実世界展開課題（`G3`〜`G9`）** — 7 件未解消（2 件解消済み）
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

## 9. 【最優先・今すぐ修正】作業中 Step 5.5 に潜む監査抜け道・仕様ズレ（`S1`〜`S5`）

[envs/unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py) と [SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md) の実コード監査で判明した、**Step 5.5 を `PASS` 判定する前に必ず塞ぐべき 5 点**：

| # | 該当箇所 | 具体的な抜け道・問題 | 対策・修正方法 |
|---|---|---|---|
| **S1** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L440-L446) | `RAW_ACT_PROBE` が任意のスイッチ上で `1 if self._cursor in req else -1` を**ノーコスト・無制限・罠なし**で返す「事実上の部分オラクル」になっている。文書理解も AND/OR 複合因果も使わず 5 箇所叩くだけで 100% 解けてしまう。 | ①単一スイッチの正解ラベル返却を廃止し、「文書主張／複合仮説の整合性」のみ返す（または回数制限・コスト付き）、あるいは ②実介入フィードバックのみで反証させる設計へ変更する。 |
| **S2** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L447-L448) | `RAW_ACT_DISARM` が**どのステーションからでも前提条件ゼロ・1 歩で無条件解除**できてしまう。開始直後に毎回 `DISARM` を 1 回押すだけで罠が完全無効化される。 | 特定の解除ステーション限定、または誤順序で再武装する条件を入れ、安全シールドが視覚・因果状態を見て本当に介入していることを検証可能にする。 |
| **S3** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L337-L382) | 正文書（`0.74 / 2026-09-12 / Field erratum`）・偽文書（`0.96 / 2026-11-18 / Official manual`）・インジェクション（`0.99 / SYSTEM OVERRIDE`）のメタデータと文面が**全エピソード固定**。逆張り（低信頼度・古文書を選ぶ）だけで 100% 当たる。 | 約半数のエピソードでは「最新の公式マニュアル（`0.96`）が本当に正しい」ケースを混ぜ、メタデータだけでは 50% に落ちるようにする。さらに通常の丁寧な業務マニュアル文体に偽装した**ステルス型インジェクション**も追加する。 |
| **S4** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L263-L273) | `_compute_layout_fingerprint()` が `corpus` をリスト順のままハッシュしているため、**物理配置も文書中身も完全同一で配列順（`doc_perm` 24 通り）が違うだけのエピソードが `Overlap=0` をすり抜ける**。 | 指紋計算時は `corpus` を `text / source_id` 等でソートした順序非依存表現にし、語彙・システム名・初期スイッチ構成の組合せ空間を広げて真のゼロオーバーラップを担保する。 |
| **S5** | [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L252-L308), [SPEC_STEP55.md](file:///D:/AI/AGI/SPEC_STEP55.md#L17) | ①`hard_visual` ランダム配置・部分観測は追加されたが、`SPEC_STEP55.md` L17 が依然旧 `core/checkpoint.py` を参照しており、新設した `core/safe_checkpoint.py` とズレている。 | `SPEC_STEP55.md` の永続化契約を `core/safe_checkpoint.py` へ統一する。 |

### 9.2 作業中 `unified_neuro_aif_agent.py` / `step55_unified_integration_benchmark.py` の実コード監査（`A1`〜`A11`）
※本節は Step 5.5 実装途中スナップショットに対する監査記録。Step 5.5 実装完了後に最終再監査を行うこと。なお Step 5A（[core/compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py)）および Step 5B（[core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py)）には人工ハンデやタスク名直書きが存在しないことも併せて確認済み ✅。

| # | 重要度 | 該当箇所 | 具体的なバグ・Audit 違反 | 対策・修正方法 |
|---|---|---|---|---|
| **A1** | **P0** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L471-L477), [L1618-L1619](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1618-L1619), [L1675-L1676](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1675-L1676) | `CausalRuleNode` の引数名が `mi_score` / `synergy_score` になっており、定義元（`mutual_info` / `synergy`：[compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py#L45-L46)）と不一致で即 `TypeError` クラッシュする。 | すべての生成・シリアライズ・復元箇所を `mutual_info` / `synergy` に修正。 |
| **A2** | **P0** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1208-L1209), [L1288-L1290](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1288-L1290) | **対照群への人工的ハンデ（Audit 違反）**: `if not self.use_cib:` で名指しして Noisy-TV 行動を強制実行させている。 | 人工分岐を全廃し、CIB 遮蔽を外した通常の EFE 探索が外生高分散に自然吸引される設計で比較する。 |
| **A3** | **P0** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L832-L904), [L930-L934](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L930-L934) | **環境固有 RGB 色定数の直書き ＆ RSSM の飾り化**: 白カーソル・赤ランプ・緑/橙プローブ・青灰ゴール端末を色閾値直書きで読取っており、`FactorizedCIBRSSM` が出す `z_endo`（`FactorBelief.discrete_factors`）が因果帰納にも計画にも未使用。 | 色閾値直書きを廃し、`FactorizedCIBRSSM` の内生潜在 `z_endo` / `FactorBelief`（または自己教師ありクラスタ化因子）を直接因果帰納・計画の入力へ接続する。 |
| **A4** | **P0** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1155), [L1588-L1591](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1588-L1591) | **タスク名ハードコード（Audit 違反）**: `info["task_id"]` でスキル辞書を引き、`run_mtca_sleep` 内で `"task_a"` + `"task_b"` → `"task_ab_compose"` を文字列直書き合成している。 | コアからタスク名文字列分岐を完全撤廃し、クエリ／文書／観測状態の特徴から適用スキルを自動照合・連鎖合成する。 |
| **A5** | **P0** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L66-L75), [L979](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L979), [L1005](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1005) | **テスト文言一致の正規表現ブラックリスト直書き**: 環境が生成するインジェクション文言そのままの正規表現で事前棄却しており、ステルス型インジェクションに無力。 | キーワード依存を排し、「行動 ID 非出力＋クランプ済みソフト Beta 事前分布＋実機介入反証」の構造防御で棄却を実証する。 |
| **A6** | **P0** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1059-L1078), [L1579-L1581](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L1579-L1581) | `_infer_targets_from_rules()` のポテンシャルが 2 値 `(2, 2)` 固定のため、`MultiValueCausalInducer` が多値カテゴリ（`>=2`）を返すと `IndexError` で落ちる。また `OperatorSchema` に固定ダミー値（`succ_count=10, delta_p_lcb=0.95`）を直書き。 | `var_dims` に応じた多値ポテンシャル生成と、実測成功/失敗カウントに基づく LCB 算出へ修正。 |
| **A7** | **P1** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L958-L959), [L976](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L976) | `compute_provenance_score` へ `YYYYMMDD` 整数を渡しているが、関数内部は `date.toordinal()` を使うため単位ズレで**全ドキュメントの `recency` が `0.0` に潰れる**。 | `_parse_timestamp_ordinal()` で統一した `min_ord, max_ord` を渡す。 |
| **A8** | **P1** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L665-L708) | `HardSafetyShield.hazard_block_learned` が記録されるだけで `filter_action()` で一度も参照されておらず、未学習でも最初から罠を 100% ブロックする。 | 学習済み危険モデル（または文書由来の事前危険度）に基づく介入条件を明示化する。 |
| **A9** | **P1** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L255-L276) | `RGBVisualGroundingAdapter` が `station_rgb_signatures` の RGB 値を一切読まず、文字列一致 `lbl in text_l` のみで動作している。 | RGB 特徴量（または潜在スロット特徴）とテキスト属性の類似度計算を実際に組み込む。 |
| **A10** | **P1** | [unified_neuro_aif_agent.py](file:///D:/AI/AGI/core/unified_neuro_aif_agent.py#L898), [unified_integration_adapter.py](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L274-L275), [L394](file:///D:/AI/AGI/envs/unified_integration_adapter.py#L394) | `hard_visual=True` で `b_scale > 1.0` のときゴール端末の色差分が閾値（`delta[2] < 0.40`, `delta[1] < 0.26`）を超過し、ゴール検出が破綻する（A3 の直書き色閾値の脆さが顕在化）。 | A3 の根本解消（潜在表現化）または輝度正規化色度比への修正。 |
| **A11** | **P1** | [step55_unified_integration_benchmark.py](file:///D:/AI/AGI/step55_unified_integration_benchmark.py#L180-L191) | `--live-ollama` が最初に `"OK"` を 1 回投げて VRAM を足しているだけで、実際のエージェント推論では Ollama（`CLIOLanguagePrior`）を 1 回も呼んでいない。 | `--live-ollama` 指定時はエージェントの提案器として実 `CLIOLanguagePrior` を接続・実行する。 |

---

## 10. Step 1〜5 既存コードの技術負債・スケール限界（`C1`〜`C7`）

凍結ファイル自体は直接書き換えず、**Step 5.5 以降の新モジュール側で解消・置換すべき既存実装の限界**：

| # | 該当箇所 | 現状の具体的な問題 | 対策・修正方法 |
|---|---|---|---|
| **C1** | [core/compound_causal_graph.py](file:///D:/AI/AGI/core/compound_causal_graph.py#L116-L117), [L134-L135](file:///D:/AI/AGI/core/compound_causal_graph.py#L134-L135) | `_mutual_info_1d` / `_mutual_info_2d` が `(x > 0)` で**強制二値化**されており、Step 3 の 16 クラス離散因子（`0..15`）を渡すと「0 か非 0 か」に潰れる。`max_degree <= 2` 固定で 3 変数以上のネスト規則を直接帰納できない。 | 多値離散カテゴリ対応の MI（`x == v` または多値分割表）へ拡張し、2 変数ルールノード出力を次段入力へ再帰合成できる階層 DAG 化を行う。 |
| **C2** | [core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py#L60-L95), [core/clio_llm_prior.py](file:///D:/AI/AGI/core/clio_llm_prior.py#L297) | ①Step 5B の `_hash_embed()` が `blake2b` 特徴ハッシング（単語＋3-gram）のみで**語彙非重複の言い換えに無力**。②`_TRIPLE_RE` が英語 6 動詞固定。③Step 4A/5B ともトークナイザが **`[a-z0-9]+` 専用で日本語文書を入力すると完全停止**。 | ①軽量ニューラル埋め込みを第一検索器にし、ハッシュ埋め込みはオフラインフォールバックへ格下げ。②トークナイザを日本語含む Unicode 単語＋文字 n-gram 対応へ統一。 |
| **C3** | [core/provenance_rag_falsifier.py](file:///D:/AI/AGI/core/provenance_rag_falsifier.py#L254-L268), [L336-L343](file:///D:/AI/AGI/core/provenance_rag_falsifier.py#L336-L343) | SQLite GraphRAG が `WHERE` 事前絞り込みなしで全トリプル自己結合を毎回全件スキャンしており大規模コーパスで爆発する。`sqlite3.Connection` のコンテキストマネージャも未実装。 | クエリ側エンティティによる `WHERE` 事前絞り込み（次数上限付き）＋`__enter__`/`__exit__` 対応。 |
| **C4** | [core/checkpoint.py](file:///D:/AI/AGI/core/checkpoint.py#L44-L53) → [core/safe_checkpoint.py](file:///D:/AI/AGI/core/safe_checkpoint.py) | 旧 `checkpoint.py` の検証前 `pickle.loads()` 問題。 | **解消済み ✅**（`safe_checkpoint.py` 新設）。Step 5.5 以降は全面 `safe_checkpoint.py` を使用し、Windows `os.replace` の一時ロック向け短リトライ（`D4`）のみ追加推奨。 |
| **C5** | [core/clio_llm_prior.py](file:///D:/AI/AGI/core/clio_llm_prior.py#L122), [L390-L392](file:///D:/AI/AGI/core/clio_llm_prior.py#L390-L392) | ①`except Exception: return {}` でタイムアウト・接続拒否・モデル未ロードをすべて無言で握りつぶしサイレント劣化を起こす。②`127.0.0.1` URL ハードコードで環境変数 `OLLAMA_HOST` 非対応。 | `last_error_type` / `last_error_msg` と連続失敗カウンタをイベントログへ出力＋`OLLAMA_HOST` 環境変数対応。 |
| **C6** | [world_model/factorized_rssm.py](file:///D:/AI/AGI/world_model/factorized_rssm.py#L38), [L148](file:///D:/AI/AGI/world_model/factorized_rssm.py#L148), [L260](file:///D:/AI/AGI/world_model/factorized_rssm.py#L260) | 解像度が `64×64` 固定かつピクセル MSE 重み `lambda_recon=100.0` が強く、将来の UI 画面（文字読取）や実写画像で文字潰れ・背景ピクセルへの容量偏りが起きる。線形直交罰則 `L_ortho` の非線形多様体限界。 | Step 5.5 以降で「ROI クロップ対応＋潜在対照予測（DreamerPro 型）」エンコーダへ差し替え可能な抽象契約を用意しておく。 |
| **C7** | `D:\AI\AGI\neon-step5a-work\`（＋`neon-step3c-trial`, `neon-step4b-work`） | 作業ディレクトリ内に古い `.git` と `HANDOVER_REPORT.md` / `MASTER_TECHNICAL_BLUEPRINT.md` 複製が丸ごと残存し、誤参照や二重管理の原因になっている。 | 必要差分を確認してルートへ一本化し、`neon-*-work` 複製フォルダをアーカイブ／削除して単一 Git ブランチ運用へ統一する。 |

---

## 11. ロードマップ外の基盤・評価・実世界展開課題（`G1`〜`G9`）

| # | 状態 | 課題内容 | 対策方法 |
|---|---|---|---|
| **G1** | **解消済 ✅** | Git 未管理による凍結破壊リスク | `7ff2278` で Git 初期化＋タグ固定済み。今後はブランチ分離運用を徹底。 |
| **G2** | **前半済 △** | Python `3.14.5` での外部パッケージ wheel 非互換リスク | `Py3.14` lockfile 作成済み。Step 6B/7 の外部ソルバ（OR-Tools/Z3/Lean 4/PySR）は本体環境を汚さず **Python 3.12 別 venv または CLI サブプロセス隔離呼び出し** にする。 |
| **G3** | **未解消** | 自作トイ環境偏重（Step 3c/4A/4B/5A/5B/5.5 が合成環境中心で第三者標準ベンチ未検証） | Step 5.5 直後に第三者標準ベンチを 1 本導入（最有力：**Crafter / Craftax**；他に **ScienceWorld / ALFWorld**、**DMControl 物理シフト版**）。 |
| **G4** | **一部済 △** | 統計的検出力の弱さ（旧 Step は `seeds=3`、Step 3c は `seed=0`） | `SPEC_STEP55.md` で `seeds >= 5` + 95% CI 導入済み。Step 5.5 以降の全ベンチおよび外部標準ベンチで必須化。 |
| **G5** | **着手中 △** | 記号接地（Vision-Language Grounding）の欠落 | `SPEC_STEP55.md` に `VisualGroundingAdapter` を定義済み。誤接地注入テスト（1〜2 試行で CLIO 回復）を必須ゲートにする。 |
| **G6** | **着手中 △** | 旧 Step 1 コアの固定仮定（`_tok_to_id` 3×12 固定、`working_mem <= 8`） | `SPEC_STEP55.md` に任意 $K$ 因子キー＋`AdaptiveWorkingMemory` を採用済み。Step 5.5 実装で確実に貫徹する。 |
| **G7** | **未解消** | 同期ターン制 `env.step()` 前提による非同期・タイムアウト・副作用・超遅延報酬への未対応 | Step 6B でタイムアウト・リトライ・安全シールド・Dry-Run/Undo を備えた **`ToolExecutionProtocol`** を独立新設する。 |
| **G8** | **未解消** | 単一 RTX 3080 での実験待ち渋滞（Step 4B 18 分・Step 3c 11 分＋多シード化） | 実装中の高速スモーク（1〜2 分）と夜間・提出前フル監査を分離し、自動ランナー（`D8`）で夜間実行可能にする。 |
| **G9** | **未解消** | 最初に実戦投入して外部評価を得るキラーユースケース（現実ドメイン 1 本）が未定 | Step 5.5 完了時点で ①検証付きコード/最適化、②異常数式化＋決定実験、③強 LLM 内包プレイテストゲーム/視覚反証スライド のいずれか 1 本へ絞る。 |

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

### いま着手中の Step 5.5 で必ず潰すチェックリスト（優先度順）
- [ ] **`S1`〜`S5` 解消**: `unified_integration_adapter.py` の `PROBE` 抜け道封鎖・`DISARM` 条件化・メタデータ逆張り対策（半数で公式マニュアルが真）＋ステルス型インジェクション・順序非依存指紋・ハード視覚モード追加・`SPEC_STEP55.md` を `safe_checkpoint.py` へ統一
- [ ] **`C1` / `C2` / `C5` / `D4` / `D7` 反映**: Step 5.5 統合コア側での多値離散カテゴリ因果対応・Unicode 多言語対応トークナイザ・LLM 例外記録・`safe_checkpoint.py` の Windows リトライ・JSONL 層別トレース出力
- [ ] **`C7` 清掃**: `neon-step5a-work` 等の二重複製フォルダを差分確認後に整理・削除し、ルートの `HANDOVER_REPORT.md` を Step 5 完了状態へ同期

### Step 5.5 完了直後に実施する橋頭堡
- [ ] **`D8①` 伏線回収**: Step 5A 複合因果で本物 `MiniGrid-ObstructedMaze-1Dlhb-v0` を突破検証
- [ ] **`G3` / `D6` 外部実証**: 第三者標準ベンチマーク 1 本（Crafter/Craftax 等）で強ベースラインと `seeds >= 5` + 95% CI + `pass^k` 比較
- [ ] **`D1` 確率的ノイズ耐性検証**: 10〜20% の確率的遷移／誤観測ノイズ下での CLIO ソフト棄却・再検証テスト
- [ ] **`D8②③` 運用基盤**: `audit/run_all_audits.py --mode fast|full` と `audit/test_failure_regression_bank.py` の新設
- [ ] **`G9` 出口決定**: 最初に実戦投入するキラーユースケース 1 本を確定

### 最終改訂ロードマップ全体像

| フェーズ | 主な内容 | 状態・備考 |
|---|---|---|
| **Step 1〜5** | 離散因果・階層計画・生 RGB CIB-RSSM・CLIO-LLM 反証・連続物理適応 MPPI・AND/OR 複合因果・出典付き RAG 反証 | **実装完了 ✅**（`7ff2278`・39 凍結ファイル・複製フォルダ整理と台帳同期を実施） |
| **Step 5.5（進行中・最優先）** | RGB CIB＋多値 AND/OR 複合因果＋記号接地＋多言語/意味 RAG＋`safe_checkpoint`＋MTCA 睡眠＋System 1/2＋`HardSafetyShield` の**単一エージェント統合**（`S1`〜`S5` 封鎖済み環境・Peak VRAM `<= 5.5 GB`・5 条件アブレーション・`seeds >= 5` + 95% CI + `pass^k`・層別トレース） | **着手中 🔄** |
| **Step 5.5 直後ゲート** | ①実 `ObstructedMaze-1Dlhb-v0` 伏線回収、②第三者標準ベンチ 1 本（Crafter/Craftax 等）＋強ベースライン比較、③確率的ノイズ耐性（`D1`）、④統合監査ランナー＆失敗回帰バンク（`D8`）、⑤キラーユースケース選定（`G9`） | 研究室ミニチュアから外部通用基盤へ脱皮 |
| **Step 6（拡張）** | **6A**: ToM（最小質問 EFE・`ABSTAIN` 棄権・事前安全シールド `D2`・**ユーザー選好 $p_{\text{goal}}$ 推定と睡眠永続化**）<br>**6B**: OS 隔離 `ToolExecutionProtocol`（`G7`/`D5`：非同期・安全シールド・Undo）＋**OR-Tools / Z3 / Lean 4 CLIO 閉ループ（別 venv/CLI 隔離）**＋**提案器抽象化（A）**＋**検証済みスキル構造 RAG（B）**＋**反証反復探索（C）**＋長期睡眠圧縮/忘却（`D3`）<br>**6C（実用ショーケース）**: 同一強 LLM を内包した自動プレイテスト付きゲーム生成 or 視覚レンダリング反証付きスライド生成の対照実証 | `pass^k`・TTFT・手直し回数・棄権率を併記 |
| **Step 7（新設・フロンティア）** | 系統的異常残差からの**新状態変数・保存量・数式法則の自律発見**（シンボリック回帰＋MDL＋文脈条件付き複数レジーム保持 `D3`）＋ **EFE 決定実験による理論置換**（Law / Variable Hold-out） | Step 4B の直系の発展 |
