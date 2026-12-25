# Neuro Implementation Specification (`.ai/SPEC.md`)

## 1. 環境制約
- **OS / Shell**: Windows x64 / PowerShell（本環境は Windows PowerShell 5.1 `powershell.exe`。`pwsh` 未導入時は `powershell -ExecutionPolicy Bypass -File` を使用）。
- **Python / Test**: Python 3.14（`C:\Python314\python.exe`、`python -m pytest`）、隔離ソルバ環境 `.venv_solvers`（Z3 / OR-Tools）。
- **ローカル GPU 制約**: NVIDIA GeForce RTX 3080（物理 10 GB VRAM）。**ピーク VRAM 上限 5,632 MiB（5.5 GiB）厳守**（`SPEC_NEURO_RSI.md §3.1` 既承認例外：凍結 4-bit NF4 推論専用［`torch.no_grad()`, `batch_size=1`, 勾配・オプティマイザ状態ゼロ］に限り `Peak Process Allocated <= 6,912 MiB`, `Peak GPU Total <= 9,216 MiB`, `Pre-run Idle <= 1,500 MiB` を適用。学習・LoRA・一般推論への緩和は禁止）。
- **外部検証環境**: Google Colab T4 互換性を前提（軽量モデル・標準 PyTorch 構成、長時間学習や本番ベンチはローカルで自動実行しない）。
- **永続化規約**: `pickle` / `torch.save` / `torch.load` 禁止。重みは `safetensors`、状態・ログは JSON のみ使用。

## 2. 主要モジュール構成
- `world_model/`: Neuro 世界モデル本体
  - `factorized_rssm.py`: `FactorizedCIBRSSM`（64x64 RGB → 離散内生状態 `z_endo` + 連続外生状態 `z_exo`、`compute_cib_rssm_loss`）
  - `latent_efe_heads.py`: `LatentEFEHeads`（内生状態のみからの Reward / Continue / Value / Policy ヘッド）
  - `continuous_mpc.py`: 連続制御 MPC
- `core/`: 階層プランナ・反証器・OS 隔離プロトコル（`tool_execution_protocol.py` 等）
- `rsi/`: 自己改変エンジン・概念圧縮・ローカル LoRA 基盤・不変憲法
- `hyper_rsi/`（Phase M2 現役クリーンルーム）: 真の 2 階再帰自己改善コア（`specs/RFC_M2_TRUE_2ND_ORDER_META_RSI.md` 準拠。旧 `m2_hyper_rsi/`・`ulla/m2_v6_*` 非依存）
- `m2_hyper_rsi/`（隔離済み）: 旧 2 階自己改変（Hyper-RSI）実験群（`archive/m2_legacy_v2_to_v15/m2_hyper_rsi/` へ物理隔離済み）
- `audit/`: 不変資産・凍結ファイル検証スイート
- `tests/`: 軽量スモーク・単体検証（デフォルト `tests/test_smoke.py`）

## 3. 変更禁止・不可侵制約
- **凍結 39 ファイル**: `git diff v0.5-step5-pass == 0` を厳守（Step 1〜5B 凍結資産）。
- **不変 3 ファイル**: `rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py` の変更禁止。
- **凍結データ・マニフェスト**: `data/external_benchmarks/manifest_r2*.json`, `data/r2f_compositional_spec/` 封鎖 Hold-out 等を改変・参照漏洩させない。
- **旧資産隔離**: `app/` への機能追加および `app/` からの依存禁止。
- **実行制約**: 本番学習・長時間ベンチマークの無断実行禁止。変更後は `.ai/verify.ps1` で軽量検証のみ実施する。

## 4. 棄却済みアプローチ
- **旧 M2-v2〜v15（固定 IR / LLM ハイブリッド探索）**：`G-M2-3 = FAIL`（`holm_p = 0.5726`、切詰率 `10.54%`）により `STOP・PIVOT` 確定（`archive/m2_legacy_v2_to_v15/` へ隔離済み）。
- **無制限な非破壊的 append-only 蓄積**：冗長・偽モジュールの堆積で劣化するため棄却。機能的非破壊 × 3 段階ライフサイクル（Tentative → Protected → Consolidation/Pruning）を必須化。
- **結晶化モジュールの連続 Softmax 重み平均**：Stage 0 v1 で 0/5 敗北し、非線形合成を破壊することを実証済み。離散競合選択を必須化。
- **ULLA の KP 単独非 BP 路線・`m2_sidecar` の外付け `d_in <= 64` 枠組み・および旧 `ulla/m2_v6_*` 統一コア路線**：`ulla/m2_v6_*` 系統は 1 階オンライン最適化への逸脱と `v6.2` 0/4 敗北により終了・凍結（`AUDIT_LOG_NEURO_RSI.md` §5.97 `STOP / PIVOT`、`ulla/gate.py` は不可侵凍結維持）。Phase M2 は `specs/RFC_M2_TRUE_2ND_ORDER_META_RSI.md` に基づく `hyper_rsi/` クリーンルーム（4 原始プリミティブ不変憲法ハーネス × 3 エントリポイント自由 `hyper_agent.py`）へ完全移行する。
