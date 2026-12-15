# Neuro Implementation Specification (`.ai/SPEC.md`)

## 1. 環境制約
- **OS / Shell**: Windows x64 / PowerShell（本環境は Windows PowerShell 5.1 `powershell.exe`。`pwsh` 未導入時は `powershell -ExecutionPolicy Bypass -File` を使用）。
- **Python / Test**: Python 3.14（`C:\Python314\python.exe`、`python -m pytest`）、隔離ソルバ環境 `.venv_solvers`（Z3 / OR-Tools）。
- **ローカル GPU 制約**: NVIDIA GeForce RTX 3080（物理 10 GB VRAM）。**ピーク VRAM 上限 5,632 MiB（5.5 GiB）厳守**。
- **外部検証環境**: Google Colab T4 互換性を前提（軽量モデル・標準 PyTorch 構成、長時間学習や本番ベンチはローカルで自動実行しない）。
- **永続化規約**: `pickle` / `torch.save` / `torch.load` 禁止。重みは `safetensors`、状態・ログは JSON のみ使用。

## 2. 主要モジュール構成
- `world_model/`: Neuro 世界モデル本体
  - `factorized_rssm.py`: `FactorizedCIBRSSM`（64x64 RGB → 離散内生状態 `z_endo` + 連続外生状態 `z_exo`、`compute_cib_rssm_loss`）
  - `latent_efe_heads.py`: `LatentEFEHeads`（内生状態のみからの Reward / Continue / Value / Policy ヘッド）
  - `continuous_mpc.py`: 連続制御 MPC
- `core/`: 階層プランナ・反証器・OS 隔離プロトコル（`tool_execution_protocol.py` 等）
- `rsi/`: 自己改変エンジン・概念圧縮・ローカル LoRA 基盤・不変憲法
- `m2_hyper_rsi/`: 2 階自己改変（Hyper-RSI）実験群
- `audit/`: 不変資産・凍結ファイル検証スイート
- `tests/`: 軽量スモーク・単体検証（デフォルト `tests/test_smoke.py`）

## 3. 変更禁止・不可侵制約
- **凍結 39 ファイル**: `git diff v0.5-step5-pass == 0` を厳守（Step 1〜5B 凍結資産）。
- **不変 3 ファイル**: `rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py` の変更禁止。
- **凍結データ・マニフェスト**: `data/external_benchmarks/manifest_r2*.json`, `data/r2f_compositional_spec/` 封鎖 Hold-out 等を改変・参照漏洩させない。
- **旧資産隔離**: `app/` への機能追加および `app/` からの依存禁止。
- **実行制約**: 本番学習・長時間ベンチマークの無断実行禁止。変更後は `.ai/verify.ps1` で軽量検証のみ実施する。

## 4. 棄却済みアプローチ
<!-- 人間が追記するためのセクション -->
