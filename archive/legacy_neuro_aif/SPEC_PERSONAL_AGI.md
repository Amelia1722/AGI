# SPEC_PERSONAL_AGI.md — Personal AGI CLI Environment (`clio`) Master Architecture

## 1. North-Star Goal Charter
Build a daily-usable, local-first **Personal AGI CLI Environment (`scripts/clio.py`, `app/`)** on top of the verified NEURO-AIF / CLIO engines (Step 1–7 + Step 6C) **without modifying ANY of the 39 frozen Step 1–5B files**:
- **Absolute Foundation (`A`)**: Execution-verified, zero-hallucination reliability via OS-isolated sandboxing (`ToolExecutionProtocol`), real OR-Tools/Z3 Dual-Falsification, provenance/contradiction web & local RAG, and deterministic visual/playtest checks.
- **Surpassing Raw LLMs (`C` + `D`)**:
  - **Self-Growing Personal Memory (`C`)**: Persistent personal taste & UX preference memory ($p_{\text{user}}$) fused with market/public trend signals ($p_{\text{trend}}$), plus `D3` MTCA sleep skill promotion (System 1 fast-path acceleration) via zero-pickle `safe_checkpoint.py`.
  - **Autonomous Exploration & Uncertain Factor Improvement (`B` + `D`)**: 3-layer improvement loop for subjective/uncertain qualities (design aesthetics, game feel, control responsiveness, UX pacing):
    1. *Layer 1 (Hard Deterministic Falsification)*: 0% overlap/overflow/soft-lock/crash, WCAG 2.1 `>= 4.5`.
    2. *Layer 2 (Quantitative Proxies + Local VLM Critique)*: Whitespace balance, visual hierarchy, unfair death rate, Flow-Band Learning Progress, and local `qwen3-vl:4b-instruct` visual critique.
    3. *Layer 3 (Human-in-the-Loop EFE Calibration)*: Minimal-question high-VoI A/B preference queries updating $p_{\text{user}}$ rapidly across sessions.
- **Hybrid Multi-Brain `ProposerRouter`**:
  - Fast local Ollama (`qwen3.5:4b` System 1 / `qwen3.5:9b` System 2 / `qwen3-vl:4b-instruct` Vision)
  - Official installed CLIs under user's own legitimate subscription/login (`codex`, `gemini` / `agy`, optional `claude` disabled by default unless user enables) + optional official APIs.
  - Zero unofficial web scraping, zero credential/cookie extraction, zero CAPTCHA bypass.
- **Fast Verified Web Knowledge Source**:
  - Low-latency public search/Wikipedia retrieval piped directly into Step 5B provenance & contradiction falsification (and $p_{\text{trend}}$ extraction).

## 2. Milestones
- **Milestone 1 (This Release)**: Complete CLI (`scripts/clio.py`), `ProposerRouter`, `WebKnowledgeFalsifier`, `DualPreferenceUXMemory` (Design + UX/Game-Feel ToM + Trend blend + `D3` Sleep), `PersonalAGIOrchestrator` connecting all Step 5B/6A/6B/6C/7 engines, and `audit/test_personal_agi_m1.py`.
- **Milestone 2**: Autonomous end-to-end playable HTML5/Canvas game & interactive deck studio with headless playtesting, local `qwen3-vl` visual critique loop, and 1-command `/open` browser play/preview.
- **Milestone 3**: Automatic System 1 skill promotion from verified runs, full multi-tool chained workflows, and daily-driver polish.
