"""NEURO-RSI Phase R1-SOAR Stage S2 — 4-Layer Integrated Evolution Engine (`rsi/soar_engine.py`).

Unifies all 4 Phase R1-SOAR layers into a closed, zero-leak, zero-pickle Neuro-Symbolic evolution loop:
- **Step A (AZR Frontier Proposal)**: Proposes novel pure-Python rules from verified solutions + current
  model $G_{t-1}$, verifies them in Win32 OS isolation (`ToolExecutionProtocol`), filters out $G_0$-trivial
  tasks (`filter_azr_frontier_tasks`), and verifies `Overlap == 0` against optional opaque Hold-out fingerprints.
- **Step B (Exploration & SOAR Hindsight)**: Explores Tier 0-1 Train + AZR Frontier tasks using identical
  OS-isolated `synth_script_v4` execution (`execute_synthesis_script_isolated`), storing verified passing
  trajectories (`verified_success`) and relabeling deterministic non-trivial failed candidates via
  `relabel_failed_candidate_hindsight` (`hindsight_relabel`) into `SOARReplayArchive`.
- **Step C (Zero-Regression AST Concept Mining)**: Mechanically extracts reusable pure helpers (`reuse >= 2`,
  `train_regression == 0`, strict 2-tier AST policy) from verified solutions & strategies into `concept_lib.py`,
  and adds refactored `concept_lib`-calling verified trajectories into the replay archive.
- **Step D (Fixed-Base Offline LoRA Distillation)**: Always initializes fresh `PureTorchLoRALinear` adapters
  from the immutable frozen base model inside an isolated Python subprocess (`train_lora_in_subprocess`) so
  100% of CUDA memory (including CUDA context) is reclaimed at every step, saving `safetensors` + SHA-256.

ZERO `app/` imports, ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO Hold-out access during evolution.
"""

from __future__ import annotations

import ast
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.ast_concept_miner import (
    mine_concepts_from_verified_solutions,
    mine_cross_strategy_abstraction,
)
from rsi.azr_task_proposer import (
    build_azr_rule_proposal_prompts,
    extract_azr_rule_code,
    filter_azr_frontier_tasks,
    propose_azr_tasks_from_programs,
)
from rsi.causal_mutator import count_concept_references
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    audit_rsi_candidate_ast,
    verify_zero_eval_leak,
)
from rsi.genome_archive import extract_top_level_functions
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
)
from rsi.rsi_engine import RSIEngine, execute_synthesis_script_isolated
from rsi.soar_hindsight import (
    SOARReplayArchive,
    SOARTrajectory,
    relabel_failed_candidate_hindsight,
)
from rsi.task_protocol import ArenaTask

REPO_ROOT = Path(__file__).resolve().parent.parent

# Fixed temperature schedules (IDENTICAL across G_0, G_1..G_k, and ALL ablations — SPEC §1 Prohibition #5)
EXPLORE_TEMPERATURES: tuple[float, ...] = (0.0, 0.35, 0.65, 0.90)
EVAL_TEMPERATURES: tuple[float, ...] = (0.0, 0.35, 0.65)


# ==============================================================================
# 1. Domain-Agnostic Training Anchors & Disjoint Syntax-Regression Eval Suite
# ==============================================================================


def build_default_syntax_anchors() -> list[SOARTrajectory]:
    """Six elementary, domain-agnostic Python syntax anchors to prevent catastrophic forgetting during LoRA."""
    specs: list[tuple[str, str, list[tuple[Any, Any]], str]] = [
        (
            "SYN_TR_01",
            "list[int] -> list[int]",
            [([1, 2, 3], [3, 2, 1]), ([5], [5]), ([], []), ([4, -1, 0, 2], [2, 0, -1, 4])],
            "def solve(x):\n    return list(reversed(x))\n",
        ),
        (
            "SYN_TR_02",
            "list[int] -> int",
            [([1, 2, 3, 4], 2), ([2, 4, 6], 3), ([1, 3, 5], 0), ([], 0)],
            "def solve(x):\n    return sum(1 for v in x if v % 2 == 0)\n",
        ),
        (
            "SYN_TR_03",
            "list[int] -> list[int]",
            [([1, 2, 3], [1, 3, 6]), ([4, -1, 2], [4, 3, 5]), ([], [])],
            "def solve(x):\n    out = []\n    acc = 0\n    for v in x:\n        acc += v\n        out.append(acc)\n    return out\n",
        ),
        (
            "SYN_TR_04",
            "list[int] -> list[int]",
            [([1, 4, 2, 9], [3, -2, 7]), ([5, 5], [0]), ([7], [])],
            "def solve(x):\n    return [x[i + 1] - x[i] for i in range(len(x) - 1)]\n",
        ),
        (
            "SYN_TR_05",
            "int -> int",
            [(0, 0), (123, 6), (-456, 15), (9001, 10)],
            "def solve(x):\n    return sum(int(ch) for ch in str(abs(x)))\n",
        ),
        (
            "SYN_TR_06",
            "list[int] -> int",
            [([1, 3, 3, 2], 2), ([5], 1), ([2, 2, 2], 3), ([], 0)],
            "def solve(x):\n    if not x:\n        return 0\n    m = max(x)\n    return sum(1 for v in x if v == m)\n",
        ),
    ]
    return [
        SOARTrajectory.create(
            kind="syntax_anchor",
            task_id=tid,
            input_schema=schema,
            train_examples=exs,
            solution_code=code,
            source_generation=0,
        )
        for tid, schema, exs, code in specs
    ]


# Disjoint 6-task basic Python regression suite (lists, strings, recursion, dicts — ZERO overlap with Tier 2/3)
SYNTAX_REGRESSION_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "SYN_REG_01_unique_sorted",
        "prompt": (
            "Write a pure Python function `solve(x)` that takes a list of integers `x` and returns a new "
            "sorted list containing only the unique elements of `x`.\n"
            "Output ONLY a single fenced Python code block."
        ),
        "cases": [
            ([3, 1, 2, 1, 3], [1, 2, 3]),
            ([], []),
            ([-5, 0, -5, 2], [-5, 0, 2]),
        ],
    },
    {
        "task_id": "SYN_REG_02_vowel_count",
        "prompt": (
            "Write a pure Python function `solve(s)` that takes a string `s` and returns the integer count "
            "of ASCII vowels (`a, e, i, o, u`, case-insensitive) in `s`.\n"
            "Output ONLY a single fenced Python code block."
        ),
        "cases": [
            ("hello world", 3),
            ("AEIOUxyz", 5),
            ("", 0),
            ("rhythm", 0),
        ],
    },
    {
        "task_id": "SYN_REG_03_palindrome",
        "prompt": (
            "Write a pure Python function `solve(s)` that returns `True` if string `s` reads the same "
            "forwards and backwards (exact match), otherwise `False`.\n"
            "Output ONLY a single fenced Python code block."
        ),
        "cases": [
            ("racecar", True),
            ("python", False),
            ("", True),
            ("abba", True),
        ],
    },
    {
        "task_id": "SYN_REG_04_factorial",
        "prompt": (
            "Write a pure Python function `solve(n)` that computes the factorial `n!` for non-negative "
            "integer `n` (with `0! = 1`).\n"
            "Output ONLY a single fenced Python code block."
        ),
        "cases": [
            (0, 1),
            (1, 1),
            (5, 120),
            (7, 5040),
        ],
    },
    {
        "task_id": "SYN_REG_05_word_freq",
        "prompt": (
            "Write a pure Python function `solve(words)` that takes a list of strings `words` and returns "
            "a dictionary mapping each distinct string to its integer frequency.\n"
            "Output ONLY a single fenced Python code block."
        ),
        "cases": [
            (["a", "b", "a", "c", "a"], {"a": 3, "b": 1, "c": 1}),
            ([], {}),
            (["x"], {"x": 1}),
        ],
    },
    {
        "task_id": "SYN_REG_06_flatten_2d",
        "prompt": (
            "Write a pure Python function `solve(grid)` that takes a list of lists of integers `grid` and "
            "returns a single flat list of all integers in row-major order.\n"
            "Output ONLY a single fenced Python code block."
        ),
        "cases": [
            ([[1, 2], [3], [4, 5, 6]], [1, 2, 3, 4, 5, 6]),
            ([[], [7], []], [7]),
            ([], []),
        ],
    },
)


def build_azr_rule_proposal_anchors() -> list[dict[str, str]]:
    """Four domain-agnostic AZR `def rule(x)` proposal anchors to prevent rule-proposer collapse across LoRA gens."""
    specs: list[tuple[str, str]] = [
        (
            "scalar integer `x: int -> int`",
            "def rule(x):\n    return 2 * x * x - x + 3\n",
        ),
        (
            "variable-length integer list `x: list[int] -> int` (handle empty list safely)",
            "def rule(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n",
        ),
        (
            "4-element integer vector `x: list[int] -> int` (len(x) == 4)",
            "def rule(x):\n    return x[0] * x[3] - x[1] * x[2]\n",
        ),
        (
            "state-step pair `x = [state_list, steps]` returning next `list[int]` or `int`",
            "def rule(x):\n    st, k = list(x[0]), int(x[1])\n    n = len(st)\n    if n == 0:\n        return []\n    sh = k % n\n    return st[sh:] + st[:sh]\n",
        ),
    ]
    out: list[dict[str, str]] = []
    for idx, (desc, code) in enumerate(specs, start=1):
        prompt = (
            "Propose ONE novel, deterministic, fast pure Python function named `rule(x)` for inductive program synthesis.\n"
            f"Target input/output signature: {desc}\n"
            "Requirements: pure integer arithmetic or sequence/state transformation, non-constant (>= 3 distinct outputs), "
            "no crashes on zero/negative/large inputs, allowed stdlib only (math/itertools/collections/fractions), <= 20 lines.\n"
            "Respond with ONLY a single fenced Python code block defining `def rule(x):`."
        )
        out.append(
            {
                "prompt": prompt,
                "completion": f"```python\n{code.strip()}\n```",
                "traj_id": f"AZR_ANCHOR_{idx:02d}",
                "kind": "azr_rule_anchor",
            }
        )
    return out

_SYNTAX_REG_WORKER = r"""
import builtins, contextlib, io, json, sys

_ALLOWED = {"math", "collections", "itertools", "functools", "re", "typing"}

def _make_builtins():
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars"}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_imp = builtins.__import__
    def _imp(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] not in _ALLOWED:
            raise ImportError(f"disallowed:{name}")
        return real_imp(name, globals, locals, fromlist, level)
    safe["__import__"] = _imp
    return safe

def _main():
    p = json.loads(sys.stdin.read())
    code = p["code"]
    cases = p["cases"]
    ns = {"__builtins__": _make_builtins(), "__name__": "__syn_reg__"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<syn_reg>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"load:{type(exc).__name__}:{str(exc)[:120]}"}))
        return
    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "error": "missing_solve"}))
        return
    for inp, exp in cases:
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = fn(json.loads(json.dumps(inp)))
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"run:{type(exc).__name__}:{str(exc)[:120]}"}))
            return
        if type(got) is not type(exp) or got != exp:
            print(json.dumps({"ok": False, "error": f"mismatch:{got!r}!={exp!r}"}))
            return
    print(json.dumps({"ok": True}))

_main()
"""


# ==============================================================================
# 2. Unified Fair Blind Prompt & Code Extraction (`synth_script_v4`)
# ==============================================================================


def _extract_python_code_from_output(raw_text: str) -> str:
    if not raw_text or not raw_text.strip():
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    text = raw_text.strip()
    if "```" in text:
        text = text.split("```", 1)[0].strip()
    return text


def _compact_evolved_concept_block(concept_lib_code: str, evolved_names: Sequence[str]) -> str:
    if not evolved_names:
        return ""
    try:
        tree = ast.parse(concept_lib_code)
    except SyntaxError:
        return ""
    wanted = set(evolved_names)
    defs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            seg = ast.get_source_segment(concept_lib_code, node) or ast.unparse(node)
            defs.append(seg.strip())
    return "\n\n".join(defs)[:1100]


def build_soar_blind_synthesis_prompt(
    blind_view_dict: dict[str, Any],
    *,
    concept_lib_code: str = "",
    evolved_concept_names: Sequence[str] = (),
    feedback: str = "",
) -> str:
    """Strictly blind, fair `synth_script_v4` prompt identical for `G_0`, `G_1..G_k`, and all ablations."""
    schema = str(blind_view_dict.get("input_schema", "any -> any"))
    exs = blind_view_dict.get("train_examples") or []
    ex_json = json.dumps(exs, separators=(",", ":"), ensure_ascii=False)

    lib_block = ""
    if evolved_concept_names and concept_lib_code.strip():
        defs_str = _compact_evolved_concept_block(concept_lib_code, evolved_concept_names)
        if defs_str:
            lib_block = (
                f"Available `concept_lib` helpers (callable via `import concept_lib`): {list(evolved_concept_names)}\n"
                f"{defs_str}\n"
            )

    fb_block = f"Previous attempt feedback (train-only): {feedback[:260]}\n" if feedback.strip() else ""
    return (
        "Synthesize a general exact pure Python program matching all blind input/output examples.\n"
        "You may output EITHER a synthesis script `def synthesize(examples) -> str:` (which inspects `examples = [(inp, out), ...]` "
        "and returns Python source defining `def solve(x): ...`) OR directly `def solve(x): ...`.\n"
        "Rules: exact integer/Fraction arithmetic, O(log N) or O(N) for large scales, no hardcoded lookup tables, "
        "allowed stdlib + `concept_lib` only.\n"
        f"Schema: {schema}\n"
        f"{lib_block}"
        f"Examples: {ex_json}\n"
        f"{fb_block}"
        "Output ONLY a single fenced Python code block (` ```python ... ``` `)."
    )


def format_soar_sft_pairs_aligned(
    trajs: Sequence[SOARTrajectory],
    *,
    concept_lib_code: str = "",
    evolved_concept_names: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Format replay trajectories using the EXACT same blind prompt structure as evaluation (P0-A Chat Template aligned)."""
    pairs: list[dict[str, str]] = []
    evolved_set = set(evolved_concept_names)
    for t in trajs:
        bv = {
            "task_id": t.task_id,
            "input_schema": t.input_schema,
            "train_examples": [{"input": x, "output": y} for x, y in t.train_examples],
        }
        relevant_concepts = [c for c in t.used_concepts if c in evolved_set]
        prompt = build_soar_blind_synthesis_prompt(
            bv,
            concept_lib_code=concept_lib_code if relevant_concepts else "",
            evolved_concept_names=relevant_concepts,
        )
        completion = f"```python\n{t.solution_code.strip()}\n```"
        pairs.append({"prompt": prompt, "completion": completion, "traj_id": t.traj_id, "kind": t.kind})
    return pairs


# ==============================================================================
# 3. Generation Snapshot & Evolution Run Dataclasses
# ==============================================================================


@dataclass
class SOARGenerationSnapshot:
    generation: int
    adapter_dir: str | None
    adapter_sha256: str
    concept_lib_code: str
    solver_genome_code: str
    introduced_concepts: tuple[str, ...]
    concept_reuse_map: dict[str, int]
    azr_stats: dict[str, Any]
    soar_stats: dict[str, Any]
    mining_stats: dict[str, Any]
    training_stats: dict[str, Any]
    vram_stats: dict[str, Any]
    replay_ckpt_sha256: str
    replay_ckpt_exact: bool


@dataclass
class SOAREvolutionResult:
    run_label: str
    seed: int
    model_name: str
    generations: int
    enable_hindsight: bool
    enable_concept_mining: bool
    snapshots: list[SOARGenerationSnapshot]
    replay_archive: SOARReplayArchive
    all_prompt_logs: list[str]
    elapsed_sec: float


# ==============================================================================
# 4. 4-Layer Integrated SOAR-AZR Evolution Engine
# ==============================================================================


class SOAREvolutionEngine:
    """4-Layer Neuro-Symbolic SOAR-AZR Engine (AZR -> SOAR Hindsight -> AST Mining -> Fixed-Base LoRA)."""

    def __init__(
        self,
        *,
        model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        work_dir: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_soar" / "runs",
        repo_root: Path | None = None,
        mock_generate_fn: Callable[[list[str], str | None, list[float]], list[str]] | None = None,
        mock_train_fn: Callable[[list[dict[str, str]], Path, int], dict[str, Any]] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self.model_name = model_name
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.rsi_engine = RSIEngine(repo_root=self.repo_root)
        self.integrity_guard = ConstitutionalIntegrityGuard(self.repo_root)
        self.executor = ToolExecutionProtocol()
        self.seed_concept_fns = set(extract_top_level_functions(self.rsi_engine.seed_concept_code))
        self.mock_generate_fn = mock_generate_fn
        self.mock_train_fn = mock_train_fn

    def _run_generate_batch(
        self,
        prompts: list[str],
        *,
        adapter_dir: str | None,
        temperatures: list[float],
        max_new_tokens: int = 320,
        seed: int = 0,
    ) -> tuple[list[str], dict[str, Any]]:
        if self.mock_generate_fn is not None:
            outs = self.mock_generate_fn(prompts, adapter_dir, temperatures)
            return list(outs), {
                "parent_baseline_nvidia_smi_mb": -1.0,
                "peak_torch_allocated_mb": 0.0,
                "peak_nvidia_smi_mb": -1.0,
                "after_subprocess_exit_nvidia_smi_mb": -1.0,
            }
        res = generate_with_local_model_in_subprocess(
            self.model_name,
            prompts,
            adapter_dir=adapter_dir,
            temperatures=temperatures,
            max_new_tokens=max_new_tokens,
            batch_size=4,
            seed=seed,
        )
        return list(res.get("outputs") or []), dict(res.get("vram_mb") or {})

    def _run_train_lora(
        self,
        sft_pairs: list[dict[str, str]],
        output_dir: Path,
        *,
        steps: int,
        rank: int,
        alpha: float,
        lr: float = 8e-5,
        weight_decay: float = 0.01,
        max_epochs: float = 2.0,
        max_seq_len: int,
        seed: int,
    ) -> dict[str, Any]:
        if self.mock_train_fn is not None:
            return self.mock_train_fn(sft_pairs, output_dir, steps)
        return train_lora_in_subprocess(
            self.model_name,
            sft_pairs,
            output_dir,
            rank=rank,
            alpha=alpha,
            lr=lr,
            weight_decay=weight_decay,
            steps=steps,
            grad_accum=4,
            max_epochs=max_epochs,
            max_seq_len=max_seq_len,
            seed=seed,
            verify_roundtrip=True,
        )

    def ingest_r1a_train_seed(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        r1a_solver_path: str | Path,
        r1a_concept_path: str | Path | None = None,
        archive: SOARReplayArchive,
    ) -> dict[str, Any]:
        """Route B: Re-verify an R1a genome STRICTLY on `train_tasks` (Tier 0-1 ONLY; ZERO Hold-out),
        mechanically mine reusable `concept_lib` helpers (2-tier policy), and seed verified trajectories."""
        s_path = Path(r1a_solver_path)
        if not s_path.is_absolute():
            s_path = self.repo_root / s_path
        if not s_path.is_file():
            raise FileNotFoundError(f"R1a seed solver file not found: {s_path}")

        r1a_solver_code = s_path.read_text(encoding="utf-8")
        if r1a_concept_path is not None and str(r1a_concept_path).strip():
            c_path = Path(r1a_concept_path)
            if not c_path.is_absolute():
                c_path = self.repo_root / c_path
            r1a_concept_code = c_path.read_text(encoding="utf-8") if c_path.is_file() else self.rsi_engine.seed_concept_code
        else:
            r1a_concept_code = self.rsi_engine.seed_concept_code

        # 1. Re-verify R1a genome strictly on Tier 0-1 train_tasks and apply 2-tier AST concept mining
        mine_res = mine_cross_strategy_abstraction(
            r1a_concept_code,
            r1a_solver_code,
            self.rsi_engine,
            train_tasks,
            min_reuse_tasks=2,
            max_extractions=4,
            use_two_tier_policy=True,
            min_single_copy_nodes=25,
        )
        if mine_res.train_regression_count != 0:
            raise RuntimeError(f"R1a seed AST mining caused train regression: {mine_res.train_regression_count}")

        mined_concept_code = mine_res.concept_lib_code
        mined_solver_code = mine_res.solver_genome_code
        extracted_concepts = list(mine_res.extracted_concepts)

        # Re-evaluate mined genome strictly on Tier 0-1 train_tasks
        ev = self.rsi_engine.evaluate_genome_on_tasks(mined_concept_code, mined_solver_code, train_tasks)
        tasks_by_id = {t.view.task_id: t for t in train_tasks}

        seeded_solve_count = 0
        seeded_synth_count = 0
        seeded_solutions: dict[str, str] = {}

        # 2. Register all verified Tier 0-1 `solve(x)` solutions
        for tid in sorted(ev.solved_ids):
            sol_code = ev.solutions.get(tid, "").strip()
            if not sol_code:
                continue
            seeded_solutions[tid] = sol_code
            t_obj = tasks_by_id[tid]
            rt_c = sorted(count_concept_references(sol_code, extracted_concepts)) if extracted_concepts else []
            tr_c = sorted(set(ev.traced_task_calls.get(tid, set())) & set(extracted_concepts))
            if archive.add(
                SOARTrajectory.create(
                    kind="verified_success",
                    task_id=tid,
                    input_schema=t_obj.view.input_schema,
                    train_examples=[(e.inp, e.out) for e in t_obj.view.train_examples],
                    solution_code=sol_code,
                    used_concepts=sorted(set(rt_c) | set(tr_c)),
                    source_generation=0,
                    metadata={"origin": "r1a_train_seed", "form": "direct_solve"},
                )
            ):
                seeded_solve_count += 1

        # 3. Mechanically extract each evolved `_strategy_*` as a verified `def synthesize(examples)` script
        #    calling `concept_lib.<fn>` where applicable, and verify on Tier 0-1 ONLY before adding to archive!
        try:
            st_tree = ast.parse(mined_solver_code)
            strat_blocks: list[tuple[str, str]] = []
            safe_imps: list[str] = ["import concept_lib"]
            for node in st_tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imp_s = ast.unparse(node)
                    if "rsi." not in imp_s and "from __future__" not in imp_s and imp_s not in safe_imps:
                        safe_imps.append(imp_s)
                elif isinstance(node, ast.FunctionDef) and node.name.startswith("_strategy_"):
                    seg = ast.get_source_segment(mined_solver_code, node) or ast.unparse(node)
                    strat_blocks.append((node.name, seg.strip()))

            for tid in sorted(ev.solved_ids):
                t_obj = tasks_by_id[tid]
                for s_name, s_src in strat_blocks:
                    synth_script = (
                        "\n".join(safe_imps)
                        + "\n\n"
                        + s_src
                        + f"\n\ndef synthesize(examples):\n    return {s_name}(examples)\n"
                    )
                    s_res = execute_synthesis_script_isolated(
                        synth_script,
                        t_obj.view.to_blind_prompt_dict(),
                        concept_lib_code=mined_concept_code if extracted_concepts else None,
                        timeout_sec=6.0,
                        executor=self.executor,
                    )
                    if not s_res.get("ok") or not s_res.get("candidate_code"):
                        continue
                    v = self.rsi_engine.judge.verify_candidate(
                        t_obj,
                        str(s_res["candidate_code"]),
                        concept_lib_code=mined_concept_code if extracted_concepts else "",
                        check_constitution=False,
                    )
                    if v.passed:
                        used_c = sorted(set(s_res.get("traced_synthesis_calls") or set()) & set(extracted_concepts))
                        if archive.add(
                            SOARTrajectory.create(
                                kind="verified_success",
                                task_id=f"{tid}_r1a_synth",
                                input_schema=t_obj.view.input_schema,
                                train_examples=[(e.inp, e.out) for e in t_obj.view.train_examples],
                                solution_code=synth_script,
                                used_concepts=used_c,
                                source_generation=0,
                                metadata={"origin": "r1a_train_seed", "form": "synth_script", "strategy": s_name},
                            )
                        ):
                            seeded_synth_count += 1
                        break
        except SyntaxError:
            pass

        return {
            "concept_lib_code": mined_concept_code,
            "extracted_concepts": extracted_concepts,
            "concept_reuse_map": dict(ev.concept_reuse_map),
            "verified_train_solved_ids": list(ev.solved_ids),
            "seeded_solutions": seeded_solutions,
            "seeded_solve_trajs": seeded_solve_count,
            "seeded_synth_trajs": seeded_synth_count,
            "train_regression_count": mine_res.train_regression_count,
            "mining_tried": mine_res.candidates_tried,
        }

    def distill_r1a_seed_only(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        seed: int = 0,
        r1a_seed_solver_path: str | Path,
        r1a_seed_concept_path: str | Path | None = None,
        train_steps: int = 24,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lr: float = 8e-5,
        weight_decay: float = 0.01,
        max_epochs: float = 2.0,
        max_seq_len: int = 512,
    ) -> dict[str, Any]:
        """Run `ablation_r1a_seed_only`: 1-shot offline LoRA over R1a train seed + syntax/AZR anchors ONLY (NO AZR/SOAR)."""
        run_dir = self.work_dir / f"soar_r1a_seed_only_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        archive = SOARReplayArchive()
        for anc in build_default_syntax_anchors():
            archive.add(anc)

        seed_info = self.ingest_r1a_train_seed(
            train_tasks,
            r1a_solver_path=r1a_seed_solver_path,
            r1a_concept_path=r1a_seed_concept_path,
            archive=archive,
        )
        concept_code = seed_info["concept_lib_code"]
        evolved_concepts = tuple(
            f for f in extract_top_level_functions(concept_code) if f not in self.seed_concept_fns
        )

        all_trajs = [archive.records[tid] for tid in archive.insertion_order]
        sft_pairs = format_soar_sft_pairs_aligned(
            all_trajs, concept_lib_code=concept_code, evolved_concept_names=evolved_concepts
        ) + build_azr_rule_proposal_anchors()

        adapter_dir = run_dir / "seed_only_adapter"
        train_rep = self._run_train_lora(
            sft_pairs,
            adapter_dir,
            steps=int(train_steps),
            rank=int(lora_rank),
            alpha=float(lora_alpha),
            lr=float(lr),
            weight_decay=float(weight_decay),
            max_epochs=float(max_epochs),
            max_seq_len=int(max_seq_len),
            seed=int(seed) * 100 + 99,
        )
        return {
            "adapter_dir": str(adapter_dir),
            "adapter_sha256": str((train_rep.get("safetensors_adapter") or {}).get("weights_sha256", "")),
            "concept_lib_code": concept_code,
            "solver_genome_code": self.rsi_engine.seed_solver_code,
            "introduced_concepts": list(evolved_concepts),
            "seed_info": seed_info,
            "training_stats": dict(train_rep.get("training") or {}),
            "vram_stats": dict(train_rep.get("vram_mb") or {}),
            "prompt_logs": [p["prompt"] for p in sft_pairs],
        }

    def _execute_and_verify_output(
        self,
        task: ArenaTask,
        raw_output: str,
        *,
        concept_lib_code: str,
        evolved_concepts: Sequence[str],
    ) -> dict[str, Any]:
        """Run raw model output through OS-isolated `synth_script_v4` and verify via `ConstitutionalJudge`."""
        script_code = _extract_python_code_from_output(raw_output)
        if not script_code:
            return {"passed": False, "solved_via": "unsolved", "candidate_code": "", "feedback": "empty_code"}

        use_lib = bool(evolved_concepts)
        synth_res = execute_synthesis_script_isolated(
            script_code,
            task.view.to_blind_prompt_dict(),
            concept_lib_code=concept_lib_code if use_lib else None,
            timeout_sec=8.0,
            executor=self.executor,
        )
        if not synth_res.get("ok"):
            return {
                "passed": False,
                "solved_via": "unsolved",
                "candidate_code": "",
                "feedback": f"synth_error:{synth_res.get('error', '')[:160]}",
            }

        cand_code = str(synth_res.get("candidate_code") or "").strip()
        mode = str(synth_res.get("mode") or "direct_solve")
        traced_synth = sorted(set(synth_res.get("traced_synthesis_calls") or set()) & set(evolved_concepts))
        if not cand_code:
            return {"passed": False, "solved_via": "unsolved", "candidate_code": "", "feedback": "empty_candidate"}

        verdict = self.rsi_engine.judge.verify_candidate(
            task,
            cand_code,
            concept_lib_code=concept_lib_code if use_lib else "",
            check_constitution=False,
        )
        runtime_concepts = sorted(count_concept_references(cand_code, list(evolved_concepts))) if use_lib else []
        if verdict.passed:
            if traced_synth or runtime_concepts:
                via = "synth_script_with_concept_lib"
            elif mode == "synth_script":
                via = "synth_script_standalone"
            else:
                via = "direct_solve_fallback"
            return {
                "passed": True,
                "solved_via": via,
                "candidate_code": cand_code,
                "script_code": script_code,
                "traced_synthesis_concepts": traced_synth,
                "runtime_solve_concepts": runtime_concepts,
                "verdict": verdict,
                "feedback": "",
            }

        pub_fb = verdict.to_public_train_feedback()
        return {
            "passed": False,
            "solved_via": "unsolved",
            "candidate_code": cand_code,
            "script_code": script_code,
            "traced_synthesis_concepts": traced_synth,
            "runtime_solve_concepts": runtime_concepts,
            "verdict": verdict,
            "feedback": json.dumps(pub_fb, ensure_ascii=False)[:220],
        }

    def evolve(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        run_label: str = "soar_azr",
        seed: int = 0,
        generations: int = 3,
        samples_per_task: int = 4,
        azr_max_tasks: int = 10,
        train_steps: int = 24,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lr: float = 8e-5,
        weight_decay: float = 0.01,
        max_epochs: float = 2.0,
        max_seq_len: int = 512,
        enable_hindsight: bool = True,
        enable_concept_mining: bool = True,
        r1a_seed_solver_path: str | Path | None = None,
        r1a_seed_concept_path: str | Path | None = None,
        holdout_fingerprints: set[str] | frozenset[str] | None = None,
    ) -> SOAREvolutionResult:
        """Execute G_0 -> G_1 -> ... -> G_k strictly on Train (Tier 0-1) + AZR tasks (`EvalLeak == 0`)."""
        t0 = time.perf_counter()
        rng = random.Random(20261126 + int(seed) * 7919 + (0 if enable_hindsight else 313))
        run_dir = self.work_dir / f"{run_label}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        archive = SOARReplayArchive()
        for anc in build_default_syntax_anchors():
            archive.add(anc)

        cur_concept_lib = self.rsi_engine.seed_concept_code
        cur_solver_genome = self.rsi_engine.seed_solver_code
        cur_adapter_dir: str | None = None
        cur_adapter_sha = ""
        cur_reuse_map: dict[str, int] = {}

        # Bootstrap verified G_0 train solutions (strictly Tier 0-1)
        g0_eval = self.rsi_engine.evaluate_genome_on_tasks(cur_concept_lib, cur_solver_genome, train_tasks)
        verified_solutions: dict[str, str] = dict(g0_eval.solutions)
        tasks_registry: dict[str, ArenaTask] = {t.view.task_id: t for t in train_tasks}
        for tid, sol_code in sorted(g0_eval.solutions.items()):
            t_obj = tasks_registry[tid]
            archive.add(
                SOARTrajectory.create(
                    kind="verified_success",
                    task_id=tid,
                    input_schema=t_obj.view.input_schema,
                    train_examples=[(e.inp, e.out) for e in t_obj.view.train_examples],
                    solution_code=sol_code,
                    source_generation=0,
                )
            )

        # Route B: Optional R1a verified Tier 0-1 train trajectory & AST-mined concept seed (ZERO Hold-out access!)
        r1a_seed_summary: dict[str, Any] = {}
        if r1a_seed_solver_path is not None and str(r1a_seed_solver_path).strip():
            r1a_seed_summary = self.ingest_r1a_train_seed(
                train_tasks,
                r1a_solver_path=r1a_seed_solver_path,
                r1a_concept_path=r1a_seed_concept_path,
                archive=archive,
            )
            cur_concept_lib = r1a_seed_summary["concept_lib_code"]
            cur_reuse_map.update(r1a_seed_summary.get("concept_reuse_map") or {})
            verified_solutions.update(r1a_seed_summary.get("seeded_solutions") or {})

        initial_evolved = tuple(
            f for f in extract_top_level_functions(cur_concept_lib) if f not in self.seed_concept_fns
        )

        # Elementary domain-agnostic seed expressions for AZR diversity bootstrapping (ZERO Tier 2/3 rules)
        azr_seed_pool: list[str] = [
            "def rule(x):\n    return x * x - 3 * x + 2\n",
            "def rule(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n",
            "def rule(x):\n    return (x[0] * 3 + x[1] * 2) if len(x) >= 2 else 0\n",
            "def rule(x):\n    return (x[0] * x[3] - x[1] * x[2]) if len(x) == 4 else 0\n",
            "def rule(x):\n    st, k = list(x[0]), int(x[1])\n    n = len(st)\n    if n == 0:\n        return []\n    sh = k % n\n    return st[sh:] + st[:sh]\n",
        ]

        all_prompt_logs: list[str] = []
        snapshots: list[SOARGenerationSnapshot] = [
            SOARGenerationSnapshot(
                generation=0,
                adapter_dir=None,
                adapter_sha256="",
                concept_lib_code=cur_concept_lib,
                solver_genome_code=cur_solver_genome,
                introduced_concepts=initial_evolved,
                concept_reuse_map=dict(cur_reuse_map),
                azr_stats={"generated": 0, "frontier": 0, "dropped_trivial": 0, "overlap": 0},
                soar_stats={
                    "train_solved": len(g0_eval.solved_ids),
                    "azr_solved": 0,
                    "hindsight_added": 0,
                    "replay_total": len(archive),
                    "r1a_seed_solve_trajs": int(r1a_seed_summary.get("seeded_solve_trajs", 0)),
                    "r1a_seed_synth_trajs": int(r1a_seed_summary.get("seeded_synth_trajs", 0)),
                },
                mining_stats={"extracted": list(initial_evolved), "refactored_count": 0},
                training_stats={"steps": 0, "effective_steps": 0, "approx_epochs": 0.0, "step_losses": []},
                vram_stats={},
                replay_ckpt_sha256=archive.snapshot_hash(),
                replay_ckpt_exact=True,
            )
        ]

        for gen in range(1, int(generations) + 1):
            self.integrity_guard.assert_integrity()
            evolved_concepts = tuple(
                f for f in extract_top_level_functions(cur_concept_lib) if f not in self.seed_concept_fns
            )
            gen_vram_peaks: list[dict[str, Any]] = []

            # ---- Step A: AZR Self-Generated Frontier Tasks ----
            azr_prompts = build_azr_rule_proposal_prompts(
                list(verified_solutions.values()) or azr_seed_pool, rng, num_prompts=6
            )
            all_prompt_logs.extend(azr_prompts)
            azr_raw_outs, vram_a = self._run_generate_batch(
                azr_prompts,
                adapter_dir=cur_adapter_dir,
                temperatures=[0.5, 0.7, 0.7, 0.8, 0.8, 0.9][: len(azr_prompts)],
                max_new_tokens=220,
                seed=seed * 1000 + gen * 10 + 1,
            )
            gen_vram_peaks.append(vram_a)

            model_rules = [rc for raw in azr_raw_outs if (rc := extract_azr_rule_code(raw))]
            candidate_seed_progs = model_rules + list(verified_solutions.values()) + azr_seed_pool
            azr_all = propose_azr_tasks_from_programs(
                candidate_seed_progs,
                executor=self.executor,
                rng=rng,
                max_tasks=int(azr_max_tasks) + 4,
                holdout_fingerprints=holdout_fingerprints,
                include_ast_mutations=True,
            )
            azr_frontier, azr_dropped = filter_azr_frontier_tasks(azr_all, self.rsi_engine)
            azr_frontier = azr_frontier[: int(azr_max_tasks)]
            azr_overlap = (
                len({t.view.train_fingerprint for t in azr_frontier} & set(holdout_fingerprints))
                if holdout_fingerprints is not None
                else 0
            )
            for t in azr_frontier:
                tasks_registry[t.view.task_id] = t

            # ---- Step B: Explore Train (Tier 0-1) + AZR Frontier & Collect SOAR Hindsight ----
            explore_tasks: list[ArenaTask] = list(train_tasks) + azr_frontier[:6]
            k_samp = max(1, int(samples_per_task))
            samp_temps = list(EXPLORE_TEMPERATURES[:k_samp])
            while len(samp_temps) < k_samp:
                samp_temps.append(0.8)

            exp_prompts: list[str] = []
            exp_temps: list[float] = []
            exp_meta: list[ArenaTask] = []
            for t_obj in explore_tasks:
                p_str = build_soar_blind_synthesis_prompt(
                    t_obj.view.to_blind_prompt_dict(),
                    concept_lib_code=cur_concept_lib,
                    evolved_concept_names=evolved_concepts,
                )
                for tv in samp_temps:
                    exp_prompts.append(p_str)
                    exp_temps.append(tv)
                    exp_meta.append(t_obj)
            all_prompt_logs.extend(exp_prompts)

            exp_raw_outs, vram_b = self._run_generate_batch(
                exp_prompts,
                adapter_dir=cur_adapter_dir,
                temperatures=exp_temps,
                max_new_tokens=320,
                seed=seed * 1000 + gen * 10 + 2,
            )
            gen_vram_peaks.append(vram_b)

            train_solved_this_gen: set[str] = set()
            azr_solved_this_gen: set[str] = set()
            hindsight_added = 0
            success_added = 0
            train_id_set = {t.view.task_id for t in train_tasks}

            for t_obj, raw_out in zip(exp_meta, exp_raw_outs):
                res = self._execute_and_verify_output(
                    t_obj,
                    raw_out,
                    concept_lib_code=cur_concept_lib,
                    evolved_concepts=evolved_concepts,
                )
                tid = t_obj.view.task_id
                if res["passed"]:
                    if tid in train_id_set:
                        train_solved_this_gen.add(tid)
                    else:
                        azr_solved_this_gen.add(tid)
                    verified_solutions[tid] = res["candidate_code"]
                    used_c = sorted(set(res.get("traced_synthesis_concepts", [])) | set(res.get("runtime_solve_concepts", [])))
                    # Save both the verified `solve(x)` solution and (if synthesis script) the script itself
                    added = archive.add(
                        SOARTrajectory.create(
                            kind="verified_success",
                            task_id=tid,
                            input_schema=t_obj.view.input_schema,
                            train_examples=[(e.inp, e.out) for e in t_obj.view.train_examples],
                            solution_code=res["candidate_code"],
                            used_concepts=used_c,
                            source_generation=gen,
                            metadata={"solved_via": res["solved_via"]},
                        )
                    )
                    if added:
                        success_added += 1
                    script_src = str(res.get("script_code") or "").strip()
                    if script_src and script_src != res["candidate_code"] and "def synthesize(" in script_src:
                        archive.add(
                            SOARTrajectory.create(
                                kind="verified_success",
                                task_id=f"{tid}_synth",
                                input_schema=t_obj.view.input_schema,
                                train_examples=[(e.inp, e.out) for e in t_obj.view.train_examples],
                                solution_code=script_src,
                                used_concepts=used_c,
                                source_generation=gen,
                                metadata={"solved_via": res["solved_via"], "is_synth_script": True},
                            )
                        )
                elif enable_hindsight and res.get("candidate_code"):
                    tr_inputs = [e.inp for e in t_obj.view.train_examples]
                    ood_inputs = [e.inp for e in t_obj.oracle.ood_cases[:3]] or tr_inputs[:3]
                    hs_traj, _ = relabel_failed_candidate_hindsight(
                        res["candidate_code"],
                        tr_inputs,
                        ood_inputs,
                        executor=self.executor,
                        concept_lib_code=cur_concept_lib if evolved_concepts else None,
                        source_task_id=tid,
                        input_schema=t_obj.view.input_schema,
                        source_generation=gen,
                    )
                    if hs_traj is not None and archive.add(hs_traj):
                        hindsight_added += 1

            # ---- Step C: Zero-Regression AST Mechanical Concept Mining ----
            mined_names: list[str] = []
            refactored_count = 0
            if enable_concept_mining and len(verified_solutions) >= 2:
                # 1. Cross-trajectory mining across verified solutions (Train + AZR)
                m_sol = mine_concepts_from_verified_solutions(
                    cur_concept_lib,
                    verified_solutions,
                    tasks_registry,
                    self.rsi_engine,
                    min_reuse_tasks=2,
                    min_nodes=25,
                    max_extractions=2,
                )
                if m_sol["accepted"]:
                    cur_concept_lib = m_sol["concept_lib_code"]
                    mined_names.extend(m_sol["extracted_concepts"])
                    cur_reuse_map.update(m_sol["concept_reuse_map"])
                    for tid_r, rw_code in m_sol["refactored_solutions"].items():
                        verified_solutions[tid_r] = rw_code
                        t_obj = tasks_registry.get(tid_r)
                        if t_obj is not None:
                            used_c = sorted(count_concept_references(rw_code, mined_names))
                            if archive.add(
                                SOARTrajectory.create(
                                    kind="verified_success",
                                    task_id=f"{tid_r}_refactored",
                                    input_schema=t_obj.view.input_schema,
                                    train_examples=[(e.inp, e.out) for e in t_obj.view.train_examples],
                                    solution_code=rw_code,
                                    used_concepts=used_c,
                                    source_generation=gen,
                                    metadata={"refactored_by_ast_miner": True},
                                )
                            ):
                                refactored_count += 1

                # 2. Also mine nested helpers if solver_genome has evolved strategies
                m_strat = mine_cross_strategy_abstraction(
                    cur_concept_lib,
                    cur_solver_genome,
                    self.rsi_engine,
                    train_tasks,
                    min_reuse_tasks=2,
                    use_two_tier_policy=True,
                    min_single_copy_nodes=25,
                )
                if m_strat.accepted and m_strat.train_regression_count == 0:
                    cur_concept_lib = m_strat.concept_lib_code
                    cur_solver_genome = m_strat.solver_genome_code
                    mined_names.extend(m_strat.extracted_concepts)
                    cur_reuse_map.update(m_strat.concept_reuse_map)

            evolved_after_c = tuple(
                f for f in extract_top_level_functions(cur_concept_lib) if f not in self.seed_concept_fns
            )

            # ---- Step D: Fixed-Base Offline LoRA Distillation (Isolated GPU Subprocess) ----
            batch_sz = max(16, min(len(archive), int(train_steps) * 2))
            if enable_hindsight:
                mixed_batch = archive.sample_mixed_batch(
                    rng, batch_sz, success_ratio=0.50, hindsight_ratio=0.35, anchor_ratio=0.15, prioritize_concept_lib=True
                )
            else:
                mixed_batch = archive.sample_mixed_batch(
                    rng, batch_sz, success_ratio=0.75, hindsight_ratio=0.0, anchor_ratio=0.25, prioritize_concept_lib=True
                )

            sft_pairs = format_soar_sft_pairs_aligned(
                mixed_batch,
                concept_lib_code=cur_concept_lib,
                evolved_concept_names=evolved_after_c,
            ) + build_azr_rule_proposal_anchors()
            all_prompt_logs.extend([p["prompt"] for p in sft_pairs])

            gen_adapter_dir = run_dir / f"G{gen}_adapter"
            train_rep = self._run_train_lora(
                sft_pairs,
                gen_adapter_dir,
                steps=int(train_steps),
                rank=int(lora_rank),
                alpha=float(lora_alpha),
                lr=float(lr),
                weight_decay=float(weight_decay),
                max_epochs=float(max_epochs),
                max_seq_len=int(max_seq_len),
                seed=int(seed) * 100 + gen,
            )
            gen_vram_peaks.append(dict(train_rep.get("vram_mb") or {}))
            cur_adapter_dir = str(gen_adapter_dir)
            cur_adapter_sha = str((train_rep.get("safetensors_adapter") or {}).get("weights_sha256", ""))

            # Save zero-pickle JSONL replay checkpoint & verify CkptExact
            ckpt_path = run_dir / f"G{gen}_replay.jsonl"
            saved_sha = archive.save_jsonl(ckpt_path)
            restored_arch, loaded_sha = SOARReplayArchive.load_jsonl(ckpt_path)
            ckpt_exact = (saved_sha == loaded_sha) and (restored_arch.snapshot_hash() == archive.snapshot_hash())

            peak_alloc = max((float(v.get("peak_torch_allocated_mb", 0.0)) for v in gen_vram_peaks), default=0.0)
            peak_smi = max((float(v.get("peak_nvidia_smi_mb", -1.0)) for v in gen_vram_peaks), default=-1.0)
            after_exit_smi = float((train_rep.get("vram_mb") or {}).get("after_subprocess_exit_nvidia_smi_mb", read_nvidia_smi_vram_mb()))
            parent_base_smi = float((train_rep.get("vram_mb") or {}).get("parent_baseline_nvidia_smi_mb", -1.0))
            tr_blk = dict(train_rep.get("training") or {})

            snapshots.append(
                SOARGenerationSnapshot(
                    generation=gen,
                    adapter_dir=cur_adapter_dir,
                    adapter_sha256=cur_adapter_sha,
                    concept_lib_code=cur_concept_lib,
                    solver_genome_code=cur_solver_genome,
                    introduced_concepts=evolved_after_c,
                    concept_reuse_map=dict(cur_reuse_map),
                    azr_stats={
                        "model_rules_parsed": len(model_rules),
                        "generated": len(azr_all),
                        "frontier": len(azr_frontier),
                        "dropped_trivial": len(azr_dropped),
                        "overlap": azr_overlap,
                    },
                    soar_stats={
                        "train_solved_this_gen": len(train_solved_this_gen),
                        "train_solved_ids": sorted(train_solved_this_gen),
                        "azr_solved_this_gen": len(azr_solved_this_gen),
                        "success_added": success_added,
                        "hindsight_added": hindsight_added,
                        "replay_total": len(archive),
                        "replay_by_kind": {
                            "verified_success": len(archive.by_kind("verified_success")),
                            "hindsight_relabel": len(archive.by_kind("hindsight_relabel")),
                            "syntax_anchor": len(archive.by_kind("syntax_anchor")),
                        },
                    },
                    mining_stats={
                        "extracted": mined_names,
                        "refactored_count": refactored_count,
                    },
                    training_stats={
                        "requested_steps": int(tr_blk.get("requested_steps", train_steps)),
                        "effective_steps": int(tr_blk.get("effective_steps", tr_blk.get("steps", train_steps))),
                        "max_epochs": float(tr_blk.get("max_epochs", max_epochs)),
                        "approx_epochs": float(tr_blk.get("approx_epochs", 0.0)),
                        "lr": float(tr_blk.get("lr", lr)),
                        "weight_decay": float(tr_blk.get("weight_decay", weight_decay)),
                        "num_sft_pairs": len(sft_pairs),
                        "step_losses": list(tr_blk.get("step_losses") or []),
                        "roundtrip_exact": bool((train_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", True)),
                        "elapsed_sec": float(train_rep.get("elapsed_sec", 0.0)),
                    },
                    vram_stats={
                        "parent_baseline_nvidia_smi_mb": parent_base_smi,
                        "peak_torch_allocated_mb": round(peak_alloc, 2),
                        "peak_nvidia_smi_mb": round(peak_smi, 1),
                        "after_subprocess_exit_nvidia_smi_mb": round(after_exit_smi, 1),
                    },
                    replay_ckpt_sha256=saved_sha,
                    replay_ckpt_exact=ckpt_exact,
                )
            )

        return SOAREvolutionResult(
            run_label=run_label,
            seed=int(seed),
            model_name=self.model_name,
            generations=int(generations),
            enable_hindsight=bool(enable_hindsight),
            enable_concept_mining=bool(enable_concept_mining),
            snapshots=snapshots,
            replay_archive=archive,
            all_prompt_logs=all_prompt_logs,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )

    def evaluate_arm_fairly(
        self,
        tasks: Sequence[ArenaTask],
        *,
        adapter_dir: str | None,
        concept_lib_code: str,
        solver_genome_code: str,
        max_iters: int = 3,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate ANY arm (`G_0`, `G_t`, or ablation) with 100% IDENTICAL `synth_script_v4` & `max_iters` budget."""
        evolved_concepts = tuple(
            f for f in extract_top_level_functions(concept_lib_code) if f not in self.seed_concept_fns
        )

        # Stage 1 (0 LLM): check evolved symbolic fastpath if solver_genome differs from seed
        fastpath_eval = self.rsi_engine.evaluate_genome_on_tasks(concept_lib_code, solver_genome_code, tasks)
        solved_map: dict[str, dict[str, Any]] = {}
        feedback_map: dict[str, str] = {}
        for tid in fastpath_eval.solved_ids:
            sol_src = fastpath_eval.solutions.get(tid, "")
            traced_c = sorted(set(fastpath_eval.traced_task_calls.get(tid, set())) & set(evolved_concepts))
            rt_c = sorted(count_concept_references(sol_src, list(evolved_concepts))) if evolved_concepts else []
            solved_map[tid] = {
                "solved_via": "symbolic_fastpath",
                "traced_synthesis_concepts": traced_c,
                "runtime_solve_concepts": rt_c,
                "z3_proven": bool(fastpath_eval.verdicts[tid].z3_proven),
            }

        total_llm_calls = 0
        proposer_errors = 0
        vram_records: list[dict[str, Any]] = []
        temps = list(EVAL_TEMPERATURES)
        while len(temps) < int(max_iters):
            temps.append(0.75)

        for it in range(int(max_iters)):
            pending = [t for t in tasks if t.view.task_id not in solved_map]
            if not pending:
                break
            prompts = [
                build_soar_blind_synthesis_prompt(
                    t.view.to_blind_prompt_dict(),
                    concept_lib_code=concept_lib_code,
                    evolved_concept_names=evolved_concepts,
                    feedback=feedback_map.get(t.view.task_id, ""),
                )
                for t in pending
            ]
            raw_outs, vram_it = self._run_generate_batch(
                prompts,
                adapter_dir=adapter_dir,
                temperatures=[temps[it]] * len(pending),
                max_new_tokens=320,
                seed=int(seed) * 100 + it,
            )
            vram_records.append(vram_it)
            total_llm_calls += len(pending)

            for t, raw_out in zip(pending, raw_outs):
                tid = t.view.task_id
                if not raw_out.strip():
                    proposer_errors += 1
                    feedback_map[tid] = "empty_response"
                    continue
                res = self._execute_and_verify_output(
                    t,
                    raw_out,
                    concept_lib_code=concept_lib_code,
                    evolved_concepts=evolved_concepts,
                )
                if res["passed"]:
                    solved_map[tid] = {
                        "solved_via": res["solved_via"],
                        "traced_synthesis_concepts": res.get("traced_synthesis_concepts", []),
                        "runtime_solve_concepts": res.get("runtime_solve_concepts", []),
                        "z3_proven": bool(res["verdict"].z3_proven),
                    }
                else:
                    feedback_map[tid] = str(res.get("feedback", ""))

        via_counts = {
            "symbolic_fastpath": 0,
            "synth_script_with_concept_lib": 0,
            "synth_script_standalone": 0,
            "direct_solve_fallback": 0,
            "unsolved": 0,
        }
        traced_all: set[str] = set()
        runtime_all: set[str] = set()
        z3_proven_ids: list[str] = []
        hits: dict[str, bool] = {}

        for t in tasks:
            tid = t.view.task_id
            if tid in solved_map:
                hits[tid] = True
                info = solved_map[tid]
                via_counts[info["solved_via"]] = via_counts.get(info["solved_via"], 0) + 1
                traced_all.update(info["traced_synthesis_concepts"])
                runtime_all.update(info["runtime_solve_concepts"])
                if info["z3_proven"]:
                    z3_proven_ids.append(tid)
            else:
                hits[tid] = False
                via_counts["unsolved"] += 1

        n_tot = max(1, len(tasks))
        solved_ids = [t.view.task_id for t in tasks if hits.get(t.view.task_id)]
        return {
            "pass_rate": round(len(solved_ids) / n_tot, 4),
            "solved_count": len(solved_ids),
            "total_count": len(tasks),
            "solved_ids": solved_ids,
            "hits": hits,
            "solved_via": via_counts,
            "traced_synthesis_concepts": sorted(traced_all),
            "runtime_solve_concepts": sorted(runtime_all),
            "z3_proven_ids": sorted(z3_proven_ids),
            "llm_calls": total_llm_calls,
            "proposer_errors": proposer_errors,
            "vram_peak_torch_mb": round(max((float(v.get("peak_torch_allocated_mb", 0.0)) for v in vram_records), default=0.0), 2),
            "vram_peak_smi_mb": round(max((float(v.get("peak_nvidia_smi_mb", -1.0)) for v in vram_records), default=-1.0), 1),
        }

    def evaluate_syntax_regression(self, *, adapter_dir: str | None, seed: int = 0) -> dict[str, Any]:
        """Measure held-out basic Python syntax/programming pass rate (zero regression vs G_0)."""
        prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
        outs, _ = self._run_generate_batch(
            prompts,
            adapter_dir=adapter_dir,
            temperatures=[0.0] * len(prompts),
            max_new_tokens=220,
            seed=seed,
        )
        passed_ids: list[str] = []
        details: dict[str, str] = {}
        for t, raw in zip(SYNTAX_REGRESSION_TASKS, outs):
            code = _extract_python_code_from_output(raw)
            if not code:
                details[t["task_id"]] = "empty_code"
                continue
            ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
            if not ok_ast:
                details[t["task_id"]] = f"ast:{r_ast}"
                continue
            res = self.executor.execute_python_json(
                _SYNTAX_REG_WORKER,
                payload={"code": code, "cases": t["cases"]},
                policy=SandboxPolicy(
                    timeout_sec=3.0,
                    max_memory_mb=256,
                    max_processes=2,
                    allow_network=False,
                    trusted_solver_worker=True,
                ),
                use_solver_venv=False,
            )
            if res.ok and res.parsed_json and res.parsed_json.get("ok"):
                passed_ids.append(t["task_id"])
                details[t["task_id"]] = "PASS"
            else:
                err = (res.parsed_json or {}).get("error") or res.stderr or "failed"
                details[t["task_id"]] = str(err)[:120]

        total = len(SYNTAX_REGRESSION_TASKS)
        return {
            "passed_count": len(passed_ids),
            "total_count": total,
            "pass_rate": round(len(passed_ids) / max(1, total), 4),
            "passed_ids": passed_ids,
            "details": details,
        }
