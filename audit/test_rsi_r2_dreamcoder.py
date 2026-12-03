"""NEURO-RSI Phase R2 Stage R2-1D — Offline Regression Tests (`audit/test_rsi_r2_dreamcoder.py`).

Implements ALL 5 mandatory offline verification tests from RFC_R2_1D_DREAMCODER_STITCH_OE.md §6.1:
1. Test 1: Gate 0 AST purity, ZERO pickle/torch.save/torch.load/app/, ZERO domain vocabulary in core,
   `len(CORE_PRIMITIVES) <= 20`, `audit_rsi_core_purity` PASS.
2. Test 2: Typed weighted Best-First OE search with higher-order combinators (`map_fn`, `filter_fn`,
   `scanl_fn`), deterministic pure-Python compilation verified by `ConstitutionalJudge`, and strict
   node-count reduction under neural guidance vs uniform search.
3. Test 3: Stitch top-down lambda compression (`delta_mdl > 0`, `reuse >= 2`, `train_regression == 0`,
   both `expr_size` and `ast_nodes` recorded), zero duplicate promotion, single-alias rejection, and
   2-generation zero-contribution automatic pruning.
4. Test 4: Bi-Encoder recognition model on CPU toy module — dynamic zero-shot scoring for newly added
   concepts, non-zero LoRA gradient updates (`max_abs_weight_delta > 0`), exact `set_lora_scale(0.0)`
   base restoration, and `safetensors` roundtrip `max_abs_diff == 0.0`.
5. Test 5: Offline 3-generation mock Wake-Sleep coevolution + PCFG Dreaming (`Overlap == 0`) +
   all 7 arms under identical `BudgetContract` + Gate 4 structure + `EvalLeak == 0`.
"""

from __future__ import annotations

import ast
import re
import tempfile
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file

from core.tool_execution_protocol import ToolExecutionProtocol
from rsi.constitution import ConstitutionalJudge, audit_rsi_core_purity
from rsi.dreamcoder_engine import (
    DreamCoderBudgetContract,
    DreamCoderStitchEngine,
    build_operator_catalog,
    compute_biencoder_op_probs_on_module,
    expr_to_target_op_distribution,
    generate_pcfg_dreams,
    trace_concept_lib_non_none_calls,
    train_biencoder_lora_on_module,
)
from rsi.local_lora_trainer import (
    PureTorchLoRALinear,
    inject_lora_adapters,
    save_lora_adapter_safetensors,
    set_lora_scale,
)
from rsi.stitch_compressor import (
    count_duplicate_concepts,
    discover_top_down_candidates,
    run_stitch_sleep_compression,
)
from rsi.task_protocol import ArenaTask, BlindTaskView, ExamplePair, HiddenOracleSpec
from rsi.typed_oe_search import (
    CORE_PRIMITIVES,
    MAX_CORE_PRIMITIVES,
    T_BOOL,
    T_FN_I2B,
    T_FN_I2I,
    T_FN_II2I,
    T_INT,
    T_LIST,
    EvolvedConcept,
    ExprNode,
    build_concept_lib_source,
    compile_concept_to_python,
    compile_concept_to_safe_callable,
    compile_expr_to_python,
    eval_expr_on_input,
    search_typed_obs_equiv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_list_task(
    task_id: str,
    train_pairs: Sequence[tuple[list[int], list[int]]],
    ood_pairs: Sequence[tuple[list[int], list[int]]],
    family: str = "synthetic_seq_family",
) -> ArenaTask:
    return ArenaTask(
        view=BlindTaskView(
            task_id=task_id,
            tier=1,
            input_schema="list[int] -> list[int]",
            train_examples=tuple(ExamplePair(list(i), list(o)) for i, o in train_pairs),
        ),
        oracle=HiddenOracleSpec(
            task_id=task_id,
            tier=1,
            rule_family=family,
            ood_cases=tuple(ExamplePair(list(i), list(o)) for i, o in ood_pairs),
        ),
    )


# ==============================================================================
# Test 1: Gate 0 AST Purity, Basis Cap <= 20, Zero Forbidden Calls/Vocabulary
# ==============================================================================


def test_r2_1d_gate0_purity_and_primitive_cap() -> None:
    """Test 1 (RFC §6.1): Gate 0 purity, <= 20 core primitives, zero pickle/torch.save/app/domain vocab."""
    ok, violations = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"audit_rsi_core_purity failed: {violations}"

    assert 1 <= len(CORE_PRIMITIVES) <= MAX_CORE_PRIMITIVES == 20
    names = [p.name for p in CORE_PRIMITIVES]
    assert len(names) == len(set(names)), "Duplicate names in CORE_PRIMITIVES"

    core_files = [
        REPO_ROOT / "rsi" / "typed_oe_search.py",
        REPO_ROOT / "rsi" / "stitch_compressor.py",
        REPO_ROOT / "rsi" / "dreamcoder_engine.py",
    ]
    all_checked = core_files + [REPO_ROOT / "rsi_r2_1d_dreamcoder_run.py"]

    for fp in all_checked:
        assert fp.is_file(), f"Missing required module: {fp}"
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Import):
                for al in nd.names:
                    assert al.name.split(".")[0] not in ("app", "pickle")
            elif isinstance(nd, ast.ImportFrom):
                assert (nd.module or "").split(".")[0] not in ("app", "pickle")
            elif isinstance(nd, ast.Attribute) and isinstance(nd.value, ast.Name):
                if nd.value.id == "torch" and nd.attr in ("save", "load"):
                    raise AssertionError(f"Forbidden torch.{nd.attr} in {fp}")
            elif isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute):
                assert nd.func.attr not in ("load", "loads", "dump", "dumps") or not (
                    isinstance(nd.func.value, ast.Name) and nd.func.value.id == "pickle"
                )

    # Zero benchmark / domain-specific vocabulary inside the 3 domain-agnostic core modules
    forbidden_domain_terms = [
        r"\blist_functions\b",
        r"\b1d_arc\b",
        r"\bbigbench\b",
        r"\bmath_algo_arena\b",
        r"\bc126\b",
        r"\bc250\b",
        r"\bdeduplicate\b",
        r"\bfrequency_replace\b",
    ]
    for fp in core_files:
        low = fp.read_text(encoding="utf-8").lower()
        for pat in forbidden_domain_terms:
            assert not re.search(pat, low), f"Domain vocabulary `{pat}` leaked into core {fp.name}"


# ==============================================================================
# Test 2: Typed Best-First OE Search, Higher-Order Combinators & Guidance Gain
# ==============================================================================


def test_r2_1d_typed_oe_search_higher_order_and_guidance_speedup() -> None:
    """Test 2 (RFC §6.1): map/filter/scanl compilation + ConstitutionalJudge + guided node reduction."""
    judge = ConstitutionalJudge(enable_z3=False)

    # 2A: Higher-order `map_fn` (increment each element: [v + 1 for v in x])
    map_train = [([1, 2, 3], [2, 3, 4]), ([0, 5], [1, 6]), ([9, 4, 1], [10, 5, 2])]
    map_ood = [([7, 8, 9], [8, 9, 10]), ([-2, 0, 3], [-1, 1, 4])]
    res_map = search_typed_obs_equiv(map_train, max_nodes=4000, timeout_sec=3.0)
    assert res_map.found and res_map.expr is not None
    assert "map_fn" in res_map.used_ops
    assert not any(isinstance(n, ast.While) for n in ast.walk(ast.parse(res_map.code)))
    v_map = judge.verify_candidate(_make_list_task("T_MAP", map_train, map_ood), res_map.code)
    assert v_map.passed, f"map_fn compiled code failed judge: {v_map.failure_category}"

    # 2B: Higher-order `filter_fn` (keep strictly positive elements: [v for v in x if 0 < v])
    flt_train = [([0, 3, -1, 4], [3, 4]), ([-2, 1, 0, 5], [1, 5]), ([2, -3, 6], [2, 6])]
    flt_ood = [([0, -5, 7, 8], [7, 8]), ([1, 0, -1], [1])]
    res_flt = search_typed_obs_equiv(flt_train, max_nodes=4000, timeout_sec=3.0)
    assert res_flt.found and res_flt.expr is not None
    assert "filter_fn" in res_flt.used_ops
    v_flt = judge.verify_candidate(_make_list_task("T_FLT", flt_train, flt_ood), res_flt.code)
    assert v_flt.passed, f"filter_fn compiled code failed judge: {v_flt.failure_category}"

    # 2C: Higher-order `scanl_fn` (prefix sums)
    scn_train = [([1, 2, 3], [1, 3, 6]), ([4, 1, 5], [4, 5, 10]), ([2, 2, 2, 2], [2, 4, 6, 8])]
    scn_ood = [([3, 4, 5], [3, 7, 12]), ([10, -2, 3], [10, 8, 11])]
    res_scn = search_typed_obs_equiv(scn_train, max_nodes=4000, timeout_sec=3.0)
    assert res_scn.found and res_scn.expr is not None
    assert "scanl_fn" in res_scn.used_ops
    assert not any(isinstance(n, ast.While) for n in ast.walk(ast.parse(res_scn.code)))
    v_scn = judge.verify_candidate(_make_list_task("T_SCN", scn_train, scn_ood), res_scn.code)
    assert v_scn.passed, f"scanl_fn compiled code failed judge: {v_scn.failure_category}"

    # 2D: Neural guidance speedup — rotate-left `concat(tail(x), singleton(head(x)))`
    rot_train = [([1, 2, 3, 4], [2, 3, 4, 1]), ([7, 8, 9], [8, 9, 7]), ([5, 2], [2, 5])]
    rot_ood = [([10, 20, 30, 40], [20, 30, 40, 10]), ([3, 1, 4], [1, 4, 3])]
    res_unif = search_typed_obs_equiv(rot_train, op_probs=None, max_nodes=10000, timeout_sec=3.0)
    assert res_unif.found and res_unif.pruned_obs_equiv > 0

    guided_probs = {p.name: 0.005 for p in CORE_PRIMITIVES}
    for op in ("x", "concat", "tail", "singleton", "head"):
        guided_probs[op] = 0.19
    res_guided = search_typed_obs_equiv(rot_train, op_probs=guided_probs, max_nodes=10000, timeout_sec=3.0)
    assert res_guided.found
    assert res_guided.nodes_explored < res_unif.nodes_explored, (
        f"Guided search ({res_guided.nodes_explored}) did not beat uniform ({res_unif.nodes_explored})"
    )
    v_rot = judge.verify_candidate(_make_list_task("T_ROT", rot_train, rot_ood), res_guided.code)
    assert v_rot.passed


# ==============================================================================
# Test 3: Stitch Top-Down Lambda Compression, Zero Duplicates & Stale Pruning
# ==============================================================================


def test_r2_1d_stitch_compression_dedup_and_stale_pruning() -> None:
    """Test 3 (RFC §6.1): delta_mdl > 0, reuse >= 2, zero dup, single-alias reject, 2-gen stale prune."""
    x = ExprNode("x", (), T_LIST)
    # Shared non-trivial sub-pattern: `tail(init(#0))` and `singleton(head(rev(#0)))`
    e1 = ExprNode("rev", (ExprNode("tail", (ExprNode("init", (x,), T_LIST),), T_LIST),), T_LIST)
    e2 = ExprNode("sort", (ExprNode("tail", (ExprNode("init", (x,), T_LIST),), T_LIST),), T_LIST)
    e3 = ExprNode(
        "concat",
        (
            ExprNode("tail", (ExprNode("init", (x,), T_LIST),), T_LIST),
            ExprNode("singleton", (ExprNode("head", (ExprNode("rev", (x,), T_LIST),), T_INT),), T_LIST),
        ),
        T_LIST,
    )
    e4 = ExprNode(
        "concat",
        (
            ExprNode("singleton", (ExprNode("head", (ExprNode("rev", (x,), T_LIST),), T_INT),), T_LIST),
            ExprNode("init", (x,), T_LIST),
        ),
        T_LIST,
    )
    corpus = [("T1", e1), ("T2", e2), ("T3", e3), ("T4", e4)]

    # Verify single-operator alias corpus yields NO single-op wrapper promotion
    trivial_corpus = [
        ("S1", ExprNode("tail", (x,), T_LIST)),
        ("S2", ExprNode("tail", (x,), T_LIST)),
    ]
    triv_cands = discover_top_down_candidates(trivial_corpus)
    assert len(triv_cands) == 0, f"Single-op alias should be rejected, got {triv_cands}"

    # Run Sleep 1 Stitch compression
    s1 = run_stitch_sleep_compression(
        corpus,
        existing_concepts=(),
        generation=1,
        verify_rewritten_fn=lambda _tid, _code, _lib: True,
        max_new_concepts=4,
    )
    assert len(s1.promoted_new) >= 2, f"Expected >=2 abstractions from shared patterns, got {s1.promoted_new}"
    assert s1.duplicate_count == 0
    assert s1.train_regression_count == 0
    assert s1.total_delta_mdl > 0
    for c in s1.promoted_new:
        assert c.delta_mdl > 0
        assert c.expr_size >= 3
        assert c.ast_nodes >= 15 or c.expr_size >= 4
        assert c.last_reuse_count >= 2
        assert not any(isinstance(n, ast.While) for n in ast.walk(ast.parse(c.python_source)))

    # Re-running Stitch on the exact same raw corpus must promote ZERO duplicates
    s2 = run_stitch_sleep_compression(
        corpus,
        existing_concepts=s1.updated_concepts,
        generation=2,
        verify_rewritten_fn=lambda _tid, _code, _lib: True,
        max_new_concepts=4,
    )
    assert count_duplicate_concepts(s2.updated_concepts) == 0
    assert s2.duplicate_count == 0

    # Inject a synthetic stale concept and verify 2-gen zero-contribution auto-pruning
    stale_body = ExprNode("rev", (ExprNode("sort", (ExprNode("#0", (), T_LIST),), T_LIST),), T_LIST)
    stale_py, stale_ast = compile_concept_to_python("concept_stale_01", 1, stale_body)
    stale_c = EvolvedConcept(
        name="concept_stale_01",
        arg_types=(T_LIST,),
        ret_type=T_LIST,
        body=stale_body,
        python_source=stale_py,
        expr_size=stale_body.size(),
        ast_nodes=stale_ast,
        delta_mdl=2,
        promoted_generation=1,
        last_reuse_count=2,
        zero_contrib_streak=0,
    )
    # Gen 2: zero usage -> streak becomes 1 (not yet pruned)
    g2 = run_stitch_sleep_compression(
        s1.rewritten_corpus,
        existing_concepts=s1.updated_concepts + [stale_c],
        generation=2,
        max_new_concepts=0,
        prune_after_zero_gens=2,
    )
    assert "concept_stale_01" not in g2.pruned
    # Gen 3: second consecutive zero usage -> auto-pruned!
    g3 = run_stitch_sleep_compression(
        s1.rewritten_corpus,
        existing_concepts=g2.updated_concepts,
        generation=3,
        max_new_concepts=0,
        prune_after_zero_gens=2,
    )
    assert "concept_stale_01" in g3.pruned
    assert all(c.name != "concept_stale_01" for c in g3.updated_concepts)


# ==============================================================================
# Test 4: Bi-Encoder Recognition Model, Zero-Shot Concept Scoring & Roundtrip
# ==============================================================================


class _TinyTokenizer:
    """Deterministic char/word hash tokenizer for fast CPU unit tests."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [((sum(ord(ch) * (i + 1) for i, ch in enumerate(w)) % 120) + 4) for w in text.split()[:48]]
        return toks or [4]

    def __call__(
        self,
        texts: Sequence[str],
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        seqs = [self.encode(t)[:max_length] for t in texts]
        max_l = max(len(s) for s in seqs)
        ids = [s + [0] * (max_l - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (max_l - len(s)) for s in seqs]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class _TinyBackboneOut:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=0)
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _TinyBackboneOut:
        h = self.embed(input_ids)
        h = torch.tanh(self.q_proj(h)) + self.v_proj(h)
        return _TinyBackboneOut(h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 32) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab=vocab, dim=dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)


def test_r2_1d_biencoder_zeroshot_concept_lora_scale0_and_safetensors() -> None:
    """Test 4 (RFC §6.1): Dynamic concept zero-shot scoring, non-zero grad, lora_scale=0.0, safetensors exact."""
    sandbox_base = REPO_ROOT / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="test_dc_bienc_") as td:
        tmp_path = Path(td)
        _run_test_biencoder(tmp_path)


def _run_test_biencoder(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tok = _TinyTokenizer()
    model = _TinyCausalLM()

    task_texts = [
        "Schema: list[int] -> list[int]\n[1,2,3] -> [3,2,1]\n[4,5] -> [5,4]",
        "Schema: list[int] -> list[int]\n[3,1,2] -> [1,2,3]\n[9,4] -> [4,9]",
    ]
    op_names_base, op_texts_base = build_operator_catalog(())

    # Capture unwrapped base probabilities BEFORE LoRA injection
    base_probs_before = compute_biencoder_op_probs_on_module(
        model, tok, task_texts, op_texts_base, op_names_base, tau=0.07, batch_size=2
    )
    assert len(base_probs_before) == 2
    assert abs(sum(base_probs_before[0].values()) - 1.0) < 1e-5

    inject_lora_adapters(model, target_modules=("q_proj", "v_proj"), rank=4, alpha=8.0)

    # Dynamic zero-shot scoring after adding a newly promoted Stitch concept (ZERO shape change!)
    body_new = ExprNode("tail", (ExprNode("init", (ExprNode("#0", (), T_LIST),), T_LIST),), T_LIST)
    py_new, ast_new = compile_concept_to_python("concept_g1_01", 1, body_new)
    new_c = EvolvedConcept(
        name="concept_g1_01",
        arg_types=(T_LIST,),
        ret_type=T_LIST,
        body=body_new,
        python_source=py_new,
        expr_size=body_new.size(),
        ast_nodes=ast_new,
        delta_mdl=3,
    )
    op_names_ext, op_texts_ext = build_operator_catalog([new_c])
    assert "concept_g1_01" in op_names_ext

    probs_ext = compute_biencoder_op_probs_on_module(
        model, tok, task_texts, op_texts_ext, op_names_ext, tau=0.07, batch_size=2
    )
    assert "concept_g1_01" in probs_ext[0]
    assert abs(sum(probs_ext[0].values()) - 1.0) < 1e-5

    # Train Bi-Encoder LoRA with KL + syntax anchor CE
    train_items = [
        {
            "task_text": task_texts[0],
            "weight": 3.0,
            "target_dist": expr_to_target_op_distribution(ExprNode("rev", (ExprNode("x", (), T_LIST),), T_LIST), op_names_ext),
        },
        {
            "task_text": task_texts[1],
            "weight": 1.0,
            "target_dist": expr_to_target_op_distribution(ExprNode("sort", (ExprNode("x", (), T_LIST),), T_LIST), op_names_ext),
        },
    ]
    syntax_pairs = [{"prompt": "def add(a, b):", "completion": "def add(a, b): return a + b"}]
    stats = train_biencoder_lora_on_module(
        model,
        tok,
        train_items,
        op_texts_ext,
        op_names_ext,
        syntax_pairs,
        tau=0.07,
        beta_kl=0.04,
        lambda_sft=0.05,
        lr=2e-2,
        steps=6,
        grad_accum_tasks=2,
        batch_size=2,
        seed=0,
    )
    assert stats["steps_run"] == 6
    assert stats["max_abs_weight_delta"] > 0.0
    assert stats["loss_end"] < stats["loss_start"]

    # Verify exact `set_lora_scale(model, 0.0)` restoration against unwrapped base
    probs_scale0 = compute_biencoder_op_probs_on_module(
        model, tok, task_texts, op_texts_base, op_names_base, tau=0.07, batch_size=2, use_base_only=True
    )
    for op in op_names_base:
        assert abs(probs_scale0[0][op] - base_probs_before[0][op]) < 1e-5

    # Verify exact `safetensors` roundtrip (`max_abs_diff == 0.0`)
    ad_dir = tmp_path / "toy_bienc_adapter"
    cfg = save_lora_adapter_safetensors(model, ad_dir, metadata={"test": True})
    loaded = safetensors_load_file(str(ad_dir / cfg["weights_file"]))
    max_diff = 0.0
    for name, mod in model.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            max_diff = max(
                max_diff,
                float((mod.lora_A.detach().cpu() - loaded[f"{name}.lora_A"]).abs().max().item()),
                float((mod.lora_B.detach().cpu() - loaded[f"{name}.lora_B"]).abs().max().item()),
            )
    assert max_diff == 0.0


# ==============================================================================
# Test 5: Offline 3-Gen Mock Wake-Sleep, PCFG Dreaming, 7 Arms & Zero Leak
# ==============================================================================


def test_r2_1d_offline_3gen_mock_wakesleep_seven_arms_and_zero_leak() -> None:
    """Test 5 (RFC §6.1): 3-gen mock Wake-Sleep, Dreaming Overlap==0, EvalLeak==0, 7 arms BudgetContract."""
    sandbox_base = REPO_ROOT / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="test_dc_e2e_") as td:
        tmp_path = Path(td)
        _run_test_offline_3gen(tmp_path)


def _run_test_offline_3gen(tmp_path: Path) -> None:
    train_tasks = [
        _make_list_task(
            "TR_0",
            [([1, 2, 3, 4], [3, 2]), ([5, 6, 7, 8], [7, 6]), ([9, 1, 2], [1])],
            [([10, 20, 30, 40], [30, 20])],
            family="train_fam_0",
        ),
        _make_list_task(
            "TR_1",
            [([4, 3, 1, 2], [1, 3]), ([9, 5, 2, 7], [2, 5]), ([8, 4, 6], [4])],
            [([5, 1, 9, 3], [1, 9])],
            family="train_fam_1",
        ),
        _make_list_task(
            "TR_2",
            [([1, 2, 3], [3, 2, 1]), ([4, 5], [5, 4]), ([7, 1, 9], [9, 1, 7])],
            [([6, 2, 8], [8, 2, 6])],
            family="train_fam_2",
        ),
        _make_list_task(
            "TR_3",
            [([3, 1, 2], [1, 2, 3]), ([9, 4], [4, 9]), ([5, 2, 8], [2, 5, 8])],
            [([7, 3, 5], [3, 5, 7])],
            family="train_fam_3",
        ),
    ]
    holdout_tasks = [
        _make_list_task(
            "HO_0",
            [([2, 4, 6, 8], [4, 6]), ([1, 3, 5, 7], [3, 5]), ([9, 8, 7], [8])],
            [([11, 22, 33, 44], [22, 33])],
            family="secret_holdout_alpha",
        ),
        _make_list_task(
            "HO_1",
            [([1, 2, 3], [2, 3, 4]), ([5, 6], [6, 7]), ([0, 8, 2], [1, 9, 3])],
            [([9, 1, 4], [10, 2, 5])],
            family="secret_holdout_beta",
        ),
    ]
    ho_fps = frozenset(t.view.train_fingerprint for t in holdout_tasks)

    # Verify PCFG Dreaming produces verified non-trivial dreams with Overlap == 0
    pool = [list(ex.inp) for t in train_tasks for ex in t.view.train_examples]
    dreams, ov = generate_pcfg_dreams(
        pool,
        concepts=(),
        holdout_fingerprints=ho_fps,
        n_samples=60,
        max_accepted=20,
        examples_per_dream=4,
        seed=0,
        generation=1,
    )
    assert len(dreams) >= 5
    assert ov == 0
    assert all(d.fingerprint not in ho_fps for d in dreams)

    def _mock_score(
        label: str,
        task_texts: Sequence[str],
        op_texts: Sequence[str],
        op_names: Sequence[str],
        adapter_dir: Any,
        use_base_only: bool,
    ) -> list[dict[str, float]]:
        n = max(1, len(op_names))
        return [{op: 1.0 / float(n) for op in op_names} for _ in task_texts]

    def _mock_train(
        label: str,
        train_items: Sequence[dict[str, Any]],
        op_texts: Sequence[str],
        op_names: Sequence[str],
        out_adapter_dir: Path,
        init_adapter_dir: Path | None,
        syntax_sft_pairs: Sequence[dict[str, str]],
        seed: int,
    ) -> dict[str, Any]:
        out_adapter_dir.mkdir(parents=True, exist_ok=True)
        (out_adapter_dir / "mock.json").write_text("{}", encoding="utf-8")
        return {
            "ok": True,
            "train_stats": {
                "steps_run": 4,
                "loss_start": 2.1,
                "loss_end": 1.2,
                "mean_kl": 0.015,
                "max_abs_weight_delta": 0.0042,
            },
            "lora_scale0_max_abs_diff": 0.0,
            "safetensors_adapter": {
                "adapter_dir": str(out_adapter_dir),
                "weights_sha256": "deadbeef12345678",
                "roundtrip_max_abs_diff": 0.0,
                "roundtrip_exact": True,
            },
        }

    def _mock_syntax(_ad: Any, _seed: int) -> dict[str, Any]:
        return {"passed_count": 6, "total_count": 6, "pass_rate": 1.0, "passed_ids": [], "details": {}}

    def _mock_transfer_gen(label: str, prompts: Sequence[str], *args: Any) -> list[str]:
        return ["```python\ndef solve(x):\n    return x\n```" for _ in prompts]

    budget = DreamCoderBudgetContract(max_nodes=2500, timeout_sec=2.0)
    engine = DreamCoderStitchEngine(
        checkpoint_dir=tmp_path / "dc_ckpts",
        budget=budget,
        num_generations=3,
        dream_samples_per_gen=40,
        max_dreams_per_gen=15,
        seed=0,
        score_fn=_mock_score,
        train_fn=_mock_train,
        syntax_eval_fn=_mock_syntax,
        transfer_gen_fn=_mock_transfer_gen,
    )

    coev_res = engine.run_coevolution_branch(train_tasks, holdout_fingerprints=ho_fps, resume=False)
    assert len(coev_res["generations"]) == 3
    assert coev_res["total_dreaming_holdout_overlap"] == 0
    assert coev_res["final_concept_duplicate_count"] == 0
    assert len(coev_res["final_concepts"]) >= 1

    tr_res = engine.run_train_only_ablation_branch(train_tasks, resume=False)
    assert len(tr_res["generations"]) == 3

    arms = engine.run_fair_seven_arm_evaluation(
        holdout_tasks,
        coev_result=coev_res,
        train_only_result=tr_res,
    )
    expected_arms = {
        "G_0",
        "G_k",
        "ablation_train_only",
        "ablation_no_concept_lib",
        "ablation_no_weight_update",
        "no_llm_pure_search",
        "no_llm_g0_uniform",
    }
    assert set(arms.keys()) == expected_arms
    for arm_data in arms.values():
        assert arm_data["budget_contract"] == budget.to_dict()

    gate4 = engine.evaluate_gate4_transfer(
        [("mock_transfer_suite", holdout_tasks[:1], False)],
        coev_result=coev_res,
    )
    assert gate4["syntax_6_Gk"]["passed_count"] == 6
    assert "mock_transfer_suite" in gate4["transfer_suites"]

    leak_ok, leaks = engine.audit_zero_eval_leak(holdout_tasks)
    assert leak_ok, f"EvalLeak detected: {leaks}"


# ==============================================================================
# Test 6 (RFC §7.2): Compiled Closure Parity & 4-Concept Search Throughput
# ==============================================================================


def test_r2_1d2_compiled_closure_parity_and_throughput() -> None:
    """Test 6 (RFC §7.2): Pre-compiled concept closures match eval_expr_on_input 100% & keep throughput fast."""
    p0 = ExprNode("#0", (), T_LIST)
    b1 = ExprNode("singleton", (ExprNode("head", (ExprNode("rev", (p0,), T_LIST),), T_INT),), T_LIST)
    b2 = ExprNode("tail", (ExprNode("init", (p0,), T_LIST),), T_LIST)
    b3 = ExprNode("rev", (ExprNode("sort", (p0,), T_LIST),), T_LIST)
    py1, a1 = compile_concept_to_python("c_last_wrap", 1, b1)
    py2, a2 = compile_concept_to_python("c_mid_slice", 1, b2)
    py3, a3 = compile_concept_to_python("c_sort_desc", 1, b3)
    c1 = EvolvedConcept("c_last_wrap", (T_LIST,), T_LIST, b1, py1, b1.size(), a1, 2, 1, 2, 0, 3)
    c2 = EvolvedConcept("c_mid_slice", (T_LIST,), T_LIST, b2, py2, b2.size(), a2, 2, 1, 2, 0, 2)
    c3 = EvolvedConcept("c_sort_desc", (T_LIST,), T_LIST, b3, py3, b3.size(), a3, 2, 1, 2, 0, 2)
    b4 = ExprNode("concat", (ExprNode("c_mid_slice", (p0,), T_LIST), ExprNode("c_last_wrap", (p0,), T_LIST)), T_LIST)
    py4, a4 = compile_concept_to_python("c_mid_and_last", 1, b4, existing_concept_names=frozenset({"c_mid_slice", "c_last_wrap"}))
    c4 = EvolvedConcept("c_mid_and_last", (T_LIST,), T_LIST, b4, py4, b4.size(), a4, 2, 2, 2, 0, 5)
    concepts = [c1, c2, c3, c4]
    c_map = {c.name: c for c in concepts}

    # 100% output parity between fast closure and reference interpreter (including empty-list boundary)
    test_inputs = [[1, 2, 3, 4], [9, 1, 5], [7], [], [4, 4, 2, 8, 1]]
    for idx, c in enumerate(concepts):
        fast_fn = compile_concept_to_safe_callable(c, prior_concepts=concepts[:idx])
        for inp in test_inputs:
            ok_ref, val_ref = eval_expr_on_input(c.body, inp, concepts=c_map, slot_env={"#0": inp})
            ok_fast, val_fast = fast_fn(inp, (inp,))
            assert ok_fast == ok_ref, f"Parity ok mismatch for {c.name} on {inp}: {ok_fast} != {ok_ref}"
            if ok_ref:
                assert val_fast == val_ref, f"Parity value mismatch for {c.name} on {inp}: {val_fast} != {val_ref}"

    # Throughput check on an unsolved task (0 concepts vs 4 concepts, 0.5s window)
    unsolved_ex = [
        ([3, 1, 4, 1, 5], [5, 9, 2]),
        ([2, 7, 1, 8, 2], [8, 1, 8]),
        ([6, 2, 8, 3, 1], [3, 4, 7]),
        ([9, 5, 0, 4, 2], [1, 7, 6]),
    ]
    r0 = search_typed_obs_equiv(unsolved_ex, concepts=(), op_probs=None, max_nodes=200000, timeout_sec=0.5)
    r4 = search_typed_obs_equiv(unsolved_ex, concepts=concepts, op_probs=None, max_nodes=200000, timeout_sec=0.5)
    assert not r0.found and not r4.found
    nps0 = r0.nodes_explored / max(1e-3, r0.elapsed_sec)
    nps4 = r4.nodes_explored / max(1e-3, r4.elapsed_sec)
    assert nps4 >= 1000.0, f"4-concept throughput too low: {nps4:.1f} nodes/s (0c={nps0:.1f})"
    assert nps4 >= nps0 * 0.55, f"4-concept throughput dropped excessively: {nps4:.1f} vs {nps0:.1f}"


# ==============================================================================
# Test 7 (RFC §7.2): Stitch Rejects Semantic Detours & Single-Op Chains
# ==============================================================================


def test_r2_1d2_stitch_rejects_semantic_detour_and_single_op_chain() -> None:
    """Test 7 (RFC §7.2): Reject double-reverse detour `c1(rev(#0))` and single-op chain `tail(tail(#0))`."""
    x = ExprNode("x", (), T_LIST)
    p0 = ExprNode("#0", (), T_LIST)

    # Existing valid concept: c1(#0) = [rev(#0)[0]]
    b1 = ExprNode("singleton", (ExprNode("head", (ExprNode("rev", (p0,), T_LIST),), T_INT),), T_LIST)
    py1, a1 = compile_concept_to_python("concept_g1_01", 1, b1)
    c1 = EvolvedConcept("concept_g1_01", (T_LIST,), T_LIST, b1, py1, b1.size(), a1, 1, 1, 2, 0, 3)

    # Corpus 1: Contains double-reverse detour `c1(rev(x))` == `[x[0]]` across 4 tasks
    detour = ExprNode("concept_g1_01", (ExprNode("rev", (x,), T_LIST),), T_LIST)
    detour_corpus = [
        ("D1", ExprNode("concat", (detour, x), T_LIST)),
        ("D2", ExprNode("concat", (x, detour), T_LIST)),
        ("D3", ExprNode("concat", (detour, ExprNode("tail", (x,), T_LIST)), T_LIST)),
        ("D4", ExprNode("concat", (detour, ExprNode("init", (x,), T_LIST)), T_LIST)),
    ]
    cands_detour = discover_top_down_candidates(detour_corpus, existing_concepts=[c1])
    for cand in cands_detour:
        assert cand.body.to_sexpr() != "(concept_g1_01 (rev #0))", "Double-reverse semantic detour must be rejected"

    # Corpus 2: Contains single-op chain `tail(tail(x))` and 4-fold `tail` chain across 4 tasks
    t2 = ExprNode("tail", (ExprNode("tail", (x,), T_LIST),), T_LIST)
    t4 = ExprNode("tail", (ExprNode("tail", (t2,), T_LIST),), T_LIST)
    chain_corpus = [
        ("C1", ExprNode("rev", (t4,), T_LIST)),
        ("C2", ExprNode("sort", (t4,), T_LIST)),
        ("C3", ExprNode("concat", (t4, x), T_LIST)),
        ("C4", ExprNode("concat", (x, t4), T_LIST)),
    ]
    cands_chain = discover_top_down_candidates(chain_corpus, existing_concepts=[])
    for cand in cands_chain:
        assert cand.distinct_core_ops >= 2, f"Single-op chain should be rejected: {cand.body.to_sexpr()}"
        assert cand.body.to_sexpr() not in ("(tail (tail #0))", "(tail (tail (tail #0)))", "(tail (tail (tail (tail #0))))")


# ==============================================================================
# Test 8 (RFC §7.2): Concept-Lib Non-None Call Tracer & Dreaming Concept Ratio Cap
# ==============================================================================


def test_r2_1d2_concept_lib_tracer_and_dreaming_concept_ratio_cap() -> None:
    """Test 8 (RFC §7.2): Accurate OS-isolated concept_lib non-None call tracer + Dreaming concept ratio <= 35%."""
    executor = ToolExecutionProtocol()
    task = _make_list_task(
        "TR_TRACE",
        [([1, 2, 3], [3]), ([4, 5, 6, 7], [7]), ([9, 8], [8])],
        [([10, 20, 30], [30])],
    )
    clib_code = (
        "def concept_g1_01(_p0):\n"
        "    return [((_p0)[::-1])[0]]\n\n"
        "def concept_none(_p0):\n"
        "    return None\n"
    )

    # Case A: Actually calls concept_lib.concept_g1_01 -> returns non-None -> True
    code_called = "import concept_lib\n\ndef solve(x):\n    return concept_lib.concept_g1_01(x)\n"
    ok_a, traced_a = trace_concept_lib_non_none_calls(task, code_called, clib_code, executor)
    assert ok_a is True
    assert "concept_g1_01" in traced_a

    # Case B: Imports concept_lib but never calls any concept -> False
    code_unused = "import concept_lib\n\ndef solve(x):\n    return [x[-1]]\n"
    ok_b, traced_b = trace_concept_lib_non_none_calls(task, code_unused, clib_code, executor)
    assert ok_b is False
    assert traced_b == []

    # Case C: Calls only a None-returning function -> False (non-None invariant)
    code_none_only = "import concept_lib\n\ndef solve(x):\n    _ = concept_lib.concept_none(x)\n    return [x[-1]]\n"
    ok_c, traced_c = trace_concept_lib_non_none_calls(task, code_none_only, clib_code, executor)
    assert ok_c is False
    assert traced_c == []

    # Dreaming concept-bearing ratio strictly bounded <= 35% (hard-capped <= 30%)
    p0 = ExprNode("#0", (), T_LIST)
    b1 = ExprNode("singleton", (ExprNode("head", (ExprNode("rev", (p0,), T_LIST),), T_INT),), T_LIST)
    b2 = ExprNode("tail", (ExprNode("init", (p0,), T_LIST),), T_LIST)
    py1, a1 = compile_concept_to_python("c_one", 1, b1)
    py2, a2 = compile_concept_to_python("c_two", 1, b2)
    concepts = [
        EvolvedConcept("c_one", (T_LIST,), T_LIST, b1, py1, b1.size(), a1, 2, 1, 2, 0, 3),
        EvolvedConcept("c_two", (T_LIST,), T_LIST, b2, py2, b2.size(), a2, 2, 1, 2, 0, 2),
    ]
    c_names = frozenset(c.name for c in concepts)
    pool = [[1, 2, 3, 4], [5, 1, 4, 2, 3], [9, 0, 7, 2, 5], [3, 6, 1, 8], [2, 4, 6, 8, 10], [7, 5, 3, 1]]
    dreams, ov = generate_pcfg_dreams(
        pool,
        concepts,
        holdout_fingerprints=frozenset(),
        n_samples=300,
        max_accepted=150,
        examples_per_dream=4,
        seed=0,
        generation=1,
    )
    assert len(dreams) >= 30
    assert ov == 0
    c_bearing = sum(1 for d in dreams if d.expr.used_concepts(c_names))
    ratio = c_bearing / float(len(dreams))
    assert ratio <= 0.35, f"Dreaming concept ratio exceeded 35% cap: {ratio*100:.1f}% ({c_bearing}/{len(dreams)})"

