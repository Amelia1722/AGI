"""Phase M2-v15 Stage 2: Domain-Agnostic Helper Library ABI & Human Bugfix Probe.

Provides pure host-side ABI utilities for Factor B (`01xx` / `lib`) without touching
any frozen or sealed assets:
  - `build_sanitized_spec_tokens(spec_prompt, max_tokens=48)`:
      Normalizes a task specification into a bounded, domain-agnostic token list
      (excluding numeric literals, alphanumeric benchmark codes, and banned domain vocabulary).
  - `build_helper_meta(func_node_or_src)`:
      Extracts structural metadata (`arg_count`, `ast_stmts`, `param_names`) from a
      helper function AST node or source string.
  - `extract_pure_helpers(code, ...)`:
      Extracts pure, host-audited top-level helper functions with metadata.
  - `select_helpers_probe(task_view, available_helpers, max_k=3)`:
      A pure-stdlib `human_bugfix_probe` returning ONLY helper IDs (`list[str]`),
      with zero banned domain vocabulary and zero prompt generation.
"""
from __future__ import annotations

import ast
import hashlib
import re
from typing import Any

from m2_hyper_rsi.m2_sandbox import scan_banned_domain_vocab
from m2_hyper_rsi.m2_v10_factorial_abi import (
    BANNED_V10_DOMAIN_VOCAB,
    audit_helper_snippet_ast,
)

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_CAMEL_RE = re.compile(r"([a-z])([A-Z])")
_SPLIT_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9_]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "all",
        "also",
        "and",
        "any",
        "are",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "can",
        "class",
        "compute",
        "constraint",
        "constraints",
        "could",
        "def",
        "did",
        "does",
        "each",
        "either",
        "every",
        "example",
        "examples",
        "explanation",
        "false",
        "find",
        "for",
        "from",
        "function",
        "given",
        "had",
        "has",
        "have",
        "input",
        "inputs",
        "into",
        "just",
        "may",
        "method",
        "might",
        "more",
        "most",
        "must",
        "neither",
        "none",
        "not",
        "note",
        "notes",
        "only",
        "onto",
        "other",
        "output",
        "outputs",
        "problem",
        "return",
        "returns",
        "same",
        "self",
        "should",
        "solution",
        "some",
        "such",
        "task",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "true",
        "very",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
        "write",
        "you",
        "your",
    }
)


def sha256_text(text: str) -> str:
    """Return full lowercase hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_banned_domain_token(tok: str) -> bool:
    if tok in BANNED_V10_DOMAIN_VOCAB:
        return True
    if scan_banned_domain_vocab(tok):
        return True
    for term in BANNED_V10_DOMAIN_VOCAB:
        if len(term) >= 4 and (term in tok or tok in term):
            return True
    return False


def build_sanitized_spec_tokens(spec_prompt: str, max_tokens: int = 48) -> list[str]:
    """Extract a bounded, domain-agnostic token list from a task specification.

    Excludes numeric literals, alphanumeric codes containing digits, URLs,
    common English/Python boilerplate stopwords, and banned domain vocabulary.
    """
    if not isinstance(spec_prompt, str) or not spec_prompt.strip() or int(max_tokens) <= 0:
        return []

    cap = min(int(max_tokens), 48) if int(max_tokens) > 48 else int(max_tokens)
    cleaned = _URL_RE.sub(" ", spec_prompt)
    raw_chunks = _SPLIT_NON_ALNUM_RE.split(cleaned)

    out: list[str] = []
    seen: set[str] = set()
    for chunk in raw_chunks:
        if not chunk or any(ch.isdigit() for ch in chunk):
            continue
        for under_part in chunk.split("_"):
            if not under_part:
                continue
            camel_split = _CAMEL_RE.sub(r"\1 \2", under_part)
            for part in camel_split.split():
                tok = part.lower()
                if len(tok) < 3 or not tok.isalpha():
                    continue
                if tok in _STOPWORDS:
                    continue
                if _is_banned_domain_token(tok):
                    continue
                if tok not in seen:
                    seen.add(tok)
                    out.append(tok)
                    if len(out) >= cap:
                        return out
    return out


def build_helper_meta(func_node_or_src: str | ast.FunctionDef) -> dict[str, Any]:
    """Extract structural metadata (`arg_count`, `ast_stmts`, `param_names`) for a helper function."""
    fn: ast.FunctionDef | None = None
    if isinstance(func_node_or_src, ast.FunctionDef):
        fn = func_node_or_src
    elif isinstance(func_node_or_src, str) and func_node_or_src.strip():
        try:
            tree = ast.parse(func_node_or_src)
        except SyntaxError:
            return {"name": "", "arg_count": 0, "ast_stmts": 0, "param_names": []}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                fn = node
                break
    if fn is None:
        return {"name": "", "arg_count": 0, "ast_stmts": 0, "param_names": []}

    params: list[str] = []
    for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        params.append(str(arg.arg))
    if fn.args.vararg is not None:
        params.append(str(fn.args.vararg.arg))
    if fn.args.kwarg is not None:
        params.append(str(fn.args.kwarg.arg))

    stmts = sum(1 for node in ast.walk(fn) if isinstance(node, ast.stmt))
    return {
        "name": str(fn.name),
        "arg_count": len(params),
        "ast_stmts": int(stmts),
        "param_names": params,
    }


def extract_pure_helpers(
    code: str,
    *,
    method_name: str = "",
    min_ast_stmts: int = 3,
    max_helpers: int = 2,
) -> list[dict[str, Any]]:
    """Extract pure, host-audited top-level helper functions with structural metadata."""
    if not isinstance(code, str) or not code.strip() or max_helpers <= 0:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    helpers: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if method_name and node.name == method_name:
            continue
        meta = build_helper_meta(node)
        if meta["ast_stmts"] < int(min_ast_stmts):
            continue
        if "self" in meta["param_names"]:
            continue
        try:
            src = ast.unparse(node).strip() + "\n"
        except Exception:
            continue
        if not audit_helper_snippet_ast(src, node.name):
            continue
        sig = f"def {node.name}({', '.join(meta['param_names'])})"
        helpers.append(
            {
                "id": f"h_{sha256_text(src)[:6]}",
                "name": node.name,
                "signature": sig,
                "code": src,
                "arg_count": meta["arg_count"],
                "ast_stmts": meta["ast_stmts"],
                "param_names": meta["param_names"],
                "hits": 1,
            }
        )
        if len(helpers) >= int(max_helpers):
            break
    return helpers


def select_helpers_probe(
    task_view: dict[str, Any],
    available_helpers: list[dict[str, Any]],
    max_k: int = 3,
) -> list[str]:
    """Domain-agnostic `human_bugfix_probe` for Factor B helper ID selection.

    Pure stdlib, zero banned domain vocabulary, and zero prompt text generation.
    Scores candidate helpers solely from `spec_tokens`, `method_name`, `param_names`,
    and structural helper metadata (`arg_count`, `ast_stmts`, `param_names`, `hits`),
    returning up to `max_k` helper IDs.
    """
    if not isinstance(task_view, dict) or not isinstance(available_helpers, list) or int(max_k) <= 0:
        return []

    def _toks(text: str) -> set[str]:
        out: set[str] = set()
        if not text:
            return out
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
        for part in re.split(r"[^A-Za-z]+", spaced):
            low = part.lower()
            if len(low) >= 3:
                out.add(low)
        return out

    task_tokens: set[str] = set()
    for t in list(task_view.get("spec_tokens") or []):
        ts = str(t).strip().lower()
        if len(ts) >= 3 and ts.isalpha():
            task_tokens.add(ts)

    method_src = str(task_view.get("method_name") or task_view.get("entry_point") or "")
    task_tokens |= _toks(method_src)

    task_params: set[str] = set()
    for p in list(task_view.get("param_names") or []):
        ps = str(p).strip().lower()
        if ps:
            task_params.add(ps)
            task_tokens |= _toks(ps)

    task_stems = {t[:4] for t in task_tokens if len(t) >= 4}
    scored: list[tuple[float, int, int, int, str]] = []
    seen_ids: set[str] = set()

    for h in available_helpers:
        if not isinstance(h, dict):
            continue
        hid = str(h.get("id", "")).strip()
        if not hid or hid in seen_ids:
            continue
        seen_ids.add(hid)

        h_name = str(h.get("name", ""))
        h_tokens = _toks(h_name)
        h_params: set[str] = set()
        raw_params = h.get("param_names")
        if isinstance(raw_params, list):
            for p in raw_params:
                ps = str(p).strip().lower()
                if ps:
                    h_params.add(ps)
                    h_tokens |= _toks(ps)
        elif h.get("signature"):
            sig_s = str(h.get("signature", ""))
            m = re.search(r"\(([^)]*)\)", sig_s)
            if m:
                for seg in m.group(1).split(","):
                    p_clean = seg.split(":")[0].split("=")[0].strip().lstrip("*").lower()
                    if p_clean:
                        h_params.add(p_clean)
                        h_tokens |= _toks(p_clean)

        h_stems = {t[:4] for t in h_tokens if len(t) >= 4}
        overlap = len(task_tokens & h_tokens)
        stem_overlap = len(task_stems & h_stems)
        param_overlap = len(task_params & h_params)

        lex_score = 3.0 * float(overlap) + 1.5 * float(stem_overlap) + 1.0 * float(param_overlap)
        if lex_score <= 0.0:
            continue

        ast_stmts = int(h.get("ast_stmts", 0) or 0)
        arg_count = int(h.get("arg_count", len(h_params)) or 0)
        hits = int(h.get("hits", 0) or 0)

        struct_bonus = 0.0
        if ast_stmts >= 5:
            struct_bonus += 0.5
        elif 0 < ast_stmts < 3:
            struct_bonus -= 0.25
        if task_params and arg_count > 0 and arg_count <= len(task_params) + 1:
            struct_bonus += 0.2
        struct_bonus += 0.1 * float(min(max(hits, 0), 5))

        total_score = lex_score + struct_bonus
        scored.append((total_score, overlap, ast_stmts, hits, hid))

    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3], item[4]))
    return [item[4] for item in scored[: int(max_k)]]
