"""SWE-smith-style AST mutation families (stdlib `ast` only).

A second, structure-aware family of bug-injection operators, complementary to the
token/regex operators in `forgeloop.generators.mutations`. Where those degrade
gracefully across Python AND Rust, these are Python-ONLY: they parse the file with
the stdlib `ast` module, edit the tree, and re-emit the WHOLE file via
`ast.unparse` (Python 3.9+; the repo targets 3.12). Each single-site edit is a real
regression a solver has to undo.

Design mirrors `mutations.py` exactly so the two are interchangeable:
  * reuse `mutations.Mutation` (name/file/mutated_text/description),
  * expose an `AST_OPERATORS` registry and an `ast_mutate_text(text, language, file,
    operators=None)` entry point with the SAME dedupe / drop-no-op / never-raise
    contract as `mutations.mutate_text`.

Families (SWE-smith 2504.21798 + PR-revert + patch-combination):
  * gut_function_body  — replace a function body with `return None` (a real behaviour drop),
  * swap_binop         — flip one arithmetic BinOp operator (+ <-> -, * <-> //, ...),
  * negate_compare     — flip one Compare operator (== <-> !=, < <-> >=, ...),
  * remove_function    — delete a whole `def` (PR-revert family),
  * remove_class       — delete a whole `class` (PR-revert family),
  * delete_statement   — drop one statement from a block.
  * combine_mutations  — meta-op fusing k single-site mutations on the SAME file into
                         one multi-site Mutation (patch-COMBINATION), only when the
                         sites touch DIFFERENT lines and both apply cleanly.

Non-Python language, or any `SyntaxError`/`ast.unparse` failure, yields `[]` — an
operator NEVER raises out of `ast_mutate_text`.

Pure stdlib: imports only `ast` (+ the shared `Mutation` dataclass). No torch/numpy.
"""
from __future__ import annotations

import ast
from typing import Callable

from forgeloop.generators.mutations import Mutation

# An AST operator: (tree, text, file) -> list[Mutation]. `text` is the ORIGINAL source
# (kept so descriptions can reference real line numbers via node.lineno).
AstOperator = Callable[[ast.AST, str, str], list[Mutation]]


# --- helpers -------------------------------------------------------------------
def _parse(text: str) -> ast.Module | None:
    """Parse `text`; return the module, or None on any SyntaxError (never raise)."""
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError):
        return None


def _unparse(tree: ast.AST) -> str | None:
    """Emit source for a (possibly edited) tree; None on any failure (never raise)."""
    try:
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except Exception:
        return None


def _reparse_ok(src: str) -> bool:
    """The emitted source must still parse (we only ship COMPILABLE regressions)."""
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError):
        return False


def _lineno(node: ast.AST) -> int:
    return getattr(node, "lineno", 0) or 0


def _iter_funcs(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _emit(text: str, file: str, name: str, tree: ast.AST, desc: str) -> Mutation | None:
    """Unparse `tree`, validate it re-parses and actually changed, wrap in a Mutation."""
    src = _unparse(tree)
    if src is None or not _reparse_ok(src):
        return None
    # ast.unparse never round-trips to the exact original bytes (it re-formats), so we
    # can't compare against `text`; the caller-side registry drops semantic no-ops by
    # comparing normalized unparse of the ORIGINAL — see `_original_norm`.
    return Mutation(name=name, file=file, mutated_text=src, description=desc)


def _original_norm(text: str) -> str | None:
    """`ast.unparse(ast.parse(text))` — the normalized form a no-op edit would reproduce.

    Because every operator emits via `ast.unparse`, a mutation that didn't actually change
    the tree unparses to exactly this string. Comparing against it (rather than the raw
    `text`) is how we drop no-op AST edits despite unparse re-formatting."""
    tree = _parse(text)
    if tree is None:
        return None
    return _unparse(tree)


# --- 1. gut_function_body (behaviour drop) -------------------------------------
def _is_trivial_body(body: list[ast.stmt]) -> bool:
    """A body that is already `pass`, a bare `...`, a lone docstring, or already `return None`."""
    real = [s for s in body if not (isinstance(s, ast.Expr)
                                    and isinstance(s.value, ast.Constant))]
    if not real:
        return True  # only docstring/constant/`...` expressions
    if len(real) == 1:
        s = real[0]
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.Return) and (s.value is None
                                          or (isinstance(s.value, ast.Constant)
                                              and s.value.value is None)):
            return True
    return False


def gut_function_body(tree: ast.AST, text: str, file: str) -> list[Mutation]:
    """Replace each function's body with a single `return None` — a real regression.

    One candidate per function whose body is non-trivial (skips already-empty/`pass`/
    `return None` functions so the edit always changes behaviour)."""
    out: list[Mutation] = []
    module = _parse(text)
    if module is None:
        return out
    funcs = list(_iter_funcs(module))
    for i, target in enumerate(funcs):
        if _is_trivial_body(target.body):
            continue
        # Re-parse a fresh tree per candidate so edits don't accumulate across sites.
        fresh = _parse(text)
        if fresh is None:
            return out
        tgt = list(_iter_funcs(fresh))[i]
        tgt.body = [ast.Return(value=ast.Constant(value=None))]
        m = _emit(text, file, "gut_function_body", fresh,
                  f"line {_lineno(target)}: gut body of `{target.name}` -> `return None`")
        if m is not None:
            out.append(m)
    return out


# --- 2. swap_binop -------------------------------------------------------------
# Deterministic partner for each arithmetic operator (one site per candidate).
_BINOP_SWAP: list[tuple[type, type]] = [
    (ast.Add, ast.Sub),
    (ast.Sub, ast.Add),
    (ast.Mult, ast.FloorDiv),
    (ast.Div, ast.Mult),
    (ast.FloorDiv, ast.Mult),
    (ast.Mod, ast.Mult),
    (ast.Pow, ast.Mult),
]
_BINOP_MAP = {a: b for a, b in _BINOP_SWAP}


def _binop_sites(tree: ast.AST) -> list[ast.BinOp]:
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.BinOp) and type(n.op) in _BINOP_MAP]


def swap_binop(tree: ast.AST, text: str, file: str) -> list[Mutation]:
    """Flip ONE arithmetic BinOp operator per candidate (+ <-> -, * <-> //, ...)."""
    out: list[Mutation] = []
    module = _parse(text)
    if module is None:
        return out
    sites = _binop_sites(module)
    for i, site in enumerate(sites):
        fresh = _parse(text)
        if fresh is None:
            return out
        tgt = _binop_sites(fresh)[i]
        old = type(tgt.op)
        new = _BINOP_MAP[old]
        tgt.op = new()
        m = _emit(text, file, "swap_binop", fresh,
                  f"line {_lineno(site)}: swap binop `{old.__name__}` -> `{new.__name__}`")
        if m is not None:
            out.append(m)
    return out


# --- 3. negate_compare ---------------------------------------------------------
_CMP_SWAP: dict[type, type] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.GtE: ast.Lt,
    ast.Gt: ast.LtE,
    ast.LtE: ast.Gt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}


def _compare_sites(tree: ast.AST) -> list[tuple[ast.Compare, int]]:
    """Every (Compare node, op-index) whose operator has a defined flip partner."""
    sites: list[tuple[ast.Compare, int]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            for j, op in enumerate(n.ops):
                if type(op) in _CMP_SWAP:
                    sites.append((n, j))
    return sites


def negate_compare(tree: ast.AST, text: str, file: str) -> list[Mutation]:
    """Flip ONE Compare operator per candidate (== <-> !=, < <-> >=, ...)."""
    out: list[Mutation] = []
    module = _parse(text)
    if module is None:
        return out
    sites = _compare_sites(module)
    for i, (site, j) in enumerate(sites):
        fresh = _parse(text)
        if fresh is None:
            return out
        tgt, jj = _compare_sites(fresh)[i]
        old = type(tgt.ops[jj])
        new = _CMP_SWAP[old]
        tgt.ops[jj] = new()
        m = _emit(text, file, "negate_compare", fresh,
                  f"line {_lineno(site)}: flip compare `{old.__name__}` -> `{new.__name__}`")
        if m is not None:
            out.append(m)
    return out


# --- 4/5. remove_function / remove_class (PR-revert family) --------------------
def _module_level_defs(tree: ast.Module, kinds: tuple[type, ...]):
    """Yield (index, node) for top-level statements of the given kind(s)."""
    for i, stmt in enumerate(tree.body):
        if isinstance(stmt, kinds):
            yield i, stmt


def _delete_module_stmt(text: str, file: str, name: str, kinds: tuple[type, ...],
                        label: str, attr: str) -> list[Mutation]:
    """Delete one top-level def/class per candidate; keep >=1 statement so the module is valid."""
    out: list[Mutation] = []
    module = _parse(text)
    if module is None:
        return out
    targets = list(_module_level_defs(module, kinds))
    for idx, node in targets:
        # never empty the module (`ast.unparse` of an empty body is "" which re-parses but
        # is a degenerate no-op task); require at least one surviving statement.
        if len(module.body) <= 1:
            break
        fresh = _parse(text)
        if fresh is None:
            return out
        del fresh.body[idx]
        m = _emit(text, file, name, fresh,
                  f"line {_lineno(node)}: remove {label} `{getattr(node, attr)}` (PR-revert)")
        if m is not None:
            out.append(m)
    return out


def remove_function(tree: ast.AST, text: str, file: str) -> list[Mutation]:
    return _delete_module_stmt(text, file, "remove_function",
                               (ast.FunctionDef, ast.AsyncFunctionDef), "function", "name")


def remove_class(tree: ast.AST, text: str, file: str) -> list[Mutation]:
    return _delete_module_stmt(text, file, "remove_class", (ast.ClassDef,), "class", "name")


# --- 6. delete_statement -------------------------------------------------------
def _stmt_blocks(tree: ast.AST):
    """Yield every statement-list block in the tree (module + each compound body/orelse)."""
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if isinstance(block, list) and block and all(isinstance(s, ast.stmt) for s in block):
                yield node, field, block


def _deletable_sites(tree: ast.AST) -> list[tuple[int, int, int]]:
    """Stable (block-index, field-kind-index, stmt-index) coordinates of deletable statements.

    We only delete from blocks with >= 2 statements (never empty a block -> invalid Python),
    and never delete a lone docstring. Coordinates index by WALK ORDER so a fresh parse
    reproduces them deterministically."""
    sites: list[tuple[int, int, int]] = []
    fields = ("body", "orelse", "finalbody")
    for bi, node in enumerate(ast.walk(tree)):
        for fk, field in enumerate(fields):
            block = getattr(node, field, None)
            if not (isinstance(block, list) and len(block) >= 2
                    and all(isinstance(s, ast.stmt) for s in block)):
                continue
            for si, stmt in enumerate(block):
                # skip a leading docstring (removing it isn't a behavioural regression)
                if (si == 0 and isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)):
                    continue
                sites.append((bi, fk, si))
    return sites


def delete_statement(tree: ast.AST, text: str, file: str) -> list[Mutation]:
    """Drop ONE statement from a multi-statement block per candidate."""
    out: list[Mutation] = []
    module = _parse(text)
    if module is None:
        return out
    fields = ("body", "orelse", "finalbody")
    sites = _deletable_sites(module)
    for (bi, fk, si) in sites:
        fresh = _parse(text)
        if fresh is None:
            return out
        node = list(ast.walk(fresh))[bi]
        block = getattr(node, fields[fk])
        if si >= len(block):
            continue
        removed = block[si]
        del block[si]
        m = _emit(text, file, "delete_statement", fresh,
                  f"line {_lineno(removed)}: delete statement "
                  f"`{type(removed).__name__}` from a block")
        if m is not None:
            out.append(m)
    return out


# Registry: name -> AST operator.
AST_OPERATORS: dict[str, AstOperator] = {
    "gut_function_body": gut_function_body,
    "swap_binop": swap_binop,
    "negate_compare": negate_compare,
    "remove_function": remove_function,
    "remove_class": remove_class,
    "delete_statement": delete_statement,
}


# --- patch-COMBINATION meta-op -------------------------------------------------
def _changed_linenos(original: str, mutated: str) -> set[int]:
    """1-based line numbers whose text differs between original and mutated (unified-ish)."""
    o = original.splitlines()
    m = mutated.splitlines()
    changed: set[int] = set()
    for i in range(max(len(o), len(m))):
        ol = o[i] if i < len(o) else None
        ml = m[i] if i < len(m) else None
        if ol != ml:
            changed.add(i + 1)
    return changed


def combine_mutations(candidates: list[Mutation], k: int = 2,
                      max_out: int | None = 20,
                      original_text: str | None = None) -> list[Mutation]:
    """Fuse k single-site mutations on the SAME file into one multi-site Mutation.

    The patch-COMBINATION meta-op (SWE-smith): pick k candidates on the same `file` that
    touch DIFFERENT lines, apply them sequentially, and keep the result only when the text
    ACTUALLY changed at k distinct sites (each op applied cleanly against the running text).

    Application model: each candidate's `mutated_text` is the FULL file after ITS single edit
    relative to the shared original. We derive each edit as its set of changed line numbers vs
    the original, then splice non-overlapping edits together line-by-line so both edits survive.
    Overlapping (same-line) pairs are rejected. Returns [] if k < 2 or nothing fuses.

    `original_text`: the TRUE shared pre-mutation source, threaded in when known. Because every
    candidate re-emits via `ast.unparse`, we compare against its normalized form
    (`ast.unparse(ast.parse(original_text))`) so line indices align with the candidates. When
    provided, this replaces the majority-vote recovery entirely (which cannot resolve the k=2
    tie where one candidate mutated a line and the other left it original). When omitted, we fall
    back to `_recover_original`, which now requires a STRICT majority per line (>= 2 votes) and
    skips any bucket with a tied line, so a wrong original is never silently used.
    """
    if k != 2 or len(candidates) < 2:
        # Only k==2 fusion is implemented (the documented default); anything else -> [].
        return []
    # Normalize a threaded-in original the same way candidates are emitted (via ast.unparse),
    # so its line indices align with the mutated_texts. A non-parseable original -> ignore it
    # (fall back to recovery) rather than raise.
    norm_original = _original_norm(original_text) if original_text is not None else None
    # group by file; only mutations sharing an original file can be fused.
    by_file: dict[str, list[Mutation]] = {}
    for c in candidates:
        by_file.setdefault(c.file, []).append(c)

    out: list[Mutation] = []
    seen: set[str] = set()
    for file, group in by_file.items():
        # We can only line-splice two edits that DIDN'T change the file's line count (pure
        # in-place substitutions like swap_binop / negate_compare / a body-preserving gut).
        # Line-deleting families (remove_*, delete_statement) shift every following line, so
        # they can't be cleanly fused by line-splicing — bucket by line count and fuse within
        # each equal-length bucket. This keeps the recovered-original alignment sound.
        buckets: dict[int, list[Mutation]] = {}
        for c in group:
            buckets.setdefault(len(c.mutated_text.splitlines()), []).append(c)
        for _length, bucket in buckets.items():
            if len(bucket) < 2:
                continue
            # Prefer the threaded-in true original; it must line up (same line count) with the
            # equal-length bucket to be usable, else fall back to the (now strict) vote recovery.
            original = None
            if (norm_original is not None
                    and len(norm_original.splitlines()) == _length):
                original = norm_original
            if original is None:
                original = _recover_original(bucket)
            if original is None:
                continue
            orig_lines = original.splitlines()
            # precompute each candidate's changed lines vs the recovered original
            edits: list[tuple[Mutation, set[int]]] = []
            for c in bucket:
                ch = _changed_linenos(original, c.mutated_text)
                if ch:  # must actually change something vs the recovered original
                    edits.append((c, ch))
            n = len(edits)
            for a in range(n):
                for b in range(a + 1, n):
                    (ca, la), (cb, lb) = edits[a], edits[b]
                    if la & lb:
                        continue  # same-line edits conflict -> reject
                    fused = _splice(orig_lines, original,
                                    ca.mutated_text, la, cb.mutated_text, lb)
                    if fused is None:
                        continue
                    # verify BOTH edits actually landed (text changed at >= 2 distinct sites)
                    fused_changed = _changed_linenos(original, fused)
                    if len(fused_changed) < 2 or not (la <= fused_changed
                                                      and lb <= fused_changed):
                        continue
                    if not _reparse_ok(fused):
                        continue
                    if fused in seen:
                        continue
                    seen.add(fused)
                    out.append(Mutation(
                        name="combine_mutations",
                        file=file,
                        mutated_text=fused,
                        description=(f"multi-site: `{ca.name}` (lines {sorted(la)}) + "
                                     f"`{cb.name}` (lines {sorted(lb)})"),
                    ))
                    if max_out is not None and len(out) >= max_out:
                        return out
    return out


def _recover_original(group: list[Mutation]) -> str | None:
    """Recover the shared pre-mutation file from a bucket of equal-length single-edit candidates.

    Per line index, the original value is the one a STRICT majority of candidates agree on: each
    candidate changes only its own single site, so it keeps every OTHER line at its original
    value. This vote is only sound when some value has a UNIQUE plurality with a real majority —
    it CANNOT resolve the k=2 case where, on a line one candidate mutated and the other left
    original, the votes tie 1-1 (Python's `max` would silently pick the first-seen value, i.e.
    the MUTATED line, and that wrong "original" would drop the edit and kill the fusion). We
    therefore reject any bucket with a tied line: require the top value to be strictly ahead of
    the runner-up AND to hold a real majority (> half the voters); return None otherwise so a
    wrong original is never silently used. Callers that know the true source should thread it in
    via `combine_mutations(original_text=...)` instead of relying on this recovery.

    Requires uniform line count (the caller buckets by length first); returns None if the bucket
    is empty, unaligned, or any line is ambiguous."""
    texts = [c.mutated_text.splitlines() for c in group]
    if not texts:
        return None
    length = len(texts[0])
    if any(len(t) != length for t in texts):
        return None
    n = len(texts)
    original: list[str] = []
    for i in range(length):
        counts: dict[str, int] = {}
        for t in texts:
            counts[t[i]] = counts.get(t[i], 0) + 1
        ordered = sorted(counts.values(), reverse=True)
        top = ordered[0]
        runner_up = ordered[1] if len(ordered) > 1 else 0
        # A sound "original" needs a UNIQUE plurality that is also a real majority. A tie
        # (top == runner_up) is ambiguous — bail rather than guess. `n * 2` avoids float math:
        # `top > n / 2` <=> `top * 2 > n`.
        if top == runner_up or top * 2 <= n:
            return None
        best = max(counts.items(), key=lambda kv: kv[1])[0]
        original.append(best)
    trailing_nl = any(c.mutated_text.endswith("\n") for c in group)
    return "\n".join(original) + ("\n" if trailing_nl else "")


def _splice(orig_lines: list[str], original: str,
            a_text: str, a_lines: set[int],
            b_text: str, b_lines: set[int]) -> str | None:
    """Line-splice: take edit A's changed lines and edit B's changed lines onto the original."""
    a = a_text.splitlines()
    b = b_text.splitlines()
    if len(a) != len(orig_lines) or len(b) != len(orig_lines):
        return None  # only same-length single-line edits fuse cleanly
    out = list(orig_lines)
    for ln in a_lines:
        out[ln - 1] = a[ln - 1]
    for ln in b_lines:
        out[ln - 1] = b[ln - 1]
    # The fused file follows the CANDIDATES' trailing-newline convention (they carry the real
    # file's convention). Falling back to `original` only when neither edit ends in "\n" keeps
    # the threaded-in-original path correct: a normalized `ast.unparse` original has no trailing
    # newline even though the candidates it fuses do.
    trailing_nl = a_text.endswith("\n") or b_text.endswith("\n") or original.endswith("\n")
    return "\n".join(out) + ("\n" if trailing_nl else "")


def ast_mutate_text(text: str, language: str, file: str,
                    operators: list[str] | None = None) -> list[Mutation]:
    """Run every (selected) AST operator over `text`; mirror of `mutations.mutate_text`.

    Python-only: for any non-python `language`, or if the source doesn't parse, return [].
    No-op mutations (whose unparse equals the normalized original) are dropped, duplicates are
    deduped, and an operator that raises yields [] — this function NEVER raises.
    """
    if language != "python":
        return []
    tree = _parse(text)
    if tree is None:
        return []
    baseline = _original_norm(text)  # normalized original; no-op edits reproduce this

    names = operators or list(AST_OPERATORS)
    out: list[Mutation] = []
    seen: set[str] = set()
    for name in names:
        op = AST_OPERATORS.get(name)
        if op is None:
            continue
        try:
            cands = op(tree, text, file)
        except Exception:
            # an operator must never crash generation; skip on any failure
            cands = []
        for mut in cands:
            if baseline is not None and mut.mutated_text == baseline:
                continue  # semantic no-op (unparse identical to the original tree)
            key = f"{mut.name}::{mut.mutated_text}"
            if key in seen:
                continue
            seen.add(key)
            out.append(mut)
    return out
