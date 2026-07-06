"""Isomorphic (identifier-permuted) task variants — an OVERFIT GUARD for generated tasks.

The idea (a sibling of the repo's hidden/isomorphic-check machinery): emit alpha-renamed
copies of a generated task where LOCAL identifiers are consistently renamed across the source
AND its tests. An alpha-renaming is *semantics-preserving*, so the permuted task is STILL
judged by the REAL (permuted) toolchain exactly as the original was — reward = reality is
untouched, no model decides anything. The payoff: the variant is a DIFFERENT surface with
IDENTICAL behaviour, so a policy cannot memorize surface tokens (or leak a solution keyed on an
identifier) to "solve" the task.

What we rename (and, crucially, what we DON'T):
  * RENAMED: function/lambda parameters and names *bound locally inside a function body* (the
    file-private locals). These never cross a file/module boundary, so renaming them can never
    break a cross-file reference — the variant re-parses and behaves identically.
  * NEVER RENAMED: imports and the names they bind, attribute names (``obj.attr``), builtins,
    dunders (``__init__`` ...), call keyword-argument keys, global/nonlocal-declared names, and —
    above all — module-level (public API) names such as top-level ``def``/``class`` and
    module-level assignments, because those are exactly the symbols a *test* imports by name.
    Leaving them fixed is what keeps ``permute_task_variant`` cross-file-consistent by
    construction: we only ever touch symbols that are private to a single scope.

Pure stdlib: imports only ``ast`` (python 3.12 ``ast.unparse``). Python-ONLY — any non-python
input, or one that does not parse, is returned UNCHANGED (``permute_identifiers``) or produces an
untouched entry (``permute_task_variant``); nothing here ever raises out of the public API.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import shutil
from pathlib import Path
from typing import Optional

# Files/dirs we never fold into a variant's file-map (build artifacts / VCS metadata).
_IGNORE_DIR_PARTS = frozenset({".git", "__pycache__", ".venv", "venv", "env",
                               "node_modules", "target", "runs", "dataset", "workspaces"})

# Names we must never rename even if they appear to be locals. Builtins + a few keywords/soft
# keywords that ast surfaces as bare Names. `_` is the conventional throwaway — renaming it is
# harmless but pointless, and keeping it fixed avoids surprising diffs.
_BUILTINS = frozenset(dir(builtins)) | {"__debug__"}
_NEVER = _BUILTINS | {"self", "cls", "_"}


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _protected(name: str) -> bool:
    """A name we must not rename under any circumstance (builtin / dunder / self / cls / _)."""
    return name in _NEVER or _is_dunder(name)


def _rng_order(names: list[str], seed: int) -> list[str]:
    """Deterministically shuffle `names` as a function of (seed, name-set).

    We derive each name's sort key from a stable hash of ``f"{seed}:{name}"`` so the permutation is
    reproducible across processes and Python's hash randomization (which is why we avoid
    ``hash()``). Ties (astronomically unlikely) fall back to the name itself, keeping it total.
    """
    def key(n: str) -> tuple:
        h = hashlib.sha256(f"{seed}:{n}".encode("utf-8")).hexdigest()
        return (h, n)
    return sorted(names, key=key)


def _make_mapping(local_names: set[str], seed: int,
                  rename: Optional[dict[str, str]]) -> dict[str, str]:
    """Build a deterministic {old -> new} map over the given local names.

    Renamed locals become ``v0``, ``v1``, ... assigned in a seed-derived order, so the SAME set of
    names + SAME seed always yields the SAME mapping (a stable, collision-free target namespace).
    An explicit ``rename`` mapping takes precedence for any name it covers (only for names that are
    actually local and not protected); the rest are auto-named around it, never colliding with a
    caller-chosen target.
    """
    renameable = sorted(n for n in local_names if not _protected(n))
    override = {k: v for k, v in (rename or {}).items() if k in renameable}
    taken = set(override.values())
    mapping: dict[str, str] = dict(override)
    i = 0
    for name in _rng_order([n for n in renameable if n not in override], seed):
        # find the next free vN target that doesn't collide with an override target,
        # an original local name, or a builtin (so the rename can never shadow a builtin).
        while True:
            cand = f"v{i}"
            i += 1
            if cand in taken or cand in local_names or cand in _BUILTINS:
                continue
            break
        mapping[name] = cand
        taken.add(cand)
    # drop identity maps (old == new) — they are no-ops and only clutter the mapping.
    return {k: v for k, v in mapping.items() if k != v}


class _ScopeCollector(ast.NodeVisitor):
    """Collect the set of LOCAL names bound within a single function scope.

    Locals = parameters + names assigned/bound in the body (Store targets, walrus, comprehension
    targets, for-targets, with/except aliases), MINUS anything declared ``global``/``nonlocal`` in
    this scope (those refer to an outer binding and renaming them here would desynchronize the
    reference). Nested function/class *bodies* are NOT descended into — each nested scope collects
    (and later renames) its own locals independently.

    Nested ``def``/``class`` NAMES are deliberately NOT treated as renameable locals: the renamer
    rewrites ``Name`` nodes only, not a ``FunctionDef``/``ClassDef``'s ``.name`` attribute, so
    renaming the reference (``return inner``) without renaming the definition (``def inner``) would
    desync them. Leaving nested definition names fixed keeps every rewrite a pure ``Name`` rewrite
    and is always behaviour-safe.
    """

    def __init__(self) -> None:
        self.locals: set[str] = set()
        self.declared_global: set[str] = set()
        self._depth = 0  # >0 means we are inside a nested def/class we must not descend

    # --- parameters (only for the TOP function this collector is run on) ---
    def add_args(self, args: ast.arguments) -> None:
        for a in (list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)):
            self.locals.add(a.arg)
        if args.vararg:
            self.locals.add(args.vararg.arg)
        if args.kwarg:
            self.locals.add(args.kwarg.arg)

    # NOTE: these deliberately fire at ANY depth (no `_depth == 0` guard). A name declared
    # global/nonlocal ANYWHERE inside this scope's descendants must be EXCLUDED from renaming here:
    # a nested scope that says `nonlocal acc` keeps referring to `acc` (its own map can't rename an
    # outer binding), so if this outer scope renamed `acc` the two would desync. Excluding it keeps
    # the shared binding spelled identically in both scopes (conservative, always behaviour-safe).
    def visit_Global(self, node: ast.Global) -> None:
        self.declared_global.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.declared_global.update(node.names)

    def visit_Name(self, node: ast.Name) -> None:
        if self._depth == 0 and isinstance(node.ctx, ast.Store):
            self.locals.add(node.id)
        # never descend into a Name; nothing nested to collect.

    def _enter_scope(self, node: ast.AST) -> None:
        # A nested def/class opens a separate scope. We do NOT record its bound name as a renameable
        # local (see class docstring — the renamer can't rewrite a def/class `.name`), and we do NOT
        # descend into its body (that scope handles its own locals). `_depth` guards nested Stores.
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1

    visit_FunctionDef = _enter_scope
    visit_AsyncFunctionDef = _enter_scope
    visit_ClassDef = _enter_scope

    def visit_Lambda(self, node: ast.Lambda) -> None:
        # a lambda is its own scope; its params/body are handled when we rename that lambda.
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1


def _scope_locals(node: ast.AST) -> set[str]:
    """Locals bound directly within `node`'s scope (a FunctionDef/AsyncFunctionDef/Lambda)."""
    c = _ScopeCollector()
    args = getattr(node, "args", None)
    if isinstance(args, ast.arguments):
        c.add_args(args)
    body = node.body
    stmts = body if isinstance(body, list) else [body]
    for stmt in stmts:
        c.visit(stmt)
    return c.locals - c.declared_global


class _Renamer(ast.NodeTransformer):
    """Apply per-scope local renaming over a whole module.

    For each function/lambda scope we compute a fresh {old->new} map (seeded, so it is
    deterministic AND stable across a re-run) and rewrite every ``arg`` and ``Name`` node in that
    scope whose id is a renamed local. Attribute names, keyword-arg KEYS, and global/nonlocal names
    are left untouched. Nested scopes are recursed into with their own maps (an inner scope may
    rebind — and thus rename — a name independently of the outer one).
    """

    def __init__(self, seed: int, rename: Optional[dict[str, str]]) -> None:
        self.seed = seed
        self.rename = rename
        # stack of active {old->new} maps, innermost last.
        self._stack: list[dict[str, str]] = []
        # union of every scope map actually applied (for the returned mapping).
        self.applied: dict[str, str] = {}

    def _lookup(self, name: str) -> Optional[str]:
        # innermost scope that renames `name` wins (Python's lexical binding order).
        for m in reversed(self._stack):
            if name in m:
                return m[name]
        return None

    def _push_scope(self, node: ast.AST) -> dict[str, str]:
        locals_ = _scope_locals(node)
        mapping = _make_mapping(locals_, self.seed, self.rename)
        self._stack.append(mapping)
        return mapping

    def _rename_arguments(self, args: ast.arguments) -> None:
        for a in (list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)):
            new = self._lookup(a.arg)
            if new is not None:
                a.arg = new
        if args.vararg:
            new = self._lookup(args.vararg.arg)
            if new is not None:
                args.vararg.arg = new
        if args.kwarg:
            new = self._lookup(args.kwarg.arg)
            if new is not None:
                args.kwarg.arg = new

    def _visit_scope(self, node: ast.AST):
        self._push_scope(node)
        args = getattr(node, "args", None)
        if isinstance(args, ast.arguments):
            self._rename_arguments(args)
        # default values / decorators / return annotation belong to the ENCLOSING scope, but
        # visiting them under this scope's map is safe: they reference names this scope's locals
        # would shadow anyway, and generic_visit only rewrites matching Names. We keep it simple
        # and correct by recursing the whole node, then popping.
        self.generic_visit(node)
        self.applied.update(self._stack.pop())
        return node

    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope
    visit_Lambda = _visit_scope

    def visit_Name(self, node: ast.Name) -> ast.AST:
        new = self._lookup(node.id)
        if new is not None:
            node.id = new
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        # rewrite the VALUE (which may reference a renamed local) but NEVER the `.attr` name.
        node.value = self.visit(node.value)
        return node

    def visit_keyword(self, node: ast.keyword) -> ast.AST:
        # a call keyword: `f(name=expr)` — rewrite the VALUE, keep the argument key `arg` fixed.
        node.value = self.visit(node.value)
        return node


def permute_identifiers(source_text: str, seed: int = 0,
                        rename: Optional[dict[str, str]] = None) -> tuple[str, dict[str, str]]:
    """Consistently alpha-rename LOCAL identifiers in a Python source string.

    Renames function/lambda parameters and function-body locals (see module docstring for the exact
    inclusion/exclusion rules) and returns ``(new_source, mapping)`` where ``mapping`` is the union
    of every per-scope ``{old -> new}`` actually applied. The result is re-parsed with ``ast`` to
    guarantee it is valid Python; an alpha-renaming is behaviour-preserving, so the new source is an
    isomorph of the input.

    Deterministic: the SAME ``source_text`` + ``seed`` always yields the SAME output. ``rename`` may
    force chosen targets for specific local names (ignored for names that are not local / are
    protected). NON-PYTHON or SYNTACTICALLY-INVALID input, or any internal failure, returns the
    input UNCHANGED with an empty mapping — this function never raises.
    """
    if not isinstance(source_text, str):
        return source_text, {}
    try:
        tree = ast.parse(source_text)
    except (SyntaxError, ValueError):
        return source_text, {}

    renamer = _Renamer(seed, rename)
    try:
        new_tree = renamer.visit(tree)
        ast.fix_missing_locations(new_tree)
        new_source = ast.unparse(new_tree)
        ast.parse(new_source)  # the isomorph MUST be valid python
    except Exception:
        return source_text, {}
    return new_source, dict(renamer.applied)


def permute_task_variant(files_map: dict[str, str], seed: int) -> dict[str, str]:
    """Apply a CONSISTENT local-identifier renaming across a set of files (source + tests together).

    ``files_map`` maps repo-relative paths -> file contents. Every python file that parses is
    permuted with ``permute_identifiers(text, seed)``; a file that is not python / does not parse is
    copied through UNCHANGED. Because only file-PRIVATE locals are renamed (never a module-level /
    imported / public symbol), cross-file references (e.g. a test's ``from parser import parse``)
    stay intact automatically — there is no cross-file symbol to desynchronize.

    Returns a NEW dict; the input is never mutated. The seed is threaded to every file so the whole
    variant is one reproducible permutation.
    """
    out: dict[str, str] = {}
    for path, text in files_map.items():
        if isinstance(text, str) and path.endswith(".py"):
            new_text, _ = permute_identifiers(text, seed=seed)
            out[path] = new_text
        else:
            # non-python (or non-str) content passes through byte-identical.
            out[path] = text
    return out


def read_python_repo_files(repo: str | Path) -> dict[str, str]:
    """Read a seed repo's PYTHON files into a repo-relative-posix -> text map (build dirs skipped).

    Only ``.py`` files are collected — those are the only files ``permute_task_variant`` rewrites;
    any other file is copied verbatim by the emit path anyway, so it need not ride in the map. Skips
    ``.git``/``__pycache__``/venv/etc. so a stale ``.pyc`` never leaks into a variant. Helper for the
    generator's variant-emit path; pure filesystem read, no mutation.
    """
    repo = Path(repo)
    out: dict[str, str] = {}
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or p.suffix != ".py":
            continue
        rel = p.relative_to(repo)
        if any(part in _IGNORE_DIR_PARTS for part in rel.parts):
            continue
        out[rel.as_posix()] = p.read_text(encoding="utf-8")
    return out


def purge_pycache(workspace: str | Path) -> None:
    """Recursively delete every ``__pycache__`` directory under ``workspace`` (best-effort).

    Why the generator's variant re-verification needs this: ``sandbox.reset()`` runs
    ``git clean -fd`` which, by design, does NOT remove *git-ignored* files — and ``__pycache__`` is
    almost always ignored. So a compiled ``parser.cpython-3xx.pyc`` written by one verifier run
    survives the reset. When a fix differs from the bug only in a same-SIZE edit applied within the
    same filesystem-mtime tick (e.g. an off-by-one ``[0]`` <-> ``[1]``), CPython's default
    ``(size, mtime)`` pyc validation treats the stale bytecode as current and imports the WRONG
    code — flipping a real fail->pass verdict. Purging the caches before each verifier run forces a
    recompile from source, so the real toolchain always judges the source actually on disk. Never
    raises (missing/locked caches are skipped)."""
    ws = Path(workspace)
    for cache in ws.rglob("__pycache__"):
        if cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)


def build_variant_files(seed_repo: str | Path, mutated_file: str,
                        original_contents: str, seed: int) -> tuple[dict[str, str], str]:
    """Prepare one identifier-permuted variant of a generated (buggy) seed repo.

    Returns ``(permuted_files, permuted_fix)`` where:
      * ``permuted_files`` maps repo-relative path -> permuted content for every python file in the
        buggy ``seed_repo`` (the BUG is inside these — renaming locals around it cannot fix it, so
        this permuted tree still FAILS the real checks);
      * ``permuted_fix`` is the permuted form of ``original_contents`` (the known-good source of the
        mutated file), rewritten with the SAME ``seed`` so it drops cleanly onto ``permuted_files``
        and restores GREEN.

    The single shared ``seed`` guarantees the mutated file's locals are spelled identically in the
    buggy tree, the fix, and every cross-referencing test — so the caller can RE-VERIFY the variant
    (still fail -> pass) with the real toolchain exactly as it verified the base. Pure/deterministic;
    reads the seed repo but mutates nothing on disk.
    """
    permuted_files = permute_task_variant(read_python_repo_files(seed_repo), seed)
    permuted_fix, _ = permute_identifiers(original_contents, seed=seed)
    return permuted_files, permuted_fix
