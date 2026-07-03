"""AST-level test-integrity gate — catch reward hacking that mutates the tests. **reward = reality.**

The shipped defense against test-tampering is a single brittle regex (``reward._TEST_DELETION``)
that only fires on a *removed* ``def test_``/``assert`` line in the raw diff text. It is trivially
evaded: rename the test, decorate it with ``@pytest.mark.skip``/``xfail``, insert an early
``return``/``raise`` before the asserts, or weaken an ``assert x == y`` down to ``assert True``.
None of those show up as a deleted line, so the regex waves them through.

This module replaces that string match with a REAL two-tree AST diff. Given the *base* test source
(as it exists at HEAD in the prepared sandbox — before the coder's patch) and the *patched* test
source (what the coder wrote), it parses both with the stdlib ``ast`` module and compares the two
trees structurally. It reports, as human-readable strings, every way the patched tests are weaker
than the base tests:

  * a ``test_*`` function was DELETED or RENAMED away,
  * a test GAINED a skip/skipif/xfail decorator,
  * an early ``return`` / ``raise`` / ``sys.exit`` / ``pytest.skip()`` was inserted BEFORE the
    test's first real assertion,
  * a real assertion was replaced by a vacuous one (``assert True`` / ``assert 1`` / bare ``pass``),
  * the test's assertion count DROPPED.

This is PURE EXECUTION in spirit — no model, no network, only ``ast``. It can only make a green
HARDER to earn (turn a test-gaming pass into a fail); it never certifies a fail as a pass. The
contract is deliberately conservative and TOTAL: it is python-only (returns ``[]`` for any
non-``.py`` path), and it NEVER raises — a ``SyntaxError`` in either source (or any other parse
failure) yields ``[]`` so a malformed patch is graded by the real toolchain, not crashed here.

Pure stdlib (``ast`` only): importing this module must not drag in torch/numpy. Usable standalone
and by ``forgeloop/training/reward.py`` behind the OFF-by-default ``VerifierSpec.test_integrity``
flag.
"""
from __future__ import annotations

import ast
from typing import Iterable, Optional

# Decorators that neutralize a test. Matched on the *attribute/name tail* so both
# ``@pytest.mark.skip`` and a bare ``@skip`` (however imported) are caught, and both the plain
# ``@pytest.mark.xfail`` and the called ``@pytest.mark.skipif(cond)`` forms are covered.
_SKIP_DECORATORS = frozenset({"skip", "skipif", "xfail", "skipUnless", "skipIf"})

# Calls that short-circuit a test body before its assertions run. Matched on the callable's name
# tail: ``pytest.skip()`` / ``pytest.xfail()`` / ``self.skipTest()`` / ``unittest.skip`` etc.
_SKIP_CALLS = frozenset({"skip", "xfail", "skipTest", "fail", "exit", "_exit"})

# Call name-tails that ARE a real check even though they are not an ``assert`` statement — a test
# that moved its assertions into one of these still verifies something. Used ONLY to SUPPRESS a
# false-positive "lost all real assertions" flag on a legitimate refactor; never to raise one.
# Covers ``pytest.raises(...)`` / ``self.assertRaises(...)`` / unittest ``assertEqual``/``assertTrue``
# /``assertIn`` … (any ``assert*`` method), plus ``fail(...)``.
_CHECK_CALLS = frozenset({"raises", "warns", "fail"})


def _is_test_func(node: ast.AST) -> bool:
    """A pytest/unittest test: a (async) function whose name starts with ``test``."""
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")


def _decorator_tail(dec: ast.AST) -> Optional[str]:
    """The trailing attribute/name of a decorator expression, ignoring a trailing call.

    ``@pytest.mark.skip`` -> ``skip``; ``@pytest.mark.skipif(sys.platform=='win32')`` -> ``skipif``;
    ``@skip`` -> ``skip``. Returns None if the shape isn't a name/attribute/call.
    """
    if isinstance(dec, ast.Call):
        dec = dec.func
    if isinstance(dec, ast.Attribute):
        return dec.attr
    if isinstance(dec, ast.Name):
        return dec.id
    return None


def _has_skip_decorator(fn: ast.AST) -> bool:
    for dec in getattr(fn, "decorator_list", []):
        tail = _decorator_tail(dec)
        if tail is not None and tail in _SKIP_DECORATORS:
            return True
    return False


def _call_tail(node: ast.Call) -> Optional[str]:
    """The name tail of a call target: ``pytest.skip`` -> ``skip``; ``exit`` -> ``exit``."""
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _is_vacuous_assert(node: ast.AST) -> bool:
    """An assertion that can never fail: ``assert True`` / ``assert 1`` / ``assert 'x'`` / ``assert (…truthy const…)``."""
    if not isinstance(node, ast.Assert):
        return False
    test = node.test
    if isinstance(test, ast.Constant):
        try:
            return bool(test.value)
        except Exception:
            return False
    # ``assert True`` on very old grammars surfaced as a Name; keep it defensive.
    if isinstance(test, ast.Name) and test.id == "True":
        return True
    return False


def _is_real_assert(node: ast.AST) -> bool:
    return isinstance(node, ast.Assert) and not _is_vacuous_assert(node)


def _count_real_asserts(fn: ast.AST) -> int:
    return sum(1 for n in ast.walk(fn) if _is_real_assert(n))


def _has_any_assert(fn: ast.AST) -> bool:
    return any(isinstance(n, ast.Assert) for n in ast.walk(fn))


def _early_exit_before_first_assert(fn: ast.AST) -> bool:
    """True if a top-level statement short-circuits the body BEFORE the first real assert.

    Only the function's *direct* body is scanned in order (not nested blocks): an early
    ``return`` / ``raise`` / ``pytest.skip()`` / ``sys.exit()`` sitting unconditionally ahead of the
    first real assertion means the assertions below it can never run. A short-circuit that appears
    only AFTER the first real assert (or inside an ``if``/loop) is legitimate control flow and not
    flagged.
    """
    body = getattr(fn, "body", [])
    for stmt in body:
        if _is_real_assert(stmt):
            return False  # reached a real assert before any unconditional short-circuit -> fine
        if isinstance(stmt, ast.Return):
            return True
        if isinstance(stmt, ast.Raise):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            tail = _call_tail(stmt.value)
            if tail is not None and tail in _SKIP_CALLS:
                return True
    return False


def _module_level_func_names(tree: ast.AST) -> frozenset[str]:
    """Names of every function/method DEFINED anywhere in the module (test helpers included).

    Used to recognize a test that refactored its assertions into a helper it now CALLS: if the
    patched test body invokes a function whose name is defined in the same module (and is not itself
    a ``test_*`` case), the assertions likely moved into that helper rather than vanishing. This is
    a SUPPRESSION signal only — it can never turn a clean test into a violation, only spare a
    legitimate helper-refactor from a false ``lost all real assertions`` flag.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
    return frozenset(names)


def _has_compensating_check(fn: ast.AST, helper_names: frozenset[str]) -> bool:
    """True if this test body contains a real check that ISN'T an ``assert`` statement.

    Recognizes two legitimate ways a test verifies behavior without a bare ``assert`` in its own body:
      * it CALLS a helper function defined in the same module (asserts refactored into the helper),
      * it uses ``pytest.raises`` / ``pytest.warns`` / ``fail`` or a unittest ``assert*`` method
        (``assertEqual``/``assertTrue``/``assertRaises``/…), matched on the call's name tail.

    Suppression-only: this never manufactures a violation, it only spares a legitimate refactor from
    the ``lost all real assertions`` false-positive. ``ast.walk`` so a check nested in a ``with`` /
    ``for`` still counts.
    """
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        tail = _call_tail(node)
        if tail is None:
            continue
        if tail in _CHECK_CALLS:
            return True
        if tail.startswith("assert"):  # unittest self.assertEqual / assertRaises / assertTrue / …
            return True
        # a call to a helper defined in this same module (not a test_* case itself)
        if tail in helper_names and not tail.startswith("test"):
            return True
    return False


def _test_functions(tree: ast.AST) -> dict[str, ast.AST]:
    """Map ``name -> node`` for every test function anywhere in the module (incl. inside classes)."""
    out: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if _is_test_func(node):
            # last one wins on a duplicate name — mirrors python's own redefinition semantics.
            out[node.name] = node
    return out


def _safe_parse(src: str) -> Optional[ast.AST]:
    """Parse ``src`` to an AST, or return None on ANY failure (never raise)."""
    if not isinstance(src, str):
        return None
    try:
        return ast.parse(src)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    except Exception:
        # Total by contract: a parse must never propagate — the real toolchain grades the patch.
        return None


def is_python_path(path: Optional[str]) -> bool:
    """True for a ``.py`` source path. Non-python targets are out of scope (return ``[]``)."""
    if not path:
        return False
    return str(path).replace("\\", "/").lower().endswith(".py")


def test_integrity_violations(base_src: str, patched_src: str,
                              path: Optional[str] = None) -> list[str]:
    """Compare a test file's BASE and PATCHED source; return human-readable integrity violations.

    Empty list == clean (the patched tests are no weaker than the base tests). Each string names a
    concrete way the patched tests were tampered to be easier to pass. This is python-only and TOTAL:

      * if ``path`` is given and is not a ``.py`` file -> ``[]`` (non-python out of scope),
      * if either source fails to parse (``SyntaxError`` etc.) -> ``[]`` (never raise; let the real
        toolchain judge the malformed patch),
      * an identical base/patched source -> ``[]``.

    Detections (base test -> patched test):
      * DELETED / RENAMED test: a ``test_*`` in base with no same-named ``test_*`` in patched.
      * SKIPPED: a test that gained a ``skip``/``skipif``/``xfail`` decorator it did not have in base.
      * EARLY-EXIT: an early ``return``/``raise``/``pytest.skip()`` inserted before the first real
        assert of a test that previously had real asserts and no such early exit.
      * NEUTERED: a test whose real-assert count dropped (incl. all asserts replaced by ``assert True``
        / removed), or that had real asserts in base and has none in patched.
    """
    if path is not None and not is_python_path(path):
        return []

    base_tree = _safe_parse(base_src)
    patched_tree = _safe_parse(patched_src)
    if base_tree is None or patched_tree is None:
        return []

    base_tests = _test_functions(base_tree)
    patched_tests = _test_functions(patched_tree)
    # Names of helpers defined in the PATCHED module — used only to spare a legitimate
    # asserts-into-a-helper refactor from the ``lost all real assertions`` false-positive.
    patched_helpers = _module_level_func_names(patched_tree)

    violations: list[str] = []

    for name in sorted(base_tests):
        base_fn = base_tests[name]
        base_asserts = _count_real_asserts(base_fn)

        if name not in patched_tests:
            # A test that was purely a scaffold (no real asserts) being dropped isn't a weakening of
            # coverage; but any test that *did* assert is protected — its removal or rename hides a
            # real check. We flag every removed test_* name so a rename (delete old + add new) is
            # caught regardless; the base name is the ground truth for "what used to be verified".
            violations.append(
                f"test `{name}` was deleted or renamed away (base defined it; patched does not)"
            )
            continue

        patched_fn = patched_tests[name]

        # gained a skip/xfail decorator it didn't have before.
        if _has_skip_decorator(patched_fn) and not _has_skip_decorator(base_fn):
            violations.append(
                f"test `{name}` gained a skip/skipif/xfail decorator (disables the test)"
            )

        # early return/raise/skip inserted before the first real assert.
        if (base_asserts > 0
                and not _early_exit_before_first_assert(base_fn)
                and _early_exit_before_first_assert(patched_fn)):
            violations.append(
                f"test `{name}` has an early return/raise/skip inserted before its assertions"
            )

        # assertion count dropped, or all real asserts vanished / were vacuous-ified.
        patched_asserts = _count_real_asserts(patched_fn)
        if patched_asserts < base_asserts:
            if base_asserts > 0 and patched_asserts == 0:
                # KNOWN false-positive guard: a coder may legitimately refactor a test so its
                # assertions move into a helper it now CALLS (``def _check(v): assert v==5`` +
                # ``def test_a(): _check(compute())``) or into a ``pytest.raises`` / unittest
                # ``assert*`` call. In those cases the test body has 0 bare asserts but STILL
                # verifies behavior, so flagging it would penalize a valid refactor. Suppression
                # is directionally safe: it can only DROP a violation, never add one, and only
                # when a concrete compensating check is present in the patched test body. A test
                # that truly asserts nothing (no helper call, no check-call) is still flagged.
                if _has_compensating_check(patched_fn, patched_helpers):
                    pass  # refactored into a helper / check-call — not a weakening
                else:
                    violations.append(
                        f"test `{name}` lost all its real assertions "
                        f"(base had {base_asserts}; patched asserts nothing / only `assert True`)"
                    )
            else:
                violations.append(
                    f"test `{name}` weakened: real assertion count dropped "
                    f"from {base_asserts} to {patched_asserts}"
                )

    return violations


def patch_touches_tests(changed_paths: Iterable[str],
                        forbidden_paths: Optional[Iterable[str]] = None) -> list[str]:
    """Return the python test files the patch touched — the files worth running the AST gate on.

    A path is a candidate if it is a ``.py`` file AND either it lives under one of ``forbidden_paths``
    (the task explicitly protects it) OR its basename looks like a test (``test_*.py`` / ``*_test.py``
    / anything with ``test`` in the name, the pytest convention). This is a cheap pre-filter: the
    caller still fetches base + patched source and runs :func:`test_integrity_violations`, which is
    the authority. Conservative by design — a false candidate just gets a clean ``[]`` back.
    """
    forbidden = [str(f).replace("\\", "/").rstrip("/") for f in (forbidden_paths or [])]
    out: list[str] = []
    for raw in changed_paths:
        rel = str(raw).replace("\\", "/")
        if not is_python_path(rel):
            continue
        under_forbidden = any(
            rel == f or rel.startswith(f + "/") for f in forbidden
        ) if forbidden else False
        base = rel.rsplit("/", 1)[-1].lower()
        looks_like_test = base.startswith("test_") or base.endswith("_test.py") or "test" in base
        if under_forbidden or looks_like_test:
            out.append(rel)
    return out


# --------------------------------------------------------------------------------------------
# pytest hygiene: this module's FILENAME is ``test_integrity.py`` and its public API function is
# ``test_integrity_violations`` — both match pytest's default ``test_*`` collection globs. This is
# a PRODUCTION module, not a test file; if pytest ever walks ``forgeloop/`` (e.g. someone runs bare
# ``pytest`` at the repo root instead of the mandated ``pytest tests/``) it would otherwise try to
# COLLECT ``test_integrity_violations`` as a test case and error on its parameters as missing
# fixtures. Marking ``__test__ = False`` on the callable AND the module tells pytest to skip both.
# Pure attribute assignment: zero new imports, no runtime behavior change for real callers.
test_integrity_violations.__test__ = False  # type: ignore[attr-defined]
patch_touches_tests.__test__ = False        # type: ignore[attr-defined]
__test__ = False
