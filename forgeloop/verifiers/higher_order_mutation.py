"""Higher-order (combinatorial) mutation testing — a HARDER kill-rate gate. **reward = reality.**

The Batch-1 mutation-score gate (:func:`forgeloop.verifiers.audit.mutation_kill_rate`) measures how
many SINGLE-SITE mutants a task's checks kill. That is already an executed measure of check
discriminativeness, but it has a blind spot Jia & Harman named *fault coupling* (higher-order
mutation, arXiv 1608.02436): some coverage holes only appear when TWO independent faults COMPOSE.
A check can catch each single mutation on its own yet miss their combination — e.g. two edits whose
individual effects each trip an assertion, but whose composition happens to cancel back to a value
the (too-weak) checks accept. Enumerating only order-1 mutants can never surface that hole.

This module composes ``order`` NON-OVERLAPPING single-site mutants ON THE SAME FILE into one
higher-order :class:`~forgeloop.generators.mutations.Mutation`, then runs each composed mutant through
the REAL verifier and reports the kill rate — exactly the Batch-1 machinery, only with a stronger,
harder-to-fool mutant population. Nothing here judges correctness: the kill/survive verdict is purely
the real toolchain's, produced by the SAME reset -> materialize reference -> overlay mutant ->
``run_verifier`` -> ``classify_failure`` path the Batch-1 single-site gate uses (its public building
blocks — ``_diagnostic_sandbox`` / ``run_verifier`` / ``classify_failure`` / ``materialize_files`` —
are reused verbatim; ``order == 1`` delegates straight back to ``mutation_kill_rate``).

Composition model (line-splice, deterministic, never raises)
------------------------------------------------------------
Every single-site mutant's ``mutated_text`` is the FULL file after ITS one edit relative to the shared
``reference`` source. We derive each edit as the SET of line numbers whose text differs from the
reference, then splice ``order`` edits that touch DISJOINT lines back onto the reference line-by-line
so every edit survives. This subsumes — and, for the mixed regex+AST case, generalizes —
:func:`forgeloop.generators.ast_mutations.combine_mutations` (which fuses k=2 same-file, same-line-count
in-place edits): we reuse ``combine_mutations`` for the k=2 case it already handles well (threading the
TRUE reference in as ``original_text`` so its majority-vote recovery is bypassed), then supplement with
the same-length line-splice for order>=2 and for cross-family (regex + AST) pairs it cannot bucket.

Only PURE IN-PLACE edits that preserve the file's line COUNT compose by line-splicing: a line-DELETING
family (``remove_*`` / ``delete_statement``) shifts every following line, so its ``mutated_text`` cannot
be spliced against the reference without corrupting the other edit's line indices. Such mutants are
simply not composed (they still contribute at order 1). Overlapping (same-line) compositions, and any
fusion whose result doesn't actually change the reference at ``order`` distinct sites, are dropped. The
composed source must still ``ast.parse`` for Python (we only ship compilable regressions); a non-Python
mutant is spliced structurally and its kill/survive is left to the real verifier.

Pure stdlib + the existing ForgeLoop modules; no torch, no transformers, no network. Runs on the
LocalSandbox against a throwaway git workspace, identically to the Batch-1 gate.
"""
from __future__ import annotations

import ast
import itertools
from pathlib import Path
from typing import Optional

from forgeloop.generators.mutations import Mutation, mutate_text
from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.verifiers.audit import (KillReport, MutantResult, _diagnostic_sandbox,
                                       mutation_kill_rate)
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier


# --------------------------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------------------------
def _changed_linenos(reference: str, mutated: str) -> set[int]:
    """1-based line numbers whose text differs between ``reference`` and ``mutated``.

    A single-site mutant keeps every line except the one(s) it edited, so this is that mutant's edit
    footprint against the shared reference. Mirrors ``ast_mutations._changed_linenos`` (kept local so
    this module doesn't reach into another module's private helper)."""
    o = reference.splitlines()
    m = mutated.splitlines()
    changed: set[int] = set()
    for i in range(max(len(o), len(m))):
        ol = o[i] if i < len(o) else None
        ml = m[i] if i < len(m) else None
        if ol != ml:
            changed.add(i + 1)
    return changed


def _reparse_ok(src: str, language: Optional[str]) -> bool:
    """Gate a composed mutant on still being COMPILABLE where we can cheaply check it.

    ``language == "python"``: it MUST ``ast.parse`` (we only ship compilable Python regressions).
    ``language`` is a KNOWN non-Python (e.g. "rust"): no stdlib parser here, so accept the structural
    splice and let the REAL verifier (compiler/tests) deliver the verdict — consistent with the token
    operators that already degrade gracefully across Python and Rust.
    ``language is None`` (unknown): best-effort — accept unless it fails a Python parse AND clearly
    looks like Python, so a genuinely broken Python composite is still dropped while a Rust composite
    (which won't parse as Python) is kept for the real compiler to judge."""
    if language is not None and language != "python":
        return True
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError):
        if language == "python":
            return False
        # Unknown language: only drop if it plainly looks like Python (so we don't discard valid Rust).
        looks_python = ("def " in src or "class " in src or "import " in src) and "{" not in src[:40]
        return not looks_python


def _splice(ref_lines: list[str], edits: list[tuple[Mutation, set[int]]],
            trailing_nl: bool) -> Optional[str]:
    """Overlay each edit's changed lines onto the reference; None if any edit isn't a same-length
    in-place substitution (line-count-changing families can't be line-spliced cleanly)."""
    out = list(ref_lines)
    for mut, lines in edits:
        mlines = mut.mutated_text.splitlines()
        if len(mlines) != len(ref_lines):
            return None  # a line-count-changing edit cannot be spliced against the reference
        for ln in lines:
            if ln - 1 >= len(mlines):
                return None
            out[ln - 1] = mlines[ln - 1]
    return "\n".join(out) + ("\n" if trailing_nl else "")


def compose_mutants(single_site_mutants: list[Mutation], order: int = 2,
                    max_out: Optional[int] = None,
                    reference_files: Optional[dict[str, str]] = None,
                    language: Optional[str] = None) -> list[Mutation]:
    """Fuse ``order`` NON-OVERLAPPING single-site mutants on the SAME file into higher-order Mutations.

    ``single_site_mutants`` is a flat list of single-site :class:`Mutation` objects (each carries the
    FULL file after its one edit, in ``mutated_text``, plus the ``file`` it applies to). We group by
    ``file``, then within each file choose every combination of ``order`` mutants whose edits touch
    DISJOINT lines and splice them onto the shared reference so all ``order`` edits land. Composition
    is deterministic (input order preserved); duplicates, no-ops (fewer than ``order`` distinct sites
    actually changed), and non-parseable Python fusions are dropped. This function NEVER raises.

    ``reference_files`` (RECOMMENDED): the TRUE shared pre-mutation source per file. When provided it
    anchors the line-splice exactly (each mutant's edit footprint is measured against it) — the honest
    signal, since the caller always knows the reference. When omitted, the reference for a file is
    reconstructed from the single-site mutants themselves: each mutant changes only its own line, so
    the per-line majority across the group recovers the original (this is exactly the recovery
    :func:`~forgeloop.generators.ast_mutations.combine_mutations` uses; we prefer to be handed the
    truth).

    ``order`` semantics: ``order <= 1`` returns ``[]`` (there is nothing to compose — order-1 is the
    existing single-site gate). ``order == 2`` on same-line-count in-place edits is exactly what
    ``combine_mutations`` fuses, and we defer to it there (reuse, not duplication); ``order >= 3`` and
    mixed regex+AST pairs use this module's line-splice generalization.

    Only PURE IN-PLACE, line-count-PRESERVING edits compose (see the module docstring): a mutant whose
    ``mutated_text`` has a different line count than the reference is skipped for composition.

    ``language`` (optional) gates the compose-time reparse: "python" requires the fused text to
    ``ast.parse``; a known non-Python language skips the parse (the real compiler judges it); None
    (unknown) drops only fusions that fail a Python parse AND look like Python.
    """
    if order <= 1 or len(single_site_mutants) < order:
        return []

    # Group by file — only mutants sharing an original file can be fused into one mutant.
    by_file: dict[str, list[Mutation]] = {}
    for m in single_site_mutants:
        by_file.setdefault(m.file, []).append(m)

    out: list[Mutation] = []
    seen: set[tuple[str, str]] = set()

    for file, group in by_file.items():
        if len(group) < order:
            continue

        # Establish the shared reference for THIS file (threaded truth preferred; else recover it).
        reference = None
        if reference_files is not None:
            reference = reference_files.get(file)
        if reference is None:
            reference = _recover_reference(group)
        if reference is None:
            continue
        ref_lines = reference.splitlines()
        trailing_nl = reference.endswith("\n") or any(
            m.mutated_text.endswith("\n") for m in group)

        # Keep only same-length in-place edits that actually change the reference at >=1 line;
        # a line-count-changing family can't be line-spliced, so it never composes here.
        edits: list[tuple[Mutation, set[int]]] = []
        for m in group:
            if len(m.mutated_text.splitlines()) != len(ref_lines):
                continue
            ch = _changed_linenos(reference, m.mutated_text)
            if ch:
                edits.append((m, ch))
        if len(edits) < order:
            continue

        for combo in itertools.combinations(edits, order):
            # Reject any pair that touches a shared line — overlapping edits can't both survive.
            line_sets = [ln for _m, ln in combo]
            union: set[int] = set()
            overlap = False
            for ls in line_sets:
                if union & ls:
                    overlap = True
                    break
                union |= ls
            if overlap:
                continue

            fused = _splice(ref_lines, list(combo), trailing_nl)
            if fused is None:
                continue
            # Every edit must actually have landed: the fused file must differ from the reference at
            # the FULL union of edited lines (so no edit silently reproduced the original line).
            fused_changed = _changed_linenos(reference, fused)
            if not (union <= fused_changed) or len(fused_changed) < order:
                continue
            if not _reparse_ok(fused, language):
                continue

            key = (file, fused)
            if key in seen:
                continue
            seen.add(key)

            names = [m.name for m, _ln in combo]
            sites = [sorted(ln) for _m, ln in combo]
            out.append(Mutation(
                name="higher_order",
                file=file,
                mutated_text=fused,
                description=(f"order-{order} composite: "
                             + " + ".join(f"`{n}`(lines {s})" for n, s in zip(names, sites))),
            ))
            if max_out is not None and len(out) >= max_out:
                return out

    # REUSE the Batch-3 patch-COMBINATION meta-op for the k=2 case it already handles: it buckets
    # same-line-count in-place edits per file and fuses them, threading the TRUE reference in as
    # `original_text` (which bypasses its majority-vote recovery). This is a belt-and-braces net for
    # order-2 AST-family fusions our reference-anchored splice above may bucket differently; results
    # are relabeled to the `higher_order` name and de-duplicated against what we already emitted.
    if order == 2:
        from forgeloop.generators.ast_mutations import combine_mutations
        # combine_mutations groups internally by file and only reads mutated_text/file, so a single
        # call over the flat list covers every file. It takes ONE original_text; call it per-file so
        # each group is anchored on its own true reference.
        for file, group in by_file.items():
            ref = None
            if reference_files is not None:
                ref = reference_files.get(file)
            try:
                fused_list = combine_mutations(group, k=2, max_out=max_out, original_text=ref)
            except Exception:
                fused_list = []
            for fm in fused_list:
                key = (fm.file, fm.mutated_text)
                if key in seen:
                    continue
                if not _reparse_ok(fm.mutated_text, language):
                    continue
                seen.add(key)
                out.append(Mutation(
                    name="higher_order",
                    file=fm.file,
                    mutated_text=fm.mutated_text,
                    description=f"order-2 composite (combine_mutations): {fm.description}",
                ))
                if max_out is not None and len(out) >= max_out:
                    return out
    return out


def _recover_reference(group: list[Mutation]) -> Optional[str]:
    """Recover the shared pre-mutation file from a group of single-edit candidates by per-line vote.

    Each candidate changes only its own site, keeping every OTHER line original, so the per-line
    plurality across the group is the original — provided some value holds a strict majority. We
    require uniform line count and reject any line whose top value ties the runner-up (ambiguous ->
    bail), so a wrong reference is never fabricated. Callers should thread the true source in via
    ``reference_files=`` instead of relying on this. Returns None if the group is empty, unaligned,
    or any line is ambiguous. (Same contract as ``ast_mutations._recover_original``.)"""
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
        if top == runner_up or top * 2 <= n:
            return None
        best = max(counts.items(), key=lambda kv: kv[1])[0]
        original.append(best)
    trailing_nl = any(c.mutated_text.endswith("\n") for c in group)
    return "\n".join(original) + ("\n" if trailing_nl else "")


# --------------------------------------------------------------------------------------------
# Higher-order kill rate
# --------------------------------------------------------------------------------------------
def higher_order_kill_rate(task, reference_files: dict[str, str], order: int = 2,
                           include_ast: bool = False,
                           sandbox: Optional[LocalSandbox] = None,
                           max_mutants: Optional[int] = None) -> KillReport:
    """Kill rate of ORDER-``order`` composite mutants of ``reference_files``. **reward = reality.**

    Enumerate single-site mutants of every reference file (via ``mutate_text``, honoring
    ``include_ast`` to also draw the Batch-3 AST families), compose them to ``order`` non-overlapping
    edits per file with :func:`compose_mutants`, then run EACH composite through the REAL verifier and
    report the fraction the checks KILL. ``order == 1`` is the existing single-site behavior and is
    delegated verbatim to :func:`forgeloop.verifiers.audit.mutation_kill_rate` (byte-identical). No
    model is ever consulted — the kill/survive verdict is purely the real verifier's, produced by the
    Batch-1 materialize -> ``run_verifier`` path.

    ``max_mutants`` caps the composed population (applied after composition) to bound audit time. If
    ``sandbox`` is None a throwaway diagnostic LocalSandbox is built and prepared for the task by the
    underlying gate.
    """
    if order <= 1:
        # order-1 is exactly the existing single-site gate — do not reimplement it.
        return mutation_kill_rate(task, reference_files, sandbox=sandbox,
                                  max_mutants=max_mutants)

    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)
    report = KillReport(task_id=task.task_id)

    # 1) Enumerate single-site mutants across every reference file (regex + optionally AST families).
    singles: list[Mutation] = []
    for rel, text in reference_files.items():
        for mut in mutate_text(text, task.language, rel, include_ast=include_ast):
            singles.append(mut)

    # 2) Compose to `order`, anchoring on the TRUE reference so the line-splice is exact.
    composites = compose_mutants(singles, order=order, max_out=max_mutants,
                                 reference_files=reference_files, language=task.language)

    # 3) Run each composite through the REAL verifier via the SAME materialize -> run_verifier path
    #    the Batch-1 single-site gate uses (reset -> lay down the full reference tree -> overlay the
    #    composite file -> run the real checks -> classify). This is the ONLY place a verdict is
    #    decided, and it is purely the real toolchain's — no model, ever.
    for mut in composites:
        if mut.mutated_text == reference_files.get(mut.file):
            # A no-op composite (identical to the reference) is unkillable by definition; counting it
            # would unfairly deflate kill_rate. (compose_mutants already drops these; belt-and-braces.)
            continue
        sandbox.reset()
        try:
            materialize_files(Path(sandbox.workspace), reference_files,
                              task.allowed_paths, task.forbidden_paths)
            materialize_files(Path(sandbox.workspace), {mut.file: mut.mutated_text},
                              task.allowed_paths, task.forbidden_paths)
        except PathViolation:
            # A composite only edits reference files we already accept; a violation means the
            # reference itself is out of policy — skip, don't count (mirrors the Batch-1 gate).
            continue
        results, passed = run_verifier(sandbox, task)
        ftype = "none" if passed else classify_failure(results, task.language)[0]
        report.mutants.append(MutantResult(
            name=mut.name, file=mut.file, description=mut.description,
            killed=not passed, failure_type=ftype,
        ))

    report.total = len(report.mutants)
    report.killed = sum(1 for m in report.mutants if m.killed)
    report.kill_rate = report.killed / report.total if report.total else 0.0

    if own_sandbox:
        sandbox.cleanup()
    return report
