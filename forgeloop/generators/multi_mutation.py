"""Multi-file / coordinated bug injection — compose >=2 single-site mutations into ONE task.

Where :mod:`forgeloop.generators.mutations` (and the Batch-3 AST families in
:mod:`forgeloop.generators.ast_mutations`) each emit INDEPENDENT single-site mutations, and
:func:`forgeloop.generators.ast_mutations.combine_mutations` fuses k=2 SAME-file, same-line-count
in-place edits, this module GENERALIZES that idea to the SWE-smith (2504.21798) / BugPilot
(2512.18552) regime: a coordinated bug that spans ``order`` DISTINCT sites which may live in
DIFFERENT files. The result is a harder, more NATURAL synthetic bug than any single-site mutation.

``compose_multi`` fuses ``order`` single-site mutations that touch DISTINCT ``(file, line)`` sites
into one :class:`MultiMutation` carrying a per-file ``{file: mutated_text}`` map. It reuses the
reference-anchored line-splice model of :mod:`forgeloop.verifiers.higher_order_mutation` /
``ast_mutations.combine_mutations``: every single-site mutation's ``mutated_text`` is the FULL file
after its one edit relative to the shared original, so an edit's footprint is the SET of line numbers
whose text differs from that file's original. Within a file, two edits fuse by splicing their
disjoint changed lines back onto the original; across files, each file simply carries its own edit.

CRITICAL — no model, no local validity verdict. This module ONLY enumerates candidate composites and
materializes their files. Whether a composite is a VALID task (actually breaks the checks, and whose
ground-truth restore makes them pass again) is decided by the REAL verifier at generation time in
:func:`forgeloop.generators.generator.generate_tasks`, never here.

Composition rules (deterministic, NEVER raises):
  * Only PURE IN-PLACE edits that PRESERVE a file's line COUNT compose by line-splicing. A
    line-DELETING family (``remove_*`` / ``delete_statement``) shifts every following line, so its
    ``mutated_text`` can't be spliced against the original without corrupting the other edit's line
    indices — such an edit may still be the SOLE edit in its file within a composite (its whole file
    is carried verbatim), it just can't be fused with a SECOND edit in the SAME file.
  * DISTINCT sites only: two edits at the same ``(file, line)`` never fuse; duplicate ``mutated_text``
    for a file is dropped. A composite must genuinely change ``order`` distinct sites.
  * Each edit must genuinely change its file (an edit whose ``mutated_text`` equals the file original
    contributes nothing and is skipped).

Pure stdlib (``itertools`` + the shared :class:`~forgeloop.generators.mutations.Mutation` dataclass +
:class:`pathlib.Path`). No torch, no numpy, no network.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from forgeloop.generators.mutations import Mutation


# --------------------------------------------------------------------------------------------
# The composite mutation
# --------------------------------------------------------------------------------------------
@dataclass
class MultiMutation:
    """A coordinated composite of ``order`` single-site edits across one or more files.

    ``mutated_files`` maps each changed repo-relative file to its FULL new contents (the file after
    ALL of this composite's edits in that file). ``sites`` records one ``(file, line, op_name)`` per
    fused single-site edit (``order`` of them). ``description`` is a human-readable summary. The
    VALIDITY of the composite (does it break the checks?) is NOT decided here — the real verifier
    decides at generation time.
    """
    name: str                                    # always "multi_mutation"
    order: int                                   # number of distinct sites fused
    mutated_files: dict[str, str]                # {file: full mutated contents}
    sites: list[tuple[str, int, str]] = field(default_factory=list)  # (file, 1-based line, op)
    description: str = ""

    @property
    def files_changed(self) -> list[str]:
        """Sorted repo-relative paths this composite edits (every key of ``mutated_files``)."""
        return sorted(self.mutated_files)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "order": self.order,
            "files_changed": self.files_changed,
            "mutated_files": dict(self.mutated_files),
            "sites": [list(s) for s in self.sites],
            "description": self.description,
        }

    def materialize(self, workspace: str | Path) -> list[str]:
        """Write EVERY file of this composite into ``workspace``. Returns the paths written.

        A thin convenience wrapper around :func:`materialize_multi` so callers holding a
        MultiMutation can lay it down directly. Does NOT enforce allowed/forbidden policy — the
        generator materializes through the sandbox / ``patch_apply`` when policy matters; this
        helper is for local enumeration/tests.
        """
        return materialize_multi(workspace, self.mutated_files)


def materialize_multi(workspace: str | Path, mutated_files: dict[str, str]) -> list[str]:
    """Write each ``{rel_path: contents}`` under ``workspace`` (parents created). Returns paths.

    Plain filesystem materialization (no permission checks) used for enumeration and offline tests;
    the generator lays composites down through the sandbox's policy-checked ``materialize_files``.
    Paths are written in sorted order for determinism.
    """
    root = Path(workspace)
    written: list[str] = []
    for rel in sorted(mutated_files):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(mutated_files[rel], encoding="utf-8")
        written.append(rel)
    return written


# --------------------------------------------------------------------------------------------
# Composition internals (mirror of higher_order_mutation / ast_mutations recovery + splice)
# --------------------------------------------------------------------------------------------
def _changed_linenos(original: str, mutated: str) -> set[int]:
    """1-based line numbers whose text differs between ``original`` and ``mutated``.

    A single-site mutant keeps every line except the one(s) it edited, so this is that mutant's edit
    footprint against the shared original. Same contract as
    ``higher_order_mutation._changed_linenos`` / ``ast_mutations._changed_linenos`` (kept local so
    this module doesn't reach into another module's private helper)."""
    o = original.splitlines()
    m = mutated.splitlines()
    changed: set[int] = set()
    for i in range(max(len(o), len(m))):
        ol = o[i] if i < len(o) else None
        ml = m[i] if i < len(m) else None
        if ol != ml:
            changed.add(i + 1)
    return changed


def _recover_original(group: list[Mutation]) -> Optional[str]:
    """Recover a file's shared pre-mutation source from single-edit candidates by per-line vote.

    Each candidate changes only its own site, keeping every OTHER line at its original value, so the
    per-line plurality across the group is the original — provided some value holds a STRICT majority.
    Requires uniform line count and rejects any line whose top value ties the runner-up (ambiguous ->
    bail), so a wrong original is never fabricated. Returns None if the group is empty, unaligned, or
    any line is ambiguous. Same contract as ``ast_mutations._recover_original`` /
    ``higher_order_mutation._recover_reference``. Callers who KNOW the true source should thread it in
    via ``compose_multi(originals=...)`` rather than rely on this recovery.
    """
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
        # `top > n / 2` <=> `top * 2 > n`; a tie (top == runner_up) is ambiguous.
        if top == runner_up or top * 2 <= n:
            return None
        best = max(counts.items(), key=lambda kv: kv[1])[0]
        original.append(best)
    trailing_nl = any(c.mutated_text.endswith("\n") for c in group)
    return "\n".join(original) + ("\n" if trailing_nl else "")


@dataclass
class _FileEdit:
    """One single-site edit within a file: the source Mutation + its changed-line footprint."""
    mut: Mutation
    lines: frozenset[int]


def _splice_within_file(original: str, edits: list[_FileEdit]) -> Optional[str]:
    """Overlay each edit's changed lines onto the file ``original``; None if any edit isn't a
    same-length in-place substitution (a line-count-changing edit can't be spliced cleanly)."""
    orig_lines = original.splitlines()
    out = list(orig_lines)
    for e in edits:
        mlines = e.mut.mutated_text.splitlines()
        if len(mlines) != len(orig_lines):
            return None  # line-count-changing edit — cannot be spliced against the original
        for ln in e.lines:
            if ln - 1 >= len(mlines):
                return None
            out[ln - 1] = mlines[ln - 1]
    trailing_nl = original.endswith("\n") or any(
        e.mut.mutated_text.endswith("\n") for e in edits)
    return "\n".join(out) + ("\n" if trailing_nl else "")


def _file_from_edits(original: str, edits: list[_FileEdit]) -> Optional[str]:
    """Full contents of a file after applying ``edits`` (1 or more) to its ``original``.

    A single edit just carries its own ``mutated_text`` verbatim (this is how a line-DELETING family
    still participates — as the sole edit in its file). Two-or-more edits in the same file must all be
    same-length in-place substitutions and are line-spliced; the fused text must actually change the
    original at the FULL union of edited lines (no edit silently reproduced the original)."""
    if not edits:
        return None
    if len(edits) == 1:
        text = edits[0].mut.mutated_text
        return text if text != original else None
    fused = _splice_within_file(original, edits)
    if fused is None:
        return None
    union: set[int] = set()
    for e in edits:
        union |= set(e.lines)
    fused_changed = _changed_linenos(original, fused)
    if not (union <= fused_changed) or len(fused_changed) < len(edits):
        return None
    return fused


def _prep_file_edits(group: list[Mutation], original: str) -> list[_FileEdit]:
    """Turn a file's single-site Mutations into de-duplicated _FileEdits vs the shared ``original``.

    Drops candidates that don't change the file, and collapses candidates with the SAME changed-line
    footprint AND the same resulting text (duplicate site+edit). Keeps one _FileEdit per distinct
    (changed-lines, mutated_text) so composition never fuses a site with itself."""
    edits: list[_FileEdit] = []
    seen: set[tuple[frozenset[int], str]] = set()
    for mut in group:
        if mut.mutated_text == original:
            continue  # no-op edit relative to the true original
        ch = frozenset(_changed_linenos(original, mut.mutated_text))
        if not ch:
            continue
        key = (ch, mut.mutated_text)
        if key in seen:
            continue
        seen.add(key)
        edits.append(_FileEdit(mut=mut, lines=ch))
    return edits


def _sites_of(edits: list[_FileEdit], file: str) -> list[tuple[str, int, str]]:
    """(file, min-changed-line, op-name) for each edit — a stable identifier per single-site edit."""
    out: list[tuple[str, int, str]] = []
    for e in edits:
        line = min(e.lines) if e.lines else 0
        out.append((file, line, e.mut.name))
    return out


def compose_multi(mutations_by_file: dict[str, list[Mutation]], order: int = 2,
                  max_out: Optional[int] = None,
                  originals: Optional[dict[str, str]] = None) -> list[MultiMutation]:
    """Fuse ``order`` single-site mutations touching DISTINCT sites into composite MultiMutations.

    ``mutations_by_file`` maps each repo-relative source file to its list of single-site
    :class:`Mutation` candidates (exactly what the generator produces per file via ``mutate_text``).
    Each Mutation carries the FULL file after its one edit in ``mutated_text``. This function chooses
    every combination of ``order`` edits whose ``(file, line)`` sites are all DISTINCT — the edits may
    span different files or sit in the same file — and produces one MultiMutation per valid
    combination, carrying the per-file ``{file: mutated_text}`` result of applying ALL its edits.

    ``order`` semantics: ``order <= 1`` returns ``[]`` (there is nothing to compose — order-1 is the
    existing single-site path). ``order`` may exceed 2 (order-3+ composites are enumerated the same
    way). If fewer than ``order`` distinct sites exist across all files, returns ``[]``.

    Same-file fusion only line-splices PURE IN-PLACE, line-count-PRESERVING edits (see the module
    docstring); when two chosen edits land in the same file and one changes the file's line count,
    that combination is skipped. Cross-file edits always compose (each file carries its own edit).

    ``originals`` (RECOMMENDED): the TRUE shared pre-mutation source per file. When provided it anchors
    every edit's footprint exactly — the honest signal, since the generator always knows the originals.
    When omitted, each file's original is recovered from its own single-site candidates by per-line
    majority vote (the recovery ``ast_mutations.combine_mutations`` uses); a file whose original cannot
    be recovered (too few candidates, ambiguous vote) contributes no edits.

    ``max_out`` bounds the number of composites returned. Deterministic (input order preserved).
    NEVER raises: any per-file/per-combination failure is skipped, not propagated.
    """
    try:
        return _compose_multi_impl(mutations_by_file, order, max_out, originals)
    except Exception:
        # Contract: composition NEVER raises out of this function. A malformed input degrades to [].
        return []


def _compose_multi_impl(mutations_by_file: dict[str, list[Mutation]], order: int,
                        max_out: Optional[int],
                        originals: Optional[dict[str, str]]) -> list[MultiMutation]:
    if order <= 1 or not mutations_by_file:
        return []

    # 1) Per file: establish the shared original (threaded truth preferred; else recover it) and turn
    #    the file's single-site candidates into de-duplicated _FileEdits vs that original.
    per_file_edits: dict[str, list[_FileEdit]] = {}
    per_file_original: dict[str, str] = {}
    for file, group in mutations_by_file.items():
        if not group:
            continue
        original = None
        if originals is not None:
            original = originals.get(file)
        if original is None:
            original = _recover_original(group)
        if original is None:
            continue
        edits = _prep_file_edits(group, original)
        if not edits:
            continue
        per_file_edits[file] = edits
        per_file_original[file] = original

    # A flat pool of (file, edit-index) SITES; a composite picks `order` of them with all-distinct
    # (file, line) coordinates. Total distinct sites must be at least `order`.
    site_pool: list[tuple[str, int]] = []
    for file, edits in per_file_edits.items():
        for i in range(len(edits)):
            site_pool.append((file, i))
    if len(site_pool) < order:
        return []

    out: list[MultiMutation] = []
    seen: set[tuple] = set()

    for combo in itertools.combinations(site_pool, order):
        # Group the chosen sites by file.
        by_file: dict[str, list[int]] = {}
        for file, idx in combo:
            by_file.setdefault(file, []).append(idx)

        # Reject any pair sharing a (file, line): a composite must touch `order` DISTINCT sites.
        distinct = True
        for file, idxs in by_file.items():
            edits = per_file_edits[file]
            line_union: set[int] = set()
            overlap = False
            for i in idxs:
                ls = set(edits[i].lines)
                if line_union & ls:
                    overlap = True
                    break
                line_union |= ls
            if overlap:
                distinct = False
                break
        if not distinct:
            continue

        # Apply each file's chosen edits; skip the whole combination if any file can't fuse cleanly.
        mutated_files: dict[str, str] = {}
        sites: list[tuple[str, int, str]] = []
        ok = True
        for file, idxs in by_file.items():
            edits = per_file_edits[file]
            chosen = [edits[i] for i in idxs]
            fused = _file_from_edits(per_file_original[file], chosen)
            if fused is None:
                ok = False
                break
            mutated_files[file] = fused
            sites.extend(_sites_of(chosen, file))
        if not ok or not mutated_files:
            continue

        # A composite must genuinely touch `order` distinct sites across its files.
        if len(sites) != order:
            continue

        # De-dup identical composites (same per-file result), independent of enumeration order.
        key = tuple(sorted((f, t) for f, t in mutated_files.items()))
        if key in seen:
            continue
        seen.add(key)

        sites_sorted = sorted(sites)
        files_touched = sorted(mutated_files)
        if len(files_touched) > 1:
            desc = (f"order-{order} multi-FILE composite across {files_touched}: "
                    + " + ".join(f"`{op}`({f}:{ln})" for f, ln, op in sites_sorted))
        else:
            desc = (f"order-{order} composite in {files_touched[0]}: "
                    + " + ".join(f"`{op}`(line {ln})" for _f, ln, op in sites_sorted))
        out.append(MultiMutation(
            name="multi_mutation",
            order=order,
            mutated_files=mutated_files,
            sites=sites_sorted,
            description=desc,
        ))
        if max_out is not None and len(out) >= max_out:
            return out
    return out
