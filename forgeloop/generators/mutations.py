"""Mutation operators for bug injection.

Each operator takes source text (+ language) and returns a list of candidate
single-site mutations. Operators are deliberately token/regex-based (no full parser)
so they apply to both Python and Rust and degrade gracefully: if no applicable site
exists, the operator simply returns an empty list.

A mutation is represented by `Mutation` (name/file/mutated_text/description). The
public entry point is `mutate_text(text, language, file)` which runs every operator
and returns all independent single-site candidates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Callable


@dataclass
class Mutation:
    name: str          # operator name, e.g. "flip_comparison"
    file: str          # path of the file this mutation applies to
    mutated_text: str  # full new file contents (single site changed)
    description: str    # human-readable description of the change

    def to_dict(self) -> dict:
        return asdict(self)


# An operator: (text, file) -> list[Mutation]. Language is bound at registry time.
Operator = Callable[[str, str], list[Mutation]]


def _line_is_commenty(line: str, language: str) -> bool:
    s = line.lstrip()
    if language == "python":
        return s.startswith("#")
    # rust / c-like
    return s.startswith("//") or s.startswith("*") or s.startswith("/*")


def _apply_at(text: str, line_idx: int, new_line: str) -> str:
    lines = text.splitlines(keepends=True)
    orig = lines[line_idx]
    nl = ""
    if orig.endswith("\r\n"):
        nl = "\r\n"
    elif orig.endswith("\n"):
        nl = "\n"
    lines[line_idx] = new_line + nl
    return "".join(lines)


# --- 1. flip comparison operator ------------------------------------------------
# Order matters: longer tokens first so "==" is not split by "=", ">=" not by ">".
_COMP_FLIP = [
    ("==", "!="),
    ("!=", "=="),
    (">=", "<"),
    ("<=", ">"),
    # bare < and > flipped to their "opposite-ish" partners (handled after compound)
    ("<", ">="),
    (">", "<="),
]
# We must avoid touching compound operators while flipping a bare "<" or ">".
_COMP_TOKEN_RE = re.compile(r"==|!=|>=|<=|<|>")


def flip_comparison(text: str, file: str) -> list[Mutation]:
    flip_map = {a: b for a, b in _COMP_FLIP}
    out: list[Mutation] = []
    for li, line in enumerate(text.splitlines()):
        for m in _COMP_TOKEN_RE.finditer(line):
            tok = m.group(0)
            # skip assignment/arrow contexts for bare angle brackets handled below
            repl = flip_map[tok]
            new_line = line[: m.start()] + repl + line[m.end():]
            out.append(Mutation(
                name="flip_comparison",
                file=file,
                mutated_text=_apply_at(text, li, new_line),
                description=f"line {li + 1}: flip comparison `{tok}` -> `{repl}`",
            ))
    return out


# --- 2. flip boolean connective -------------------------------------------------
def flip_boolean(text: str, file: str) -> list[Mutation]:
    out: list[Mutation] = []
    # python: word-boundary and/or ; rust/c: && / ||
    py_re = re.compile(r"(?<![\w.])(and|or)(?![\w])")
    rs_re = re.compile(r"&&|\|\|")
    py_map = {"and": "or", "or": "and"}
    rs_map = {"&&": "||", "||": "&&"}

    for li, line in enumerate(text.splitlines()):
        for m in py_re.finditer(line):
            tok = m.group(0)
            repl = py_map[tok]
            new_line = line[: m.start()] + repl + line[m.end():]
            out.append(Mutation(
                name="flip_boolean",
                file=file,
                mutated_text=_apply_at(text, li, new_line),
                description=f"line {li + 1}: flip boolean `{tok}` -> `{repl}`",
            ))
        for m in rs_re.finditer(line):
            tok = m.group(0)
            repl = rs_map[tok]
            new_line = line[: m.start()] + repl + line[m.end():]
            out.append(Mutation(
                name="flip_boolean",
                file=file,
                mutated_text=_apply_at(text, li, new_line),
                description=f"line {li + 1}: flip boolean `{tok}` -> `{repl}`",
            ))
    return out


# --- 3. off-by-one on integer literals -----------------------------------------
# Match standalone integer literals (not part of an identifier or float).
_INT_RE = re.compile(r"(?<![\w.])(\d+)(?![\w.])")

# Optionally skip mutating the literal 0. OFF by default: 0 is sometimes a sentinel
# (`len == 0`, `return 0`) but just as often a real off-by-one site (`arr[0]` -> `arr[1]`),
# and `generate_tasks` VERIFIES every candidate actually breaks the tests before emitting it,
# so semantically-useless 0-mutations are filtered downstream anyway. Set True to drop 0 at
# the mutation stage (fewer candidates, marginally faster generation).
OFF_BY_ONE_SKIP_ZERO = False


def off_by_one(text: str, file: str) -> list[Mutation]:
    out: list[Mutation] = []
    for li, line in enumerate(text.splitlines()):
        if _line_is_commenty(line, "python") or _line_is_commenty(line, "rust"):
            continue
        for m in _INT_RE.finditer(line):
            val = int(m.group(1))
            if val == 0 and OFF_BY_ONE_SKIP_ZERO:
                continue
            # propose val+1 (and for non-trivial values, also val-1)
            candidates = [val + 1]
            if val > 0:
                candidates.append(val - 1)
            for newval in candidates:
                new_line = line[: m.start()] + str(newval) + line[m.end():]
                out.append(Mutation(
                    name="off_by_one",
                    file=file,
                    mutated_text=_apply_at(text, li, new_line),
                    description=f"line {li + 1}: off-by-one literal `{val}` -> `{newval}`",
                ))
    return out


# --- 4. remove a guard clause ---------------------------------------------------
# Heuristic: a single-line `if ... : return/raise/continue/break ...` (python)
# or `if ... { return ...; }` (rust), OR a bare `if ...:` whose body is a guard.
_PY_GUARD_RE = re.compile(r"^\s*if\b.*:\s*(return|raise|continue|break)\b.*$")
_RS_GUARD_RE = re.compile(r"^\s*if\b.*\{\s*(return|continue|break)\b.*\}\s*$")
# multi-line python guard: `if ...:` on its own line, body a single return/raise/...
_PY_GUARD_HEAD_RE = re.compile(r"^(\s*)if\b.*:\s*$")
_PY_GUARD_BODY_RE = re.compile(r"^(\s*)(return|raise|continue|break)\b.*$")


def _delete_lines(text: str, lines: list[str], start: int, count: int,
                  file: str, desc: str) -> Mutation:
    kept = lines[:start] + lines[start + count:]
    mutated = "\n".join(kept)
    if text.endswith("\n"):
        mutated += "\n"
    return Mutation(name="remove_guard", file=file, mutated_text=mutated, description=desc)


def remove_guard(text: str, file: str) -> list[Mutation]:
    out: list[Mutation] = []
    lines = text.splitlines()
    for li, line in enumerate(lines):
        # single-line guard (python `if x: return` or rust `if x { return; }`)
        if _PY_GUARD_RE.match(line) or _RS_GUARD_RE.match(line):
            out.append(_delete_lines(
                text, lines, li, 1, file,
                f"line {li + 1}: remove guard clause `{line.strip()[:60]}`"))
            continue
        # multi-line python guard: `if ...:` followed by a more-indented single body stmt
        head = _PY_GUARD_HEAD_RE.match(line)
        if head and li + 1 < len(lines):
            body = _PY_GUARD_BODY_RE.match(lines[li + 1])
            if body and len(body.group(1)) > len(head.group(1)):
                out.append(_delete_lines(
                    text, lines, li, 2, file,
                    f"line {li + 1}: remove guard clause `{line.strip()[:40]} "
                    f"{lines[li + 1].strip()[:30]}`"))
    return out


# --- 5. replace a return expression with a default -----------------------------
_PY_RETURN_RE = re.compile(r"^(\s*)return\s+(\S.*?)\s*$")
_RS_RETURN_STMT_RE = re.compile(r"^(\s*)return\s+(\S.*?);\s*$")


def replace_return(text: str, file: str) -> list[Mutation]:
    out: list[Mutation] = []
    for li, line in enumerate(text.splitlines()):
        m = _PY_RETURN_RE.match(line)
        if m and not line.rstrip().endswith(";"):
            indent, expr = m.group(1), m.group(2)
            if expr in ("None",):
                continue
            new_line = f"{indent}return None"
            out.append(Mutation(
                name="replace_return",
                file=file,
                mutated_text=_apply_at(text, li, new_line),
                description=f"line {li + 1}: replace `return {expr[:40]}` with `return None`",
            ))
            continue
        rm = _RS_RETURN_STMT_RE.match(line)
        if rm:
            indent, expr = rm.group(1), rm.group(2)
            for default in ("None", "Some(0)", "0"):
                if expr == default:
                    continue
                new_line = f"{indent}return {default};"
                out.append(Mutation(
                    name="replace_return",
                    file=file,
                    mutated_text=_apply_at(text, li, new_line),
                    description=f"line {li + 1}: replace `return {expr[:30]}` with `return {default}`",
                ))
    return out


# --- 6. negate a boolean condition ---------------------------------------------
_PY_IF_RE = re.compile(r"^(\s*)(if|while)\s+(.+?):\s*$")
# rust: `if <cond> {`  (single-line cond), capture cond before the brace
_RS_IF_RE = re.compile(r"^(\s*)(if|while)\s+(.+?)\s*\{\s*$")


def negate_condition(text: str, file: str) -> list[Mutation]:
    out: list[Mutation] = []
    for li, line in enumerate(text.splitlines()):
        m = _PY_IF_RE.match(line)
        if m:
            indent, kw, cond = m.group(1), m.group(2), m.group(3)
            cond = cond.strip()
            if cond.startswith("not "):
                new_cond = cond[len("not "):]
            else:
                new_cond = f"not ({cond})"
            new_line = f"{indent}{kw} {new_cond}:"
            out.append(Mutation(
                name="negate_condition",
                file=file,
                mutated_text=_apply_at(text, li, new_line),
                description=f"line {li + 1}: negate `{kw} {cond[:40]}`",
            ))
            continue
        rm = _RS_IF_RE.match(line)
        if rm:
            indent, kw, cond = rm.group(1), rm.group(2), rm.group(3)
            cond = cond.strip()
            if cond.startswith("!(") and cond.endswith(")"):
                new_cond = cond[2:-1]
            elif cond.startswith("!"):
                new_cond = cond[1:]
            else:
                new_cond = f"!({cond})"
            new_line = f"{indent}{kw} {new_cond} {{"
            out.append(Mutation(
                name="negate_condition",
                file=file,
                mutated_text=_apply_at(text, li, new_line),
                description=f"line {li + 1}: negate `{kw} {cond[:40]}`",
            ))
    return out


# Registry: name -> operator function.
OPERATORS: dict[str, Operator] = {
    "flip_comparison": flip_comparison,
    "flip_boolean": flip_boolean,
    "off_by_one": off_by_one,
    "remove_guard": remove_guard,
    "replace_return": replace_return,
    "negate_condition": negate_condition,
}


def mutate_text(text: str, language: str, file: str,
                operators: list[str] | None = None,
                include_ast: bool = False) -> list[Mutation]:
    """Run every (selected) operator over `text` and return all single-site mutations.

    `language` is currently advisory — operators self-detect Python vs Rust syntax —
    but is accepted so callers can filter later. Mutations that don't change the text
    are dropped.
    """
    names = operators or list(OPERATORS)
    out: list[Mutation] = []
    seen: set[str] = set()
    for name in names:
        op = OPERATORS.get(name)
        if op is None:
            continue
        try:
            cands = op(text, file)
        except Exception:
            # an operator must never crash generation; skip on any failure
            cands = []
        for mut in cands:
            if mut.mutated_text == text:
                continue
            key = f"{mut.name}::{mut.mutated_text}"
            if key in seen:
                continue
            seen.add(key)
            out.append(mut)
    if include_ast:
        # Lazy import to avoid an import cycle (ast_mutations imports Mutation from this module).
        from forgeloop.generators.ast_mutations import ast_mutate_text
        for mut in ast_mutate_text(text, language, file):
            if mut.mutated_text == text:
                continue
            key = f"{mut.name}::{mut.mutated_text}"
            if key in seen:
                continue
            seen.add(key)
            out.append(mut)
    return out
