"""Tool-call data family — execution-verified function-call examples. **reward = reality.**

This is the DATA-FACTORY that ForgeLoop's "the judge is reality, not a model asking 'does this look
good?'" doctrine contributes to a tiny on-device function-calling model (e.g. Cactus *Needle*, a 26M
attention-only router whose ONLY post-training signal today is Gemini SFT distillation — a plausible
teacher with no ground truth). Needle's fine-tuner eats JSONL rows ``{query, tools, answers}`` and its
docs warn a tool needs >=120 examples or it overfits. The one thing distillation cannot give it is
EXECUTION ground truth: a distilled call that "looks right" is never actually run, so silently-wrong
arguments, hallucinated tool names, and schema-invalid calls pass straight into the corpus.

This module closes that gap. Given a set of real (or faithful-mock) Python tools with declared schemas
and a set of (query -> gold call) seeds, the JUDGE is pure execution — no model scores anything:

  1. NAME    — the call names a tool that actually exists.
  2. SCHEMA  — required args present, no unknown args, each value matches its declared type, enums in range.
  3. EXECUTE — the call ``tool.func(**arguments)`` runs WITHOUT raising (skipped for schema-only tools).
  4. RETURN  — when the seed pins an ``expected_return``, the executed result equals it.

:func:`generate_toolcall_rows` KEEPS a seed only if its gold call passes every APPLICABLE check — a
seed whose gold args are actually wrong is DROPPED ("reality says so", not "the teacher says so").
:func:`make_hard_negatives` mints CERTIFIED negatives: it perturbs a verified gold call (drop a required
arg, corrupt a type, pick a sibling/nonexistent tool, break an enum, or — only when a return oracle
exists — swap in a valid-typed but semantically wrong value) and keeps a perturbation ONLY if execution
CONFIRMS it fails. Where a value can't be certified wrong (free-text args with no return oracle — an email
body, a note's contents) it is HONESTLY SKIPPED, never guessed; that is exactly the boundary where
distillation's teacher-judge and an execution judge agree there is no single right answer.

Verification is IN-PROCESS (a tool call is a Python callable, not a repo + toolchain — no git, no
sandbox), so unlike ``testgen``/``generator`` this family needs no LocalSandbox. The tools you pass are
TRUSTED implementations you supply (like calling any library); do not point it at untrusted code.

Pure standard library at import time — NO torch, NO transformers, NO network. The Needle-format writer
lives in :mod:`forgeloop.training.format_needle`.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


# Sentinel distinguishing "no expected return pinned" from "expected return is None" (None is a legal
# return value, so we cannot use it as the missing-marker).
class _Unset:
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "<unset>"


_UNSET = _Unset()


# --------------------------------------------------------------------------------------------
# JSON-schema type mapping + value checking
# --------------------------------------------------------------------------------------------
_PY_TO_JSON = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "number",
    list: "array",
    dict: "object",
}

# Same mapping keyed by type NAME — needed because ``from __future__ import annotations`` (PEP 563, used
# across this codebase) makes every annotation a STRING (e.g. "float", "Optional[int]", "list[str]").
_NAME_TO_JSON = {
    "str": "string", "bool": "boolean", "int": "integer", "float": "number",
    "list": "array", "List": "array", "tuple": "array", "Tuple": "array", "Sequence": "array",
    "dict": "object", "Dict": "object", "Mapping": "object",
}


def _json_type(annotation: Any) -> str:
    """Map a Python type annotation to a JSON-schema type string. Handles real types AND the string
    annotations produced by ``from __future__ import annotations`` (PEP 563). Unknown/absent ->
    ``"string"`` (the permissive default; the schema check only rejects a POSITIVE type mismatch)."""
    if isinstance(annotation, type):
        return _PY_TO_JSON.get(annotation, "string")
    if isinstance(annotation, str):
        base = annotation.strip()
        if base.lower().startswith("optional[") and base.endswith("]"):
            base = base[len("optional["):-1]
        base = base.split("|")[0].strip()      # "int | None" -> "int"
        base = base.split("[")[0].strip()      # "list[str]"  -> "list"
        base = base.rsplit(".", 1)[-1]         # "typing.List" -> "List"
        return _NAME_TO_JSON.get(base, "string")
    return "string"


def _matches_type(value: Any, jtype: str) -> bool:
    """Does ``value`` satisfy the JSON-schema type ``jtype``? ``bool`` is a Python ``int`` subclass, so
    a bool must NOT satisfy ``integer``/``number`` and a non-bool int must NOT satisfy ``boolean`` — we
    check that explicitly. A ``number`` accepts int or float (a JSON number)."""
    if jtype == "string":
        return isinstance(value, str)
    if jtype == "boolean":
        return isinstance(value, bool)
    if jtype == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if jtype == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if jtype == "array":
        return isinstance(value, list)
    if jtype == "object":
        return isinstance(value, dict)
    return True  # unconstrained/unknown type -> never the reason for a rejection


# --------------------------------------------------------------------------------------------
# Tool specification
# --------------------------------------------------------------------------------------------
@dataclass
class ToolSpec:
    """One tool: its Needle-format schema plus the real Python callable that grounds it.

    ``parameters`` maps each argument name to ``{"type", "description", "required", "enum"?}`` — exactly
    the shape Needle's ``tools`` field expects. ``func`` is the executable oracle; if ``None`` the tool is
    schema-only (grounding degrades to name+schema, which is honestly weaker — the EXECUTE/RETURN checks
    are skipped)."""

    name: str
    description: str
    parameters: dict            # {param: {"type","description","required", "enum"?}}
    func: Optional[Callable] = None

    @property
    def required_params(self) -> list[str]:
        return [p for p, s in self.parameters.items() if s.get("required")]

    def schema(self) -> dict:
        """The Needle ``tools``-entry dict for this tool (name + description + parameters)."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {p: dict(s) for p, s in self.parameters.items()},
        }

    @classmethod
    def from_function(
        cls,
        func: Callable,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        param_docs: Optional[dict] = None,
        enums: Optional[dict] = None,
        required: Optional[dict] = None,
    ) -> "ToolSpec":
        """Build a :class:`ToolSpec` by introspecting a callable's signature + type hints.

        A parameter is REQUIRED iff it has no default (override per-param via ``required={name: bool}``).
        Types come from annotations (unannotated -> ``string``). ``param_docs`` supplies per-arg
        descriptions; ``enums`` pins an allowed value set for a parameter. The tool description defaults
        to the callable's first docstring line."""
        param_docs = param_docs or {}
        enums = enums or {}
        required = required or {}
        params: dict = {}
        for pname, p in inspect.signature(func).parameters.items():
            if pname in ("self", "cls"):
                continue
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            ann = p.annotation
            jtype = _json_type(ann) if ann is not inspect.Parameter.empty else "string"
            is_req = required[pname] if pname in required else (p.default is inspect.Parameter.empty)
            entry: dict = {
                "type": jtype,
                "description": param_docs.get(pname, ""),
                "required": bool(is_req),
            }
            if pname in enums:
                entry["enum"] = list(enums[pname])
            params[pname] = entry
        if description is None:
            doc = (func.__doc__ or "").strip()
            description = doc.splitlines()[0] if doc else ""
        return cls(name=name or func.__name__, description=description, parameters=params, func=func)


# --------------------------------------------------------------------------------------------
# The reward / reality judge for a single call
# --------------------------------------------------------------------------------------------
@dataclass
class ToolCallReward:
    """Anchored weights for the scalar call reward. Echoes Needle's own token-level loss weighting
    (values 4x, names 2x, structure 1x): a correct RETURN value is worth the most, then that the call
    EXECUTES, then a valid SCHEMA, then naming the right tool. All applicable checks passing -> 1.0."""

    name_match: float = 1.0
    schema_valid: float = 2.0
    executes: float = 2.0
    return_correct: float = 4.0


@dataclass
class CallVerdict:
    """The execution verdict for one ``{name, arguments}`` call. ``ok`` is True iff every APPLICABLE
    check passed (a skipped check — no func to execute, no return pinned — never counts against)."""

    name: str
    name_ok: bool
    schema_ok: bool
    executes: Optional[bool]     # None => not applicable (schema-only tool or schema already invalid)
    return_ok: Optional[bool]    # None => not checked (no expected_return pinned)
    ok: bool
    reward: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "name_ok": self.name_ok,
            "schema_ok": self.schema_ok,
            "executes": self.executes,
            "return_ok": self.return_ok,
            "ok": self.ok,
            "reward": self.reward,
            "reason": self.reason,
        }


def _validate_args(tool: ToolSpec, arguments: dict) -> tuple[bool, str]:
    """Pure schema check: no unknown args, all required present, each value the declared type, enums in
    range. Returns ``(ok, reason)`` — ``reason`` is the FIRST violation found (empty when ok)."""
    params = tool.parameters
    for k in arguments:
        if k not in params:
            return False, f"unknown argument {k!r} (not in schema for {tool.name!r})"
    for pname, spec in params.items():
        if spec.get("required") and pname not in arguments:
            return False, f"missing required argument {pname!r}"
    for k, v in arguments.items():
        spec = params[k]
        jtype = spec.get("type", "string")
        if not _matches_type(v, jtype):
            return False, f"argument {k!r} expected type {jtype}, got {type(v).__name__}"
        if "enum" in spec and v not in spec["enum"]:
            return False, f"argument {k!r}={v!r} not in enum {spec['enum']}"
    return True, ""


def _score(name_ok: bool, schema_ok: bool, executes: Optional[bool],
           return_ok: Optional[bool], w: ToolCallReward) -> float:
    """Anchored scalar in ``[0,1]`` — the fraction of applicable, weighted checks that passed. Only
    reachable checks contribute to the denominator (schema is moot if the tool name is wrong; execute/
    return are moot when not applicable), so 1.0 always means "everything that COULD be checked passed"."""
    total = w.name_match
    got = w.name_match if name_ok else 0.0
    if name_ok:
        total += w.schema_valid
        got += w.schema_valid if schema_ok else 0.0
    if executes is not None:
        total += w.executes
        got += w.executes if executes else 0.0
    if return_ok is not None:
        total += w.return_correct
        got += w.return_correct if return_ok else 0.0
    return (got / total) if total else 0.0


def verify_call(
    tools: list[ToolSpec],
    call: Any,
    *,
    expected_return: Any = _UNSET,
    execute: bool = True,
    weights: Optional[ToolCallReward] = None,
) -> CallVerdict:
    """Judge ONE function call by pure execution. **reward = reality.** No model, ever.

    ``call`` is a ``{"name", "arguments"}`` dict (or a JSON string of one). Runs the NAME -> SCHEMA ->
    EXECUTE -> RETURN checks in order (a failing gate short-circuits the ones that depend on it), and
    returns a :class:`CallVerdict`. ``expected_return`` (when given) is compared against the executed
    result. Set ``execute=False`` to grade name+schema only (no side effects)."""
    weights = weights or ToolCallReward()
    tmap = {t.name: t for t in tools}
    if isinstance(call, str):
        call = json.loads(call)
    name = call.get("name")
    arguments = call.get("arguments") or {}
    reasons: list[str] = []

    name_ok = name in tmap
    schema_ok = False
    executes: Optional[bool] = None
    return_ok: Optional[bool] = None

    if not name_ok:
        reasons.append(f"unknown tool {name!r}")
    else:
        tool = tmap[name]
        schema_ok, why = _validate_args(tool, arguments)
        if not schema_ok:
            reasons.append(why)
        elif execute and tool.func is not None:
            try:
                ret = tool.func(**arguments)
                executes = True
                if expected_return is not _UNSET:
                    return_ok = ret == expected_return
                    if not return_ok:
                        reasons.append(f"return {ret!r} != expected {expected_return!r}")
            except Exception as exc:  # the tool itself rejected the call -> a real failure
                executes = False
                reasons.append(f"execution raised {type(exc).__name__}: {exc}")

    ok = name_ok and schema_ok and (executes is not False) and (return_ok is not False)
    reward = _score(name_ok, schema_ok, executes, return_ok, weights)
    return CallVerdict(
        name=name, name_ok=name_ok, schema_ok=schema_ok, executes=executes,
        return_ok=return_ok, ok=ok, reward=reward,
        reason="; ".join(reasons) if reasons else "all checks passed",
    )


# --------------------------------------------------------------------------------------------
# Seeds, rows, and the generation pass
# --------------------------------------------------------------------------------------------
@dataclass
class ToolCallSeed:
    """A candidate training example: a natural-language ``query`` and the GOLD call to verify. An
    optional ``expected_return`` pins the call's result so the RETURN check (and value-level hard
    negatives) become available — supply it whenever the tool is deterministic and computable."""

    query: str
    tool: str
    arguments: dict
    expected_return: Any = _UNSET


@dataclass
class GeneratedRow:
    """One VERIFIED example, ready for the Needle writer. ``tools`` is the full schema list the model
    sees for this query (so the task is genuine retrieval), ``answers`` is the single gold call."""

    query: str
    tools: list                        # [tool schema dict, ...]
    answers: list                      # [{"name", "arguments"}]
    verdict: Optional[CallVerdict] = None
    expected_return: Any = _UNSET

    @property
    def gold_tool(self) -> str:
        return self.answers[0]["name"] if self.answers else ""


@dataclass
class ToolGenResult:
    """Outcome of a generation pass: the kept (verified) rows and every dropped seed with its reason."""

    rows: list = field(default_factory=list)                 # list[GeneratedRow]
    dropped: list = field(default_factory=list)              # list[{query, tool, reason}]
    n_tools: int = 0

    @property
    def n_kept(self) -> int:
        return len(self.rows)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    @property
    def per_tool_counts(self) -> dict:
        counts: dict = {}
        for r in self.rows:
            counts[r.gold_tool] = counts.get(r.gold_tool, 0) + 1
        return counts

    def to_dict(self) -> dict:
        return {
            "n_tools": self.n_tools,
            "n_seeds": len(self.rows) + len(self.dropped),
            "n_kept": len(self.rows),
            "n_dropped": len(self.dropped),
            "per_tool_counts": self.per_tool_counts,
            "dropped": list(self.dropped),
        }


def generate_toolcall_rows(
    tools: list[ToolSpec],
    seeds: list[ToolCallSeed],
    *,
    execute: bool = True,
    include_all_tools: bool = True,
    weights: Optional[ToolCallReward] = None,
    log=print,
) -> ToolGenResult:
    """Verify every seed's gold call and KEEP only the ones reality confirms. **reward = reality.**

    For each seed the gold ``{name, arguments}`` is run through :func:`verify_call`; a seed is KEPT
    (emitted as a :class:`GeneratedRow`) only if the verdict is ``ok`` (every applicable check passed),
    and DROPPED with its reason otherwise — so a mislabeled seed (wrong arg type, hallucinated tool,
    wrong pinned return) never reaches the corpus. With ``include_all_tools`` (default) every row shows
    the model the FULL tool list, making the example a real retrieval+assembly task rather than a
    one-tool fill-in. No model is consulted; every keep/drop is the toolchain's verdict."""
    tool_schemas = [t.schema() for t in tools]
    tmap = {t.name: t for t in tools}
    result = ToolGenResult(n_tools=len(tools))
    for seed in seeds:
        call = {"name": seed.tool, "arguments": dict(seed.arguments)}
        verdict = verify_call(tools, call, expected_return=seed.expected_return,
                              execute=execute, weights=weights)
        if not verdict.ok:
            result.dropped.append({"query": seed.query, "tool": seed.tool, "reason": verdict.reason})
            log(f"  [drop] {seed.tool}: {verdict.reason}")
            continue
        row_tools = tool_schemas if include_all_tools else [tmap[seed.tool].schema()]
        result.rows.append(GeneratedRow(
            query=seed.query,
            tools=row_tools,
            answers=[{"name": seed.tool, "arguments": dict(seed.arguments)}],
            verdict=verdict,
            expected_return=seed.expected_return,
        ))
        log(f"  [keep] {seed.tool}  (reward {verdict.reward:.2f})")
    return result


# --------------------------------------------------------------------------------------------
# Certified hard negatives
# --------------------------------------------------------------------------------------------
@dataclass
class HardNegative:
    """A perturbed call CERTIFIED by execution to be wrong — a labeled near-miss for preference/eval
    data. ``kind`` names the perturbation; ``verdict`` is the failing verdict that certified it."""

    query: str
    tools: list
    bad_call: dict                 # {"name", "arguments"}
    kind: str
    verdict: CallVerdict


_NEGATIVE_KINDS = ("drop_required", "wrong_type", "unknown_tool", "out_of_enum", "wrong_value")


def _distinct_same_type(value: Any, jtype: str) -> Any:
    """A DIFFERENT value of the same JSON type (for a value-level negative that stays schema-valid)."""
    if jtype in ("integer",):
        return int(value) + 1 if isinstance(value, int) else 1
    if jtype in ("number",):
        return (value + 1.0) if isinstance(value, (int, float)) else 1.0
    if jtype == "string":
        return (value + "_x") if isinstance(value, str) else "x"
    if jtype == "boolean":
        return not value
    return value


def make_hard_negatives(
    tools: list[ToolSpec],
    row: GeneratedRow,
    *,
    kinds: Optional[list] = None,
    weights: Optional[ToolCallReward] = None,
    log=print,
) -> list[HardNegative]:
    """Mint CERTIFIED hard negatives from a verified row. **reward = reality.**

    Each candidate perturbation of the gold call is re-verified; it is kept ONLY if execution confirms it
    fails (``verdict.ok`` is False). Kinds:
      * ``drop_required``  — remove a required arg           (certified by SCHEMA)
      * ``wrong_type``     — corrupt an arg's type           (certified by SCHEMA)
      * ``unknown_tool``   — rename to a nonexistent tool    (certified by NAME)
      * ``out_of_enum``    — set an enum arg out of range    (certified by SCHEMA)
      * ``wrong_value``    — a valid-typed but wrong value   (certified ONLY by the RETURN oracle)

    ``wrong_value`` is emitted ONLY when the row pins an ``expected_return`` AND the perturbed value
    actually changes the result; a value we cannot prove wrong (free text, no return oracle) is HONESTLY
    SKIPPED, never asserted. This is precisely the boundary where an execution judge has nothing to add
    over the teacher, and we do not pretend otherwise."""
    kinds = list(kinds or _NEGATIVE_KINDS)
    tmap = {t.name: t for t in tools}
    gold = row.answers[0]
    tool = tmap.get(gold["name"])
    if tool is None:
        return []
    args = dict(gold["arguments"])
    req = tool.required_params
    enum_params = [p for p, s in tool.parameters.items() if "enum" in s]

    candidates: list[tuple] = []
    if "drop_required" in kinds and req:
        p = req[0]
        candidates.append(("drop_required", {"name": gold["name"],
                                             "arguments": {k: v for k, v in args.items() if k != p}}))
    if "wrong_type" in kinds and args:
        p = next(iter(args))
        jtype = tool.parameters[p].get("type", "string")
        bad_v = 123456789 if jtype == "string" else f"not_a_{jtype}"
        candidates.append(("wrong_type", {"name": gold["name"], "arguments": {**args, p: bad_v}}))
    if "unknown_tool" in kinds:
        candidates.append(("unknown_tool", {"name": gold["name"] + "_does_not_exist",
                                            "arguments": dict(args)}))
    if "out_of_enum" in kinds and enum_params:
        p = enum_params[0]
        candidates.append(("out_of_enum", {"name": gold["name"],
                                           "arguments": {**args, p: "__not_a_valid_enum_value__"}}))
    if "wrong_value" in kinds and row.expected_return is not _UNSET:
        # Only certifiable via the return oracle. Pick a non-enum, typed scalar arg to perturb.
        pick = next(((p, v) for p, v in args.items()
                     if p not in enum_params
                     and tool.parameters[p].get("type") in ("integer", "number", "string", "boolean")),
                    None)
        if pick is not None:
            p, v = pick
            bad_v = _distinct_same_type(v, tool.parameters[p].get("type", "string"))
            candidates.append(("wrong_value", {"name": gold["name"], "arguments": {**args, p: bad_v}}))

    out: list[HardNegative] = []
    for kind, bad_call in candidates:
        verdict = verify_call(tools, bad_call, expected_return=row.expected_return,
                              execute=True, weights=weights)
        if verdict.ok:
            log(f"  [skip-neg:{kind}] could NOT certify a failure (call still valid) — not emitting")
            continue
        out.append(HardNegative(query=row.query, tools=row.tools, bad_call=bad_call,
                                kind=kind, verdict=verdict))
        log(f"  [neg:{kind}] certified fail: {verdict.reason}")
    return out


# --------------------------------------------------------------------------------------------
# Dry-run plan
# --------------------------------------------------------------------------------------------
def toolgen_dry_run(
    tools: list[ToolSpec],
    seeds: list[ToolCallSeed],
    *,
    with_negatives: bool = True,
    log=lambda _m: None,
) -> dict:
    """Plan a mint WITHOUT writing any file — computed purely by execution. Reports how many seeds would
    verify, which would drop (and why), the per-tool counts (vs Needle's >=120/tool guidance), and how
    many CERTIFIED hard negatives are available. No side effects."""
    result = generate_toolcall_rows(tools, seeds, log=log)
    n_negatives = 0
    if with_negatives:
        for r in result.rows:
            n_negatives += len(make_hard_negatives(tools, r, log=log))
    plan = result.to_dict()
    plan["n_certified_negatives"] = n_negatives
    plan["would_emit"] = len(result.rows) > 0
    return plan
