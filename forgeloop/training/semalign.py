"""CodeRL+ execution-SEMANTICS alignment data from FAILED rollouts (arXiv:2510.18471, ACL 2026).

**reward = reality.** Every label this factory emits is the output of ACTUALLY EXECUTING the
program: the model is asked to predict the final runtime values of a program's variables, and the
answer key is what the interpreter really produced — never what a model thinks the code does.

The CodeRL+ insight, and why it fits ForgeLoop: RLVR discards its failures. A rollout that fails
the tests earns low/no advantage and its tokens are wasted — yet a test-FAILING program that still
RUNS has perfectly well-defined execution semantics, and CodeRL+ shows that training the model to
predict those semantics (final variable values at their last definition points) alongside the usual
pass/fail objective improves code generation, with the LARGEST gains on small models (Qwen2.5-Coder
-1.5B: 43.4 avg vs GRPO's 33.5) — exactly ForgeLoop's 24GB scale. This module is the data half:
it REPURPOSES failed rollouts into execution-verified semantic-alignment SFT rows instead of
throwing them away.

Pipeline (per record {task_id, code, passed}):

  1. KEEP only ``passed == False`` rollouts — the pool RLVR wastes. (All-pass rollouts already feed
     the SFT/distill paths; re-labeling them here would double-count easy wins.)
  2. :func:`probe_points` — AST scan for the module-level variables the program defines (its
     observable final state). Unparseable code is skipped: no semantics to align.
  3. :func:`instrument` + :func:`harvest` — append a probe footer that JSON-prints the variables'
     final values, execute in a fresh subprocess (isolated mode, temp cwd, hard timeout), and parse
     the marker line. A program that crashes or times out under instrumentation is skipped — the
     label must be a COMPLETED execution, never a guess.
  4. Emit a chat row (the format.build_sft ``{"messages": [system, user, assistant]}`` shape):
     user = the program + which variables to predict; assistant = the executed values as canonical
     JSON. Dedup by source hash; capped at ``max_rows``.

SECURITY — read before pointing this at new data: :func:`harvest` EXECUTES the candidate program on
this machine (``python -I`` in a throwaway temp dir with a timeout — the same trust level as the
LocalSandbox verifier runs that scored these rollouts in the first place). Feed it only rollouts
your own pipeline generated and already executed once; for foreign corpora, run it inside the
Docker/E2B sandbox instead.

OFF by default / additive: nothing in any training path imports this module. It is reached only via
``forgeloop semalign-data`` (report-only unless ``--out`` is given) and the ``semalign_*``
TrainConfig fields it reads. PURE stdlib (ast/json/subprocess/tempfile/hashlib) — no ML deps.
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

# PREFIX of the stdout marker line carrying the probe payload. harvest() appends a fresh per-run
# nonce (MARKER + uuid + ":") and scans for THAT, so a program that prints this documented prefix
# itself — even one that then sys.exit(0)s before the footer runs — can never forge a label: the
# generated code cannot know the nonce, and no nonce line means harvest returns None (skip), never
# a poisoned answer key. The footer also prints a leading newline first, so a program whose stdout
# ends mid-line (sys.stdout.write with no trailing newline) cannot glue the marker onto its own
# output and hide the payload.
MARKER = "__SEMALIGN__"

# Names injected by the probe footer — all excluded from probing (and _-prefixed names in general
# are treated as private/internal, not part of the program's observable final state).
_PROBE_PREFIX = "_semalign"

TIMEOUT_DEFAULT = 10.0
MAX_ROWS_DEFAULT = 500

SEMALIGN_SYSTEM = (
    "You are a precise Python execution engine. Given a program, predict the final runtime "
    "value of each requested variable after the program finishes. Answer with a single JSON "
    "object mapping variable names to values — no prose.")


def probe_points(source: str) -> List[str]:
    """The program's observable final state: module-level variable names, in first-assignment order.

    One scoped ``ast.NodeVisitor`` pass — descending into module-level control flow (``if``/
    ``for``/``while``/``try``/``with``/``match``) but NEVER into function/class bodies (their
    locals are gone by end-of-program; a function name itself is a def, not a value the task is
    about). Collects simple ``Name`` targets of ``Assign``/``AnnAssign``(with value)/``AugAssign``,
    ``for`` targets, ``with ... as`` names, walrus targets, and ``match`` capture names — in source
    order, so the single pass keeps the first-assignment-order promise. Tuple/list destructuring is
    flattened. Underscore-prefixed names are excluded (private/injected). Raises SyntaxError on
    unparseable source (the caller counts and skips it — no semantics to align)."""
    tree = ast.parse(source)
    seen: List[str] = []

    def _add_name(name: Optional[str]) -> None:
        if name and not name.startswith("_") and name not in seen:
            seen.append(name)

    def _add_target(node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            _add_name(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _add_target(elt)
        elif isinstance(node, ast.Starred):
            _add_target(node.value)

    class _Probes(ast.NodeVisitor):
        # Do NOT descend: locals die with the frame; defs/classes are not final state we probe.
        def visit_FunctionDef(self, node):
            return
        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Assign(self, node):
            for t in node.targets:
                _add_target(t)
            self.generic_visit(node)  # a walrus can hide in the value

        def visit_AnnAssign(self, node):
            if node.value is not None:  # a bare annotation defines nothing at runtime
                _add_target(node.target)
            self.generic_visit(node)

        def visit_AugAssign(self, node):
            _add_target(node.target)
            self.generic_visit(node)

        def visit_For(self, node):
            _add_target(node.target)
            self.generic_visit(node)
        visit_AsyncFor = visit_For

        def visit_withitem(self, node):
            if node.optional_vars is not None:
                _add_target(node.optional_vars)
            self.generic_visit(node)

        def visit_NamedExpr(self, node):
            _add_target(node.target)
            self.generic_visit(node)

        # match-statement capture names (py3.10+; on older ASTs these are simply never
        # dispatched). generic_visit already descends into case bodies for plain assignments.
        def visit_MatchAs(self, node):
            _add_name(node.name)
            self.generic_visit(node)

        def visit_MatchStar(self, node):
            _add_name(node.name)
            self.generic_visit(node)

        def visit_MatchMapping(self, node):
            _add_name(node.rest)
            self.generic_visit(node)

    _Probes().visit(tree)
    return seen


def instrument(source: str, probes: Iterable[str], marker: str = MARKER) -> str:
    """Append the probe footer: after the program runs, JSON-print the probed variables' final
    values on one ``marker`` line. Values that are not STRICT-JSON-serializable (including
    NaN/Infinity floats, which json.dumps would otherwise emit as invalid-JSON bare tokens) are
    recorded as ``repr()`` strings IN-PROCESS (the executed truth, stringified — still reality,
    never a guess). A probed name the program never actually defined at runtime is simply absent
    from the payload.

    The footer only uses ``_semalign``-prefixed names so it cannot clobber program state; it is
    appended AFTER the entire program, so it observes the true final values; and it prints a
    LEADING newline so a program whose stdout ends mid-line cannot glue the marker onto its own
    output. ``marker`` defaults to the documented MARKER prefix — harvest passes a nonce'd marker
    (see MARKER's doc) so programs cannot forge it."""
    names = [n for n in probes if isinstance(n, str) and n.isidentifier()
             and not n.startswith("_")]
    body = source if source.endswith("\n") else source + "\n"
    footer_lines = [
        "",
        "# --- semalign probe (appended; executed reality is the label) ---",
        "import json as _semalign_json",
        "_semalign_vals = {}",
        f"for _semalign_name in {names!r}:",
        "    if _semalign_name in globals():",
        "        _semalign_v = globals()[_semalign_name]",
        "        try:",
        "            _semalign_json.dumps(_semalign_v, allow_nan=False)",
        "        except (TypeError, ValueError):",
        "            _semalign_v = repr(_semalign_v)",
        "        _semalign_vals[_semalign_name] = _semalign_v",
        f"print('\\n' + {marker!r} + _semalign_json.dumps(_semalign_vals, sort_keys=True))",
        "",
    ]
    return body + "\n".join(footer_lines)


def harvest(source: str, probes: Optional[List[str]] = None,
            timeout_s: float = TIMEOUT_DEFAULT,
            python: Optional[str] = None) -> Optional[dict]:
    """EXECUTE the instrumented program and return {name: final_value}, or None when reality
    declined to provide a label (unparseable / no probe-able variables / crashed / timed out / no
    marker in stdout). None is a true skip, never an empty guess.

    Execution: a fresh ``python -I`` (isolated mode: no user site-packages, no cwd on sys.path) in
    a throwaway temp directory with a hard ``timeout_s``. See the module docstring's SECURITY note
    — this runs the candidate program on this machine at LocalSandbox trust level."""
    if probes is None:
        try:
            probes = probe_points(source)
        except SyntaxError:
            return None
    if not probes:
        return None
    # Nonce'd marker: the generated program cannot know it, so a rollout that prints the documented
    # MARKER prefix (and even sys.exit(0)s before the footer) can never forge a label — no nonce
    # line simply means None (skip). See MARKER's doc.
    marker = MARKER + uuid.uuid4().hex + ":"
    code = instrument(source, probes, marker=marker)
    exe = python or sys.executable
    try:
        with tempfile.TemporaryDirectory(prefix="semalign_") as td:
            prog = Path(td) / "_semalign_prog.py"
            prog.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [exe, "-I", str(prog)], cwd=td, capture_output=True, text=True,
                timeout=timeout_s, encoding="utf-8", errors="replace")
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    payload = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith(marker):
            payload = line[len(marker):]
    if payload is None:
        return None
    try:
        vals = json.loads(payload)
    except (json.JSONDecodeError, ValueError):
        return None
    return vals if isinstance(vals, dict) else None


def _prompt(source: str, probes: List[str]) -> str:
    names = ", ".join(probes)
    return (f"Program:\n```python\n{source.rstrip()}\n```\n\n"
            f"Predict the final value of each of these variables after the program runs to "
            f"completion: {names}. If a variable is never assigned at runtime, omit it. "
            f"Answer with a single JSON object.")


def build_semalign_rows(records: Iterable[dict], max_rows: int = MAX_ROWS_DEFAULT,
                        timeout_s: float = TIMEOUT_DEFAULT,
                        python: Optional[str] = None) -> Tuple[List[dict], dict]:
    """Repurpose FAILED rollouts into execution-verified semantic-alignment chat rows.

    ``records`` is an iterable of ``{"task_id": str, "code": str, "passed": bool}`` — one row per
    logged rollout, ``code`` a standalone Python source (e.g. an ingest'd executable snippet or a
    single-file rollout), ``passed`` the REAL verifier verdict that scored it. Only failing records
    are used (see the module docstring); records missing ``code`` are skipped.

    Returns ``(rows, report)``. Each row is the format.build_sft chat shape plus provenance::

        {"messages": [system, user, assistant], "task_id": ..., "family": "semalign"}

    with the assistant message the EXECUTED final-values JSON (sort_keys canonical form — one right
    answer, byte-stable). Dedup is by source-hash (identical failed code labels identically — one
    row). ``max_rows`` caps the output; the report counts everything dropped and why, so a capped
    or skip-heavy run never silently reads as full coverage."""
    rows: List[dict] = []
    seen_hashes: set = set()
    report = {"n_records": 0, "n_failed_pool": 0, "n_bad_schema": 0, "n_no_code": 0,
              "n_dedup_dropped": 0, "n_unparseable": 0, "n_no_probes": 0, "n_did_not_run": 0,
              "n_capped": 0, "n_rows": 0}
    for rec in records:
        report["n_records"] += 1
        passed = rec.get("passed", False)
        if not isinstance(passed, bool):
            # A stringly verdict ("false" is truthy!) would silently sort the record into the
            # WRONG pool — reject the row loudly in the report instead of guessing.
            report["n_bad_schema"] += 1
            continue
        if passed:
            continue  # all-pass rollouts feed the SFT/distill paths, not this one
        report["n_failed_pool"] += 1
        code = rec.get("code")
        if not code or not isinstance(code, str):
            report["n_no_code"] += 1
            continue
        h = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            report["n_dedup_dropped"] += 1
            continue
        seen_hashes.add(h)
        if len(rows) >= max_rows:
            report["n_capped"] += 1
            continue
        try:
            probes = probe_points(code)
        except SyntaxError:
            report["n_unparseable"] += 1
            continue
        if not probes:
            report["n_no_probes"] += 1
            continue
        vals = harvest(code, probes, timeout_s=timeout_s, python=python)
        if vals is None:
            report["n_did_not_run"] += 1
            continue
        rows.append({
            "messages": [
                {"role": "system", "content": SEMALIGN_SYSTEM},
                {"role": "user", "content": _prompt(code, probes)},
                {"role": "assistant", "content": json.dumps(vals, sort_keys=True)},
            ],
            "task_id": rec.get("task_id", ""),
            "family": "semalign",
        })
    report["n_rows"] = len(rows)
    return rows, report


def semalign_dry_run(cfg, in_path=None, out_path=None) -> dict:
    """CLI entry (``forgeloop semalign-data``): read failed-rollout records, build rows, report.

    ``in_path`` defaults to ``cfg.semalign_file``. The rows are WRITTEN only when ``out_path`` is
    explicitly given (the report-only default alters nothing on disk — mirroring process_dry_run's
    posture; note the build itself still EXECUTES the candidate programs to derive labels, which is
    the whole point — see the SECURITY note). Returns the report plus mode/paths."""
    from forgeloop.training.format import _read_jsonl, _write_jsonl  # the training layer's ONE JSONL codec

    src = Path(in_path if in_path is not None else getattr(cfg, "semalign_file", ""))
    out = {"mode": "semalign-data", "in": str(src),
           "out": str(out_path) if out_path else None,
           "written": 0}
    if not src.is_file():
        out.update({"error": f"no such records file: {src}", "n_rows": 0})
        return out
    rows, report = build_semalign_rows(
        _read_jsonl(src),
        max_rows=int(getattr(cfg, "semalign_max_rows", MAX_ROWS_DEFAULT)),
        timeout_s=float(getattr(cfg, "semalign_timeout_s", TIMEOUT_DEFAULT)))
    out.update(report)
    if out_path and rows:
        out["written"] = _write_jsonl(Path(out_path), rows)
    return out
