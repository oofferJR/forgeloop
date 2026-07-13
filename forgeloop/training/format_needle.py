"""Write execution-verified tool-call rows into Cactus *Needle*'s fine-tune JSONL. The data->model bridge.

``forgeloop.generators.toolgen`` mints VERIFIED :class:`~forgeloop.generators.toolgen.GeneratedRow`
examples (every one confirmed by real execution). Needle's ``needle finetune data.jsonl`` (CPU-runnable)
eats JSONL where each line is::

    {"query": "...", "tools": "<JSON string>", "answers": "<JSON string>"}

Note ``tools`` and ``answers`` are JSON **strings**, not nested objects — Needle json-loads them itself.
:func:`build_needle_jsonl` emits exactly that. Needle's docs require >=120 examples PER TOOL (100 train /
10 val / 10 test) and warn that fewer overfit despite good training metrics, so :func:`needle_coverage`
reports the per-tool counts and flags every tool under the threshold.

Needle's SFT format is POSITIVE-ONLY, so certified hard negatives do NOT belong in the finetune file;
:func:`build_negatives_jsonl` writes them to a SEPARATE, clearly-labeled artifact (a preference/eval set
of ``{query, tools, bad_answers, kind, reject_reason}``) for DPO-style training or as an audit gate.

Pure standard library — no torch/transformers needed just to format data (mirrors
:mod:`forgeloop.training.format`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

# Needle docs: >=120 examples/tool (100 train / 10 val / 10 test); fewer overfit despite good metrics.
MIN_EXAMPLES_PER_TOOL = 120


def _write_jsonl(path: Path, rows: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return len(rows)


def to_needle_row(query: str, tools: Any, answers: Any) -> dict:
    """One Needle JSONL row. ``tools`` and ``answers`` are serialized to JSON STRINGS (Needle's schema);
    if already strings they are passed through unchanged."""
    tools_s = tools if isinstance(tools, str) else json.dumps(tools)
    answers_s = answers if isinstance(answers, str) else json.dumps(answers)
    return {"query": query, "tools": tools_s, "answers": answers_s}


def _row_query(obj: Any) -> str:
    return obj.query if hasattr(obj, "query") else obj["query"]


def _row_tools(obj: Any) -> Any:
    return obj.tools if hasattr(obj, "tools") else obj["tools"]


def _row_answers(obj: Any) -> Any:
    return obj.answers if hasattr(obj, "answers") else obj["answers"]


def _needle_row_from(obj: Any) -> dict:
    """Coerce a GeneratedRow (or a plain ``{query,tools,answers}`` dict) into a Needle JSONL row."""
    return to_needle_row(_row_query(obj), _row_tools(obj), _row_answers(obj))


def build_needle_jsonl(rows: list, out_path: str | Path, *, log=print) -> tuple[Path, int]:
    """Write ``rows`` (GeneratedRows or dicts) as Needle ``{query, tools, answers}`` JSONL. Returns
    ``(path, n_rows)``."""
    needle_rows = [_needle_row_from(r) for r in rows]
    out_path = Path(out_path)
    n = _write_jsonl(out_path, needle_rows)
    log(f"  wrote {n} Needle row(s) -> {out_path}")
    return out_path, n


def needle_coverage(rows: list) -> dict:
    """Per-tool example counts (keyed on the tool named in each row's first answer) against Needle's
    >=120/tool guidance. Returns ``{per_tool, below_threshold, threshold, n_rows}``."""
    per_tool: dict = {}
    for r in rows:
        answers = _row_answers(r)
        if isinstance(answers, str):
            try:
                answers = json.loads(answers)
            except json.JSONDecodeError:
                answers = []
        name = answers[0]["name"] if answers else "?"
        per_tool[name] = per_tool.get(name, 0) + 1
    below = {n: c for n, c in per_tool.items() if c < MIN_EXAMPLES_PER_TOOL}
    return {
        "per_tool": per_tool,
        "below_threshold": below,
        "threshold": MIN_EXAMPLES_PER_TOOL,
        "n_rows": len(rows),
    }


def build_negatives_jsonl(negatives: list, out_path: str | Path, *, log=print) -> tuple[Path, int]:
    """Write CERTIFIED hard negatives to a SEPARATE preference/eval file (NOT Needle SFT, which is
    positive-only). Each row: ``{query, tools(JSON str), bad_answers(JSON str), kind, reject_reason}``.
    ``negatives`` are :class:`~forgeloop.generators.toolgen.HardNegative` objects."""
    rows: list[dict] = []
    for neg in negatives:
        tools = neg.tools if hasattr(neg, "tools") else neg["tools"]
        bad_call = neg.bad_call if hasattr(neg, "bad_call") else neg["bad_call"]
        kind = neg.kind if hasattr(neg, "kind") else neg["kind"]
        reason = neg.verdict.reason if hasattr(neg, "verdict") else neg.get("reason", "")
        rows.append({
            "query": neg.query if hasattr(neg, "query") else neg["query"],
            "tools": json.dumps(tools),
            "bad_answers": json.dumps([bad_call]),
            "kind": kind,
            "reject_reason": reason,
        })
    out_path = Path(out_path)
    n = _write_jsonl(out_path, rows)
    log(f"  wrote {n} certified negative(s) -> {out_path}")
    return out_path, n


def build_from_toolgen(result, out_path: str | Path, *, log=print) -> tuple[Path, int, dict]:
    """Convenience: write a :class:`~forgeloop.generators.toolgen.ToolGenResult`'s verified rows to
    Needle JSONL and report coverage, warning on every tool under the >=120/tool threshold. Returns
    ``(path, n_rows, coverage)``."""
    rows = result.rows if hasattr(result, "rows") else result
    path, n = build_needle_jsonl(rows, out_path, log=log)
    cov = needle_coverage(rows)
    for name, c in sorted(cov["below_threshold"].items()):
        log(f"  [warn] tool {name!r}: {c} example(s) < {MIN_EXAMPLES_PER_TOOL} required "
            f"— Needle is documented to overfit below this")
    return path, n, cov
