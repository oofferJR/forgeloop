"""Standalone, OFFLINE tests for the TOOL-CALL data family (forgeloop.generators.toolgen +
forgeloop.training.format_needle).

**reward = reality.** The tool-call factory verifies a function call by pure IN-PROCESS execution — no
model scores anything: NAME (the tool exists) -> SCHEMA (required args, types, enums) -> EXECUTE (the
call runs) -> RETURN (result equals the pinned expected value). A seed whose gold call is actually wrong
is DROPPED; a perturbation is emitted as a hard negative only if execution CONFIRMS it fails.

These tests run OFFLINE against ``examples/tools/home_tools.py`` (convert_temperature is fully computable,
control_light/set_timer have enum/typed args). No models, no torch, no network, no sandbox. We prove:
  * verify_call passes a valid call and rejects each failure mode (missing/typed/enum/name/return).
  * generate_toolcall_rows keeps every valid seed and DROPS a deliberately-mislabeled one.
  * make_hard_negatives emits only CERTIFIED failures, and honestly SKIPS a value-negative when no
    return oracle can prove it wrong.
  * the Needle writer emits {query, tools, answers} with tools/answers as JSON STRINGS that round-trip,
    and coverage flags tools under the >=120/tool threshold.
  * import PURITY: importing the modules drags in no torch/numpy.

Runnable as ``python tests/test_toolgen.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Make the package (and the example tool module) importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples" / "tools"))

import home_tools  # noqa: E402  (from examples/tools)
from forgeloop.generators.toolgen import (  # noqa: E402
    ToolCallSeed,
    ToolSpec,
    generate_toolcall_rows,
    make_hard_negatives,
    toolgen_dry_run,
    verify_call,
)
from forgeloop.training.format_needle import (  # noqa: E402
    MIN_EXAMPLES_PER_TOOL,
    build_from_toolgen,
    build_needle_jsonl,
    build_negatives_jsonl,
    needle_coverage,
)

_TOOLS = home_tools.build_tools()
_SEEDS = home_tools.SEEDS


# --------------------------------------------------------------------------------------------
def test_toolspec_schema_is_needle_shaped():
    spec = next(t for t in _TOOLS if t.name == "convert_temperature")
    sch = spec.schema()
    assert sch["name"] == "convert_temperature"
    assert set(sch["parameters"]) == {"value", "from_unit", "to_unit"}
    # value has no default -> required; from_unit is an enum.
    assert sch["parameters"]["value"]["required"] is True, sch
    assert sch["parameters"]["value"]["type"] == "number", sch
    assert sch["parameters"]["from_unit"]["enum"] == ["C", "F", "K"], sch
    # set_timer.label has a default -> NOT required.
    timer = next(t for t in _TOOLS if t.name == "set_timer")
    assert timer.parameters["label"]["required"] is False, timer.parameters
    assert timer.parameters["duration_minutes"]["required"] is True, timer.parameters
    print("PASS test_toolspec_schema_is_needle_shaped")


def test_verify_call_accepts_valid_call():
    v = verify_call(_TOOLS,
                    {"name": "convert_temperature",
                     "arguments": {"value": 100, "from_unit": "C", "to_unit": "F"}},
                    expected_return=212.0)
    assert v.ok is True, v
    assert v.name_ok and v.schema_ok and v.executes is True and v.return_ok is True, v
    assert v.reward == 1.0, v
    print(f"PASS test_verify_call_accepts_valid_call (reward {v.reward:.2f})")


def test_verify_call_rejects_each_failure_mode():
    # missing required arg -> schema fail
    m = verify_call(_TOOLS, {"name": "convert_temperature",
                             "arguments": {"value": 100, "from_unit": "C"}})
    assert m.ok is False and m.name_ok and not m.schema_ok, m
    assert "to_unit" in m.reason, m

    # wrong type (string where number expected) -> schema fail, never executed
    t = verify_call(_TOOLS, {"name": "set_timer", "arguments": {"duration_minutes": "ten"}})
    assert t.ok is False and not t.schema_ok and t.executes is None, t

    # unknown tool -> name fail
    u = verify_call(_TOOLS, {"name": "no_such_tool", "arguments": {}})
    assert u.ok is False and not u.name_ok, u

    # out-of-enum -> schema fail
    e = verify_call(_TOOLS, {"name": "control_light",
                             "arguments": {"room": "den", "action": "dim"}})
    assert e.ok is False and not e.schema_ok, e
    assert "enum" in e.reason, e

    # valid schema, but WRONG pinned return -> executes True, return_ok False
    r = verify_call(_TOOLS, {"name": "convert_temperature",
                             "arguments": {"value": 100, "from_unit": "C", "to_unit": "F"}},
                    expected_return=999.0)
    assert r.ok is False and r.executes is True and r.return_ok is False, r
    print("PASS test_verify_call_rejects_each_failure_mode")


def test_verify_call_bool_is_not_integer():
    """A bool must not satisfy an integer/number slot (bool is an int subclass in Python)."""
    v = verify_call(_TOOLS, {"name": "set_timer", "arguments": {"duration_minutes": True}})
    assert v.ok is False and not v.schema_ok, v
    print("PASS test_verify_call_bool_is_not_integer")


def test_generate_rows_keeps_valid_and_drops_mislabeled():
    # A deliberately WRONG seed: gold arg has the wrong type -> reality must drop it.
    bad_type = ToolCallSeed("bad", "set_timer", {"duration_minutes": "not a number"})
    # A deliberately WRONG seed: valid call but wrong pinned return -> reality must drop it.
    bad_return = ToolCallSeed("also bad", "convert_temperature",
                              {"value": 0, "from_unit": "C", "to_unit": "F"}, expected_return=1.0)
    seeds = list(_SEEDS) + [bad_type, bad_return]

    result = generate_toolcall_rows(_TOOLS, seeds, log=lambda _m: None)
    assert result.n_kept == len(_SEEDS), (result.n_kept, len(_SEEDS))
    assert result.n_dropped == 2, result.to_dict()
    reasons = " ".join(d["reason"] for d in result.dropped)
    assert "type" in reasons and "expected" in reasons, result.dropped
    # every kept row shows the FULL tool list (a real retrieval task) and a single gold answer.
    row = result.rows[0]
    assert len(row.tools) == len(_TOOLS) and len(row.answers) == 1, row
    print(f"PASS test_generate_rows_keeps_valid_and_drops_mislabeled "
          f"(kept {result.n_kept}, dropped {result.n_dropped})")


def test_hard_negatives_are_all_certified_failures():
    result = generate_toolcall_rows(_TOOLS, _SEEDS, log=lambda _m: None)
    # A return-pinned row (convert_temperature) supports the value-level negative too.
    conv_row = next(r for r in result.rows if r.gold_tool == "convert_temperature")
    negs = make_hard_negatives(_TOOLS, conv_row, log=lambda _m: None)
    kinds = {n.kind for n in negs}
    assert {"drop_required", "wrong_type", "unknown_tool", "wrong_value"} <= kinds, kinds
    for n in negs:
        assert n.verdict.ok is False, (n.kind, n.verdict)   # every emitted negative truly fails
    print(f"PASS test_hard_negatives_are_all_certified_failures (kinds={sorted(kinds)})")


def test_wrong_value_negative_skipped_without_return_oracle():
    """set_timer has no expected_return, so a valid-typed 'wrong' value CANNOT be certified wrong and
    must be honestly SKIPPED (the free-text / no-oracle boundary)."""
    result = generate_toolcall_rows(_TOOLS, _SEEDS, log=lambda _m: None)
    timer_row = next(r for r in result.rows if r.gold_tool == "set_timer")
    negs = make_hard_negatives(_TOOLS, timer_row, log=lambda _m: None)
    kinds = {n.kind for n in negs}
    assert "wrong_value" not in kinds, kinds          # no oracle -> not emitted
    assert "drop_required" in kinds, kinds            # but structural negatives are still certified
    print(f"PASS test_wrong_value_negative_skipped_without_return_oracle (kinds={sorted(kinds)})")


def test_build_needle_jsonl_roundtrips_and_executes():
    result = generate_toolcall_rows(_TOOLS, _SEEDS, log=lambda _m: None)
    out = Path(mkdtemp(prefix="forgeloop-needle-")) / "data.jsonl"
    path, n, cov = build_from_toolgen(result, out, log=lambda _m: None)
    assert path.exists() and n == len(result.rows), (n, len(result.rows))

    tmap = {t.name: t for t in _TOOLS}
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == n
    for ln in lines:
        row = json.loads(ln)
        assert set(row) == {"query", "tools", "answers"}, row
        # tools/answers are JSON STRINGS (Needle's schema), not nested objects.
        assert isinstance(row["tools"], str) and isinstance(row["answers"], str), row
        tools = json.loads(row["tools"])
        answers = json.loads(row["answers"])
        assert isinstance(tools, list) and "name" in tools[0] and "parameters" in tools[0], tools
        call = answers[0]
        # The gold answer actually executes against the real tool (reality, one more time).
        tmap[call["name"]].func(**call["arguments"])
    print(f"PASS test_build_needle_jsonl_roundtrips_and_executes (n={n})")


def test_needle_coverage_flags_below_threshold():
    result = generate_toolcall_rows(_TOOLS, _SEEDS, log=lambda _m: None)
    cov = needle_coverage(result.rows)
    assert cov["threshold"] == MIN_EXAMPLES_PER_TOOL == 120, cov
    # This tiny demo has far fewer than 120/tool, so every tool is flagged.
    assert set(cov["below_threshold"]) == set(cov["per_tool"]), cov
    assert cov["per_tool"]["convert_temperature"] == 3, cov["per_tool"]
    print(f"PASS test_needle_coverage_flags_below_threshold (per_tool={cov['per_tool']})")


def test_build_negatives_jsonl_is_labeled_not_sft():
    result = generate_toolcall_rows(_TOOLS, _SEEDS, log=lambda _m: None)
    conv_row = next(r for r in result.rows if r.gold_tool == "convert_temperature")
    negs = make_hard_negatives(_TOOLS, conv_row, log=lambda _m: None)
    out = Path(mkdtemp(prefix="forgeloop-neg-")) / "negatives.jsonl"
    path, n = build_negatives_jsonl(negs, out, log=lambda _m: None)
    assert n == len(negs) >= 1
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    # A negatives row is NOT a Needle SFT row: it carries bad_answers + kind + reject_reason instead.
    assert set(row) == {"query", "tools", "bad_answers", "kind", "reject_reason"}, row
    assert row["reject_reason"], row
    print(f"PASS test_build_negatives_jsonl_is_labeled_not_sft (n={n})")


def test_dry_run_plan_counts_without_writing():
    plan = toolgen_dry_run(_TOOLS, _SEEDS, log=lambda _m: None)
    assert plan["would_emit"] is True, plan
    assert plan["n_kept"] == len(_SEEDS) and plan["n_dropped"] == 0, plan
    assert plan["n_certified_negatives"] >= len(_SEEDS), plan   # at least one certified neg per row
    assert plan["per_tool_counts"]["convert_temperature"] == 3, plan
    print(f"PASS test_dry_run_plan_counts_without_writing "
          f"(kept={plan['n_kept']}, negs={plan['n_certified_negatives']})")


def test_schema_only_tool_grounds_on_name_and_schema():
    """A tool with func=None can still be name/schema-verified (honestly weaker: no execute/return)."""
    schema_only = ToolSpec(
        name="send_email",
        description="Send an email.",
        parameters={"to": {"type": "string", "description": "recipient", "required": True},
                    "body": {"type": "string", "description": "free text", "required": True}},
        func=None,
    )
    ok = verify_call([schema_only], {"name": "send_email",
                                     "arguments": {"to": "a@b.c", "body": "anything at all"}})
    assert ok.ok is True and ok.executes is None and ok.return_ok is None, ok
    missing = verify_call([schema_only], {"name": "send_email", "arguments": {"to": "a@b.c"}})
    assert missing.ok is False and not missing.schema_ok, missing
    print("PASS test_schema_only_tool_grounds_on_name_and_schema")


def test_import_is_pure_stdlib_no_torch():
    """Importing the generator + writer must not drag in torch/numpy (pure-stdlib contract). Checked in a
    FRESH interpreter so the result is independent of what the pytest process already imported."""
    probe = (
        "import sys; "
        "from forgeloop.generators import toolgen; "
        "from forgeloop.training import format_needle; "
        "assert 'torch' not in sys.modules, 'toolgen import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'toolgen import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        f"not pure stdlib:\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_toolspec_schema_is_needle_shaped()
    test_verify_call_accepts_valid_call()
    test_verify_call_rejects_each_failure_mode()
    test_verify_call_bool_is_not_integer()
    test_generate_rows_keeps_valid_and_drops_mislabeled()
    test_hard_negatives_are_all_certified_failures()
    test_wrong_value_negative_skipped_without_return_oracle()
    test_build_needle_jsonl_roundtrips_and_executes()
    test_needle_coverage_flags_below_threshold()
    test_build_negatives_jsonl_is_labeled_not_sft()
    test_dry_run_plan_counts_without_writing()
    test_schema_only_tool_grounds_on_name_and_schema()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
