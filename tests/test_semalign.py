"""Batch-11: CodeRL+ semantic-alignment data factory (forgeloop/training/semalign.py).

The harvest tests EXECUTE real (trusted, test-authored) programs via subprocess — the module's whole
point is that labels come from the interpreter, so these tests exercise that path for real.
"""
from __future__ import annotations

import json

import pytest

from forgeloop.training import semalign
from forgeloop.training.train_lora import TrainConfig


# ---------------------------------------------------------------------------------------------
# probe_points — what counts as the program's observable final state
# ---------------------------------------------------------------------------------------------

def test_probes_module_level_assignments_in_order():
    src = "a = 1\nb, c = 2, 3\nd: int = 4\nd += 1\n"
    assert semalign.probe_points(src) == ["a", "b", "c", "d"]


def test_probes_skip_function_and_class_bodies():
    src = (
        "x = 1\n"
        "def f():\n    local = 2\n    return local\n"
        "class K:\n    attr = 3\n"
        "y = f()\n")
    assert semalign.probe_points(src) == ["x", "y"]


def test_probes_descend_into_control_flow_and_walrus():
    src = (
        "total = 0\n"
        "for i in range(3):\n    total += i\n"
        "if total:\n    flag = True\n"
        "while (n := total - total):\n    break\n")
    got = semalign.probe_points(src)
    assert got[:3] == ["total", "i", "flag"]
    assert "n" in got


def test_probes_exclude_underscore_names_and_annotation_only():
    src = "_private = 1\nx: int\ny = 2\n"
    assert semalign.probe_points(src) == ["y"]


def test_probes_raise_on_unparseable():
    with pytest.raises(SyntaxError):
        semalign.probe_points("def broken(:\n")


# ---------------------------------------------------------------------------------------------
# harvest — the executed-reality label
# ---------------------------------------------------------------------------------------------

def test_harvest_returns_executed_final_values():
    src = "a = 1\na = a + 1\nb = [1, 2]\nb.append(3)\n"
    vals = semalign.harvest(src)
    assert vals == {"a": 2, "b": [1, 2, 3]}


def test_harvest_non_json_values_fall_back_to_repr():
    src = "s = {1, 2}\n"
    vals = semalign.harvest(src)
    assert vals == {"s": "{1, 2}"}  # executed truth, stringified in-process


def test_harvest_program_stdout_does_not_break_the_marker():
    src = "print('hello')\nx = 7\nprint('world')\n"
    assert semalign.harvest(src) == {"x": 7}


def test_harvest_none_on_crash():
    assert semalign.harvest("x = 1\nraise RuntimeError('boom')\n") is None


def test_harvest_none_on_unparseable_and_no_probes():
    assert semalign.harvest("def broken(:\n") is None
    assert semalign.harvest("print('no variables here')\n") is None


def test_harvest_none_on_timeout():
    src = "import time\nx = 1\ntime.sleep(60)\n"
    assert semalign.harvest(src, timeout_s=1.0) is None


def test_harvest_survives_unterminated_stdout():
    # Batch-11 review fix: a program whose stdout ends mid-line must not glue the marker onto its
    # own output and lose the label.
    src = "import sys\nx = 1\nsys.stdout.write('partial')\n"
    assert semalign.harvest(src) == {"x": 1}


def test_forged_marker_cannot_poison_the_label():
    # Batch-11 review fix: a rollout printing the documented MARKER prefix and exiting 0 before the
    # footer runs must yield None (skip) — never the program-authored fake payload. The nonce'd
    # marker makes the forged line invisible to harvest.
    src = ("import sys\n"
           "x = 2\n"
           "print(" + repr(semalign.MARKER + '{"x": 999}') + ")\n"
           "sys.exit(0)\n")
    assert semalign.harvest(src) is None


def test_nan_and_inf_fall_back_to_repr():
    # Batch-11 review fix: NaN/Infinity are not strict JSON — they must take the repr() branch,
    # never leak as bare NaN tokens into the assistant answer key.
    src = "a = float('nan')\nb = float('inf')\n"
    assert semalign.harvest(src) == {"a": "nan", "b": "inf"}


def test_probes_include_match_case_bindings():
    # Batch-11 review fix: match-arm assignments and capture names are observable final state.
    src = ("n = 1\n"
           "match n:\n"
           "    case int() as y:\n"
           "        z = y + 1\n")
    assert semalign.probe_points(src) == ["n", "y", "z"]
    assert semalign.harvest(src) == {"n": 1, "y": 1, "z": 2}


def test_harvest_undefined_probe_is_omitted():
    # `flag` is only assigned on a branch that never runs — reality omits it, never guesses.
    src = "x = 1\nif x > 100:\n    flag = True\n"
    assert semalign.harvest(src) == {"x": 1}


# ---------------------------------------------------------------------------------------------
# build_semalign_rows — the failed-rollout reuse
# ---------------------------------------------------------------------------------------------

def _rec(code, passed=False, task_id="t1"):
    return {"task_id": task_id, "code": code, "passed": passed}


def test_rows_only_from_failed_rollouts():
    rows, report = semalign.build_semalign_rows([
        _rec("a = 1\n", passed=True),    # all-pass: belongs to SFT/distill, not here
        _rec("b = 2\n", passed=False),
    ])
    assert report["n_records"] == 2
    assert report["n_failed_pool"] == 1
    assert report["n_rows"] == len(rows) == 1
    assert rows[0]["family"] == "semalign"
    assert rows[0]["task_id"] == "t1"


def test_row_shape_matches_sft_chat_contract():
    rows, _ = semalign.build_semalign_rows([_rec("total = 40 + 2\n")])
    (row,) = rows
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert "total" in row["messages"][1]["content"]
    assert json.loads(row["messages"][2]["content"]) == {"total": 42}


def test_dedup_and_skip_accounting():
    same = "x = 1\n"
    rows, report = semalign.build_semalign_rows([
        _rec(same), _rec(same),                       # dedup
        _rec("def broken(:\n"),                        # unparseable
        _rec("print('nothing assigned')\n"),           # no probes
        _rec("y = 1\nraise ValueError()\n"),           # did not run
        {"task_id": "t", "passed": False},             # no code
    ])
    assert report["n_dedup_dropped"] == 1
    assert report["n_unparseable"] == 1
    assert report["n_no_probes"] == 1
    assert report["n_did_not_run"] == 1
    assert report["n_no_code"] == 1
    assert report["n_rows"] == len(rows) == 1


def test_non_bool_passed_is_bad_schema_not_guessed():
    # Batch-11 review fix: "false" (a truthy string) must not silently sort the record into the
    # PASSED pool — reject it loudly in the report.
    rows, report = semalign.build_semalign_rows([
        {"task_id": "t", "code": "x = 1\n", "passed": "false"},
    ])
    assert rows == []
    assert report["n_bad_schema"] == 1
    assert report["n_failed_pool"] == 0


def test_max_rows_cap_is_reported_never_silent():
    recs = [_rec(f"v = {i}\n", task_id=f"t{i}") for i in range(3)]
    rows, report = semalign.build_semalign_rows(recs, max_rows=1)
    assert len(rows) == 1
    assert report["n_capped"] == 2  # dropped work is counted, not silently truncated


# ---------------------------------------------------------------------------------------------
# semalign_dry_run — CLI entry; report-only unless out_path given
# ---------------------------------------------------------------------------------------------

def test_dry_run_reports_without_writing(tmp_path):
    src = tmp_path / "records.jsonl"
    src.write_text(json.dumps(_rec("z = 9\n")) + "\n", encoding="utf-8")
    cfg = TrainConfig(semalign_file=str(src))
    out = semalign.semalign_dry_run(cfg)
    assert out["n_rows"] == 1
    assert out["written"] == 0 and out["out"] is None
    assert not list(tmp_path.glob("*chat*"))


def test_dry_run_writes_only_when_out_path_given(tmp_path):
    src = tmp_path / "records.jsonl"
    src.write_text(json.dumps(_rec("z = 9\n")) + "\n"
                   + json.dumps(_rec("q = 'hi'\n")) + "\n", encoding="utf-8")
    dest = tmp_path / "train" / "semalign_chat.jsonl"
    cfg = TrainConfig(semalign_file=str(src))
    out = semalign.semalign_dry_run(cfg, out_path=dest)
    assert out["written"] == out["n_rows"] == 2
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(json.loads(ln)["family"] == "semalign" for ln in lines)


def test_dry_run_missing_records_file_is_an_error_report(tmp_path):
    cfg = TrainConfig(semalign_file=str(tmp_path / "nope.jsonl"))
    out = semalign.semalign_dry_run(cfg)
    assert "error" in out and out["n_rows"] == 0


def test_trainconfig_semalign_defaults():
    cfg = TrainConfig()
    assert cfg.semalign_file == "dataset/semalign_src.jsonl"
    assert cfg.semalign_out == "dataset/train/semalign_chat.jsonl"
    assert cfg.semalign_timeout_s == 10.0
    assert cfg.semalign_max_rows == 500


def test_cli_semalign_data_report_only(tmp_path, capsys):
    from forgeloop import cli
    src = tmp_path / "records.jsonl"
    src.write_text(json.dumps(_rec("k = 3 * 4\n")) + "\n", encoding="utf-8")
    args = cli.build_parser().parse_args(["semalign-data", "--records", str(src)])
    assert args.func(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "semalign-data"
    assert plan["n_rows"] == 1 and plan["written"] == 0


def test_cli_explicit_out_implies_write(tmp_path, capsys):
    # Batch-11 review fix: an explicit --out must write — silently dropping it left users pointing
    # training at a file that was never created.
    from forgeloop import cli
    src = tmp_path / "records.jsonl"
    src.write_text(json.dumps(_rec("k = 5\n")) + "\n", encoding="utf-8")
    dest = tmp_path / "rows.jsonl"
    args = cli.build_parser().parse_args(
        ["semalign-data", "--records", str(src), "--out", str(dest)])
    assert args.func(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["written"] == 1
    assert dest.is_file()
