"""Offline tests for the trained-verifier (ORM) dataset builder + dry-run. No torch needed.

We write a couple of fake runs/<id>/<ts>/trajectory.json files (plain dicts, exactly the shape
loop.py stores) mixing passed/failed/error attempts, then assert build_verifier_dataset harvests
the right labeled rows and skips the error / empty-patch attempt. Then verifier_dry_run reports the
same counts WITHOUT importing torch. Pure logic — proves the harvest + labeling is correct.

Runnable as `python tests/test_train_verifier.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.train_verifier import (  # noqa: E402
    VerifierConfig, build_verifier_dataset, format_verifier_input, verifier_dry_run)


def _traj(task_id: str) -> dict:
    """One trajectory dict: a passed attempt, a failed attempt, and an error/empty-patch attempt
    that MUST be skipped (no clean label and no diff to learn from)."""
    return {
        "task_id": task_id,
        "status": "failed_then_passed",
        "attempts": [
            {
                "attempt_id": "a0", "index": 0, "model": "m", "agent_role": "coder",
                "prompt": f"fix the bug in {task_id}",
                "patch": "--- a/x.py\n+++ b/x.py\n+    return None\n",
                "verdict": "failed",
            },
            {
                "attempt_id": "a1", "index": 1, "model": "m", "agent_role": "coder",
                "prompt": f"fix the bug in {task_id}",
                "patch": "--- a/x.py\n+++ b/x.py\n+    return int(text)\n",
                "verdict": "passed",
            },
            {
                # error verdict AND empty patch -> skipped on both counts
                "attempt_id": "a2", "index": 2, "model": "m", "agent_role": "coder",
                "prompt": f"fix the bug in {task_id}",
                "patch": "",
                "verdict": "error",
            },
        ],
    }


def _write_runs(root: Path) -> None:
    for tid in ("task-alpha", "task-beta"):
        d = root / tid / "20260101-000000"
        d.mkdir(parents=True, exist_ok=True)
        (d / "trajectory.json").write_text(json.dumps(_traj(tid)), encoding="utf-8")
    # a malformed file that must be skipped without raising
    bad = root / "task-bad" / "20260101-000000"
    bad.mkdir(parents=True, exist_ok=True)
    (bad / "trajectory.json").write_text("{ not json", encoding="utf-8")


def test_build_verifier_dataset_labels_and_skips():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "runs"
        root.mkdir()
        _write_runs(root)
        out = Path(td) / "verifier.jsonl"

        path, n, n_pos, n_neg = build_verifier_dataset(runs_dir=root, out_path=out)

        # 2 trajectories x (1 passed + 1 failed) = 4 rows; the error/empty attempts are skipped.
        assert path == out, path
        assert n == 4, n
        assert n_pos == 2, n_pos
        assert n_neg == 2, n_neg

        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 4, rows
        # Labels match the real verdict, and no empty-patch row leaked in.
        for r in rows:
            assert r["label"] in (0, 1), r
            assert "# Candidate patch" in r["text"], r
            assert "return None" in r["text"] or "return int(text)" in r["text"], r
        labels = sorted(r["label"] for r in rows)
        assert labels == [0, 0, 1, 1], labels
        # the passed-attempt patch is labeled 1, the failed-attempt patch is labeled 0
        for r in rows:
            if "return int(text)" in r["text"]:
                assert r["label"] == 1, r
            if r["text"].count("return None") and "return int(text)" not in r["text"]:
                assert r["label"] == 0, r

    print("PASS test_build_verifier_dataset_labels_and_skips")


def test_verifier_dry_run_counts_without_torch():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "runs"
        root.mkdir()
        _write_runs(root)
        out = Path(td) / "verifier.jsonl"

        cfg = VerifierConfig(runs_dir=str(root), data_out=str(out))
        plan = verifier_dry_run(cfg)

        assert plan["mode"] == "verifier-dry-run", plan
        assert plan["rows"] == 4, plan
        assert plan["positives"] == 2, plan
        assert plan["negatives"] == 2, plan
        assert plan["data_out"] == str(out), plan
        assert plan["base_model"] == cfg.base_model, plan
    print("PASS test_verifier_dry_run_counts_without_torch")


def test_verifier_dry_run_does_not_import_torch():
    """The dry-run path must stay torch-free (so CI without torch can validate config + data).

    Asserting `'torch' not in sys.modules` IN-PROCESS is brittle under pytest: an earlier test that
    legitimately loads torch (e.g. test_hf_local) pollutes sys.modules and trips the assertion even
    though verifier_dry_run itself never imports torch. So we prove the laziness in a FRESH
    interpreter, which is ordering-independent."""
    code = (
        "import sys, json, tempfile\n"
        "from pathlib import Path\n"
        "from forgeloop.training.train_verifier import VerifierConfig, verifier_dry_run\n"
        "td = tempfile.mkdtemp(); d = Path(td)/'runs'/'t'/'ts'; d.mkdir(parents=True)\n"
        "traj = {'task_id':'t','attempts':[{'prompt':'p','patch':'--- a\\n+ x\\n','verdict':'passed'}]}\n"
        "(d/'trajectory.json').write_text(json.dumps(traj))\n"
        "plan = verifier_dry_run(VerifierConfig(runs_dir=str(Path(td)/'runs'), data_out=str(Path(td)/'v.jsonl')))\n"
        "assert plan['mode']=='verifier-dry-run', plan\n"
        "assert 'torch' not in sys.modules, 'dry-run path imported torch'\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert res.returncode == 0 and "OK" in res.stdout, (res.stdout, res.stderr)
    print("PASS test_verifier_dry_run_does_not_import_torch")


def test_verifier_dry_run_raises_on_empty():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "runs"
        root.mkdir()  # no trajectories at all
        out = Path(td) / "verifier.jsonl"
        cfg = VerifierConfig(runs_dir=str(root), data_out=str(out))
        try:
            verifier_dry_run(cfg)
        except ValueError as exc:
            assert "harvest" in str(exc).lower() or "run some tasks" in str(exc).lower(), exc
            print("PASS test_verifier_dry_run_raises_on_empty")
        else:
            raise AssertionError("expected ValueError when no trajectories exist")


def test_format_verifier_input_includes_prompt_and_patch():
    text = format_verifier_input("the issue text here", "the patch diff here")
    assert "the issue text here" in text, text
    assert "the patch diff here" in text, text
    assert "# Candidate patch" in text, text
    print("PASS test_format_verifier_input_includes_prompt_and_patch")


def test_calibration_split_is_group_disjoint_no_leakage():
    """Batch-2 V regression: the held-out calibration slice must NOT share any task_id with the
    training set (else AUC/ECE would be measured on trained-on data and inflated)."""
    from forgeloop.training.train_verifier import _split_holdout

    rows = [{"task_id": f"t{i % 4}", "text": "x", "label": i % 2} for i in range(20)]
    holdout, train = _split_holdout(rows, frac=0.25, seed=0)
    hold_tasks = {r["task_id"] for r in holdout}
    train_tasks = {r["task_id"] for r in train}
    assert hold_tasks and train_tasks, (hold_tasks, train_tasks)
    assert hold_tasks.isdisjoint(train_tasks), f"task leakage across splits: {hold_tasks & train_tasks}"
    assert len(holdout) + len(train) == len(rows), (len(holdout), len(train))
    print("PASS test_calibration_split_is_group_disjoint_no_leakage")


def test_orm_gate_distrusts_uncalibrated():
    """Batch-2 V regression: a poorly/uncalibrated ORM must NOT be trusted for selection — the gate
    refuses it and _orm_trusted returns False, so the caller falls back to EXECUTED ranking."""
    import json
    import tempfile

    from forgeloop.training.eval_gate import verifier_gate
    from forgeloop.training.select import _orm_trusted

    assert verifier_gate({})["promote"] is False                                     # no metrics
    assert verifier_gate({"calibration": {"auc": 0.9, "ece": 0.4}})["promote"] is False   # bad ECE
    assert verifier_gate({"calibration": {"auc": 0.9, "ece": 0.05}})["promote"] is True   # trusted
    assert _orm_trusted(None) is False
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "verifier_meta.json").write_text(json.dumps({"base_model": "x"}), encoding="utf-8")
        assert _orm_trusted(td) is False   # meta present but no calibration -> untrusted
    print("PASS test_orm_gate_distrusts_uncalibrated")


def main() -> int:
    test_build_verifier_dataset_labels_and_skips()
    test_calibration_split_is_group_disjoint_no_leakage()
    test_orm_gate_distrusts_uncalibrated()
    test_verifier_dry_run_counts_without_torch()
    test_verifier_dry_run_does_not_import_torch()
    test_verifier_dry_run_raises_on_empty()
    test_format_verifier_input_includes_prompt_and_patch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
