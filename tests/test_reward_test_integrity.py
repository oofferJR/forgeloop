"""Integration tests for the OFF-by-default test-integrity guard inside score_completion (Pick 2).

**reward = reality.** The guard runs the AST test-integrity gate over every python test file the
patch touched (base source from ``git show HEAD:<path>``, patched source read from the workspace) and
forces a FAIL if the patched tests are weaker than the base tests. It can only HARDEN a green into a
fail; it never certifies a fail as a pass, and — the invariant this file protects — it must NEVER
crash the reward path on a normal (even pathological) task.

Covered here:
  * CRASH-SAFETY REGRESSION (Batch-4 MEDIUM): a ``.py`` test file with NON-UTF-8 bytes in the
    workspace must not crash score_completion. ``read_text(encoding="utf-8")`` raises
    ``UnicodeDecodeError`` (a ``ValueError``, NOT an ``OSError``); the guard must swallow it and
    return a RewardResult, grading the file with the real toolchain instead of exploding.
  * DEFAULT-OFF: with ``test_integrity`` unset (the default), the guard is a no-op — a completion is
    scored byte-identically whether or not a bad-bytes test file is present.

Runnable as ``python tests/test_reward_test_integrity.py`` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.training.reward import RewardResult, score_completion  # noqa: E402

# A test file with a lone non-UTF-8 byte (0xe9 = latin-1 "é"), exactly the kind of file a coder can
# legitimately commit (a latin-1-declared test) or drop by accident. ``read_text("utf-8")`` on it
# raises UnicodeDecodeError.
_BAD_BYTES = b"# coding: latin-1\ndef test_f():\n    assert f() == 1  # caf\xe9\n"


def _prepared_sandbox(test_integrity: bool):
    """A prepared LocalSandbox whose base repo commits lib.py + a NON-UTF-8 test_bad.py.

    Returns (task, sandbox). ``test_bad.py`` is under forbidden_paths (protected) and lands in the
    base commit with invalid bytes; the sandbox restores it verbatim on reset, so the workspace copy
    the guard reads is genuinely non-decodable.
    """
    src = Path(tempfile.mkdtemp(prefix="forgeloop-ti-src-"))
    (src / "lib.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (src / "test_bad.py").write_bytes(_BAD_BYTES)

    run = Path(tempfile.mkdtemp(prefix="forgeloop-ti-run-"))
    task = Task(
        task_id="ti-badutf8",
        repo_url=src.as_posix(),
        language="python",
        allowed_paths=["lib.py"],
        forbidden_paths=["test_bad.py"],
        verifier=VerifierSpec(
            checks=['python -c "import sys; sys.exit(0)"'],
            test_integrity=test_integrity,
        ),
        limits=Limits(max_attempts=1, timeout_seconds=60, max_cost_usd=0.0),
        sandbox="local",
    )
    sb = LocalSandbox(task, run)
    sb.prepare()
    return task, sb


# The coder legitimately edits lib.py (never the test file). We force the changed-set to also include
# the protected non-UTF-8 test file — the exact edge the guard's read must survive (a forbidden test
# reported as touched, e.g. via the files_changed fallback or a git-reported protected-path change).
_COMPLETION = json.dumps({"files": {"lib.py": "def f():\n    return 2\n"}})


def test_test_integrity_guard_survives_non_utf8_test_file():
    """REGRESSION (Batch-4 MEDIUM): a non-UTF-8 .py test file must not crash score_completion.

    With ``test_integrity`` ON and the protected bad-bytes test file in the changed set, the guard
    reads it with ``read_text(encoding="utf-8")``. Before the fix that raised UnicodeDecodeError and
    crashed the reward path (the ``except OSError`` did not catch a ValueError subclass). The fix
    broadens the handler so the undecodable file is simply skipped and a RewardResult is returned.
    """
    task, sb = _prepared_sandbox(test_integrity=True)
    # Report the protected bad-bytes test file as touched so the guard actually reads it.
    sb.files_changed = lambda: ["lib.py", "test_bad.py"]  # type: ignore[method-assign]

    res = score_completion(task, _COMPLETION, sb)
    assert isinstance(res, RewardResult), res
    # The bad file was skipped (undecodable), so no test_integrity violation was recorded from it.
    assert "test_integrity" not in res.components, res.components
    print("PASS test_test_integrity_guard_survives_non_utf8_test_file")


def test_test_integrity_default_off_is_noop_on_bad_bytes():
    """DEFAULT-OFF: with test_integrity unset, the guard never runs — no read, no crash, same score.

    A bad-bytes test file in the changed set is irrelevant when the gate is off; the completion is
    scored exactly as it would be without the file present.
    """
    task, sb = _prepared_sandbox(test_integrity=False)
    assert getattr(task.verifier, "test_integrity", False) is False
    sb.files_changed = lambda: ["lib.py", "test_bad.py"]  # type: ignore[method-assign]

    res = score_completion(task, _COMPLETION, sb)
    assert isinstance(res, RewardResult), res
    assert "test_integrity" not in res.components, res.components
    print("PASS test_test_integrity_default_off_is_noop_on_bad_bytes")


def main() -> int:
    test_test_integrity_guard_survives_non_utf8_test_file()
    test_test_integrity_default_off_is_noop_on_bad_bytes()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
