"""Offline tests for SEQUENTIAL execution-signature self-consistency + early-stop (Pick 3).

**reward = reality.** produce_sequential draws candidates ONE AT A TIME, scores each with the REAL
verifier, clusters on the EXECUTED per-check signature `tuple(sorted(per_check))`, and STOPS the
moment the largest all-passed cluster reaches ``agree_k`` members — saving verifier runs on easy
tasks (ESC, arxiv 2401.10480). Consensus is over real execution outcomes; a model never votes.

These tests use a scripted stub provider (a controlled sequence of candidate texts) + a real
LocalSandbox over examples/sample_repo_python, so they exercise the SELECTION LOGIC deterministically
with no network and no torch. We prove:

  1. early-stop fires at agree_k (STRICTLY fewer than max_n draws) when two candidates converge to
     the same all-passed signature — and the winner really passes the verifier;
  2. when candidates NEVER all-pass, it runs to max_n and falls back to execution ranking, returning
     the best real candidate without faking green;
  3. unparseable samples are skipped (they don't count toward consensus, and a later good sample
     still wins);
  4. import purity: importing sequential_select does NOT drag in torch/numpy.

Runnable as `python tests/test_sequential_select.py` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.agents.coder import CoderAgent  # noqa: E402
from forgeloop.agents.context import build_context  # noqa: E402
from forgeloop.providers.base import LLMResponse  # noqa: E402
from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402
from forgeloop.training.reward import TaskReward  # noqa: E402
from forgeloop.training.sequential_select import produce_sequential  # noqa: E402

SEED = ROOT / "examples" / "sample_repo_python"

# The seed's own check harness: passes only when parse("42,foo")==42 AND parse("")is None.
_CHECK = "python test_parser.py"

# Two byte-DIFFERENT but behaviorally-IDENTICAL correct patches -> the SAME executed all-pass
# signature (they cluster together, so agree_k=2 is reached).
_CORRECT_A = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n    return int(text.split(\",\")[0])\n"}})
_CORRECT_B = json.dumps({"files": {"parser.py":
    "def parse(text):\n"
    "    if text == '':\n"          # different source, identical behavior
    "        return None\n"
    "    parts = text.split(',')\n"
    "    return int(parts[0])\n"}})
# Wrong: returns None for everything -> fails parse("42,foo")==42 -> a DIFFERENT, FAILING signature.
_WRONG = json.dumps({"files": {"parser.py": "def parse(text):\n    return None\n"}})
# Not valid JSON with a files object -> unparseable, must be skipped.
_UNPARSEABLE = "sorry, I couldn't figure this one out."


def _task() -> Task:
    return Task(
        task_id="seq-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=[_CHECK]),
        sandbox="local",
    )


class _CountingProvider:
    """Returns a scripted list of completions in order, counting how many were actually requested.

    Unlike test_select._FakeProvider (which cycles), this STOPS at the end of the script so we can
    assert early-stop drew strictly fewer than the whole script. Extra draws beyond the script would
    raise, proving the loop stopped early."""

    def __init__(self, scripted: list[str]):
        self.model = "seq-coder"
        self._scripted = scripted
        self.calls = 0

    def complete(self, system: str, user: str) -> LLMResponse:
        if self.calls >= len(self._scripted):
            raise AssertionError(
                f"provider called {self.calls + 1} times but only {len(self._scripted)} "
                "candidates were scripted — early-stop failed to stop")
        text = self._scripted[self.calls]
        self.calls += 1
        return LLMResponse(text=text, model=self.model, cost_usd=0.01)


def test_early_stop_fires_at_agree_k_before_max_n():
    """Two converging correct patches -> the all-passed cluster hits agree_k=2 on draw 2, so the
    loop stops after 2 of a would-be 5 draws (saving 3 real verifier runs)."""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            context = build_context(tr.sandbox, tr.task)
            # Script has 5 slots, but only the first 2 should ever be drawn.
            provider = _CountingProvider([_CORRECT_A, _CORRECT_B, _WRONG, _WRONG, _WRONG])
            coder = CoderAgent(provider)

            out = produce_sequential(coder, tr.task, context, [], tr.sandbox,
                                     max_n=5, agree_k=2)

            # Early-stop: drew exactly agree_k=2, NOT the full max_n=5.
            assert provider.calls == 2, provider.calls
            assert getattr(out.response, "samples_drawn", None) == 2, out.response
            # cost summed over exactly the 2 drawn samples.
            assert abs(out.response.cost_usd - 0.02) < 1e-9, out.response.cost_usd
            assert out.response.model == "seq-coder", out.response.model

            # Winner is a correct patch (lowest index in the passing cluster == CORRECT_A).
            assert "parser.py" in out.files, out.files
            assert "if not text" in out.files["parser.py"], out.files["parser.py"]

            # reward = reality: re-score the winner -> the real verifier passes.
            result = tr.score(out.response.text)
            assert result.passed is True, result
        finally:
            tr.close()
    print("PASS test_early_stop_fires_at_agree_k_before_max_n")


def test_runs_to_max_n_and_falls_back_when_never_all_pass():
    """When no candidate ever all-passes, there is no all-passed cluster to reach agree_k, so the
    loop runs to max_n and falls back to execution ranking — returning a real candidate, faking
    nothing green."""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            context = build_context(tr.sandbox, tr.task)
            # Three wrong candidates, all sharing the SAME failing signature. max_n=3.
            provider = _CountingProvider([_WRONG, _WRONG, _WRONG])
            coder = CoderAgent(provider)

            out = produce_sequential(coder, tr.task, context, [], tr.sandbox,
                                     max_n=3, agree_k=2)

            # No early-stop: drew all max_n=3.
            assert provider.calls == 3, provider.calls
            assert getattr(out.response, "samples_drawn", None) == 3, out.response
            # A real (wrong) candidate is returned — nothing green was faked.
            assert "parser.py" in out.files, out.files
            # And reality agrees it does NOT pass.
            result = tr.score(out.response.text)
            assert result.passed is False, result
        finally:
            tr.close()
    print("PASS test_runs_to_max_n_and_falls_back_when_never_all_pass")


def test_unparseable_samples_are_skipped():
    """An unparseable first sample is skipped (doesn't count toward consensus); the two later
    correct samples still converge and win."""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            context = build_context(tr.sandbox, tr.task)
            # draw 1 = garbage (skipped), draws 2 & 3 = two correct patches -> agree_k=2 on draw 3.
            provider = _CountingProvider([_UNPARSEABLE, _CORRECT_A, _CORRECT_B, _WRONG])
            coder = CoderAgent(provider)

            out = produce_sequential(coder, tr.task, context, [], tr.sandbox,
                                     max_n=4, agree_k=2)

            # Drew 3 (garbage + 2 correct); stopped before the 4th. samples_drawn counts ALL draws.
            assert provider.calls == 3, provider.calls
            assert getattr(out.response, "samples_drawn", None) == 3, out.response
            # The winning patch is a correct one, and it really passes.
            assert "parser.py" in out.files, out.files
            result = tr.score(out.response.text)
            assert result.passed is True, result
        finally:
            tr.close()
    print("PASS test_unparseable_samples_are_skipped")


def test_import_is_pure_stdlib_no_torch():
    """sequential_select must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may already have imported (e.g. test_hf_local pulls in torch). A clean subprocess
    is the honest test of the purity contract."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import sequential_select; "
        "assert 'torch' not in sys.modules, 'sequential_select import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'sequential_select import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "sequential_select import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_early_stop_fires_at_agree_k_before_max_n()
    test_runs_to_max_n_and_falls_back_when_never_all_pass()
    test_unparseable_samples_are_skipped()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
