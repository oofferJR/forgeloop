"""OFFLINE unit tests for issue BACK-TRANSLATION (build_issue).

No pytest/network/torch required. We assert:
  * the template fallback (provider=None) is DETERMINISTIC, mentions the symptom, and never
    leaks the fix (no raw "revert"/"line N"/"off-by-one" etc.),
  * the provider path uses a stub provider and returns its `.text`,
  * a provider that raises falls back to the deterministic template,
  * purity: importing backtranslate never drags in torch/numpy.

Runnable as `python tests/test_backtranslate.py` (exits non-zero on failure) and
pytest-discoverable (module-level test_* functions).
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators.backtranslate import build_issue  # noqa: E402


@dataclass
class _StubResp:
    text: str


class _StubProvider:
    """Echoes a fixed issue body; records the last (system, user) it was called with."""

    def __init__(self, text: str):
        self._text = text
        self.last_system = None
        self.last_user = None

    def complete(self, system: str, user: str):
        self.last_system = system
        self.last_user = user
        return _StubResp(self._text)


class _BoomProvider:
    def complete(self, system: str, user: str):
        raise RuntimeError("provider unavailable")


class _EmptyProvider:
    def complete(self, system: str, user: str):
        return _StubResp("   ")


# Fix-leaking words that must NOT appear in a symptom-first issue.
_LEAK_RE = re.compile(
    r"\b(revert|undo|off-by-one|flip|swap|negate|mutation|original contents)\b", re.IGNORECASE)


def test_import_is_pure_stdlib_no_torch():
    """backtranslate must import with zero ML deps."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.generators import backtranslate; "
        "assert 'torch' not in sys.modules, 'backtranslate import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'backtranslate import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "backtranslate import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_template_fallback_is_deterministic_and_symptom_first():
    """provider=None -> deterministic, mentions symptom+expected, and leaks no fix."""
    a = build_issue("off_by_one", "value_error",
                    "`python test_parser.py` -> ValueError: invalid literal for int()",
                    diff="- return x\n+ return None", file="parser.py")
    b = build_issue("off_by_one", "value_error",
                    "`python test_parser.py` -> ValueError: invalid literal for int()",
                    diff="- return x\n+ return None", file="parser.py")
    assert a == b, "template must be deterministic for identical evidence"

    assert "Observed behaviour" in a, a
    assert "Expected behaviour" in a, a
    assert "parser.py" in a, "issue should mention the affected file"
    # symptom of value_error mapping present
    assert "ValueError" in a, a
    # NO fix leak
    assert not _LEAK_RE.search(a), f"issue leaked a fix hint: {a!r}"
    print("PASS test_template_fallback_is_deterministic_and_symptom_first")


def test_template_scrubs_fix_hints_from_summary():
    """A summary that mentions the fix (revert/line N/off-by-one) is redacted in the issue."""
    leaky = "revert line 6: off-by-one literal `1` -> `2` and restore original contents"
    issue = build_issue("off_by_one", "test_failure", leaky, diff="", file="m.py")
    assert not _LEAK_RE.search(issue), f"fix hint survived scrubbing: {issue!r}"
    assert "[redacted]" in issue, "expected redaction marker where the fix hint was"
    print("PASS test_template_scrubs_fix_hints_from_summary")


def test_unknown_failure_type_uses_generic_symptom():
    """An unmapped failure_type still yields a symptom-first issue (generic fallback)."""
    issue = build_issue("whatever", "some_new_category", "`cmd` -> boom", diff="", file="x.py")
    assert "Observed behaviour" in issue and "Expected behaviour" in issue
    assert "x.py" in issue
    print("PASS test_unknown_failure_type_uses_generic_symptom")


def test_provider_path_returns_provider_text():
    """provider given -> returns resp.text, and the fix (mutation/diff) is not in the prompt-visible output."""
    stub = _StubProvider("## Bug\nObserved: the parser crashes on empty input.\n")
    out = build_issue("off_by_one", "value_error", "`cmd` -> ValueError",
                      diff="- a\n+ b", file="parser.py", provider=stub)
    assert out == "## Bug\nObserved: the parser crashes on empty input.", repr(out)
    # the provider was actually prompted with a system + user message
    assert stub.last_system and stub.last_user
    assert "symptom" in stub.last_system.lower()
    # the system prompt forbids revealing the fix
    assert "not" in stub.last_system.lower() and "fix" in stub.last_system.lower()
    print("PASS test_provider_path_returns_provider_text")


def test_provider_error_falls_back_to_template():
    """A raising provider -> deterministic template (never raises out)."""
    template = build_issue("off_by_one", "test_failure", "`cmd` -> assertion failed",
                           diff="", file="m.py")
    out = build_issue("off_by_one", "test_failure", "`cmd` -> assertion failed",
                      diff="", file="m.py", provider=_BoomProvider())
    assert out == template, "provider error should fall back to the exact template"
    print("PASS test_provider_error_falls_back_to_template")


def test_empty_provider_output_falls_back_to_template():
    """A provider returning blank text -> template fallback (no empty issue)."""
    template = build_issue("off_by_one", "test_failure", "`cmd` -> assertion failed",
                           diff="", file="m.py")
    out = build_issue("off_by_one", "test_failure", "`cmd` -> assertion failed",
                      diff="", file="m.py", provider=_EmptyProvider())
    assert out == template
    print("PASS test_empty_provider_output_falls_back_to_template")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_template_fallback_is_deterministic_and_symptom_first()
    test_template_scrubs_fix_hints_from_summary()
    test_unknown_failure_type_uses_generic_symptom()
    test_provider_path_returns_provider_text()
    test_provider_error_falls_back_to_template()
    test_empty_provider_output_falls_back_to_template()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
