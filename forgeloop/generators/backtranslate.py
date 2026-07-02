"""Issue BACK-TRANSLATION: write the bug report FROM the executed fail->pass evidence.

R2E-Gym / SWE-GEN (2504.07164): instead of leaking the fix into the task text, describe the
OBSERVED BROKEN BEHAVIOUR — a symptom-first report, the way a real user files an issue. The
generator already knows, for each verified task, exactly how reality broke: the mutation name,
the classified `failure_type`, a short `failure_summary` from the failing check's output, the
`diff`/patch that was applied, and the `file`. `build_issue` turns that evidence into a
GitHub-style issue that names the SYMPTOM but NEVER the fix.

Two paths, one signature:
  * provider=None (default, fully offline): a DETERMINISTIC template synthesizes a richer
    natural-language report than the current one-liner — symptom-first, keyed off `failure_type`
    and `failure_summary`, WITHOUT ever naming the remedy ("revert line N", "change X back").
  * provider given: prompt it (system+user) to write the issue FROM the evidence, symptom-first,
    and return `resp.text`. On ANY provider error, fall back to the deterministic template.

Pure stdlib (imports only `re`). No torch/numpy. The provider is duck-typed
(`provider.complete(system, user).text`) so this module never imports the provider package.
"""
from __future__ import annotations

import re

# failure_type -> (symptom sentence, expected-behaviour sentence). Symptom-first, fix-free.
_SYMPTOM: dict[str, tuple[str, str]] = {
    "test_failure": (
        "the test suite reports a failing assertion — the code returns the wrong result "
        "for at least one input",
        "the affected function should return the value the tests expect",
    ),
    "assertion_error": (
        "an assertion fails at runtime: a computed value does not match what the code claims "
        "it should be",
        "the computed value should satisfy the assertion again",
    ),
    "runtime_panic": (
        "the program crashes at runtime instead of completing normally",
        "the operation should run to completion without crashing",
    ),
    "value_error": (
        "the code raises a ValueError on input it used to accept",
        "that input should be handled gracefully instead of raising",
    ),
    "type_error": (
        "the code raises a TypeError where it previously produced a value",
        "the operation should produce a value of the expected type",
    ),
    "name_error": (
        "the code raises a NameError — it references something that is no longer defined",
        "every referenced name should resolve",
    ),
    "import_error": (
        "importing the module fails — something it used to provide is now missing",
        "the module should import and expose its public API as before",
    ),
    "syntax_error": (
        "the file no longer parses: loading it raises a SyntaxError",
        "the module should load without a syntax error",
    ),
    "timeout": (
        "the operation now hangs and never finishes within the time limit",
        "the operation should complete promptly as it did before",
    ),
    "rust_compile_error": (
        "the crate no longer compiles — the build stops with an error",
        "the crate should compile cleanly",
    ),
    "build_error": (
        "the build fails with an error before the tests can even run",
        "the project should build successfully",
    ),
}

# Generic fallback when the failure_type is unknown / unmapped.
_GENERIC = (
    "the verifier reports a failure — the code no longer behaves as its tests require",
    "the checks should pass again",
)

# Phrases that would leak the FIX; scrubbed from any summary we echo into the issue.
_FIX_LEAK_RE = re.compile(
    r"\b(revert|undo|re-?apply|change .* back|restore|original (?:contents|value|line)|"
    r"line \d+|mutation|off-by-one|flip(?:ped)?|swap(?:ped)?|negat(?:e|ed))\b",
    re.IGNORECASE,
)


def _scrub_fix_hints(summary: str) -> str:
    """Redact fix-revealing phrases from an echoed failure summary (symptom stays, fix goes)."""
    if not summary:
        return ""
    return _FIX_LEAK_RE.sub("[redacted]", summary)


def _template_issue(failure_type: str, failure_summary: str, file: str) -> str:
    """Deterministic, richer-than-one-liner, symptom-first issue. Never names the fix."""
    symptom, expected = _SYMPTOM.get(failure_type or "", _GENERIC)
    scrubbed = _scrub_fix_hints(failure_summary or "").strip()

    lines = ["## Bug report", ""]
    lines.append(f"**Observed behaviour:** After a recent change, {symptom}.")
    if file:
        lines.append("")
        lines.append(f"The failure surfaces in `{file}`.")
    lines.append("")
    lines.append(f"**Expected behaviour:** {expected[0].upper() + expected[1:]}.")
    if scrubbed:
        lines.append("")
        lines.append("**Verifier output (symptom):**")
        lines.append("")
        lines.append("```")
        lines.append(scrubbed)
        lines.append("```")
    lines.append("")
    lines.append("Please investigate and fix the underlying cause. Do not modify the tests.")
    return "\n".join(lines)


_SYS_PROMPT = (
    "You are a user filing a concise GitHub issue about a software bug. "
    "Write ONLY the issue body in Markdown. Describe the OBSERVED broken behaviour "
    "(the symptom) and the expected behaviour. Do NOT propose or describe the fix, do NOT "
    "mention diffs, line numbers, reverts, or which change to make. Do not mention that this "
    "was a synthetic or injected bug."
)


def _user_prompt(failure_type: str, failure_summary: str, diff: str, file: str) -> str:
    parts = [
        "Write a symptom-first bug report from this evidence.",
        f"Affected file: {file or '(unknown)'}",
        f"Failure category: {failure_type or 'unknown'}",
    ]
    if failure_summary:
        parts.append(f"Verifier output (symptom only): {_scrub_fix_hints(failure_summary)}")
    # The diff is provided for the model's grounding but it must NOT echo it back.
    if diff:
        parts.append(
            "The following change caused the regression (context ONLY — never reveal or "
            "reference it in the issue):")
        parts.append(diff[:2000])
    parts.append(
        "Output just the issue body: an 'Observed behaviour' and an 'Expected behaviour', "
        "symptom-first, with no hint of the fix.")
    return "\n\n".join(parts)


def build_issue(mutation_name: str, failure_type: str, failure_summary: str,
                diff: str, file: str, provider=None) -> str:
    """Synthesize a symptom-first bug report from the executed fail->pass evidence.

    Args:
      mutation_name: the operator that injected the bug (used only for provider grounding;
                     NEVER surfaced in the issue text).
      failure_type:  the classified failure category (e.g. "test_failure", "value_error").
      failure_summary: a short snippet of the failing check's output (the symptom).
      diff:          the applied patch/diff (provider grounding only; never echoed).
      file:          the file where the failure surfaces.
      provider:      optional LLMProvider-like object with `.complete(system, user).text`.
                     When None (default), a deterministic template is used (fully offline).

    Returns the issue body (Markdown). Never raises: any provider error falls back to the
    deterministic template.
    """
    template = _template_issue(failure_type, failure_summary, file)
    if provider is None:
        return template
    try:
        resp = provider.complete(_SYS_PROMPT,
                                 _user_prompt(failure_type, failure_summary, diff, file))
        text = (getattr(resp, "text", "") or "").strip()
        if not text:
            return template
        return text
    except Exception:
        # provider unavailable / errored / malformed -> deterministic offline fallback
        return template
