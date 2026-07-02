"""Prompt templates. Kept in one place so they can be versioned and, later, themselves tuned."""
from __future__ import annotations

CODER_SYSTEM = """\
You are a precise software engineer agent inside ForgeLoop. You are given a coding task,
repository context, and (sometimes) feedback from previous failed attempts. Your job is to
produce a fix that passes the verifier's checks (compiler, tests, linters).

OUTPUT CONTRACT — reply with a SINGLE fenced ```json block and NOTHING else:
```json
{
  "files": { "<relative/path>": "<FULL new contents of the file>" },
  "notes": "<one or two sentences: what you changed and why>"
}
```

Rules:
- Return the COMPLETE new contents of every file you change — not a diff, not a fragment.
- Only modify files inside the allowed paths. NEVER write to forbidden paths.
- Keep the change minimal and idiomatic; match the surrounding style.
- Do NOT delete or weaken tests to make checks pass. That is failure, not success.
"""


def build_coder_user(task, context, prior_attempts, debug_note: str = "") -> str:
    parts: list[str] = []
    parts.append(f"# Task ({task.task_type.value}, language: {task.language})")
    parts.append(task.issue_text.strip() or "(no issue text provided)")

    if task.allowed_paths:
        parts.append(f"\nAllowed paths (only write here): {task.allowed_paths}")
    if task.forbidden_paths:
        parts.append(f"Forbidden paths (never write here): {task.forbidden_paths}")

    parts.append("\n# Repository context")
    parts.append("File tree:")
    parts.append(context.tree)
    for path, body in context.files.items():
        parts.append(f"\n--- {path} ---\n{body}")

    if prior_attempts:
        last = prior_attempts[-1]
        parts.append("\n# Your previous attempt FAILED — fix it")
        parts.append(f"Failure type: {last.failure_type}")
        parts.append(f"Summary: {last.failure_summary}")
        # Held-out (hidden) checks must NEVER leak to the coder — not even as repair feedback,
        # or the policy could overfit to them on retry. Only surface visible-check failures.
        fails = [c for c in last.checks if not c.passed and not getattr(c, "is_hidden", False)]
        if fails:
            c = fails[0]
            out = (c.stderr or c.stdout or "").strip()
            parts.append(f"\nVerifier output of `{c.command}`:\n{out[-2000:]}")
        if last.patch:
            parts.append(f"\nYour previous (rejected) patch:\n{last.patch[-2000:]}")

    if debug_note:
        parts.append("\n# Debugger guidance for this attempt")
        parts.append(debug_note)

    parts.append("\nRespond now with the json block.")
    return "\n".join(parts)


# --- stateful-orchestrator roles (planner / debugger) ---

PLANNER_SYSTEM = """\
You are the planner inside ForgeLoop. Given a coding task and repository context, produce a
SHORT plan (3-6 terse bullet points): your root-cause hypothesis, which file(s) to change, and
the constraints to respect (allowed/forbidden paths, don't weaken tests). Plain text only."""


def build_planner_user(task, context) -> str:
    parts = [
        f"# Task ({task.task_type.value}, language: {task.language})",
        task.issue_text.strip() or "(no issue text provided)",
    ]
    if task.allowed_paths:
        parts.append(f"Allowed paths: {task.allowed_paths}")
    if task.forbidden_paths:
        parts.append(f"Forbidden paths: {task.forbidden_paths}")
    parts.append("\nFile tree / symbol outline:")
    parts.append(context.tree)
    parts.append("\nWrite the plan now.")
    return "\n".join(parts)


DEBUGGER_SYSTEM = """\
You are the debugger inside ForgeLoop. A patch just failed the verifier. Read the tool output
and the rejected patch, then write a SHORT, concrete repair instruction: what is wrong and
exactly how to fix it. Plain text, terse. Do NOT output a patch."""


def build_debugger_user(task, attempt) -> str:
    parts = [
        f"# Failed attempt for {task.task_id} (language: {task.language})",
        f"Failure type: {attempt.failure_type}",
        f"Summary: {attempt.failure_summary}",
    ]
    # Never surface a hidden/held-out check to the debugger (it would leak into the repair note).
    fails = [c for c in attempt.checks if not c.passed and not getattr(c, "is_hidden", False)]
    if fails:
        c = fails[0]
        out = (c.stderr or c.stdout or "").strip()
        parts.append(f"\nVerifier output of `{c.command}`:\n{out[-2000:]}")
    if attempt.patch:
        parts.append(f"\nRejected patch:\n{attempt.patch[-2000:]}")
    parts.append("\nWrite the repair instruction now.")
    return "\n".join(parts)
