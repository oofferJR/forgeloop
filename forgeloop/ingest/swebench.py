"""SWE-bench instance -> `Task`.

SWE-bench instances describe a real GitHub bug-fix: a repo pinned at a `base_commit`,
a natural-language `problem_statement` (the issue), and two sets of test node ids:

  - FAIL_TO_PASS — tests that fail on the buggy base and must pass after the fix,
  - PASS_TO_PASS — tests already green that must stay green (regression guard).

We map that onto a forgeloop `Task`. The verifier `checks` are built from those node
ids with a best-effort pytest heuristic (clearly commented below). The sandbox defaults
to "docker" because these are untrusted, real third-party repos — running their test
suite locally is unsafe.

Offline-friendly: nothing here touches the network. `load_swebench_file` reads a JSON
array or a JSONL file of instances; everything else is pure dict -> Task mapping.
"""
from __future__ import annotations

import json
from pathlib import Path

from forgeloop.schemas.task import Task, TaskType, VerifierSpec


# Map common repo languages by a substring of the "repo" field. Best-effort only:
# SWE-bench is overwhelmingly Python, so python is the default.
_LANGUAGE_HINTS: list[tuple[str, str]] = [
    ("rust-lang", "rust"),
    ("/rust", "rust"),
    ("golang/", "go"),
    ("/go-", "go"),
]


def _infer_language(instance: dict) -> str:
    """Best-effort language inference from the repo slug. Defaults to python."""
    lang = instance.get("language")
    if isinstance(lang, str) and lang.strip():
        return lang.strip().lower()
    repo = str(instance.get("repo", "")).lower()
    for needle, language in _LANGUAGE_HINTS:
        if needle in repo:
            return language
    return "python"


def _as_node_list(value) -> list[str]:
    """SWE-bench test fields are usually a JSON list, but some dumps store them as a
    JSON-encoded string (e.g. '["a::b", "c::d"]'). Normalize both to list[str]."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        # try to decode a JSON-encoded list; fall back to whitespace split
        try:
            decoded = json.loads(s)
            if isinstance(decoded, list):
                return [str(v) for v in decoded]
        except (ValueError, TypeError):
            pass
        return s.split()
    return [str(value)]


def _quote(node_id: str) -> str:
    """Quote a pytest node id for a POSIX shell. Node ids can contain spaces (parametrized
    test names) and shell metacharacters, so single-quote and escape embedded quotes."""
    return "'" + node_id.replace("'", "'\\''") + "'"


def _build_pytest_checks(fail_to_pass: list[str], pass_to_pass: list[str]) -> list[str]:
    """Best-effort: turn FAIL_TO_PASS + PASS_TO_PASS node ids into pytest invocation(s).

    HEURISTIC (deliberately simple, not authoritative):
      * Every node id in both sets must end up green after the fix, so we run the union.
      * We emit a single `python -m pytest <ids...>` so it works without a global `pytest`
        on PATH, with `-rA` for a readable summary. Real SWE-bench harnesses run a
        repo-specific command (often `pytest`/`tox` with per-repo flags) inside the task
        image; tune the emitted YAML for production use.
    """
    node_ids: list[str] = []
    seen: set[str] = set()
    for nid in list(fail_to_pass) + list(pass_to_pass):
        if nid and nid not in seen:
            seen.add(nid)
            node_ids.append(nid)
    if not node_ids:
        # No directives -> fall back to running the whole suite. A check list must be
        # non-empty for the verifier to count a run as a real pass.
        return ["python -m pytest -rA"]
    quoted = " ".join(_quote(n) for n in node_ids)
    return [f"python -m pytest -rA {quoted}"]


def task_from_swebench_instance(instance: dict) -> Task:
    """Map one SWE-bench-shaped instance dict to a forgeloop `Task`.

    Recognized keys: instance_id, repo, base_commit, problem_statement,
    FAIL_TO_PASS, PASS_TO_PASS, and optional environment_setup_commit, version.
    """
    repo = str(instance.get("repo", "")).strip()
    if not repo:
        raise ValueError("SWE-bench instance is missing required 'repo' field")

    instance_id = str(instance.get("instance_id") or f"swebench-{repo.replace('/', '__')}")
    base_commit = str(instance.get("base_commit") or "HEAD").strip() or "HEAD"
    problem = str(instance.get("problem_statement") or "")

    fail_to_pass = _as_node_list(instance.get("FAIL_TO_PASS"))
    pass_to_pass = _as_node_list(instance.get("PASS_TO_PASS"))
    checks = _build_pytest_checks(fail_to_pass, pass_to_pass)

    language = _infer_language(instance)

    # `repo` is an owner/name slug -> a github https URL. If a full URL was provided,
    # honor it as-is.
    if repo.startswith("http://") or repo.startswith("https://") or repo.startswith("git@"):
        repo_url = repo
    else:
        repo_url = f"https://github.com/{repo}"

    # NOTE on sandbox: SWE-bench repos are untrusted real-world code whose test suites
    # we are about to execute. We default to the docker sandbox for isolation. The image
    # is left as a TODO for the caller — SWE-bench ships per-instance images, and a
    # generic image rarely has the repo's pinned deps installed. environment_setup_commit
    # / version are surfaced in the issue text so the operator can pick the right image.
    verifier = VerifierSpec(checks=checks)

    extra_notes = []
    if instance.get("environment_setup_commit"):
        extra_notes.append(f"environment_setup_commit: {instance['environment_setup_commit']}")
    if instance.get("version"):
        extra_notes.append(f"version: {instance['version']}")
    issue_text = problem
    if extra_notes:
        issue_text = (problem + "\n\n" + "\n".join(extra_notes)).strip()

    return Task(
        task_id=instance_id,
        repo_url=repo_url,
        base_commit=base_commit,
        language=language,
        task_type=TaskType.bug_fix,
        issue_text=issue_text,
        verifier=verifier,
        sandbox="docker",  # untrusted real repos -> isolate
    )


def load_swebench_file(path: str | Path) -> list[Task]:
    """Load a JSON (array) or JSONL file of SWE-bench instances -> list[Task].

    Accepts a JSON array, a single JSON object, or a JSONL file (one object per line).
    Malformed records are skipped; use `load_swebench_file_with_stats` to learn how many.
    """
    tasks, _skipped = load_swebench_file_with_stats(path)
    return tasks


def load_swebench_file_with_stats(path: str | Path) -> tuple[list[Task], int]:
    """Like `load_swebench_file`, but also return the count of skipped/invalid records so the
    caller (e.g. the CLI) can surface silent data loss instead of dropping records quietly."""
    text = Path(path).read_text(encoding="utf-8")
    instances, skipped = _parse_instances(text)
    return [task_from_swebench_instance(inst) for inst in instances], skipped


def _parse_instances(text: str) -> tuple[list[dict], int]:
    """Parse instances from a JSON array/object or JSONL. Returns (instances, skipped_count),
    where skipped_count is the number of malformed or non-object records dropped."""
    stripped = text.strip()
    if not stripped:
        return [], 0
    # First try whole-document JSON (array or single object).
    try:
        doc = json.loads(stripped)
    except ValueError:
        doc = None
    if isinstance(doc, list):
        kept = [d for d in doc if isinstance(d, dict)]
        return kept, len(doc) - len(kept)
    if isinstance(doc, dict):
        return [doc], 0

    # Fall back to JSONL: one JSON object per non-blank line. Skip malformed/non-object
    # lines instead of crashing the whole file, and COUNT them so the loss is visible.
    out: list[dict] = []
    skipped = 0
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        else:
            skipped += 1
    return out, skipped
