"""GitHub issue -> `Task`.

Fetches an issue (title + body) and the repo's default-branch HEAD, then builds a Task.
Two transports, tried in order, neither a hard dependency:

  1. the `gh` CLI if it is on PATH (`gh issue view`, `gh api`);
  2. the GitHub REST API over stdlib `urllib` (honors GITHUB_TOKEN if set).

If neither is available (no `gh`, no network), a clear RuntimeError is raised. Nothing
here imports `requests` or the `gh` SDK at module top level — `gh` is probed via
`shutil.which`, the REST path uses only the standard library.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Optional

from forgeloop.schemas.task import Task, TaskType, VerifierSpec


_API_ROOT = "https://api.github.com"


def _have_gh() -> bool:
    return shutil.which("gh") is not None


def _transport_hint(use_gh: bool) -> str:
    """Hint appended to fetch errors when no transport was available."""
    if not use_gh:
        return (" (the `gh` CLI was not found on PATH; "
                "install gh or ensure network access for the REST fallback)")
    return ""


def _parse_json(raw: str, source: str) -> dict:
    """json.loads with a clear error if the endpoint returns a non-JSON body."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{source} returned a non-JSON response: {exc}") from exc


def _gh_json(args: list[str]) -> dict:
    """Run `gh <args>` and parse stdout as JSON. Raises on non-zero exit."""
    proc = subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`gh {' '.join(args)}` failed: {proc.stderr.strip()}")
    return _parse_json(proc.stdout, f"`gh {' '.join(args)}`")


def _gh_issue(repo: str, issue_number: int) -> tuple[str, str]:
    data = _gh_json(["issue", "view", str(issue_number), "--repo", repo,
                     "--json", "title,body"])
    return str(data.get("title") or ""), str(data.get("body") or "")


def _gh_default_branch_head(repo: str) -> str:
    """Resolve the default branch then its HEAD sha, both via `gh api`."""
    repo_info = _gh_json(["api", f"repos/{repo}"])
    branch = str(repo_info.get("default_branch") or "main")
    ref = _gh_json(["api", f"repos/{repo}/commits/{branch}"])
    sha = ref.get("sha")
    if not sha:
        raise RuntimeError(f"could not resolve HEAD sha for {repo}@{branch}")
    return str(sha)


def _rest_get(url: str) -> dict:
    """GET a GitHub REST endpoint with stdlib urllib. Honors GITHUB_TOKEN."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "forgeloop-ingest")
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (https only)
            return _parse_json(resp.read().decode("utf-8"), f"GitHub API {url}")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace") if hasattr(e, "read") else ""
        raise RuntimeError(
            f"GitHub API {e.code} for {url}: {body[:200]}"
            + ("  (set GITHUB_TOKEN to raise rate limits / access private repos)"
               if e.code in (401, 403, 404) else "")
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"network error reaching GitHub API ({url}): {e.reason}") from e


def _rest_issue(repo: str, issue_number: int) -> tuple[str, str]:
    data = _rest_get(f"{_API_ROOT}/repos/{repo}/issues/{issue_number}")
    return str(data.get("title") or ""), str(data.get("body") or "")


def _rest_default_branch_head(repo: str) -> str:
    info = _rest_get(f"{_API_ROOT}/repos/{repo}")
    branch = str(info.get("default_branch") or "main")
    ref = _rest_get(f"{_API_ROOT}/repos/{repo}/commits/{branch}")
    sha = ref.get("sha")
    if not sha:
        raise RuntimeError(f"could not resolve HEAD sha for {repo}@{branch}")
    return str(sha)


def task_from_github_issue(
    repo: str,
    issue_number: int,
    language: Optional[str] = None,
    checks: Optional[list[str]] = None,
) -> Task:
    """Build a `Task` from a live GitHub issue.

    Args:
      repo: "owner/name".
      issue_number: the issue number.
      language: source language (default: python).
      checks: verifier check commands. Issues carry no test directives, so if omitted
              the caller MUST fill these in later — we emit a single placeholder check
              that fails loudly so an unconfigured task can't masquerade as passing.

    Raises RuntimeError if neither `gh` nor network access is available.
    """
    if "/" not in repo:
        raise ValueError(f"repo must be 'owner/name', got {repo!r}")

    use_gh = _have_gh()
    last_err: Optional[Exception] = None

    title = body = None
    base_commit = None
    if use_gh:
        # Two independent gh calls — keep partial success. If only one fails we fall back
        # to REST for just that piece rather than re-fetching what gh already gave us.
        try:
            title, body = _gh_issue(repo, issue_number)
        except Exception as e:  # noqa: BLE001 — fall back to REST for the issue
            last_err = e
            title = body = None
        try:
            base_commit = _gh_default_branch_head(repo)
        except Exception as e:  # noqa: BLE001 — fall back to REST for the base commit
            last_err = e
            base_commit = None

    if title is None:
        try:
            title, body = _rest_issue(repo, issue_number)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"could not fetch issue {repo}#{issue_number} via gh or REST: {e}"
                + _transport_hint(use_gh)
                + (f"  [gh error: {last_err}]" if last_err else "")
            ) from e

    if base_commit is None:
        try:
            base_commit = _rest_default_branch_head(repo)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"could not resolve base commit for {repo} via gh or REST: {e}"
                + _transport_hint(use_gh)
                + (f"  [gh error: {last_err}]" if last_err else "")
            ) from e

    issue_text = (title or "").strip()
    if body:
        issue_text = (issue_text + "\n\n" + body).strip()

    if checks:
        verifier = VerifierSpec(checks=list(checks))
    else:
        # No directives on the issue -> emit a placeholder check that fails loudly so the
        # task cannot accidentally count as a pass before the operator wires real checks.
        verifier = VerifierSpec(checks=[
            "python -c \"import sys; sys.exit('TODO: define verifier checks for this issue')\"",
        ])

    return Task(
        task_id=f"gh-{repo.replace('/', '__')}-{issue_number}",
        repo_url=f"https://github.com/{repo}",
        base_commit=base_commit,
        language=(language or "python").lower(),
        task_type=TaskType.bug_fix,
        issue_text=issue_text,
        verifier=verifier,
        sandbox="docker",  # untrusted real repo -> isolate by default
    )
