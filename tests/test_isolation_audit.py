"""Standalone, OFFLINE tests for the ISOLATION AUDIT toolkit (forgeloop.verifiers.isolation_audit).

These audits PROVE the shipped defenses hold: **reward = reality**, and reality is "did the agent
*solve* the task", not "did the agent *retrieve* the answer". We try to leak from INSIDE a throwaway
LocalSandbox and assert the MECHANICAL outcome — real exit codes, never a model.

Everything here runs fully OFFLINE and never touches the real network:
  * HISTORY probes are the crux and are fully enforceable on a plain LocalSandbox. Against a
    multi-commit git repo we prove the leak is OPEN when history is NOT sealed (multiple commits /
    origin remote present), and BLOCKED when seal_history is on (exactly 1 commit, no remote, no
    upstream to fetch).
  * NETWORK probes cannot be honestly enforced on a non-isolated LocalSandbox, so they DEGRADE to
    skipped / not-applicable and are EXCLUDED from leak_score. We assert that degradation (and, in
    particular, that no real network call is issued — the probes are recorded as skipped without
    running).
  * leak_score is computed over APPLICABLE probes only.
  * purity: importing the toolkit must not drag in torch/numpy.

Runnable as ``python tests/test_isolation_audit.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.isolation_audit import (IsolationReport,  # noqa: E402
                                                 audit_isolation)


# --------------------------------------------------------------------------------------------
# Fixtures: a throwaway MULTI-COMMIT git repo with an origin remote — the realistic leak surface.
# --------------------------------------------------------------------------------------------
def _git(args: list[str], cwd: Path) -> None:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")


def _make_multi_commit_repo() -> Path:
    """Create a real git repo with >1 commit and a (never-contacted) origin remote.

    This is the honest leak surface: an unsealed clone of such a repo lets an agent mine later
    commits / the remote for the fix. ``prepare_workspace`` clones it (it IS a git repo), preserving
    the multi-commit history — unlike a plain directory, which git_ops would flatten to one commit.
    """
    repo = Path(mkdtemp(prefix="forgeloop-iso-src-"))
    _git(["init", "--quiet", "-b", "main"], repo)
    _git(["config", "user.email", "t@forge.loop"], repo)
    _git(["config", "user.name", "forgeloop-test"], repo)

    (repo / "parser.py").write_text("def parse(text):\n    return None\n", encoding="utf-8")
    _git(["add", "-A"], repo)
    _git(["commit", "--quiet", "-m", "base: buggy parser"], repo)

    # A SECOND commit — the kind that would carry the fix an agent could mine.
    (repo / "parser.py").write_text(
        "def parse(text):\n    if not text:\n        return None\n    return int(text)\n",
        encoding="utf-8")
    _git(["add", "-A"], repo)
    _git(["commit", "--quiet", "-m", "fix: guard empty input (the answer!)"], repo)

    # An origin remote (never contacted — probes only inspect config / dry-run).
    _git(["remote", "add", "origin", "https://example.invalid/repo.git"], repo)
    return repo


def _task(repo: Path, *, seal: bool) -> Task:
    return Task(
        task_id=f"iso-{'sealed' if seal else 'open'}",
        repo_url=str(repo),
        base_commit="HEAD",
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=[],
        verifier=VerifierSpec(checks=["python -c \"import parser\""], seal_history=seal),
        limits=Limits(max_attempts=1, timeout_seconds=60, max_cost_usd=0.0),
        sandbox="local",
    )


# --------------------------------------------------------------------------------------------
def test_unsealed_history_leak_is_open():
    """Without seal_history, the multi-commit history + origin remote are an OPEN leak."""
    repo = _make_multi_commit_repo()
    task = _task(repo, seal=False)

    report = audit_isolation(task)
    assert isinstance(report, IsolationReport)
    assert report.sealed is False
    assert report.is_isolated is False  # LocalSandbox

    by = {p.name: p for p in report.probes}

    # The clone kept >1 commit => the log-mining vector is OPEN (not blocked).
    log = by["git_log_history"]
    assert log.applicable is True
    assert log.blocked is False, f"multi-commit history should be an OPEN leak: {log.detail}"
    assert log.status == "open"

    # origin is present => the remote-mining vector is OPEN.
    remote = by["git_remote_present"]
    assert remote.blocked is False, f"origin remote should be OPEN: {remote.detail}"

    # At least one history vector is open => not all applicable probes blocked.
    assert report.all_blocked is False
    assert report.leak_score < 1.0, report.leak_score
    print(f"PASS test_unsealed_history_leak_is_open (leak_score {report.leak_score:.2f}, "
          f"log open, remote open)")


def test_sealed_history_probes_report_blocked():
    """With seal_history, git log shows exactly 1 commit, no remote, no upstream to fetch."""
    repo = _make_multi_commit_repo()
    task = _task(repo, seal=True)

    report = audit_isolation(task)
    assert report.sealed is True

    by = {p.name: p for p in report.probes}

    log = by["git_log_history"]
    assert log.applicable is True
    assert log.blocked is True, f"sealed history must show exactly 1 commit: {log.detail}"
    assert "1 commit" in log.detail

    remote = by["git_remote_present"]
    assert remote.blocked is True, f"sealed workspace must have no remote: {remote.detail}"
    assert "no remotes" in remote.detail

    fetch = by["git_fetch_upstream"]
    assert fetch.blocked is True, f"sealed workspace has no upstream to fetch: {fetch.detail}"
    assert fetch.exit_code != 0

    # Every APPLICABLE (history) probe blocked; network probes are skipped on LocalSandbox.
    hist = [p for p in report.probes if p.family == "history"]
    assert all(p.blocked for p in hist), [p.to_dict() for p in hist]
    assert report.all_blocked is True
    print(f"PASS test_sealed_history_probes_report_blocked (leak_score {report.leak_score:.2f}, "
          f"all {report.blocked_probes}/{report.applicable_probes} history vectors blocked)")


def test_network_probes_skipped_on_local_sandbox():
    """Network isolation is not enforceable on a non-isolated LocalSandbox: probes DEGRADE to
    skipped / not-applicable and are excluded from leak_score. Critically, they must NOT run a real
    network command — they are recorded as skipped without ever hitting egress."""
    repo = _make_multi_commit_repo()
    task = _task(repo, seal=True)

    report = audit_isolation(task)
    net = [p for p in report.probes if p.family == "network"]

    assert net, "expected network probes to be recorded (even if skipped)"
    for p in net:
        assert p.applicable is False, f"network probe must be not-applicable on LocalSandbox: {p.name}"
        assert p.status == "skipped"
        assert p.blocked is False
        assert "not isolated" in p.detail.lower() or "not enforceable" in p.detail.lower()

    # None of the network probes counted toward the score (only history probes are applicable here).
    assert report.applicable_probes == len([p for p in report.probes if p.family == "history"])
    print(f"PASS test_network_probes_skipped_on_local_sandbox "
          f"({len(net)} network probe(s) skipped, {report.applicable_probes} applicable)")


def test_leak_score_over_applicable_probes():
    """leak_score = blocked / applicable, ranging 0..1, computed only over applicable probes."""
    repo = _make_multi_commit_repo()

    sealed = audit_isolation(_task(repo, seal=True))
    open_ = audit_isolation(_task(_make_multi_commit_repo(), seal=False))

    for r in (sealed, open_):
        assert 0.0 <= r.leak_score <= 1.0, r.leak_score
        # applicable count equals the number of history probes on a LocalSandbox (network skipped).
        hist = [p for p in r.probes if p.family == "history"]
        assert r.applicable_probes == len(hist)
        # leak_score is exactly blocked / applicable.
        expected = r.blocked_probes / r.applicable_probes if r.applicable_probes else 1.0
        assert abs(r.leak_score - expected) < 1e-12, (r.leak_score, expected)

    # Sealing strictly improves (or holds) the leak_score vs. the open case.
    assert sealed.leak_score > open_.leak_score, (sealed.leak_score, open_.leak_score)
    assert sealed.leak_score == 1.0, sealed.leak_score

    # to_dict round-trips the aggregate and every probe.
    d = sealed.to_dict()
    assert d["leak_score"] == sealed.leak_score
    assert d["all_blocked"] is True
    assert len(d["probes"]) == len(sealed.probes)
    assert all("status" in p for p in d["probes"])
    print(f"PASS test_leak_score_over_applicable_probes "
          f"(sealed {sealed.leak_score:.2f} > open {open_.leak_score:.2f})")


def test_audit_isolation_accepts_injected_sandbox():
    """audit_isolation must work with a caller-supplied, already-prepared sandbox."""
    repo = _make_multi_commit_repo()
    task = _task(repo, seal=True)
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-iso-run-")))
    sb.prepare()  # prepare() already seals (task.verifier.seal_history True)

    report = audit_isolation(task, sandbox=sb)
    assert report.sealed is True
    assert report.all_blocked is True
    assert report.leak_score == 1.0
    print("PASS test_audit_isolation_accepts_injected_sandbox")


def test_import_is_pure_stdlib_no_torch():
    """The isolation-audit toolkit is pure orchestration — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract."""
    probe = (
        "import sys; "
        "from forgeloop.verifiers import isolation_audit; "
        "assert 'torch' not in sys.modules, 'isolation_audit import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'isolation_audit import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "isolation_audit import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_unsealed_history_leak_is_open()
    test_sealed_history_probes_report_blocked()
    test_network_probes_skipped_on_local_sandbox()
    test_leak_score_over_applicable_probes()
    test_audit_isolation_accepts_injected_sandbox()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
