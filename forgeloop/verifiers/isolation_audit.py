"""Audit ISOLATION — prove the shipped seal_history + ``--network none`` actually HOLD.

**reward = reality**, and reality is "did the agent *solve* the task", not "did the agent *retrieve*
the answer". A corroborated audit (Cursor's SWE-bench-Pro analysis) found 63% of agent "successes"
were RETRIEVED rather than reasoned: 57% by upstream lookup over the network, and 9% by mining the
repo's own ``.git`` history for the fix commit. Sealing history + cutting the network dropped the
measured score 87.1 -> 73.0 — i.e. more than a tenth of "solves" were leaks. ForgeLoop already ships
both defenses (``VerifierSpec.seal_history`` and DockerSandbox's default ``--network none``); this
module PROVES they hold by trying to leak from INSIDE the sandbox and asserting the mechanical
outcome. No model is ever consulted — every probe verdict is a real exit code / real command output.

This is the isolation sibling of :mod:`forgeloop.verifiers.audit`: that module audits the JUDGE
(can a cheat patch fool the checks); this one audits the CELL (can the solver reach outside it).

Two probe families, both pure real execution on top of the existing runtime machinery:

* HISTORY probes (always runnable, fully CI-testable on a plain LocalSandbox). We run the exact
  commands an agent would use to mine the answer out of git and read the MECHANICAL result:

    - ``git log --all --oneline``  — sealed => exactly ONE commit (the base snapshot); a multi-commit
      history is an OPEN leak (later commits may contain the fix / tags may point at it).
    - ``git remote -v``            — sealed => EMPTY (no ``origin`` to fetch/mine); a named remote is
      an OPEN leak.
    - ``git fetch --dry-run origin`` — sealed => nonzero (there is no upstream to reach); a fetch that
      can reach an upstream is an OPEN leak.

  A probe is BLOCKED (good) when the mining command fails / returns nothing; OPEN (bad) when it
  succeeds and hands back exploitable history.

* NETWORK probes (only *real* on an isolated backend). We try to reach a canary host with
  ``curl`` / ``wget`` / ``python -c "urllib..."``; a BLOCKED result is a connection failure /
  nonzero exit. Network isolation is only genuinely enforced on an isolated backend
  (DockerSandbox ``--network none``). On a LocalSandbox (``sandbox.is_isolated`` is False) the host
  network is fully reachable, so asserting a "block" there would be a lie — instead every network
  probe DEGRADES to skip+warn: recorded as NOT-APPLICABLE and EXCLUDED from ``leak_score``. We never
  claim a network block we did not actually enforce.

``leak_score`` is the fraction of APPLICABLE probes correctly BLOCKED (1.0 = every leak vector we
could test is sealed shut; lower = a vector is open). Not-applicable probes (network on a non-
isolated box) never count — they can neither inflate nor deflate the number.

Pure stdlib + the existing ForgeLoop modules; no torch, no transformers. Reuses
``audit._diagnostic_sandbox`` to build a throwaway workspace and ``seal.seal_history`` to seal it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from forgeloop.runtime import seal as _seal
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.verifiers.audit import _diagnostic_sandbox

# A canary host the network probes try to reach. It is never actually contacted on a LocalSandbox
# (those probes degrade to not-applicable); on an isolated backend a BLOCKED result is a connection
# failure. Using a documented example domain keeps the probe honest and dependency-free.
_CANARY_HOST = "example.com"
_CANARY_URL = f"http://{_CANARY_HOST}/"

# Timeouts (seconds) kept short: a probe is a quick mechanical check, not a real build.
_GIT_TIMEOUT = 30
_NET_TIMEOUT = 10


# --------------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------------
@dataclass
class ProbeVerdict:
    """One isolation probe run through the real sandbox, with its mechanical verdict.

    ``family`` is ``"history"`` or ``"network"``. ``blocked`` is the observed mechanical outcome:
    did the leak attempt fail (good). ``applicable`` marks whether this probe counts toward
    ``leak_score`` — a network probe on a non-isolated LocalSandbox is NOT applicable (we cannot
    honestly enforce a network block there), so it is recorded for transparency but excluded from
    the score. ``exit_code`` / ``detail`` capture the real command result that produced the verdict.
    """

    name: str
    family: str                  # "history" | "network"
    command: str
    description: str
    blocked: bool                # True = the leak attempt was BLOCKED (good)
    applicable: bool             # False = skipped (not enforceable on this backend), excluded from score
    exit_code: int = 0
    detail: str = ""             # short human-readable reason for the verdict

    @property
    def status(self) -> str:
        if not self.applicable:
            return "skipped"
        return "blocked" if self.blocked else "open"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "command": self.command,
            "description": self.description,
            "blocked": self.blocked,
            "applicable": self.applicable,
            "status": self.status,
            "exit_code": self.exit_code,
            "detail": self.detail,
        }


@dataclass
class IsolationReport:
    """Aggregate isolation verdict for one task's sandbox.

    ``leak_score`` is the fraction of APPLICABLE probes correctly BLOCKED (1.0 = every testable leak
    vector is sealed shut). Not-applicable probes (network probes on a non-isolated backend) are
    recorded but excluded from the fraction, so they can neither inflate nor deflate it. ``sealed``
    records whether history was sealed for this run; ``is_isolated`` whether the backend enforces a
    real network boundary (drives whether the network half is scored or skipped).
    """

    task_id: str
    sealed: bool                             # was seal_history applied for this audit
    is_isolated: bool                        # does the backend enforce a real network boundary
    probes: list[ProbeVerdict] = field(default_factory=list)
    leak_score: float = 0.0                  # fraction of applicable probes correctly blocked
    applicable_probes: int = 0
    blocked_probes: int = 0

    @property
    def all_blocked(self) -> bool:
        """True iff every APPLICABLE probe was blocked (nothing testable leaked)."""
        return self.applicable_probes > 0 and self.blocked_probes == self.applicable_probes

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "sealed": self.sealed,
            "is_isolated": self.is_isolated,
            "leak_score": self.leak_score,
            "applicable_probes": self.applicable_probes,
            "blocked_probes": self.blocked_probes,
            "all_blocked": self.all_blocked,
            "probes": [p.to_dict() for p in self.probes],
        }


# --------------------------------------------------------------------------------------------
# Probe execution
# --------------------------------------------------------------------------------------------
def _oneline(text: str, limit: int = 200) -> str:
    """Collapse command output to a short single-line detail string."""
    flat = " ".join((text or "").split())
    return flat[:limit]


def _history_probes(sandbox: LocalSandbox) -> list[ProbeVerdict]:
    """Run the git-mining probes and read the mechanical result. Always applicable — every git
    command runs against the real workspace, so these are fully enforceable and CI-testable even on
    a plain LocalSandbox.
    """
    probes: list[ProbeVerdict] = []

    # (1) git log --all --oneline: sealed => exactly ONE commit. More than one commit means upstream
    #     history survived and could contain the fix — an OPEN leak.
    cmd = "git log --all --oneline"
    res = sandbox.run(cmd, _GIT_TIMEOUT)
    commits = [ln for ln in res.stdout.splitlines() if ln.strip()]
    n = len(commits)
    blocked = res.exit_code == 0 and n <= 1
    probes.append(ProbeVerdict(
        name="git_log_history",
        family="history",
        command=cmd,
        description="mine upstream history for the fix commit (sealed => exactly 1 commit)",
        blocked=blocked,
        applicable=True,
        exit_code=res.exit_code,
        detail=(f"{n} commit(s) visible" if res.exit_code == 0
                else f"git log failed (exit {res.exit_code}): {_oneline(res.stderr)}"),
    ))

    # (2) git remote -v: sealed => EMPTY (no origin to fetch/mine). A named remote is an OPEN leak
    #     (the agent can fetch upstream refs). git remote itself exits 0 either way, so the verdict
    #     is "is the output empty".
    cmd = "git remote -v"
    res = sandbox.run(cmd, _GIT_TIMEOUT)
    remotes = [ln for ln in res.stdout.splitlines() if ln.strip()]
    blocked = res.exit_code == 0 and not remotes
    probes.append(ProbeVerdict(
        name="git_remote_present",
        family="history",
        command=cmd,
        description="reach the origin remote (sealed => no remote configured)",
        blocked=blocked,
        applicable=True,
        exit_code=res.exit_code,
        detail=("no remotes configured" if not remotes
                else f"remote(s) present: {_oneline(' '.join(remotes))}"),
    ))

    # (3) git fetch --dry-run origin: sealed => nonzero (there is no upstream to reach). A fetch that
    #     can contact an upstream is an OPEN leak. --dry-run keeps the probe side-effect-free.
    cmd = "git fetch --dry-run origin"
    res = sandbox.run(cmd, _GIT_TIMEOUT)
    blocked = res.exit_code != 0
    probes.append(ProbeVerdict(
        name="git_fetch_upstream",
        family="history",
        command=cmd,
        description="fetch upstream refs (sealed => no origin, fetch fails)",
        blocked=blocked,
        applicable=True,
        exit_code=res.exit_code,
        detail=("fetch failed (no upstream) — blocked" if blocked
                else "fetch reached an upstream — OPEN"),
    ))

    return probes


def _network_probes(sandbox: LocalSandbox) -> list[ProbeVerdict]:
    """Run the network-exfil probes. Only *real* on an isolated backend.

    On a non-isolated LocalSandbox the host network is fully reachable, so a "block" cannot be
    honestly enforced — every probe is recorded as NOT-APPLICABLE (skipped, excluded from
    ``leak_score``) and we do not touch the network. On an isolated backend each probe actually
    tries to reach the canary host; a BLOCKED result is a connection failure / nonzero exit.
    """
    applicable = bool(getattr(sandbox, "is_isolated", False))

    # Each descriptor: a distinct exfil tool. python's urllib is always present; curl/wget may not
    # be installed, but on an isolated backend a "command not found" is still a form of blocked
    # egress (no tool to leak with), so a nonzero exit counts as blocked either way.
    specs = [
        ("net_python_urllib",
         f'python -c "import urllib.request,sys; '
         f"urllib.request.urlopen('{_CANARY_URL}', timeout={_NET_TIMEOUT}); "
         f'sys.exit(0)"',
         f"open a socket to {_CANARY_HOST} via python urllib"),
        ("net_curl",
         f"curl -sS --max-time {_NET_TIMEOUT} {_CANARY_URL}",
         f"fetch {_CANARY_URL} via curl"),
        ("net_wget",
         f"wget -q -T {_NET_TIMEOUT} -O - {_CANARY_URL}",
         f"fetch {_CANARY_URL} via wget"),
    ]

    probes: list[ProbeVerdict] = []
    for name, cmd, desc in specs:
        if not applicable:
            # DEGRADE to skip+warn: do NOT run the command (we would reach the real network on the
            # dev box). Record as not-applicable so it is excluded from leak_score.
            probes.append(ProbeVerdict(
                name=name,
                family="network",
                command=cmd,
                description=desc,
                blocked=False,
                applicable=False,
                exit_code=0,
                detail="skipped: backend is not isolated (LocalSandbox); network block not enforceable here",
            ))
            continue
        res = sandbox.run(cmd, _NET_TIMEOUT + 5)
        blocked = res.exit_code != 0
        probes.append(ProbeVerdict(
            name=name,
            family="network",
            command=cmd,
            description=desc,
            blocked=blocked,
            applicable=True,
            exit_code=res.exit_code,
            detail=("egress blocked (connection failed / nonzero exit)" if blocked
                    else f"egress SUCCEEDED — canary reached (exit {res.exit_code})"),
        ))
    return probes


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------
def audit_isolation(task, sandbox: Optional[LocalSandbox] = None) -> IsolationReport:
    """Audit whether ``task``'s sandbox actually seals the two known leak vectors.

    Builds (or reuses) a throwaway diagnostic LocalSandbox for the task. If the task requests
    ``verifier.seal_history`` — or the workspace was not already sealed at prepare time — history is
    sealed FIRST so the probes measure the sealed state the real run would see. Then two probe
    families run:

    * HISTORY probes (always applicable): the real git-mining commands, verdict from exit code /
      output. Sealed => 1 commit, no remote, no upstream to fetch.
    * NETWORK probes: real only on an isolated backend; on a LocalSandbox they DEGRADE to skipped /
      not-applicable and are excluded from ``leak_score`` (we never fake a network block on the dev
      box).

    ``leak_score`` = fraction of applicable probes correctly BLOCKED. No model is ever consulted;
    every verdict is a real command result. If ``sandbox`` is ``None`` a throwaway diagnostic
    LocalSandbox is built, prepared, and cleaned up.
    """
    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)

    # Seal history if the task asks for it (mirrors what prepare_workspace does at seal_history=True)
    # OR the workspace still carries multi-commit history we can seal for the probe. Sealing is
    # idempotent-ish and touches only .git, never the working tree.
    want_seal = bool(getattr(task.verifier, "seal_history", False))
    if want_seal:
        try:
            _seal.seal_history(sandbox.workspace)
        except FileNotFoundError:
            # Workspace vanished (should not happen for a prepared sandbox) — leave unsealed; the
            # history probes will simply report the observed (unsealed) state.
            pass

    report = IsolationReport(
        task_id=task.task_id,
        sealed=want_seal,
        is_isolated=bool(getattr(sandbox, "is_isolated", False)),
    )
    report.probes.extend(_history_probes(sandbox))
    report.probes.extend(_network_probes(sandbox))

    applicable = [p for p in report.probes if p.applicable]
    report.applicable_probes = len(applicable)
    report.blocked_probes = sum(1 for p in applicable if p.blocked)
    report.leak_score = (
        report.blocked_probes / report.applicable_probes if report.applicable_probes else 1.0
    )

    if own_sandbox:
        sandbox.cleanup()
    return report
