"""Per-check discriminativeness breakdown from the mutation kill matrix. **reward = reality.**

The mutation gate (:func:`forgeloop.verifiers.audit.mutation_kill_rate`) reports ONE aggregate
number — the fraction of mutants the checks collectively KILL. That number tells you the oracle is
discriminative *in aggregate*, but not *how the work is distributed across checks*. Two failure
modes hide inside a healthy aggregate kill rate:

* a **weak** check that kills NOTHING — it never turned red on any mutant. It contributes no
  discriminative power at all; it is dead weight a policy can only overfit to (a check that can
  only ever be satisfied, never a real constraint).
* a **redundant** check that is never the SOLE killer — every mutant it caught, some other check
  also caught. Dropping it would not lower the kill rate at all. It adds cost and false confidence
  without adding coverage.

This module turns the per-mutant, per-check kill matrix into that breakdown with PURE SET MATH.
For each check command we count, over the KILLED mutants only (a survived mutant killed nothing, so
it carries no discriminative signal for any check):

    total_kills   = # killed mutants this check FAILED on (it contributed to the kill),
    unique_kills  = # killed mutants this check was the ONLY one to fail on (its SOLE killer),
    redundant     = (unique_kills == 0)   # never the sole reason a mutant died,
    weak          = (total_kills == 0).   # never caught any mutant at all.

``discriminativeness`` is the fraction of checks that are NON-redundant (each is the unique killer
of at least one mutant) — a compact executed measure of how much of the oracle is actually pulling
weight. Everything here is derived from EXECUTED verdicts recorded upstream (the ``failing_checks``
set the audit attaches to each killed mutant); NOTHING in this file runs a model, opens a network
socket, or touches torch/numpy. It is a read-only, deterministic diagnostic over set membership.

Sibling of :mod:`forgeloop.verifiers.audit` and :mod:`forgeloop.verifiers.determinism`: ZERO models,
pure stdlib. It never certifies a pass or admits a weak oracle — it only NAMES which checks are
redundant or weak so a human (or an off-by-default gate) can act on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
@dataclass
class CheckDiscriminativeness:
    """Discriminativeness of one check command over the killed-mutant set.

    ``total_kills`` is how many killed mutants this check FAILED on (it was part of why they died).
    ``unique_kills`` is how many of those it was the ONLY failing check for — the mutants that would
    have SURVIVED without this check. ``redundant`` (unique_kills == 0) means some other check caught
    everything this one did; ``weak`` (total_kills == 0) means it caught nothing at all. A weak check
    is also, trivially, redundant.
    """

    command: str
    total_kills: int = 0
    unique_kills: int = 0

    @property
    def redundant(self) -> bool:
        return self.unique_kills == 0

    @property
    def weak(self) -> bool:
        return self.total_kills == 0

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "total_kills": self.total_kills,
            "unique_kills": self.unique_kills,
            "redundant": self.redundant,
            "weak": self.weak,
        }


@dataclass
class CheckStrengthReport:
    """Aggregate per-check discriminativeness verdict for one task's checks.

    ``checks`` maps each check command to its :class:`CheckDiscriminativeness`. ``discriminativeness``
    is the fraction of checks that are NON-redundant (unique killer of >=1 mutant); ``n_redundant`` /
    ``n_weak`` count the offending checks; ``redundant_checks`` / ``weak_checks`` name them (sorted
    for a stable, readable report). ``n_killed`` is the number of killed mutants the breakdown was
    computed over. With no killed mutants (or no checks) every fraction is 0.0 — no division by zero.
    """

    checks: dict[str, CheckDiscriminativeness] = field(default_factory=dict)
    n_checks: int = 0
    n_killed: int = 0
    n_redundant: int = 0
    n_weak: int = 0
    discriminativeness: float = 0.0
    redundant_checks: list[str] = field(default_factory=list)
    weak_checks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_checks": self.n_checks,
            "n_killed": self.n_killed,
            "n_redundant": self.n_redundant,
            "n_weak": self.n_weak,
            "discriminativeness": self.discriminativeness,
            "redundant_checks": list(self.redundant_checks),
            "weak_checks": list(self.weak_checks),
            "checks": {cmd: cd.to_dict() for cmd, cd in self.checks.items()},
        }


# --------------------------------------------------------------------------------------------
# Extracting the failing-check set from a mutant record
# --------------------------------------------------------------------------------------------
def _failing_checks_of(record) -> list[str]:
    """Best-effort extraction of the failing-check commands from one killed-mutant record.

    ``record`` may be a :class:`forgeloop.verifiers.audit.MutantResult` (whose ADDITIVE
    ``failing_checks`` field the integration populates), a plain mapping with a ``failing_checks``
    key, or any object exposing a ``failing_checks`` attribute. We deduplicate while preserving order
    (a command that fails twice in one mutant's check list still counts as one failing check for that
    mutant) and coerce every entry to ``str``. Anything without a recognizable failing-check set
    contributes an empty list — it simply adds nothing to any check's tally.
    """
    raw = None
    if isinstance(record, dict):
        raw = record.get("failing_checks")
    else:
        raw = getattr(record, "failing_checks", None)
    if not raw:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for cmd in raw:
        c = str(cmd)
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def _is_killed(record) -> bool:
    """Whether a mutant record represents a KILLED mutant.

    Records may not carry an explicit ``killed`` flag when the caller has already filtered to killed
    mutants (the common case — the CLI passes ``kill.mutants`` and every surviving mutant has an
    empty failing set anyway). We treat the mutant as killed when ``killed`` is truthy OR — absent an
    explicit flag — when it has at least one failing check. A survived mutant (no failing checks,
    killed False) is skipped; it killed nothing, so it carries no per-check signal.
    """
    if isinstance(record, dict):
        if "killed" in record:
            return bool(record["killed"])
    elif hasattr(record, "killed"):
        return bool(getattr(record, "killed"))
    return bool(_failing_checks_of(record))


# --------------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------------
def per_check_discriminativeness(mutant_records: Iterable) -> CheckStrengthReport:
    """Compute the per-check discriminativeness breakdown over a set of mutant records.

    ``mutant_records`` is any iterable of killed-mutant records, each exposing the set/list of check
    commands that FAILED on that mutant (the ``failing_checks`` the audit integration attaches to
    :class:`~forgeloop.verifiers.audit.MutantResult`). Survived mutants (or records with no failing
    checks and no truthy ``killed`` flag) carry no discriminative signal and are ignored.

    For each check command observed across the killed mutants we tally ``total_kills`` (killed
    mutants it failed on) and ``unique_kills`` (killed mutants it was the SOLE failing check for),
    from which ``redundant`` and ``weak`` follow. ``discriminativeness`` is the fraction of observed
    checks that are non-redundant. Deterministic pure set math; NO model, NO network, NO torch.

    Note this only ever sees checks that failed on at least one killed mutant — a check that never
    appears in any failing set is invisible here (it would be ``weak``, but the mutation gate did not
    surface it). To also flag checks that fired on NOTHING, pass their commands via
    :func:`per_check_discriminativeness_with_universe`.
    """
    return _compute(mutant_records, all_check_commands=None)


def per_check_discriminativeness_with_universe(
    mutant_records: Iterable, all_check_commands: Iterable[str]
) -> CheckStrengthReport:
    """Like :func:`per_check_discriminativeness` but seeded with the FULL set of check commands.

    ``all_check_commands`` is the task's complete non-setup check list (e.g. from ``run_verifier``).
    Any command in it that never appears in a killed mutant's failing set is recorded with
    ``total_kills == 0`` -> ``weak`` (and, trivially, ``redundant``). This is what lets the breakdown
    name a check that caught NOTHING, which the kill-matrix alone cannot show (a check that fires on
    nothing leaves no trace in any failing set). Still pure set math; no model.
    """
    return _compute(mutant_records, all_check_commands=list(all_check_commands or []))


def _compute(mutant_records: Iterable, all_check_commands) -> CheckStrengthReport:
    # First-seen order of check commands, for a stable and readable report. When a universe is
    # supplied its commands are seeded FIRST so weak (never-firing) checks still get a slot.
    order: list[str] = []
    seen: set[str] = set()

    def _register(cmd: str) -> None:
        if cmd not in seen:
            seen.add(cmd)
            order.append(cmd)

    if all_check_commands:
        for cmd in all_check_commands:
            _register(str(cmd))

    total_kills: dict[str, int] = {}
    unique_kills: dict[str, int] = {}
    n_killed = 0

    for record in mutant_records:
        if not _is_killed(record):
            continue
        failing = _failing_checks_of(record)
        # A killed mutant with an EMPTY failing set (e.g. it was killed via a path violation or a
        # mechanism that recorded no failing check command) still counts as a killed mutant, but it
        # attributes no kill to any specific check. Counting it in n_killed keeps the denominator
        # honest without inflating any check's tally.
        n_killed += 1
        for cmd in failing:
            _register(cmd)
            total_kills[cmd] = total_kills.get(cmd, 0) + 1
        if len(failing) == 1:
            sole = failing[0]
            unique_kills[sole] = unique_kills.get(sole, 0) + 1

    checks: dict[str, CheckDiscriminativeness] = {}
    for cmd in order:
        checks[cmd] = CheckDiscriminativeness(
            command=cmd,
            total_kills=total_kills.get(cmd, 0),
            unique_kills=unique_kills.get(cmd, 0),
        )

    redundant_checks = sorted(cmd for cmd, cd in checks.items() if cd.redundant)
    weak_checks = sorted(cmd for cmd, cd in checks.items() if cd.weak)
    n_checks = len(checks)
    n_redundant = len(redundant_checks)
    non_redundant = n_checks - n_redundant
    discriminativeness = non_redundant / n_checks if n_checks else 0.0

    return CheckStrengthReport(
        checks=checks,
        n_checks=n_checks,
        n_killed=n_killed,
        n_redundant=n_redundant,
        n_weak=len(weak_checks),
        discriminativeness=discriminativeness,
        redundant_checks=redundant_checks,
        weak_checks=weak_checks,
    )


# --------------------------------------------------------------------------------------------
# CLI helpers
# --------------------------------------------------------------------------------------------
def to_dict(report: CheckStrengthReport) -> dict:
    """Plain-dict view of a :class:`CheckStrengthReport` for embedding in the JSON report."""
    return report.to_dict()


def summarize(report: CheckStrengthReport) -> str:
    """A one-line human summary: discriminativeness plus counts of redundant / weak checks."""
    return (
        f"discriminativeness {report.discriminativeness:.2f} "
        f"({report.n_checks - report.n_redundant}/{report.n_checks} checks non-redundant); "
        f"{report.n_redundant} redundant, {report.n_weak} weak "
        f"over {report.n_killed} killed mutant(s)"
    )
