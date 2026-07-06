"""Difficulty-controlled / learnable-frontier task generation (PROPEL 2606.18284; RepoForge/SPICE).

**reward = reality, and so is difficulty.** A generated bug-fix task is only useful for RL if it is
*appropriately hard* for the target solver — too easy and every GRPO group is all-pass (no gradient),
too hard and every group is all-fail (no gradient). This module scores each generated task's
DIFFICULTY so a caller can TARGET a difficulty band or weight generation toward the learnable frontier,
reusing the Batch-3 curriculum's frontier banding (``4*rho*(1-rho)``) so ranking stays consistent.

No model estimates difficulty. Difficulty is read from EXECUTED properties of the verified task:

  * ``estimate_difficulty`` — a cheap, deterministic PRIOR from real, grounded signals (how far the
    injected fault got through the real toolchain, how many sites/files it touches, which mutation
    family it is). It calls no model and executes nothing; it is derived entirely from properties the
    generator already measured (``mutation_name``, ``failure_type`` from ``classify_failure``, and the
    site/file counts of the applied mutation).

  * ``probe_difficulty`` — the OPTIONAL, honest REFINEMENT: actually run a cheap solver ``k`` times
    through the REAL loop over the emitted task and return ``1 - pass_rate`` (the empirical miss-rate).
    This is the only place execution happens, and it consults no model — the pass/fail of each attempt
    is the real verifier's verdict. ``solver=None`` -> returns ``None`` (no probe). Fully offline via
    a scripted mock solver (the same ``mock:`` block the generator emits).

  * ``frontier_target`` / ``frontier_weight`` — banding + the informativeness weight, the latter a
    thin passthrough to :func:`forgeloop.training.curriculum.frontier_weight` so a difficulty estimate
    treated as an expected pass-rate ranks IDENTICALLY to a measured bench pass-rate under Batch-3.

The PRIOR heuristic (documented per term, all grounded — NOT an over-claimed paper number):

  * FAILURE-STAGE term (dominant): a fault the real toolchain caught EARLY (a parse/syntax break) is
    trivial to localize — the traceback points at the exact line. A fault that got FURTHER (compiled,
    ran, and only tripped a behavioral test assertion) is SUBTLER: the code looks fine and only the
    *behavior* is wrong, so a solver has to reason about semantics. We reuse the EXACT executed failure
    categories + their ordinal ranks from :data:`forgeloop.training.reward_dense.FAILURE_TIER` (the same
    ``classify_failure`` labels), so "further through the toolchain" == "harder to find" is consistent
    with the dense-reward tiering. (This is the mirror of EGCA's partial-credit tiering: a failure that
    earns MORE partial credit for the *solver who caused it* is one a *fixer* finds HARDER.)

  * SITE/FILE-COUNT term: a single-site mutation on one file is the easiest shape to find and revert; a
    multi-site fault (Batch-3 ``combine_mutations``) or one spanning multiple files is strictly harder
    to fully localize. More sites -> harder; more files -> harder. Monotone, saturating (diminishing).

  * MUTATION-FAMILY term: some operator families produce SUBTLER regressions than others at the same
    failure stage. Removing a guard clause or an off-by-one leaves code that reads as plausible; a
    whole-function gut or a deleted def is comparatively blatant. A small per-family nudge (never
    dominant) captures this, drawn from the real operator names in ``mutations`` / ``ast_mutations``.

The three terms are combined by a fixed convex blend into [0, 1]. Deterministic: identical inputs
always yield an identical float.

PURE stdlib. Imports only :mod:`math` + (lazily, only inside :func:`probe_difficulty`) the loop.
``estimate_difficulty`` / ``frontier_target`` / ``frontier_weight`` import NOTHING heavy — no torch,
no numpy, no execution — so they are safe to call in the generator's hot emit loop.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

# ---------------------------------------------------------------------------------------------------
# FAILURE-STAGE ranks. We reuse the EXACT ordinal tiers from reward_dense.FAILURE_TIER so "got further
# through the real toolchain" is scored the same way whether we are giving a solver partial credit
# (reward_dense) or estimating how hard the fault is to FIND (here). Inlined as a literal (rather than
# imported) to keep this module import-light and dependency-free: reward_dense is itself pure stdlib,
# but copying the mapping keeps difficulty callable with zero cross-module import cost and lets the two
# evolve independently. The values MUST stay in sync with reward_dense.FAILURE_TIER; a test asserts it.
#
# rank 0 = caught earliest (parse/compile — trivial to localize) ... rank 3 = got furthest (ran, only a
# behavioral assertion failed — subtlest to find). Higher rank -> HARDER.
_FAILURE_STAGE_RANK: dict[str, int] = {
    # --- rank 0: never got off the ground (parse / compile / import) -> easiest to find ---
    "parse": 0,
    "syntax_error": 0,
    "compile": 0,
    "rust_compile_error": 0,
    "build_error": 0,
    "import_error": 0,
    # --- rank 1: built/loaded but violated a constraint (types, borrow, lint, lifetimes) ---
    "type_error": 1,
    "type_check_error": 1,
    "name_error": 1,
    "value_error": 1,
    "rust_borrow_checker": 1,
    "rust_lifetime": 1,
    "lint": 1,
    "lint_error": 1,
    "constraint": 1,
    # --- rank 2: it RAN but crashed (panic / timeout) — subtler than a constraint violation ---
    "runtime_panic": 2,
    "timeout": 2,
    # --- rank 3: it ran and only a behavioral check/assertion failed -> subtlest to find ---
    "test": 3,
    "test_failure": 3,
    "logic": 3,
    "assertion": 3,
}

# Number of distinct failure-stage ranks (0..MAX). Normalizes the stage term into [0, 1].
_STAGE_MAX = 3

# Per-family subtlety nudge in [0, 1]: how plausible-looking (== hard to spot) a family's regression
# is at a fixed failure stage. These are the REAL operator names from forgeloop.generators.mutations
# (token/regex families) and forgeloop.generators.ast_mutations (AST families). Unlisted operators
# default to _FAMILY_DEFAULT (a neutral mid value) so a new operator never crashes the estimate.
#
# Higher == subtler (a solver reading the diff would more easily believe the mutated code is correct):
#   * guard removal / off-by-one / boundary flips leave code that reads as plausible          -> high
#   * boolean / comparison flips are a plausible-looking one-token slip                        -> mid-high
#   * whole-function gut / deleted def or class / deleted statement are comparatively blatant  -> low
_FAMILY_SUBTLETY: dict[str, float] = {
    # token/regex operators (mutations.py)
    "remove_guard": 0.90,       # a dropped guard clause reads as if it were never needed
    "off_by_one": 0.85,         # a ±1 on a literal is the archetypal subtle bug
    "flip_comparison": 0.70,    # < vs <= is a classic plausible slip
    "negate_condition": 0.65,
    "flip_boolean": 0.60,       # and/or swap
    "replace_return": 0.45,     # a changed return value is visible but not glaring
    # AST operators (ast_mutations.py)
    "negate_compare": 0.70,     # AST twin of flip_comparison
    "swap_binop": 0.65,         # +/- swap on an arithmetic op
    "delete_statement": 0.40,   # a missing statement is noticeable in review
    "gut_function_body": 0.20,  # `return None` body is blatantly wrong
    "remove_function": 0.15,    # a whole missing def is obvious
    "remove_class": 0.15,       # a whole missing class is obvious
    # patch-combination meta-op: inherently multi-site (site count carries most of its weight); give
    # the family term a mid value so the combined-fault difficulty is driven by n_sites, not a guess.
    "combine_mutations": 0.55,
}
_FAMILY_DEFAULT = 0.50

# Convex blend weights for the three grounded terms. Failure STAGE dominates (it is the strongest
# grounded signal of how hard a fault is to localize — it is measured by the real toolchain), the
# site/file spread is a solid secondary, and the family nudge is a small tie-breaker. They sum to 1.0
# so the output is a clean convex combination in [0, 1].
_W_STAGE = 0.55
_W_SPREAD = 0.30
_W_FAMILY = 0.15
assert abs((_W_STAGE + _W_SPREAD + _W_FAMILY) - 1.0) < 1e-9  # keep the blend convex

# Absolute tolerance for the frontier_target band endpoints. Big enough to absorb IEEE-754 rounding of
# the endpoint arithmetic (~1e-16) so a task landing EXACTLY on ``target +/- band`` is reliably kept;
# far smaller than any meaningful difficulty granularity, so a ``band=0`` exact-equality test still
# distinguishes 0.5 from 0.5001. (Difficulty is a blend of coarse grounded terms — its real precision
# is ~1e-2 — so 1e-9 never widens the band in any observable way.)
_BAND_EPS = 1e-9


def _clamp01(x: float) -> float:
    """Clamp to [0, 1]."""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _stage_term(failure_type: Optional[str]) -> float:
    """Failure-stage difficulty in [0, 1]: how far the fault got through the real toolchain.

    A fault caught at parse/compile (rank 0) is trivial to localize -> 0.0. One that ran and only
    tripped a test assertion (rank 3) is the subtlest -> 1.0. Read straight off the EXECUTED
    ``classify_failure`` label; an unknown / missing / non-failure label makes NO assumption and
    returns the neutral midpoint 0.5 (we don't pretend an unclassified fault is trivial OR subtle)."""
    if not failure_type:
        return 0.5
    rank = _FAILURE_STAGE_RANK.get(failure_type)
    if rank is None:
        return 0.5  # unmapped label -> neutral (never invent an extreme)
    if _STAGE_MAX <= 0:
        return 0.5
    return rank / _STAGE_MAX


def _spread_term(n_sites: int, n_files: int) -> float:
    """Site/file-spread difficulty in [0, 1]: more sites and more files -> harder to fully localize.

    A single site on a single file (the default single-mutation shape) is the easiest -> 0.0. Each
    ADDITIONAL site or file adds difficulty with diminishing returns (a saturating curve), so a
    2-site/2-file fault is meaningfully harder than 1/1 but a 10-site fault isn't 10x a 2-site one.

    We use ``1 - 1/(1 + extra)`` where ``extra`` counts sites-beyond-one plus files-beyond-one: it is
    0 at (1 site, 1 file), rises monotonically, and asymptotes to 1. Non-positive counts are treated
    as 1 (defensive: a caller passing 0/negative shouldn't make a task look *easier* than single-site)."""
    s = n_sites if n_sites and n_sites > 0 else 1
    f = n_files if n_files and n_files > 0 else 1
    extra = (s - 1) + (f - 1)
    if extra <= 0:
        return 0.0
    return 1.0 - 1.0 / (1.0 + extra)


def _family_term(mutation_name: Optional[str]) -> float:
    """Per-family subtlety in [0, 1] from the real operator name; unknown families -> neutral 0.5."""
    if not mutation_name:
        return _FAMILY_DEFAULT
    return _FAMILY_SUBTLETY.get(mutation_name, _FAMILY_DEFAULT)


def estimate_difficulty(
    mutation_name: Optional[str],
    failure_type: Optional[str],
    n_sites: int = 1,
    n_files: int = 1,
    *,
    w_stage: float = _W_STAGE,
    w_spread: float = _W_SPREAD,
    w_family: float = _W_FAMILY,
) -> float:
    """Estimate a verified task's difficulty in [0, 1] from REAL, executed properties (no model).

    A cheap, deterministic PRIOR combining three grounded terms (each documented on its helper):

      * ``_stage_term(failure_type)``  — how far the injected fault got through the real toolchain
        (parse-break == easy to find; ran-then-assertion-failed == subtle). Read off the executed
        ``classify_failure`` label. This is the DOMINANT term.
      * ``_spread_term(n_sites, n_files)`` — more mutation sites / more files touched == harder to
        fully localize (saturating). ``n_sites``/``n_files`` come from the applied mutation (a single
        token/AST edit is 1/1; a Batch-3 ``combine_mutations`` fault is 2 sites; a cross-file fault is
        2+ files).
      * ``_family_term(mutation_name)`` — a small per-operator subtlety nudge (guard-removal reads as
        plausible; a gutted function is blatant), keyed on the real operator name.

    The three are combined by the convex blend ``w_stage/w_spread/w_family`` (defaults sum to 1) into a
    single [0, 1] score. Higher == harder for a solver to find and fix. Deterministic: identical inputs
    always return the identical float. Executes nothing and imports nothing heavy — safe to call inline
    while emitting tasks.

    The weights are exposed only so an experiment can re-blend the SAME grounded terms; they are
    L1-normalized defensively (if a caller passes weights that don't sum to 1, or all-zero -> fall back
    to an equal blend) so the result always stays a convex combination in [0, 1]."""
    stage = _stage_term(failure_type)
    spread = _spread_term(n_sites, n_files)
    family = _family_term(mutation_name)

    # Defensive L1-normalization of the blend so the output is always a convex combination in [0,1],
    # regardless of caller-supplied weights. Negative weights are floored at 0; an all-zero blend
    # degrades to an equal (1/3, 1/3, 1/3) average rather than dividing by zero.
    ws = w_stage if w_stage > 0 else 0.0
    wp = w_spread if w_spread > 0 else 0.0
    wf = w_family if w_family > 0 else 0.0
    total = ws + wp + wf
    if total <= 0.0:
        ws = wp = wf = 1.0
        total = 3.0
    score = (ws * stage + wp * spread + wf * family) / total
    return _clamp01(score)


def frontier_weight(difficulty: float, dead_floor: float = 0.0) -> float:
    """Informativeness weight for a task at estimated ``difficulty``, treated as an expected pass-rate.

    THIN passthrough to :func:`forgeloop.training.curriculum.frontier_weight` (Batch-3), so a
    difficulty estimate ranks IDENTICALLY to a measured bench pass-rate under the same
    ``4*rho*(1-rho)`` Bernoulli-variance bump: peaks at ``difficulty == 0.5`` (the learnable frontier),
    0 at ``difficulty == 1.0`` (too hard — always fails, no gradient), ``dead_floor`` at
    ``difficulty == 0.0`` (too easy — the passthrough's ``rate==0`` branch; a task the solver always
    solves carries no gradient either).

    NOTE the interpretation: curriculum.frontier_weight takes a PASS-RATE (rho) and difficulty is a
    MISS-likelihood, but the bump ``4*rho*(1-rho)`` is symmetric about 0.5, so passing ``difficulty``
    in place of ``rho`` yields the exact same interior weight — a task estimated 0.5-difficulty is the
    most informative, exactly as a 0.5-pass-rate task is. The endpoints differ only in label (a
    difficulty of 1.0 is "always fails" == curriculum's dead end, and here maps to weight 0, which is
    the correct "no gradient" verdict). Reusing the Batch-3 function keeps a single source of truth for
    the frontier shape. Lazy import keeps this module's base import surface torch-free and cheap."""
    from forgeloop.training.curriculum import frontier_weight as _cw
    return _cw(difficulty, dead_floor=dead_floor)


def frontier_target(difficulty: float, target: float = 0.5, band: float = 0.25) -> bool:
    """Is ``difficulty`` within ``+/- band`` of ``target`` (the ``--target-difficulty`` filter)?

    Returns True iff ``target - band <= difficulty <= target + band`` (inclusive both ends). Used by
    frontier-targeted generation: with ``target=0.5, band=0.25`` a task is kept iff its estimate lands
    in [0.25, 0.75] — the learnable frontier, mirroring the curriculum's frontier bucket. All bounds
    are clamped to [0, 1] first, and a non-positive band degenerates to an exact-equality test at
    ``target`` (so ``band=0`` keeps only tasks whose estimate equals the target). ``difficulty``
    outside [0, 1] is clamped, so a caller can pass a raw estimate safely.

    Endpoints are compared with a tiny absolute tolerance (``_BAND_EPS``) so a task landing EXACTLY on
    a computed band endpoint is reliably kept despite IEEE-754 rounding (e.g. ``0.8 - 0.1`` is
    ``0.7000000000000001``, so a naive ``lo <= 0.7`` would spuriously reject the endpoint). This keeps
    the documented inclusive-endpoint contract robust. Pure comparison — no execution, no model, no
    import."""
    d = _clamp01(difficulty)
    t = _clamp01(target)
    b = band if band > 0 else 0.0
    lo = t - b
    hi = t + b
    if lo < 0.0:
        lo = 0.0
    if hi > 1.0:
        hi = 1.0
    return (lo - _BAND_EPS) <= d <= (hi + _BAND_EPS)


# ---------------------------------------------------------------------------------------------------
# OPTIONAL real measurement. This is the ONLY place execution happens. It consults NO model — the
# pass/fail of each attempt is the real verifier's verdict, exactly like `bench`.

# The run statuses that count as SOLVED — identical to forgeloop.bench._SOLVED_STATUSES so a probed
# pass-rate matches how the bench harness (and thus the Batch-3 curriculum) counts a solve. Inlined to
# keep this module's import surface free of the bench module (which pulls the whole run stack).
_SOLVED_STATUSES = ("passed", "failed_then_passed")


def probe_difficulty(
    task_yaml,
    solver: Optional[Callable] = None,
    k: int = 3,
    *,
    run_root=None,
    log=None,
) -> Optional[float]:
    """OPTIONAL honest measurement: run a cheap ``solver`` ``k`` times through the REAL loop and return
    the empirical difficulty ``1 - pass_rate`` in [0, 1]. ``solver=None`` -> ``None`` (no probe run).

    This REFINES the cheap :func:`estimate_difficulty` PRIOR with a real, executed signal: it drives
    the emitted task through ``forgeloop.loop.run_task`` (the same real-verifier path a solver takes),
    ``k`` independent times, and counts how often the run actually SOLVED it (status in
    ``passed``/``failed_then_passed`` — identical to how ``bench`` and the Batch-3 curriculum count a
    solve). The returned difficulty is ``1 - solved/k``: a task the solver always solves is
    difficulty 0.0 (too easy), one it never solves is 1.0 (too hard), and the frontier sits near 0.5.

    No model scores anything: the verdict of every attempt is the REAL verifier's. ``solver`` is a
    callable ``solver(task) -> models_cfg`` returning the ``models_cfg`` argument for ``run_task`` (a
    path to a models.yaml, or ``None`` to use the task's own embedded scripted ``mock:`` block). The
    common OFFLINE case is ``solver=lambda task: None`` on a task that carries a ``mock:`` script (as
    the generator emits) — that runs the scripted mock solver against the real verifier with NO
    SDK/API key/network, so the whole probe is deterministic and offline.

    ``k`` is floored at 1. ``run_root`` optionally roots the per-run scratch dirs (defaults to a fresh
    temp dir, cleaned by the sandbox). Any run that raises is counted as an UNSOLVED run (a broken run
    is a miss, not a crash) — mirroring bench's fail-soft contract — so a flaky attempt never aborts
    the probe. The loop is imported LAZILY here so importing this module stays cheap and torch-free.

    Returns a float in [0, 1], or ``None`` when ``solver is None``."""
    if solver is None:
        return None

    k = int(k) if k and int(k) >= 1 else 1

    # Lazy imports: only paid when a probe actually runs. Keeps estimate/frontier_target import-light.
    import tempfile
    from pathlib import Path

    from forgeloop.loop import run_task
    from forgeloop.schemas.task import Task

    task = Task.from_yaml(task_yaml)
    root = Path(run_root) if run_root is not None else Path(tempfile.mkdtemp(prefix="forgeloop-probe-"))
    root.mkdir(parents=True, exist_ok=True)
    _log = log if callable(log) else (lambda _m: None)

    solved = 0
    for i in range(k):
        try:
            models_cfg = solver(task)
        except Exception as exc:  # noqa: BLE001 — a solver that errors picking a model is a miss
            _log(f"  probe: solver() raised on run {i} ({exc}); counting as unsolved")
            continue
        try:
            _traj, report = run_task(
                task, models_cfg=models_cfg,
                run_dir=root / f"probe-{i}", export=False, log=_log,
            )
        except Exception as exc:  # noqa: BLE001 — a broken run is an unsolved run, not a crash
            _log(f"  probe: run {i} raised ({exc}); counting as unsolved")
            continue
        if report.get("status") in _SOLVED_STATUSES:
            solved += 1

    pass_rate = solved / k
    return _clamp01(1.0 - pass_rate)
