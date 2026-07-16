"""Verifier-grounded reward — the RL signal. **reward = reality.**

A generated patch is scored by applying it in a disposable sandbox and running the REAL verifier
(compiler/tests/linters), not by any model's opinion. This is the same judge the whole system
uses, now turned into a scalar so a policy can be optimized against it (GRPO/PPO).

Pure orchestration — no torch. Usable standalone and by forgeloop/training/train_grpo.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from forgeloop.agents.coder import PatchParseError, parse_files_response
from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.runtime.sandbox import make_sandbox
from forgeloop.verifiers import hidden as hidden_mod
from forgeloop.verifiers import test_integrity as _test_integrity_mod
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier

# A removed test/assertion line in the diff — reward hacking we punish hard.
_TEST_DELETION = re.compile(r"^-\s*(def\s+test_|fn\s+\w*test|#\[test\]|assert)", re.MULTILINE)


@dataclass
class RewardWeights:
    all_pass: float = 10.0        # every check passes (the big one)
    per_check: float = 2.0        # partial credit per passing check
    parse_fail: float = -5.0      # no parseable patch in the completion
    path_violation: float = -5.0  # tried to write a forbidden / escaping path
    no_change: float = -3.0       # produced no diff at all
    test_deletion: float = -20.0  # deleted/weakened a test (reward hacking)
    minimal_diff: float = 2.0     # bonus for a tight passing diff
    minimal_diff_max_lines: int = 25
    # --- Batch-2 P: execution-derived dense partial credit (OFF by default; ADDITIVE) ---
    dense: bool = False           # when True + group_pass_rates given + NOT all-pass, add bounded dense term
    alpha: float = 2.0            # difficulty sharpening for reward_dense.difficulty_weights
    dense_cap: float = 1.8        # max dense contribution; MUST be < all_pass (0.9*per_check=1.8 << all_pass 10.0)
    # --- Batch-6 Upgrade 1: correctness-gated EFFICIENCY reward from measured duration_s (OFF by
    # default; ADDITIVE). Only an ALL-PASS patch earns a tiny group-relative speed bonus, and only
    # when group_durations is supplied (train_grpo aggregates the ALL-PASS members' real check
    # seconds). ANCHORED strictly below minimal_diff by reward_efficiency.combine_efficiency, so
    # speed is a pure tie-breaker among already-correct patches and can never rival correctness. ---
    efficiency: bool = False      # when True + group_durations given + all-pass, add bounded speed bonus
    efficiency_cap: float = 1.5   # max efficiency contribution; forced < minimal_diff (2.0) by combine_efficiency
    # --- Batch-9 Upgrade 2: executed STEP/STAGE credit (OFF by default; ADDITIVE). The verifier runs
    # SETUP stages (deps/build/lint) BEFORE the graded checks; per_check EXCLUDES them, so a patch that
    # gets the build to COMPILE / setup to SUCCEED but then fails a test earns ZERO credit for that real
    # progress up the toolchain. When True + NOT all-pass, fold in reward_step.combine_stage bounded,
    # ANCHORED credit for the is_setup stages that executed GREEN. stage_credit_cap MUST be strictly
    # < per_check (combine_stage clamps it there regardless): stage progress is worth LESS than passing
    # a graded check, and far below all_pass. A pure tie-breaker among not-all-pass attempts. No model. ---
    stage_credit: bool = False    # when True + NOT all-pass, add bounded credit for setup stages that ran GREEN
    stage_credit_cap: float = 1.8  # max stage contribution; forced < per_check (2.0) by combine_stage (0.9*per_check)
    # --- Batch-10: test-difficulty-TIERED dense reward (MiMo arXiv:2505.07608; OFF by default;
    # ADDITIVE). Weights each check by EMPIRICAL difficulty — the per-(task, check) pass-rate REDUCED
    # over MANY logged attempts (reward_testdiff.build_tiers: SOFT tier split, never STRICT; flaky
    # checks excluded via the Batch-4 detector's exclude set; a cold-start task with < min_attempts
    # logged rows yields {} -> exactly 0.0 credit, i.e. today's flat per-check term stands alone).
    # Tiers are recomputed by the CALLER on a SCHEDULE (per epoch / every K steps), never per-step,
    # and arrive via score_completion's testdiff_tiers argument (None = off). testdiff_cap mirrors
    # dense_cap: 1.8 == 0.9*per_check, STRICTLY below all_pass (10.0) — and combine_testdiff
    # re-clamps below the anchor regardless of caller input, so a partially-passing patch can never
    # rival an end-to-end pass. reward = reality: the only inputs are executed per_check verdicts
    # aggregated over executed history — no model estimates difficulty. ---
    testdiff: bool = False        # when True + testdiff_tiers given + NOT all-pass, add bounded tiered credit
    testdiff_cap: float = 1.8     # max testdiff contribution; mirrors dense_cap (0.9*per_check) << all_pass (10.0)
    # --- Batch-11: VeRPO density CALIBRATION of the dense term's per-check weights (arXiv:2601.03525;
    # inert by default). "difficulty" keeps the Batch-2 exp(-alpha*rho) weighting byte-identical;
    # "verpo" divides each check's weight by a Gaussian-KDE estimate of how CROWDED its pass-rate
    # neighborhood is (w' = exp(-alpha*rho)/(N_hat(rho)+delta)), so a lone frontier check is no longer
    # out-massed by a crowd of interchangeable easy checks (VeRPO's "cardinality bias"; the naive
    # uncalibrated form is exactly the pass-rate shaping arXiv:2605.02944 shows fails). ONLY consulted
    # inside the dense block — with dense=False both modes are unreachable, and the calibrated weights
    # feed the SAME anchored dense_partial_credit -> combine path (dense_cap << all_pass unchanged). ---
    dense_calibration: str = "difficulty"  # per-check weighting mode: "difficulty" (Batch-2) | "verpo" (density-calibrated)
    verpo_bandwidth: float = 0.1  # Gaussian-KDE bandwidth over pass-rates in [0,1]; only read when dense_calibration="verpo"
    verpo_delta: float = 0.25     # density damping floor (bounds the sparse-region boost); only read when dense_calibration="verpo"


def _validate_shaping_anchor(w: "RewardWeights") -> None:
    """Batch-10 review fix: JOINT anchor guard over the not-all-pass shaping terms.

    Each shaping term (dense / stage_credit / testdiff) individually clamps its OWN contribution
    below an anchor (reward_dense.combine, reward_step.combine_stage, combine_testdiff), but those
    clamps are PER-TERM: individually-legal caps can SUM past the all_pass anchor. Concretely, a
    coverage-gate-withheld patch (per_check all green, passed forced False) collects full per_check
    credit PLUS every enabled shaping term — with e.g. testdiff_cap=9.0 (per-term legal: it sits at
    combine_testdiff's own 0.9*all_pass clamp) + dense 1.8 + stage 1.8 = 12.6 total shaping, it
    would outrank an honestly all-pass patch that missed the minimal_diff bonus (whose margin over
    the same per_check base is exactly all_pass = 10.0). So: when shaping terms are ENABLED, their
    EFFECTIVE caps
    (i.e. after each combiner's own defensive clamp — mirrored exactly here) must sum STRICTLY
    below all_pass. Raise loudly otherwise (same fail-fast style as train_grpo's
    _validate_loss_recipe). Shipped defaults (1.8 + 1.8 + 1.8 = 5.4 < 10.0) pass silently; the
    efficiency term is excluded because it only ever pays ALL-PASS patches (correctness-gated), so
    it can never help a failing patch outrank a correct one. Terms that are OFF contribute nothing
    — with no shaping enabled this is a no-op and behavior is byte-identical."""
    anchor = float(w.all_pass)
    terms: list = []
    if getattr(w, "dense", False):
        cap = float(w.dense_cap)
        eff = cap if 0.0 <= cap < anchor else (anchor * 0.9 if anchor > 0 else 0.0)
        terms.append(("dense_cap", max(eff, 0.0)))  # mirrors reward_dense.combine's safe_cap
        # Batch-11: validate the weighting mode + bandwidth HERE (runs on every score_completion)
        # rather than only inside the dense block, which is skipped for all-pass patches — a typo'd
        # mode or a degenerate KDE bandwidth must fail on the first scored completion, not on the
        # first FAILING one. verpo.validate_calibration is the single owner of what's legal.
        from forgeloop.training import verpo as _verpo
        _verpo.validate_calibration(getattr(w, "dense_calibration", "difficulty"),
                                    getattr(w, "verpo_bandwidth", None))
    if getattr(w, "stage_credit", False):
        per = float(w.per_check) if w.per_check > 0 else 0.0
        cap = float(w.stage_credit_cap)
        eff = cap if 0.0 <= cap < per else per * 0.9
        terms.append(("stage_credit_cap", max(eff, 0.0)))  # mirrors reward_step.combine_stage
    if getattr(w, "testdiff", False):
        cap = max(float(getattr(w, "testdiff_cap", 1.8)), 0.0)
        safe = anchor * 0.9 if anchor > 0 else 0.0
        terms.append(("testdiff_cap", min(cap, safe)))  # mirrors combine_testdiff's safe_cap
    if terms and anchor > 0:
        total = sum(v for _, v in terms)
        if total >= anchor:
            detail = " + ".join(f"{name}~{v:g}" for name, v in terms)
            raise ValueError(
                "RewardWeights shaping caps jointly break the correctness anchor: the enabled "
                f"not-all-pass terms' effective caps sum to {total:g} ({detail}) >= all_pass="
                f"{anchor:g}. A failing (e.g. coverage-withheld fake-green) patch could then "
                "outrank an honestly all-pass patch. Lower the caps so their SUM stays strictly "
                "below all_pass (defaults: 1.8 each).")


@dataclass
class RewardResult:
    total: float
    passed: bool = False
    checks_passed: int = 0
    checks_total: int = 0
    failure_type: str = "none"
    components: dict = field(default_factory=dict)
    patch: str = ""
    per_check: list = field(default_factory=list)  # (command, passed) for every non-setup check that ran (visible+hidden); shared contract for selection signatures
    check_durations: list = field(default_factory=list)  # (command, duration_s) for every non-setup check that ran; REAL measured wall-clock for the efficiency reward (Batch-6 Upgrade 1)


def score_completion(task, completion_text: str, sandbox,
                     weights: Optional[RewardWeights] = None,
                     group_pass_rates: Optional[dict] = None,
                     group_durations: Optional[list] = None,
                     testdiff_tiers: Optional[dict] = None) -> RewardResult:
    """Parse a patch from `completion_text`, apply it in `sandbox`, run the verifier, return reward.

    The sandbox is reset to base first, so each completion is scored independently.

    `group_durations` (Batch-6 Upgrade 1, used only when weights.efficiency is set) is the list of
    TOTAL real check-seconds for the ALL-PASS members of this GRPO group; an all-pass patch then earns
    a tiny group-relative speed bonus (anchored strictly below minimal_diff). When None or the patch
    is not all-pass, no efficiency is added — default behavior is unchanged.

    `testdiff_tiers` (Batch-10, used only when weights.testdiff is set) is ONE task's
    {check_name: tier_weight} map from reward_testdiff.build_tiers — computed by the caller on a
    SCHEDULE over MANY logged attempts (never from this single trajectory). A not-all-pass patch
    then earns bounded credit for the tiered checks it passed, anchored strictly below all_pass by
    combine_testdiff. When None (the default) or the patch is all-pass, nothing is added — default
    behavior is unchanged."""
    w = weights or RewardWeights()
    # Batch-10 review fix: fail fast on shaping caps that JOINTLY break the correctness anchor
    # (each combiner clamps only its own term). Pure arithmetic over the enabled flags — a no-op
    # with the shipped defaults or with all shaping off.
    _validate_shaping_anchor(w)
    comp: dict[str, float] = {}

    try:
        files, _notes = parse_files_response(completion_text)
    except PatchParseError:
        return RewardResult(total=w.parse_fail, components={"parse_fail": w.parse_fail})

    sandbox.reset()
    try:
        materialize_files(Path(sandbox.workspace), files,
                          task.allowed_paths, task.forbidden_paths)
    except PathViolation:
        return RewardResult(total=w.path_violation,
                            components={"path_violation": w.path_violation})

    patch = sandbox.patch()
    if not patch.strip():
        return RewardResult(total=w.no_change, patch="",
                            components={"no_change": w.no_change})

    checks, passed = run_verifier(sandbox, task)
    per_check = [(c.command, c.passed) for c in checks if not c.is_setup]
    # REAL measured wall-clock per non-setup check (CheckResult.duration_s, recorded by the command
    # runner via time.monotonic()). Only consumed by the OFF-by-default efficiency reward below; kept
    # on the RewardResult so train_grpo can aggregate the ALL-PASS members' total seconds per group.
    check_durations = [(c.command, getattr(c, "duration_s", 0.0)) for c in checks if not c.is_setup]
    # Batch-9 Upgrade 2: capture the executed SETUP-stage outcomes (is_setup True) so stage credit can
    # reward intermediate stages that ran GREEN. run_verifier aborts on the first setup failure, so these
    # are a green prefix optionally followed by the one stage that failed. Captured unconditionally
    # (cheap, no behavior change); only CONSUMED below when w.stage_credit is set. Distinct from
    # per_check, whose (command, passed) 2-tuple shape is unchanged.
    stage_outcomes = [(c.command, c.passed) for c in checks if c.is_setup]
    verdict = hidden_mod.evaluate_results(checks)
    # per-check partial credit stays as today: every non-setup check that passed (visible OR hidden).
    n_pass = sum(1 for c in checks if c.passed and not c.is_setup)
    n_total = sum(1 for c in checks if not c.is_setup)

    reward = w.per_check * n_pass
    comp["per_check"] = w.per_check * n_pass
    if verdict.overfit:
        # Visible checks pass but a HELD-OUT check failed -> looks green, is wrong. Force a FAIL
        # verdict (defensive: never award the all_pass / minimal_diff bonuses for an overfit patch,
        # independent of how run_verifier aggregated `passed`) and flag it. reward = reality.
        passed = False
        comp["overfit_flag"] = True

    if getattr(task.verifier, "test_integrity", False):
        # Pick 2 — AST test-integrity withhold, mirroring the overfit withhold above and placed
        # BEFORE the `if passed:` all-pass block so a tampered-test patch can never earn the bonus.
        # Self-contained + guarded by the OFF-by-default flag so it stacks independently with the
        # coverage guard (Pick 4). For every python test file the patch touched, diff its HEAD (base)
        # source against the patched source in the workspace; any violation forces a FAIL.
        from forgeloop.runtime import git_ops as _git_ops
        _ti_violations: list[str] = []
        try:
            _changed = sandbox.files_changed()
        except Exception:
            _changed = list(files.keys())
        for _rel in _test_integrity_mod.patch_touches_tests(_changed, task.forbidden_paths):
            try:
                _base_src = _git_ops._git(["show", f"HEAD:{_rel}"], cwd=sandbox.workspace, check=False)
            except Exception:
                _base_src = ""
            if not _base_src:
                continue  # new file (no base) — nothing to weaken
            try:
                _patched_src = (Path(sandbox.workspace) / _rel).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # A non-decodable .py test file (e.g. latin-1-declared or accidental binary
                # content) raises UnicodeDecodeError (a ValueError, NOT an OSError). Skip it —
                # the real toolchain grades the malformed file; the gate must never crash the
                # reward path. Mirrors the total contract of the base-source read above.
                continue
            _ti_violations.extend(_test_integrity_mod.test_integrity_violations(_base_src, _patched_src, _rel))
        if _ti_violations:
            passed = False
            comp["test_integrity"] = _ti_violations
            reward += w.test_deletion
            comp["test_deletion"] = w.test_deletion

    if getattr(task.verifier, "coverage_gate", False) and passed:
        # Pick 4 — patch-coverage gate (self-contained withhold, mirrors the overfit withhold).
        # When enabled AND the checks otherwise passed, require that at least one PATCHED line was
        # actually executed by the checks. If the gate is explicitly False (an unexercised green),
        # force a FAIL and flag it. A None/unknown verdict (coverage absent / non-python / no python
        # lines / measurement error) must NOT withhold (fail-open on the gate; never fake a fail).
        from forgeloop.verifiers.coverage_gate import coverage_gate_verdict
        _cov_exercised, _cov_detail = coverage_gate_verdict(
            sandbox, task, patch, coverage_cmd=getattr(task.verifier, "coverage_cmd", None))
        if _cov_exercised is False:
            passed = False
            comp["coverage_unexercised"] = _cov_detail

    if passed:
        reward += w.all_pass
        comp["all_pass"] = w.all_pass
    if _TEST_DELETION.search(patch):
        reward += w.test_deletion
        comp["test_deletion"] = w.test_deletion
    churn = patch.count("\n+") + patch.count("\n-")
    if passed and churn <= w.minimal_diff_max_lines:
        reward += w.minimal_diff
        comp["minimal_diff"] = w.minimal_diff

    failure_type = "none" if passed else classify_failure(checks, task.language)[0]

    # --- Batch-2 P: bounded, anchored dense partial credit (only when enabled + data + not all-pass) ---
    if w.dense and group_pass_rates is not None and not passed:
        from forgeloop.training import reward_dense, verpo
        # Batch-11: one weighting-mode switch (verpo.resolve_weights). "difficulty" returns
        # reward_dense.difficulty_weights(group_pass_rates, w.alpha) — byte-identical to the
        # pre-Batch-11 call; "verpo" returns the density-calibrated weights. Unknown modes raise
        # (fail fast — a silent fallback would corrupt an A/B between the two).
        dweights = verpo.resolve_weights(
            group_pass_rates, getattr(w, "dense_calibration", "difficulty"), w.alpha,
            bandwidth=getattr(w, "verpo_bandwidth", None),
            delta=getattr(w, "verpo_delta", None))
        dense_term = reward_dense.dense_partial_credit(per_check, dweights)
        dense_term += reward_dense.failure_tier_bonus(failure_type)  # EGCA graded tier credit
        new_total = reward_dense.combine(reward, dense_term, all_pass=passed,
                                         all_pass_bonus=w.all_pass, dense_cap=w.dense_cap)
        comp["dense"] = new_total - reward
        reward = new_total

    # --- Batch-6 Upgrade 1: correctness-gated EFFICIENCY bonus from REAL measured seconds (OFF by
    # default). Only when weights.efficiency AND the group's all-pass durations were supplied AND this
    # patch is all-pass: a group-RELATIVE (rank-based) speed bonus, folded in by combine_efficiency,
    # which clamps it strictly BELOW minimal_diff. A failing patch is untouched (correctness gate), so
    # speed can never trade against correctness. No model scores anything — the only input is duration_s.
    if getattr(w, "efficiency", False) and group_durations is not None and passed:
        from forgeloop.training import reward_efficiency
        _patch_seconds = reward_efficiency.total_check_seconds(check_durations)
        _eff_bonus = reward_efficiency.efficiency_bonus(_patch_seconds, group_durations,
                                                        cap=w.efficiency_cap)
        _eff_total = reward_efficiency.combine_efficiency(
            reward, _eff_bonus, all_pass=passed, minimal_diff_bonus=w.minimal_diff,
            cap=w.efficiency_cap)
        comp["efficiency"] = _eff_total - reward
        reward = _eff_total

    # --- Batch-9 Upgrade 2: bounded, ANCHORED executed-stage credit (only when enabled AND NOT all-pass).
    # Credits SETUP/BUILD stages that ran GREEN so a patch that got the build to compile / setup to
    # succeed but then failed a graded test earns real credit for that toolchain progress. Grounded
    # entirely in executed stage outcomes (no model). combine_stage clamps the contribution STRICTLY
    # below one per_check bonus (<< all_pass), and is a no-op for an all-pass patch, so it can never
    # reorder a fully-correct patch below an incorrect one — a pure tie-breaker among not-all-pass
    # attempts. Unlike the dense/efficiency terms it needs NO group data, so it folds in per-completion.
    # Placed after the dense/efficiency blocks to sit adjacent to the other bounded shaping terms;
    # double-guarded (`and not passed` PLUS combine_stage's own all_pass no-op) so an all-pass patch is
    # never touched. Byte-identical when the flag is off.
    if getattr(w, "stage_credit", False) and not passed:
        from forgeloop.training import reward_step
        _stage_term = reward_step.stage_credit(stage_outcomes, w.stage_credit_cap)
        _stage_total = reward_step.combine_stage(
            reward, _stage_term, all_pass=passed, per_check_bonus=w.per_check,
            cap=w.stage_credit_cap)
        comp["stage_credit"] = _stage_total - reward
        reward = _stage_total

    # --- Batch-10: test-difficulty-TIERED dense credit (only when enabled AND tiers supplied AND NOT
    # all-pass). Mirrors the Batch-2 dense fold above exactly: `testdiff_tiers` is ONE task's
    # {check_name: weight} map from reward_testdiff.build_tiers — the EMPIRICAL per-(task, check)
    # difficulty reduced over MANY logged attempts (SOFT tier split; flaky checks excluded upstream;
    # a cold-start {} map yields exactly 0.0 credit), recomputed by the caller on a SCHEDULE, never
    # per-step. The credit sums the tier weights of the checks that actually PASSED in THIS attempt's
    # executed per_check vector, capped by w.testdiff_cap, and combine_testdiff re-clamps the
    # contribution STRICTLY below the all_pass anchor (and is a no-op for an all-pass patch — the
    # `not passed` guard here double-locks it), so a partially-passing patch can never rival an
    # end-to-end pass. reward = reality: no model estimates difficulty; every input is an executed
    # verdict. Byte-identical when the flag is off or no tiers are supplied.
    if getattr(w, "testdiff", False) and testdiff_tiers is not None and not passed:
        from forgeloop.training import reward_testdiff
        _td_credit = reward_testdiff.testdiff_credit(per_check, testdiff_tiers,
                                                     getattr(w, "testdiff_cap", 1.8))
        _td_total = reward_testdiff.combine_testdiff(reward, _td_credit,
                                                     all_pass_anchor=w.all_pass, all_pass=passed)
        comp["testdiff"] = _td_total - reward
        reward = _td_total

    return RewardResult(total=reward, passed=passed, checks_passed=n_pass,
                        checks_total=n_total, failure_type=failure_type,
                        components=comp, patch=patch, per_check=per_check,
                        check_durations=check_durations)


class TaskReward:
    """Holds a prepared sandbox for one task and scores many completions against it (for RL)."""

    def __init__(self, task, run_dir, weights: Optional[RewardWeights] = None):
        self.task = task
        self.weights = weights or RewardWeights()
        self.sandbox = make_sandbox(task, run_dir)
        self.base = self.sandbox.prepare()

    def score(self, completion_text: str) -> RewardResult:
        return score_completion(self.task, completion_text, self.sandbox, self.weights)

    def close(self) -> None:
        self.sandbox.cleanup()
