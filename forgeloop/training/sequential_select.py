"""Sequential execution-signature self-consistency + early-stop (Pick 3).

**reward = reality.** Best-of-N (select.py) samples ALL n candidates up front, then executes and
clusters them. That pays for n full verifier runs even on an easy task where the first two samples
already agree. Early-Stopping Self-Consistency (ESC, arxiv 2401.10480) shows you can draw samples
ONE AT A TIME and stop as soon as a consensus emerges, with no accuracy loss — you just stop paying
for redundant samples once the answer is settled.

Here the "answer" is never a model's vote: it is the EXECUTED per-check outcome signature
`tuple(sorted(per_check))` that the REAL verifier produced for a candidate. We:

  1. sample ONE completion, parse it (skip unparseable), and score it with the real verifier
     (training.reward.score_completion) to get its frozen execution signature;
  2. accumulate candidates into clusters keyed by that signature;
  3. STOP the moment the largest ALL-PASSED cluster reaches ``agree_k`` members (early-stop) OR we
     have drawn ``max_n`` samples;
  4. pick the lowest-index member of that winning all-passed cluster (a trusted ORM may ONLY break
     ties WITHIN that already-passing cluster, exactly like ``best_of_n_signature``);
  5. if NOTHING all-passes across the drawn samples, fall back to ``best_of_n_execution`` over what
     we sampled — never fake a green.

Consensus is over REAL execution outcomes; a model never decides pass/fail. The winner is
re-executed downstream by the loop's own materialize -> verify path, so reality always has the final
say. ``samples_drawn`` is recorded on the returned CoderOutput's response (``.raw``) for the honesty
axis — how many real executions early-stop actually saved.

Pure orchestration at module load: imports NOTHING heavy (torch is only ever pulled in lazily,
inside select.VerifierScorer on the optional trusted-adapter tie-break). Mirrors select.py so
loop.py / produce_best_of_n can dispatch here with a lazy import and no import cycle.
"""
from __future__ import annotations

from typing import Optional

from forgeloop.agents.coder import CoderOutput, PatchParseError, parse_files_response
from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
from forgeloop.providers.base import LLMResponse
from forgeloop.training.reward import RewardResult, RewardWeights, score_completion


def _signature(result: RewardResult):
    """Frozen execution signature of a scored candidate = tuple(sorted(per_check)).

    Reads the SHARED CONTRACT field ``RewardResult.per_check`` (a list of ``(command, passed)`` for
    every non-setup check that ran — visible + hidden). A candidate with no per-check vector
    (parse/path/no-change failure) gets a distinct non-tuple sentinel so it can NEVER join a passing
    cluster (mirrors best_of_n_signature._sig)."""
    per_check = getattr(result, "per_check", None) or []
    if not per_check:
        return ("__no_signature__",)
    return tuple(sorted((str(cmd), bool(ok)) for cmd, ok in per_check))


def _all_passed(sig) -> bool:
    """True iff ``sig`` is a real, non-sentinel per-check vector with every check True.

    Same predicate best_of_n_signature uses: non-empty, every element a 2-tuple, every ``passed``
    flag True. The sentinel ``("__no_signature__",)`` is rejected (its element is a str, not a
    2-tuple)."""
    return (len(sig) > 0
            and all(isinstance(x, tuple) and len(x) == 2 for x in sig)
            and all(ok for _cmd, ok in sig))


def produce_sequential(coder, task, context, prior_attempts, sandbox, max_n: int,
                       agree_k: int = 2, weights: Optional[RewardWeights] = None,
                       beta: float = 1.0, verifier_adapter: Optional[str] = None,
                       log=None) -> CoderOutput:
    """Sequential self-consistency drop-in for CoderAgent.produce with execution-grounded early-stop.

    Same shape produce_best_of_n returns (a CoderOutput whose files apply + pass the loop's own
    verify path). Draws candidates ONE AT A TIME (coder.provider, n=1), parses each (skipping
    unparseable), scores it with the REAL verifier, clusters on the executed signature, and STOPS as
    soon as the largest all-passed cluster reaches ``agree_k`` members — saving verifier runs on easy
    tasks. Winner = lowest-index member of that cluster (a trusted ORM tie-breaks WITHIN it only).
    If nothing all-passes across the drawn samples, falls back to best_of_n_execution over what was
    sampled (never fakes green). Falls back to single-shot coder.produce() if NOTHING parsed at all.
    The sandbox is reset before returning so the loop's materialize starts from base.

    ``agree_k`` is clamped to ``[1, max_n]``. ``samples_drawn`` (how many completions were actually
    requested) is stashed on the returned response's ``raw`` for the honesty axis.
    """
    prompt = build_coder_user(task, context, prior_attempts)
    max_n = max(1, int(max_n))
    agree_k = max(1, min(int(agree_k), max_n))

    # Lazy import of select.py helpers — avoids any import-order coupling and keeps the torch-free
    # guarantee (VerifierScorer / _orm_trusted only pulled in on the optional tie-break path).
    from forgeloop.training import select as _select

    parsed: list[tuple[str, dict, str]] = []   # (text, files, notes) for every candidate that parsed
    results: list[RewardResult] = []           # scored RewardResult, index-aligned with `parsed`
    clusters: dict = {}                         # signature -> [indices into `parsed`/`results`]
    total_cost = 0.0
    samples_drawn = 0

    for i in range(max_n):
        responses = _select.sample_candidates(coder.provider, CODER_SYSTEM, prompt, 1, log=log)
        samples_drawn += 1
        if not responses:
            continue  # a failed/empty sample — sample_candidates already logged it
        resp = responses[0]
        total_cost += getattr(resp, "cost_usd", 0.0) or 0.0
        try:
            files, notes = parse_files_response(resp.text)
        except PatchParseError:
            if log:
                log(f"  seq-select: sample {i + 1}/{max_n} unparseable; skipping")
            continue

        idx = len(parsed)
        parsed.append((resp.text, files, notes))
        result = score_completion(task, resp.text, sandbox, weights)
        results.append(result)
        sig = _signature(result)
        clusters.setdefault(sig, []).append(idx)

        # Early-stop: the moment the largest ALL-PASSED cluster reaches agree_k members, we have
        # `agree_k` INDEPENDENT real-execution confirmations of the same green outcome -> stop.
        passing = {s: ix for s, ix in clusters.items() if _all_passed(s)}
        if passing:
            top = max(passing.values(), key=len)
            if len(top) >= agree_k:
                if log:
                    log(f"  seq-select: early-stop at {samples_drawn} draw(s) "
                        f"(all-passed cluster reached agree_k={agree_k})")
                break

    if not parsed:
        # Nothing parsed at all -> fall back to the single-shot coder (raises PatchParseError if that
        # also fails to parse; loop.py's except clause handles it). Leave the workspace at base.
        sandbox.reset()
        if log:
            log("  seq-select: no parseable candidate; falling back to single produce()")
        out = coder.produce(task, context, prior_attempts)
        _stamp_samples(out.response, samples_drawn)
        return out

    parsed_texts = [p[0] for p in parsed]

    # Pick the winner from the largest ALL-PASSED cluster (early-stop guarantees one exists when we
    # broke out early; on a max_n exhaust there may be none).
    passing = {s: ix for s, ix in clusters.items() if _all_passed(s)}
    if passing:
        best_sig = max(passing, key=lambda s: (len(passing[s]), -min(passing[s])))
        members = passing[best_sig]
        win_local = min(members)   # deterministic default: lowest index
        # A trusted ORM may ONLY break ties WITHIN this behaviorally-identical passing cluster.
        if verifier_adapter and len(members) > 1 and _select._orm_trusted(verifier_adapter, log):
            scorer = _select.VerifierScorer(verifier_adapter)
            scored = [(m, scorer.score(prompt, results[m].patch)) for m in members]
            from forgeloop.training import verifier_metrics
            scored.sort(key=lambda t: verifier_metrics.lcb(t[1], 0.0, beta), reverse=True)
            win_local = scored[0][0]
        if log:
            log(f"  seq-select: winner={win_local} from all-passed cluster of "
                f"{len(members)} (drew {samples_drawn}, parsed {len(parsed)})")
    else:
        # No all-passed cluster across everything we sampled -> reward-ranked execution over the
        # drawn candidates. Never fake a green; the winner is still whatever reality liked best.
        bi, _br, _all = _select.best_of_n_execution(task, sandbox, parsed_texts, weights)
        win_local = bi if bi >= 0 else 0
        if log:
            log(f"  seq-select: no all-passed cluster in {len(parsed)} sample(s); "
                f"fell back to execution ranking (winner={win_local})")

    winner_text, winner_files, winner_notes = parsed[win_local]

    # Leave the workspace at base for the loop's own materialize (best_of_n_execution already reset
    # on the fallback path; reset again unconditionally so the early-stop path is clean too).
    sandbox.reset()

    response = LLMResponse(
        text=winner_text,
        model=getattr(coder.provider, "model", ""),
        cost_usd=total_cost,
    )
    _stamp_samples(response, samples_drawn)
    return CoderOutput(response=response, files=winner_files, notes=winner_notes, prompt=prompt)


def _stamp_samples(response, samples_drawn: int) -> None:
    """Record how many completions early-stop actually drew, for the honesty axis.

    LLMResponse is a plain (non-slotted) dataclass, so we attach ``samples_drawn`` as a dynamic
    attribute — additive, ignored by every existing reader, and readable by anything that wants to
    compare samples_drawn against max_n to measure the real executions early-stop saved. Best-effort:
    never let telemetry break selection."""
    try:
        setattr(response, "samples_drawn", samples_drawn)
    except Exception:  # noqa: BLE001 — telemetry must never break the return
        pass
