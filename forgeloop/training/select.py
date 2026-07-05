"""Best-of-N candidate selection — sample N patches, keep the best one.

ForgeLoop already samples one patch per attempt; sampling N and picking the best is the cheapest
reliability win there is (log-linear gains, no RL, and it dodges a single flaky generation). There
are two ways to pick the winner, and they sit at opposite ends of the cost/trust spectrum:

  (a) EXECUTION-grounded (best_of_n_execution) — apply each candidate and run the REAL verifier
      (reuse training/reward.score_completion), then keep a passing one (highest reward). This is
      **reward = reality**: always correct, needs no trained model, but runs the tests N times.

  (b) MODEL-grounded (VerifierScorer) — the trained ORM (training/train_verifier.py) predicts
      P(verifier passes) for each candidate WITHOUT executing it (the SWE-Gym ORM path). Rank by
      that probability and run the real verifier only on the winner. Cheaper when executing the
      suite is expensive; a wrong ORM guess is still caught downstream by the real verifier, so the
      ORM never gets the final say on correctness.

Pure orchestration at module load — this file imports NOTHING heavy (torch et al. are pulled in
lazily, and only inside VerifierScorer, which is the model-grounded path). loop.py can import
produce_best_of_n at top level without dragging torch into the non-training code paths.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from forgeloop.agents.coder import CoderOutput, PatchParseError, parse_files_response
from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
from forgeloop.providers.base import LLMResponse
from forgeloop.training.reward import RewardResult, RewardWeights, score_completion
from forgeloop.training.train_verifier import format_verifier_input
from forgeloop.training import verifier_metrics


def sample_candidates(provider, system: str, user: str, n: int, log=None) -> list:
    """Call provider.complete(system, user) n times and collect the LLMResponse objects.

    Returns the full responses (not just .text) so the caller can read both .text and .cost_usd
    (best-of-N sums cost across the n samples). Each call is wrapped in try/except so a single
    failed/empty sample doesn't abort the batch.
    NOTE: genuine diversity requires the provider's temperature > 0. At temperature 0 the n samples
    may be byte-identical (still correct — best-of-N just yields no benefit there)."""
    out: list[str] = []
    for i in range(max(1, int(n))):
        try:
            resp = provider.complete(system, user)
        except Exception as exc:  # noqa: BLE001 — one bad sample must not abort the rest
            if log:
                log(f"  best-of-n: sample {i + 1}/{n} failed ({exc}); skipping")
            continue
        out.append(resp)
    return out


def best_of_n_execution(task, sandbox, candidates: list[str],
                        weights: Optional[RewardWeights] = None,
                        cache=None
                        ) -> tuple[int, RewardResult, list[RewardResult]]:
    """Score every candidate with the REAL verifier and pick the best.

    Ranking key: a passing candidate beats any failing one; ties break on total reward. Returns
    (best_index, best_result, all_results). The sandbox is reset to base afterward so the caller
    starts from a clean workspace (score_completion mutates it per candidate).

    ``cache`` is an OPTIONAL VerifyCache (default None => byte-identical to today: always
    re-execute, no memoization). Only an explicit caller may pass one; on a hit a byte-identical
    candidate re-execution replays a PRIOR REAL (passed, per_check) instead of re-running the real
    toolchain. reward = reality: the cache only ever returns a real verdict it saw."""
    results: list[RewardResult] = []
    for text in candidates:
        if cache is None:
            # DEFAULT: byte-identical to today — always re-execute, no memoization.
            results.append(score_completion(task, text, sandbox, weights))
            continue
        # OPT-IN memoization: key the REAL verdict on (task, materialized files) so a byte-identical
        # candidate re-execution replays a PRIOR REAL (passed, per_check). A miss runs score_completion
        # for real and stores its verdict; a hit rebuilds a RewardResult from the memoized verdict
        # WITHOUT re-executing. reward = reality: the cache only ever returns a real verdict it saw.
        from forgeloop.agents.coder import PatchParseError, parse_files_response
        from forgeloop.verifiers.verify_cache import cached_verify, normalize_verdict
        try:
            _files, _ = parse_files_response(text)
        except PatchParseError:
            # Unparseable candidates cannot be content-keyed on files -> run the real reward path
            # (which records the parse_fail) rather than risk a cross-candidate key collision.
            results.append(score_completion(task, text, sandbox, weights))
            continue
        _holder = {}

        def _run_real(_text=text, _holder=_holder):
            r = score_completion(task, _text, sandbox, weights)
            _holder["result"] = r
            # Carry the REAL total through the memo so a later HIT replays THIS run's exact reward,
            # not a lossy reconstruction from `passed` alone. A hit must be indistinguishable from
            # its own miss for ranking (key=(passed, total)); reconstructing total as all_pass-or-0
            # would drop per_check partial credit / minimal_diff / test_deletion / dense and let a
            # cached candidate lose selection to a freshly-executed peer it actually tied-or-beat.
            return normalize_verdict(r.passed, r.per_check, r.total)

        _verdict, _was_hit = cached_verify(task, _files, _run_real, cache=cache)
        if _was_hit:
            # Replay the memoized REAL verdict verbatim — including total. `.get("total", 0.0)`
            # tolerates a memo written before `total` was stored (backward compat; the miss path
            # always stores it now). reward = reality: every field here came from a real run.
            _pc = _verdict["per_check"]
            results.append(RewardResult(
                total=float(_verdict.get("total", 0.0)),
                passed=_verdict["passed"],
                checks_passed=sum(1 for _c, ok in _pc if ok),
                checks_total=len(_pc),
                per_check=[(c, ok) for c, ok in _pc],
            ))
        else:
            results.append(_holder["result"])

    best_index = -1
    best_key = None
    for i, r in enumerate(results):
        key = (1 if r.passed else 0, r.total)
        if best_key is None or key > best_key:
            best_key = key
            best_index = i

    sandbox.reset()  # leave the workspace at base for the caller's own materialize
    best_result = results[best_index] if best_index >= 0 else RewardResult(total=0.0)
    return best_index, best_result, results


def best_of_n_signature(task, sandbox, candidates, weights=None, scorer=None, prompt="",
                        beta=1.0):
    """Cluster candidates by their frozen EXECUTED signature tuple(sorted(per_check)); pick from
    the LARGEST cluster whose signature is all-passed. A VerifierScorer (if given) ONLY breaks ties
    WITHIN the chosen passing cluster (ranked by verifier_metrics.lcb if an uncertainty is available,
    else by raw score). Resets the sandbox before returning. Returns (winner_index, cluster_report);
    winner_index == -1 when no candidate produced an all-passed signature (caller falls back)."""
    results = [score_completion(task, t, sandbox, weights) for t in candidates]

    def _sig(r):
        pc = getattr(r, "per_check", None) or []
        if not pc:
            return ("__no_signature__", id(r))  # unique so it can never join a passing cluster
        return tuple(sorted((str(c), bool(p)) for c, p in pc))

    clusters = {}
    for i, r in enumerate(results):
        clusters.setdefault(_sig(r), []).append(i)

    def _all_passed(sig):
        return len(sig) > 0 and all(isinstance(x, tuple) and len(x) == 2 for x in sig) and all(p for _c, p in sig)

    passing = {s: idxs for s, idxs in clusters.items() if _all_passed(s)}
    winner = -1
    if passing:
        best_sig = max(passing, key=lambda s: (len(passing[s]), -min(passing[s])))
        members = passing[best_sig]
        winner = min(members)
        if scorer is not None and len(members) > 1:
            # ORM tie-break WITHIN the behaviorally-identical passing cluster only.
            scored = [(idx, scorer.score(prompt, results[idx].patch)) for idx in members]
            # No per-candidate uncertainty here -> rank by raw score (lcb with uncertainty=0 == score).
            scored.sort(key=lambda t: verifier_metrics.lcb(t[1], 0.0, beta), reverse=True)
            winner = scored[0][0]
    sandbox.reset()
    report = {"n_candidates": len(candidates), "n_clusters": len(clusters),
              "clusters": [{"size": len(ix), "indices": ix, "all_passed": _all_passed(s)}
                           for s, ix in clusters.items()],
              "winner_index": winner}
    return winner, report


class VerifierScorer:
    """The trained ORM at inference: score(prompt, patch) -> P(verifier passes), no execution.

    Lazy-imports torch/transformers/peft so importing this module costs nothing. Mirrors the
    CPU-safety notes in forgeloop/providers/hf_local.py: load the tokenizer from the BASE model
    (a LoRA adapter doesn't change it and loading it from the adapter dir segfaults some Windows
    torch builds) and avoid .to('cpu') when the device is cpu."""

    def __init__(self, adapter_dir, base_model: Optional[str] = None, device: Optional[str] = None):
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - only when deps absent
            raise RuntimeError(
                "VerifierScorer needs: pip install torch transformers peft. Missing: " + str(exc)
            ) from exc

        adapter_dir = Path(adapter_dir)
        meta = {}
        meta_path = adapter_dir / "verifier_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                meta = {}
        base_model = base_model or meta.get("base_model")
        if not base_model:
            raise ValueError(
                f"VerifierScorer: no base_model given and none recorded in {meta_path}. "
                "Pass base_model=... explicitly."
            )
        self.max_seq_len = int(meta.get("max_seq_len", 1024))
        self._torch = torch

        # Tokenizer from the BASE model (see class docstring / hf_local.py).
        self._tok = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=int(meta.get("num_labels", 2)))
        if getattr(base.config, "pad_token_id", None) is None:
            base.config.pad_token_id = self._tok.pad_token_id or self._tok.eos_token_id
        # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute; on torch 2.5 a bare
        # `import torch` doesn't bind that submodule. Bind it before PeftModel.from_pretrained.
        from forgeloop.training.train_lora import _bind_dtensor

        _bind_dtensor()
        model = PeftModel.from_pretrained(base, str(adapter_dir))
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Only move off CPU explicitly; .to('cpu') segfaults some Windows torch builds.
        self._model = (model.to(self._device) if self._device != "cpu" else model).eval()

    def score(self, prompt: str, patch: str) -> float:
        """Return P(verifier passes) = softmax probability of the positive (label-1) class."""
        text = format_verifier_input(prompt, patch)
        inputs = self._tok(text, truncation=True, max_length=self.max_seq_len,
                           return_tensors="pt")
        if self._device != "cpu":
            inputs = inputs.to(self._device)
        with self._torch.no_grad():
            logits = self._model(**inputs).logits
        probs = self._torch.softmax(logits, dim=-1)[0]
        return float(probs[1].item())


def best_of_n_model(scorer: "VerifierScorer", prompt: str,
                    candidates_as_patch_texts: list[str]) -> list[tuple[int, float]]:
    """Rank candidates by the ORM's P(pass), highest first. Returns [(index, prob), ...]."""
    ranked = [(i, scorer.score(prompt, patch)) for i, patch in enumerate(candidates_as_patch_texts)]
    ranked.sort(key=lambda t: t[1], reverse=True)
    return ranked


def _orm_trusted(adapter_dir, log=None) -> bool:
    """Consult the calibration gate before trusting a trained ORM to rank/tie-break. Reads the
    held-out AUC/ECE recorded in verifier_meta.json and defers to eval_gate.verifier_gate. A
    poorly-calibrated or uncalibrated ORM is NOT trusted -> the caller falls back to EXECUTED
    ranking (reality). Fail-closed: any read/parse error returns False. Imported lazily to avoid a
    module-load cycle (eval_gate imports loop, which imports this module)."""
    if not adapter_dir:
        return False
    try:
        import json as _json

        from forgeloop.training.eval_gate import verifier_gate
        meta = _json.loads((Path(adapter_dir) / "verifier_meta.json").read_text(encoding="utf-8"))
        gate = verifier_gate(meta)
        if log and not gate["promote"]:
            log(f"  best-of-n: ORM not trusted ({gate['reason']}) -> executed ranking")
        return bool(gate["promote"])
    except Exception:  # noqa: BLE001 — unknown calibration = untrusted, never crash selection
        if log:
            log("  best-of-n: ORM calibration unreadable -> executed ranking")
        return False


def produce_best_of_n(coder, task, context, prior_attempts, sandbox, n: int,
                      verifier_adapter: Optional[str] = None,
                      weights: Optional[RewardWeights] = None, log=None,
                      select_mode: str = "execution", beta: float = 1.0) -> CoderOutput:
    """Best-of-N drop-in for CoderAgent.produce, called by loop.py when --best-of-n N>1.

    Samples n completions, picks a winner (ORM ranking if `verifier_adapter` is given, else by
    running the real verifier), parses the winner, and returns a CoderOutput so the loop's normal
    materialize -> verify path is unchanged. Falls back to coder.produce() if nothing parses."""
    if select_mode == "sequential":
        # Pick 3 (ESC, 2401.10480): draw candidates ONE AT A TIME, cluster on the EXECUTED per-check
        # signature, and early-stop the moment the top all-passed cluster reaches agree_k members --
        # saving verifier runs on easy tasks. Consensus is over real execution; winner re-run
        # downstream. Lazy import avoids any import cycle. This branch does its own one-at-a-time
        # sampling, so it MUST short-circuit before the up-front sample_candidates(n) flow below.
        from forgeloop.training import sequential_select
        return sequential_select.produce_sequential(
            coder, task, context, prior_attempts, sandbox, max_n=n, agree_k=2,
            weights=weights, beta=beta, verifier_adapter=verifier_adapter, log=log)

    prompt = build_coder_user(task, context, prior_attempts)
    responses = sample_candidates(coder.provider, CODER_SYSTEM, prompt, n, log=log)
    total_cost = sum(getattr(r, "cost_usd", 0.0) or 0.0 for r in responses)
    texts = [r.text for r in responses]

    # Keep only candidates that actually parse into a patch; remember each one's parsed result.
    parsed: list[tuple[str, dict, str]] = []  # (text, files, notes)
    for text in texts:
        try:
            files, notes = parse_files_response(text)
        except PatchParseError:
            continue
        parsed.append((text, files, notes))

    if not parsed:
        # No usable sample — fall back to the single-shot coder (which raises PatchParseError if
        # that also fails to parse; loop.py's except clause handles it).
        if log:
            log("  best-of-n: no parseable candidate; falling back to single produce()")
        return coder.produce(task, context, prior_attempts)

    parsed_texts = [p[0] for p in parsed]

    if select_mode == "consensus":
        # CodeT hidden-check consensus (2207.10397): among the parsed candidates, group by their
        # EXECUTED held-out (hidden) sub-signature and pick the lowest-index member of the top
        # dual-execution-agreement set (|group| * #hidden-passed) that passes EVERY hidden check.
        # Agreement is over real execution outcomes on checks never shown to the coder -> a signal
        # the policy could not have fabricated. If the task has no hidden checks, or NOT ONE
        # candidate passes every hidden check (winner < 0), fall back to reward-ranked execution
        # (never fakes a green). Lazy import keeps this branch self-contained. Winner re-run downstream.
        from forgeloop.training import consensus_select
        win_local, creport = consensus_select.best_of_n_consensus(task, sandbox, parsed_texts,
                                                                  weights, log=log)
        if win_local < 0:  # no hidden-passing consensus set -> reward-ranked execution fallback
            bi, _br, _all = best_of_n_execution(task, sandbox, parsed_texts, weights)
            win_local = bi if bi >= 0 else 0
        if log:
            log(f"  best-of-n[consensus]: {creport['n_groups']} group(s); winner={win_local}")
    elif select_mode == "signature":
        # SIGNATURE-clustered: pick from the largest all-passed executed cluster; ORM breaks ties.
        # ORM only breaks ties INSIDE an all-passed cluster, and only if it is trusted (calibrated).
        scorer = VerifierScorer(verifier_adapter) if _orm_trusted(verifier_adapter, log) else None
        win_local, creport = best_of_n_signature(task, sandbox, parsed_texts, weights,
                                                  scorer=scorer, prompt=prompt, beta=beta)
        if win_local < 0:  # no all-passed cluster -> fall back to reward-ranked execution (never fakes green)
            bi, br, _ = best_of_n_execution(task, sandbox, parsed_texts, weights)
            win_local = bi if bi >= 0 else 0
        if log:
            log(f"  best-of-n[signature]: {creport['n_clusters']} cluster(s); winner={win_local}")
    elif select_mode == "orm" or verifier_adapter:
        # MODEL-grounded: rank by the ORM WITHOUT executing during ranking — but ONLY if the ORM is
        # trusted (well-calibrated on held-out data). An untrusted/uncalibrated ORM falls back to
        # executed ranking so a bad model never gets to choose. (The winner is re-executed by the
        # real verifier downstream regardless, so reality always has the final say.)
        if verifier_adapter and not _orm_trusted(verifier_adapter, log):
            best_index, best_result, _all = best_of_n_execution(task, sandbox, parsed_texts, weights)
            win_local = best_index if best_index >= 0 else 0
        else:
            scorer = VerifierScorer(verifier_adapter)
            ranked = best_of_n_model(scorer, prompt, parsed_texts)
            win_local = ranked[0][0]
            if log:
                log(f"  best-of-n[orm]: top P(pass)={ranked[0][1]:.3f}")
    else:
        # EXECUTION-grounded (default = today): apply each + run the real verifier, pick the best.
        best_index, best_result, _all = best_of_n_execution(task, sandbox, parsed_texts, weights)
        win_local = best_index if best_index >= 0 else 0
        if log:
            log(f"  best-of-n[execution]: best passed={best_result.passed} reward={best_result.total}")

    winner_text, winner_files, winner_notes = parsed[win_local]

    # Leave the workspace clean so the loop's own materialize starts from base (execution path
    # already reset, but reset again unconditionally so the ORM path is clean too).
    sandbox.reset()

    return CoderOutput(
        response=LLMResponse(
            text=winner_text,
            model=getattr(coder.provider, "model", ""),
            cost_usd=total_cost,
        ),
        files=winner_files,
        notes=winner_notes,
        prompt=prompt,
    )
