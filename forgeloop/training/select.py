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
                        weights: Optional[RewardWeights] = None
                        ) -> tuple[int, RewardResult, list[RewardResult]]:
    """Score every candidate with the REAL verifier and pick the best.

    Ranking key: a passing candidate beats any failing one; ties break on total reward. Returns
    (best_index, best_result, all_results). The sandbox is reset to base afterward so the caller
    starts from a clean workspace (score_completion mutates it per candidate)."""
    results: list[RewardResult] = []
    for text in candidates:
        results.append(score_completion(task, text, sandbox, weights))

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


def produce_best_of_n(coder, task, context, prior_attempts, sandbox, n: int,
                      verifier_adapter: Optional[str] = None,
                      weights: Optional[RewardWeights] = None, log=None) -> CoderOutput:
    """Best-of-N drop-in for CoderAgent.produce, called by loop.py when --best-of-n N>1.

    Samples n completions, picks a winner (ORM ranking if `verifier_adapter` is given, else by
    running the real verifier), parses the winner, and returns a CoderOutput so the loop's normal
    materialize -> verify path is unchanged. Falls back to coder.produce() if nothing parses."""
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

    if verifier_adapter:
        # MODEL-grounded: rank by the ORM, DO NOT execute during ranking.
        scorer = VerifierScorer(verifier_adapter)
        ranked = best_of_n_model(scorer, prompt, parsed_texts)
        win_local = ranked[0][0]
        if log:
            log(f"  best-of-n: ORM ranked {len(parsed_texts)} candidate(s); "
                f"top P(pass)={ranked[0][1]:.3f}")
    else:
        # EXECUTION-grounded: apply each + run the real verifier, pick the best.
        best_index, best_result, _all = best_of_n_execution(task, sandbox, parsed_texts, weights)
        win_local = best_index if best_index >= 0 else 0
        if log:
            log(f"  best-of-n: executed {len(parsed_texts)} candidate(s); "
                f"best passed={best_result.passed} reward={best_result.total}")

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
