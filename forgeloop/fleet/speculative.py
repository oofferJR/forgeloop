"""Automatic speculative decoding — pick the draft model, size it, and say when it LOSES.

Speculative decoding is the largest single speed win available to a big model on a weak box, and it
is the one nobody turns on, because turning it on requires knowing which second model to download,
whether that model's tokenizer matches, whether it fits in the VRAM the first model did not take,
and how many tokens to let it propose. This module answers those four questions from data the fleet
already has, and — the part that matters more — refuses to answer them when the honest answer is
"do not bother".

**The mechanism, and why it pays on hardware like this one.** Decode at batch 1 is memory-bandwidth
bound, not compute bound: emitting one token reads every weight the token touches and does about two
floating-point operations per byte read, which idles the ALUs of any modern accelerator (see
:mod:`forgeloop.fleet.predict`, which builds its whole analytic model on this fact). The forward
pass is therefore priced in *bytes moved*, and a forward pass over a batch of ``k+1`` positions costs
almost exactly what a forward pass over one position costs — the weights are read once either way.

Speculative decoding turns that idle compute into tokens. A small **draft** model proposes ``k``
tokens cheaply; the large **target** model then verifies all ``k`` in ONE forward pass, comparing its
own distribution against the draft's at every position, and keeps the longest prefix that matches
(plus one token of its own, for free, from the last position it verified). One read of the big
weights yields several accepted tokens instead of one. Nothing about the target's output
distribution changes — the acceptance test is constructed so the result is distributed exactly as
the target alone would have produced. Speculation buys latency, never quality.

The arithmetic is short enough to state in full, and this module does nothing that is not derived
from it. With acceptance rate ``a`` (the probability the target accepts a given drafted token) and a
draft length ``k``, the expected number of tokens emitted per verification pass is::

    E[accepted] = 1 + a + a^2 + ... + a^k = (1 - a^(k+1)) / (1 - a)

(the leading ``1`` is the free token the target contributes at the end of the accepted prefix), and
the cost of one iteration, in units of one target forward pass, is::

    cost = 1 + k * r        where r = (one draft pass) / (one target pass)

so::

    speedup = E[accepted] / (1 + k * r)

Everything below is that formula plus honesty about its two inputs. ``r`` is arithmetic ForgeLoop
can actually do — it is a ratio of bytes-read-per-token, and the efficiency prior that makes the
absolute numbers in :mod:`forgeloop.fleet.predict` uncertain *cancels* in a ratio, which is why the
ratio is the more trustworthy half. ``a`` is not: it depends on how well the draft model's
distribution matches the target's on this user's prompts, and **ForgeLoop has never measured it, on
this machine or any other**. Every acceptance rate in this file is a named :class:`AcceptancePrior`
with a wide band, and every number derived from one comes back as a RANGE with a label saying so.
Published speedups for speculative decoding vary enormously by pairing, sampler and workload; a
single confident multiplier here would be a fabricated benchmark, which is the one thing this
repository does not forgive.

**The hard requirement is the tokenizer, and it is not negotiable.** Verification compares token
IDs. If the draft's vocabulary is not the target's vocabulary, ID 4711 does not mean the same thing
on both sides, and the pairing either produces garbage or is rejected outright when llama.cpp loads
it. :func:`compatible` therefore demands an exact vocabulary-size match, an architecture family
match, and — when the caller has read the GGUF metadata — a tokenizer-model match, and it returns
``False`` for anything it cannot verify. Refusing a good pair costs the user a speedup they did not
know they could have; accepting a bad one costs them a broken server. Those are not symmetric.

**Where the draft lives decides whether it is a win at all.** The draft is only "cheap" if its
weights are resident where the compute is. A draft evicted to host RAM while the target's hot path
runs on the GPU is not a small cost — it is a cost paid at an order of magnitude worse bandwidth,
``k`` times per iteration, and it can make the whole configuration slower than no speculation at
all. Worse, on a 6 GB card the draft's weights and its own KV cache compete for exactly the VRAM the
target needed: :func:`size_draft` will place the draft in host RAM before it will let it push a
single target byte out of the device, and :func:`should_speculate` then says no.

**Flag spellings are gated on the build's own ``--help``, never assumed.** The installed build
(llama.cpp b10588, CUDA) spells these ``-md``/``--spec-draft-model``, ``--spec-draft-n-max``,
``--spec-draft-n-min``, ``--spec-draft-p-min``, ``--spec-draft-override-tensor`` and
``--spec-draft-cpu-moe``. The previous generation's ``--draft-max`` / ``--draft-min`` spellings are
GONE on this build and exit with an error if passed, so this module emits only spellings a
capability set actually lists, and :data:`RETIRED_SPEC_FLAGS` records the dead ones so a test can
assert they are never produced. ``-md`` is the one spelling both generations share, which is why
:meth:`SpecConfig.apply_to_config` routes the draft path through
:attr:`~forgeloop.fleet.types.InferenceConfig.draft_model` (whose emission
:func:`forgeloop.fleet.runtimes.llamacpp.build_argv` already gates) and puts only the tuning knobs
in ``extra``.

**What is measured on this machine and what is not.** Measured, on the ForgeLoop development box
(RTX 2060 6 GB, 31.8 GB RAM with ~16.3 GiB available, NVMe): Qwen3-4B Q4_K_M fully on GPU at
27 tok/s, and Qwen3-Coder-30B-A3B-Instruct Q4_K_M with ``--n-cpu-moe 42 --no-mmap`` at 2.08 tok/s.
Those two numbers appear here only as calibration for a policy threshold, and they are the only
measurements this module cites. Not measured, anywhere, by anyone in this repository: any acceptance rate, any
speculative speedup, and any draft-length sweep. Those are priors, they are named, and they say so
in their own output.

Pure stdlib, no I/O at import, deterministic. The two functions that *can* touch the disk
(:func:`default_local_lookup`, :func:`default_profile_lookup`) do so only when called and only as
the default for an injected seam, so the whole module is exercisable offline with fakes.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from forgeloop.fleet import cache as fleet_cache
from forgeloop.fleet import inspect as fleet_inspect
from forgeloop.fleet import memory as fleet_memory
from forgeloop.fleet import predict as fleet_predict
from forgeloop.fleet.types import (
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelProfile,
)
from forgeloop.fleet.util import MIB, clamp, fmt_bytes, fmt_tps

# =================================================================================================
# Flag vocabulary — VERIFIED against the installed build, and the graveyard of what it removed
# =================================================================================================

#: The draft-model flag, in the order this module prefers to see it spelled. ``-md`` first because
#: it is the ONE spelling that survived the rename and is therefore accepted by both the current
#: build and every older one; ``--spec-draft-model`` is the current long form and
#: ``--model-draft`` / ``--draft-model`` are the older long forms, kept here purely so a caller
#: probing an older build can still find a spelling it accepts. Emission is always gated on the
#: build's own ``--help``: an entry in this tuple is a spelling we would *accept*, never one we
#: assume exists.
DRAFT_MODEL_SPELLINGS: Tuple[str, ...] = (
    "-md", "--spec-draft-model", "--model-draft", "--draft-model",
)

#: Draft-length ceiling: how many tokens the draft may propose before the target verifies. Verified
#: present on llama.cpp b10588 (CUDA), the build installed on this machine.
FLAG_N_MAX: str = "--spec-draft-n-max"

#: Draft-length floor. Verified present on b10588.
FLAG_N_MIN: str = "--spec-draft-n-min"

#: Probability floor below which the draft stops proposing. Verified present on b10588.
FLAG_P_MIN: str = "--spec-draft-p-min"

#: Per-tensor placement override for the DRAFT model (the draft's own ``-ot``). Verified present on
#: b10588. ForgeLoop never emits it: it only matters for a draft big enough to need splitting, and a
#: draft big enough to need splitting has already failed :func:`should_speculate`.
FLAG_DRAFT_OVERRIDE_TENSOR: str = "--spec-draft-override-tensor"

#: Expert-offload switch for a mixture-of-experts DRAFT model. Verified present on b10588. Also
#: never emitted, for the same reason plus one more: a MoE draft's whole appeal is capacity, and
#: capacity is not what a draft model is for — see :func:`_moe_draft_note`.
FLAG_DRAFT_CPU_MOE: str = "--spec-draft-cpu-moe"

#: Every speculative-decoding tuning flag this module is willing to emit, in emission order.
#: Deliberately short. Each one is gated on the capability set before it reaches an argv.
SPEC_FLAGS: Tuple[str, ...] = (FLAG_N_MAX, FLAG_N_MIN, FLAG_P_MIN)

#: Spellings from the PREVIOUS generation of llama.cpp's speculative flags, which this module must
#: never produce.
#:
#: The verified fact: on the installed build (b10588) ``--draft-max`` and ``--draft-min`` are GONE,
#: and passing one is a hard argument error rather than a warning — the server never starts. The
#: remaining entries are same-generation spellings listed for symmetry; ForgeLoop makes no claim
#: about whether this build ever accepted them, only that it will not emit them.
#:
#: Listed rather than merely omitted, because an omission is not something a test can check. The
#: failure this guards is a rename resurfacing in a copied line six months from now, and the only
#: way to fail that build is to name the dead spellings and assert their absence — which
#: ``tests/test_fleet_speculative.py`` does, over the emitted flags AND over this module's source.
RETIRED_SPEC_FLAGS: Tuple[str, ...] = (
    "--draft", "--draft-n", "--draft-max", "--draft-min", "--draft-p-min",
)

# =================================================================================================
# Policy constants — thresholds and priors, none of them measurements
# =================================================================================================

#: Decode rate at or above which ForgeLoop declines to speculate at all, in tokens/second.
#:
#: A POLICY threshold, not a measurement and not a cliff. Above roughly this rate a model already
#: outruns a human reader, and speculative decoding is not free: it is a second model file on disk,
#: a second set of weights in VRAM, a second failure mode at load time, and a configuration the user
#: has to understand when something goes wrong. For calibration only, the two figures this
#: repository actually measured on the development box: Qwen3-4B Q4_K_M fully on GPU reached
#: 27 tok/s (comfortably above this line — leave it alone), and Qwen3-Coder-30B-A3B-Instruct Q4_K_M
#: with ``--n-cpu-moe 42 --no-mmap`` reached 2.08 tok/s (far below it — this is the case speculation
#: exists for). The threshold itself was chosen by ForgeLoop and derived from neither.
FAST_ENOUGH_TPS: float = 20.0

#: Optimistic-end speedup a pairing must clear before ForgeLoop recommends it.
#:
#: A POLICY threshold. A predicted 5% gain is indistinguishable from run-to-run variance on a
#: machine that is also running a browser, and it does not pay for the complexity above. Applied to
#: the TOP of the predicted range, so the question it asks is "could this ever be worth it?" — a
#: pairing that cannot clear it even under the most favourable acceptance rate in its band is
#: refused outright.
MIN_WORTHWHILE_SPEEDUP: float = 1.15

#: Acceptance rate below which ForgeLoop will not speculate regardless of the arithmetic.
#:
#: A POLICY floor over a PRIOR, which is a stack of two uncertain things and is treated as such: it
#: exists to refuse pairings whose acceptance we have no positive reason to believe in (a different
#: model lineage, a different finetune with a different output style), not to make a fine
#: distinction between 0.55 and 0.60. Nothing was measured to choose it.
ACCEPTANCE_FLOOR: float = 0.40

#: Half-width of the band placed around a bare acceptance number a caller passes in.
#:
#: A POLICY width, and emphatically NOT an error bar — no distribution was estimated and no samples
#: exist to estimate one from. It is a deliberately wide, symmetric admission of ignorance, so that
#: a caller who says "assume 0.7" gets 0.55-0.85 back instead of a single number that would read as
#: a measurement.
ACCEPTANCE_BAND_HALF_WIDTH: float = 0.15

#: Largest draft length :func:`size_draft` will choose. The formula's returns diminish fast — each
#: extra drafted token is accepted only with probability ``a^i`` but is paid for unconditionally —
#: and a long draft also multiplies the draft's KV cache. A ceiling keeps a high-acceptance prior
#: from producing an absurd proposal length that has never been tried on this machine.
N_MAX_CEILING: int = 8

#: Smallest draft length worth configuring. Proposing zero tokens is ordinary decoding.
N_MAX_FLOOR: int = 1

#: Value emitted for ``--spec-draft-n-min``. One, not zero: one drafted token is the smallest unit
#: that can be accepted, and ``1`` is unambiguously in range on every build that accepts the flag,
#: whereas ``0`` may or may not be, depending on vintage. ForgeLoop has measured nothing about this
#: knob; it is set explicitly so the launch is reproducible rather than dependent on a build default
#: that has changed before.
N_MIN_DEFAULT: int = 1

#: Value emitted for ``--spec-draft-p-min``: the draft stops proposing once its own top-token
#: probability falls below this. A middling starting point, not a tuned one — ForgeLoop has measured
#: nothing about this knob either. It is emitted rather than left to the build's default for the
#: same reproducibility reason as :data:`N_MIN_DEFAULT`.
P_MIN_DEFAULT: float = 0.75

#: Stand-in for "every layer of the draft" when the draft's own layer count is unknown. Used only
#: to fill :attr:`SpecConfig.draft_gpu_layers`, which is a RECORD of what the VRAM budget assumed —
#: no draft-specific offload flag appears in this build's verified flag list, so ForgeLoop does not
#: emit one and cannot force the placement. See :func:`size_draft` for what that does and does not
#: guarantee.
DRAFT_GPU_LAYERS_ALL: int = 999

#: VRAM kept free above the draft's own weights and KV cache before the draft is allowed onto the
#: device. A POLICY margin: the draft brings a compute buffer and allocator slack that this module
#: does not model, and a draft that exactly fills the remaining headroom is a draft that turns a
#: working target into an out-of-memory failure at load time. Erring here costs a slower draft;
#: erring the other way costs a server that does not start.
DRAFT_VRAM_MARGIN_BYTES: int = 256 * MIB

#: Largest draft ForgeLoop will consider, as a fraction of the target's ACTIVE parameters.
#:
#: A cheap PRE-FILTER over parameter counts, deliberately generous, and it is not the decision. A
#: draft half the target's active size that sits in VRAM while the target streams its experts from
#: host RAM is a genuine win — the bandwidths differ by an order of magnitude and the parameter
#: ratio says nothing about that — so this only removes candidates that cannot win under ANY
#: residency, and exists to keep obviously-hopeless rows out of a loop that touches the disk. The
#: real gate is the byte-and-bandwidth arithmetic in :func:`predicted_speedup`. Note that for a
#: mixture-of-experts target the active count is small by construction, so a "small" dense draft can
#: easily exceed it: Qwen3-4B is 4.0B active against Qwen3-30B-A3B's 3.3B.
DRAFT_ACTIVE_FRACTION_MAX: float = 0.60


# =================================================================================================
# Acceptance priors — the one number nobody here has measured
# =================================================================================================
@dataclass(frozen=True)
class AcceptancePrior:
    """A believed acceptance rate for one class of target/draft pairing, with its band and basis.

    ``rate`` is the central value, ``low``/``high`` the band ForgeLoop is willing to quote around
    it, and ``measured`` is False on every instance in this file and is expected to stay False until
    somebody runs a real acceptance measurement on real prompts and records it. The band is what
    makes the record honest: it is not a confidence interval (no samples, no distribution, nothing
    to be confident about), it is the width of our ignorance, and it is wide on purpose so that
    :func:`predicted_speedup` cannot return something that reads like a measurement.

    ``basis`` is prose the user sees. It must say where the number came from, and for every prior
    defined here the answer is "ForgeLoop chose it"."""

    name: str
    rate: float
    low: float
    high: float
    basis: str
    measured: bool = False

    def __post_init__(self) -> None:
        """Reject a prior that could be mistaken for a measurement or that breaks the arithmetic.

        Three validations, each guarding a different failure. A rate outside ``[0, 1)`` is either
        nonsense or exactly 1.0, which divides by zero in :func:`expected_accepted` and would in any
        case be claiming the draft IS the target. A degenerate band (``low == high``) is the one
        that matters most: it would let an unmeasured number come out of :func:`predicted_speedup`
        as a single confident multiplier, which is the exact thing this module exists not to do. And
        a rate outside its own band means the record disagrees with itself."""
        for label, value in (("rate", self.rate), ("low", self.low), ("high", self.high)):
            if not (0.0 <= float(value) < 1.0):
                raise FleetError(
                    f"AcceptancePrior({self.name!r}): {label} must be in [0, 1), got {value!r} "
                    f"(an acceptance rate of exactly 1.0 would make the speedup formula divide by "
                    f"zero and would be claiming the draft is the target)"
                )
        if not (self.low < self.high):
            raise FleetError(
                f"AcceptancePrior({self.name!r}): low must be strictly below high (got "
                f"{self.low!r} and {self.high!r}); a degenerate band would let an unmeasured "
                f"number be reported as a single confident value"
            )
        if not (self.low <= self.rate <= self.high):
            raise FleetError(
                f"AcceptancePrior({self.name!r}): rate {self.rate!r} must lie inside its own band "
                f"[{self.low!r}, {self.high!r}]"
            )

    @property
    def label(self) -> str:
        """``"0.55-0.85 (prior 'same_lineage_same_tune', NOT measured)"`` — for output text."""
        state = "measured" if self.measured else "NOT measured"
        return f"{self.low:.2f}-{self.high:.2f} (prior {self.name!r}, {state})"


#: Same model lineage, same finetune style, same publisher — the case speculative decoding is
#: designed for (a 30B and a 0.6B released together, trained on the same data, sharing a tokenizer).
#: A ForgeLoop PRIOR and nothing else: no acceptance rate has been measured by this repository, on
#: this machine or any other. Published results for pairings of this shape span a wide range
#: depending on the sampler, the temperature and the workload, and this band is chosen wide to
#: reflect that rather than to summarise it.
SAME_LINEAGE_SAME_TUNE = AcceptancePrior(
    name="same_lineage_same_tune",
    rate=0.70, low=0.55, high=0.85,
    basis=("same lineage, same finetune style, same publisher — the pairing speculative decoding "
           "is designed around. A ForgeLoop prior, never measured here; the band is wide because "
           "the real rate depends on the prompt distribution and the sampler, neither of which is "
           "known at plan time."),
)

#: Same lineage and same tokenizer, but a different finetune (a coder variant drafting for a general
#: one, a base model drafting for an instruct one, or a third-party republish). The distributions
#: are related but were pulled apart by different post-training, so more proposals get rejected. A
#: ForgeLoop PRIOR; the band is wider than the one above because we are less sure, not because
#: anything was sampled.
SAME_LINEAGE_MIXED_TUNE = AcceptancePrior(
    name="same_lineage_mixed_tune",
    rate=0.50, low=0.30, high=0.70,
    basis=("same lineage and tokenizer but a different finetune (coder vs general, base vs "
           "instruct, or a third-party republish): related distributions pulled apart by different "
           "post-training. A ForgeLoop prior, never measured here, and deliberately wide."),
)

#: Compatible tokenizer, unrelated lineage. Sits below :data:`ACCEPTANCE_FLOOR` on purpose: this is
#: the class of pairing :func:`should_speculate` exists to refuse, and the prior is the mechanism by
#: which it refuses. A ForgeLoop PRIOR.
CROSS_LINEAGE = AcceptancePrior(
    name="cross_lineage",
    rate=0.30, low=0.10, high=0.55,
    basis=("the tokenizer matches but the models are from different lineages, so there is no "
           "positive reason to expect their next-token distributions to agree. A ForgeLoop prior, "
           "never measured here; it sits below the acceptance floor so this class is refused."),
)

#: Every prior in this module, keyed by name, so a CLI or a test can enumerate them rather than
#: hard-coding the set. Sorted iteration is the caller's job; the mapping is small and fixed.
ACCEPTANCE_PRIORS: Dict[str, AcceptancePrior] = {
    p.name: p for p in (SAME_LINEAGE_SAME_TUNE, SAME_LINEAGE_MIXED_TUNE, CROSS_LINEAGE)
}


def acceptance_band(value: Any) -> AcceptancePrior:
    """Coerce a prior, a name, or a bare float into an :class:`AcceptancePrior`.

    A bare float is the interesting case: a caller who writes ``acceptance=0.7`` means "assume 0.7",
    and returning that as a point estimate would launder an assumption into a number. It is wrapped
    in a band of +/- :data:`ACCEPTANCE_BAND_HALF_WIDTH` and named ``"caller_supplied"``, so every
    downstream string still says the rate was assumed and still quotes a range."""
    if isinstance(value, AcceptancePrior):
        return value
    if isinstance(value, str):
        prior = ACCEPTANCE_PRIORS.get(value.strip().lower())
        if prior is None:
            raise FleetError(
                f"speculative: unknown acceptance prior {value!r} (known: "
                f"{', '.join(sorted(ACCEPTANCE_PRIORS))})"
            )
        return prior
    try:
        rate = float(value)
    except (TypeError, ValueError) as exc:
        raise FleetError(
            f"speculative: acceptance must be an AcceptancePrior, a prior name, or a number in "
            f"[0, 1) — got {value!r}"
        ) from exc
    half = ACCEPTANCE_BAND_HALF_WIDTH
    rate = clamp(rate, 0.0, 0.98)
    return AcceptancePrior(
        name="caller_supplied",
        rate=rate,
        low=clamp(rate - half, 0.0, 0.97),
        high=clamp(rate + half, 0.01, 0.98),
        basis=(f"acceptance rate {rate:.2f} supplied by the caller and banded by +/-{half:.2f}. "
               f"ForgeLoop did not measure it and does not know where it came from."),
    )


# =================================================================================================
# Names, families and lineages — deterministic string rules, stated so they can be argued with
# =================================================================================================

#: A parameter-count token in a model name: ``30b``, ``0.6b``, ``a3b`` (the MoE active-count
#: convention), ``8x7b``. Anchored, so ``coder`` and ``base`` never match.
_SIZE_TOKEN = re.compile(r"^(?:a?\d+(?:\.\d+)?[bm]|\d+x\d+(?:\.\d+)?b)$")

#: A pure version token that belongs to the lineage rather than to the variant: ``3.1``, ``2``,
#: ``0.3``. ``qwen3`` carries its version inside the brand token and is handled by that.
_VERSION_TOKEN = re.compile(r"^\d+(?:\.\d+)*$")

#: Tokens that describe the finetune's ROLE rather than its subject matter. Used to decide whether
#: two models were post-trained for the same job, which is the strongest cheap signal available for
#: whether their output distributions resemble each other.
_ROLE_TOKENS: Tuple[str, ...] = ("instruct", "instruction", "chat", "it", "sft", "rl", "dpo")

#: Tokens that are packaging noise, not identity. Stripped before family extraction so that
#: ``Qwen3-4B-GGUF`` and ``Qwen3-4B`` produce the same family.
_NOISE_TOKENS: Tuple[str, ...] = (
    "gguf", "hf", "quantized", "quants", "imatrix", "i1", "static", "gptq", "awq", "mlx",
)

#: Quantization tokens, stripped for the same reason as :data:`_NOISE_TOKENS`.
_QUANT_TOKEN = re.compile(r"^(?:iq|q)\d(?:[_-][a-z0-9]+)*$|^(?:f16|bf16|f32|fp16|fp8)$")


def name_tokens(text: str) -> Tuple[str, ...]:
    """Split a repo id or model name into lowercase identity tokens.

    Splits on ``-``, ``_`` and whitespace but NOT on ``.``, because ``qwen2.5`` and ``llama-3.1``
    keep their version in a dotted token and splitting it would merge two lineages that ship
    different tokenizers. The organisation prefix of a repo id is dropped (it is the publisher, and
    :func:`publisher_of` reads it separately), a ``.gguf`` suffix is removed, and packaging and
    quantization tokens are dropped so that ``bartowski/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf`` and
    ``Qwen/Qwen3-4B`` agree about what model this is."""
    raw = str(text or "").strip().replace("\\", "/")
    raw = raw.rsplit("/", 1)[-1]
    if raw.lower().endswith(".gguf"):
        raw = raw[: -len(".gguf")]
    tokens = [t for t in re.split(r"[-_\s]+", raw.lower()) if t]
    out: List[str] = []
    for token in tokens:
        if token in _NOISE_TOKENS or _QUANT_TOKEN.match(token):
            continue
        out.append(token)
    return tuple(out)


def publisher_of(repo_id: str) -> str:
    """The Hub organisation that published a repo, lowercased; ``""`` when there is no prefix.

    A WEAK identity signal and treated as one everywhere it is used. The account that publishes a
    GGUF is very often a quantizer (``bartowski``, ``unsloth``) rather than the model's author, so
    two files from the same lineage routinely have different publishers and two files from the same
    publisher are routinely unrelated. It earns last place in the ranking and nothing else."""
    text = str(repo_id or "").strip().strip("/")
    return text.split("/", 1)[0].lower() if "/" in text else ""


def family_key(text: str) -> str:
    """The catalog-style family of a model name: everything before the first size token.

    ``Qwen/Qwen3-Coder-30B-A3B-Instruct`` -> ``"qwen3-coder"``; ``Qwen/Qwen3-4B`` -> ``"qwen3"``;
    ``meta-llama/Llama-3.1-8B-Instruct`` -> ``"llama-3.1"``. Role tokens (``instruct``, ``chat``)
    are excluded because they describe the finetune, not the family.

    This is a naming heuristic and it is only used to SEARCH — to decide which repos are worth
    considering as siblings. Nothing about compatibility rests on it; :func:`compatible` reads
    vocabulary and architecture out of the actual files."""
    parts: List[str] = []
    for token in name_tokens(text):
        if _SIZE_TOKEN.match(token):
            break
        if token in _ROLE_TOKENS:
            continue
        parts.append(token)
    return "-".join(parts)


def lineage_key(text: str) -> str:
    """The tokenizer-generation key: the brand token plus a following bare version, if any.

    ``"qwen3-coder"`` -> ``"qwen3"``; ``"llama-3.1"`` -> ``"llama-3.1"``; ``"qwen2.5-coder"`` ->
    ``"qwen2.5"``. Looser than :func:`family_key` because a coder variant and a general variant of
    the same generation normally ship the same tokenizer, so both are worth *considering* — while
    still separating ``qwen2.5`` from ``qwen3``, which do not.

    Also a search heuristic. The verification is still :func:`compatible`."""
    family = family_key(text)
    if not family:
        return ""
    parts = family.split("-")
    key = [parts[0]]
    if len(parts) > 1 and _VERSION_TOKEN.match(parts[1]):
        key.append(parts[1])
    return "-".join(key)


def role_of(text: str) -> str:
    """``"instruct"`` when the name advertises instruction/chat post-training, else ``"base"``.

    A base model and an instruct model of the same lineage share a tokenizer but not an output
    style, so they draft for each other worse than two instruct models do. This is the cheapest
    honest signal for that, and it is only ever used to CHOOSE A PRIOR, never to claim a rate.

    Known limitation, and it errs the safe way: a model that IS instruction-tuned but does not say
    so in its name (``Qwen3-0.6B`` is one) reads as ``"base"`` here, which downgrades the pairing to
    the wider, lower prior. That costs an opportunity, not a broken server."""
    tokens = set(name_tokens(text))
    return "instruct" if tokens.intersection(_ROLE_TOKENS) else "base"


def variant_of(text: str) -> str:
    """The subject-matter variant inside a family: ``"coder"`` for ``qwen3-coder``, ``""`` for
    ``qwen3``. Used, like :func:`role_of`, only to pick which acceptance prior applies."""
    family = family_key(text)
    lineage = lineage_key(text)
    if family == lineage:
        return ""
    rest = family[len(lineage):].strip("-") if family.startswith(lineage) else family
    return rest


def architecture_family(architecture: str) -> str:
    """Collapse a GGUF ``general.architecture`` to the family that determines its tokenizer.

    ``qwen3moe`` -> ``qwen3``, ``qwen3`` -> ``qwen3``, ``llama`` -> ``llama``. The MoE suffix is
    stripped because a mixture-of-experts model and its dense sibling of the same generation are the
    same model family with a different feed-forward block — Qwen3-30B-A3B (``qwen3moe``) and
    Qwen3-0.6B (``qwen3``) really do share a vocabulary, and requiring the architecture strings to
    be equal would refuse the single most useful pairing there is.

    What is NOT collapsed: the generation digit. ``qwen2`` and ``qwen3`` stay different, because
    they are, and their vocabularies differ."""
    text = re.sub(r"[^a-z0-9]+", "", str(architecture or "").lower())
    for suffix in ("moe", "for causallm"):
        if text.endswith(suffix) and len(text) > len(suffix):
            text = text[: -len(suffix)]
    return text


def _model_label(profile: Optional[ModelProfile], fallback: str = "model") -> str:
    """A short human name for a profile, for error and reason strings."""
    if profile is None:
        return fallback
    return str(profile.name or profile.repo_id or fallback)


# =================================================================================================
# Compatibility — the hard gate, and the only one that can produce a broken server
# =================================================================================================
def compatible(
    target: ModelProfile,
    draft: ModelProfile,
    *,
    target_tokenizer: str = "",
    draft_tokenizer: str = "",
) -> Tuple[bool, str]:
    """Can ``draft`` legally act as a draft model for ``target``? ``(ok, reason)``.

    **The hard requirement is a shared tokenizer.** Verification in speculative decoding compares
    TOKEN IDS: the target re-scores the exact ids the draft emitted and accepts a prefix of them. If
    the two models do not agree on what id 4711 means, the accepted prefix is nonsense and the
    server either emits garbage or refuses the pair at load time. There is no partial credit and no
    graceful degradation, which is why this function is a gate and not a score.

    Three things are checked, in the order that makes the failure message most useful:

    1. **Provenance.** A profile whose ``source`` is ``"heuristic"`` had its fields inferred from a
       filename and a file size. Its ``vocab_size`` is not evidence of anything, and comparing two
       guesses would produce a confident answer built out of nothing. Refused.
    2. **Vocabulary size**, exactly equal, both non-zero. This is the tokenizer test we can actually
       perform from metadata. llama.cpp performs its own, stricter check when it loads the pair —
       that check is the authority, and this one exists to avoid proposing a pairing that will fail
       it, not to reproduce it.
    3. **Architecture family** (see :func:`architecture_family`), so ``qwen3moe`` may draft with
       ``qwen3`` but ``qwen2`` may not draft with ``qwen3``. Plus the GGUF ``tokenizer.ggml.model``
       string when the caller has read it from both files, which is the most direct evidence
       available and is checked when present.

    **An unverifiable pair returns False.** Not "probably fine", not True with a caveat. The two
    errors are not symmetric: refusing a good pairing costs a speedup the user never knew about,
    while accepting a bad one costs a server that starts and then produces garbage, which is the
    single hardest kind of failure to attribute. Every refusal names what was missing, so a caller
    that CAN resolve the missing fact (by reading the GGUF header — see
    :func:`default_profile_lookup`) knows exactly what to go and read."""
    if not isinstance(target, ModelProfile) or not isinstance(draft, ModelProfile):
        return False, ("both sides must be ModelProfile records; a draft model cannot be verified "
                       "from a bare name")

    t_label = _model_label(target, "target")
    d_label = _model_label(draft, "draft")

    for label, profile in (("target", target), ("draft", draft)):
        if str(profile.source or "") == "heuristic":
            return False, (
                f"the {label} profile for {_model_label(profile, label)!r} was inferred from its "
                f"name, not read from the file (source='heuristic'), so its vocabulary size is a "
                f"guess. ForgeLoop will not pair a draft model on a guessed tokenizer: read the "
                f"GGUF header first (forgeloop.fleet.inspect.profile_from_gguf) and try again"
            )

    t_vocab, d_vocab = int(target.vocab_size), int(draft.vocab_size)
    if t_vocab <= 0 or d_vocab <= 0:
        missing = t_label if t_vocab <= 0 else d_label
        return False, (
            f"vocabulary size is unknown for {missing!r} (0), and a matching tokenizer is the one "
            f"hard requirement for speculative decoding — an unverifiable pairing is refused "
            f"because a wrong one produces garbage rather than an error"
        )
    if t_vocab != d_vocab:
        return False, (
            f"tokenizer mismatch: {t_label!r} has a {t_vocab}-token vocabulary and {d_label!r} has "
            f"{d_vocab}. Speculative decoding verifies token IDs, so the two models must share a "
            f"vocabulary exactly; this pair would emit garbage or be rejected by llama.cpp at load"
        )

    t_arch = architecture_family(target.architecture)
    d_arch = architecture_family(draft.architecture)
    if t_arch and d_arch and t_arch != d_arch:
        return False, (
            f"architecture family mismatch: {t_label!r} is {target.architecture!r} (family "
            f"{t_arch!r}) and {d_label!r} is {draft.architecture!r} (family {d_arch!r}). The "
            f"vocabulary sizes happen to agree, which is not the same as the tokenizers agreeing"
        )
    if not t_arch or not d_arch:
        unknown = t_label if not t_arch else d_label
        return False, (
            f"architecture is unknown for {unknown!r}, so the vocabulary match cannot be "
            f"corroborated. ForgeLoop refuses an unverifiable draft pairing"
        )

    t_tok = str(target_tokenizer or "").strip().lower()
    d_tok = str(draft_tokenizer or "").strip().lower()
    if t_tok and d_tok and t_tok != d_tok:
        return False, (
            f"tokenizer model mismatch: {t_label!r} declares tokenizer.ggml.model={t_tok!r} and "
            f"{d_label!r} declares {d_tok!r}. Equal vocabulary sizes with different tokenizer "
            f"models is exactly the pairing that loads and then produces nonsense"
        )

    evidence = [f"vocabulary {t_vocab} matches", f"architecture family {t_arch!r} matches"]
    if t_tok and d_tok:
        evidence.append(f"tokenizer model {t_tok!r} matches")
    else:
        evidence.append("tokenizer model string was not available on both sides (vocabulary size "
                        "and architecture family are the evidence used)")
    return True, (
        f"{d_label!r} can draft for {t_label!r}: " + "; ".join(evidence) +
        ". llama.cpp performs its own compatibility check when it loads the pair and that check is "
        "the authority"
    )


# =================================================================================================
# Candidate discovery
# =================================================================================================
@dataclass(frozen=True)
class ModelFacts:
    """A resolved profile plus the tokenizer string that goes with it.

    Exists because the two facts :func:`compatible` needs come from the same read of the same GGUF
    header but live in different places: :class:`~forgeloop.fleet.types.ModelProfile` has no
    tokenizer field (it is the shared cross-stage contract and this module does not get to change
    it), while ``tokenizer.ggml.model`` sits in the header next to everything else. Bundling them
    keeps the injected resolver a single callable instead of two that could disagree."""

    profile: ModelProfile
    tokenizer: str = ""

    @classmethod
    def from_gguf_path(cls, path: str, repo_id: str = "") -> Optional["ModelFacts"]:
        """Read a local GGUF header and build the facts, or ``None`` if anything at all goes wrong.

        Every failure is a miss, never an exception: an unreadable file, a truncated download, a
        file that is not a GGUF, a permission error. A draft model we cannot read is simply a draft
        model we will not use, and turning that into a raised error would take down a planning run
        over a stray file in a cache directory."""
        try:
            from forgeloop.fleet import gguf as fleet_gguf

            header = fleet_gguf.read_header(path)
            try:
                size: Optional[int] = Path(path).stat().st_size
            except OSError:
                size = None
            profile = fleet_inspect.profile_from_gguf(header, repo_id=repo_id, file_size=size)
            tokenizer = str(header.get("tokenizer.ggml.model") or "")
            return cls(profile=profile, tokenizer=tokenizer)
        except Exception:  # noqa: BLE001 - an unreadable candidate is a miss, never a failure
            return None


#: ``repo_id -> local GGUF path or None``. Injected so the whole module is testable with no disk.
LocalLookup = Callable[[str], Optional[str]]

#: ``(repo_id, local_path_or_empty) -> ModelFacts or None``. Injected for the same reason. A caller
#: that wants to verify a draft it has NOT downloaded can build one of these on
#: :func:`forgeloop.fleet.gguf.read_header_from_url`, which reads a few MiB over a range request;
#: this module does not do that itself because it must never make a network call as a side effect
#: of planning.
ProfileLookup = Callable[[str, str], Optional[ModelFacts]]


def default_local_lookup(repo_id: str) -> Optional[str]:
    """Find an already-downloaded GGUF for ``repo_id`` on this disk, or ``None``. Never networks.

    Looks in the two places :mod:`forgeloop.fleet.cache` knows about — the huggingface_hub cache and
    the fleet's own model directory — and returns the first ``.gguf`` in a deterministic order,
    preferring a single-file model and then the FIRST shard of a sharded one (llama.cpp is handed
    shard 1 and finds the rest by name in the same directory). Every failure is a miss.

    This is the default for the ``local`` seam of :func:`find_draft`; tests inject their own."""
    repo = str(repo_id or "").strip()
    if not repo:
        return None
    try:
        directories: List[Path] = []
        try:
            directories.extend(Path(p) for p in fleet_cache.hf_snapshot_dirs(repo))
        except Exception:  # noqa: BLE001
            pass
        try:
            directories.append(fleet_cache.models_dir() / fleet_cache.hf_repo_dirname(repo))
        except Exception:  # noqa: BLE001
            pass
        found: List[str] = []
        for directory in directories:
            try:
                if not directory.is_dir():
                    continue
                for entry in sorted(directory.rglob("*.gguf")):
                    if entry.is_file():
                        found.append(str(entry))
            except OSError:
                continue
        if not found:
            return None
        shard = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
        singles = [p for p in found if not shard.search(p)]
        firsts = [p for p in found if re.search(r"-00001-of-\d{5}\.gguf$", p, re.IGNORECASE)]
        pool = singles or firsts or found
        return sorted(pool)[0]
    except Exception:  # noqa: BLE001
        return None


def default_profile_lookup(repo_id: str, path: str) -> Optional[ModelFacts]:
    """Resolve facts for a candidate that is ALREADY on this disk. Never networks.

    Deliberately refuses to resolve a candidate with no local path. Verifying a tokenizer for a file
    we have not downloaded requires reading its header over the network, and a planning function
    that silently makes HTTP requests is a planning function that hangs on an offline machine. A
    caller who wants that behaviour passes its own :data:`ProfileLookup`."""
    if not str(path or "").strip():
        return None
    return ModelFacts.from_gguf_path(str(path), repo_id=str(repo_id or ""))


@dataclass(frozen=True)
class DraftCandidate:
    """One possible draft model, with the verdict on whether it may be used and why.

    ``compatible`` is the output of :func:`compatible` for this candidate against the target, and
    ``reason`` is that function's explanation — kept even for accepted candidates, because "why is
    ForgeLoop proposing THIS one" is a question a user asks about a feature that downloads a second
    model.

    ``local_path`` is non-empty only when the file is already on this disk, and that fact outranks
    size in the ranking: a draft you must download first is a worse deal than a slightly larger one
    you already have, since the download is minutes of wall clock against a speedup measured in
    percent.

    ``weights_bytes`` is a real file size when the candidate is local and an estimate otherwise;
    ``profile`` is ``None`` when nothing could be resolved, which is exactly when ``compatible`` is
    False."""

    repo_id: str
    filename: str = ""
    local_path: str = ""
    params_total: int = 0
    params_active: int = 0
    weights_bytes: int = 0
    publisher: str = ""
    family: str = ""
    lineage: str = ""
    role: str = ""
    variant: str = ""
    tokenizer: str = ""
    compatible: bool = False
    reason: str = ""
    source: str = "catalog"
    profile: Optional[ModelProfile] = None

    #: The TARGET's publisher and post-training role, stamped on by :func:`survey_drafts` so
    #: :meth:`sort_key` can express "same publisher / same kind of finetune as the target" without
    #: the target having to be threaded into it. Not part of the candidate's own identity, which is
    #: why they sit last.
    target_publisher: str = ""
    target_role: str = ""

    @property
    def is_local(self) -> bool:
        """True when the file is already on this disk and no download is required."""
        return bool(str(self.local_path or "").strip())

    def sort_key(self) -> Tuple[int, int, int, int, int, str]:
        """Ranking key, ascending: ``(incompatible, not-local, size, role, publisher, id)``.

        Each position is where it is for a reason, worst-consequence first.

        * **Compatible** — an incompatible draft is not a worse option, it is not an option.
        * **Already local** — a download is a real cost the user pays in minutes of wall clock,
          before seeing any benefit at all, against a speedup difference measured in percent.
        * **Small** — a smaller draft is a cheaper draft, and cheapness is the entire mechanism.
        * **Same post-training role** — this is what turns "the smallest sibling" into "the
          smallest *instruct* sibling": a base model and an instruct model share a tokenizer but
          not an output style, so the instruct one drafts better for an instruct target. It sits
          below size because it moves the acceptance rate (a prior) while size moves the cost
          (arithmetic), and arithmetic outranks a prior.
        * **Same publisher** — last, because it is the weakest signal here: the account publishing
          a GGUF is very often a quantizer rather than the model's author (see :func:`publisher_of`).

        The repo id is the final tiebreak so the ranking is TOTAL and the output is byte-identical
        across runs."""
        unknown_size = 1 << 62
        size = int(self.params_total) if int(self.params_total) > 0 else unknown_size
        return (
            0 if self.compatible else 1,
            0 if self.is_local else 1,
            size,
            0 if self.target_role and self.role == self.target_role else 1,
            0 if self.publisher and self.publisher == self.target_publisher else 1,
            str(self.repo_id).lower(),
        )

    def describe(self) -> str:
        """One line for a user: what it is, whether it is here, and how big."""
        where = "already downloaded" if self.is_local else "would need downloading"
        size = fmt_bytes(self.weights_bytes) if self.weights_bytes > 0 else "size unknown"
        return f"{self.repo_id} ({size}, {where})"


def survey_drafts(
    target: ModelProfile,
    *,
    hub: Any = None,
    catalog: Any = None,
    local_only: bool = False,
    local: Optional[LocalLookup] = None,
    profile_for: Optional[ProfileLookup] = None,
    target_tokenizer: str = "",
    hub_limit: int = 20,
) -> List[DraftCandidate]:
    """Every candidate considered, WITH its verdict — including the ones that were refused.

    :func:`find_draft` is this function filtered to the usable candidates. This one exists because
    "ForgeLoop found no draft model" is a useless thing to print when the truth is "it found three
    and could not verify the tokenizer of any of them without downloading them first". The refusals
    carry :func:`compatible`'s reason, which names what would have to be read to change the verdict.

    Sources, in order, all of them optional and all of them injected:

    * ``catalog`` — a :class:`~forgeloop.fleet.catalog.Catalog` (or anything with ``all()``
      returning rows that have ``id``/``hf_repo``/``gguf_repos``/``params_total``/``family``). The
      shipped catalog is the fleet's curated list and is the first place to look for a sibling.
    * ``hub`` — a :class:`~forgeloop.fleet.hub.HubClient` (or anything with ``search_models``).
      Consulted only when ``local_only`` is False, and any :class:`Exception` from it is swallowed:
      an offline machine planning a local model must not fail because a search timed out.

    Candidates smaller than the target and in the same lineage are considered; the target itself is
    excluded (a model cannot draft for itself), as is anything not strictly smaller — a draft that
    is not much cheaper than the target cannot pay for the extra forward passes, and
    :data:`DRAFT_ACTIVE_FRACTION_MAX` cuts that off early."""
    local_lookup: LocalLookup = local or default_local_lookup
    profile_lookup: ProfileLookup = profile_for or default_profile_lookup

    t_name = str(target.repo_id or target.name or "")
    t_family = family_key(t_name)
    t_lineage = lineage_key(t_name)
    t_publisher = publisher_of(target.repo_id)
    t_role = role_of(t_name)
    t_active = int(target.params_active or target.params_total or 0)

    seen: Dict[str, None] = {}
    raw: List[Tuple[str, str, int, int, str]] = []  # (repo_id, filename, total, active, source)

    for repo_id, filename, total, active in _catalog_siblings(catalog, t_lineage, t_name):
        key = repo_id.lower()
        if key in seen:
            continue
        seen[key] = None
        raw.append((repo_id, filename, total, active, "catalog"))

    if not local_only:
        for repo_id, filename, total, active in _hub_siblings(hub, t_family, t_lineage, hub_limit):
            key = repo_id.lower()
            if key in seen:
                continue
            seen[key] = None
            raw.append((repo_id, filename, total, active, "hub"))

    out: List[DraftCandidate] = []
    for repo_id, filename, total, active, source in raw:
        if _same_model(repo_id, t_name):
            continue
        ceiling = int(t_active * DRAFT_ACTIVE_FRACTION_MAX)
        if t_active > 0 and active > 0 and active > ceiling:
            # Cheap pre-filter over parameter counts, applied BEFORE the disk-touching resolution
            # below. It is recorded as a refused candidate rather than dropped silently, because
            # "ForgeLoop found nothing" is a useless thing to print when the truth is "the only
            # sibling on this disk is bigger than the target's active parameter count".
            out.append(DraftCandidate(
                repo_id=repo_id,
                params_total=int(total),
                params_active=int(active),
                publisher=publisher_of(repo_id),
                family=family_key(repo_id),
                lineage=lineage_key(repo_id),
                role=role_of(repo_id),
                variant=variant_of(repo_id),
                compatible=False,
                reason=(
                    f"{repo_id} is too large to draft for this target: {active / 1e9:.2f}B active "
                    f"parameters against the target's {t_active / 1e9:.2f}B, above ForgeLoop's "
                    f"{DRAFT_ACTIVE_FRACTION_MAX:.0%} pre-filter ({ceiling / 1e9:.2f}B). A draft "
                    f"that costs a large share of a target forward pass cannot pay for the extra "
                    f"passes it adds. Note that a mixture-of-experts target has a small active "
                    f"count by construction, so ordinary 'small' models can fail this"
                ),
                source=source,
                target_publisher=t_publisher,
                target_role=t_role,
            ))
            continue

        path = ""
        try:
            path = str(local_lookup(repo_id) or "")
        except Exception:  # noqa: BLE001 - a lookup failure is a cache miss
            path = ""
        if local_only and not path:
            continue

        facts: Optional[ModelFacts] = None
        try:
            facts = profile_lookup(repo_id, path)
        except Exception:  # noqa: BLE001 - an unreadable candidate is a miss
            facts = None

        profile = facts.profile if facts is not None else None
        tokenizer = facts.tokenizer if facts is not None else ""
        if profile is None:
            ok, reason = False, (
                f"{repo_id}: no readable model metadata (it is not on this disk and no profile "
                f"resolver was supplied), so its tokenizer cannot be verified. ForgeLoop refuses "
                f"an unverifiable draft pairing rather than guessing"
            )
        else:
            ok, reason = compatible(
                target, profile,
                target_tokenizer=target_tokenizer, draft_tokenizer=tokenizer,
            )

        weights = 0
        if profile is not None:
            weights = int(profile.weights_bytes or 0)
        candidate = DraftCandidate(
            repo_id=repo_id,
            filename=filename or (path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] if path else ""),
            local_path=path,
            params_total=int(profile.params_total) if profile is not None else int(total),
            params_active=int(profile.params_active) if profile is not None else int(active),
            weights_bytes=weights,
            publisher=publisher_of(repo_id),
            family=family_key(repo_id),
            lineage=lineage_key(repo_id),
            role=role_of(repo_id),
            variant=variant_of(repo_id),
            tokenizer=tokenizer,
            compatible=bool(ok),
            reason=str(reason),
            source=source,
            profile=profile,
            target_publisher=t_publisher,
            target_role=t_role,
        )
        out.append(candidate)

    return sorted(out, key=lambda c: c.sort_key())


def find_draft(
    target: ModelProfile,
    *,
    hub: Any = None,
    catalog: Any = None,
    local_only: bool = False,
    local: Optional[LocalLookup] = None,
    profile_for: Optional[ProfileLookup] = None,
    target_tokenizer: str = "",
    hub_limit: int = 20,
) -> List[DraftCandidate]:
    """The usable draft models for ``target``, best first. **Empty means "none", not "try one".**

    The smallest instruct sibling in the same lineage, preferring one that is already in the fleet
    cache: ``Qwen3-Coder-30B-A3B-Instruct`` looks for ``Qwen3-0.6B`` / ``Qwen3-1.7B`` before it
    looks at anything larger, and prefers whichever of them is already downloaded. Ranking is
    :meth:`DraftCandidate.sort_key` — compatible, then already-local, then small, then same
    publisher — and every returned candidate has passed :func:`compatible`.

    **Returning an empty list is a real answer and the common one on a fresh machine.** A candidate
    whose tokenizer could not be verified is dropped, not downgraded, because the cost of the wrong
    pairing (a server that starts and emits garbage) is worse than the cost of no speculation (the
    speed the user already has). Call :func:`survey_drafts` for the same search WITH the refusals
    and their reasons, which is what a CLI should print when this comes back empty."""
    surveyed = survey_drafts(
        target,
        hub=hub, catalog=catalog, local_only=local_only, local=local,
        profile_for=profile_for, target_tokenizer=target_tokenizer, hub_limit=hub_limit,
    )
    return [c for c in surveyed if c.compatible]


def _same_model(repo_id: str, target_name: str) -> bool:
    """Is this candidate the target itself? A model cannot draft for itself.

    Compared on identity tokens rather than on the raw string, so ``Qwen/Qwen3-4B`` and
    ``bartowski/Qwen3-4B-GGUF`` are recognised as the same model published twice."""
    return name_tokens(repo_id) == name_tokens(target_name)


def _catalog_siblings(
    catalog: Any, lineage: str, target_name: str
) -> List[Tuple[str, str, int, int]]:
    """Rows from an injected catalog whose lineage matches, as ``(repo_id, filename, total, active)``.

    Returns one entry per GGUF repo the row lists (plus the base repo), because the GGUF repo is
    what actually gets downloaded and different republishers of the same model are genuinely
    different downloads. Anything about the catalog object that is missing or the wrong shape is
    skipped rather than raised on: this function's contract is "best effort over an injected
    object", and a malformed row must not take down planning."""
    if catalog is None or not lineage:
        return []
    try:
        rows = list(catalog.all())
    except Exception:  # noqa: BLE001
        try:
            rows = list(catalog)
        except Exception:  # noqa: BLE001
            return []

    out: List[Tuple[str, str, int, int]] = []
    for row in rows:
        try:
            row_family = str(getattr(row, "family", "") or "")
            row_repo = str(getattr(row, "hf_repo", "") or "")
            row_id = str(getattr(row, "id", "") or "")
            probe = row_repo or row_id
            if lineage_key(probe) != lineage and lineage_key(row_family) != lineage:
                continue
            if _same_model(probe, target_name):
                continue
            total = int(getattr(row, "params_total", 0) or 0)
            active = int(getattr(row, "params_active", 0) or 0) or total
            repos: List[str] = []
            for candidate in list(getattr(row, "gguf_repos", ()) or ()):
                text = str(candidate or "").strip()
                if text:
                    repos.append(text)
            if row_repo:
                repos.append(row_repo)
            for repo in repos:
                out.append((repo, "", total, active))
        except Exception:  # noqa: BLE001 - a malformed row is skipped, never fatal
            continue
    return out


def _hub_siblings(
    hub: Any, family: str, lineage: str, limit: int
) -> List[Tuple[str, str, int, int]]:
    """Hub search hits in the same lineage, as ``(repo_id, filename, total, active)``.

    Searches on the FAMILY (``qwen3-coder``) and then, if that found nothing, on the LINEAGE
    (``qwen3``), because the smallest sibling of a coder model is usually a plain model of the same
    generation and it will not match a family search. Parameter counts come from
    :func:`forgeloop.fleet.inspect.profile_from_name`, which is a NAME heuristic and is labelled as
    one — it is used to order and pre-filter, never to decide compatibility.

    Every exception from the injected client is swallowed. Being offline, rate-limited or behind a
    proxy is a normal state for this call and must degrade to "no hub candidates", never to a
    failed plan."""
    if hub is None:
        return []
    queries = [q for q in (family, lineage) if q]
    hits: List[Any] = []
    for query in queries:
        try:
            hits = list(hub.search_models(query, limit=int(limit), gguf=True) or [])
        except Exception:  # noqa: BLE001 - offline / rate-limited / no such endpoint
            hits = []
        if hits:
            break

    out: List[Tuple[str, str, int, int]] = []
    for hit in hits:
        try:
            repo_id = str((hit.get("id") if isinstance(hit, dict) else getattr(hit, "id", "")) or "")
        except Exception:  # noqa: BLE001
            continue
        if not repo_id or lineage_key(repo_id) != lineage:
            continue
        try:
            guess = fleet_inspect.profile_from_name(repo_id)
            total = int(guess.params_total or 0)
            active = int(guess.params_active or 0) or total
        except Exception:  # noqa: BLE001
            total = active = 0
        out.append((repo_id, "", total, active))
    return out


# =================================================================================================
# Sizing — where the draft lives, and how many tokens it may propose
# =================================================================================================
@dataclass(frozen=True)
class SpecConfig:
    """A speculative-decoding configuration: which draft, where it lives, and how long it drafts.

    ``enabled`` is False for a configuration that should not be launched; ``reason`` then says why,
    and every numeric field is zero. A disabled SpecConfig is a normal, frequent outcome and is
    returned rather than raised, so a planner can display the reason next to the plan.

    ``fits_beside_target`` is the field this whole type exists to protect. It is True only when the
    draft's weights AND its own KV cache AND :data:`DRAFT_VRAM_MARGIN_BYTES` all fit in the VRAM the
    target did not take. When it is False the draft is placed in host RAM instead —
    :func:`size_draft` will never produce a configuration that evicts a target byte from the device,
    because doing so trades a guaranteed slowdown (the target now streams weights it used to hold)
    for a speculative speedup that depends on an acceptance rate nobody has measured.

    ``notes`` carries everything a user needs to interpret the numbers, including the standing
    reminder that the acceptance rate behind ``n_max`` is a prior."""

    enabled: bool = False
    draft_repo: str = ""
    draft_path: str = ""
    n_max: int = 0
    n_min: int = 0
    p_min: float = 0.0
    draft_on_gpu: bool = False
    #: Draft layers the VRAM budget assumed were on the device. A RECORD, not a command: this
    #: build's verified flag list contains no draft-specific offload flag, so ForgeLoop budgets the
    #: room and llama.cpp makes the placement. See :func:`size_draft`.
    draft_gpu_layers: int = 0
    draft_weight_bytes: int = 0
    draft_kv_bytes: int = 0
    draft_vram_bytes: int = 0
    target_vram_bytes: int = 0
    vram_budget: int = 0
    vram_headroom_bytes: int = 0
    fits_beside_target: bool = False
    cost_ratio: float = 0.0
    cost_basis: str = ""
    acceptance: Optional[AcceptancePrior] = None
    reason: str = ""
    notes: Tuple[str, ...] = ()

    def extra_flags(self, caps: Any = None) -> Dict[str, str]:
        """The tuning knobs as ``InferenceConfig.extra`` entries, GATED on the build's ``--help``.

        Returns only flags ``caps`` says this build accepts. ``caps=None`` means the help text could
        not be read, and the answer is then an empty dict: this follows
        :meth:`~forgeloop.fleet.runtimes.llamacpp.HelpCapabilities.baseline`'s rule that a build we
        could not interrogate does not get gambled with. The draft model itself is NOT in here — it
        goes on :attr:`~forgeloop.fleet.types.InferenceConfig.draft_model`, whose emission
        ``build_argv`` already gates through the ``-md`` spelling both flag generations share.

        ``caps`` may be a :class:`~forgeloop.fleet.runtimes.llamacpp.HelpCapabilities`, a
        :class:`~forgeloop.fleet.types.RuntimeProfile`, or any iterable of flag spellings — accepted
        structurally so this module never has to import the runtime adapter.

        A flag in :data:`RETIRED_SPEC_FLAGS` can never come out of here: the values are drawn from
        :data:`SPEC_FLAGS`, and the final filter re-checks anyway, because a rename that quietly
        reappears is precisely the failure this guards."""
        if not self.enabled:
            return {}
        known = _flag_set(caps)
        if known is None:
            return {}
        wanted: Tuple[Tuple[str, str], ...] = (
            (FLAG_N_MAX, str(int(self.n_max))),
            (FLAG_N_MIN, str(int(self.n_min))),
            (FLAG_P_MIN, f"{float(self.p_min):.2f}"),
        )
        out: Dict[str, str] = {}
        for flag, value in wanted:
            if flag in RETIRED_SPEC_FLAGS:  # pragma: no cover - defensive; SPEC_FLAGS is disjoint
                continue
            if flag in known:
                out[flag] = value
        return out

    def apply_to_config(self, config: InferenceConfig, caps: Any = None) -> InferenceConfig:
        """Return a NEW :class:`~forgeloop.fleet.types.InferenceConfig` with this speculation on it.

        Sets ``draft_model`` to the draft's local path and merges :meth:`extra_flags` into ``extra``
        without disturbing anything already there. A disabled SpecConfig returns the config
        unchanged — including leaving any ``draft_model`` the caller had set, because clearing a
        field the caller chose is not this method's decision to make.

        Note that this changes :meth:`~forgeloop.fleet.types.InferenceConfig.key`, which is correct
        and deliberate: a speculative configuration is a different configuration and must not reuse
        the benchmark cached for the non-speculative one."""
        if not self.enabled or not self.draft_path:
            return config
        merged = dict(config.extra)
        merged.update(self.extra_flags(caps))
        return replace(config, draft_model=self.draft_path, extra=merged)

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for a report or a log, acceptance prior included.

        The prior travels WITH the numbers rather than being reconstructed by the reader, because a
        draft length recorded without the acceptance rate it was chosen against is a number with no
        way back to its assumption."""
        return asdict(self)

    def describe(self) -> str:
        """One line for a user: the draft, where it sits, and how far it drafts."""
        if not self.enabled:
            return f"speculative decoding: off — {self.reason}"
        where = "on the GPU" if self.draft_on_gpu else "in host RAM"
        return (f"speculative decoding: {self.draft_repo or self.draft_path} {where}, proposing up "
                f"to {self.n_max} tokens per verification pass")


def _flag_set(caps: Any) -> Optional[frozenset]:
    """Normalize a capability object into a set of accepted flag spellings, or ``None``.

    ``None`` means "we could not tell", which is a different answer from "the build has no flags"
    and is the reason this returns an Optional rather than an empty set. Accepts a
    ``HelpCapabilities`` (has ``.flags``), a ``RuntimeProfile`` (has ``.features`` and ``.supports``
    but not literal spellings — treated as unknown, since features are not spellings), or any plain
    iterable of strings."""
    if caps is None:
        return None
    flags = getattr(caps, "flags", None)
    if flags is not None:
        try:
            return frozenset(str(f) for f in flags)
        except TypeError:  # pragma: no cover - defensive
            return None
    if isinstance(caps, (list, tuple, set, frozenset)):
        return frozenset(str(f) for f in caps)
    return None


def runtime_supports_speculation(caps: Any) -> Tuple[bool, str]:
    """Can this llama.cpp build do speculative decoding at all? ``(ok, reason)``.

    The one flag that is not optional is the draft-model flag itself, so this looks for any spelling
    in :data:`DRAFT_MODEL_SPELLINGS` and reports which one it found. The tuning knobs are a separate
    question — a build that accepts ``-md`` but not ``--spec-draft-n-max`` can still speculate, it
    just uses its own default draft length, and :meth:`SpecConfig.extra_flags` drops the knob rather
    than the feature.

    ``caps=None`` is "we could not read this build's ``--help``", which is NOT the same as "no". It
    returns False with that stated, so a caller can distinguish "this build cannot" from "we did not
    look" — the first is a reason to tell the user their llama.cpp is too old, the second is a
    reason to go and read the help text."""
    known = _flag_set(caps)
    if known is None:
        return False, (
            "this build's --help could not be read, so ForgeLoop cannot tell whether it supports "
            "speculative decoding. That is a missing measurement, not a refusal by the build"
        )
    for spelling in DRAFT_MODEL_SPELLINGS:
        if spelling in known:
            return True, f"this build accepts {spelling} for the draft model"
    return False, (
        "this llama.cpp build's --help lists no draft-model flag (tried "
        + ", ".join(DRAFT_MODEL_SPELLINGS) +
        "), so it cannot do speculative decoding at all — the build predates the feature, or was "
        "compiled without it"
    )


def _moe_draft_note() -> str:
    """Why ForgeLoop does not pick a mixture-of-experts draft, stated once and reused.

    ``--spec-draft-cpu-moe`` and ``--spec-draft-override-tensor`` exist on this build precisely so a
    MoE draft can be placed, so the omission is a choice and deserves an explanation rather than
    silence."""
    return (
        "ForgeLoop does not select a mixture-of-experts draft model, so --spec-draft-cpu-moe and "
        "--spec-draft-override-tensor are never emitted. A MoE trades capacity for per-token "
        "bandwidth, and capacity is not what a draft model is for: what a draft needs is to be "
        "small and entirely resident, which is the one thing routing through experts spread across "
        "two memory pools cannot be."
    )


def expected_accepted(acceptance: float, n_max: int) -> float:
    """Expected tokens emitted per verification pass: ``(1 - a^(k+1)) / (1 - a)``.

    Derivation, since every number this module reports rests on it. The draft proposes ``k``
    tokens. The target verifies them in one pass and accepts the longest prefix that passes the
    test, so the number accepted is ``i`` with probability ``a^i (1-a)`` for ``i < k`` and ``a^k``
    for the full run. Adding the one token the target itself contributes from the final verified
    position gives an expectation of ``1 + a + a^2 + ... + a^k``, the geometric sum above.

    Two ends worth naming: at ``a = 0`` the draft is never right and the value is 1.0 — exactly
    ordinary decoding, no gain and no loss in emitted tokens (the loss shows up in the *cost*
    term). At ``a -> 1`` it approaches ``k+1``, the ceiling: you cannot get more than the tokens you
    drafted plus the free one."""
    a = clamp(float(acceptance), 0.0, 0.999999)
    k = max(0, int(n_max))
    if a <= 0.0:
        return 1.0
    return float((1.0 - a ** (k + 1)) / (1.0 - a))


def speculative_speedup(acceptance: float, n_max: int, cost_ratio: float) -> float:
    """``E[accepted] / (1 + k*r)`` — the whole model, in one line, in target-forward-pass units.

    ``cost_ratio`` (``r``) is the price of one draft forward pass measured in target forward passes.
    The denominator says an iteration costs one target pass plus ``k`` draft passes, which is what
    it costs: the verification of all ``k`` proposals really is a single pass over the big weights,
    because decode at these batch sizes is bandwidth bound and the weights are read once regardless
    of how many positions are being scored (:mod:`forgeloop.fleet.predict` builds its entire model
    on that fact).

    Returns < 1.0 when speculation LOSES, and that is not a failure of the function — it is the
    answer for a draft that is too expensive or an acceptance rate that is too low, and it is the
    number :func:`should_speculate` reads to say no.

    What this omits, named rather than buried: the acceptance test's own sampling work, the cost of
    keeping and rewinding the draft's KV cache on a rejection, and the fact that a rejected proposal
    still cost the draft passes that produced it (that last one IS in the denominator — every
    drafted token is paid for whether or not it is accepted, which is exactly why long drafts stop
    paying). Those omissions all point the same way: the real speedup is somewhat lower than this
    figure, never higher."""
    r = max(0.0, float(cost_ratio))
    k = max(0, int(n_max))
    return float(expected_accepted(acceptance, k) / (1.0 + k * r))


def best_n_max(acceptance: float, cost_ratio: float, ceiling: int = N_MAX_CEILING) -> int:
    """The draft length that maximizes :func:`speculative_speedup` at this acceptance and cost.

    **The tradeoff this function resolves, stated plainly.** Too FEW proposed tokens wastes the
    verification pass: the target reads all of its weights to score two positions when it could have
    scored six for the same bytes, so most of the mechanism's leverage is left on the table. Too
    MANY wastes drafting: token ``i`` of a proposal is only accepted with probability ``a^i``, which
    decays geometrically, while its cost ``r`` is paid every single iteration whether it is accepted
    or not. The optimum therefore moves up with acceptance and down with the draft's relative cost,
    and it is genuinely a maximum rather than a monotone function — which is why this searches
    rather than applying a rule of thumb.

    Ties go to the SMALLER length: fewer drafted tokens means a smaller draft KV cache, less wasted
    work when the acceptance rate turns out to be below its prior, and a configuration that fails
    more gracefully. The search is over integers in ``[N_MAX_FLOOR, ceiling]`` and is deterministic.

    The acceptance rate fed in here is a PRIOR (see :class:`AcceptancePrior`). This function is
    therefore an argmax over an assumption, and the honest reading of its result is "the length that
    would be best IF acceptance were what we assume", not "the best length"."""
    top = max(N_MAX_FLOOR, int(ceiling))
    best_k = N_MAX_FLOOR
    best_value = -1.0
    for k in range(N_MAX_FLOOR, top + 1):
        value = speculative_speedup(acceptance, k, cost_ratio)
        if value > best_value + 1e-12:
            best_value = value
            best_k = k
    return best_k


def acceptance_for(target: ModelProfile, draft: Any) -> AcceptancePrior:
    """Choose the acceptance PRIOR that applies to this pairing. Never returns a measurement.

    Three tiers, decided from names alone (see :func:`lineage_key`, :func:`role_of`,
    :func:`variant_of`): same lineage and same finetune style, same lineage but a different finetune,
    or a different lineage entirely. The last of those sits below :data:`ACCEPTANCE_FLOOR` by
    construction, which is how "different family/finetune" becomes a refusal rather than an
    optimistic guess.

    Names are weak evidence and this function does not pretend otherwise. It exists to pick which
    admission of ignorance to print, not to estimate anything."""
    d_name = str(getattr(draft, "repo_id", "") or getattr(draft, "name", "") or "")
    t_name = str(target.repo_id or target.name or "")
    if not d_name or not t_name:
        return CROSS_LINEAGE
    if lineage_key(t_name) != lineage_key(d_name):
        return CROSS_LINEAGE
    if role_of(t_name) != role_of(d_name) or variant_of(t_name) != variant_of(d_name):
        return SAME_LINEAGE_MIXED_TUNE
    return SAME_LINEAGE_SAME_TUNE


def _active_bytes(profile: Optional[ModelProfile], weights_bytes: int = 0) -> int:
    """Weight bytes ONE decode step reads for this model — ``params_active`` scaled, not ``total``.

    A thin, defensive wrapper over the same reasoning as
    :func:`forgeloop.fleet.predict.active_weight_bytes`: for a dense model every weight is read, for
    a mixture-of-experts only the routed subset is, and that single ratio is the difference between
    a 30B MoE decoding usefully on this machine and not decoding at all. Returns 0 when there is
    nothing to compute from, which callers treat as "unknown" rather than "free"."""
    if profile is None:
        return 0
    total = int(weights_bytes or profile.weights_bytes or 0)
    if total <= 0 and int(profile.params_total) > 0 and profile.quant:
        try:
            total = int(fleet_memory.weights_bytes(profile))
        except FleetError:
            total = 0
    if total <= 0:
        return 0
    ratio = 1.0
    if profile.is_moe and int(profile.params_total) > 0 and int(profile.params_active) > 0:
        ratio = clamp(float(profile.params_active) / float(profile.params_total), 0.01, 1.0)
    return int(total * ratio)


def draft_cost_ratio(
    target: ModelProfile,
    draft: Any,
    *,
    hardware: Optional[HardwareProfile] = None,
    draft_on_gpu: Optional[bool] = None,
    target_host_weight_fraction: Optional[float] = None,
) -> Tuple[float, str]:
    """``(r, basis)`` — one draft forward pass priced in target forward passes.

    Decode is bandwidth bound, so a forward pass costs ``active_bytes / effective_bandwidth`` and
    the ratio of two passes is a ratio of those. Two levels of answer:

    * ``basis="active_bytes"`` — no hardware given, so both models are assumed to decode at the same
      effective bandwidth and ``r`` is simply ``draft_active_bytes / target_active_bytes``. The
      efficiency prior that makes :mod:`forgeloop.fleet.predict`'s absolute numbers uncertain
      CANCELS here, which is why a ratio is more trustworthy than either of its halves.
    * ``basis="active_bytes_and_bandwidth"`` — hardware and residency given, so each side is priced
      at the bandwidth of the pool its weights actually sit in. This matters enormously on a machine
      like the development box: a draft in host RAM next to a target whose hot path is on the GPU is
      not a small cost, it is a cost paid at roughly an order of magnitude worse bandwidth.

    ``target_host_weight_fraction`` is the share of the target's weights in host RAM (a
    :class:`~forgeloop.fleet.residency.Placement` has exactly this). Applying a whole-weights share
    to the ACTIVE bytes is an approximation, and it errs in a known direction: under ``--cpu-moe``
    the host holds precisely the routed experts that dominate the per-token read, so the true host
    share of the *active* bytes is HIGHER than the whole-weights share. The target therefore looks
    faster here than it really is, ``r`` comes out larger, the predicted speedup comes out smaller,
    and the verdict is pushed toward "do not speculate". Conservative, and stated so nobody has to
    rediscover it. ``None`` places the target in the same pool as the draft, which cancels the
    bandwidth terms entirely rather than assuming a residency that would flatter the draft.

    Returns ``(0.0, "unknown")`` when either side cannot be sized; callers treat that as a refusal
    to guess, not as a free draft."""
    t_bytes = _active_bytes(target)
    d_profile = getattr(draft, "profile", None) if not isinstance(draft, ModelProfile) else draft
    d_weights = int(getattr(draft, "weights_bytes", 0) or 0)
    d_bytes = _active_bytes(d_profile, d_weights)
    if t_bytes <= 0 or d_bytes <= 0:
        return 0.0, "unknown"

    if hardware is None or draft_on_gpu is None:
        return float(d_bytes) / float(t_bytes), "active_bytes"

    gpu_bw, _gpu_known = fleet_predict.gpu_bandwidth_bytes(hardware.primary_gpu)
    ram_bw, _ram_known = fleet_predict.ram_bandwidth_bytes(hardware)
    gpu_bw = max(1.0, float(gpu_bw))
    ram_bw = max(1.0, float(ram_bw))

    # No placement told us where the target's weights are, so put it in the SAME pool as the draft.
    # That is the one assumption with no direction to it: the two bandwidths then cancel and the
    # ratio reduces exactly to the byte ratio. Assuming the target were host-resident while the
    # draft sat on the device would make the draft look near-free and would be optimistic, which is
    # the one direction this module must never round toward.
    if target_host_weight_fraction is None:
        host_fraction = 0.0 if draft_on_gpu else 1.0
    else:
        host_fraction = clamp(float(target_host_weight_fraction), 0.0, 1.0)
    t_seconds = (t_bytes * (1.0 - host_fraction)) / gpu_bw + (t_bytes * host_fraction) / ram_bw
    d_seconds = d_bytes / (gpu_bw if draft_on_gpu else ram_bw)
    if t_seconds <= 0.0:
        return 0.0, "unknown"
    return float(d_seconds / t_seconds), "active_bytes_and_bandwidth"


def size_draft(
    target: ModelProfile,
    draft: Optional[DraftCandidate],
    hardware: HardwareProfile,
    placement: Any = None,
    *,
    context: int = 4096,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    acceptance: Any = None,
) -> SpecConfig:
    """Decide where the draft lives and how many tokens it may propose. Never evicts the target.

    **The VRAM rule, which is the reason this function is not a two-liner.** A draft model is only
    cheap if it is resident where the compute is, but it is not free real estate: its weights AND
    its own KV cache (llama.cpp allocates a second cache for the draft — the term people forget)
    come out of the same VRAM the target is using. So the sizing is strictly ordered:

    1. Work out the headroom — what the target's placement left on the device.
    2. If the draft's weights + its KV cache + :data:`DRAFT_VRAM_MARGIN_BYTES` fit inside that
       headroom, the draft goes on the GPU with all its layers offloaded.
    3. Otherwise it goes in host RAM, and ``fits_beside_target`` is False.

    **Step 3 never becomes "make room".** Evicting target layers to fit a draft trades a certain
    loss (the target now streams weights it used to hold, at host bandwidth, on every single token)
    for a speculative gain that depends on an acceptance rate nobody has measured. That trade is
    not ForgeLoop's to make on a user's behalf, so this function will not make it, and
    :func:`should_speculate` refuses the configuration rather than shipping a slower server.

    **Choosing ``--spec-draft-n-max``, and the tradeoff it resolves.** Too few proposed tokens
    wastes the verification batch — the target reads every one of its weights to score two
    positions when the same bytes would have scored six. Too many wastes drafting — proposal ``i``
    is accepted only with probability ``a^i``, which decays geometrically, while its cost is paid
    unconditionally on every iteration. The optimum moves up with acceptance and down with the
    draft's relative cost, so :func:`best_n_max` searches for it instead of applying a rule of
    thumb. The acceptance rate it searches against is a PRIOR and the resulting length inherits
    that: it is the best length IF the prior holds, and the notes say so.

    ``placement`` is a :class:`~forgeloop.fleet.placement.MoePlacement` (or anything exposing
    ``vram_bytes`` and ``vram_budget``) describing what the TARGET is already using on the device.
    ``placement=None`` means the target's device usage is unknown, and the draft is then kept off
    the GPU — an unknown budget is not an empty one."""
    notes: List[str] = []
    if draft is None:
        return SpecConfig(enabled=False, reason="no draft model was supplied")
    if not draft.compatible:
        return SpecConfig(
            enabled=False,
            draft_repo=draft.repo_id,
            draft_path=draft.local_path,
            reason=f"draft rejected: {draft.reason}",
        )

    prior = acceptance_band(acceptance) if acceptance is not None else acceptance_for(target, draft)

    target_vram, budget, budget_known = _vram_view(placement, hardware)
    headroom = max(0, int(budget) - int(target_vram)) if budget_known else 0

    weights = int(draft.weights_bytes or 0)
    if weights <= 0 and draft.profile is not None:
        try:
            weights = int(fleet_memory.weights_bytes(draft.profile))
            notes.append(
                f"the draft's size is ESTIMATED from its parameter count and quantization "
                f"({fmt_bytes(weights)}); no file was measured"
            )
        except FleetError:
            weights = 0

    kv_bytes, kv_known = _draft_kv_bytes(draft.profile, context, cache_type_k, cache_type_v)
    if not kv_known:
        notes.append(
            "the draft's own KV cache could not be sized from its metadata, so ForgeLoop cannot "
            "prove it fits beside the target and keeps it in host RAM. llama.cpp allocates a second "
            "KV cache for the draft model, and a VRAM figure that omitted it would understate the "
            "demand in the one direction that causes an out-of-memory failure at load"
        )

    need = int(weights) + int(kv_bytes)
    fits = bool(
        budget_known and kv_known and weights > 0
        and need + DRAFT_VRAM_MARGIN_BYTES <= headroom
    )

    if fits:
        notes.append(
            f"the draft fits in the {fmt_bytes(headroom)} of VRAM the target's placement left "
            f"free ({fmt_bytes(weights)} of weights + {fmt_bytes(kv_bytes)} of its own KV cache, "
            f"with {fmt_bytes(DRAFT_VRAM_MARGIN_BYTES)} kept back for its compute buffer and "
            f"allocator slack, which this module does not model)"
        )
        notes.append(
            "ForgeLoop does not emit a draft-specific offload flag: none appears in this build's "
            "verified flag list, so the draft's placement is llama.cpp's own decision. What the "
            "sizing above guarantees is that there is ROOM for the draft on the device, not that "
            "the runtime put it there — if a future build gains such a flag, this is the field "
            "(draft_gpu_layers) that would drive it"
        )
    else:
        notes.append(
            f"the draft is placed in host RAM: it needs {fmt_bytes(need)} plus a "
            f"{fmt_bytes(DRAFT_VRAM_MARGIN_BYTES)} margin and the target's placement left "
            f"{fmt_bytes(headroom) if budget_known else 'an unknown amount'} of VRAM free. "
            f"ForgeLoop does not evict target weights to make room for a draft — that trades a "
            f"certain slowdown for a speculative speedup whose acceptance rate has never been "
            f"measured"
        )

    host_fraction = _target_host_weight_fraction(placement)
    ratio, basis = draft_cost_ratio(
        target, draft,
        hardware=hardware, draft_on_gpu=fits,
        target_host_weight_fraction=host_fraction,
    )
    if basis == "unknown":
        ratio, basis = draft_cost_ratio(target, draft)
    if basis == "unknown":
        return SpecConfig(
            enabled=False,
            draft_repo=draft.repo_id,
            draft_path=draft.local_path,
            target_vram_bytes=int(target_vram),
            vram_budget=int(budget),
            vram_headroom_bytes=int(headroom),
            reason=("neither model's per-token byte cost could be computed, so the speedup "
                    "arithmetic has no inputs and ForgeLoop will not guess at one"),
            notes=tuple(notes),
        )

    n_max = best_n_max(prior.rate, ratio)
    notes.append(
        f"--spec-draft-n-max={n_max} maximizes the analytic speedup at an ASSUMED acceptance rate "
        f"of {prior.rate:.2f} ({prior.label}) and a draft/target cost ratio of {ratio:.3f} "
        f"(basis: {basis}). Fewer proposals would waste the verification pass; more would spend "
        f"draft time on tokens the target is unlikely to accept. The length is only as good as the "
        f"acceptance prior, which ForgeLoop has not measured on this machine"
    )
    notes.append(_moe_draft_note())

    where = "on the GPU" if fits else "in host RAM"
    return SpecConfig(
        enabled=True,
        draft_repo=draft.repo_id,
        draft_path=draft.local_path,
        n_max=int(n_max),
        n_min=int(N_MIN_DEFAULT),
        p_min=float(P_MIN_DEFAULT),
        draft_on_gpu=bool(fits),
        draft_gpu_layers=_draft_layer_count(draft.profile) if fits else 0,
        draft_weight_bytes=int(weights),
        draft_kv_bytes=int(kv_bytes),
        draft_vram_bytes=int(need) if fits else 0,
        target_vram_bytes=int(target_vram),
        vram_budget=int(budget),
        vram_headroom_bytes=int(headroom),
        fits_beside_target=bool(fits),
        cost_ratio=float(ratio),
        cost_basis=str(basis),
        acceptance=prior,
        reason=(f"{draft.repo_id} drafts up to {n_max} tokens per verification pass, {where}"),
        notes=tuple(notes),
    )


def _draft_layer_count(profile: Optional[ModelProfile]) -> int:
    """How many draft layers the VRAM budget assumed were on the device.

    The draft's real ``n_layers`` when the metadata knows it, and :data:`DRAFT_GPU_LAYERS_ALL`
    otherwise. Recorded, not emitted: this build's verified flag list has no draft-specific offload
    flag, so the number describes what was budgeted rather than what was commanded."""
    if profile is not None and int(profile.n_layers) > 0:
        return int(profile.n_layers)
    return DRAFT_GPU_LAYERS_ALL


def _vram_view(placement: Any, hardware: HardwareProfile) -> Tuple[int, int, bool]:
    """``(target_vram_bytes, vram_budget, budget_known)`` from a placement, defensively.

    A placement that says how much VRAM the target takes and how much it was given is the only
    trustworthy source, because it is the object that made the decision. When there is none, the
    budget is UNKNOWN — not "the whole card", which would be the same mistake as treating a file
    size as a resident set: the target is presumably already on the device and we simply cannot see
    how much of it. Unknown propagates as ``budget_known=False`` and keeps the draft off the GPU."""
    used = int(getattr(placement, "vram_bytes", 0) or 0)
    budget = int(getattr(placement, "vram_budget", 0) or 0)
    if placement is not None and budget > 0:
        return used, budget, True
    if placement is None:
        return 0, int(hardware.available_vram_bytes or 0), False
    return used, budget, False


def _target_host_weight_fraction(placement: Any) -> Optional[float]:
    """Share of the target's weights sitting in host RAM, from a placement, or ``None``.

    Reads a :class:`~forgeloop.fleet.residency.Placement` (``host_weight_fraction``) directly, and
    derives the same quantity from a :class:`~forgeloop.fleet.placement.MoePlacement`'s expert and
    non-expert byte split. ``None`` when neither shape is present, which makes
    :func:`draft_cost_ratio` price both models in the same memory pool rather than invent a
    residency for the target that would make the draft look cheaper than it is."""
    if placement is None:
        return None
    explicit = getattr(placement, "host_weight_fraction", None)
    if explicit is not None:
        try:
            return clamp(float(explicit), 0.0, 1.0)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return None
    cpu = int(getattr(placement, "expert_bytes_cpu", 0) or 0)
    cpu += int(getattr(placement, "non_expert_bytes_cpu", 0) or 0)
    total = int(getattr(placement, "expert_bytes_total", 0) or 0)
    total += int(getattr(placement, "non_expert_bytes_total", 0) or 0)
    if total <= 0:
        return None
    return clamp(float(cpu) / float(total), 0.0, 1.0)


def _draft_kv_bytes(
    profile: Optional[ModelProfile], context: int, cache_type_k: str, cache_type_v: str
) -> Tuple[int, bool]:
    """``(bytes, known)`` for the DRAFT's own KV cache. The term everyone forgets.

    llama.cpp allocates a full KV cache for the draft model too — it has to, since the draft
    generates a sequence before the target scores it. On a 6 GB card that is not a rounding error at
    a long context. ``known=False`` when the draft's metadata cannot size a cache, and the caller
    must then refuse to put it on the device rather than assume zero: assuming zero fails at load,
    which is the expensive direction."""
    if profile is None:
        return 0, False
    try:
        return int(fleet_memory.kv_cache_bytes(
            profile, int(context), kv_bits_k=cache_type_k or 16, kv_bits_v=cache_type_v or 16,
        )), True
    except (FleetError, ValueError, TypeError, KeyError):
        return 0, False


# =================================================================================================
# Prediction — a range, a label, and no confident number anywhere
# =================================================================================================
def predicted_speedup(
    target: ModelProfile,
    draft: Any,
    acceptance_prior: Any = None,
    *,
    n_max: Optional[int] = None,
    cost_ratio: Optional[float] = None,
    cost_basis: str = "caller_supplied",
    hardware: Optional[HardwareProfile] = None,
    draft_on_gpu: Optional[bool] = None,
    target_host_weight_fraction: Optional[float] = None,
) -> Tuple[float, float, str]:
    """``(low, high, label)`` — the speedup this pairing might give, as a RANGE that says so.

    The two ends come from the two ends of the acceptance prior's band, run through
    :func:`speculative_speedup`. They are never equal: :class:`AcceptancePrior` refuses a degenerate
    band precisely so that no caller can accidentally print a single confident multiplier for a
    quantity nobody has measured.

    **``label`` is not decoration and must not be dropped when this is displayed.** It names the
    acceptance rate as a prior, names which prior, states that ForgeLoop has measured no acceptance
    rate on this machine, and reports the confidence — which is ``low`` for every pairing today and
    stays low until an :class:`AcceptancePrior` arrives with ``measured=True``. A range without that
    sentence would read as a measurement with error bars, and it is not one: it is arithmetic over
    an assumption, and the width of the range is the width of the assumption.

    What the range does NOT include: variance from the prompt distribution (the same pairing accepts
    very differently on code and on prose), sampler temperature (greedy accepts far more than a hot
    sampler), sequence position, or any implementation overhead in the verification path. All of
    those are additional uncertainty on top of a range that is already wide, and all but the first
    push the real number DOWN.

    A pairing whose cost cannot be computed returns ``(1.0, 1.0, ...)`` — a stated no-op rather than
    a made-up gain — with a label explaining what was missing."""
    prior = acceptance_band(acceptance_prior) if acceptance_prior is not None \
        else acceptance_for(target, draft)

    if cost_ratio is None:
        ratio, basis = draft_cost_ratio(
            target, draft,
            hardware=hardware, draft_on_gpu=draft_on_gpu,
            target_host_weight_fraction=target_host_weight_fraction,
        )
    else:
        ratio, basis = float(cost_ratio), str(cost_basis or "caller_supplied")

    if basis == "unknown" or ratio <= 0.0:
        return 1.0, 1.0, (
            "no speedup can be estimated: the per-token byte cost of the target or the draft is "
            "unknown, so the speculative-decoding arithmetic has no inputs. ForgeLoop reports 1.0x "
            "(no change) rather than inventing a figure"
        )

    k = int(n_max) if n_max is not None else best_n_max(prior.rate, ratio)
    low = speculative_speedup(prior.low, k, ratio)
    high = speculative_speedup(prior.high, k, ratio)
    if low > high:  # pragma: no cover - defensive; speedup is monotone in acceptance
        low, high = high, low
    low, high = round(low, 2), round(high, 2)

    confidence = "moderate" if prior.measured else "low"
    label = (
        f"{low:.2f}x-{high:.2f}x ESTIMATED, confidence {confidence}. This is arithmetic "
        f"(expected accepted tokens / cost per verification pass) over an ASSUMED acceptance rate "
        f"of {prior.label}, with a draft length of {k} and a draft/target cost ratio of "
        f"{ratio:.3f} (basis: {basis}). ForgeLoop has NOT measured an acceptance rate for this "
        f"pairing on this machine, or on any machine. {prior.basis} Benchmark the pair before "
        f"believing either end of this range."
    )
    return float(low), float(high), label


# =================================================================================================
# The gate — the part that says no
# =================================================================================================
def should_speculate(
    target: ModelProfile,
    draft: Optional[DraftCandidate] = None,
    hardware: Optional[HardwareProfile] = None,
    placement: Any = None,
    *,
    spec: Optional[SpecConfig] = None,
    baseline_tps: Optional[float] = None,
    acceptance: Any = None,
    fast_enough_tps: float = FAST_ENOUGH_TPS,
    parallel: int = 1,
    context: int = 4096,
    caps: Any = None,
) -> Tuple[bool, str]:
    """Should this machine turn speculative decoding on? ``(yes, reason)`` — and usually no.

    Speculative decoding is a genuine win in a narrow band of circumstances and a genuine loss
    outside it. This function enumerates the losing cases and refuses each one by name, because a
    feature that is silently a bad idea is worse than a feature that is off.

    The documented losing cases, checked in this order:

    0. **The build cannot do it.** Only checked when ``caps`` is supplied; a build whose ``--help``
       lists no draft-model flag has nothing to configure. Not a losing case so much as an absent
       one, which is why it comes first and is stated in the build's own terms.
    1. **No draft model.** Nothing compatible was found. Not an error — the common state on a fresh
       machine, and the honest answer is "run without it".
    2. **The pairing cannot be verified.** A draft whose tokenizer does not provably match the
       target's is refused outright: a wrong pairing produces garbage rather than an error, and that
       is strictly worse than the speed the user already has.
    3. **The target is already fast enough.** Above :data:`FAST_ENOUGH_TPS` the model outruns a
       reader, and a second model file, a second VRAM allocation and a second failure mode buy
       nothing anyone can perceive. (Measured here for calibration: Qwen3-4B Q4_K_M fully on GPU
       reached 27 tok/s — that model does not need this.)
    4. **Acceptance is likely low.** A different lineage, or a different finetune whose prior sits
       below :data:`ACCEPTANCE_FLOOR`. Acceptance is the entire mechanism; without a positive reason
       to believe in it there is nothing to trade the extra forward passes against.
    5. **The draft would have to displace target weights from VRAM.** :func:`size_draft` refuses to
       evict, so the draft ends up in host RAM; when the target's hot path is on the device that
       makes every drafted token cost host-memory bandwidth, ``k`` times per iteration, and the
       draft stops being cheap. Refused here rather than shipped as a slower server.
    6. **The arithmetic does not clear the bar.** Even at the optimistic end of the acceptance
       band, the predicted speedup is below :data:`MIN_WORTHWHILE_SPEEDUP`. This is the case that
       catches a draft which is simply too big — on a mixture-of-experts target the active
       parameter count is small by construction, so a draft can easily cost as much per token as
       the target does, and then ``1 + k*r`` eats the entire gain.

    A ``True`` verdict still comes with its reservations in the reason string, including the
    standing one that the acceptance rate behind the estimate is a prior. There is no circumstance
    in which this function reports a speculative speedup as a fact."""
    if caps is not None:
        buildable, build_reason = runtime_supports_speculation(caps)
        if not buildable:
            return False, f"speculative decoding is off: {build_reason}"

    if draft is None:
        return False, (
            "no compatible draft model was found, so speculative decoding is off. This is a normal "
            "outcome: the draft must share the target's tokenizer exactly, and ForgeLoop will not "
            "pair one it cannot verify"
        )
    if not draft.compatible:
        return False, (
            f"speculative decoding is off because the draft pairing cannot be verified — "
            f"{draft.reason}. A mismatched draft does not fail loudly; it produces wrong tokens, "
            f"which is worse than the speed you already have"
        )

    if baseline_tps is not None and float(baseline_tps) >= float(fast_enough_tps):
        return False, (
            f"speculative decoding is off because this configuration already decodes at "
            f"{fmt_tps(baseline_tps)}, at or above ForgeLoop's {fmt_tps(fast_enough_tps)} policy "
            f"threshold for 'fast enough'. Above that rate the model outruns a reader, and a second "
            f"model file, a second VRAM allocation and a second failure mode buy nothing you can "
            f"perceive. (That threshold is a ForgeLoop policy choice, not a measurement.)"
        )

    prior = acceptance_band(acceptance) if acceptance is not None \
        else acceptance_for(target, draft)
    if prior.rate < ACCEPTANCE_FLOOR:
        return False, (
            f"speculative decoding is off because the expected acceptance rate for this pairing is "
            f"too low to justify it: prior {prior.name!r} assumes {prior.rate:.2f}, below "
            f"ForgeLoop's {ACCEPTANCE_FLOOR:.2f} floor. {prior.basis} Acceptance is the entire "
            f"mechanism — every rejected proposal is draft work paid for and thrown away"
        )

    if spec is None:
        if hardware is None:
            return False, (
                "speculative decoding cannot be judged without a hardware profile: whether the "
                "draft is cheap depends entirely on whether it is resident where the compute is"
            )
        spec = size_draft(target, draft, hardware, placement,
                          context=context, acceptance=prior)
    if not spec.enabled:
        return False, f"speculative decoding is off: {spec.reason}"

    target_on_gpu = int(spec.target_vram_bytes) > 0
    if target_on_gpu and not spec.fits_beside_target:
        return False, (
            f"speculative decoding is off because the draft does not fit beside the target on the "
            f"GPU: the target's placement left {fmt_bytes(spec.vram_headroom_bytes)} free and the "
            f"draft needs {fmt_bytes(spec.draft_weight_bytes + spec.draft_kv_bytes)} including its "
            f"own KV cache. ForgeLoop will not evict target weights to make room — that is a "
            f"certain slowdown traded for an unmeasured speedup — and a draft left in host RAM "
            f"while the target runs on the device pays host-memory bandwidth on every token it "
            f"proposes, which is no longer cheap"
        )

    low, high, label = predicted_speedup(
        target, draft, prior,
        n_max=spec.n_max, cost_ratio=spec.cost_ratio, cost_basis=spec.cost_basis,
    )
    if high < MIN_WORTHWHILE_SPEEDUP:
        return False, (
            f"speculative decoding is off because the arithmetic does not clear the bar: even at "
            f"the optimistic end of the acceptance band the predicted speedup is {high:.2f}x, "
            f"below ForgeLoop's {MIN_WORTHWHILE_SPEEDUP:.2f}x policy minimum. The draft costs "
            f"{spec.cost_ratio:.3f} of a target forward pass, so each iteration pays "
            f"1 + {spec.n_max} x {spec.cost_ratio:.3f} target passes for at most {spec.n_max + 1} "
            f"tokens. A draft this expensive relative to the target cannot pay for itself at any "
            f"acceptance rate we are willing to assume. {label}"
        )

    caveats: List[str] = []
    if low < 1.0:
        caveats.append(
            f"the pessimistic end of the band is {low:.2f}x, i.e. a SLOWDOWN — if acceptance comes "
            f"in at the bottom of the prior, this configuration is worse than no speculation"
        )
    if int(parallel) > 1:
        caveats.append(
            f"this server is configured for {int(parallel)} concurrent slots; speculative decoding "
            f"is a batch-1 latency optimization and its advantage shrinks as concurrency rises, "
            f"because a target forward pass that is already scoring several sequences is no longer "
            f"idle compute waiting on memory"
        )
    if not spec.draft_on_gpu:
        caveats.append("the draft runs in host RAM, which is already priced into the estimate above")

    tail = (" Reservations: " + "; ".join(caveats) + ".") if caveats else ""
    return True, (
        f"speculative decoding is worth trying: {spec.draft_repo or spec.draft_path} drafting up "
        f"to {spec.n_max} tokens per verification pass. {label}{tail}"
    )
