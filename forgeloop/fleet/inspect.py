"""Model inspector — raw metadata in, a :class:`~forgeloop.fleet.types.ModelProfile` out, with the
provenance of every number attached.

:mod:`forgeloop.fleet.gguf` reads bytes. This module decides what those bytes MEAN, and it is the
only place in the fleet that is allowed to turn a pile of metadata keys into the dozen numbers the
planner sizes memory and predicts throughput from. There are three sources, and they are a strict
quality ladder — which is exactly what ``ModelProfile.source`` records:

  ``gguf``         the file's own metadata plus its tensor table. Authoritative and EXACT: the
                   parameter count is a sum over real tensor shapes, the quantization is the real
                   per-tensor mixture, and MoE expert tensors are identifiable by name.
  ``config.json``  the HuggingFace config for a safetensors repo. Authoritative about ARCHITECTURE
                   (layers, widths, heads are stated, not guessed) but silent about the file: it
                   cannot tell you what a Q4_K_M requant of this model would weigh, and the
                   parameter count has to be reconstructed arithmetically from the shapes.
  ``heuristic``    a regex over the model's NAME. This is a guess and is labelled as one, loudly,
                   so the CLI can print the caveat rather than a confident wrong number.

**Missing keys degrade; they never crash.** Real GGUFs in the wild omit things — converted models
without ``general.name``, architectures that do not write ``attention.head_count_kv``, files with no
tokenizer at all. Every read here goes through a tolerant accessor that returns a neutral 0 for
anything absent, non-numeric, or nonsense. A zero in a ``ModelProfile`` means "unknown", and the
downstream estimator is written to treat it that way (see ``ModelProfile.kv_head_dim``, which
returns 0 rather than dividing by zero). Raising instead would mean one weird file on a hub makes
``forgeloop fleet`` unusable.

**Mixture-of-experts is the reason this module is not three lines of dict lookups.** A MoE model's
capacity scales with its TOTAL parameters while its per-token compute and bandwidth scale with its
ACTIVE parameters, and the gap is enormous: a 671B/37B-active model needs the storage of a 671B and
runs closer to the speed of a 37B. Treating it as a dense 671B produces two wrong answers at once —
"this cannot possibly run" (it can, with expert offload) and, if it does run, a throughput
prediction off by more than an order of magnitude. So :func:`profile_from_gguf` computes active
parameters structurally, from the tensor table:

    ``active = non_expert_params + (expert_used / expert_count) * routed_expert_params``

Routed expert tensors are identified by name (llama.cpp's ``blk.N.ffn_{gate,up,down}_exps.weight``,
plus the older per-expert ``ffn_gate.0.weight`` and the ``ffn_gate.experts.weight`` spelling). Two
things are deliberately EXCLUDED from that set and both matter: the router (``ffn_gate_inp``) and
SHARED experts (``ffn_*_shexp``), which several architectures — DeepSeek-V3 and Qwen's MoE line
among them — evaluate on every single token. Scaling a shared expert down by ``used/count`` would
under-count active parameters and over-promise speed.

**What is estimated and what is not.** From a GGUF, ``params_total`` and ``params_active`` are exact
arithmetic over real tensor shapes — nothing is modelled. From a config.json there is no tensor
table, so :func:`estimate_params_from_arch` reconstructs the count from the architecture, and that
reconstruction is a MODEL with known blind spots, stated here rather than buried: it assumes a
gated (SwiGLU-style) 3-matrix feed-forward, assumes attention is plain Q/K/V/O projections (so it is
wrong for MLA architectures, which compress KV through low-rank latents), ignores biases, ignores
vision towers and adapters, and counts the output head separately unless ``tie_word_embeddings``
says otherwise. It lands within a few percent for llama-family models and should never be quoted as
if it were exact. From a name, everything is a guess and ``source == "heuristic"`` says so.

**No invented priors.** When a GGUF declares ``expert_count > 0`` but no ``expert_used_count``, we
do NOT assume a routing width — top-k is 2 for Mixtral and 8 for DeepSeek and Qwen3, there is no
defensible default, and a wrong guess here silently inflates the predicted token rate. Instead
``params_active`` falls back to ``params_total``: the model is still flagged ``kind="moe"``, but we
decline to claim a discount we cannot substantiate. Same rule for the ``8x7B`` name shorthand, which
states the expert count and the per-expert size but says nothing about how many experts fire.

Pure stdlib, no I/O, deterministic: the same header produces a byte-identical profile every time.
"""
from __future__ import annotations

import re
from dataclasses import fields as dataclass_fields
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.gguf import GGUFHeader
from forgeloop.fleet.types import ModelProfile

# =============================================================================================
# Expert-tensor recognition
#
# These two patterns are the whole MoE story. Getting them wrong does not raise -- it silently
# turns a 37B-active model into a dense 671B (pattern too narrow) or scales down parameters that
# fire on every token (pattern too wide). Both failures are invisible until a benchmark contradicts
# the prediction, which is why the naming conventions are enumerated explicitly rather than matched
# with a loose `"exp" in name`.
# =============================================================================================

#: Routed expert weights — the ones only ``expert_used_count`` of which participate per token.
#: Matches llama.cpp's fused ``blk.0.ffn_gate_exps.weight`` (all experts stacked into one tensor),
#: the older un-fused ``blk.0.ffn_gate.3.weight`` (one tensor per expert), and the
#: ``blk.0.ffn_gate.experts.weight`` spelling some converters emit. The ``[a-z0-9]+`` cannot cross an
#: underscore, which is what keeps ``ffn_gate_shexp`` out of this set.
EXPERT_TENSOR_RE = re.compile(
    r"(?:^|\.)ffn_[a-z0-9]+(?:_exps|\.experts|\.\d+)(?:\.|$)", re.IGNORECASE
)

#: SHARED experts (``ffn_gate_shexp``, ``ffn_up_shexp``, ...) and the router (``ffn_gate_inp``).
#: Present only for documentation and for :func:`split_expert_params` to assert against — these are
#: dense, always-active parameters and must NOT be discounted by the routing fraction.
ALWAYS_ACTIVE_MOE_RE = re.compile(
    r"(?:^|\.)ffn_[a-z0-9]+(?:_shexp|_inp)(?:\.|$)", re.IGNORECASE
)

#: ModelProfile fields that later phases may add. Values for these are computed here and forwarded
#: only if the shared contract actually declares them, so this module neither depends on a field
#: that does not exist yet nor has to be edited when one appears. ``n_ff`` (feed-forward width, read
#: from ``{arch}.feed_forward_length``) is the current example: it is genuinely useful for activation
#: sizing but is not part of ``ModelProfile`` today, so it is used locally for parameter estimation
#: and dropped rather than forcing a change to types.py.
_OPTIONAL_PROFILE_FIELDS: Tuple[str, ...] = ("n_ff",)
_MODEL_PROFILE_FIELDS = frozenset(f.name for f in dataclass_fields(ModelProfile))


def _build_profile(**kwargs: Any) -> ModelProfile:
    """Construct a :class:`ModelProfile`, dropping optional fields the contract does not declare."""
    for name in _OPTIONAL_PROFILE_FIELDS:
        if name in kwargs and name not in _MODEL_PROFILE_FIELDS:
            kwargs.pop(name)
    return ModelProfile(**kwargs)


# =============================================================================================
# Tolerant accessors
# =============================================================================================
def _as_int(value: Any, default: int = 0) -> int:
    """Coerce a metadata value to a non-negative int, or ``default``.

    Tolerant on purpose. GGUF writers are inconsistent: a head count may arrive as UINT32, as
    FLOAT32 (some converters), or as an ARRAY with one entry per layer (architectures with varying
    per-layer attention). A per-layer array collapses to its MAXIMUM, which is the conservative
    choice for every consumer downstream — over-sizing a KV cache wastes memory, under-sizing it
    crashes a server mid-run. Booleans are rejected (``True`` is not a layer count), as are
    negatives and anything non-numeric."""
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (list, tuple)):
        best = default
        for item in value:
            got = _as_int(item, default)
            if got > best:
                best = got
        return best
    if isinstance(value, (int, float)):
        try:
            out = int(value)
        except (ValueError, OverflowError):
            return default
        return out if out >= 0 else default
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return default


def _as_str(value: Any, default: str = "") -> str:
    """Coerce a metadata value to a stripped string, or ``default``."""
    if isinstance(value, str):
        return value.strip()
    return default


def _arch_int(header: GGUFHeader, suffix: str, default: int = 0) -> int:
    """``{general.architecture}.{suffix}`` as an int, or ``default`` if absent/unusable."""
    return _as_int(header.arch_get(suffix), default)


def _seq_len(value: Any) -> int:
    """Length of an array-valued metadata entry, 0 for anything that is not a sequence."""
    if isinstance(value, (list, tuple)):
        return len(value)
    return 0


# =============================================================================================
# Parameter counting
# =============================================================================================
def split_expert_params(header: GGUFHeader) -> Tuple[int, int]:
    """Split the tensor table's parameters into ``(always_active, routed_expert)``.

    "Always active" is everything that participates in every forward pass: embeddings, attention,
    norms, the output head, the MoE router, and SHARED experts. "Routed expert" is only the weights
    that the router selects among — the ones that get scaled by ``expert_used / expert_count``.

    Returns ``(0, 0)`` when there is no tensor table (a metadata-only header, or a shard past the
    first), which the caller must distinguish from "this model has no experts"."""
    always = 0
    routed = 0
    for tensor in header.tensors:
        count = tensor.n_elements
        if EXPERT_TENSOR_RE.search(tensor.name) and not ALWAYS_ACTIVE_MOE_RE.search(tensor.name):
            routed += count
        else:
            always += count
    return always, routed


def estimate_params(header: GGUFHeader) -> int:
    """Total parameter count for a GGUF header — EXACT when the tensor table is present.

    Exact means exact: it is the sum of the products of every tensor's declared dimensions, which is
    what the file physically contains, embeddings and output head included. When the table is absent
    (``tensor_count == 0``) this falls back to :func:`estimate_params_from_arch` over the metadata
    keys, which is a model with the blind spots documented there — and returns 0 if there is not
    even enough metadata for that."""
    if header.tensors:
        return header.n_params
    arch = _architecture_dims_from_gguf(header)
    total, _active = estimate_params_from_arch(**arch)
    return total


def estimate_params_from_arch(
    *,
    n_layers: int = 0,
    n_embd: int = 0,
    n_heads: int = 0,
    n_kv_heads: int = 0,
    head_dim: int = 0,
    vocab_size: int = 0,
    n_ff: int = 0,
    n_expert: int = 0,
    n_expert_used: int = 0,
    moe_ff: int = 0,
    n_shared_experts: int = 0,
    shared_ff: int = 0,
    tied_embeddings: bool = False,
) -> Tuple[int, int]:
    """Reconstruct ``(params_total, params_active)`` from architecture dimensions. ESTIMATED.

    Used only when there is no tensor table to count — i.e. for safetensors repos described by a
    config.json. The model is the standard decoder-only stack::

        embeddings        vocab x n_embd  (+ the same again for the output head unless tied)
        per layer         Q: n_embd x (n_heads x head_dim)      O: (n_heads x head_dim) x n_embd
                          K, V: n_embd x (n_kv_heads x head_dim)   each
                          FFN (dense): 3 x n_embd x n_ff        (gate, up, down -- SwiGLU)
                          FFN (MoE):   n_expert x 3 x n_embd x moe_ff, plus a n_embd x n_expert
                                       router, plus n_shared x 3 x n_embd x shared_ff
                          norms: 2 x n_embd
        final norm        n_embd

    Known blind spots, stated rather than buried: it assumes a GATED three-matrix feed-forward (a
    GPT-2-style two-matrix MLP is over-counted by ~n_embd x n_ff per layer); it assumes plain
    Q/K/V/O attention, so it is WRONG for multi-head-latent architectures (DeepSeek's MLA replaces
    K/V projections with low-rank latents and a decompression matrix); it ignores biases, LayerNorm
    gains beyond the two per layer, learned positional tables, vision towers, and multi-token
    prediction heads. For llama-family dense models it lands within a few percent of the true count.

    ``params_active`` scales ONLY the routed expert term. Shared experts and the router stay in the
    always-active part, because that is where they are in the computation. If ``n_expert_used`` is 0
    or missing the two figures come back equal — see the module docstring on why we refuse to guess
    a routing width."""
    if n_layers <= 0 or n_embd <= 0:
        return 0, 0
    if head_dim <= 0 and n_heads > 0:
        head_dim = n_embd // n_heads
    if n_kv_heads <= 0:
        n_kv_heads = n_heads
    q_dim = n_heads * head_dim if (n_heads > 0 and head_dim > 0) else n_embd
    kv_dim = n_kv_heads * head_dim if (n_kv_heads > 0 and head_dim > 0) else n_embd

    attn_per_layer = n_embd * q_dim + 2 * (n_embd * kv_dim) + q_dim * n_embd
    norms_per_layer = 2 * n_embd

    if n_expert > 0:
        expert_ff = moe_ff if moe_ff > 0 else n_ff
        routed = n_layers * n_expert * 3 * n_embd * expert_ff
        router = n_layers * n_embd * n_expert
        shared = n_layers * n_shared_experts * 3 * n_embd * (shared_ff if shared_ff > 0 else expert_ff)
        dense_ffn = router + shared
    else:
        routed = 0
        dense_ffn = n_layers * 3 * n_embd * n_ff

    embed = vocab_size * n_embd
    head = 0 if tied_embeddings else embed
    always = (
        embed
        + head
        + n_layers * (attn_per_layer + norms_per_layer)
        + dense_ffn
        + n_embd
    )
    total = always + routed
    if n_expert > 0 and n_expert_used > 0 and routed > 0:
        active = always + (routed * min(n_expert_used, n_expert)) // n_expert
    else:
        active = total
    return int(total), int(active)


def _architecture_dims_from_gguf(header: GGUFHeader) -> Dict[str, Any]:
    """Pull the analytic estimator's inputs out of a GGUF header's metadata keys."""
    n_heads = _arch_int(header, "attention.head_count")
    n_embd = _arch_int(header, "embedding_length")
    return {
        "n_layers": _arch_int(header, "block_count"),
        "n_embd": n_embd,
        "n_heads": n_heads,
        "n_kv_heads": _arch_int(header, "attention.head_count_kv", n_heads),
        "head_dim": _head_dim_from_gguf(header, n_embd, n_heads),
        "vocab_size": _vocab_from_gguf(header),
        "n_ff": _arch_int(header, "feed_forward_length"),
        "n_expert": _arch_int(header, "expert_count"),
        "n_expert_used": _arch_int(header, "expert_used_count"),
        "moe_ff": _arch_int(header, "expert_feed_forward_length"),
        "n_shared_experts": _arch_int(header, "expert_shared_count"),
        "shared_ff": _arch_int(header, "expert_shared_feed_forward_length"),
    }


def _head_dim_from_gguf(header: GGUFHeader, n_embd: int, n_heads: int) -> int:
    """Per-head dimension, preferring the key that actually means it.

    Three sources, in decreasing trustworthiness:

    1. ``{arch}.attention.key_length`` — the real per-head key dimension, written by llama.cpp for
       every architecture where it is not simply ``n_embd / n_heads``.
    2. ``{arch}.rope.dimension_count`` — the ROTARY dimension. Equal to the head dim for full-rope
       models (the llama family), but PARTIAL-rope architectures rotate only a prefix of each head,
       so this under-states the head dim and would under-size the KV cache. Second choice for
       exactly that reason.
    3. ``n_embd // n_heads`` — the classical assumption, correct for most dense models.

    0 when none of them is available, which ``ModelProfile.kv_head_dim`` interprets as unknown."""
    key_len = _arch_int(header, "attention.key_length")
    if key_len > 0:
        return key_len
    rope_dim = _arch_int(header, "rope.dimension_count")
    if rope_dim > 0:
        return rope_dim
    if n_heads > 0 and n_embd > 0:
        return n_embd // n_heads
    return 0


def _vocab_from_gguf(header: GGUFHeader) -> int:
    """Vocabulary size: the length of ``tokenizer.ggml.tokens``, else ``{arch}.vocab_size``.

    The token list is the ground truth — it is the actual vocabulary the file ships — and it is why
    the header parser materializes arrays at all. A GGUF converted without a tokenizer falls back to
    the architectural key, and a file with neither reports 0."""
    tokens = _seq_len(header.get("tokenizer.ggml.tokens"))
    if tokens > 0:
        return tokens
    return _arch_int(header, "vocab_size")


# =============================================================================================
# The three profile constructors
# =============================================================================================
def profile_from_gguf(
    header: GGUFHeader,
    *,
    repo_id: str = "",
    file_size: Optional[int] = None,
) -> ModelProfile:
    """Build a ``source="gguf"`` :class:`ModelProfile` — the authoritative path.

    GGUF metadata keys are architecture-prefixed, so ``general.architecture`` is read first and
    every shape key is looked up under that prefix. Nothing here raises on a missing key: an absent
    value becomes 0, which the contract defines as "unknown".

    ``file_size`` is the real on-disk size when the caller knows it, and it is preferred over the
    tensor table's sum because it includes the header and any padding the OS will actually have to
    read. For a SHARDED model pass the TOTAL across shards — a single shard's size would understate
    the model by however many shards there are. Omit it and ``weights_bytes`` falls back to the sum
    of the tensor sizes, which is exact for the weights themselves (and, note, is a LOWER bound if
    the file uses a ggml type newer than the reader's table; ``header.unknown_type_ids`` says when).

    MoE is handled structurally — see the module docstring. The one thing worth repeating here: if
    the file declares experts but not how many fire, ``params_active`` equals ``params_total``
    rather than a guessed fraction."""
    arch = header.architecture
    n_heads = _arch_int(header, "attention.head_count")
    n_embd = _arch_int(header, "embedding_length")
    n_kv_heads = _arch_int(header, "attention.head_count_kv", n_heads)
    n_expert = _arch_int(header, "expert_count")
    n_expert_used = _arch_int(header, "expert_used_count")

    always, routed = split_expert_params(header)
    if header.tensors:
        params_total = always + routed
        if n_expert > 0 and n_expert_used > 0 and routed > 0:
            params_active = always + (routed * min(n_expert_used, n_expert)) // n_expert
        else:
            # Either a dense model (routed == 0, so this is just the total) or an MoE whose routing
            # width the file does not state. In the latter case we decline to invent one.
            params_active = params_total
    else:
        params_total, params_active = estimate_params_from_arch(
            **_architecture_dims_from_gguf(header)
        )

    name = _as_str(header.get("general.name"))
    if not name and repo_id:
        name = repo_id.rsplit("/", 1)[-1]

    weights = int(file_size) if file_size is not None and int(file_size) > 0 else header.tensor_bytes

    # Routed expert TENSORS are evidence of a MoE even when the metadata forgot to say so (some
    # converters drop `expert_count`). The kind flag follows the evidence; the active-parameter
    # discount still does not, because that needs the routing width.
    return _build_profile(
        repo_id=repo_id,
        architecture=arch,
        kind="moe" if (n_expert > 0 or routed > 0) else "dense",
        params_total=int(params_total),
        params_active=int(params_active),
        n_layers=_arch_int(header, "block_count"),
        n_embd=n_embd,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=_head_dim_from_gguf(header, n_embd, n_heads),
        context_native=_arch_int(header, "context_length"),
        vocab_size=_vocab_from_gguf(header),
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        quant=header.quant_label,
        weights_bytes=int(weights),
        source="gguf",
        name=name,
        n_ff=_arch_int(header, "feed_forward_length"),
    )


# HuggingFace config.json key aliases. The canonical llama-family name comes first; the rest are
# spellings other model families use for the same quantity. Order is meaningful (first hit wins) and
# fixed, so the mapping is deterministic.
_HF_ALIASES: Dict[str, Tuple[str, ...]] = {
    "n_layers": ("num_hidden_layers", "n_layer", "num_layers", "n_layers"),
    "n_embd": ("hidden_size", "n_embd", "d_model", "hidden_dim"),
    "n_heads": ("num_attention_heads", "n_head", "num_heads"),
    "n_kv_heads": ("num_key_value_heads", "num_kv_heads", "n_head_kv"),
    "context_native": ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len"),
    "vocab_size": ("vocab_size",),
    "head_dim": ("head_dim", "attention_head_dim"),
    "n_ff": ("intermediate_size", "ffn_dim", "n_inner", "ffn_hidden_size"),
    "n_expert": ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"),
    "n_expert_used": ("num_experts_per_tok", "n_experts_per_tok", "moe_topk", "moe_top_k"),
    "moe_ff": ("moe_intermediate_size", "expert_intermediate_size"),
    "n_shared_experts": ("n_shared_experts", "num_shared_experts", "shared_expert_count"),
    "shared_ff": ("shared_expert_intermediate_size",),
}


def _hf_get(config: Mapping[str, Any], names: Sequence[str], default: int = 0) -> int:
    """First present, usable integer among ``names``."""
    for name in names:
        if name in config:
            got = _as_int(config[name], -1)
            if got >= 0:
                return got
    return default


def _flatten_hf_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Merge a multimodal config's ``text_config`` over the top level.

    Vision-language repos put the language model's real dimensions under ``text_config`` (or
    ``llm_config``) and leave the top level describing the wrapper. Reading the top level would
    report a 7B model's vision tower geometry as if it were the decoder. The nested block wins for
    the keys it defines; the top level still supplies ``model_type``, ``torch_dtype`` and the
    quantization block."""
    merged: Dict[str, Any] = dict(config)
    for nested_key in ("text_config", "llm_config", "language_config"):
        nested = config.get(nested_key)
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                merged[key] = value
    return merged


def _hf_quant_label(config: Mapping[str, Any]) -> str:
    """A quantization label from a config.json, or ``""``.

    ``quantization_config.quant_method`` (``awq``, ``gptq``, ``bitsandbytes``, ``fp8``, ...) with the
    bit width appended when stated; otherwise the storage dtype (``bfloat16`` -> ``BF16``). Note the
    honest gap this leaves: an unquantized repo's label describes how the weights are STORED, and
    says nothing about what a later GGUF conversion of it would cost."""
    quant_cfg = config.get("quantization_config")
    if isinstance(quant_cfg, Mapping):
        method = _as_str(quant_cfg.get("quant_method"))
        bits = _as_int(quant_cfg.get("bits"))
        if method:
            return f"{method.upper()}-{bits}BIT" if bits else method.upper()
    dtype = _as_str(config.get("torch_dtype") or config.get("dtype")).lower()
    return {
        "bfloat16": "BF16",
        "float16": "F16",
        "half": "F16",
        "float32": "F32",
        "float": "F32",
        "float8_e4m3fn": "FP8",
    }.get(dtype, dtype.upper())


def profile_from_hf_config(config_json: Mapping[str, Any], repo_id: str = "") -> ModelProfile:
    """Build a ``source="config.json"`` :class:`ModelProfile` for a safetensors repo.

    The architecture here is STATED, not inferred, so layers/widths/heads are as trustworthy as the
    GGUF path. The parameter count is not: with no tensor table there is nothing to sum, so it comes
    from :func:`estimate_params_from_arch` and inherits that function's documented blind spots. And
    ``weights_bytes`` stays 0 — a config describes a model, not a file, and guessing a download size
    from ``params x dtype`` would be a number the user could not tell apart from a measured one.

    ``tie_word_embeddings`` is honoured when present: tied models do not carry a separate output
    head, which is worth up to ``vocab x hidden`` parameters (~0.5B on a 128k-vocab 4096-wide model —
    not a rounding error on a 1.5B model)."""
    if not isinstance(config_json, Mapping):
        return _build_profile(repo_id=repo_id, source="config.json")
    config = _flatten_hf_config(config_json)

    n_heads = _hf_get(config, _HF_ALIASES["n_heads"])
    n_embd = _hf_get(config, _HF_ALIASES["n_embd"])
    head_dim = _hf_get(config, _HF_ALIASES["head_dim"])
    if head_dim <= 0 and n_heads > 0 and n_embd > 0:
        head_dim = n_embd // n_heads
    n_kv_heads = _hf_get(config, _HF_ALIASES["n_kv_heads"], n_heads)
    n_expert = _hf_get(config, _HF_ALIASES["n_expert"])
    n_expert_used = _hf_get(config, _HF_ALIASES["n_expert_used"]) if n_expert > 0 else 0
    n_ff = _hf_get(config, _HF_ALIASES["n_ff"])

    tied = bool(config.get("tie_word_embeddings", False))
    total, active = estimate_params_from_arch(
        n_layers=_hf_get(config, _HF_ALIASES["n_layers"]),
        n_embd=n_embd,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=_hf_get(config, _HF_ALIASES["vocab_size"]),
        n_ff=n_ff,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        moe_ff=_hf_get(config, _HF_ALIASES["moe_ff"]),
        n_shared_experts=_hf_get(config, _HF_ALIASES["n_shared_experts"]),
        shared_ff=_hf_get(config, _HF_ALIASES["shared_ff"]),
        tied_embeddings=tied,
    )

    architecture = _as_str(config.get("model_type"))
    if not architecture:
        arch_list = config.get("architectures")
        if isinstance(arch_list, (list, tuple)) and arch_list:
            architecture = _as_str(arch_list[0])

    return _build_profile(
        repo_id=repo_id,
        architecture=architecture,
        kind="moe" if n_expert > 0 else "dense",
        params_total=total,
        params_active=active,
        n_layers=_hf_get(config, _HF_ALIASES["n_layers"]),
        n_embd=n_embd,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        context_native=_hf_get(config, _HF_ALIASES["context_native"]),
        vocab_size=_hf_get(config, _HF_ALIASES["vocab_size"]),
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        quant=_hf_quant_label(config),
        weights_bytes=0,
        source="config.json",
        name=_as_str(config.get("_name_or_path")) or (repo_id.rsplit("/", 1)[-1] if repo_id else ""),
        n_ff=n_ff,
    )


# ---------------------------------------------------------------------------------------------
# Name heuristics. Every pattern below is a GUESS about a string a human typed, and the resulting
# profile is stamped source="heuristic" so no consumer can mistake it for a fact.
# ---------------------------------------------------------------------------------------------

#: ``8x7B`` — the Mixtral-style shorthand: expert count x per-expert size.
_MOE_SHORTHAND_RE = re.compile(r"(?<![\w.])(\d{1,3})\s*x\s*(\d+(?:\.\d+)?)\s*b(?![\w])", re.IGNORECASE)

#: ``30B-A3B`` — Qwen's shorthand, which states TOTAL and ACTIVE directly. The only name form that
#: tells us the active size, so it is checked before the generic one.
_ACTIVE_SHORTHAND_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*b[-_ ]?a(\d+(?:\.\d+)?)\s*b(?![\w])", re.IGNORECASE
)

#: A plain ``7B`` / ``1.5B`` / ``405B`` size token.
_SIZE_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*b(?![\w])", re.IGNORECASE)

#: A quantization token as it appears in GGUF filenames (``Q4_K_M``, ``IQ3_XXS``, ``BF16``).
_QUANT_RE = re.compile(
    r"(?<![\w])(iq\d[_a-z0-9]*|q\d_[0-9k][_a-z0-9]*|bf16|fp16|f16|fp32|f32)(?![\w])",
    re.IGNORECASE,
)

_BILLION = 1_000_000_000


def _billions(text: str) -> int:
    """``"7"`` / ``"1.5"`` -> a parameter count in whole parameters."""
    try:
        return int(round(float(text) * _BILLION))
    except (TypeError, ValueError):
        return 0


def quant_from_name(name: str) -> str:
    """The quantization token in a model name/filename, uppercased, or ``""``.

    Takes the LAST match, because the quant suffix conventionally ends the filename
    (``Meta-Llama-3-8B-Instruct-Q4_K_M.gguf``) while earlier digit groups are version numbers. This
    is a label lifted off a string — the authoritative answer is the per-tensor histogram in the
    file itself."""
    matches = _QUANT_RE.findall(name or "")
    return matches[-1].upper() if matches else ""


def profile_from_name(name: str) -> ModelProfile:
    """Last-resort profile inferred from a model NAME. ``source="heuristic"`` — treat as unreliable.

    This exists for one situation: the user typed something, we are offline or the reference does
    not resolve, and a wrong-but-labelled answer beats no answer. Everything it produces is a guess
    about a marketing string, so it fills in only what a name can carry — a parameter count, maybe
    an expert count, maybe a quant label — and leaves layers, widths and head counts at 0 so that
    nothing downstream can mistake a silence for a measurement.

    Three shapes are recognized, most specific first:

    * ``Qwen3-30B-A3B`` — states total AND active. Both are used; ``kind="moe"``.
    * ``Mixtral-8x7B``  — states expert count and per-expert size. ``params_total`` is
      ``8 x 7B = 56B``, which OVER-counts (the real Mixtral is 46.7B, because attention is shared
      across experts rather than replicated) and is therefore the safe direction for memory sizing.
      The shorthand does NOT encode top-k, so ``params_active`` stays equal to ``params_total``
      rather than assuming a routing width — see the module docstring.
    * ``Llama-3.1-8B``  — a plain size token; the FIRST one in the string wins, since a model name
      carries its size once and any later digit-plus-``b`` is far more likely to be noise.

    A name with no recognizable size yields an all-zero profile with ``source="heuristic"``: honest
    about knowing nothing, which is a state the planner can handle and a wrong number is not."""
    text = str(name or "")
    repo_id = text if "/" in text else ""
    short = text.rsplit("/", 1)[-1]

    params_total = 0
    params_active = 0
    n_expert = 0
    kind = "dense"

    active_match = _ACTIVE_SHORTHAND_RE.search(short)
    moe_match = _MOE_SHORTHAND_RE.search(short)
    if active_match:
        params_total = _billions(active_match.group(1))
        params_active = _billions(active_match.group(2))
        kind = "moe"
    elif moe_match:
        n_expert = int(moe_match.group(1))
        params_total = n_expert * _billions(moe_match.group(2))
        params_active = params_total
        kind = "moe"
    else:
        size_match = _SIZE_RE.search(short)
        if size_match:
            params_total = _billions(size_match.group(1))
            params_active = params_total

    return _build_profile(
        repo_id=repo_id,
        architecture="",
        kind=kind,
        params_total=params_total,
        params_active=params_active,
        n_expert=n_expert,
        n_expert_used=0,
        quant=quant_from_name(short),
        source="heuristic",
        name=short,
    )


# =============================================================================================
# Provenance reporting — so the CLI never prints a guess as if it were a fact
# =============================================================================================
#: One sentence per provenance level, written for direct display. Kept here rather than in the CLI
#: so that every surface (``fleet inspect``, ``fleet plan``, a log line) says the same thing.
SOURCE_NOTES: Dict[str, str] = {
    "gguf": "read from the model's own GGUF metadata and tensor table (exact)",
    "config.json": (
        "read from the repo's config.json: the architecture is exact, the parameter count is "
        "reconstructed from it, and the on-disk size of a quantized build is unknown"
    ),
    "heuristic": (
        "INFERRED FROM THE MODEL NAME - unverified and frequently wrong; download or point at the "
        "GGUF file for real numbers"
    ),
}


def is_authoritative(profile: ModelProfile) -> bool:
    """True when the profile's numbers came from the model itself rather than from its name."""
    return profile.source in ("gguf", "config.json")


def describe_source(profile: ModelProfile) -> str:
    """A display-ready sentence naming where this profile's numbers came from.

    The fleet prints estimates next to measurements constantly; this is the sentence that keeps the
    reader able to tell which is which."""
    return SOURCE_NOTES.get(profile.source, f"unknown provenance ({profile.source!r})")


__all__ = [
    "ALWAYS_ACTIVE_MOE_RE",
    "EXPERT_TENSOR_RE",
    "SOURCE_NOTES",
    "describe_source",
    "estimate_params",
    "estimate_params_from_arch",
    "is_authoritative",
    "profile_from_gguf",
    "profile_from_hf_config",
    "profile_from_name",
    "quant_from_name",
    "split_expert_params",
]
