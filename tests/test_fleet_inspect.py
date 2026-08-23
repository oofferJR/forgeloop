"""Batch-12: the model inspector (forgeloop/fleet/inspect.py).

Three provenance levels, three constructors, one contract: every number a ``ModelProfile`` carries
must be traceable to where it came from, and a guess must be labelled as a guess.

The centrepiece is mixture-of-experts. A synthetic header built to DeepSeek-V3's proportions
(671B total, 37B active) proves the inspector does not report it as a dense 671B — the failure this
whole module exists to prevent, because it produces a "cannot run" verdict for a model that runs and
a throughput prediction off by more than an order of magnitude.

Hermetic and fast: every input is either a dict or bytes from ``build_synthetic_gguf``. No network,
no GPU, no model files."""
from __future__ import annotations

import pytest

from forgeloop.fleet.gguf import GGUFHeader, GGUFValue, GGUFValueType, build_synthetic_gguf, read_header_from_bytes
from forgeloop.fleet.inspect import (
    ALWAYS_ACTIVE_MOE_RE,
    EXPERT_TENSOR_RE,
    describe_source,
    estimate_params,
    estimate_params_from_arch,
    is_authoritative,
    profile_from_gguf,
    profile_from_hf_config,
    profile_from_name,
    quant_from_name,
    split_expert_params,
)

VT = GGUFValueType


# ---------------------------------------------------------------------------------------------
# Fixtures — synthetic headers
# ---------------------------------------------------------------------------------------------
def _dense_header(**overrides) -> GGUFHeader:
    """A llama-shaped 7B: 32 layers, 4096 wide, 32 heads over 8 KV heads."""
    kv = {
        "general.architecture": "llama",
        "general.name": "Test Llama 7B",
        "general.file_type": GGUFValue(VT.UINT32, 15),
        "llama.block_count": 32,
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.context_length": 8192,
        "llama.rope.dimension_count": 128,
        "llama.feed_forward_length": 11008,
        "tokenizer.ggml.tokens": [f"t{i}" for i in range(256)],
    }
    kv.update(overrides)
    tensors = [
        ("token_embd.weight", (4096, 32000), "Q4_K"),
        ("output.weight", (4096, 32000), "Q6_K"),
        ("blk.0.attn_q.weight", (4096, 4096), "Q4_K"),
        ("blk.0.ffn_down.weight", (11008, 4096), "Q4_K"),
        ("blk.0.attn_norm.weight", (4096,), "F32"),
    ]
    return read_header_from_bytes(build_synthetic_gguf(kv, tensors))


def _moe_header(*, n_expert: int = 8, n_used: int = 2, shared: bool = False) -> GGUFHeader:
    """A Mixtral-shaped MoE with routed experts (and optionally a shared, always-active expert)."""
    kv = {
        "general.architecture": "llama",
        "llama.block_count": 2,
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.context_length": 32768,
        "llama.expert_count": n_expert,
        "llama.expert_used_count": n_used,
        "llama.feed_forward_length": 14336,
    }
    tensors = [("token_embd.weight", (4096, 32000), "Q4_K")]
    for layer in range(2):
        tensors.append((f"blk.{layer}.attn_q.weight", (4096, 4096), "Q4_K"))
        tensors.append((f"blk.{layer}.ffn_gate_inp.weight", (4096, n_expert), "F32"))
        for part in ("gate", "up", "down"):
            tensors.append(
                (f"blk.{layer}.ffn_{part}_exps.weight", (4096, 14336, n_expert), "Q4_K")
            )
        if shared:
            for part in ("gate", "up", "down"):
                tensors.append((f"blk.{layer}.ffn_{part}_shexp.weight", (4096, 2048), "Q4_K"))
    return read_header_from_bytes(build_synthetic_gguf(kv, tensors))


# ---------------------------------------------------------------------------------------------
# Dense GGUF profiles
# ---------------------------------------------------------------------------------------------
def test_dense_profile_reads_every_architecture_key():
    profile = profile_from_gguf(_dense_header(), repo_id="org/test-llama")
    assert profile.source == "gguf"
    assert profile.repo_id == "org/test-llama"
    assert profile.architecture == "llama"
    assert profile.kind == "dense"
    assert profile.n_layers == 32
    assert profile.n_embd == 4096
    assert profile.n_heads == 32
    assert profile.n_kv_heads == 8
    assert profile.context_native == 8192
    assert profile.vocab_size == 256           # from the token list, not an arch key
    assert profile.name == "Test Llama 7B"
    assert profile.quant == "Q4_K_M"           # from general.file_type
    assert profile.n_expert == 0
    assert profile.n_expert_used == 0


def test_dense_params_are_the_exact_tensor_sum_and_active_equals_total():
    header = _dense_header()
    profile = profile_from_gguf(header)
    expected = 4096 * 32000 + 4096 * 32000 + 4096 * 4096 + 11008 * 4096 + 4096
    assert profile.params_total == expected
    assert profile.params_active == expected
    assert estimate_params(header) == expected


def test_head_dim_prefers_key_length_over_the_rope_dimension():
    """Partial-rope models rotate only a prefix of each head; rope dim would under-size the KV cache."""
    partial = profile_from_gguf(
        _dense_header(
            **{"llama.attention.key_length": 128, "llama.rope.dimension_count": 32}
        )
    )
    assert partial.head_dim == 128
    assert partial.kv_head_dim == 128


def test_head_dim_falls_back_to_rope_then_to_embd_over_heads():
    from_rope = profile_from_gguf(_dense_header(**{"llama.rope.dimension_count": 96}))
    assert from_rope.head_dim == 96

    kv = {
        "general.architecture": "llama",
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
    }
    derived = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv)))
    assert derived.head_dim == 128


def test_missing_kv_head_count_defaults_to_the_head_count():
    """Pre-GQA architectures omit head_count_kv; multi-head attention is the correct default."""
    kv = {
        "general.architecture": "gpt2",
        "gpt2.embedding_length": 768,
        "gpt2.attention.head_count": 12,
    }
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv)))
    assert profile.n_heads == 12
    assert profile.n_kv_heads == 12


def test_weights_bytes_prefers_the_caller_supplied_file_size():
    header = _dense_header()
    assert profile_from_gguf(header).weights_bytes == header.tensor_bytes
    assert profile_from_gguf(header, file_size=1234567).weights_bytes == 1234567


def test_name_falls_back_to_the_repo_basename():
    kv = {"general.architecture": "llama", "llama.block_count": 4}
    header = read_header_from_bytes(build_synthetic_gguf(kv))
    assert profile_from_gguf(header, repo_id="org/Some-Model-7B").name == "Some-Model-7B"


def test_completely_empty_metadata_degrades_instead_of_crashing():
    """A GGUF with nothing in it must still produce a profile, all zeros, source=gguf."""
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf({}, [])))
    assert profile.source == "gguf"
    assert profile.architecture == ""
    assert profile.n_layers == 0
    assert profile.params_total == 0
    assert profile.kv_head_dim == 0          # unknown, not a division by zero
    assert profile.kind == "dense"


def test_garbage_typed_metadata_is_ignored_rather_than_propagated():
    """A converter that wrote a string where an int belongs must not poison the profile."""
    kv = {
        "general.architecture": "llama",
        "llama.block_count": "not a number",
        "llama.embedding_length": 4096.0,     # a float is fine and coerces
        "llama.attention.head_count": True,   # a bool is not a head count
    }
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv)))
    assert profile.n_layers == 0
    assert profile.n_embd == 4096
    assert profile.n_heads == 0


def test_per_layer_head_count_arrays_collapse_to_the_maximum():
    """Some architectures write per-layer head counts; over-sizing is the safe direction."""
    kv = {
        "general.architecture": "gemma",
        "gemma.embedding_length": 2048,
        "gemma.attention.head_count": [8, 8, 16, 8],
    }
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv)))
    assert profile.n_heads == 16


def test_vocab_falls_back_to_the_architectural_key_without_a_tokenizer():
    kv = {"general.architecture": "llama", "llama.vocab_size": 32000}
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv)))
    assert profile.vocab_size == 32000


# ---------------------------------------------------------------------------------------------
# Mixture of experts — the point of this module
# ---------------------------------------------------------------------------------------------
def test_expert_tensor_patterns_match_the_real_naming_conventions():
    for name in (
        "blk.0.ffn_gate_exps.weight",
        "blk.12.ffn_up_exps.weight",
        "blk.3.ffn_down_exps.weight",
        "blk.0.ffn_gate.experts.weight",
        "blk.0.ffn_gate.7.weight",
    ):
        assert EXPERT_TENSOR_RE.search(name), name
    for name in (
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_gate_inp.weight",       # the router: tiny and always active
        "blk.0.ffn_gate_shexp.weight",     # a SHARED expert: fires on every token
        "blk.0.ffn_up_shexp.weight",
        "blk.0.attn_q.weight",
        "token_embd.weight",
        "output.weight",
    ):
        assert not EXPERT_TENSOR_RE.search(name), name
    for name in ("blk.0.ffn_gate_inp.weight", "blk.0.ffn_down_shexp.weight"):
        assert ALWAYS_ACTIVE_MOE_RE.search(name), name


def test_moe_profile_computes_active_parameters_from_the_tensor_table():
    header = _moe_header(n_expert=8, n_used=2)
    profile = profile_from_gguf(header)
    assert profile.kind == "moe"
    assert profile.is_moe
    assert profile.n_expert == 8
    assert profile.n_expert_used == 2

    always, routed = split_expert_params(header)
    assert routed == 2 * 3 * (4096 * 14336 * 8)          # 2 layers x gate/up/down x all experts
    assert profile.params_total == always + routed
    assert profile.params_active == always + routed // 4  # 2 of 8 experts fire
    assert profile.params_active < profile.params_total


def test_shared_experts_are_never_discounted():
    """DeepSeek/Qwen-style shared experts run on every token; scaling them down over-promises speed."""
    plain = profile_from_gguf(_moe_header(shared=False))
    with_shared = profile_from_gguf(_moe_header(shared=True))
    shared_params = 2 * 3 * 4096 * 2048
    assert with_shared.params_total == plain.params_total + shared_params
    # The whole shared-expert block lands in the ACTIVE count, not a fraction of it.
    assert with_shared.params_active == plain.params_active + shared_params


def test_a_671b_37b_active_model_is_not_reported_as_a_dense_671b():
    """The headline failure mode. Proportions follow DeepSeek-V3: ~5.5% of parameters fire."""
    n_expert, n_used = 256, 8
    kv = {
        "general.architecture": "deepseek2",
        "general.name": "DeepSeek-V3-ish",
        "deepseek2.block_count": 61,
        "deepseek2.embedding_length": 7168,
        "deepseek2.attention.head_count": 128,
        "deepseek2.attention.head_count_kv": 128,
        "deepseek2.expert_count": n_expert,
        "deepseek2.expert_used_count": n_used,
        "deepseek2.context_length": 163840,
    }
    tensors = [("token_embd.weight", (7168, 129280), "Q4_K")]
    for layer in range(4):
        tensors.append((f"blk.{layer}.attn_q.weight", (7168, 7168), "Q4_K"))
        for part in ("gate", "up", "down"):
            tensors.append((f"blk.{layer}.ffn_{part}_exps.weight", (7168, 2048, n_expert), "Q4_K"))
            tensors.append((f"blk.{layer}.ffn_{part}_shexp.weight", (7168, 2048), "Q4_K"))
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv, tensors)))

    assert profile.kind == "moe"
    ratio = profile.params_active / profile.params_total
    assert ratio < 0.2, "an MoE reported as ~dense means the planner will predict the wrong speed"
    assert profile.params_active > 0
    # Capacity still scales with the TOTAL: the model is big even though little of it fires.
    assert profile.params_total > 10 * profile.params_active


def test_moe_without_a_routing_width_refuses_to_invent_one():
    """expert_count with no expert_used_count: flag the MoE, decline the unearned discount."""
    header = _moe_header(n_expert=8, n_used=0)
    profile = profile_from_gguf(header)
    assert profile.kind == "moe"
    assert profile.n_expert == 8
    assert profile.n_expert_used == 0
    assert profile.params_active == profile.params_total


def test_expert_tensors_alone_are_enough_to_flag_a_moe():
    """Some converters drop expert_count; the tensor names are still evidence."""
    kv = {"general.architecture": "llama", "llama.block_count": 1}
    tensors = [
        ("token_embd.weight", (4096, 32000), "Q4_K"),
        ("blk.0.ffn_gate_exps.weight", (4096, 14336, 8), "Q4_K"),
    ]
    profile = profile_from_gguf(read_header_from_bytes(build_synthetic_gguf(kv, tensors)))
    assert profile.kind == "moe"
    assert profile.params_active == profile.params_total  # still no routing width to apply


def test_legacy_per_expert_tensor_naming_is_recognized():
    kv = {
        "general.architecture": "llama",
        "llama.block_count": 1,
        "llama.expert_count": 4,
        "llama.expert_used_count": 1,
    }
    tensors = [("token_embd.weight", (512, 1000), "F16")]
    for expert in range(4):
        tensors.append((f"blk.0.ffn_gate.{expert}.weight", (512, 1024), "F16"))
    header = read_header_from_bytes(build_synthetic_gguf(kv, tensors))
    always, routed = split_expert_params(header)
    assert routed == 4 * 512 * 1024
    assert always == 512 * 1000
    profile = profile_from_gguf(header)
    assert profile.params_active == always + routed // 4


def test_split_expert_params_is_empty_without_a_tensor_table():
    header = read_header_from_bytes(build_synthetic_gguf({"general.architecture": "llama"}))
    assert split_expert_params(header) == (0, 0)


# ---------------------------------------------------------------------------------------------
# Analytic parameter estimation (no tensor table)
# ---------------------------------------------------------------------------------------------
def test_analytic_estimate_lands_near_a_known_dense_model():
    """Llama-2-7B: 32 layers, 4096 wide, 11008 FFN, 32000 vocab -> 6.74B."""
    total, active = estimate_params_from_arch(
        n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=32, head_dim=128,
        vocab_size=32000, n_ff=11008,
    )
    assert total == active
    assert 6.5e9 < total < 7.0e9


def test_analytic_estimate_honours_tied_embeddings():
    kwargs = dict(n_layers=24, n_embd=2048, n_heads=16, n_kv_heads=16, head_dim=128,
                  vocab_size=128256, n_ff=8192)
    untied, _ = estimate_params_from_arch(**kwargs)
    tied, _ = estimate_params_from_arch(**kwargs, tied_embeddings=True)
    assert untied - tied == 128256 * 2048


def test_analytic_estimate_splits_moe_active_from_total():
    total, active = estimate_params_from_arch(
        n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8, head_dim=128,
        vocab_size=32000, n_ff=14336, n_expert=8, n_expert_used=2, moe_ff=14336,
    )
    assert active < total
    assert 0.15 < active / total < 0.45


@pytest.mark.parametrize(
    "label,config,published_total_b,published_active_b",
    [
        # PUBLISHED parameter counts from the models' own cards -- not benchmarks, not guesses:
        # these are the numbers the analytic reconstruction has to land on, and pinning them is
        # what keeps a future edit to the estimator from silently drifting.
        ("Llama-2-7B", dict(n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=32, head_dim=128,
                            vocab_size=32000, n_ff=11008), 6.74, 6.74),
        ("Llama-3-8B", dict(n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8, head_dim=128,
                            vocab_size=128256, n_ff=14336), 8.03, 8.03),
        ("Mixtral-8x7B", dict(n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8, head_dim=128,
                              vocab_size=32000, n_ff=14336, n_expert=8, n_expert_used=2,
                              moe_ff=14336), 46.7, 12.9),
        ("Qwen3-30B-A3B", dict(n_layers=48, n_embd=2048, n_heads=32, n_kv_heads=4, head_dim=128,
                               vocab_size=151936, n_ff=6144, n_expert=128, n_expert_used=8,
                               moe_ff=768), 30.5, 3.3),
    ],
)
def test_analytic_estimate_reproduces_published_counts(label, config, published_total_b,
                                                       published_active_b):
    total, active = estimate_params_from_arch(**config)
    assert total / 1e9 == pytest.approx(published_total_b, rel=0.02), label
    assert active / 1e9 == pytest.approx(published_active_b, rel=0.05), label


def test_analytic_estimate_returns_zero_when_it_knows_nothing():
    assert estimate_params_from_arch() == (0, 0)
    assert estimate_params_from_arch(n_layers=32) == (0, 0)


def test_estimate_params_falls_back_to_metadata_without_a_tensor_table():
    kv = {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 32,
        "llama.feed_forward_length": 11008,
        "llama.vocab_size": 32000,
        "llama.rope.dimension_count": 128,
    }
    header = read_header_from_bytes(build_synthetic_gguf(kv, []))
    assert header.tensors == []
    estimated = estimate_params(header)
    assert 6.5e9 < estimated < 7.0e9
    assert profile_from_gguf(header).params_total == estimated


# ---------------------------------------------------------------------------------------------
# config.json profiles
# ---------------------------------------------------------------------------------------------
def test_hf_config_maps_every_documented_key():
    config = {
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "intermediate_size": 14336,
        "head_dim": 128,
        "torch_dtype": "bfloat16",
    }
    profile = profile_from_hf_config(config, "meta-llama/Llama-3.1-8B")
    assert profile.source == "config.json"
    assert profile.architecture == "llama"
    assert profile.kind == "dense"
    assert (profile.n_layers, profile.n_embd, profile.n_heads, profile.n_kv_heads) == (32, 4096, 32, 8)
    assert profile.context_native == 131072
    assert profile.vocab_size == 128256
    assert profile.head_dim == 128
    assert profile.quant == "BF16"
    assert profile.weights_bytes == 0          # a config describes a model, not a file
    assert 7.0e9 < profile.params_total < 9.0e9
    assert profile.repo_id == "meta-llama/Llama-3.1-8B"
    assert profile.name == "Llama-3.1-8B"


def test_hf_config_moe_keys():
    config = {
        "model_type": "mixtral",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "vocab_size": 32000,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32768,
    }
    profile = profile_from_hf_config(config, "mistralai/Mixtral-8x7B-v0.1")
    assert profile.kind == "moe"
    assert profile.is_moe
    assert profile.n_expert == 8
    assert profile.n_expert_used == 2
    assert profile.params_active < profile.params_total / 2
    assert 40e9 < profile.params_total < 55e9      # the real Mixtral is 46.7B


def test_hf_config_deepseek_style_expert_aliases():
    config = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 4,
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "intermediate_size": 18432,
        "n_shared_experts": 1,
        "vocab_size": 129280,
    }
    profile = profile_from_hf_config(config, "deepseek-ai/DeepSeek-V3")
    assert profile.n_expert == 256
    assert profile.n_expert_used == 8
    assert profile.params_active < profile.params_total * 0.25


def test_hf_config_reads_the_nested_text_config_of_a_multimodal_repo():
    """Reading the top level would report the vision tower's geometry as the decoder's."""
    config = {
        "model_type": "llava",
        "num_hidden_layers": 2,          # the wrapper, not the language model
        "text_config": {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 32000,
        },
    }
    profile = profile_from_hf_config(config, "org/llava")
    assert profile.n_layers == 32
    assert profile.n_embd == 4096


def test_hf_config_quantization_block_beats_the_dtype():
    config = {
        "model_type": "llama",
        "torch_dtype": "float16",
        "quantization_config": {"quant_method": "awq", "bits": 4},
    }
    assert profile_from_hf_config(config, "org/m").quant == "AWQ-4BIT"


def test_hf_config_falls_back_to_the_architectures_list():
    config = {"architectures": ["MistralForCausalLM"], "num_hidden_layers": 8, "hidden_size": 512}
    assert profile_from_hf_config(config, "org/m").architecture == "MistralForCausalLM"


def test_hf_config_missing_everything_degrades():
    profile = profile_from_hf_config({}, "org/mystery")
    assert profile.source == "config.json"
    assert profile.params_total == 0
    assert profile.n_layers == 0
    assert profile.repo_id == "org/mystery"


def test_hf_config_rejects_a_non_mapping_without_crashing():
    profile = profile_from_hf_config([], "org/m")  # type: ignore[arg-type]
    assert profile.source == "config.json"
    assert profile.params_total == 0


# ---------------------------------------------------------------------------------------------
# Name heuristics — clearly marked as guesses
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name,expected",
    [
        ("meta-llama/Llama-3.1-8B-Instruct", 8_000_000_000),
        ("Qwen/Qwen2.5-Coder-32B-Instruct", 32_000_000_000),
        ("meta-llama/Llama-3.1-70B", 70_000_000_000),
        ("google/gemma-2-27b-it", 27_000_000_000),
        ("TinyLlama-1.1B-Chat-v1.0", 1_100_000_000),
        ("Qwen/Qwen2.5-0.5B", 500_000_000),
        ("meta-llama/Llama-3.1-405B-Instruct", 405_000_000_000),
    ],
)
def test_plain_size_tokens_are_extracted(name, expected):
    profile = profile_from_name(name)
    assert profile.params_total == expected
    assert profile.params_active == expected
    assert profile.kind == "dense"
    assert profile.source == "heuristic"


def test_the_8x7b_moe_shorthand_is_understood():
    profile = profile_from_name("mistralai/Mixtral-8x7B-Instruct-v0.1")
    assert profile.kind == "moe"
    assert profile.n_expert == 8
    assert profile.params_total == 56_000_000_000     # over-counts on purpose; see the docstring
    # The shorthand does not encode top-k, so no routing discount is claimed.
    assert profile.params_active == profile.params_total
    assert profile.n_expert_used == 0
    assert profile.source == "heuristic"


def test_the_total_a_active_shorthand_is_understood():
    """Qwen's ``30B-A3B`` is the one name form that states the active size outright."""
    profile = profile_from_name("Qwen/Qwen3-30B-A3B-Instruct")
    assert profile.kind == "moe"
    assert profile.params_total == 30_000_000_000
    assert profile.params_active == 3_000_000_000
    big = profile_from_name("Qwen3-235B-A22B")
    assert (big.params_total, big.params_active) == (235_000_000_000, 22_000_000_000)


def test_an_unparseable_name_yields_zeros_rather_than_a_wrong_number():
    profile = profile_from_name("some-random-model")
    assert profile.params_total == 0
    assert profile.params_active == 0
    assert profile.source == "heuristic"
    assert profile.name == "some-random-model"
    assert profile_from_name("").source == "heuristic"


def test_the_name_heuristic_leaves_architecture_fields_unknown():
    """A name cannot tell you the layer count; silence is better than a fabrication."""
    profile = profile_from_name("meta-llama/Llama-3.1-8B")
    assert profile.n_layers == 0
    assert profile.n_embd == 0
    assert profile.n_heads == 0
    assert profile.context_native == 0
    assert profile.repo_id == "meta-llama/Llama-3.1-8B"
    assert profile.name == "Llama-3.1-8B"


@pytest.mark.parametrize(
    "name,quant",
    [
        ("Meta-Llama-3-8B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
        ("model.Q8_0.gguf", "Q8_0"),
        ("model-IQ3_XXS.gguf", "IQ3_XXS"),
        ("Llama-3-8B-BF16.gguf", "BF16"),
        ("model-f16.gguf", "F16"),
        ("meta-llama/Llama-3.1-8B-Instruct", ""),
    ],
)
def test_quant_tokens_are_lifted_off_filenames(name, quant):
    assert quant_from_name(name) == quant
    assert profile_from_name(name).quant == quant


def test_version_numbers_are_not_mistaken_for_sizes():
    assert profile_from_name("microsoft/phi-2").params_total == 0
    assert profile_from_name("mistralai/Mistral-7B-Instruct-v0.2").params_total == 7_000_000_000


# ---------------------------------------------------------------------------------------------
# Provenance reporting
# ---------------------------------------------------------------------------------------------
def test_provenance_is_reported_so_a_cli_can_never_print_a_guess_as_a_fact():
    guessed = profile_from_name("Llama-3.1-8B")
    assert not is_authoritative(guessed)
    assert "NAME" in describe_source(guessed)
    assert "unverified" in describe_source(guessed)

    exact = profile_from_gguf(_dense_header())
    assert is_authoritative(exact)
    assert "exact" in describe_source(exact)

    from_config = profile_from_hf_config({"model_type": "llama"}, "org/m")
    assert is_authoritative(from_config)
    assert "config.json" in describe_source(from_config)


def test_unknown_provenance_is_named_rather_than_silently_blessed():
    from forgeloop.fleet.types import ModelProfile

    assert "unknown provenance" in describe_source(ModelProfile(source="vibes"))


# ---------------------------------------------------------------------------------------------
# Determinism and serialization
# ---------------------------------------------------------------------------------------------
def test_profiles_are_deterministic_and_serializable():
    header = _moe_header()
    first = profile_from_gguf(header, repo_id="org/m")
    second = profile_from_gguf(header, repo_id="org/m")
    assert first == second
    assert first.to_dict() == second.to_dict()

    from forgeloop.fleet.types import ModelProfile

    assert ModelProfile.from_json(first.to_json()) == first
