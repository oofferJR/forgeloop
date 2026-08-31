"""Batch-15: MoE expert placement (``forgeloop/fleet/placement.py``).

Hermetic and fast by construction: no network, no GPU, no llama.cpp binary, no model file. The only
"file" in the suite is a synthetic GGUF built in memory by
:func:`forgeloop.fleet.gguf.build_synthetic_gguf`, whose tensor sizes are computed by hand in this
module so that an assertion failure names a wrong *number*, not a wrong *approach*.

The invariants asserted here are the ones whose failure is SILENT on a real machine, which is what
makes them worth a test rather than a code review:

  * **The expert / non-expert split.** Get it wrong for Qwen3-30B-A3B and the planner either refuses
    a model that runs at 2.08 tok/s on a 6 GB card or promises one that OOMs. Asserted against a
    tensor table whose every byte is worked out by hand in the constants at the top of this file.
  * **The solver's monotonicity.** More VRAM must never yield FEWER GPU-resident expert layers, and
    a chosen placement must never exceed the budget it was solved against. Both are properties of
    the algorithm rather than of a fixture, so both are swept.
  * **The ``-ot`` regex, in BOTH directions.** A too-narrow pattern places nothing and llama.cpp
    says nothing; a too-wide one exiles the router or the shared experts, which fire on every token.
    The generated pattern is matched against the real tensor-name strings from the synthetic GGUF
    and the intended set is asserted exactly — every name that must match, and every name that must
    not.
  * **``kv_offload_decision`` on the RTX 2060** — this repository's actual development machine, 6 GB
    of VRAM and ~16 GB of available RAM, which is the box the whole batch exists for.
  * **A dense model comes back "not applicable"** rather than carrying a nonsense ``--cpu-moe``.

Note on regex flavours: llama.cpp compiles an ``-ot`` pattern with C++ ``std::regex`` (ECMAScript)
and matches it with a *search*, while these tests use Python's :mod:`re`. Every construct the
generator emits — ``(?:...)``, ``[0-9]``, ``[a-b]`` ranges, ``|``, ``\\.`` — has identical meaning in
both flavours, and the generator deliberately uses nothing else."""
from __future__ import annotations

import re
from dataclasses import replace

import pytest

from forgeloop.fleet import placement as fp
from forgeloop.fleet.gguf import build_synthetic_gguf, read_header_from_bytes
from forgeloop.fleet.runtimes.llamacpp import HelpCapabilities, build_argv
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelProfile,
    StorageInfo,
)
from forgeloop.fleet.util import GIB, MIB


# =============================================================================================
# A synthetic MoE GGUF with hand-computed tensor sizes
#
# Every dimension here is small enough that the byte totals can be worked out on paper, which is
# the point: the assertions below compare against arithmetic a reviewer can check, not against
# whatever the code happened to produce the first time it ran.
# =============================================================================================
# Small enough to reason about, big enough that one expert layer is a meaningful number of
# megabytes — the solver's interesting behaviour lives in the window between "the fixed VRAM costs"
# and "all the experts", and a toy model whose whole expert pool is 400 KiB has no such window.
N_LAYERS = 12
N_EMBD = 1024
N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 64
VOCAB = 8192
N_EXPERT = 32
N_EXPERT_USED = 4
MOE_FF = 768

#: ggml F16 is block_size 1 / type_size 2, so a tensor's bytes are simply ``prod(dims) * 2``.
F16 = 2
#: ggml F32 is block_size 1 / type_size 4.
F32 = 4

# -- per-layer byte totals, worked out by hand -------------------------------------------------
# attention: q/k/v/o, each [1024, 1024] at F16
ATTN_BYTES = 4 * (N_EMBD * N_EMBD * F16)                       # 4 * 2097152 = 8388608
# two [1024] norms at F32
NORM_BYTES = 2 * (N_EMBD * F32)                                #                 8192
# the ROUTER, [1024, 32] at F32 -- always active, never an "expert" for placement
ROUTER_BYTES = N_EMBD * N_EXPERT * F32                         #               131072
# SHARED experts: gate/up [1024, 768] and down [768, 1024], all F16 -- fire on every token
SHEXP_BYTES = 3 * (N_EMBD * MOE_FF * F16)                      # 3 * 1572864 = 4718592
# ROUTED experts: gate/up [1024, 768, 32] and down [768, 1024, 32], all F16
ROUTED_BYTES = 3 * (N_EMBD * MOE_FF * N_EXPERT * F16)          # 3 * 50331648 = 150994944

NON_EXPERT_PER_LAYER = ATTN_BYTES + NORM_BYTES + ROUTER_BYTES + SHEXP_BYTES   #  13246464
EXPERT_PER_LAYER = ROUTED_BYTES                                              # 150994944

# -- non-repeating tensors ----------------------------------------------------------------------
EMBD_BYTES = VOCAB * N_EMBD * F16                              # 16777216
OUTPUT_BYTES = VOCAB * N_EMBD * F16                            # 16777216
FINAL_NORM_BYTES = N_EMBD * F32                                #     4096
NON_LAYER_BYTES = EMBD_BYTES + OUTPUT_BYTES + FINAL_NORM_BYTES # 33558528


def _layer_tensors(layer: int, *, experts: bool = True) -> list:
    """Every tensor of one repeating layer, with the real llama.cpp names.

    ``experts=False`` builds a DENSE layer inside an otherwise-MoE model, which several real
    architectures do for their first blocks. It is here because the solver must not assume the
    per-layer expert cost is uniform, and a fixture where it is uniform cannot prove that."""
    out = [
        {"name": f"blk.{layer}.attn_q.weight", "dims": [N_EMBD, N_EMBD], "type": "F16"},
        {"name": f"blk.{layer}.attn_k.weight", "dims": [N_EMBD, N_EMBD], "type": "F16"},
        {"name": f"blk.{layer}.attn_v.weight", "dims": [N_EMBD, N_EMBD], "type": "F16"},
        {"name": f"blk.{layer}.attn_output.weight", "dims": [N_EMBD, N_EMBD], "type": "F16"},
        {"name": f"blk.{layer}.attn_norm.weight", "dims": [N_EMBD], "type": "F32"},
        {"name": f"blk.{layer}.ffn_norm.weight", "dims": [N_EMBD], "type": "F32"},
        {"name": f"blk.{layer}.ffn_gate_inp.weight", "dims": [N_EMBD, N_EXPERT], "type": "F32"},
        {"name": f"blk.{layer}.ffn_gate_shexp.weight", "dims": [N_EMBD, MOE_FF], "type": "F16"},
        {"name": f"blk.{layer}.ffn_up_shexp.weight", "dims": [N_EMBD, MOE_FF], "type": "F16"},
        {"name": f"blk.{layer}.ffn_down_shexp.weight", "dims": [MOE_FF, N_EMBD], "type": "F16"},
    ]
    if experts:
        out += [
            {"name": f"blk.{layer}.ffn_gate_exps.weight",
             "dims": [N_EMBD, MOE_FF, N_EXPERT], "type": "F16"},
            {"name": f"blk.{layer}.ffn_up_exps.weight",
             "dims": [N_EMBD, MOE_FF, N_EXPERT], "type": "F16"},
            {"name": f"blk.{layer}.ffn_down_exps.weight",
             "dims": [MOE_FF, N_EMBD, N_EXPERT], "type": "F16"},
        ]
    return out


def moe_gguf_bytes(*, dense_layers: int = 0) -> bytes:
    """A byte-exact synthetic MoE GGUF. ``dense_layers`` leading blocks carry no routed experts."""
    tensors = [
        {"name": "token_embd.weight", "dims": [N_EMBD, VOCAB], "type": "F16"},
    ]
    for layer in range(N_LAYERS):
        tensors += _layer_tensors(layer, experts=layer >= dense_layers)
    tensors += [
        {"name": "output_norm.weight", "dims": [N_EMBD], "type": "F32"},
        {"name": "output.weight", "dims": [N_EMBD, VOCAB], "type": "F16"},
    ]
    kv = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": N_LAYERS,
        "qwen3moe.embedding_length": N_EMBD,
        "qwen3moe.attention.head_count": N_HEADS,
        "qwen3moe.attention.head_count_kv": N_KV_HEADS,
        "qwen3moe.attention.key_length": HEAD_DIM,
        "qwen3moe.expert_count": N_EXPERT,
        "qwen3moe.expert_used_count": N_EXPERT_USED,
        "qwen3moe.expert_feed_forward_length": MOE_FF,
        "qwen3moe.feed_forward_length": MOE_FF,
        "qwen3moe.context_length": 4096,
    }
    return build_synthetic_gguf(kv, tensors)


def moe_header(*, dense_layers: int = 0):
    blob = moe_gguf_bytes(dense_layers=dense_layers)
    return read_header_from_bytes(blob, file_size=len(blob))


def tensor_sum(header) -> int:
    return sum(t.n_bytes for t in header.tensors)


def synthetic_model(**overrides) -> ModelProfile:
    """A ModelProfile matching the synthetic GGUF above."""
    fields = dict(
        repo_id="test/synthetic-moe",
        name="synthetic-moe",
        architecture="qwen3moe",
        kind="moe",
        n_layers=N_LAYERS,
        n_embd=N_EMBD,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        n_expert=N_EXPERT,
        n_expert_used=N_EXPERT_USED,
        context_native=4096,
        quant="f16",
        source="gguf",
    )
    fields.update(overrides)
    return ModelProfile(**fields)


# =============================================================================================
# The real machines this batch is about
# =============================================================================================
def rtx2060() -> HardwareProfile:
    """The ForgeLoop development machine, to the numbers the profiler reports for it.

    RTX 2060 with 6 GB of VRAM and 31.8 GB of RAM of which ~16 GB is available — the box on which
    ``--n-cpu-moe 42 --no-mmap`` turned a 30B MoE from "will not start" into 2.08 tok/s. It is a weak
    machine and that is the entire point of this module."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", model="Intel Core i7", arch="x86_64",
                    physical_cores=6, logical_cores=12, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=int(31.8 * GIB), available_bytes=16 * GIB, kind="ddr4"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 2060", backend="cuda",
                      vram_total_bytes=6 * GIB, vram_available_bytes=int(5.5 * GIB),
                      bandwidth_gbps=336.0, compute_capability="7.5")],
        storage=[StorageInfo(path="C:/models", kind="nvme", free_bytes=400 * GIB,
                             total_bytes=1000 * GIB)],
        os_name="Windows", os_version="10",
    )


def qwen3_30b_a3b() -> ModelProfile:
    """Qwen3-Coder-30B-A3B-Instruct Q4_K_M — the model actually on this machine's disk.

    The architecture numbers are the published ones for the family and the file size is the real
    17.28 GiB of the downloaded GGUF. Nothing here is a performance claim; these are shape facts."""
    return ModelProfile(
        repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        name="Qwen3-Coder-30B-A3B-Instruct",
        architecture="qwen3moe",
        kind="moe",
        params_total=30_532_000_000,
        params_active=3_300_000_000,
        n_layers=48,
        n_embd=2048,
        n_heads=32,
        n_kv_heads=4,
        head_dim=128,
        context_native=262144,
        vocab_size=151936,
        n_expert=128,
        n_expert_used=8,
        quant="q4_k_m",
        weights_bytes=int(17.28 * GIB),
        source="gguf",
    )


def moe_config(**overrides) -> InferenceConfig:
    fields = dict(
        model_path="model.gguf",
        context=4096,
        gpu_layers=N_LAYERS + 1,
        layers_total=N_LAYERS,
        batch=512,
        ubatch=512,
        flash_attn=True,
        mmap=False,
        mode=ExecutionMode.MOE_STREAM,
    )
    fields.update(overrides)
    return InferenceConfig(**fields)


ALL_FLAGS = ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor", "--no-kv-offload")


def unbounded_vram(model, hardware, config, split):
    """VRAM this configuration would take with EVERY expert on the device.

    Used to pick budgets that land in the interesting window without hard-coding a byte count that
    would rot the moment the compute-buffer or backend-context priors move."""
    return fp.solve_cpu_moe(
        model, hardware, config, 1 << 60, split=split, available_flags=ALL_FLAGS
    ).vram_bytes


def partial_budget(model, hardware, config, split, layers_on_host=3):
    """A budget that forces exactly ``layers_on_host`` layers' experts onto the host.

    Derived from the placement arithmetic itself rather than guessed, so the test that uses it is
    testing the solver and not a magic number."""
    per_layer = split.per_layer_expert[-1]
    assert per_layer > 0
    return unbounded_vram(model, hardware, config, split) - layers_on_host * per_layer


# =============================================================================================
# 1. The expert / non-expert split
# =============================================================================================
class TestExpertSplit:
    def test_tensor_table_split_is_exact(self):
        """Every byte of the split matches arithmetic done by hand at the top of this file."""
        header = moe_header()
        total = tensor_sum(header)
        assert total == N_LAYERS * (EXPERT_PER_LAYER + NON_EXPERT_PER_LAYER) + NON_LAYER_BYTES

        split = fp.expert_bytes_detailed(synthetic_model(), total, header=header)

        assert split.basis == "tensor_table"
        assert split.measured is True
        assert split.expert_bytes == N_LAYERS * EXPERT_PER_LAYER == 1_811_939_328
        assert split.non_expert_bytes == total - split.expert_bytes
        assert split.non_layer_bytes == NON_LAYER_BYTES
        assert split.per_layer_expert == (EXPERT_PER_LAYER,) * N_LAYERS
        assert split.per_layer_non_expert == (NON_EXPERT_PER_LAYER,) * N_LAYERS

    def test_router_and_shared_experts_are_not_routed_experts(self):
        """The two exclusions that make or break a MoE plan, asserted on the real names.

        ``ffn_gate_inp`` is the router and ``ffn_*_shexp`` are the shared experts; both run on
        EVERY token. Counting them as routed experts would exile them to host RAM to save a few
        kilobytes and pay for it on every token forever."""
        assert fp.is_routed_expert_tensor("blk.3.ffn_gate_exps.weight")
        assert fp.is_routed_expert_tensor("blk.3.ffn_up_exps.weight")
        assert fp.is_routed_expert_tensor("blk.3.ffn_down_exps.weight")
        assert fp.is_routed_expert_tensor("blk.3.ffn_gate.7.weight")  # un-fused spelling

        assert not fp.is_routed_expert_tensor("blk.3.ffn_gate_inp.weight")
        assert not fp.is_routed_expert_tensor("blk.3.ffn_gate_shexp.weight")
        assert not fp.is_routed_expert_tensor("blk.3.ffn_up_shexp.weight")
        assert not fp.is_routed_expert_tensor("blk.3.ffn_down_shexp.weight")
        assert not fp.is_routed_expert_tensor("blk.3.attn_q.weight")
        assert not fp.is_routed_expert_tensor("token_embd.weight")
        assert not fp.is_routed_expert_tensor("output.weight")

        # ... and the same exclusions must show up in the byte split: the shared experts and the
        # router are a known, non-zero part of the NON-expert pool.
        header = moe_header()
        split = fp.expert_bytes_detailed(synthetic_model(), tensor_sum(header), header=header)
        assert split.per_layer_non_expert[0] == NON_EXPERT_PER_LAYER
        assert ROUTER_BYTES + SHEXP_BYTES == 4_849_664
        assert split.per_layer_non_expert[0] > ATTN_BYTES  # the shexp/router bytes are in there

    def test_dense_layers_inside_a_moe_contribute_zero_experts(self):
        """Per-layer expert cost is read, not assumed uniform — some architectures start dense."""
        header = moe_header(dense_layers=2)
        split = fp.expert_bytes_detailed(
            synthetic_model(), tensor_sum(header), header=header
        )
        assert split.per_layer_expert == (0, 0) + (EXPERT_PER_LAYER,) * (N_LAYERS - 2)
        assert split.expert_bytes == (N_LAYERS - 2) * EXPERT_PER_LAYER

    def test_partition_invariant_holds_on_every_path(self):
        """total == expert + sum(per-layer non-expert) + non-layer, for each basis in the ladder."""
        header = moe_header()
        candidates = [
            fp.expert_bytes_detailed(synthetic_model(), tensor_sum(header), header=header),
            fp.expert_bytes_detailed(qwen3_30b_a3b()),
            fp.expert_bytes_detailed(qwen3_30b_a3b(), moe_ff=768),
        ]
        bases = {c.basis for c in candidates}
        assert bases == {"tensor_table", "active_param_algebra", "architecture"}
        for split in candidates:
            assert split.expert_bytes == sum(split.per_layer_expert)
            assert (
                split.total_bytes
                == split.expert_bytes + sum(split.per_layer_non_expert) + split.non_layer_bytes
            )
            assert split.non_expert_bytes == split.total_bytes - split.expert_bytes

    def test_file_size_residual_lands_on_the_non_expert_side(self):
        """GGUF metadata and alignment padding are charged to the pool that stays on the device."""
        header = moe_header()
        table = tensor_sum(header)
        split = fp.expert_bytes_detailed(synthetic_model(), table + 4096, header=header)
        assert split.expert_bytes == N_LAYERS * EXPERT_PER_LAYER  # unchanged: a fact from the file
        assert split.non_layer_bytes == NON_LAYER_BYTES + 4096
        assert split.total_bytes == table + 4096

    def test_a_prior_below_the_tensor_table_does_not_win(self):
        """A bits-per-weight PRIOR that lands under the file's own tensor sum does not win.

        The total is passed as a quantization here, not as an int, and that is the whole point: the
        ladder in ``memory.weights_bytes_detailed`` treats an int as a real file size (a fact) and a
        quant name as ``params x bpw`` (a prior). Only in the prior case is "the table is bigger
        than the total" evidence that the TOTAL is wrong; see
        :func:`~forgeloop.fleet.placement._header_describes`."""
        header = moe_header()
        table = tensor_sum(header)
        model = replace(synthetic_model(), params_total=1024, weights_bytes=0)
        split = fp.expert_bytes_detailed(model, "q2_k", header=header)
        assert split.total_bytes == table
        assert "below the tensor" in split.note

    def test_a_measured_total_that_contradicts_the_table_rejects_the_header(self):
        """A header from ANOTHER file is refused rather than used to inflate a real file size.

        This is the defect the guard exists for and it was live in production. ``plan`` reads one
        GGUF header per reference, from the first file the hub lists; on
        ``unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`` that is a sharded BF16 whose tensor table sums
        to 61 GB, while the configuration being placed is the 18.6 GB Q4_K_M. Because
        ``_split_from_tensor_table`` resolves a disagreement in the table's favour, wiring that
        header through unguarded would have reported 61 GB of weights for a file a third the size —
        a worse answer than the estimate it replaced."""
        header = moe_header()
        table = tensor_sum(header)
        split = fp.expert_bytes_detailed(qwen3_30b_a3b(), table // 2, header=header)
        assert split.basis != "tensor_table", "a mismatched header must not be treated as this file"
        assert not split.measured or split.basis == "tensor_table"
        assert split.total_bytes == table // 2, "the real file size stands"

    def test_a_matching_header_is_still_used(self):
        """The guard must not cost the exact split in the case it was added to enable."""
        header = moe_header()
        table = tensor_sum(header)
        split = fp.expert_bytes_detailed(synthetic_model(), table + 4096, header=header)
        assert split.basis == "tensor_table" and split.measured

    def test_active_param_algebra_matches_the_architecture_derivation(self):
        """The two estimated paths agree on Qwen3-30B-A3B, which is the point of having both.

        ``routed = (total - active) * n_expert / (n_expert - used)`` and
        ``n_layers * n_expert * 3 * n_embd * moe_ff`` are independent derivations from different
        numbers. On this architecture they land within a percent of each other, which is the
        cross-check that says neither one is nonsense."""
        model = qwen3_30b_a3b()
        algebra = fp.expert_bytes_detailed(model)
        arch = fp.expert_bytes_detailed(model, moe_ff=768)
        assert algebra.basis == "active_param_algebra"
        assert arch.basis == "architecture"
        assert algebra.measured is False and arch.measured is False
        ratio = algebra.expert_bytes / arch.expert_bytes
        assert 0.98 < ratio < 1.02

    def test_qwen3_30b_non_expert_remainder_fits_a_6gb_card(self):
        """The finding this whole module exists for, in one assertion.

        The routed experts are the overwhelming majority of a 17.28 GiB file and the non-expert
        remainder is comfortably under the 6 GB of an RTX 2060 — which is why ``--cpu-moe`` turns
        "will not start" into "runs" on that machine."""
        expert, non_expert = fp.expert_bytes(qwen3_30b_a3b())
        assert expert + non_expert == int(17.28 * GIB)
        assert expert / (expert + non_expert) > 0.90
        assert non_expert < 2 * GIB

    def test_estimated_split_is_labelled_an_estimate(self):
        split = fp.expert_bytes_detailed(qwen3_30b_a3b())
        assert split.measured is False
        assert "ESTIMATE" in split.note
        assert "same average bits per weight" in split.note

    def test_dense_model_splits_to_zero_experts(self):
        dense = ModelProfile(
            repo_id="test/dense", name="dense-8b", kind="dense", params_total=8_000_000_000,
            params_active=8_000_000_000, n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8,
            vocab_size=128256, quant="q4_k_m", weights_bytes=5 * GIB,
        )
        expert, non_expert = fp.expert_bytes(dense)
        assert expert == 0
        assert non_expert == 5 * GIB

    def test_unsplittable_moe_raises_rather_than_returning_zero(self):
        """"Unknown" must never silently become "there are no experts"."""
        blind = ModelProfile(
            repo_id="test/blind-moe", name="blind-moe", kind="moe", n_layers=32, n_embd=2048,
            n_heads=16, n_kv_heads=4, vocab_size=32000, n_expert=8, quant="q4_k_m",
            weights_bytes=20 * GIB,
        )
        with pytest.raises(FleetError) as exc:
            fp.expert_bytes(blind)
        assert "Refusing to guess" in str(exc.value)

    def test_unknown_layer_count_raises(self):
        model = synthetic_model(n_layers=0)
        with pytest.raises(FleetError) as exc:
            fp.expert_bytes(model, 1000, layers_total=0)
        assert "n_layers" in str(exc.value)

    def test_split_is_deterministic(self):
        header = moe_header()
        first = fp.expert_bytes_detailed(synthetic_model(), tensor_sum(header), header=header)
        second = fp.expert_bytes_detailed(synthetic_model(), tensor_sum(header), header=header)
        assert first == second


# =============================================================================================
# 2. The solver
# =============================================================================================
class TestSolveCpuMoe:
    def test_more_vram_never_yields_fewer_gpu_expert_layers(self):
        """Monotonicity, swept rather than argued.

        The solver's exactness rests on ``V(k)`` being non-decreasing in the number of GPU-resident
        expert layers. If that ever stopped holding, the greedy walk would silently return a
        sub-optimal placement — no error, just a slower server. So the property is asserted directly
        across the whole budget range, on a fixture whose per-layer expert cost is deliberately
        NON-uniform (the first two layers are dense)."""
        header = moe_header(dense_layers=2)
        model = synthetic_model()
        config = moe_config()
        hardware = rtx2060()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)

        ceiling = unbounded_vram(model, hardware, config, split) + 64 * MIB
        previous = -1
        for budget in range(0, ceiling, 16 * MIB):
            placement = fp.solve_cpu_moe(
                model, hardware, config, budget, split=split, available_flags=ALL_FLAGS
            )
            assert placement.gpu_expert_layers >= previous, (
                f"budget {budget} gave {placement.gpu_expert_layers} GPU expert layers after "
                f"a smaller budget gave {previous}"
            )
            previous = placement.gpu_expert_layers
        # The two dense layers cost nothing, so at the top of the sweep every layer is "placed".
        assert previous == N_LAYERS

    def test_never_exceeds_the_budget_and_is_maximal(self):
        """A placement that puts experts on the device fits, and one more layer would not.

        Two halves of the same property: the solver is not allowed to over-commit VRAM, and it is
        not allowed to leave a layer on the host that would have fit. The second half is what makes
        ``--n-cpu-moe`` worth having over ``--cpu-moe`` at all."""
        header = moe_header()
        model = synthetic_model()
        config = moe_config()
        hardware = rtx2060()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)

        ceiling = unbounded_vram(model, hardware, config, split) + 64 * MIB
        seen_partial = False
        for budget in range(0, ceiling, 8 * MIB):
            placement = fp.solve_cpu_moe(
                model, hardware, config, budget, split=split, available_flags=ALL_FLAGS
            )
            if placement.gpu_expert_layers > 0:
                assert placement.vram_bytes <= budget
                assert placement.fits is True
            if 0 < placement.gpu_expert_layers < placement.eligible_layers:
                seen_partial = True
                next_layer = placement.per_layer_expert_bytes[placement.n_cpu_moe - 1]
                assert placement.vram_bytes + next_layer > budget, (
                    "one more expert layer would still have fit; the solver left VRAM unused"
                )
        assert seen_partial, "the sweep never produced a partial placement; widen the range"

    def test_tiny_budget_falls_back_to_cpu_moe_and_reports_not_fitting(self):
        header = moe_header()
        model = synthetic_model()
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(), 16 * MIB,
            split=fp.expert_bytes_detailed(model, tensor_sum(header), header=header),
            available_flags=ALL_FLAGS,
        )
        assert placement.applicable is True
        assert placement.flag == "--cpu-moe"
        assert placement.flag_value == ""
        assert placement.gpu_expert_layers == 0
        assert placement.expert_bytes_gpu == 0
        assert placement.expert_bytes_cpu == placement.expert_bytes_total
        assert placement.fits is False
        assert "DOES NOT FIT" in placement.sentence
        assert any("still needs" in note for note in placement.notes)

    def test_huge_budget_needs_no_expert_offload_flag(self):
        header = moe_header()
        model = synthetic_model()
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(), 32 * GIB,
            split=fp.expert_bytes_detailed(model, tensor_sum(header), header=header),
            available_flags=ALL_FLAGS,
        )
        assert placement.flag == ""
        assert placement.extra_flags() == {}
        assert placement.n_cpu_moe == 0
        assert placement.gpu_expert_layers == N_LAYERS
        assert placement.expert_bytes_cpu == 0
        assert "no expert offload is needed" in placement.sentence

    def test_byte_partition_is_conserved(self):
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        hardware = rtx2060()
        config = moe_config()
        budgets = (
            32 * MIB,
            partial_budget(model, hardware, config, split, layers_on_host=9),
            partial_budget(model, hardware, config, split, layers_on_host=3),
            32 * GIB,
        )
        for budget in budgets:
            p = fp.solve_cpu_moe(
                model, hardware, config, budget, split=split, available_flags=ALL_FLAGS
            )
            assert p.expert_bytes_gpu + p.expert_bytes_cpu == p.expert_bytes_total
            assert p.non_expert_bytes_gpu + p.non_expert_bytes_cpu == p.non_expert_bytes_total
            assert p.kv_bytes_gpu + p.kv_bytes_cpu == p.kv_bytes_total

    def test_ngl_below_full_depth_limits_eligibility(self):
        """A layer whose attention is on the host cannot have its experts on the device."""
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(gpu_layers=2), 32 * GIB,
            split=split, available_flags=ALL_FLAGS,
        )
        assert placement.eligible_layers == 2
        assert placement.gpu_expert_layers <= 2
        assert placement.n_cpu_moe >= N_LAYERS - 2
        assert any("-ngl 2" in note for note in placement.notes)

    def test_build_without_n_cpu_moe_uses_an_override_regex(self):
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        budget = partial_budget(model, rtx2060(), moe_config(), split)
        full = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(), budget, split=split, available_flags=ALL_FLAGS
        )
        assert full.flag == "--n-cpu-moe" and full.gpu_expert_layers > 0

        no_n = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(), budget, split=split,
            available_flags=("--cpu-moe", "-ot", "--override-tensor"),
        )
        assert no_n.flag == "--override-tensor"
        assert no_n.gpu_expert_layers == full.gpu_expert_layers
        assert no_n.flag_value.endswith("=CPU")

        # A build whose --help lists only the short spelling must be handed the short spelling,
        # the same rule build_argv applies to every other flag.
        short = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(), budget, split=split,
            available_flags=("--cpu-moe", "-ot"),
        )
        assert short.flag == "-ot"
        assert short.flag_value == no_n.flag_value
        assert short.extra_flags() == {"-ot": no_n.flag_value}

    def test_build_with_only_cpu_moe_is_demoted_and_recosted(self):
        """The returned numbers must describe the server that will ACTUALLY run."""
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(),
            partial_budget(model, rtx2060(), moe_config(), split),
            split=split, available_flags=("--cpu-moe",),
        )
        assert placement.flag == "--cpu-moe"
        assert placement.gpu_expert_layers == 0
        assert placement.expert_bytes_gpu == 0
        assert placement.n_cpu_moe == N_LAYERS
        assert any("demoting to --cpu-moe" in note for note in placement.notes)

    def test_build_with_no_offload_flag_at_all_says_so(self):
        """The one case where the user most needs the truth: nothing could be expressed."""
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(),
            partial_budget(model, rtx2060(), moe_config(), split),
            split=split, available_flags=("--n-gpu-layers",),
        )
        assert placement.flag == ""
        assert placement.fits is False
        assert placement.gpu_expert_layers == placement.eligible_layers
        assert placement.expert_bytes_cpu == 0
        assert "no expert-offload flag is available" in placement.sentence
        assert any("no expert-offload flag at all" in note for note in placement.notes)

    def test_mmap_thrash_is_flagged_with_the_measurement_that_justifies_it(self):
        """The silent penalty. Same flags, same model, --n-cpu-moe 42: 11.2 tok/s prefill with mmap
        against 231.6 without, and 1.68 against 2.08 on decode."""
        model = qwen3_30b_a3b()
        hardware = rtx2060()
        config = InferenceConfig(
            model_path="q.gguf", context=4096, gpu_layers=49, layers_total=48,
            batch=512, ubatch=512, flash_attn=True, mmap=True, mode=ExecutionMode.MOE_STREAM,
        )
        placement = fp.solve_cpu_moe(
            model, hardware, config, int(2.0 * GIB), available_flags=ALL_FLAGS
        )
        assert placement.flag == "--cpu-moe"  # the configuration that was actually measured
        assert any("11.2 tok/s" in note and "231.6" in note for note in placement.notes)

        no_mmap = fp.solve_cpu_moe(
            model, hardware, replace(config, mmap=False), int(2.0 * GIB),
            available_flags=ALL_FLAGS,
        )
        assert not any("mmap risk" in note for note in no_mmap.notes)

    def test_the_batch_15_headline_case(self):
        """Qwen3-30B-A3B on the RTX 2060: the non-expert trunk on the card, the experts in RAM."""
        placement = fp.solve_cpu_moe(
            qwen3_30b_a3b(), rtx2060(), moe_config(gpu_layers=49, layers_total=48, mmap=False),
            int(5.0 * GIB), available_flags=ALL_FLAGS,
        )
        assert placement.applicable is True
        assert placement.fits is True
        assert placement.flag in ("--cpu-moe", "--n-cpu-moe")
        assert placement.expert_bytes_cpu > 10 * GIB
        assert placement.non_expert_bytes_gpu < 2 * GIB
        assert placement.vram_bytes <= int(5.0 * GIB)
        assert placement.split_measured is False
        assert "ESTIMATES" in placement.sentence

    def test_extra_flags_reach_a_real_argv(self):
        """The placement is expressible: build_argv emits it, gated on the build's own --help."""
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(),
            partial_budget(model, rtx2060(), moe_config(), split),
            split=split, available_flags=ALL_FLAGS,
        )
        config = moe_config()
        config.extra.update(placement.extra_flags())
        caps = HelpCapabilities.declared(
            ["--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--host", "--port",
             "--n-cpu-moe", "--cpu-moe", "--flash-attn"],
            valued=["--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--host",
                    "--port", "--n-cpu-moe"],
        )
        result = build_argv(config, caps)
        assert "--n-cpu-moe" in result.argv
        assert result.argv[result.argv.index("--n-cpu-moe") + 1] == placement.flag_value

    def test_solver_is_deterministic(self):
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        args = (model, rtx2060(), moe_config(),
                partial_budget(model, rtx2060(), moe_config(), split))
        first = fp.solve_cpu_moe(*args, split=split, available_flags=ALL_FLAGS)
        second = fp.solve_cpu_moe(*args, split=split, available_flags=ALL_FLAGS)
        assert first == second


# =============================================================================================
# 3. The -ot regex — the failure that is silent in both directions
# =============================================================================================
def _all_tensor_names(header) -> list:
    return [t.name for t in header.tensors]


def _pattern_of(spec: str) -> str:
    """Strip the ``=CPU`` buffer suffix off an ``-ot`` value, leaving the regex."""
    pattern, sep, buffer_type = spec.rpartition("=")
    assert sep == "=" and buffer_type == "CPU"
    return pattern


class TestOverrideTensorSpec:
    def test_matches_exactly_the_intended_layers_expert_tensors(self):
        """Both directions, against the real tensor names from the synthetic GGUF.

        This is the assertion the module exists to be safe about. A pattern that matches too little
        places nothing and llama.cpp reports no error; a pattern that matches too much sends the
        router or the shared experts to host RAM, and those run on every token."""
        header = moe_header()
        names = _all_tensor_names(header)
        assert len(names) == 1 + N_LAYERS * 13 + 2  # embd + 13 per layer + norm + output

        spec = fp.expert_override_pattern([0, 1])
        pattern = re.compile(_pattern_of(spec))

        matched = {name for name in names if pattern.search(name)}
        expected = {
            "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
            "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight",
        }
        assert matched == expected

        # Named explicitly, because "the set difference is empty" hides which one would have broken.
        for name in (
            "blk.0.ffn_gate_inp.weight",       # the ROUTER
            "blk.0.ffn_gate_shexp.weight",     # SHARED experts, all three projections
            "blk.0.ffn_up_shexp.weight",
            "blk.0.ffn_down_shexp.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.2.ffn_gate_exps.weight",      # an expert tensor of a layer NOT in the set
            "blk.3.ffn_down_exps.weight",
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
        ):
            assert not pattern.search(name), f"pattern wrongly matched {name}"

    def test_two_digit_layers_do_not_leak_into_one_digit_ranges(self):
        """``blk.5.`` must not be matched by a pattern built for layers 0-4, and vice versa."""
        spec = fp.expert_override_pattern(range(0, 5))
        pattern = re.compile(_pattern_of(spec))
        for layer in range(0, 5):
            assert pattern.search(f"blk.{layer}.ffn_gate_exps.weight")
        for layer in (5, 15, 50, 105, 500):
            assert not pattern.search(f"blk.{layer}.ffn_gate_exps.weight")

    @pytest.mark.parametrize("hi", [0, 1, 9, 10, 11, 19, 20, 39, 47, 63, 99, 100, 127])
    def test_prefix_ranges_are_exact_over_a_wide_window(self, hi):
        """Compile the generated range and check every layer index from 0 to 999, both ways."""
        spec = fp.expert_override_pattern(range(0, hi + 1))
        pattern = re.compile(_pattern_of(spec))
        for layer in range(0, 1000):
            name = f"blk.{layer}.ffn_up_exps.weight"
            assert bool(pattern.search(name)) is (layer <= hi), (
                f"layer {layer} against range 0..{hi} in {spec}"
            )

    def test_non_contiguous_layer_sets(self):
        """``-ot`` exists partly because ``--n-cpu-moe N`` can only express a prefix."""
        spec = fp.expert_override_pattern([1, 2, 3, 7, 20, 21])
        pattern = re.compile(_pattern_of(spec))
        wanted = {1, 2, 3, 7, 20, 21}
        for layer in range(0, 40):
            assert bool(pattern.search(f"blk.{layer}.ffn_down_exps.weight")) is (layer in wanted)

    def test_unfused_per_expert_spelling_is_covered(self):
        """The older converters emit one tensor per expert; those must be placed too."""
        pattern = re.compile(_pattern_of(fp.expert_override_pattern([3])))
        assert pattern.search("blk.3.ffn_gate.0.weight")
        assert pattern.search("blk.3.ffn_up.15.weight")
        assert not pattern.search("blk.4.ffn_gate.0.weight")
        assert not pattern.search("blk.3.ffn_gate_inp.weight")

    def test_empty_layer_set_returns_none_not_a_pattern_that_matches_nothing(self):
        """An ``-ot`` that matches nothing is accepted by llama.cpp and silently does nothing."""
        assert fp.expert_override_pattern([]) is None
        assert fp.expert_override_pattern(range(0, 0)) is None

    def test_buffer_type_is_selectable(self):
        spec = fp.expert_override_pattern([0], buffer_type="CUDA1")
        assert spec.endswith("=CUDA1")

    def test_spec_from_a_placement(self):
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(),
            partial_budget(model, rtx2060(), moe_config(), split),
            split=split, available_flags=ALL_FLAGS,
        )
        spec = fp.override_tensor_spec(placement)
        assert spec is not None
        pattern = re.compile(_pattern_of(spec))
        cpu_layers = set(range(placement.n_cpu_moe))
        for layer in range(N_LAYERS):
            assert bool(pattern.search(f"blk.{layer}.ffn_gate_exps.weight")) is (layer in cpu_layers)

    def test_spec_is_none_when_nothing_is_on_the_host(self):
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        placement = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(), 32 * GIB, split=split, available_flags=ALL_FLAGS
        )
        assert placement.n_cpu_moe == 0
        assert fp.override_tensor_spec(placement) is None

    def test_spec_is_deterministic(self):
        assert fp.expert_override_pattern(range(0, 39)) == fp.expert_override_pattern(range(0, 39))


# =============================================================================================
# 4. --no-kv-offload
# =============================================================================================
class TestKvOffloadDecision:
    def test_yes_when_the_freed_vram_buys_expert_layers_on_the_2060(self):
        """The RTX 2060 case: 6 GB, a 30B MoE, and a KV cache worth an expert layer or more."""
        model = qwen3_30b_a3b()
        hardware = rtx2060()
        config = InferenceConfig(
            model_path="q.gguf", context=16384, gpu_layers=49, layers_total=48,
            batch=512, ubatch=512, flash_attn=True, mmap=False, mode=ExecutionMode.MOE_STREAM,
        )
        decision = fp.kv_offload_decision(
            model, config, hardware, vram_budget=int(5.0 * GIB), available_flags=ALL_FLAGS
        )
        assert bool(decision) is True
        assert decision.no_kv_offload is True
        assert decision.layers_gained >= 1
        assert decision.expert_layers_with > decision.expert_layers_without
        assert decision.kv_bytes_freed > 0
        assert "YES" in decision.reason
        # The cost side must be stated and must NOT be quantified — nothing measured it.
        assert "NOT quantified" in decision.reason

    def test_no_when_the_freed_vram_would_be_left_empty(self):
        """Freeing VRAM you then leave empty is a pure loss, and the reason must say exactly that."""
        model = qwen3_30b_a3b()
        hardware = rtx2060()
        config = InferenceConfig(
            model_path="q.gguf", context=4096, gpu_layers=49, layers_total=48,
            batch=512, ubatch=512, flash_attn=True, mmap=False, mode=ExecutionMode.MOE_STREAM,
        )
        decision = fp.kv_offload_decision(
            model, config, hardware, vram_budget=64 * GIB, available_flags=ALL_FLAGS
        )
        assert bool(decision) is False
        assert decision.layers_gained == 0
        assert "pure loss" in decision.reason
        assert "unused" in decision.reason

    def test_no_when_the_cache_is_smaller_than_an_expert_layer(self):
        """A tiny context frees less than one expert layer costs, so it buys nothing."""
        model = qwen3_30b_a3b()
        hardware = rtx2060()
        config = InferenceConfig(
            model_path="q.gguf", context=512, gpu_layers=49, layers_total=48,
            batch=512, ubatch=512, flash_attn=True, cache_type_k="q8_0", cache_type_v="q8_0",
            mmap=False, mode=ExecutionMode.MOE_STREAM,
        )
        decision = fp.kv_offload_decision(
            model, config, hardware, vram_budget=int(5.0 * GIB), available_flags=ALL_FLAGS
        )
        assert bool(decision) is False
        assert decision.layers_gained == 0
        assert "pure loss" in decision.reason

    def test_already_set_is_reported_not_re_recommended(self):
        model = qwen3_30b_a3b()
        config = InferenceConfig(
            model_path="q.gguf", context=16384, gpu_layers=49, layers_total=48,
            flash_attn=True, mmap=False, mode=ExecutionMode.MOE_STREAM,
            extra={"no-kv-offload": ""},
        )
        decision = fp.kv_offload_decision(model, config, rtx2060(), vram_budget=int(5.0 * GIB))
        assert bool(decision) is False
        assert "already sets" in decision.reason

    def test_dense_model_is_not_applicable(self):
        dense = ModelProfile(
            repo_id="test/dense", name="dense-8b", kind="dense", params_total=8_000_000_000,
            params_active=8_000_000_000, n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8,
            head_dim=128, vocab_size=128256, quant="q4_k_m", weights_bytes=5 * GIB,
        )
        config = InferenceConfig(model_path="d.gguf", context=4096, gpu_layers=33, layers_total=32,
                                 flash_attn=True, mode=ExecutionMode.HYBRID)
        decision = fp.kv_offload_decision(dense, config, rtx2060(), vram_budget=int(5.0 * GIB))
        assert bool(decision) is False
        assert "dense model" in decision.reason
        assert "max_gpu_layers_for" in decision.reason

    def test_no_gpu_is_not_applicable(self):
        cpu_only = HardwareProfile(
            cpu=CpuInfo(vendor="test", model="cpu", arch="x86_64", physical_cores=16,
                        logical_cores=32),
            memory=MemoryInfo(total_bytes=256 * GIB, available_bytes=200 * GIB),
            gpus=[], os_name="Linux",
        )
        decision = fp.kv_offload_decision(
            qwen3_30b_a3b(),
            InferenceConfig(model_path="q.gguf", context=4096, layers_total=48),
            cpu_only,
        )
        assert bool(decision) is False
        assert "no accelerator" in decision.reason

    def test_missing_budget_says_it_applied_no_margin(self):
        decision = fp.kv_offload_decision(
            qwen3_30b_a3b(),
            InferenceConfig(model_path="q.gguf", context=8192, gpu_layers=49, layers_total=48,
                            flash_attn=True, mmap=False, mode=ExecutionMode.MOE_STREAM),
            rtx2060(),
        )
        assert any("NO safety margin" in note for note in decision.notes)
        assert decision.vram_budget == int(5.5 * GIB)

    def test_decision_is_deterministic(self):
        model = qwen3_30b_a3b()
        config = InferenceConfig(
            model_path="q.gguf", context=16384, gpu_layers=49, layers_total=48,
            flash_attn=True, mmap=False, mode=ExecutionMode.MOE_STREAM,
        )
        a = fp.kv_offload_decision(model, config, rtx2060(), vram_budget=int(5.0 * GIB))
        b = fp.kv_offload_decision(model, config, rtx2060(), vram_budget=int(5.0 * GIB))
        assert a == b


# =============================================================================================
# 5. The memory estimate for a placement
# =============================================================================================
class TestEstimatePlacement:
    def _estimate(self, budget=None):
        header = moe_header()
        model = synthetic_model()
        config = moe_config()
        hardware = rtx2060()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        if budget is None:
            budget = partial_budget(model, hardware, config, split)
        placement = fp.solve_cpu_moe(
            model, hardware, config, budget, split=split, available_flags=ALL_FLAGS
        )
        return placement, fp.estimate_placement(model, config, hardware, placement)

    def test_breakdown_carries_the_class_split_not_a_layer_fraction(self):
        placement, estimate = self._estimate()
        b = estimate.breakdown
        assert b["expert_total"] == placement.expert_bytes_total
        assert b["expert_vram"] + b["expert_ram"] == b["expert_total"]
        assert b["non_expert_vram"] + b["non_expert_ram"] == b["non_expert_total"]
        assert b["weights_total"] == b["expert_total"] + b["non_expert_total"]
        assert b["moe_n_cpu_moe"] == placement.n_cpu_moe
        assert b["moe_gpu_expert_layers"] == placement.gpu_expert_layers
        assert b["moe_layers_total"] == N_LAYERS

    def test_totals_agree_with_the_placement(self):
        placement, estimate = self._estimate()
        assert estimate.vram_bytes == placement.vram_bytes
        assert estimate.ram_bytes == placement.ram_bytes
        assert estimate.total_bytes == placement.vram_bytes + placement.ram_bytes
        assert estimate.kv_bytes == placement.kv_bytes_total
        assert estimate.compute_bytes == placement.compute_bytes
        assert estimate.runtime_bytes == placement.runtime_bytes
        assert estimate.disk_bytes == 0

    def test_provenance_flags_are_flags_and_are_honest(self):
        _, measured = self._estimate()
        assert measured.breakdown["expert_split_measured"] == 1

        model = qwen3_30b_a3b()
        config = moe_config(gpu_layers=49, layers_total=48)
        hardware = rtx2060()
        placement = fp.solve_cpu_moe(
            model, hardware, config, int(5.0 * GIB), available_flags=ALL_FLAGS
        )
        estimate = fp.estimate_placement(model, config, hardware, placement)
        assert estimate.breakdown["expert_split_measured"] == 0
        assert estimate.breakdown["moe_placement_applicable"] == 1

    def test_mmap_thrash_risk_flag(self):
        model = qwen3_30b_a3b()
        hardware = rtx2060()
        hot = InferenceConfig(
            model_path="q.gguf", context=4096, gpu_layers=49, layers_total=48,
            flash_attn=True, mmap=True, mode=ExecutionMode.MOE_STREAM,
        )
        placement = fp.solve_cpu_moe(model, hardware, hot, int(2.0 * GIB),
                                     available_flags=ALL_FLAGS)
        assert fp.estimate_placement(model, hot, hardware, placement).breakdown[
            "mmap_thrash_risk"
        ] == 1
        cold = replace(hot, mmap=False)
        assert fp.estimate_placement(model, cold, hardware, placement).breakdown[
            "mmap_thrash_risk"
        ] == 0

    def test_compute_buffer_is_charged_to_both_sides(self):
        """The same deliberate over-statement ``memory.estimate`` makes for a HYBRID split."""
        _, estimate = self._estimate()
        assert estimate.breakdown["compute_vram"] == estimate.breakdown["compute_ram"]
        assert estimate.breakdown["compute_vram"] == estimate.compute_bytes


# =============================================================================================
# 6. Dense models and other non-applicable inputs
# =============================================================================================
def dense_model() -> ModelProfile:
    return ModelProfile(
        repo_id="Qwen/Qwen3-4B", name="Qwen3-4B", architecture="qwen3", kind="dense",
        params_total=4_022_000_000, params_active=4_022_000_000, n_layers=36, n_embd=2560,
        n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
        quant="q4_k_m", weights_bytes=int(2.3 * GIB), source="gguf",
    )


class TestNotApplicable:
    def test_dense_model_returns_a_clean_not_applicable_placement(self):
        """Not a nonsense ``--cpu-moe`` on a model with no experts to move."""
        config = InferenceConfig(model_path="d.gguf", context=4096, gpu_layers=37,
                                 layers_total=36, flash_attn=True, mode=ExecutionMode.FULL_GPU)
        placement = fp.solve_cpu_moe(dense_model(), rtx2060(), config, int(5.0 * GIB),
                                     available_flags=ALL_FLAGS)
        assert placement.applicable is False
        assert placement.flag == ""
        assert placement.flag_value == ""
        assert placement.extra_flags() == {}
        assert placement.n_cpu_moe == 0
        assert placement.gpu_expert_layers == 0
        assert placement.expert_bytes_total == 0
        assert placement.vram_bytes == 0
        assert "dense model" in placement.sentence
        assert "max_gpu_layers_for" in placement.sentence
        assert fp.override_tensor_spec(placement) is None

        estimate = fp.estimate_placement(dense_model(), config, rtx2060(), placement)
        assert estimate.vram_bytes == 0
        assert estimate.total_bytes == 0
        assert estimate.breakdown == {"moe_placement_applicable": 0}

    def test_machine_with_no_gpu(self):
        cpu_only = HardwareProfile(
            cpu=CpuInfo(vendor="test", model="cpu", arch="x86_64", physical_cores=16,
                        logical_cores=32),
            memory=MemoryInfo(total_bytes=256 * GIB, available_bytes=200 * GIB),
            gpus=[], os_name="Linux",
        )
        placement = fp.solve_cpu_moe(
            qwen3_30b_a3b(), cpu_only,
            moe_config(gpu_layers=0, layers_total=48), 0, available_flags=ALL_FLAGS,
        )
        assert placement.applicable is False
        assert "no accelerator" in placement.sentence

    def test_ngl_zero_is_not_applicable(self):
        """``--cpu-moe`` on a CPU-only configuration is a no-op flag, not a placement."""
        placement = fp.solve_cpu_moe(
            qwen3_30b_a3b(), rtx2060(),
            moe_config(gpu_layers=0, layers_total=48), int(5.0 * GIB),
            available_flags=ALL_FLAGS,
        )
        assert placement.applicable is False
        assert placement.flag == ""
        assert "no-op on a CPU-only configuration" in placement.sentence

    def test_unknown_layer_count(self):
        model = replace(qwen3_30b_a3b(), n_layers=0)
        placement = fp.solve_cpu_moe(
            model, rtx2060(),
            InferenceConfig(model_path="q.gguf", context=4096, gpu_layers=49, layers_total=0),
            int(5.0 * GIB),
        )
        assert placement.applicable is False
        assert "layer count is unknown" in placement.sentence


# =============================================================================================
# 7. Config reading — must agree with memory.py or a plan and its estimate describe two servers
# =============================================================================================
class TestConfigReading:
    @pytest.mark.parametrize(
        "extra,expected",
        [
            ({}, False),
            ({"no-kv-offload": ""}, True),
            ({"no_kv_offload": ""}, True),
            ({"nkvo": "1"}, True),
            ({"no-kv-offload": "0"}, False),
            ({"no-kv-offload": "false"}, False),
        ],
    )
    def test_no_kv_offload_spellings(self, extra, expected):
        config = InferenceConfig(model_path="m.gguf", extra=dict(extra))
        assert fp.no_kv_offload_requested(config) is expected

    def test_agrees_with_the_memory_estimator(self):
        """The two modules must read the same config the same way."""
        from forgeloop.fleet import memory as fm

        for extra in ({}, {"nkvo": ""}, {"no_kv_offload": "1"}, {"no-kv-offload": "no"}):
            config = InferenceConfig(model_path="m.gguf", extra=dict(extra))
            assert fp.no_kv_offload_requested(config) is fm._no_kv_offload(config)

    def test_no_kv_offload_removes_all_kv_from_vram(self):
        header = moe_header()
        model = synthetic_model()
        split = fp.expert_bytes_detailed(model, tensor_sum(header), header=header)
        without = fp.solve_cpu_moe(model, rtx2060(), moe_config(), 700 * MIB, split=split,
                                   available_flags=ALL_FLAGS)
        with_flag = fp.solve_cpu_moe(
            model, rtx2060(), moe_config(extra={"no-kv-offload": ""}), 700 * MIB,
            split=split, available_flags=ALL_FLAGS,
        )
        assert without.kv_bytes_gpu > 0
        assert with_flag.kv_bytes_gpu == 0
        assert with_flag.kv_bytes_cpu == with_flag.kv_bytes_total
        assert with_flag.gpu_expert_layers >= without.gpu_expert_layers
