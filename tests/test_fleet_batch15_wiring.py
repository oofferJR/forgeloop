"""Batch-15: the five levers wired into the optimizer, the launcher and the command line.

The five decisions themselves — expert offload, ``--no-mmap``, ``--no-kv-offload``, speculative
decoding, the prompt cache — are owned and tested by
``tests/test_fleet_{placement,residency,speculative,promptcache}.py``. **This file tests the
WIRING**, which is a different thing and fails in different ways: a lever that fires where it does
not apply, a retired flag spelling that creeps back onto a command line, a launch that uses a
plan-time memory reading which stopped being true during the download, jargon leaking into the
default view, or the whole pre-Batch-15 search quietly changing shape.

Hermetic and fast by construction: no GPU, no model file, no llama.cpp binary, no network, no clock.
Every hardware and model profile is built in this module, every runtime is a fake, and the CLI is
driven through ``cli.main(argv, deps=...)`` with the same fully-faked dependency set
``tests/test_fleet_cli.py`` uses.

Six contracts, each of which is a way this batch could rot silently:

1. **Each lever appears only where it applies, and never otherwise.** Every one of the five is a
   switch that is OFF in the overwhelming majority of circumstances, and a switch that quietly
   turns itself on is worse than no switch: ``--cpu-moe`` on a dense model, ``--no-mmap`` on a
   machine with room to spare, ``--no-kv-offload`` that frees VRAM nothing then uses.
2. **The retired speculative-decoding spellings can never be emitted.** On the llama.cpp build
   installed on the ForgeLoop development machine (b10588, CUDA) ``--draft-max`` and ``--draft-min``
   are gone, and passing one is a hard argument error: the server does not start. This is asserted
   in both directions — no rule produces one, and one arriving through ``extra`` is DROPPED with a
   reason rather than passed through.
3. **The real measurements pin the ORDER OF MAGNITUDE of the new code paths.** Qwen3-4B Q4_K_M
   fully on GPU measured 27 tok/s; Qwen3-Coder-30B-A3B-Instruct Q4_K_M with
   ``--n-cpu-moe 42 --no-mmap`` measured 2.08 tok/s decode and 231.6 tok/s prefill on an RTX 2060
   with 6 GB of VRAM. The analytic predictor is an upper bound on DECODE and says so, so what is
   pinned is that its decode figures land *above* the measurements and *within a factor of ten* of
   them — the assertion that would have caught a units error, a wrong memory pool, or a placement
   priced as if it streamed weights over PCIe. **No coefficient anywhere is fitted to these
   points**, and the test asserts that too, by checking the recorded table still holds exactly the
   measured values. Prefill is deliberately NOT bounded: it is the one path the arithmetic gets
   wrong in the pessimistic direction, and the test that used to pin it pinned a figure (0.38 tok/s)
   that did not survive re-measurement — see :data:`forgeloop.fleet.predict.MEASURED_LOAD_FAILURES`
   for what happened to the configuration it was attributed to.
4. **The launch-time residency recheck actually flips a decision.** A plan made when 48 GiB was
   free must not launch with mmap when 8 GiB is free, and the change must be narrated.
5. **The default view stays free of the new jargon while ``--advanced`` carries it.**
6. **The plain single-GPU dense case is unchanged.** Nothing applies, nothing is appended, and the
   configurations ``candidates.generate`` emits carry no Batch-15 key at all.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from forgeloop.fleet import candidates as fc
from forgeloop.fleet import cli as fleet_cli
from forgeloop.fleet import memory as fmem
from forgeloop.fleet import placement as fp
from forgeloop.fleet import predict as pr
from forgeloop.fleet import promptcache as fpc
from forgeloop.fleet import residency as fres
from forgeloop.fleet import session as S
from forgeloop.fleet import speculative as fspec
from forgeloop.fleet.runtimes import llamacpp as lcpp
from forgeloop.fleet.runtimes.base import RuntimeHandle
from forgeloop.fleet.runtimes.llamacpp import HelpCapabilities, build_argv
from forgeloop.fleet.types import (
    Candidate,
    CpuInfo,
    ExecutionMode,
    Feasibility,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    Profile,
    RuntimeProfile,
    StorageInfo,
    UserPreference,
)
from forgeloop.fleet.util import GIB


# =============================================================================================
# Machines
# =============================================================================================
def rtx2060() -> HardwareProfile:
    """The ForgeLoop development machine: RTX 2060 6 GB, 31.8 GB RAM with ~16 GB available, NVMe.

    Every measurement quoted anywhere in this batch was taken here, so every test that compares a
    prediction against one of them has to be run against this profile and no other."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", model="Intel Core i7", arch="x86_64",
                    physical_cores=6, logical_cores=12, flags={"avx2"}, base_mhz=3000.0),
        memory=MemoryInfo(total_bytes=int(31.8 * GIB), available_bytes=16 * GIB, kind="ddr4"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 2060", backend="cuda",
                      vram_total_bytes=6 * GIB, vram_available_bytes=int(5.5 * GIB),
                      bandwidth_gbps=336.0, compute_capability="7.5")],
        storage=[StorageInfo(path="C:/models", kind="nvme", free_bytes=400 * GIB,
                             total_bytes=1000 * GIB)],
        os_name="Windows", os_version="10",
    )


def roomy_gpu(*, available_ram: int = 48 * GIB, total_ram: int = 64 * GIB) -> HardwareProfile:
    """A comfortable single-GPU desktop: 24 GB card, plenty of RAM, nothing under pressure.

    This is the machine on which NOTHING in Batch 15 is supposed to happen, which makes it the
    fixture for the regression: a dense model here must produce exactly the search it produced
    before the levers existed."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="AuthenticAMD", model="Ryzen 9", arch="x86_64",
                    physical_cores=12, logical_cores=24, flags={"avx2"}, base_mhz=3600.0),
        memory=MemoryInfo(total_bytes=total_ram, available_bytes=available_ram, kind="ddr5"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 4090", backend="cuda",
                      vram_total_bytes=24 * GIB, vram_available_bytes=23 * GIB,
                      bandwidth_gbps=1008.0, compute_capability="8.9")],
        storage=[StorageInfo(path="/models", kind="nvme", free_bytes=2000 * GIB,
                             total_bytes=4000 * GIB)],
        os_name="Linux", os_version="6.8",
    )


def cpu_only() -> HardwareProfile:
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", model="Xeon", arch="x86_64",
                    physical_cores=16, logical_cores=32, flags={"avx2"}, base_mhz=2800.0),
        memory=MemoryInfo(total_bytes=256 * GIB, available_bytes=200 * GIB, kind="ddr4"),
        gpus=[],
        storage=[StorageInfo(path="/models", kind="nvme", free_bytes=1000 * GIB,
                             total_bytes=2000 * GIB)],
        os_name="Linux", os_version="6.8",
    )


# =============================================================================================
# Models
# =============================================================================================
def qwen3_30b_a3b() -> ModelProfile:
    """Qwen3-Coder-30B-A3B-Instruct Q4_K_M — the 17.28 GiB file actually on this machine's disk.

    Shape facts only: the published architecture numbers and the real downloaded size. Nothing
    here is a performance claim."""
    return ModelProfile(
        repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        name="Qwen3-Coder-30B-A3B-Instruct",
        architecture="qwen3moe", kind="moe",
        params_total=30_532_000_000, params_active=3_300_000_000,
        n_layers=48, n_embd=2048, n_heads=32, n_kv_heads=4, head_dim=128,
        context_native=262144, vocab_size=151936, n_expert=128, n_expert_used=8,
        quant="q4_k_m", weights_bytes=int(17.28 * GIB), source="gguf",
    )


def qwen3_4b() -> ModelProfile:
    """Qwen3-4B Q4_K_M — the 2.33 GiB file on this machine, measured at 27 tok/s fully on GPU."""
    return ModelProfile(
        repo_id="Qwen/Qwen3-4B", name="Qwen3-4B",
        architecture="qwen3", kind="dense",
        params_total=4_022_000_000, params_active=4_022_000_000,
        n_layers=36, n_embd=2560, n_heads=32, n_kv_heads=8, head_dim=128,
        context_native=32768, vocab_size=151936,
        quant="q4_k_m", weights_bytes=int(2.33 * GIB), source="gguf",
    )


def dense_8b() -> ModelProfile:
    return ModelProfile(
        repo_id="org/Qwen3-8B", name="Qwen3-8B", architecture="qwen3", kind="dense",
        params_total=8_190_000_000, params_active=8_190_000_000,
        n_layers=36, n_embd=4096, n_heads=32, n_kv_heads=8, head_dim=128,
        context_native=32768, vocab_size=151936,
        quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf",
    )


RUNTIME = RuntimeProfile(name="llama.cpp", version="b10588", available=True,
                         backends=["cuda", "cpu"], features={"flash_attn", "kv_quant",
                                                             "moe_offload"})

#: The flag vocabulary of the build installed on the development machine, restricted to the
#: spellings this batch cares about. Taken from that build's own ``--help``; nothing is assumed.
B10588_FLAGS = (
    "--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor", "--no-kv-offload", "-nkvo",
    "-md", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min",
    "--cache-reuse", "--slot-save-path", "--parallel", "-np", "--cont-batching", "--keep",
    "--kv-unified", "--swa-full", "--no-mmap", "--ctx-size", "-c", "--n-gpu-layers", "-ngl",
    "--model", "-m", "--host", "--port", "--threads", "-t",
)


def moe_config(**overrides) -> InferenceConfig:
    fields = dict(
        runtime="llama.cpp", model_path="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        context=4096, gpu_layers=49, layers_total=48,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=6,
        flash_attn=True, mmap=True, mode=ExecutionMode.MOE_STREAM,
    )
    fields.update(overrides)
    return InferenceConfig(**fields)


def dense_config(**overrides) -> InferenceConfig:
    fields = dict(
        runtime="llama.cpp", model_path="Qwen3-8B-Q4_K_M.gguf",
        context=8192, gpu_layers=36, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=2048, ubatch=512, threads=12,
        flash_attn=True, mmap=True, mode=ExecutionMode.FULL_GPU,
    )
    fields.update(overrides)
    return InferenceConfig(**fields)


def pref(**overrides) -> UserPreference:
    fields = dict(profile=Profile.BALANCED)
    fields.update(overrides)
    return UserPreference(**fields)


def levers_for(model, hardware, config, weights, **kwargs):
    """``{name: Lever}`` for one base configuration — the whole chain, refusals included."""
    records = fc.levers(model, hardware, pref(), config, weights,
                        available_flags=B10588_FLAGS, **kwargs)
    assert [r.name for r in records] == list(fc.LEVER_ORDER), \
        "levers() must return one record per LEVER_ORDER entry, applicable or not"
    return {r.name: r for r in records}


# =============================================================================================
# 1. Each lever appears only where it applies
# =============================================================================================
class TestExpertOffloadAppliesOnlyToAMoeOnASmallCard:
    def test_it_applies_to_a_30b_moe_on_a_6gb_card(self):
        """The case the batch exists for: 17.28 GiB of weights, 6 GB of VRAM."""
        got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(), int(17.28 * GIB))
        lever = got["expert_offload"]
        assert lever.applies is True
        assert lever.config is not None
        placed = lever.config.extra
        assert any(k in placed for k in ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor")), \
            f"expert offload applied but emitted no placement flag: {placed}"
        # The owning module's own decision travels with the record, and it is the one that fits.
        assert lever.data.applicable is True and lever.data.fits is True

    def test_it_does_not_apply_to_a_dense_model(self):
        got = levers_for(dense_8b(), rtx2060(), dense_config(), 5_027_782_400)
        lever = got["expert_offload"]
        assert lever.applies is False
        assert "dense model" in lever.reason
        assert lever.config is None

    def test_it_does_not_apply_without_an_accelerator(self):
        got = levers_for(qwen3_30b_a3b(), cpu_only(),
                         moe_config(gpu_layers=0, mode=ExecutionMode.CPU_RAM),
                         int(17.28 * GIB))
        assert got["expert_offload"].applies is False
        assert "no accelerator" in got["expert_offload"].reason

    def test_it_does_not_apply_when_the_moe_already_fits_the_card(self):
        """A 30B MoE on a 24 GB card needs no placement, and inventing one would cost bandwidth."""
        got = levers_for(qwen3_30b_a3b(), roomy_gpu(), moe_config(), int(17.28 * GIB))
        lever = got["expert_offload"]
        assert lever.applies is False
        assert lever.data is not None and lever.data.n_cpu_moe == 0


class TestNoMmapAppliesOnlyNearTheRamCeiling:
    def test_it_applies_when_the_resident_set_approaches_available_ram(self):
        """The measured case: --cpu-moe puts ~15 GiB in host RAM on a box with ~16 GiB free."""
        got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(), int(17.28 * GIB))
        lever = got["no_mmap"]
        assert lever.applies is True
        assert lever.config is not None and lever.config.mmap is False
        assert lever.data.state in (fres.Residency.TIGHT, fres.Residency.OVER)

    def test_it_does_not_apply_with_room_to_spare(self):
        got = levers_for(dense_8b(), roomy_gpu(), dense_config(), 5_027_782_400)
        lever = got["no_mmap"]
        assert lever.applies is False
        assert lever.data.state is fres.Residency.COMFORTABLE

    def test_it_does_not_apply_twice(self):
        """A configuration that already loads without mmap has nothing left for this lever to do."""
        got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(mmap=False), int(17.28 * GIB))
        assert got["no_mmap"].applies is False
        assert "already loads without mmap" in got["no_mmap"].reason

    def test_an_undetected_ram_figure_is_a_refusal_and_not_a_crash(self):
        """residency.classify raises rather than guess; the lever must turn that into a reason."""
        blind = replace(rtx2060(), memory=MemoryInfo(total_bytes=0, available_bytes=0))
        got = levers_for(qwen3_30b_a3b(), blind, moe_config(), int(17.28 * GIB))
        assert got["no_mmap"].applies is False
        assert "could not be judged" in got["no_mmap"].reason


class TestNoKvOffloadAppliesOnlyWhenItBuysResidentWeights:
    def test_it_never_applies_to_a_dense_model(self):
        got = levers_for(dense_8b(), rtx2060(), dense_config(), 5_027_782_400)
        assert got["no_kv_offload"].applies is False

    def test_when_it_applies_it_bought_at_least_one_expert_layer(self):
        """Freeing VRAM you then leave empty is a pure loss, so the lever must never do it.

        Swept across a range of contexts rather than asserted at one, because the interesting
        property is a rule about the trade and not the behaviour of a single fixture."""
        for context in (4096, 8192, 16384, 32768):
            got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(context=context),
                             int(17.28 * GIB))
            lever = got["no_kv_offload"]
            if lever.applies:
                assert lever.data.layers_gained >= 1, (
                    f"-nkvo was recommended at context {context} without converting the freed "
                    f"VRAM into a single device-resident expert layer")
                # The UNDERSCORED spelling: memory.estimate and placement.solve_cpu_moe both read
                # `no_kv_offload`, and a flag-shaped key would leave them sizing a VRAM cache the
                # server is not going to allocate. build_argv maps it to whichever spelling the
                # build's --help lists.
                assert "no_kv_offload" in (lever.config.extra if lever.config else {})

    def test_it_does_not_apply_twice(self):
        got = levers_for(qwen3_30b_a3b(), rtx2060(),
                         moe_config(extra={"no_kv_offload": "1"}), int(17.28 * GIB))
        assert got["no_kv_offload"].applies is False


class _FakeSpec:
    """A :class:`~forgeloop.fleet.speculative.SpecConfig`-shaped object, duck-typed on purpose.

    ``candidates`` cannot import ``speculative`` (that module imports ``predict``, which imports
    ``candidates``), so the lever reads the object structurally. A fake here is therefore testing
    the real contract rather than dodging it."""

    def __init__(self, *, enabled=True, path="/models/Qwen3-0.6B-Q4_K_M.gguf", n_max=5):
        self.enabled = enabled
        self.reason = "" if enabled else "nothing suitable was found"
        self.draft_path = path
        self.draft_repo = "Qwen/Qwen3-0.6B"
        self.n_max = n_max
        self.cost_ratio = 0.09
        #: The REAL prior object from the owning module, not a stand-in. The prior is the whole
        #: uncertainty of this feature, and a fake one would let a test pass while the arithmetic
        #: that consumes it had drifted.
        self.acceptance = fspec.SAME_LINEAGE_SAME_TUNE
        self.notes = ("the acceptance rate behind this is a PRIOR and has not been measured",)

    def describe(self):
        return "speculative decoding: Qwen/Qwen3-0.6B in host RAM"

    def apply_to_config(self, config, caps=None):
        merged = dict(config.extra)
        merged["--spec-draft-n-max"] = str(self.n_max)
        return replace(config, draft_model=self.draft_path, extra=merged)


class TestSpeculativeAppliesOnlyWithADraft:
    def test_it_does_not_apply_without_one(self):
        got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(), int(17.28 * GIB))
        lever = got["speculative"]
        assert lever.applies is False
        assert "--draft MODEL" in lever.reason

    def test_a_disabled_spec_is_reported_with_its_own_reason(self):
        got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(), int(17.28 * GIB),
                         spec=_FakeSpec(enabled=False))
        assert got["speculative"].applies is False
        assert got["speculative"].reason == "nothing suitable was found"

    def test_an_enabled_spec_puts_the_draft_on_the_configuration(self):
        got = levers_for(qwen3_30b_a3b(), rtx2060(), moe_config(), int(17.28 * GIB),
                         spec=_FakeSpec())
        lever = got["speculative"]
        assert lever.applies is True
        assert lever.config.draft_model == "/models/Qwen3-0.6B-Q4_K_M.gguf"
        assert lever.config.extra["--spec-draft-n-max"] == "5"
        assert any("PRIOR" in note for note in lever.notes), \
            "a speculative lever must carry the acceptance-rate caveat to the user"


class TestPromptCacheAppliesOnlyToAnAgentWorkload:
    def test_no_declared_workload_leaves_it_alone(self):
        got = levers_for(dense_8b(), roomy_gpu(), dense_config(), 5_027_782_400)
        assert got["prompt_cache"].applies is False
        assert "--workload agent" in got["prompt_cache"].reason

    @pytest.mark.parametrize("workload", ["chat", "batch"])
    def test_the_other_workloads_are_refused_by_name(self, workload):
        got = levers_for(dense_8b(), roomy_gpu(), dense_config(), 5_027_782_400,
                         workload=workload)
        lever = got["prompt_cache"]
        assert lever.applies is False
        assert workload in lever.reason

    def test_agent_applies_and_emits_the_cache_flags(self):
        got = levers_for(dense_8b(), roomy_gpu(), dense_config(), 5_027_782_400,
                         workload="agent")
        lever = got["prompt_cache"]
        assert lever.applies is True
        assert "--cache-reuse" in lever.config.extra
        assert lever.config.extra["parallel"]

    def test_an_unknown_workload_is_a_caller_error_and_is_raised(self):
        """Silently defaulting an agent workload to chat hands it the profile that turns the
        cache OFF, which is the opposite of what was asked. That must never happen quietly."""
        with pytest.raises(Exception) as excinfo:
            levers_for(dense_8b(), roomy_gpu(), dense_config(), 5_027_782_400,
                       workload="whatever")
        assert "unknown workload" in str(excinfo.value)


def test_the_chain_is_cumulative_and_ordered():
    """Each applying lever's config contains every earlier one, in LEVER_ORDER."""
    records = fc.levers(qwen3_30b_a3b(), rtx2060(), pref(), moe_config(), int(17.28 * GIB),
                        available_flags=B10588_FLAGS, workload="agent", spec=_FakeSpec())
    seen_expert = False
    for record in records:
        if not record.applies:
            continue
        if record.name == "expert_offload":
            seen_expert = True
        elif seen_expert:
            assert any(k in record.config.extra
                       for k in ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor")), \
                f"{record.name} dropped the expert placement solved before it"


def test_the_known_bad_intermediate_is_never_emitted():
    """Expert offload WITH mmap, when the mmap lever went on to fire, is measured at a tenth of
    the prefill speed of the very next entry in the chain (11.2 vs 231.6 tok/s, same model, same
    flags, and 1.68 vs 2.08 on decode).
    Spending a candidate slot on it could only ever win by accident on a noisy benchmark."""
    applied: list = []
    configs = fc.lever_configs(qwen3_30b_a3b(), rtx2060(), pref(), moe_config(),
                               int(17.28 * GIB), available_flags=B10588_FLAGS, applied=applied)
    by_name = {r.name: r for r in applied}
    assert by_name["expert_offload"].applies and by_name["no_mmap"].applies
    for config in configs:
        placed = any(k in config.extra
                     for k in ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor"))
        assert not (placed and config.mmap), \
            "a placement that put gigabytes in host RAM was emitted with mmap still on"


# =============================================================================================
# 2. The retired speculative-decoding flag spellings
# =============================================================================================
def caps(*flags) -> HelpCapabilities:
    known = flags or B10588_FLAGS
    return HelpCapabilities(flags=frozenset(known),
                            placeholders={f: "N" for f in known}, source="help")


def test_the_two_retired_flag_lists_are_the_same_list():
    """A rename that reappears in one module and not the other is exactly the drift this guards."""
    assert tuple(lcpp.RETIRED_SPEC_FLAGS) == tuple(fspec.RETIRED_SPEC_FLAGS)
    assert "--draft-max" in lcpp.RETIRED_SPEC_FLAGS
    assert "--draft-min" in lcpp.RETIRED_SPEC_FLAGS


def test_a_retired_spelling_in_extra_is_dropped_with_a_reason_not_passed_through():
    """On b10588 these are a hard argument error: the server does not start.

    So the drop message must say "ForgeLoop never emits this", not "this build does not have it" —
    a capability probe cannot rescue a configuration that names one, because the same flag would be
    silently dropped on one build and accepted on a third."""
    config = moe_config(draft_model="/models/draft.gguf",
                        extra={"--draft-max": "8", "--draft-min": "2"})
    result = build_argv(config, caps())
    assert "--draft-max" not in result.argv
    assert "--draft-min" not in result.argv
    assert any("--draft-max" in d and "never emits" in d for d in result.dropped)
    assert any("--draft-min" in d and "never emits" in d for d in result.dropped)


def test_no_rule_in_the_builder_can_produce_a_retired_spelling():
    """Swept over a configuration that turns on every Batch-15 lever at once, on a build that
    accepts everything — the case with the most chances to emit the wrong thing."""
    config = moe_config(
        mmap=False,
        draft_model="/models/Qwen3-0.6B-Q4_K_M.gguf",
        extra={
            "--n-cpu-moe": "39", "--no-kv-offload": "", "--cache-reuse": "64",
            "--slot-save-path": "/cache/slots/abc", "parallel": "2",
            "--spec-draft-n-max": "5", "--spec-draft-n-min": "1", "--spec-draft-p-min": "0.75",
        },
    )
    result = build_argv(config, caps())
    for retired in lcpp.RETIRED_SPEC_FLAGS:
        assert retired not in result.argv, f"{retired} reached the command line"
    assert "--spec-draft-n-max" in result.argv
    assert "-md" in result.argv or "--spec-draft-model" in result.argv


class TestEveryNewFlagIsGatedLikeEveryOtherFlag:
    def test_they_are_emitted_when_the_build_has_them(self):
        config = moe_config(
            mmap=False,
            extra={"--n-cpu-moe": "39", "--no-kv-offload": "", "--cache-reuse": "64",
                   "--slot-save-path": "/cache/slots/abc", "parallel": "2"},
        )
        argv = build_argv(config, caps()).argv
        assert "--n-cpu-moe" in argv and argv[argv.index("--n-cpu-moe") + 1] == "39"
        assert "--no-kv-offload" in argv or "-nkvo" in argv
        assert "--cache-reuse" in argv and argv[argv.index("--cache-reuse") + 1] == "64"
        assert "--slot-save-path" in argv
        assert "--parallel" in argv or "-np" in argv
        assert "--no-mmap" in argv

    def test_they_are_dropped_with_a_reason_when_the_build_lacks_them(self):
        """A build without --cpu-moe does not merely run a mixture-of-experts more slowly on a
        card too small for it: it does not start. The drop message has to say so."""
        minimal = caps("--model", "-m", "--ctx-size", "-c", "--host", "--port")
        config = moe_config(extra={"--cpu-moe": "", "--no-kv-offload": "", "--cache-reuse": "64"})
        result = build_argv(config, minimal)
        assert "--cpu-moe" not in result.argv
        assert "--no-kv-offload" not in result.argv and "-nkvo" not in result.argv
        assert "--cache-reuse" not in result.argv
        assert any("will not start" in d for d in result.dropped)

    def test_exactly_one_expert_placement_flag_is_ever_emitted(self):
        """`extra` carrying two placements must not produce a command line with both."""
        config = moe_config(extra={"--cpu-moe": "", "--n-cpu-moe": "39",
                                   "-ot": r"blk\.(?:0|1)\.ffn_gate_exps\.=CPU"})
        argv = build_argv(config, caps()).argv
        emitted = [f for f in ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor")
                   if f in argv]
        assert emitted == ["--n-cpu-moe"], f"contradictory placements on one command line: {emitted}"


# =============================================================================================
# 3. The order-of-magnitude pin on the two real measurements
# =============================================================================================
#: The two figures this repository has actually measured, on the machine :func:`rtx2060` describes.
#: Repeated here rather than imported so the test fails loudly if the table in ``predict`` is ever
#: quietly edited to make a prediction look better.
MEASURED_4B_DECODE_TPS = 27.0
MEASURED_30B_DECODE_TPS = 2.08
MEASURED_30B_PREFILL_TPS = 231.6

#: How far the analytic predictor is allowed to be from a measurement before this test calls it a
#: modelling error rather than a known optimism. One order of magnitude — deliberately loose,
#: because the number being bounded is an upper bound over unmeasured hardware constants and the
#: purpose here is to catch a WRONG MECHANISM (bytes charged to the wrong memory pool, a placement
#: priced as if it streamed weights over PCIe, a units error), not to certify accuracy.
ORDER_OF_MAGNITUDE = 10.0


def test_the_measured_table_still_holds_the_measured_values():
    """Nothing may edit the record of what was measured, and nothing may fit to it.

    ``predict.MEASURED_CALIBRATION_POINTS`` exists to document which numbers are real and to give
    this file something to pin against. It is not a lookup table and no function reads it; if a
    future change starts consulting it, this test still passes but the docstring above it stops
    being true — which is why the module says so in its own words, and why the values are asserted
    here from constants written out by hand."""
    table = pr.MEASURED_CALIBRATION_POINTS
    assert table[("Qwen3-4B Q4_K_M", "fully on GPU")][0] == MEASURED_4B_DECODE_TPS
    decode, prefill = table[("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42 --no-mmap")]
    assert decode == MEASURED_30B_DECODE_TPS
    assert prefill == MEASURED_30B_PREFILL_TPS
    # The configuration the table USED to carry a rate for. It is recorded as a load failure now,
    # and a rate for it must never come back without somebody making it load first.
    assert ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--cpu-moe --no-mmap") not in table
    assert ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M",
            "--cpu-moe --no-mmap") in pr.MEASURED_LOAD_FAILURES


#: The verification run, written out by hand here so an edit to the table has to be an edit in two
#: places. Same machine, same binary, same file, back to back.
MEASURED_30B_NCMOE_NOMMAP_TPS = 2.08
MEASURED_30B_NCMOE_MAPPED_TPS = 1.68
MEASURED_30B_LAYER_HYBRID_TPS = 0.489


def test_the_verification_run_is_recorded_with_its_two_orderings():
    """The two facts the Batch-15 measurements established, pinned as inequalities.

    Recording the numbers is not the point; the point is the two ORDERINGS they establish, because
    those are what the planner now relies on. If a future edit moves a value in a way that breaks
    either ordering, the code that depends on it has become wrong and this fails."""
    table = pr.MEASURED_CALIBRATION_POINTS
    ncmoe = table[("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42 --no-mmap")][0]
    mapped = table[("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42, mapped")][0]
    layer = table[
        ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "-ngl 11/48 layer-fraction hybrid, mapped")][0]
    assert ncmoe == MEASURED_30B_NCMOE_NOMMAP_TPS
    assert mapped == MEASURED_30B_NCMOE_MAPPED_TPS
    assert layer == MEASURED_30B_LAYER_HYBRID_TPS
    # 1. --no-mmap beats mmap on the same placement. This is the `no_mmap` lever's whole premise.
    assert ncmoe > mapped
    # 2. Expert offload beats a layer-fraction split on the same file. This is what
    #    `plan._drop_dominated_moe_hybrids` encodes, and it is a 4x-plus gap, not a tie-break.
    assert ncmoe > 4 * layer
    # 3. The mmap penalty lives in PREFILL, not decode. Stated as an ordering because the two were
    #    conflated for a whole batch: the decode pair is 1.24x and the prefill pair is 20.7x, and a
    #    module that quotes one while claiming the other is what this asserts against.
    ncmoe_prefill = table[("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42 --no-mmap")][1]
    mapped_prefill = table[("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42, mapped")][1]
    assert (ncmoe_prefill / mapped_prefill) > 4 * (ncmoe / mapped)


def test_a_layer_fraction_hybrid_loses_to_expert_offload_for_a_moe():
    """The dominance rule: measured 4.3x on decode, so the slower split must not be rankable above
    it."""
    from forgeloop.fleet import plan as fplan

    hardware, model = rtx2060(), qwen3_30b_a3b()
    base = InferenceConfig(runtime="llama.cpp", model_path="m-Q4_K_M.gguf", context=8192,
                           gpu_layers=11, layers_total=48, mode=ExecutionMode.HYBRID)
    offload = replace(base, gpu_layers=49, mode=ExecutionMode.MOE_STREAM,
                      extra={"--n-cpu-moe": "43"}, mmap=False)
    p = fplan.Plan(reference="x")
    p.model, p.hardware = model, hardware

    kept = fplan._drop_dominated_moe_hybrids(
        [fplan.Candidate(config=base, model=model), fplan.Candidate(config=offload, model=model)], p)
    assert [c.config.mode for c in kept] == [ExecutionMode.MOE_STREAM]
    assert p.notes and "every token" in p.notes[-1]

    # With no expert-offload candidate to compare against, the hybrid is the whole search and is
    # kept: a dominance rule may never empty the list.
    p2 = fplan.Plan(reference="x")
    p2.model, p2.hardware = model, hardware
    only = [fplan.Candidate(config=base, model=model)]
    assert fplan._drop_dominated_moe_hybrids(only, p2) == only

    # A dense model has no expert/trunk distinction, so the rule must not touch it. `is_moe` is a
    # derived property, so denseness is expressed the way the profile expresses it.
    dense = replace(model, kind="dense", n_expert=0)
    p3 = fplan.Plan(reference="x")
    p3.model, p3.hardware = dense, hardware
    both = [fplan.Candidate(config=base, model=dense), fplan.Candidate(config=offload, model=dense)]
    assert fplan._drop_dominated_moe_hybrids(both, p3) == both


def test_a_4b_fully_on_gpu_lands_within_an_order_of_magnitude_of_27_tps():
    hardware = rtx2060()
    model = qwen3_4b()
    config = InferenceConfig(
        runtime="llama.cpp", model_path="Qwen3-4B-Q4_K_M.gguf", context=8192,
        gpu_layers=37, layers_total=36, cache_type_k="f16", cache_type_v="f16",
        batch=2048, ubatch=512, threads=6, flash_attn=True, mmap=True,
        mode=ExecutionMode.FULL_GPU,
    )
    estimate = fmem.estimate(model, config, hardware)
    prediction = pr.predict(model, config, hardware, estimate)
    ratio = prediction.decode_tps / MEASURED_4B_DECODE_TPS
    assert 1.0 <= ratio <= ORDER_OF_MAGNITUDE, (
        f"predicted {prediction.decode_tps:.1f} tok/s against a measured "
        f"{MEASURED_4B_DECODE_TPS} tok/s ({ratio:.1f}x). The analytic basis is an upper bound, so "
        f"it must be optimistic; being off by more than {ORDER_OF_MAGNITUDE:.0f}x means the "
        f"mechanism is wrong, not the constants")


def test_a_30b_moe_under_expert_offload_lands_within_an_order_of_magnitude_of_the_measurement():
    """The new code path, against the measurement that justifies the whole batch.

    This is the assertion that would fail if :func:`predict.expert_offload_view` went back to
    pricing ``--cpu-moe`` as "the routed experts cross PCIe on every token": that mechanism
    understates the rate by orders of magnitude in one direction, and pricing the same placement as
    a plain layer fraction overstates it in the other."""
    hardware = rtx2060()
    model = qwen3_30b_a3b()
    config = moe_config(mmap=False, extra={"--cpu-moe": ""})
    placement = fp.solve_cpu_moe(
        model, hardware, config, int(5.0 * GIB),
        available_flags=("--cpu-moe",), quant_or_file_size=int(17.28 * GIB),
    )
    assert placement.applicable and placement.flag == "--cpu-moe"
    estimate = fp.estimate_placement(model, config, hardware, placement)
    prediction = pr.predict(model, config, hardware, estimate)
    ratio = prediction.decode_tps / MEASURED_30B_DECODE_TPS
    assert 1.0 <= ratio <= ORDER_OF_MAGNITUDE, (
        f"predicted {prediction.decode_tps:.2f} tok/s against a measured "
        f"{MEASURED_30B_DECODE_TPS} tok/s ({ratio:.1f}x) for expert offload on an RTX 2060")


def test_the_expert_offload_prefill_figure_is_labelled_as_untrustworthy():
    """The one place the order-of-magnitude bound is NOT claimed, and it is said out loud.

    Measured prefill for this placement was 231.6 tok/s and the arithmetic comes out near 27 — an
    order of magnitude PESSIMISTIC, the opposite sign to every other error in the module. Reporting
    a figure that wrong without the warning would be the quiet kind of wrong, so the warning is a
    test. (This test previously pinned the string "0.38 tok/s"; that measurement did not survive
    re-measurement, and the configuration it was attributed to does not load on this machine.)"""
    hardware = rtx2060()
    model = qwen3_30b_a3b()
    config = moe_config(mmap=False, extra={"--cpu-moe": ""})
    placement = fp.solve_cpu_moe(model, hardware, config, int(5.0 * GIB),
                                 available_flags=("--cpu-moe",),
                                 quant_or_file_size=int(17.28 * GIB))
    prediction = pr.predict(model, config, hardware,
                            fp.estimate_placement(model, config, hardware, placement))
    text = " ".join(prediction.notes)
    assert "231.6 tok/s prefill" in text
    assert "PESSIMISTICALLY" in text
    assert "fleet bench" in text
    assert "0.38" not in text, "the superseded prefill figure must not come back"


def test_the_vram_estimate_lands_close_to_what_the_card_actually_used():
    """The one number that decides whether a plan STARTS, checked against a real ``nvidia-smi``.

    ``predict.MEASURED_VRAM_MIB`` records device memory while each measured placement was serving.
    The estimator reports PROCESS demand and ``nvidia-smi`` reports the whole card, so the
    comparison subtracts the 552 MiB idle desktop baseline of the machine those numbers came from.

    The bound is deliberately tight — 25% either way, not an order of magnitude — because unlike a
    token rate this is arithmetic over bytes ForgeLoop can enumerate, and being wrong by more than a
    quarter of it on a 6 GB card is the difference between a server that starts and one that does
    not. Being wrong LOW is the dangerous direction and is what this would have caught when the
    expert split was estimated from a shard-truncated parameter count: the non-expert trunk came out
    243 MB light, against a plan reporting 325 MB of headroom."""
    hardware, model = rtx2060(), qwen3_30b_a3b()
    key = ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42 --no-mmap")
    measured_total_mib = pr.MEASURED_VRAM_MIB[key]
    idle_baseline_mib = 552
    measured_process_mib = measured_total_mib - idle_baseline_mib

    config = replace(
        moe_config(mmap=False, extra={"--n-cpu-moe": "42"}),
        context=8192, cache_type_k="f16", cache_type_v="f16",
    )
    placement = fp.solve_cpu_moe(model, hardware, config, int(5.0 * GIB),
                                 available_flags=("--n-cpu-moe",),
                                 quant_or_file_size=int(17.28 * GIB))
    estimate = fp.estimate_placement(model, config, hardware, placement)
    predicted_mib = estimate.vram_bytes / (1024 * 1024)
    ratio = predicted_mib / measured_process_mib
    assert 0.75 <= ratio <= 1.25, (
        f"estimated {predicted_mib:.0f} MiB of VRAM against {measured_process_mib} MiB actually "
        f"used ({ratio:.2f}x). On a 6 GB card this term is what decides whether the server starts")


def test_the_contiguous_host_buffer_risk_is_raised_and_is_not_sold_as_a_threshold():
    """``--no-mmap`` makes llama.cpp ask for the whole host expert set as ONE buffer.

    No other check in the package asks that question — feasibility and residency both compare
    TOTALS — and it is the question that decided whether the planned configuration started. The
    note must be raised, and it must state the non-determinism rather than imply a threshold,
    because the same buffer size both loaded and failed on different runs of the same machine."""
    hardware, model = rtx2060(), qwen3_30b_a3b()
    config = moe_config(mmap=False, extra={"--cpu-moe": ""})
    placement = fp.solve_cpu_moe(model, hardware, config, int(5.0 * GIB),
                                 available_flags=("--cpu-moe",),
                                 quant_or_file_size=int(17.28 * GIB))
    text = " ".join(placement.notes)
    assert "contiguous-allocation risk" in text
    assert "ONE buffer" in text
    assert "both loaded and failed" in text, (
        "the finding IS the non-determinism; a paraphrase would round it into a threshold")
    assert "ggml_backend_cpu_buffer_type_alloc_buffer" in text, (
        "the user has to be able to recognise the failure in the log")

    # Mapped: no contiguous allocation is made, so the note must not fire.
    mapped = fp.solve_cpu_moe(model, hardware, replace(config, mmap=True), int(5.0 * GIB),
                              available_flags=("--cpu-moe",),
                              quant_or_file_size=int(17.28 * GIB))
    assert not any("contiguous-allocation risk" in n for n in mapped.notes)


def test_plan_adopts_the_levered_configuration_so_it_matches_what_serve_launches():
    """``fleet plan`` must print the configuration ``fleet serve`` will launch, not the one the
    lever chain was solved against.

    The regression this pins: ``serve`` assigned ``chain.config`` onto the chosen candidate and
    ``plan`` did not, so ``plan`` printed ``--n-cpu-moe 42`` with the KV cache on the card while the
    lever block underneath announced ``no_kv_offload APPLIED`` — and ``serve`` then launched a
    different placement with a different memory split. ``plan.adopt`` is the shared step, and it
    re-sizes, re-gates and re-predicts rather than only swapping the config, because the estimate
    and the prediction hang off the same candidate."""
    from forgeloop.fleet import plan as fplan

    hardware, model = rtx2060(), qwen3_30b_a3b()
    base = moe_config(mmap=False)
    p = fplan.Plan(reference="x")
    p.model, p.hardware, p.pref = model, hardware, pref()
    p.chosen = fplan.Candidate(config=base, model=model,
                               estimate=fmem.estimate(model, base, hardware))
    before = p.chosen.estimate.vram_bytes

    # 42 rather than 43 because on this machine the window is exactly that narrow: 43 and above is
    # short on RAM, 40 and below is short on VRAM, and only 41-42 clears both. That is worth knowing
    # on its own, and it is why `adopt` re-gates instead of assigning.
    levered = replace(base, extra={"--n-cpu-moe": "42"})
    notes = fplan.adopt(p, levered)

    assert p.config.extra == {"--n-cpu-moe": "42"}, "the adopted configuration must be installed"
    assert p.chosen.estimate.vram_bytes != before, (
        "adopt must RE-SIZE; leaving the old estimate is how a plan describes a server that is not "
        "the one about to run")
    assert notes == []


def test_adopt_refuses_a_configuration_that_does_not_fit_rather_than_installing_it():
    """A lever chain that proposes something infeasible must not be launched on that authority.

    Before ``adopt`` existed, ``serve`` assigned the chain's configuration unconditionally and never
    re-gated it — so a chain whose output the plan's own screen would have rejected was launched
    anyway. On the development machine that was not hypothetical: the ``--no-kv-offload`` lever
    moved 768 MB of KV cache into host RAM without checking the RAM side, producing a configuration
    577 MB over what the machine can allocate."""
    from forgeloop.fleet import plan as fplan

    hardware, model = rtx2060(), qwen3_30b_a3b()
    base = moe_config(mmap=False, extra={"--n-cpu-moe": "43"})
    p = fplan.Plan(reference="x")
    p.model, p.hardware, p.pref = model, hardware, pref()
    p.chosen = fplan.Candidate(config=base, model=model,
                               estimate=fmem.estimate(model, base, hardware))

    # A context far beyond anything this card can hold: the gate must refuse it.
    absurd = replace(base, context=1_048_576)
    notes = fplan.adopt(p, absurd)

    assert p.config.context == base.context, "the planned configuration must survive a bad proposal"
    assert notes and "kept the planned configuration" in notes[0]


def test_a_speculative_prediction_costs_confidence_and_says_the_rate_is_a_prior():
    """Speculation multiplies the decode figure by an ASSUMED acceptance rate. A prediction that
    did that without lowering its own confidence would be presenting an assumption as a model."""
    hardware = rtx2060()
    model = qwen3_4b()
    config = InferenceConfig(
        runtime="llama.cpp", model_path="Qwen3-4B-Q4_K_M.gguf", context=8192,
        gpu_layers=37, layers_total=36, batch=2048, ubatch=512, threads=6,
        flash_attn=True, mmap=True, mode=ExecutionMode.FULL_GPU,
    )
    estimate = fmem.estimate(model, config, hardware)
    plain = pr.predict(model, config, hardware, estimate)
    speculative = pr.predict(model, config, hardware, estimate, spec=_FakeSpec())
    assert speculative.confidence < plain.confidence
    assert speculative.decode_tps != plain.decode_tps,         "a sized speculation must actually move the decode arithmetic"
    text = " ".join(speculative.notes).lower()
    assert "acceptance rate" in text
    assert "not been measured" in text
    assert "prior" in text


def test_prompt_caching_does_not_quietly_improve_the_headline_ttft():
    """The first request really does pay the cold prefill. Moving ``ttft_s`` because a later turn
    will be cheaper would be a promise about a request that has not happened yet."""
    hardware = rtx2060()
    model = qwen3_4b()
    config = InferenceConfig(
        runtime="llama.cpp", model_path="Qwen3-4B-Q4_K_M.gguf", context=8192,
        gpu_layers=37, layers_total=36, batch=2048, ubatch=512, threads=6,
        flash_attn=True, mmap=True, mode=ExecutionMode.FULL_GPU,
    )
    estimate = fmem.estimate(model, config, hardware)
    plan = fpc.cache_config(model, config, hardware, fpc.Workload.AGENT,
                            available_flags=B10588_FLAGS)
    plain = pr.predict(model, config, hardware, estimate)
    cached = pr.predict(model, config, hardware, estimate, prompt_cache=plan)
    assert cached.ttft_s == plain.ttft_s
    assert len(cached.notes) > len(plain.notes), \
        "the prompt cache must be modelled explicitly in the notes, not folded into the number"


# =============================================================================================
# 4. The launch-time residency recheck
# =============================================================================================
def _cpu_plan(path: str, hardware: HardwareProfile):
    """A plan whose configuration keeps every weight in host RAM — the only case mmap decides."""
    from forgeloop.fleet.hub import HubRef
    from forgeloop.fleet.plan import Plan

    model = dense_8b()
    config = InferenceConfig(
        runtime="llama.cpp", model_path=path, context=4096, gpu_layers=0, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=8,
        flash_attn=False, mmap=True, mode=ExecutionMode.CPU_RAM, host="127.0.0.1", port=11455,
    )
    return Plan(
        reference=path, ref=HubRef(kind="local_file", path=path),
        hardware=hardware, model=model, runtime=RUNTIME, model_files=[],
        chosen=Candidate(config=config, model=model,
                         feasibility=Feasibility(True, "fits", 1 << 30),
                         prediction=PerfPrediction(decode_tps=8.0, basis="analytic")),
        stage="done",
    )


class _RecordingAdapter:
    name = "llama.cpp"

    def __init__(self):
        self.launched = []

    def launch(self, config):
        self.launched.append(config)
        return RuntimeHandle(pid=4242, popen=None, base_url=f"http://{config.host}:{config.port}",
                             config=config, started_at=100.0, ready_at=104.0,
                             command=["llama-server"])

    def stop(self, handle):
        return None

    def health(self, handle):
        return True

    def metrics(self, handle):
        return {"alive": True}


def test_the_recheck_flips_mmap_when_memory_moved_between_planning_and_launching(tmp_path):
    """A plan made with 48 GiB free must not launch with mmap when 8 GiB is free.

    This is the whole reason the decision is made twice. Same model, same flags, measured on the
    development machine: 11.2 tok/s prefill with mmap against 231.6 without, with nothing in the
    log."""
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 128)
    plan = _cpu_plan(str(path), roomy_gpu(available_ram=48 * GIB))

    planned_config, quiet = S.recheck_residency(plan, plan.config,
                                                hardware_now=roomy_gpu(available_ram=48 * GIB))
    assert planned_config.mmap is True and quiet == [], \
        "an unchanged memory picture must change nothing and say nothing"

    tight = roomy_gpu(available_ram=8 * GIB)
    changed, narration = S.recheck_residency(plan, plan.config, hardware_now=tight)
    assert changed.mmap is False
    assert narration, "a launch that does not match the plan must say so"
    text = " ".join(narration)
    assert "available RAM moved" in text
    assert "--no-mmap" in text


def test_start_launches_the_rechecked_configuration_and_narrates_it(tmp_path):
    """End to end through ``session.start`` with an injected adapter: no process, no socket."""
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 128)
    plan = _cpu_plan(str(path), roomy_gpu(available_ram=48 * GIB))
    adapter = _RecordingAdapter()

    session = S.start(plan, adapter=adapter, hardware_now=roomy_gpu(available_ram=8 * GIB))
    try:
        assert adapter.launched, "nothing was launched"
        assert adapter.launched[0].mmap is False, \
            "the launcher was handed the plan's stale mmap decision"
        assert any("available RAM moved" in note for note in session.notes)
    finally:
        session.stop()


def test_start_leaves_an_unchanged_picture_completely_alone(tmp_path):
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 128)
    plan = _cpu_plan(str(path), roomy_gpu(available_ram=48 * GIB))
    adapter = _RecordingAdapter()

    session = S.start(plan, adapter=adapter, hardware_now=roomy_gpu(available_ram=48 * GIB))
    try:
        assert adapter.launched[0].mmap is True
        assert adapter.launched[0].key() == plan.config.key()
        assert not [n for n in session.notes if "available RAM moved" in n]
    finally:
        session.stop()


def test_a_memory_snapshot_that_cannot_be_read_is_said_out_loud_not_assumed(tmp_path):
    """ForgeLoop will not re-judge a plan against a snapshot it does not have, and will not
    pretend it did. `refresh_memory` returning None is the platform-honest outcome, not an error."""
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 128)
    plan = _cpu_plan(str(path), roomy_gpu(available_ram=48 * GIB))
    # A probe that blew up, and a probe that ran and learned nothing, are both "we could not look".
    assert S.refresh_memory(plan.hardware, detect=lambda: None) is None
    assert S.refresh_memory(plan.hardware,
                            detect=lambda: replace(plan.hardware, memory=MemoryInfo())) is None

    def _explodes():
        raise OSError("the memory status call failed")

    assert S.refresh_memory(plan.hardware, detect=_explodes) is None


def test_refresh_memory_transplants_only_the_memory_record():
    """The GPU, the CPU and the storage picture are what every OTHER number in the plan was
    computed against. Swapping in a half-populated snapshot of them would silently re-base the
    estimate this recheck exists to re-judge."""
    planned = roomy_gpu(available_ram=48 * GIB)
    fresh = replace(rtx2060(), memory=MemoryInfo(total_bytes=64 * GIB, available_bytes=9 * GIB))
    merged = S.refresh_memory(planned, detect=lambda: fresh)
    assert merged.memory.available_bytes == 9 * GIB
    assert merged.primary_gpu.name == planned.primary_gpu.name
    assert merged.cpu.physical_cores == planned.cpu.physical_cores


# =============================================================================================
# 5. The command line: default view plain, --advanced complete
# =============================================================================================
def test_the_workload_choices_match_the_enum():
    """``build_parser`` may not import ``promptcache`` (it must stay cheap), so the choices are
    written out. That duplication is guarded rather than avoided."""
    assert tuple(fleet_cli.WORKLOAD_CHOICES) == tuple(m.value for m in fpc.Workload)


def _cli_deps(the_plan, root, **overrides):
    """The CLI's whole world, faked. Nothing here can reach a disk, a socket or a GPU.

    ``root`` is where the fleet cache is pretended to be, so a prompt-cache plan computes a slot
    path under a ``tmp_path`` and never near the developer's real cache."""
    class _Adapter:
        name = "llama.cpp"

        def detect(self, **kwargs):
            return RUNTIME

        def capabilities(self, **kwargs):
            return caps()

    base = dict(
        detect=lambda quick=True: the_plan.hardware,
        plan=lambda reference, **kw: the_plan,
        adapter=lambda name: _Adapter(),
        is_offline=lambda: True,
        confirm=lambda question: False,
        wait=lambda session: None,
        cache_root=lambda: root,
    )
    base.update(overrides)
    return fleet_cli.Deps(**base)


def _plan_for_cli(hardware, model, config):
    from forgeloop.fleet.hub import HubRef
    from forgeloop.fleet.plan import Plan

    estimate = fmem.estimate(model, config, hardware)
    return Plan(
        reference="org/Qwen3-8B", ref=HubRef(kind="repo", repo_id="org/Qwen3-8B", revision="main"),
        hardware=hardware, model=model, runtime=RUNTIME,
        model_files=[ModelFile(repo_id="org/Qwen3-8B", filename="Qwen3-8B-Q4_K_M.gguf",
                               size_bytes=5_027_782_400, quant="Q4_K_M")],
        chosen=Candidate(config=config, model=model, estimate=estimate,
                         feasibility=Feasibility(True, "fits in graphics memory", 3 << 30),
                         prediction=pr.predict(model, config, hardware, estimate),
                         reasons=["the whole model fits on the graphics card"],
                         quality_prior=0.93),
        stage="done",
    )


def test_the_default_view_carries_the_lever_in_plain_english(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    the_plan = _plan_for_cli(roomy_gpu(), dense_8b(), dense_config())
    code = fleet_cli.main(["plan", "org/Qwen3-8B", "--workload", "agent", "--plain"],
                          deps=_cli_deps(the_plan, tmp_path / "home"))
    assert code == 0
    stdout = capsys.readouterr().out
    assert "Fitting it to this machine:" in stdout
    assert "Remembering the unchanging start of each request" in stdout
    assert fleet_cli.plain_jargon(stdout) == [], \
        f"the default view leaked jargon: {fleet_cli.plain_jargon(stdout)}"
    for banned in ("--cache-reuse", "--slot-save-path", "--parallel", "--cpu-moe", "-ngl"):
        assert banned not in stdout, f"the default view printed the flag {banned}"


def test_the_advanced_view_carries_every_lever_with_its_reason(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    the_plan = _plan_for_cli(roomy_gpu(), dense_8b(), dense_config())
    code = fleet_cli.main(["plan", "org/Qwen3-8B", "--workload", "agent", "--advanced", "--plain"],
                          deps=_cli_deps(the_plan, tmp_path / "home"))
    assert code == 0
    stdout = capsys.readouterr().out
    for name in fc.LEVER_ORDER:
        assert name in stdout, f"--advanced omitted the {name} lever"
    assert "--cache-reuse" in stdout
    assert "not applied" in stdout and "APPLIED" in stdout
    # The refusals are the valuable half: a user asking why there is no draft model needs the
    # reason, because the reason is what tells them whether they can change it.
    assert "--draft MODEL" in stdout


def test_no_workload_adds_nothing_at_all_to_the_default_view(capsys, tmp_path, monkeypatch):
    """The regression that could rot silently: on a machine where no lever applies, the command
    prints exactly what it printed before Batch 15."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    the_plan = _plan_for_cli(roomy_gpu(), dense_8b(), dense_config())
    code = fleet_cli.main(["plan", "org/Qwen3-8B", "--plain"],
                          deps=_cli_deps(the_plan, tmp_path / "home"))
    assert code == 0
    stdout = capsys.readouterr().out
    assert "Fitting it to this machine:" not in stdout
    assert fleet_cli.plain_jargon(stdout) == []


def test_no_draft_is_reported_as_a_choice_and_not_as_an_absence(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    the_plan = _plan_for_cli(roomy_gpu(), dense_8b(), dense_config())
    code = fleet_cli.main(["plan", "org/Qwen3-8B", "--no-draft", "--advanced", "--plain"],
                          deps=_cli_deps(the_plan, tmp_path / "home"))
    assert code == 0
    assert "--no-draft" in capsys.readouterr().out


def test_the_json_document_carries_every_lever_including_the_refusals(capsys, tmp_path,
                                                                     monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    the_plan = _plan_for_cli(roomy_gpu(), dense_8b(), dense_config())
    code = fleet_cli.main(["plan", "org/Qwen3-8B", "--workload", "agent", "--json"],
                          deps=_cli_deps(the_plan, tmp_path / "home"))
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    names = [entry["name"] for entry in payload["levers"]]
    assert names == list(fc.LEVER_ORDER)
    applied = [entry for entry in payload["levers"] if entry["applies"]]
    assert [entry["name"] for entry in applied] == ["prompt_cache"]
    assert all(entry["reason"] for entry in payload["levers"]), \
        "a lever with no reason is a decision the user cannot act on"


def test_a_bad_workload_name_is_rejected_by_the_parser():
    parser = fleet_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["plan", "org/Qwen3-8B", "--workload", "whatever"])


def test_draft_and_no_draft_are_mutually_exclusive():
    parser = fleet_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "org/Qwen3-8B", "--draft", "x", "--no-draft"])


# =============================================================================================
# 6. The regression: the plain single-GPU dense case is unchanged
# =============================================================================================
DENSE_FILES = [
    ModelFile(repo_id="org/Qwen3-8B", filename="Qwen3-8B-Q4_K_M.gguf",
              size_bytes=5_027_782_400, quant="Q4_K_M"),
    ModelFile(repo_id="org/Qwen3-8B", filename="Qwen3-8B-Q6_K.gguf",
              size_bytes=6_700_000_000, quant="Q6_K"),
]


def test_nothing_is_appended_for_a_dense_model_with_room_to_spare():
    """The property that could rot silently, asserted three ways.

    A dense model on a card big enough for it, on a machine with a comfortable RAM margin, with no
    draft offered and no workload declared: every lever must refuse, the chain must produce no
    configuration, and every configuration ``generate`` emits must carry no Batch-15 key."""
    hardware, model = roomy_gpu(), dense_8b()
    base = dense_config()

    records = fc.levers(model, hardware, pref(), base, 5_027_782_400,
                        available_flags=B10588_FLAGS)
    assert [r.applies for r in records] == [False] * len(fc.LEVER_ORDER), \
        [f"{r.name}: {r.reason}" for r in records if r.applies]
    assert fc.lever_configs(model, hardware, pref(), base, 5_027_782_400,
                            available_flags=B10588_FLAGS) == []

    configs = fc.generate(DENSE_FILES, model, hardware, pref(), RUNTIME)
    assert configs, "the plain search produced nothing at all"
    batch15_keys = ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor", "cpu_moe",
                    "--no-kv-offload", "-nkvo", "--cache-reuse", "--slot-save-path",
                    "--spec-draft-n-max")
    for config in configs:
        assert not any(k in config.extra for k in batch15_keys), \
            f"a Batch-15 flag reached a plain dense candidate: {config.extra}"
        assert config.mmap is True
        assert not config.draft_model


def test_generate_is_deterministic_with_and_without_the_lever_inputs():
    """The lever keywords all default to "not supplied", which is why adding them changed no
    existing caller. Asserted on the emitted list rather than on the signature."""
    hardware, model = roomy_gpu(), dense_8b()
    plain = fc.generate(DENSE_FILES, model, hardware, pref(), RUNTIME)
    again = fc.generate(DENSE_FILES, model, hardware, pref(), RUNTIME,
                        workload=None, spec=None, available_flags=None, header=None)
    assert [c.key() for c in plain] == [c.key() for c in again]


def test_a_moe_that_fits_nowhere_still_gets_an_expert_offload_candidate():
    """The measured case: 17.28 GiB of weights, a 6 GB card, and a plain cross product that
    produces nothing. Without this, ForgeLoop refuses a model that runs at 2.08 tok/s."""
    files = [ModelFile(repo_id=qwen3_30b_a3b().repo_id,
                       filename="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
                       size_bytes=int(17.28 * GIB), quant="Q4_K_M")]
    configs = fc.generate(files, qwen3_30b_a3b(), rtx2060(), pref(), RUNTIME,
                          available_flags=B10588_FLAGS)
    placed = [c for c in configs
              if any(k in c.extra for k in ("--cpu-moe", "--n-cpu-moe", "-ot",
                                            "--override-tensor"))]
    assert placed, "no expert-offload candidate was generated for a MoE too big for the card"
    assert all(c.mmap is False for c in placed), (
        "an expert-offload candidate was emitted with mmap on, which measured 11.2 tok/s prefill "
        "against 231.6 for the same flags without it")


def test_a_dense_model_that_fits_nowhere_is_not_given_a_fabricated_candidate():
    """No flag in LEVER_ORDER makes a dense model fit a card it overflows, and manufacturing a
    candidate for it would replace an honest refusal at plan time with a failed launch later."""
    tiny = replace(rtx2060(),
                   memory=MemoryInfo(total_bytes=2 * GIB, available_bytes=1 * GIB, kind="ddr4"),
                   gpus=[GpuInfo(index=0, vendor="NVIDIA", name="GT 1030", backend="cuda",
                                 vram_total_bytes=2 * GIB, vram_available_bytes=1 * GIB)])
    configs = fc.generate(DENSE_FILES, dense_8b(), tiny, pref(), RUNTIME,
                          available_flags=B10588_FLAGS)
    assert configs == []


def test_the_levered_configuration_reaches_the_command_line_intact():
    """The end of the wire: what ``candidates`` chains must be what ``build_argv`` emits.

    This is the assertion that would catch a spelling that every module in the middle accepts and
    the launcher silently discards — the failure mode that produced a server running without the one
    flag that makes a 17.28 GiB mixture-of-experts start on a 6 GB card."""
    configs = fc.lever_configs(qwen3_30b_a3b(), rtx2060(), pref(), moe_config(), int(17.28 * GIB),
                               available_flags=B10588_FLAGS, workload="agent",
                               spec=_FakeSpec())
    assert configs, "the chain produced nothing on the machine it was written for"
    result = build_argv(configs[-1], caps())
    assert "--no-mmap" in result.argv
    assert any(f in result.argv for f in ("--cpu-moe", "--n-cpu-moe", "-ot", "--override-tensor"))
    assert "--cache-reuse" in result.argv
    assert "-md" in result.argv or "--spec-draft-model" in result.argv
    assert "--spec-draft-n-max" in result.argv
    for retired in lcpp.RETIRED_SPEC_FLAGS:
        assert retired not in result.argv
    # Every `extra` key the chain wrote is either emitted or reported; none may vanish silently.
    accounted = " ".join(result.argv) + " " + " ".join(result.dropped) + " ".join(result.notes)
    for key in configs[-1].extra:
        assert key in accounted or key.replace("_", "-") in accounted, \
            f"the chain wrote {key!r} and build_argv neither emitted nor reported it"


def test_the_lever_tail_never_evicts_a_plain_candidate():
    """Lever candidates are APPENDED after the cap, so the best plain configuration of each format
    keeps its slot no matter how many levers fire.

    Stated as a SUBSEQUENCE rather than a prefix. Both searches emit a lever tail — expert offload
    applies to this model whether or not the caller passed a flag list — so the two outputs are
    "same cross product, then two different tails", and the tails legitimately differ in length the
    moment a lever fires in one run and not the other (here: ``--workload agent`` turns the prompt
    cache on). A prefix assertion silently tested the tails as well and held only while they
    happened to line up; it broke the first time a lever emitted a candidate at more than one
    context rung, which is not an eviction and is not what this test is about. Order-preserving
    containment is what "never evicts" actually means, and it is the stronger claim of the two for
    the property being pinned."""
    hardware, model = rtx2060(), qwen3_30b_a3b()
    files = [ModelFile(repo_id=model.repo_id,
                       filename="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
                       size_bytes=int(17.28 * GIB), quant="Q4_K_M")]
    plain = fc.generate(files, model, hardware, pref(), RUNTIME)
    levered = fc.generate(files, model, hardware, pref(), RUNTIME,
                          available_flags=B10588_FLAGS, workload="agent")
    plain_keys = [c.key() for c in plain]
    levered_keys = [c.key() for c in levered]

    remaining = iter(levered_keys)
    assert all(key in remaining for key in plain_keys), (
        "a plain candidate was evicted or reordered by the lever tail")
    assert len(levered_keys) == len(set(levered_keys)), "the lever tail emitted a duplicate"
    assert len(plain_keys) == len(set(plain_keys))
