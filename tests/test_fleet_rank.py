"""Batch-12: the fleet ranker (forgeloop/fleet/rank.py).

Hermetic: every candidate here is built in-process from the generator, the coarse footprint screen
and the analytic predictor — no benchmarks, no GPU, no network. That end-to-end wiring is deliberate
for the monotonicity tests: "more VRAM never lowers the top score" is only a meaningful property if
the candidate SET is allowed to change with the hardware, which is exactly what happens in the real
pipeline.

The properties under test are the ones a user would notice if they broke: the ordering is
deterministic, an infeasible configuration never outranks a feasible one, a strictly better
prediction never ranks lower, the profiles actually differ, and the normalizers behave at their
edges the way the module docstring claims they do."""
from __future__ import annotations

from dataclasses import replace

import pytest

from forgeloop.fleet import candidates as C
from forgeloop.fleet import predict as P
from forgeloop.fleet import rank as R
from forgeloop.fleet.types import (
    Candidate,
    CpuInfo,
    ExecutionMode,
    Feasibility,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    InterconnectInfo,
    MemoryEstimate,
    MemoryInfo,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    Profile,
    RuntimeProfile,
    StorageInfo,
    UserPreference,
)
from forgeloop.fleet.util import GIB, fmt_bytes


# ---------------------------------------------------------------------------------------------
# Inputs and the end-to-end pipeline this module sits at the end of
# ---------------------------------------------------------------------------------------------
def machine(vram_gb: float = 24, ram_gb: float = 64, cores: int = 16) -> HardwareProfile:
    gpus = []
    if vram_gb:
        gpus = [GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 4090", backend="cuda",
                        vram_total_bytes=int(vram_gb * GIB), vram_available_bytes=int(vram_gb * GIB),
                        bandwidth_gbps=1008.0, pcie_gen=4, pcie_width=16)]
    return HardwareProfile(
        cpu=CpuInfo(vendor="AuthenticAMD", model="AMD Ryzen 9 5950X", arch="x86_64",
                    physical_cores=cores, logical_cores=cores * 2, base_mhz=3400.0, max_mhz=4900.0,
                    flags={"avx", "avx2", "fma"}),
        memory=MemoryInfo(total_bytes=int(ram_gb * GIB), available_bytes=int(ram_gb * GIB),
                          kind="ddr4", measured_read_gbps=41.2),
        gpus=gpus,
        storage=[StorageInfo(path="/models", kind="nvme", free_bytes=900 * GIB,
                             total_bytes=2000 * GIB, measured_seq_read_gbps=6.1)],
        interconnect=InterconnectInfo(h2d_gbps=24.1),
        os_name="Linux",
    )


MODEL_32B = ModelProfile(
    repo_id="Qwen/Qwen2.5-Coder-32B-Instruct-GGUF", architecture="qwen2", kind="dense",
    params_total=32_760_000_000, params_active=32_760_000_000, n_layers=64, n_embd=5120,
    n_heads=40, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=152064,
    source="gguf", name="Qwen2.5-Coder-32B-Instruct")

QUANTS_32B = (("Q8_0", 34.8), ("Q6_K", 26.9), ("Q5_K_M", 23.3), ("Q4_K_M", 19.9),
              ("Q3_K_M", 15.9), ("IQ2_M", 11.3))
FILES_32B = [ModelFile(repo_id=MODEL_32B.repo_id, filename=f"qwen2.5-coder-32b-{q.lower()}.gguf",
                       size_bytes=int(gb * GIB), quant=q) for q, gb in QUANTS_32B]

RUNTIME = RuntimeProfile(name="llama.cpp", version="b4321", available=True, backends=["cuda"],
                         features={"flash_attn", "kv_quant"}, binary="llama-server")


def feasibility_of(est: MemoryEstimate, hw: HardwareProfile) -> Feasibility:
    """The binding-constraint margin, the way the memory stage will compute it."""
    vram_margin = C.vram_budget_bytes(hw) - est.vram_bytes
    ram_margin = C.ram_budget_bytes(hw) - est.ram_bytes
    margin = min(vram_margin, ram_margin) if hw.gpus else ram_margin
    return Feasibility(feasible=margin >= 0, margin_bytes=int(margin),
                       reason="" if margin >= 0 else f"{fmt_bytes(-margin)} short")


def pipeline(hw: HardwareProfile, pref: UserPreference, model: ModelProfile = MODEL_32B,
             files=FILES_32B):
    """generate -> screen -> predict -> rank, i.e. everything the CLI does before benchmarking."""
    out = []
    for cfg in C.generate(files, model, hw, pref, RUNTIME):
        quant = C._quant_from_filename(cfg.model_path)
        weights, _ = C.weights_bytes_for_quant(files, model, quant)
        est = C.screen_footprint(cfg, model, weights)
        out.append(Candidate(config=cfg, model=model, estimate=est,
                             prediction=P.predict(model, cfg, hw, est),
                             feasibility=feasibility_of(est, hw),
                             quality_prior=C.quant_profile(quant).quality_prior))
    return R.rank(out, pref)


def candidate(decode: float = 30.0, prefill: float = 900.0, quant: str = "q4_k_m",
              context: int = 8192, feasible: bool = True, margin_gb: float = 8.0,
              total_gb: float = 16.0, mode: ExecutionMode = ExecutionMode.FULL_GPU,
              gpu_layers: int = 64, threads: int = 16, **cfg_kw) -> Candidate:
    """A hand-built candidate, for the tests that need one axis moved and nothing else."""
    cfg = InferenceConfig(model_path=f"m-{quant}.gguf", context=context, gpu_layers=gpu_layers,
                          layers_total=64, threads=threads, mode=mode, **cfg_kw)
    est = MemoryEstimate(weights_bytes=int(total_gb * 0.8 * GIB), kv_bytes=int(total_gb * 0.15 * GIB),
                         compute_bytes=int(total_gb * 0.05 * GIB), runtime_bytes=0,
                         total_bytes=int(total_gb * GIB), vram_bytes=int(total_gb * GIB))
    return Candidate(config=cfg, model=MODEL_32B, estimate=est,
                     prediction=PerfPrediction(decode_tps=decode, prefill_tps=prefill,
                                               ttft_s=0.5, basis="analytic", confidence=0.5),
                     feasibility=Feasibility(feasible=feasible, margin_bytes=int(margin_gb * GIB),
                                             reason="" if feasible else "4.0 GB short"),
                     quality_prior=C.quant_profile(quant).quality_prior)


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------
def test_every_profile_weight_vector_sums_to_one():
    for profile, w in R.PROFILE_WEIGHTS.items():
        assert w.total() == pytest.approx(1.0), profile


def test_make_it_run_bands_are_strictly_lexicographic():
    """Each band must exceed the SUM of every band below it, or the 'ordering' is just a weighting."""
    bands = [R.MAKE_IT_RUN_BANDS[k] for k in ("feasible", "stability", "decode", "quality")]
    for i, band in enumerate(bands[:-1]):
        assert band > sum(bands[i + 1:]), f"band {i} only ties the ones below it"
    assert sum(bands) == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------
# Normalizers at their edges
# ---------------------------------------------------------------------------------------------
def test_decode_normalizer_saturates_where_documented():
    assert R.norm_decode_tps(0.0) == 0.0
    assert R.norm_decode_tps(R.DECODE_SATURATION_TPS) == pytest.approx(1.0)
    assert R.norm_decode_tps(10_000.0) == 1.0
    assert R.norm_decode_tps(-5.0) == 0.0, "a negative rate is nonsense, not a negative score"
    rates = [0.5, 2, 5, 12, 25, 40, 60]
    values = [R.norm_decode_tps(r) for r in rates]
    assert values == sorted(values), "strictly increasing, so a faster config can never score lower"


def test_decode_normalizer_spends_its_resolution_at_the_low_end():
    """40 vs 60 tok/s is invisible to a human; 2 vs 12 decides whether the config gets used."""
    high_gap = R.norm_decode_tps(60) - R.norm_decode_tps(40)
    low_gap = R.norm_decode_tps(12) - R.norm_decode_tps(2)
    assert low_gap > 3 * high_gap


def test_prefill_normalizer_saturates_where_documented():
    assert R.norm_prefill_tps(0.0) == 0.0
    assert R.norm_prefill_tps(R.PREFILL_SATURATION_TPS) == pytest.approx(1.0)
    assert R.norm_prefill_tps(50_000.0) == 1.0
    assert R.norm_prefill_tps(200) < R.norm_prefill_tps(600) < R.norm_prefill_tps(1000)


def test_context_normalizer_is_logarithmic_without_a_target():
    assert R.norm_context(4096) == pytest.approx(R.CONTEXT_FLOOR_SCORE)
    assert R.norm_context(131072) == pytest.approx(1.0)
    assert R.norm_context(0) == 0.0
    assert R.norm_context(2048) < R.norm_context(4096)
    # Doublings are equal steps: that is what "logarithmic" means here.
    step_low = R.norm_context(8192) - R.norm_context(4096)
    step_high = R.norm_context(131072) - R.norm_context(65536)
    assert step_low == pytest.approx(step_high, rel=1e-6)


def test_context_normalizer_measures_the_request_when_there_is_one():
    assert R.norm_context(8192, target=8192) == pytest.approx(1.0)
    assert R.norm_context(4096, target=8192) == pytest.approx(0.5)
    assert R.norm_context(65536, target=8192) == 1.0, "no bonus for overshooting what was asked"


def test_headroom_is_neutral_when_there_is_nothing_to_compute_from():
    empty = Candidate()
    assert R.headroom_fraction(empty) == 0.5
    over = candidate(margin_gb=-2.0, total_gb=16.0)
    assert R.headroom_fraction(over) == 0.0


# ---------------------------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------------------------
def test_stability_is_zero_for_anything_that_cannot_start():
    assert R.stability_prior(candidate(feasible=False)) == 0.0


def test_stability_penalizes_the_memory_ceiling():
    roomy = R.stability_prior(candidate(margin_gb=16.0, total_gb=16.0))
    tight = R.stability_prior(candidate(margin_gb=0.2, total_gb=16.0))
    assert tight < R.STABILITY_TIGHT_PENALTY + 0.05 < roomy
    assert roomy == pytest.approx(1.0)


def test_stability_penalizes_extreme_modes_and_tiny_quants():
    base = R.stability_prior(candidate())
    assert R.stability_prior(candidate(mode=ExecutionMode.HYBRID, gpu_layers=32)) < base
    assert R.stability_prior(candidate(mode=ExecutionMode.MOE_STREAM)) < base
    assert R.stability_prior(candidate(mode=ExecutionMode.EXTREME_SSD)) < base / 2
    assert R.stability_prior(candidate(quant="iq1_s")) <= base * R.STABILITY_QUANT_PENALTY_SEVERE
    assert R.stability_prior(candidate(quant="iq2_m")) <= base * R.STABILITY_QUANT_PENALTY_RISKY


def test_stability_penalizes_unknown_architecture_and_four_bit_kv():
    base = R.stability_prior(candidate())
    guessed = candidate()
    guessed = replace(guessed, model=replace(MODEL_32B, source="heuristic"))
    assert R.stability_prior(guessed) < base
    assert R.stability_prior(candidate(cache_type_k="q4_0", cache_type_v="q4_0")) < base


# ---------------------------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", list(Profile))
def test_a_strictly_better_prediction_never_ranks_lower(profile):
    pref = UserPreference(profile=profile)
    slow, fast = candidate(decode=8.0), candidate(decode=30.0)
    assert R.score(fast, pref) >= R.score(slow, pref)
    order = R.rank([slow, fast], pref)
    assert order[0].config.key() == fast.config.key()


@pytest.mark.parametrize("profile", [Profile.BALANCED, Profile.QUALITY, Profile.SPEED])
def test_more_headroom_never_ranks_lower(profile):
    pref = UserPreference(profile=profile)
    assert R.score(candidate(margin_gb=16.0), pref) >= R.score(candidate(margin_gb=0.1), pref)


def test_more_vram_never_lowers_the_top_score():
    """The end-to-end property: a bigger card can only widen the choice, never narrow it."""
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"code": 1.0})
    tops = []
    for vram in (8, 12, 16, 24, 48, 80):
        ranked = pipeline(machine(vram_gb=vram), pref)
        assert ranked, f"{vram} GB produced no plan at all"
        tops.append(ranked[0].score)
    assert tops == sorted(tops), tops


def test_more_ram_never_lowers_the_top_score_on_a_cpu_only_box():
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"chat": 1.0})
    tops = []
    for ram in (24, 32, 64, 128):
        ranked = pipeline(machine(vram_gb=0, ram_gb=ram), pref)
        assert ranked
        tops.append(ranked[0].score)
    assert tops == sorted(tops), tops


# ---------------------------------------------------------------------------------------------
# Feasibility is a gate
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", [Profile.BALANCED, Profile.QUALITY, Profile.SPEED,
                                     Profile.EFFICIENT])
def test_infeasible_never_outranks_feasible(profile):
    pref = UserPreference(profile=profile)
    perfect_but_impossible = candidate(decode=200.0, prefill=8000.0, quant="q8_0", context=32768,
                                       feasible=False, margin_gb=-4.0)
    mediocre_but_real = candidate(decode=3.0, prefill=90.0, quant="iq2_m", context=4096)
    order = R.rank([perfect_but_impossible, mediocre_but_real], pref)
    assert order[0].config.key() == mediocre_but_real.config.key()
    assert R.score(perfect_but_impossible, pref) == 0.0


def test_make_it_run_returns_something_a_balanced_profile_would_refuse():
    """The escape hatch, end to end: on a machine where BALANCED has nothing to offer, MAKE_IT_RUN
    still produces a ranked, affirmatively-scored plan — an iq2 quant streaming off an SSD."""
    starved = machine(vram_gb=0, ram_gb=6)
    assert pipeline(starved, UserPreference(profile=Profile.BALANCED)) == []

    rescue = pipeline(starved, UserPreference(profile=Profile.MAKE_IT_RUN, allow_extreme=True))
    assert rescue, "the escape hatch must escape"
    top = rescue[0]
    assert top.feasibility.feasible
    assert top.config.mode == ExecutionMode.EXTREME_SSD
    assert top.score > R.MAKE_IT_RUN_BANDS["feasible"], "feasible means affirmatively recommended"
    # The very same candidate is worth far less to a profile that is allowed to say no.
    assert R.score(top, UserPreference(profile=Profile.BALANCED)) < top.score


def test_make_it_run_prefers_starting_over_being_fast():
    """Lexicographic: no amount of speed buys back a feasibility loss."""
    pref = UserPreference(profile=Profile.MAKE_IT_RUN)
    fast_but_dead = candidate(decode=200.0, feasible=False, margin_gb=-1.0)
    slow_but_alive = candidate(decode=0.5, quant="iq2_m")
    order = R.rank([fast_but_dead, slow_but_alive], pref)
    assert order[0].config.key() == slow_but_alive.config.key()


def test_make_it_run_orders_the_impossible_by_how_close_they_came():
    pref = UserPreference(profile=Profile.MAKE_IT_RUN)
    close = candidate(feasible=False, margin_gb=-1.0, total_gb=16.0)
    hopeless = candidate(feasible=False, margin_gb=-400.0, total_gb=16.0)
    assert R.score(close, pref) > R.score(hopeless, pref) > 0.0
    # ... and neither can ever draw level with something that actually starts.
    assert R.score(close, pref) < R.MAKE_IT_RUN_BANDS["feasible"]
    assert R.score(close, pref) < R.score(candidate(decode=0.1, quant="iq1_s"), pref)


# ---------------------------------------------------------------------------------------------
# Profiles actually differ
# ---------------------------------------------------------------------------------------------
def test_quality_picks_a_bigger_quant_than_speed_on_the_same_hardware():
    """On hardware where the trade-off is REAL — a 32B that does not fit a 12 GB card — the two
    profiles must diverge. (On a machine where everything fits and everything saturates, they are
    allowed to agree; that is the normalizer doing its job, not a bug.)"""
    hw = machine(vram_gb=12, ram_gb=64)
    quality = pipeline(hw, UserPreference(profile=Profile.QUALITY, use_cases={"code": 1.0}))[0]
    speed = pipeline(hw, UserPreference(profile=Profile.SPEED, use_cases={"code": 1.0}))[0]
    q_bits = C.quant_profile(R.candidate_quant(quality)).bits_per_weight
    s_bits = C.quant_profile(R.candidate_quant(speed)).bits_per_weight
    assert q_bits > s_bits
    assert speed.prediction.decode_tps > quality.prediction.decode_tps


def test_efficient_leaves_more_of_the_machine_free_than_quality():
    hw = machine(vram_gb=24, ram_gb=64)
    efficient = pipeline(hw, UserPreference(profile=Profile.EFFICIENT, use_cases={"chat": 1.0}))[0]
    quality = pipeline(hw, UserPreference(profile=Profile.QUALITY, use_cases={"chat": 1.0}))[0]
    assert efficient.estimate.total_bytes <= quality.estimate.total_bytes


def test_context_target_pulls_the_ranking_toward_the_request():
    hw = machine(vram_gb=24, ram_gb=64)
    ranked = pipeline(hw, UserPreference(profile=Profile.BALANCED, context_target=32768))
    assert ranked[0].config.context == 32768


# ---------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", list(Profile))
def test_ranking_is_deterministic(profile):
    pref = UserPreference(profile=profile, use_cases={"code": 0.6, "tools": 0.4})
    hw = machine(vram_gb=16)
    first = pipeline(hw, pref)
    second = pipeline(hw, pref)
    assert [c.config.key() for c in first] == [c.config.key() for c in second]
    assert [c.score for c in first] == [c.score for c in second]
    assert [c.reasons for c in first] == [c.reasons for c in second]


def test_ties_are_broken_by_a_stable_content_hash_not_by_input_order():
    pref = UserPreference(profile=Profile.BALANCED)
    a = candidate(context=8192)
    b = candidate(context=8192, threads=15)   # identical score, different configuration
    assert R.score(a, pref) == R.score(b, pref)
    forward = [c.config.key() for c in R.rank([a, b], pref)]
    backward = [c.config.key() for c in R.rank([b, a], pref)]
    assert forward == backward


def test_rank_does_not_mutate_its_input():
    pref = UserPreference(profile=Profile.BALANCED)
    original = candidate()
    ranked = R.rank([original], pref)
    assert original.score == 0.0 and original.reasons == []
    assert ranked[0].score > 0.0 and ranked[0].reasons


# ---------------------------------------------------------------------------------------------
# The reasons are the product
# ---------------------------------------------------------------------------------------------
def test_reasons_are_user_facing_sentences():
    pref = UserPreference(profile=Profile.BALANCED)
    reasons = R.reasons_for(candidate(), pref)
    assert 0 < len(reasons) <= R.MAX_REASONS
    for r in reasons:
        assert r[0].isupper() or r[0].isdigit(), r
        assert r.endswith((".", "!")), r
        assert "_bytes" not in r and "None" not in r, "this is CLI copy, not a debug dump"


def test_reasons_never_present_a_prior_as_a_measurement():
    analytic = R.reasons_for(candidate(), UserPreference())
    assert any("estimated" in r for r in analytic)
    assert any("not a measurement" in r for r in analytic)

    measured = candidate()
    measured = replace(measured, prediction=replace(measured.prediction, basis="measured"))
    assert any(r.startswith("Measured") for r in R.reasons_for(measured, UserPreference()))


def test_reasons_describe_where_the_weights_live():
    assert "entirely in VRAM" in R.reasons_for(candidate(gpu_layers=64), UserPreference())[0]
    hybrid = R.reasons_for(candidate(gpu_layers=40, mode=ExecutionMode.HYBRID), UserPreference())[0]
    assert "40 of 64" in hybrid and "set the pace" in hybrid
    cpu = R.reasons_for(candidate(gpu_layers=0, mode=ExecutionMode.CPU_RAM), UserPreference())[0]
    assert "entirely on the CPU" in cpu
    extreme = R.reasons_for(candidate(mode=ExecutionMode.EXTREME_SSD), UserPreference())[0]
    assert "1 tok/s" in extreme


def test_reasons_price_the_context_and_the_quant():
    reasons = R.reasons_for(candidate(context=16384, quant="q4_k_m"), UserPreference())
    assert any("16K context costs" in r for r in reasons)
    assert any("Q4_K_M" in r and "bits per weight" in r for r in reasons)


def test_reasons_warn_about_the_dangerous_choices():
    tiny = R.reasons_for(candidate(quant="iq1_s"), UserPreference())
    assert any("last resort" in r for r in tiny)
    kv4 = R.reasons_for(candidate(cache_type_k="q4_0", cache_type_v="q4_0"), UserPreference())
    assert any("long-context recall" in r for r in kv4)
    dead = R.reasons_for(candidate(feasible=False, margin_gb=-4.0), UserPreference())
    assert any(r.startswith("Does not fit") for r in dead)


def test_explain_does_not_print_streamed_weights_as_part_of_a_resident_sum():
    """In EXTREME_SSD the weights are not resident; adding them into the total reads as broken
    arithmetic ('34.8 GB + 4.0 GB = 4.4 GB')."""
    streaming = candidate(mode=ExecutionMode.EXTREME_SSD, total_gb=4.4)
    streaming = replace(streaming, estimate=replace(streaming.estimate,
                                                    weights_bytes=int(34.8 * GIB),
                                                    disk_bytes=int(34.8 * GIB)))
    memory_line = [l for l in R.explain(streaming).splitlines() if l.startswith("  Memory:")][0]
    assert "read from disk" in memory_line
    assert "34.8 GB weights +" not in memory_line


def test_explain_is_a_multiline_block_with_the_numbers_behind_the_sentences():
    text = R.explain(R.rank([candidate()], UserPreference())[0])
    lines = text.splitlines()
    assert len(lines) >= 4
    assert "Qwen2.5-Coder-32B-Instruct" in lines[0] and "Q4_K_M" in lines[0]
    assert any(line.startswith("  Memory:") for line in lines)
    assert any(line.startswith("  Speed:") for line in lines)
    assert "not measured" in text
    # Usable on a candidate that never went through rank().
    assert R.explain(candidate()).splitlines()[0].startswith("Qwen2.5-Coder-32B-Instruct")
